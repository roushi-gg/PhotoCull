"""Layer 1: File scanning, PNG+RAW case-insensitive pairing, EXIF reading, and fast preview extraction.

Follows Engineering Red Lines:
- #2: Zero cv2.imread/cv2.imwrite; Pillow & binary file handles for Windows Unicode paths.
- #3: Prioritizes rawpy.extract_thumb() for speed; downscales previews to max 1024px on disk;
      multithreaded streaming via ThreadPoolExecutor to keep peak RAM < 3GB.
"""

from __future__ import annotations

import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import exifread
import rawpy
from PIL import Image, ImageOps

from app.config import CullConfig
from app.core.image_io import (
    decode_pil_rgb_from_bytes,
    load_pil_rgb,
    resize_max_side_pil,
    save_pil_jpeg,
)
from app.models_db.session_store import PhotoRecord

logger = logging.getLogger(__name__)
logging.getLogger("exifread").setLevel(logging.ERROR)

ProgressCallback = Callable[[int, int, str], None]

_SKIP_DIR_PREFIXES = (".", "_废片隔离区", "_其余备选", "__pycache__")


def _parse_exif_datetime(raw_value: str | None) -> tuple[str | None, float | None]:
    if not raw_value:
        return None, None
    cleaned = str(raw_value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            dt = datetime.strptime(cleaned[:19], fmt)
            return dt.isoformat(timespec="seconds"), dt.timestamp()
        except ValueError:
            continue
    return None, None


def _read_exif_exifread(path: Path) -> dict[str, Any]:
    """Read key EXIF tags via exifread using Python binary open (Windows Unicode safe)."""
    info: dict[str, Any] = {}
    try:
        with path.open("rb") as f:
            tags = exifread.process_file(f, details=False, strict=False)
    except Exception as exc:
        logger.debug("exifread failed on %s: %s", path, exc)
        return info

    if not tags:
        return info

    for dt_key in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
        if dt_key in tags:
            iso_str, ts = _parse_exif_datetime(str(tags[dt_key]))
            if iso_str and ts is not None:
                info["DateTimeOriginal"] = iso_str
                info["capture_timestamp"] = ts
                break

    tag_map = {
        "EXIF ExposureTime": "ExposureTime",
        "EXIF FNumber": "FNumber",
        "EXIF ISOSpeedRatings": "ISOSpeedRatings",
        "EXIF FocalLength": "FocalLength",
        "Image Model": "Model",
        "Image Orientation": "Orientation",
    }
    for src_key, dst_key in tag_map.items():
        if src_key in tags:
            info[dst_key] = str(tags[src_key]).strip()

    return info


def _read_exif_pillow(path: Path) -> dict[str, Any]:
    """Fallback EXIF reader using Pillow (handles PNG eXIf chunks reliably)."""
    info: dict[str, Any] = {}
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return info
            # 36867: DateTimeOriginal, 36868: DateTimeDigitized, 306: DateTime
            for tag_id in (36867, 36868, 306):
                val = exif.get(tag_id)
                if val:
                    iso_str, ts = _parse_exif_datetime(str(val))
                    if iso_str and ts is not None:
                        info["DateTimeOriginal"] = iso_str
                        info["capture_timestamp"] = ts
                        break
            if 272 in exif:
                info["Model"] = str(exif.get(272)).strip()
            if 274 in exif:
                info["Orientation"] = str(exif.get(274)).strip()
            # Also check Exif sub-IFD (0x8769)
            try:
                sub_ifd = exif.get_ifd(0x8769)
                if sub_ifd:
                    if "DateTimeOriginal" not in info:
                        for tag_id in (36867, 36868):
                            val = sub_ifd.get(tag_id)
                            if val:
                                iso_str, ts = _parse_exif_datetime(str(val))
                                if iso_str and ts is not None:
                                    info["DateTimeOriginal"] = iso_str
                                    info["capture_timestamp"] = ts
                                    break
                    if 33434 in sub_ifd:
                        info["ExposureTime"] = str(sub_ifd.get(33434))
                    if 33437 in sub_ifd:
                        info["FNumber"] = str(sub_ifd.get(33437))
                    if 34855 in sub_ifd:
                        info["ISOSpeedRatings"] = str(sub_ifd.get(34855))
                    if 37386 in sub_ifd:
                        info["FocalLength"] = str(sub_ifd.get(37386))
            except Exception:
                pass
    except Exception as exc:
        logger.debug("Pillow EXIF read failed on %s: %s", path, exc)
    return info


def _apply_exif_orientation_tag(img: Image.Image, orientation_str: str | None) -> Image.Image:
    """Apply basic EXIF orientation when bitmap thumbnails lack embedded EXIF headers."""
    if not orientation_str:
        return img
    s = orientation_str.lower()
    if "90 cw" in s or s == "6":
        return img.rotate(-90, expand=True)
    if "90 ccw" in s or "270" in s or s == "8":
        return img.rotate(90, expand=True)
    if "180" in s or s == "3":
        return img.rotate(180, expand=True)
    return img


def _extract_raw_preview(raw_path: Path, orientation_hint: str | None = None) -> tuple[Image.Image | None, str]:
    """Attempt fast embedded thumbnail extraction via rawpy.

    Opens file handle in Python binary mode so Windows Unicode paths never fail in LibRaw.
    """
    try:
        with raw_path.open("rb") as f:
            with rawpy.imread(f) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    img = decode_pil_rgb_from_bytes(thumb.data)
                    return img, "raw_thumb"
                if thumb.format == rawpy.ThumbFormat.BITMAP:
                    img = Image.fromarray(thumb.data).convert("RGB")
                    img = _apply_exif_orientation_tag(img, orientation_hint)
                    return img, "raw_thumb"
    except Exception as exc:
        logger.debug("rawpy extract_thumb failed on %s: %s", raw_path, exc)
    return None, ""


def _postprocess_raw_fallback(raw_path: Path) -> Image.Image | None:
    """Fallback for raw_only files without an embedded thumbnail."""
    try:
        with raw_path.open("rb") as f:
            with rawpy.imread(f) as raw:
                rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False)
                return Image.fromarray(rgb).convert("RGB")
    except Exception as exc:
        logger.warning("rawpy postprocess fallback failed on %s: %s", raw_path, exc)
        return None


def discover_file_groups(
    input_dir: Path,
    config: CullConfig,
    warnings_out: list[str] | None = None,
) -> list[dict[str, Path | None]]:
    """Discover and case-insensitively pair image (PNG/JPG) and RAW (.ARW/.NEF/.CR3) files."""
    input_dir = Path(input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    img_exts = {e.lower() for e in config.supported_image_exts}
    raw_exts = {e.lower() for e in config.supported_raw_exts}

    groups: dict[tuple[Path, str], dict[str, Path | None]] = {}

    def _collect_dir(dir_path: Path) -> None:
        try:
            entries = sorted(dir_path.iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            msg = f"Failed to list directory {dir_path}: {exc}"
            logger.warning(msg)
            if warnings_out is not None:
                warnings_out.append(msg)
            return

        for entry in entries:
            if entry.is_dir():
                continue
            ext = entry.suffix.lower()
            if ext not in img_exts and ext not in raw_exts:
                continue
            key = (dir_path, entry.stem.lower())
            grp = groups.setdefault(key, {"png_path": None, "raw_path": None})
            if ext in img_exts:
                # Prefer .png if both .png and .jpg share a stem
                if grp["png_path"] is None or ext == ".png":
                    grp["png_path"] = entry
            elif ext in raw_exts:
                if grp["raw_path"] is None:
                    grp["raw_path"] = entry
                else:
                    msg = f"同前缀存在多个 RAW，已保留 {grp['raw_path'].name}，跳过 {entry.name}"
                    logger.warning(msg)
                    if warnings_out is not None:
                        warnings_out.append(msg)

    if config.recursive:
        for root, dirs, _files in os.walk(input_dir):
            dirs[:] = [
                d for d in dirs if not any(d.startswith(prefix) for prefix in _SKIP_DIR_PREFIXES)
            ]
            _collect_dir(Path(root))
    else:
        _collect_dir(input_dir)

    # Deterministic order prior to EXIF timestamp sorting
    return [groups[k] for k in sorted(groups.keys(), key=lambda item: (str(item[0]).lower(), item[1]))]


def _process_single_group(
    group: dict[str, Path | None],
    cache_dir: Path,
    config: CullConfig,
) -> PhotoRecord | None:
    png_path = group["png_path"]
    raw_path = group["raw_path"]
    if png_path and raw_path:
        pair_status = "paired"
    elif png_path:
        pair_status = "png_only"
    elif raw_path:
        pair_status = "raw_only"
    else:
        return None

    uid = uuid.uuid4().hex

    # 1. Extract EXIF (RAW priority -> Image EXIF -> File mtime fallback)
    exif_data: dict[str, Any] = {}
    exif_source = "mtime"
    if raw_path is not None:
        raw_exif = _read_exif_exifread(raw_path)
        if raw_exif:
            exif_data.update(raw_exif)
            if "capture_timestamp" in raw_exif:
                exif_source = "raw"

    if "capture_timestamp" not in exif_data and png_path is not None:
        img_exif = _read_exif_exifread(png_path)
        if "capture_timestamp" not in img_exif:
            pil_exif = _read_exif_pillow(png_path)
            for k, v in pil_exif.items():
                img_exif.setdefault(k, v)
        if img_exif:
            for k, v in img_exif.items():
                exif_data.setdefault(k, v)
            if "capture_timestamp" in exif_data:
                exif_source = "image"

    if "capture_timestamp" in exif_data:
        capture_ts = float(exif_data.pop("capture_timestamp"))
        capture_iso = str(exif_data.get("DateTimeOriginal", ""))
    else:
        ref_path = raw_path if raw_path is not None else png_path
        assert ref_path is not None
        capture_ts = float(ref_path.stat().st_mtime)
        capture_iso = datetime.fromtimestamp(capture_ts).isoformat(timespec="seconds")
        exif_source = "mtime"

    # 2. Fast preview extraction (RAW embedded thumb first, graceful fallback to PNG)
    preview_img: Image.Image | None = None
    preview_source = "image"

    if raw_path is not None:
        preview_img, preview_source = _extract_raw_preview(
            raw_path, orientation_hint=exif_data.get("Orientation")
        )

    if preview_img is None and png_path is not None:
        try:
            preview_img = load_pil_rgb(png_path)
            preview_source = "image"
        except Exception as exc:
            logger.warning("Failed to decode image %s: %s", png_path, exc)

    if preview_img is None and raw_path is not None:
        preview_img = _postprocess_raw_fallback(raw_path)
        preview_source = "raw_postprocess"

    if preview_img is None:
        logger.error("Unable to extract any preview for group png=%s raw=%s", png_path, raw_path)
        return None

    try:
        orig_w, orig_h = preview_img.size
        exif_data.setdefault("PreviewSourceWidth", orig_w)
        exif_data.setdefault("PreviewSourceHeight", orig_h)
        resized = resize_max_side_pil(preview_img, config.preview_max_side)
        width, height = resized.size
        preview_path = cache_dir / f"{uid}.jpg"
        save_pil_jpeg(resized, preview_path, quality=config.preview_jpeg_quality)
    finally:
        # Release image buffers promptly to keep peak memory < 3GB
        preview_img.close()

    return PhotoRecord(
        uid=uid,
        photo_id="",  # Assigned after sorting by capture time
        pair_status=pair_status,
        png_path=str(png_path) if png_path else None,
        raw_path=str(raw_path) if raw_path else None,
        preview_path=str(preview_path),
        capture_time=capture_iso,
        capture_timestamp=capture_ts,
        exif_source=exif_source,
        preview_source=preview_source,
        exif_data=exif_data,
        width=width,
        height=height,
    )


def scan_directory(
    input_dir: Path,
    config: CullConfig,
    cache_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    warnings_out: list[str] | None = None,
) -> list[PhotoRecord]:
    """Scan directory, pair PNG+RAW files, extract EXIF and 1024px previews concurrently."""
    input_dir = Path(input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    groups = discover_file_groups(input_dir, config, warnings_out=warnings_out)
    total = len(groups)
    if total == 0:
        return []

    resolved_cache = Path(cache_dir) if cache_dir else (input_dir / config.cache_dir_name)
    resolved_cache.mkdir(parents=True, exist_ok=True)

    records: list[PhotoRecord] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        future_map = {
            executor.submit(_process_single_group, grp, resolved_cache, config): grp
            for grp in groups
        }
        for fut in as_completed(future_map):
            completed += 1
            rec = fut.result()
            if rec is not None:
                records.append(rec)
            else:
                grp = future_map[fut]
                bad_ref = grp.get("png_path") or grp.get("raw_path")
                if warnings_out is not None and bad_ref is not None:
                    warnings_out.append(f"无法解码损坏文件，已跳过: {bad_ref}")
            if progress_cb:
                progress_cb(completed, total, "scan")

    # Sort chronologically (tie-break deterministically by path) and assign P001..Pxxx IDs
    records.sort(
        key=lambda r: (
            r.capture_timestamp,
            (r.png_path or r.raw_path or "").lower(),
        )
    )
    pad_width = max(3, len(str(len(records))))
    for idx, rec in enumerate(records, start=1):
        rec.photo_id = f"P{idx:0{pad_width}d}"

    return records
