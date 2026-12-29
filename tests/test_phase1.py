"""Phase 1 Automated Acceptance Test Suite for PhotoCull.

Covers all acceptance criteria from docs/04_分阶段开发与验收清单.md Section 1.3
and enforces all 7 Engineering Red Lines.
"""

from __future__ import annotations

import ast
import csv
import io
import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
import rawpy
from PIL import Image, ImageDraw, ImageFilter

from app.cli import main as cli_main
from app.config import CullConfig
from app.core.cluster import ClipVisualEncoder, cluster_projects_and_scenes
from app.core.image_io import load_pil_rgb, save_pil_jpeg
from app.core.quality import QualityInspector, apply_scene_relative_blur_check
from app.core.scanner import scan_directory
from app.core.scorer_local import LocalRuleScorer
from app.models_db.session_store import PhotoRecord, SessionStore

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
PORTRAIT_OPEN_BOKEH = FIXTURES_DIR / "portrait_open_bokeh.png"
PORTRAIT_CLOSED_EYES = FIXTURES_DIR / "portrait_closed_eyes.png"


def _set_file_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


def _make_jpeg_bytes(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_sharp_venue_image(width: int = 1200, height: int = 800, seed: int = 1) -> Image.Image:
    """Generate a high-detail architectural / conference venue image (no faces)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), (210, 218, 228))
    draw = ImageDraw.Draw(img)
    # Conference hall ceiling grid & banner
    draw.rectangle([0, 0, width, 150], fill=(45, 72, 128))
    draw.rectangle([160, 40, width - 160, 125], fill=(180, 32, 32), outline=(255, 220, 80), width=4)
    # Crisp geometric stage / screen / table lines
    for x in range(180, width - 180, 40):
        draw.line([(x, 55), (x, 110)], fill=(255, 240, 200), width=3)
    draw.rectangle([220, 220, width - 220, 560], fill=(242, 245, 250), outline=(40, 55, 80), width=5)
    for y in range(250, 540, 28):
        draw.line([(260, y), (width - 260, y)], fill=(55, 75, 110), width=3)
    # Conference table foreground
    draw.rectangle([80, 590, width - 80, height - 40], fill=(115, 78, 52), outline=(60, 38, 22), width=4)
    for x in range(140, width - 140, 160):
        draw.rectangle([x, 610, x + 70, 660], fill=(245, 245, 245), outline=(30, 30, 30), width=2)
    # Subtle fine texture
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_outdoor_site_image(width: int = 1200, height: int = 800, seed: int = 2) -> Image.Image:
    """Generate a visually distinct outdoor field inspection image (bright sky + green foliage + yellow machinery)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), (95, 175, 240))
    draw = ImageDraw.Draw(img)
    # Green hillside / grass
    draw.rectangle([0, height // 2, width, height], fill=(48, 138, 62))
    # Bright sun / clouds
    draw.ellipse([80, 50, 230, 200], fill=(255, 245, 170))
    # Distinct yellow industrial building / stripes
    draw.rectangle([300, 260, 900, 620], fill=(235, 185, 35), outline=(45, 45, 45), width=6)
    for x in range(330, 880, 55):
        draw.rectangle([x, 300, x + 28, 430], fill=(35, 65, 95), outline=(255, 255, 255), width=2)
    # Road stripes
    for x in range(60, width - 60, 110):
        draw.rectangle([x, 680, x + 65, 725], fill=(245, 245, 245))
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_underexposed_image(width: int = 1024, height: int = 680) -> Image.Image:
    arr = np.full((height, width, 3), 3, dtype=np.uint8)
    arr[250:320, 420:520] = 20
    return Image.fromarray(arr, mode="RGB")


def _make_overexposed_image(width: int = 1024, height: int = 680) -> Image.Image:
    arr = np.full((height, width, 3), 254, dtype=np.uint8)
    arr[250:350, 400:550] = 240
    return Image.fromarray(arr, mode="RGB")


def _apply_strong_bokeh_background(portrait: Image.Image) -> Image.Image:
    """Keep center-upper face/torso ultra sharp while blurring outer background heavily (f/1.4 simulation)."""
    arr = np.asarray(portrait.convert("RGB"))
    h, w = arr.shape[:2]
    blurred = cv2.GaussianBlur(arr, (61, 61), 22.0)

    # Smooth elliptical mask around center-upper subject
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.42, w * 0.50
    ry, rx = h * 0.30, w * 0.22
    dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    mask = np.clip(1.6 - dist, 0.0, 1.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (31, 31), 8.0)[:, :, None]

    blended = (arr.astype(np.float32) * mask + blurred.astype(np.float32) * (1.0 - mask)).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def test_red_lines_static_audit() -> None:
    """Verify 7 engineering red lines statically via AST across codebase & requirements.txt."""
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for banned in ("torch", "tensorflow", "cuda", "ultralytics"):
        assert not re.search(rf"(?m)^\s*{banned}\b", req_text), f"Banned dependency found: {banned}"

    banned_imports = {"torch", "tensorflow", "ultralytics"}
    banned_attrs = {
        ("cv2", "imread"),
        ("cv2", "imwrite"),
        ("mp", "solutions"),
        ("mediapipe", "solutions"),
        ("os", "remove"),
    }

    for folder in (REPO_ROOT / "app", REPO_ROOT / "scripts"):
        for py_file in folder.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in banned_imports, f"{py_file}: forbidden import {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        top = node.module.split(".")[0]
                        assert top not in banned_imports, f"{py_file}: forbidden import from {node.module}"
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    pair = (node.value.id, node.attr)
                    assert pair not in banned_attrs, f"{py_file}: forbidden API {pair[0]}.{pair[1]}"


def test_unicode_paths_pairing_and_raw_thumb_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Chinese+space paths, case-insensitive PNG+RAW pairing, rawpy.extract_thumb priority & PNG fallback."""
    chinese_dir = tmp_path / "测试项目 2026 年度调研 会议写真"
    chinese_dir.mkdir(parents=True)

    # Create real high-res PNGs (larger than 1024px to verify downscale)
    venue_img = _make_sharp_venue_image(1600, 1066, seed=10)
    thumb_img = _make_outdoor_site_image(1400, 933, seed=20)
    thumb_jpeg_bytes = _make_jpeg_bytes(thumb_img)

    # Case-insensitive pairing variants
    p1_png = chinese_dir / "会议_001.PNG"
    p1_raw = chinese_dir / "会议_001.arw"
    venue_img.save(p1_png)
    p1_raw.write_bytes(b"MOCK_VALID_RAW_THUMB")

    p2_png = chinese_dir / "调研_002.png"
    p2_raw = chinese_dir / "调研_002.NEF"
    venue_img.save(p2_png)
    p2_raw.write_bytes(b"MOCK_FAIL_THUMB_FALLBACK_TO_PNG")

    p3_png = chinese_dir / "现场_003.Png"
    p3_raw = chinese_dir / "现场_003.Cr3"
    venue_img.save(p3_png)
    p3_raw.write_bytes(b"MOCK_VALID_RAW_THUMB")

    p4_png = chinese_dir / "仅图片_004.PNG"
    venue_img.save(p4_png)

    p5_raw = chinese_dir / "仅原片_005.ARW"
    p5_raw.write_bytes(b"MOCK_VALID_RAW_THUMB")

    raw_calls: list[str] = []

    class _FakeThumb:
        def __init__(self, data: bytes) -> None:
            self.format = rawpy.ThumbFormat.JPEG
            self.data = data

    class _FakeRaw:
        def __init__(self, marker: bytes) -> None:
            self._marker = marker

        def extract_thumb(self) -> _FakeThumb:
            if b"FAIL" in self._marker:
                raise rawpy.LibRawNoThumbnailError("Simulated missing embedded thumb")
            return _FakeThumb(thumb_jpeg_bytes)

        def __enter__(self) -> "_FakeRaw":
            return self

        def __exit__(self, *args) -> None:
            pass

    def _fake_rawpy_imread(file_or_path):
        # Verify binary file handle is passed (Unicode safe)
        data = file_or_path.read()
        raw_calls.append(getattr(file_or_path, "name", "stream"))
        return _FakeRaw(data)

    monkeypatch.setattr(rawpy, "imread", _fake_rawpy_imread)

    cfg = CullConfig(preview_max_side=1024)
    cache_dir = tmp_path / "缓存 目录 中文"
    photos = scan_directory(chinese_dir, cfg, cache_dir=cache_dir)

    assert len(photos) == 5
    by_stem = {
        Path(p.png_path or p.raw_path or "").stem.lower(): p
        for p in photos
    }

    assert by_stem["会议_001"].pair_status == "paired"
    assert by_stem["会议_001"].preview_source == "raw_thumb"
    assert by_stem["会议_001"].raw_path and by_stem["会议_001"].raw_path.lower().endswith(".arw")

    # Fallback smoothly to PNG when RAW thumb extraction fails
    assert by_stem["调研_002"].pair_status == "paired"
    assert by_stem["调研_002"].preview_source == "image"
    assert by_stem["调研_002"].raw_path and by_stem["调研_002"].raw_path.lower().endswith(".nef")

    assert by_stem["现场_003"].pair_status == "paired"
    assert by_stem["现场_003"].preview_source == "raw_thumb"
    assert by_stem["现场_003"].raw_path and by_stem["现场_003"].raw_path.lower().endswith(".cr3")

    assert by_stem["仅图片_004"].pair_status == "png_only"
    assert by_stem["仅图片_004"].preview_source == "image"

    assert by_stem["仅原片_005"].pair_status == "raw_only"
    assert by_stem["仅原片_005"].preview_source == "raw_thumb"

    # Confirm rawpy was invoked for all 4 RAW files
    assert len(raw_calls) == 4

    # Confirm all cached previews exist on Unicode cache path and respect 1024px max side
    for p in photos:
        assert p.preview_path and Path(p.preview_path).exists()
        assert max(p.width, p.height) <= 1024
        assert p.photo_id.startswith("P")


def test_quality_defects_and_anti_bokeh_real_models(tmp_path: Path) -> None:
    """Verify real MediaPipe Tasks FaceLandmarker + YOLO11n + subject sharpness (no bokeh false positive)."""
    assert PORTRAIT_OPEN_BOKEH.exists(), f"Missing fixture: {PORTRAIT_OPEN_BOKEH}"
    assert PORTRAIT_CLOSED_EYES.exists(), f"Missing fixture: {PORTRAIT_CLOSED_EYES}"

    work_dir = tmp_path / "质检测试 目录"
    work_dir.mkdir(parents=True)

    # 1. Underexposed (dead black)
    p_dark = work_dir / "01_欠曝死黑.png"
    _make_underexposed_image().save(p_dark)

    # 2. Overexposed (dead white)
    p_bright = work_dir / "02_过曝死白.png"
    _make_overexposed_image().save(p_bright)

    # 3. Sharp portrait with strong f/1.4 bokeh background (MUST PASS — anti-bokeh!)
    open_img = load_pil_rgb(PORTRAIT_OPEN_BOKEH)
    bokeh_portrait = _apply_strong_bokeh_background(open_img)
    p_bokeh_good = work_dir / "03_大光圈清晰人像.png"
    bokeh_portrait.save(p_bokeh_good)

    # 4. Out-of-focus blurry portrait (MUST BE REJECTED as blurry)
    blurry_portrait = open_img.filter(ImageFilter.GaussianBlur(radius=9.0))
    p_blurry = work_dir / "04_跑焦模糊人像.png"
    blurry_portrait.save(p_blurry)

    # 5. Eyes-closed portrait (MUST BE REJECTED as eyes_closed via real MediaPipe Tasks blendshapes)
    closed_img = load_pil_rgb(PORTRAIT_CLOSED_EYES)
    p_closed = work_dir / "05_主人物闭眼.png"
    closed_img.save(p_closed)

    # 6. Sharp empty conference venue (no faces, MUST PASS with expr_score == -1)
    p_venue_good = work_dir / "06_清晰会场空镜.png"
    _make_sharp_venue_image().save(p_venue_good)

    # 7. Blurry empty conference venue (MUST BE REJECTED as blurry)
    p_venue_blur = work_dir / "07_模糊会场空镜.png"
    _make_sharp_venue_image().filter(ImageFilter.GaussianBlur(radius=9.0)).save(p_venue_blur)

    cfg = CullConfig(enable_burst_dedup=False)
    photos = scan_directory(work_dir, cfg, cache_dir=tmp_path / "cache")
    with QualityInspector(cfg) as inspector:
        inspector.inspect_batch(photos)

    by_name = {Path(p.png_path or "").name: p for p in photos}

    assert "underexposed" in by_name["01_欠曝死黑.png"].reject_reasons
    assert "overexposed" in by_name["02_过曝死白.png"].reject_reasons

    # Anti-bokeh check: face detected, face sharpness high, NOT rejected!
    good_portrait = by_name["03_大光圈清晰人像.png"]
    assert good_portrait.has_face is True
    assert good_portrait.quality_metrics["sharpness_region"] == "face"
    assert good_portrait.quality_metrics["subject_sharpness"] > good_portrait.quality_metrics["whole_img_sharpness"]
    assert "blurry" not in good_portrait.reject_reasons
    assert "eyes_closed" not in good_portrait.reject_reasons
    assert good_portrait.is_rejected is False

    # Blurry portrait MUST be caught
    bad_blur = by_name["04_跑焦模糊人像.png"]
    assert "blurry" in bad_blur.reject_reasons
    assert bad_blur.is_rejected is True

    # Closed-eyes portrait MUST be caught by real MediaPipe Tasks FaceLandmarker blendshapes
    bad_closed = by_name["05_主人物闭眼.png"]
    assert bad_closed.has_face is True
    assert bad_closed.quality_metrics["max_eye_blink"] > cfg.eye_blink_threshold
    assert "eyes_closed" in bad_closed.reject_reasons
    assert bad_closed.is_rejected is True

    # Non-face venue sharp vs blurry
    good_venue = by_name["06_清晰会场空镜.png"]
    assert good_venue.has_face is False
    assert good_venue.is_rejected is False

    bad_venue = by_name["07_模糊会场空镜.png"]
    assert "blurry" in bad_venue.reject_reasons
    assert bad_venue.is_rejected is True


def test_project_time_split_clip_clustering_and_cli_e2e(tmp_path: Path) -> None:
    """Full Phase 1 CLI end-to-end test: Chinese paths, 2 time-separated Projects,
    CLIP Level 2 Scene clustering, dynamic person/non-person scoring, SQLite + CSV export.
    """
    input_dir = tmp_path / "2026年 冬季调研与会议 实拍素材"
    output_dir = tmp_path / "输出 报告目录"
    input_dir.mkdir(parents=True)

    open_img = load_pil_rgb(PORTRAIT_OPEN_BOKEH)
    closed_img = load_pil_rgb(PORTRAIT_CLOSED_EYES)

    # Project 1 (Morning 09:00 - 09:10):
    #   Scene A: 3 conference speaker portraits (including 1 closed eyes)
    #   Scene B: 3 indoor conference hall empty-venue shots (including 1 blurry)
    files_spec = [
        ("P1_讲话_01.png", _apply_strong_bokeh_background(open_img), datetime(2026, 12, 28, 9, 0, 0)),
        ("P1_讲话_02.png", open_img.rotate(0.2), datetime(2026, 12, 28, 9, 0, 10)),
        ("P1_讲话_03_闭眼.png", closed_img, datetime(2026, 12, 28, 9, 0, 20)),
        ("P1_会场_01.png", _make_sharp_venue_image(seed=101), datetime(2026, 12, 28, 9, 5, 0)),
        ("P1_会场_02.png", _make_sharp_venue_image(seed=102), datetime(2026, 12, 28, 9, 5, 10)),
        ("P1_会场_03_模糊.png", _make_sharp_venue_image(seed=103).filter(ImageFilter.GaussianBlur(radius=9.0)), datetime(2026, 12, 28, 9, 5, 20)),
        # Project 2 (Afternoon 14:30 - 14:35, gap > 5 hours -> new Project_02):
        ("P2_室外调研_01.png", _make_outdoor_site_image(seed=201), datetime(2026, 12, 28, 14, 30, 0)),
        ("P2_室外调研_02.png", _make_outdoor_site_image(seed=202), datetime(2026, 12, 28, 14, 30, 15)),
        ("P2_室外调研_03_过曝.png", _make_overexposed_image(), datetime(2026, 12, 28, 14, 30, 30)),
    ]

    for fname, pil_img, dt in files_spec:
        fpath = input_dir / fname
        pil_img.save(fpath)
        _set_file_mtime(fpath, dt)

    exit_code = cli_main([
        "--input", str(input_dir),
        "--output", str(output_dir),
        "--gap-minutes", "120",
        "--cluster-threshold", "0.28",
        "--no-burst-dedup",
    ])
    assert exit_code == 0

    db_path = output_dir / "photocull_session.db"
    csv_path = output_dir / "评分总表.csv"
    assert db_path.exists()
    assert csv_path.exists()

    # Inspect CSV report (UTF-8-SIG)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(files_spec)

    by_name = {Path(r["png_path"]).name: r for r in rows}

    # 1. Verify Level 1 Project splitting (2 distinct projects)
    p1_projects = {by_name[n]["project_id"] for n in by_name if n.startswith("P1_")}
    p2_projects = {by_name[n]["project_id"] for n in by_name if n.startswith("P2_")}
    assert p1_projects == {"Project_01"}
    assert p2_projects == {"Project_02"}

    # 2. Verify Level 2 CLIP Scene clustering inside Project_01
    # Portraits should share a scene distinct from conference hall empty shots
    assert by_name["P1_讲话_01.png"]["scene_id"] == by_name["P1_讲话_02.png"]["scene_id"]
    assert by_name["P1_会场_01.png"]["scene_id"] == by_name["P1_会场_02.png"]["scene_id"]
    assert by_name["P1_讲话_01.png"]["scene_id"] != by_name["P1_会场_01.png"]["scene_id"]

    # 3. Verify defects caught and good shots preserved
    assert by_name["P1_讲话_01.png"]["is_rejected"] == "0"
    assert "eyes_closed" in by_name["P1_讲话_03_闭眼.png"]["reject_reasons"]
    assert "blurry" in by_name["P1_会场_03_模糊.png"]["reject_reasons"]
    assert "overexposed" in by_name["P2_室外调研_03_过曝.png"]["reject_reasons"]

    # 4. Verify dynamic weight formula (docs/03) for both person and non-person shots
    cfg = CullConfig()
    person_row = by_name["P1_讲话_01.png"]
    assert float(person_row["expr_score"]) >= 0
    expected_person_total = cfg.compute_weighted_total(
        float(person_row["tech_score"]),
        float(person_row["comp_score"]),
        float(person_row["light_score"]),
        float(person_row["expr_score"]),
    )
    assert abs(float(person_row["total_score"]) - expected_person_total) < 0.05

    venue_row = by_name["P1_会场_01.png"]
    assert float(venue_row["expr_score"]) == -1.0
    expected_venue_total = cfg.compute_weighted_total(
        float(venue_row["tech_score"]),
        float(venue_row["comp_score"]),
        float(venue_row["light_score"]),
        -1.0,
    )
    assert abs(float(venue_row["total_score"]) - expected_venue_total) < 0.05

    # 5. Verify SQLite persistence round-trip
    store = SessionStore(db_path)
    with store._connect() as conn:
        sid = conn.execute("SELECT session_id FROM sessions LIMIT 1").fetchone()["session_id"]
    db_photos = store.get_photos(sid, include_embeddings=True)
    db_projects = store.get_projects(sid)
    db_scenes = store.get_scenes(sid)
    assert len(db_photos) == len(files_spec)
    assert len(db_projects) == 2
    assert len(db_scenes) >= 3
    assert all(p.embedding is not None and p.embedding.shape == (512,) for p in db_photos)


def test_burst_duplicate_keeps_sharpest_open_eyes(tmp_path: Path) -> None:
    """Verify rapid burst shots (<=2s, near-identical CLIP) keep sharpest open-eyes frame."""
    work_dir = tmp_path / "连拍测试 目录"
    work_dir.mkdir(parents=True)

    open_img = load_pil_rgb(PORTRAIT_OPEN_BOKEH)
    slightly_soft = open_img.filter(ImageFilter.GaussianBlur(radius=1.2))

    p1 = work_dir / "burst_01_sharp.png"
    p2 = work_dir / "burst_02_soft.png"
    open_img.save(p1)
    slightly_soft.save(p2)
    _set_file_mtime(p1, datetime(2026, 12, 28, 10, 0, 0))
    _set_file_mtime(p2, datetime(2026, 12, 28, 10, 0, 1))

    cfg = CullConfig(enable_burst_dedup=True, burst_time_gap_seconds=2.0, burst_similarity_threshold=0.95)
    photos = scan_directory(work_dir, cfg, cache_dir=tmp_path / "cache")
    with QualityInspector(cfg) as inspector:
        inspector.inspect_batch(photos)
    encoder = ClipVisualEncoder(cfg.clip_model_path())
    cluster_projects_and_scenes(photos, cfg, encoder=encoder)

    from app.core.cluster import detect_burst_duplicates

    tagged = detect_burst_duplicates(photos, cfg)
    assert tagged == 1

    by_name = {Path(p.png_path or "").name: p for p in photos}
    assert by_name["burst_01_sharp.png"].is_rejected is False
    assert "burst_duplicate" in by_name["burst_02_soft.png"].reject_reasons

