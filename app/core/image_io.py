"""Unicode-safe image I/O helpers for Windows.

Engineering Red Line #2:
NEVER call cv2.imread() or cv2.imwrite() on Windows paths (Chinese/Unicode paths break).
All reads/writes go through Pillow or np.fromfile + cv2.imdecode / cv2.imencode + tofile.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_pil_rgb(path: Path) -> Image.Image:
    """Load an image via Pillow with EXIF orientation applied and return RGB copy."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def decode_pil_rgb_from_bytes(data: bytes) -> Image.Image:
    """Decode RGB PIL image from raw bytes with EXIF orientation applied."""
    with Image.open(BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def resize_max_side_pil(img: Image.Image, max_side: int) -> Image.Image:
    """Proportionally downscale image so max(width, height) <= max_side."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side or longest == 0:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def save_pil_jpeg(img: Image.Image, path: Path, quality: int = 90) -> None:
    """Save a PIL image as JPEG safely on Windows Unicode paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    rgb.save(path, format="JPEG", quality=quality, optimize=True)


def load_cv2_bgr(path: Path) -> np.ndarray:
    """Unicode-safe OpenCV BGR reader using np.fromfile + cv2.imdecode."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise IOError(f"Failed to read image bytes (empty): {path}")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cv2.imdecode returned None for: {path}")
    return img


def load_cv2_rgb(path: Path) -> np.ndarray:
    """Unicode-safe OpenCV RGB reader."""
    bgr = load_cv2_bgr(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_cv2_bgr(path: Path, bgr: np.ndarray, quality: int = 90) -> None:
    """Unicode-safe OpenCV writer using cv2.imencode + ndarray.tofile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, encoded = cv2.imencode(ext, bgr, params)
    if not ok:
        raise IOError(f"cv2.imencode failed for: {path}")
    encoded.tofile(str(path))
