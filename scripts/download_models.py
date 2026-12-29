"""Download and verify PhotoCull offline AI models into models/.

Models:
1. clip_visual_int8.onnx  - OpenAI CLIP ViT-B/32 visual encoder (INT8 ONNX, ~85MB)
2. face_landmarker.task   - MediaPipe FaceLandmarker float16 Tasks bundle (~3.6MB)
3. yolo11n.onnx           - Ultralytics YOLO11n pre-exported ONNX (~10.2MB)

Primary mirrors use hf-mirror.com for reliable China network access with automatic
fallback to official Hugging Face / Google Cloud Storage endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    description: str
    min_bytes: int
    expected_sha256: str
    urls: tuple[str, ...]
    kind: str  # "onnx" or "mediapipe_face"


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="clip",
        filename="clip_visual_int8.onnx",
        description="CLIP ViT-B/32 Visual Encoder (ONNX INT8)",
        min_bytes=50_000_000,
        expected_sha256="0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93",
        urls=(
            "https://hf-mirror.com/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx",
            "https://hf-mirror.com/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
            "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_int8.onnx",
        ),
        kind="onnx",
    ),
    ModelSpec(
        key="face",
        filename="face_landmarker.task",
        description="MediaPipe FaceLandmarker (Tasks API + Blendshapes)",
        min_bytes=3_000_000,
        expected_sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        urls=(
            "https://hf-mirror.com/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
        ),
        kind="mediapipe_face",
    ),
    ModelSpec(
        key="yolo",
        filename="yolo11n.onnx",
        description="YOLO11n Subject Detector (Pre-exported ONNX)",
        min_bytes=8_000_000,
        expected_sha256="5ad2aa77f7f678c06880f024444cb02f5eb53f991b4a64c819805c6c701fc9b8",
        urls=(
            "https://hf-mirror.com/aaurelions/yolo11n.onnx/resolve/main/yolo11n.onnx",
            "https://hf-mirror.com/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx",
            "https://huggingface.co/aaurelions/yolo11n.onnx/resolve/main/yolo11n.onnx",
        ),
        kind="onnx",
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(urls: Iterable[str], dest: Path, min_bytes: int, timeout: int = 30) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None

    headers = {"User-Agent": "PhotoCull-ModelDownloader/1.0"}

    for url in urls:
        print(f"[download] Trying {url}")
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0) or 0)
                if total and total < min_bytes:
                    raise RuntimeError(
                        f"Content-Length ({total} B) smaller than expected minimum ({min_bytes} B)"
                    )

                with part_path.open("wb") as f, tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            actual_size = part_path.stat().st_size
            if actual_size < min_bytes:
                raise RuntimeError(
                    f"Downloaded file too small: {actual_size} B < {min_bytes} B"
                )
            part_path.replace(dest)
            return url
        except Exception as exc:
            last_err = exc
            print(f"[download] Failed from {url}: {exc}", file=sys.stderr)
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass

    raise RuntimeError(f"All mirrors failed for {dest.name}: {last_err}")


def verify_model(spec: ModelSpec, path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing model file: {path}")
    size = path.stat().st_size
    if size < spec.min_bytes:
        raise ValueError(f"{path.name} is too small ({size} B < {spec.min_bytes} B)")

    actual_sha = sha256_file(path)
    if spec.expected_sha256 and actual_sha.lower() != spec.expected_sha256.lower():
        raise ValueError(
            f"SHA256 mismatch for {path.name}: expected {spec.expected_sha256}, got {actual_sha}. "
            f"Please re-run with --force to re-download."
        )

    if spec.kind == "onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
        outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
        print(f"[verify] OK ONNX {path.name} ({size / (1024 * 1024):.2f} MB)")
        print(f"         inputs : {inputs}")
        print(f"         outputs: {outputs}")
    elif spec.kind == "mediapipe_face":
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        # Always pass buffer bytes instead of file path for Windows Unicode path safety
        model_bytes = path.read_bytes()
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            output_face_blendshapes=True,
            num_faces=2,
        )
        with mp_vision.FaceLandmarker.create_from_options(options):
            pass
        print(f"[verify] OK MediaPipe Tasks {path.name} ({size / (1024 * 1024):.2f} MB)")
    else:
        raise ValueError(f"Unknown model kind: {spec.kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify PhotoCull offline AI models.")
    default_models_dir = Path(__file__).resolve().parent.parent / "models"
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_models_dir,
        help=f"Target directory for models (default: {default_models_dir})",
    )
    parser.add_argument(
        "--only",
        choices=["clip", "face", "yolo"],
        nargs="+",
        help="Download/verify only specific model keys.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing model files.")
    args = parser.parse_args()

    selected = [s for s in MODEL_SPECS if not args.only or s.key in args.only]
    args.models_dir.mkdir(parents=True, exist_ok=True)

    for spec in selected:
        dest = args.models_dir / spec.filename
        print(f"\n=== {spec.description} -> {dest} ===")
        if not args.verify_only:
            if dest.exists() and not args.force and dest.stat().st_size >= spec.min_bytes:
                print(f"[skip] Already exists ({dest.stat().st_size:,} B): {dest}")
            else:
                used_url = download_file(spec.urls, dest, spec.min_bytes)
                print(f"[done] Downloaded from {used_url}")

        verify_model(spec, dest)
        print(f"         sha256 : {sha256_file(dest)[:16]}...")

    print("\nAll selected models downloaded and verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
