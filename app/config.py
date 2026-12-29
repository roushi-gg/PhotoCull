"""Configuration and path resolution for PhotoCull (dev & PyInstaller --onedir safe)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def get_app_root() -> Path:
    """Return directory containing executable (when frozen) or repo root (in dev)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_root() -> Path:
    """Return bundled static resources root (sys._MEIPASS when frozen, else repo root)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Offline AI models always live outside the exe in <app_root>/models/."""
    return get_app_root() / "models"


@dataclass
class CullConfig:
    # File scanning & pairing
    supported_image_exts: tuple[str, ...] = (".png", ".jpg", ".jpeg")
    supported_raw_exts: tuple[str, ...] = (".arw", ".nef", ".cr3", ".cr2", ".dng")
    recursive: bool = False

    # Fast preview cache
    preview_max_side: int = 1024
    preview_jpeg_quality: int = 90
    cache_dir_name: str = ".photocull_cache"
    max_workers: int = field(default_factory=lambda: min(8, max(2, os.cpu_count() or 4)))

    # Level 1: Project time-gap splitting
    project_gap_minutes: float = 120.0

    # Level 2: Scene clustering (ONNX CLIP + AgglomerativeClustering)
    cluster_distance_threshold: float = 0.28
    cluster_time_weight: float = 0.06
    cluster_time_scale_minutes: float = 30.0
    cluster_min_scene_size: int = 2
    cluster_merge_singleton_threshold: float = 0.36

    # Layer 1: Exposure thresholds
    dark_pixel_threshold: int = 10
    underexposed_ratio: float = 0.35
    bright_pixel_threshold: int = 248
    overexposed_ratio: float = 0.25

    # Layer 2: MediaPipe Tasks FaceLandmarker eye-blink thresholds
    eye_blink_threshold: float = 0.65
    primary_face_min_area_ratio: float = 0.003  # 0.3% of frame area
    primary_face_max_count: int = 2
    face_crop_expand_ratio: float = 0.15
    face_detection_confidence: float = 0.45

    # Layer 2: Subject-aware sharpness thresholds
    yolo_conf_threshold: float = 0.30
    yolo_iou_threshold: float = 0.45
    sharpness_abs_min: float = 42.0
    sharpness_scene_rel_ratio: float = 0.35
    sharpness_safe_ceiling: float = 200.0

    # Layer 2: Optional burst duplicate detection
    enable_burst_dedup: bool = True
    burst_time_gap_seconds: float = 2.0
    burst_similarity_threshold: float = 0.97

    # Layer 3: Dynamic scoring weights (docs/03)
    weight_person_tech: float = 0.20
    weight_person_comp: float = 0.30
    weight_person_light: float = 0.15
    weight_person_expr: float = 0.35

    weight_nonperson_tech: float = 0.30
    weight_nonperson_comp: float = 0.45
    weight_nonperson_light: float = 0.25

    # Models directory override (None -> auto get_models_dir())
    models_dir: str | None = None

    def resolve_models_dir(self) -> Path:
        if self.models_dir:
            return Path(self.models_dir).resolve()
        return get_models_dir()

    def clip_model_path(self) -> Path:
        return self.resolve_models_dir() / "clip_visual_int8.onnx"

    def face_model_path(self) -> Path:
        return self.resolve_models_dir() / "face_landmarker.task"

    def yolo_model_path(self) -> Path:
        return self.resolve_models_dir() / "yolo11n.onnx"

    def compute_weighted_total(
        self,
        tech_score: float,
        comp_score: float,
        light_score: float,
        expr_score: float,
    ) -> float:
        """Compute weighted total score (0-100) using docs/03 dynamic weights.

        expr_score == -1 (or < 0) indicates a non-person / empty-venue shot.
        """
        if expr_score >= 0:
            total = (
                tech_score * self.weight_person_tech
                + comp_score * self.weight_person_comp
                + light_score * self.weight_person_light
                + expr_score * self.weight_person_expr
            )
        else:
            total = (
                tech_score * self.weight_nonperson_tech
                + comp_score * self.weight_nonperson_comp
                + light_score * self.weight_nonperson_light
            )
        return round(max(0.0, min(100.0, total)), 2)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CullConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {}
        for k, v in data.items():
            if k in valid_fields:
                if k in ("supported_image_exts", "supported_raw_exts") and isinstance(v, list):
                    v = tuple(v)
                filtered[k] = v
        return cls(**filtered)
