"""Layer 3 - Path A: Pure Local Rule-Based Scorer (100% offline fallback).

Produces unified PhotoScoreRecord rows adhering strictly to docs/03 dynamic weights:
- Person scene     : tech*0.20 + comp*0.30 + light*0.15 + expr*0.35
- Non-person scene : tech*0.30 + comp*0.45 + light*0.25  (expr_score = -1)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.config import CullConfig
from app.core.image_io import load_cv2_bgr
from app.models_db.session_store import PhotoRecord, PhotoScoreRecord

ProgressCallback = Callable[[int, int, str], None]


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _estimate_horizon_tilt_deg(gray: np.ndarray) -> float:
    """Estimate dominant near-horizontal tilt angle (degrees, signed) via HoughLinesP."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 60, 160)
    min_len = max(40, int(w * 0.14))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_len,
        maxLineGap=15,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if abs(angle) <= 10.0:
            length = math.hypot(dx, dy)
            angles.append(angle)
            weights.append(length)

    if not angles or sum(weights) < w * 0.25:
        return 0.0

    # Weighted median-like mean around dominant horizontal lines
    w_arr = np.asarray(weights, dtype=np.float64)
    a_arr = np.asarray(angles, dtype=np.float64)
    return float(np.sum(a_arr * w_arr) / np.sum(w_arr))


def _score_technical(photo: PhotoRecord, scene_median_sharpness: float) -> float:
    qm = photo.quality_metrics or {}
    sharpness = float(qm.get("subject_sharpness", 0.0))
    dark_ratio = float(qm.get("dark_ratio", 0.0))
    bright_ratio = float(qm.get("bright_ratio", 0.0))
    mean_luma = float(qm.get("mean_luma", 128.0))
    std_luma = float(qm.get("std_luma", 45.0))

    # Smooth log mapping for sharpness: ~45 -> 58, ~120 -> 78, ~300 -> 92, ~600+ -> 98
    sharp_score = _clamp(22.0 * math.log1p(max(0.0, sharpness) / 10.0) + 18.0, 0.0, 100.0)
    if scene_median_sharpness > 0 and sharpness > 0:
        ratio = sharpness / scene_median_sharpness
        if ratio < 0.5:
            sharp_score -= (0.5 - ratio) * 35.0
        elif ratio > 1.15:
            sharp_score += min(6.0, (ratio - 1.15) * 8.0)
    sharp_score = _clamp(sharp_score)

    # Exposure technical score
    exp_score = 100.0
    exp_score -= min(55.0, dark_ratio * 130.0)
    exp_score -= min(55.0, bright_ratio * 150.0)
    if mean_luma < 65.0:
        exp_score -= (65.0 - mean_luma) * 0.6
    elif mean_luma > 200.0:
        exp_score -= (mean_luma - 200.0) * 0.8
    if std_luma < 22.0:
        exp_score -= (22.0 - std_luma) * 0.9
    exp_score = _clamp(exp_score)

    return round(_clamp(0.65 * sharp_score + 0.35 * exp_score), 2)


def _score_lighting_and_color(bgr: np.ndarray, photo: PhotoRecord) -> float:
    h, w = bgr.shape[:2]
    qm = photo.quality_metrics or {}
    subject_boxes = qm.get("subject_boxes") or []

    if subject_boxes:
        x1, y1, x2, y2 = [int(v) for v in subject_boxes[0]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, max(x1 + 2, x2)), min(h, max(y1 + 2, y2))
        roi = bgr[y1:y2, x1:x2]
    else:
        roi = bgr[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]

    if roi.size == 0:
        roi = bgr

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    roi_mean = float(np.mean(roi_gray))

    # 1. Subject brightness adequacy (ideal range 95..175)
    score = 92.0
    if roi_mean < 95.0:
        score -= min(35.0, (95.0 - roi_mean) * 0.55)
    elif roi_mean > 175.0:
        score -= min(35.0, (roi_mean - 175.0) * 0.65)

    # 2. Left-right illumination balance on subject (detect harsh split lighting / 阴阳脸)
    rw = roi_gray.shape[1]
    if rw >= 8:
        left_mean = float(np.mean(roi_gray[:, : rw // 2]))
        right_mean = float(np.mean(roi_gray[:, rw // 2 :]))
        asym = abs(left_mean - right_mean)
        if asym > 18.0:
            score -= min(22.0, (asym - 18.0) * 0.55)

    # 3. White-balance neutrality via CIELAB a* and b* channels
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_dev = abs(float(np.mean(lab[:, :, 1])) - 128.0)
    b_dev = abs(float(np.mean(lab[:, :, 2])) - 128.0)
    color_cast = math.hypot(a_dev, b_dev)
    if color_cast > 12.0:
        score -= min(20.0, (color_cast - 12.0) * 0.8)

    # Exposure clipping penalty carryover
    dark_ratio = float(qm.get("dark_ratio", 0.0))
    bright_ratio = float(qm.get("bright_ratio", 0.0))
    if dark_ratio > 0.20:
        score -= min(18.0, (dark_ratio - 0.20) * 50.0)
    if bright_ratio > 0.15:
        score -= min(18.0, (bright_ratio - 0.15) * 60.0)

    return round(_clamp(score), 2)


def _score_composition(
    gray: np.ndarray,
    photo: PhotoRecord,
) -> tuple[float, int, str]:
    """Evaluate subject balance, headroom, framing proportion, and horizon tilt."""
    h, w = gray.shape[:2]
    qm = photo.quality_metrics or {}
    faces = qm.get("faces") or []
    yolo_boxes = qm.get("yolo_boxes") or []

    score = 88.0
    fixable = 0
    fix_tips: list[str] = []

    # 1. Horizon tilt check
    tilt = _estimate_horizon_tilt_deg(gray)
    abs_tilt = abs(tilt)
    if 1.2 <= abs_tilt <= 4.5:
        score -= min(14.0, abs_tilt * 3.0)
        fixable = 1
        direction = "左旋" if tilt > 0 else "右旋"
        fix_tips.append(f"{direction}{abs_tilt:.1f}度校平")
    elif abs_tilt > 4.5:
        score -= min(24.0, 12.0 + (abs_tilt - 4.5) * 2.5)

    # 2. Subject positioning & proportion
    anchors = [
        (1.0 / 3.0, 1.0 / 3.0),
        (2.0 / 3.0, 1.0 / 3.0),
        (0.5, 1.0 / 3.0),
        (0.5, 0.45),
    ]

    if faces:
        main_face = faces[0]
        cx, cy = float(main_face["center_norm"][0]), float(main_face["center_norm"][1])
        area_ratio = float(main_face["area_ratio"])
        x1, y1, x2, y2 = main_face["bbox"]

        # Proximity to dignified work-photo framing anchors (upper-center / rule of thirds)
        min_dist = min(math.hypot(cx - ax, cy - ay) for ax, ay in anchors)
        if min_dist > 0.18:
            score -= min(18.0, (min_dist - 0.18) * 45.0)
        else:
            score += min(5.0, (0.18 - min_dist) * 25.0)

        # Cut-off head / tight edge check
        top_margin = y1 / float(max(1, h))
        left_margin = x1 / float(max(1, w))
        right_margin = (w - x2) / float(max(1, w))
        if top_margin < 0.015:
            score -= 22.0  # Head cut off at top
        elif top_margin > 0.48:
            score -= 10.0
            fixable = 1
            fix_tips.append("适当裁去上方过多留白")

        if left_margin < 0.01 or right_margin < 0.01:
            score -= 18.0  # Face cut at side edge

        # Subject proportion check
        if area_ratio < 0.006:
            score -= 10.0
            if fixable == 0:
                fixable = 1
                fix_tips.append("二次构图裁剪突出主体")
        elif area_ratio > 0.45:
            score -= 8.0
    elif yolo_boxes:
        main_box = yolo_boxes[0]
        x1, y1, x2, y2 = main_box["bbox"]
        cx = ((x1 + x2) / 2.0) / float(max(1, w))
        cy = ((y1 + y2) / 2.0) / float(max(1, h))
        area_ratio = float(main_box["area_ratio"])
        min_dist = min(math.hypot(cx - ax, cy - ay) for ax, ay in anchors)
        if min_dist > 0.22:
            score -= min(15.0, (min_dist - 0.22) * 35.0)
        if area_ratio < 0.04:
            score -= 8.0
            fixable = 1
            fix_tips.append("裁剪边缘多余留白")
    else:
        # Empty venue / architecture: evaluate visual gradient centroid balance
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        total_mag = float(np.sum(mag))
        if total_mag > 1e-3:
            ys, xs = np.indices(gray.shape)
            cx = float(np.sum(xs * mag) / total_mag) / float(max(1, w))
            cy = float(np.sum(ys * mag) / total_mag) / float(max(1, h))
            center_offset = math.hypot(cx - 0.5, cy - 0.5)
            if center_offset > 0.18:
                score -= min(14.0, (center_offset - 0.18) * 35.0)

    tip_str = "并".join(fix_tips[:2])[:15] if fixable else ""
    return round(_clamp(score), 2), fixable, tip_str


def _score_expression(photo: PhotoRecord, config: CullConfig) -> float:
    """Compute expression & dignity score (0-100), or -1 if photo has no faces."""
    qm = photo.quality_metrics or {}
    faces = qm.get("faces") or []
    if not photo.has_face or not faces:
        return -1.0

    primary = [f for f in faces if f["area_ratio"] >= config.primary_face_min_area_ratio][
        : config.primary_face_max_count
    ]
    if not primary:
        return -1.0
    targets = primary

    face_scores: list[float] = []
    for f in targets:
        blink = max(float(f.get("eye_blink_left", 0.0)), float(f.get("eye_blink_right", 0.0)))
        smile = float(f.get("smile_score", 0.0))
        jaw_open = float(f.get("jaw_open", 0.0))

        # Dignified neutral or friendly smile starts high (86)
        s = 86.0

        # Eye openness (critical red line in work photography)
        if blink > config.eye_blink_threshold:
            s = min(s, 52.0 - (blink - config.eye_blink_threshold) * 70.0)
        elif blink > 0.35:
            s -= (blink - 0.35) * 45.0
        else:
            s += (0.35 - blink) * 14.0  # Up to +4.9 for bright open eyes

        # Natural smile bonus (moderate smile is great; dignified serious expression not penalized)
        if 0.15 <= smile <= 0.80:
            s += min(9.0, (smile - 0.15) * 16.0)

        # Awkward wide-open mouth penalty (mid-sentence shout/yawn)
        if jaw_open > 0.40:
            s -= min(35.0, (jaw_open - 0.40) * 65.0)
        elif jaw_open > 0.25:
            s -= (jaw_open - 0.25) * 20.0

        face_scores.append(_clamp(s))

    # Weight primary largest face higher if two primary faces exist
    if len(face_scores) == 2:
        final = face_scores[0] * 0.65 + face_scores[1] * 0.35
    else:
        final = face_scores[0]
    return round(_clamp(final), 2)


def _build_local_reason(
    photo: PhotoRecord,
    tech: float,
    comp: float,
    light: float,
    expr: float,
) -> str:
    if photo.reject_reasons:
        label_map = {
            "underexposed": "严重欠曝",
            "overexposed": "严重过曝",
            "blurry": "主体模糊",
            "eyes_closed": "主人物闭眼",
            "burst_duplicate": "连拍重复",
        }
        tags = "、".join(label_map.get(r, r) for r in photo.reject_reasons)
        return f"初筛标记：{tags}"
    parts = []
    if tech >= 80:
        parts.append("主体清晰")
    if expr >= 85:
        parts.append("人物神态自然")
    elif expr < 0:
        parts.append("无人物空镜")
    if comp >= 85:
        parts.append("构图端正")
    if light >= 82:
        parts.append("光影均匀")
    return "，".join(parts) if parts else "本地规则基础评分"


class LocalRuleScorer:
    """Path A offline scorer computing unified PhotoScoreRecord entries."""

    def __init__(self, config: CullConfig) -> None:
        self.config = config

    def score_photo(
        self,
        photo: PhotoRecord,
        scene_median_sharpness: float = 0.0,
    ) -> PhotoScoreRecord:
        tech = _score_technical(photo, scene_median_sharpness)
        expr = _score_expression(photo, self.config)

        if photo.preview_path and Path(photo.preview_path).exists():
            bgr = load_cv2_bgr(Path(photo.preview_path))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            light = _score_lighting_and_color(bgr, photo)
            comp, fixable, fix_tip = _score_composition(gray, photo)
        else:
            light = 70.0
            comp, fixable, fix_tip = 70.0, 0, ""

        total = self.config.compute_weighted_total(tech, comp, light, expr)
        reason = _build_local_reason(photo, tech, comp, light, expr)

        return PhotoScoreRecord(
            uid=photo.uid,
            photo_id=photo.photo_id,
            source_path="local",
            tech_score=tech,
            comp_score=comp,
            light_score=light,
            expr_score=expr,
            total_score=total,
            fixable=fixable,
            fix_tip=fix_tip,
            reason=reason,
        )

    def score_batch(
        self,
        photos: list[PhotoRecord],
        scene_medians: dict[str, float] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> list[PhotoScoreRecord]:
        medians = scene_medians or {}
        results: list[PhotoScoreRecord] = []
        total = len(photos)
        for idx, photo in enumerate(photos, start=1):
            rec = self.score_photo(photo, scene_median_sharpness=medians.get(photo.scene_id, 0.0))
            results.append(rec)
            if progress_cb:
                progress_cb(idx, total, "score_local")
        return results
