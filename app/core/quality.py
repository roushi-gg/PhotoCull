"""Layer 1 + Layer 2 quality inspection:
- Exposure anomaly detection (overexposed / underexposed via grayscale histogram)
- New MediaPipe Tasks FaceLandmarker (model_asset_buffer, blendshapes for eye blink & expression)
- Subject-aware sharpness detection (face ROI +15% -> YOLO11n ONNX subject ROI -> center 60% fallback)
  to prevent false positives on shallow-DOF bokeh portraits.
- Scene-relative blur refinement post-clustering.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from app.config import CullConfig
from app.core.image_io import load_cv2_bgr
from app.models_db.session_store import PhotoRecord, SceneRecord

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


def compute_exposure_metrics(gray: np.ndarray, config: CullConfig) -> dict[str, Any]:
    """Evaluate histogram dark/bright clipping ratios on grayscale image."""
    dark_ratio = float(np.mean(gray < config.dark_pixel_threshold))
    bright_ratio = float(np.mean(gray > config.bright_pixel_threshold))
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    return {
        "dark_ratio": round(dark_ratio, 4),
        "bright_ratio": round(bright_ratio, 4),
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "is_underexposed": dark_ratio > config.underexposed_ratio,
        "is_overexposed": bright_ratio > config.overexposed_ratio,
    }


def compute_roi_sharpness(gray: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> dict[str, float]:
    """Compute Laplacian variance + Tenengrad gradient energy on the given ROI."""
    h, w = gray.shape[:2]
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(x1 + 1, min(w, int(x2)))
        y2 = max(y1 + 1, min(h, int(y2)))
        roi = gray[y1:y2, x1:x2]
    else:
        roi = gray

    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        roi = gray

    roi_f = roi.astype(np.float64)
    lap = cv2.Laplacian(roi_f, cv2.CV_64F)
    lap_var = float(lap.var())

    gx = cv2.Sobel(roi_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_f, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # Combined score balancing high-frequency detail (Laplacian) and edge gradient energy (Tenengrad)
    combined = 0.6 * lap_var + 0.4 * (tenengrad / 10.0)
    return {
        "lap_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "sharpness": round(combined, 2),
    }


def expand_bbox(
    bbox: tuple[int, int, int, int],
    expand_ratio: float,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    dx = int(round(bw * expand_ratio))
    dy = int(round(bh * expand_ratio))
    return (
        max(0, x1 - dx),
        max(0, y1 - dy),
        min(img_w, x2 + dx),
        min(img_h, y2 + dy),
    )


class YoloSubjectDetector:
    """Lightweight pure-ONNXRuntime YOLO11n detector (ZERO PyTorch / ultralytics dependency)."""

    def __init__(self, model_path: Path, conf_threshold: float = 0.30, iou_threshold: float = 0.45) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO11n ONNX model not found: {self.model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Usually [1, 3, 640, 640]
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640

    def _letterbox(self, rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = rgb.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w = (self.input_w - nw) // 2
        pad_h = (self.input_h - nh) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # NCHW
        return np.ascontiguousarray(blob), scale, pad_w, pad_h

    def detect(self, rgb: np.ndarray) -> list[dict[str, Any]]:
        """Return list of salient subject boxes sorted by salience score."""
        h, w = rgb.shape[:2]
        blob, scale, pad_w, pad_h = self._letterbox(rgb)
        outputs = self.session.run(None, {self.input_name: blob})
        preds = outputs[0]
        if preds.ndim == 3:
            preds = preds[0]
        # Ultralytics YOLO11 ONNX typically outputs [84, 8400]; handle [8400, 84] too
        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T  # -> [N, 4 + num_classes]

        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert cx,cy,bw,bh in 640 space to x1,y1,bw,bh in original image pixels
        cx = (boxes_xywh[:, 0] - pad_w) / scale
        cy = (boxes_xywh[:, 1] - pad_h) / scale
        bw = boxes_xywh[:, 2] / scale
        bh = boxes_xywh[:, 3] / scale
        x1 = np.clip(cx - bw / 2.0, 0, w - 1)
        y1 = np.clip(cy - bh / 2.0, 0, h - 1)
        x2 = np.clip(cx + bw / 2.0, 1, w)
        y2 = np.clip(cy + bh / 2.0, 1, h)

        nms_boxes = [[int(a), int(b), max(1, int(c - a)), max(1, int(d - b))] for a, b, c, d in zip(x1, y1, x2, y2)]
        nms_scores = [float(s) for s in confidences]
        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []

        frame_area = float(max(1, w * h))
        results: list[dict[str, Any]] = []
        for idx in np.asarray(indices).flatten():
            bx, by, box_w, box_h = nms_boxes[int(idx)]
            area_ratio = (box_w * box_h) / frame_area
            if area_ratio < 0.008:
                continue
            conf = float(nms_scores[int(idx)])
            cls_id = int(class_ids[int(idx)])
            # Prioritize person (COCO cls 0) slightly for work/event photography
            person_boost = 1.25 if cls_id == 0 else 1.0
            salience = conf * (area_ratio ** 0.35) * person_boost
            results.append(
                {
                    "bbox": [bx, by, min(w, bx + box_w), min(h, by + box_h)],
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "area_ratio": round(area_ratio, 4),
                    "salience": round(salience, 4),
                }
            )

        results.sort(key=lambda d: d["salience"], reverse=True)
        return results


# MediaPipe 478-landmark indices for Eye Aspect Ratio (EAR)
_LEFT_EYE_EAR = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_EAR = (362, 385, 387, 263, 373, 380)


def _compute_eye_ear(landmarks: list[Any], indices: tuple[int, int, int, int, int, int], w: int, h: int) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 MediaPipe eye contour landmarks."""
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]

    def _dist(a: Any, b: Any) -> float:
        return float(np.hypot((a.x - b.x) * w, (a.y - b.y) * h))

    horiz = _dist(p1, p4)
    if horiz <= 1e-4:
        return 0.35
    vert = 0.5 * (_dist(p2, p6) + _dist(p3, p5))
    return round(vert / horiz, 4)


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


def _dedup_faces_nms(faces: list[dict[str, Any]], iou_threshold: float = 0.30) -> list[dict[str, Any]]:
    """Deduplicate overlapping face detections via bbox IoU NMS."""
    if len(faces) <= 1:
        return faces
    ordered = sorted(faces, key=lambda f: f.get("area_ratio", 0.0), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        if any(_bbox_iou(cand["bbox"], k["bbox"]) > iou_threshold for k in kept):
            continue
        kept.append(cand)
    return kept


class QualityInspector:
    """Reusable Layer 1 + Layer 2 quality inspector holding MediaPipe Tasks + YOLO11n sessions."""

    def __init__(self, config: CullConfig) -> None:
        self.config = config
        face_model = config.face_model_path()
        if not face_model.exists():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model missing: {face_model}. Run scripts/download_models.py first."
            )

        # Red Line #4 + Windows Unicode path safety: load bytes via Python and pass model_asset_buffer
        model_bytes = face_model.read_bytes()
        # Use num_faces=2 on full-frame fallback (avoids MediaPipe 1.5.0 hallucinated faces at num_faces=10)
        options_multi = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=2,
            min_face_detection_confidence=config.face_detection_confidence,
            min_face_presence_confidence=config.face_detection_confidence,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(options_multi)

        # Single-face landmarker for per-person YOLO crops (eliminates hallucinated dup faces & boosts small faces)
        options_single = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.30,
            min_face_presence_confidence=0.30,
        )
        self.face_landmarker_single = mp_vision.FaceLandmarker.create_from_options(options_single)

        yolo_path = config.yolo_model_path()
        self.yolo_detector: YoloSubjectDetector | None = None
        if yolo_path.exists():
            self.yolo_detector = YoloSubjectDetector(
                yolo_path,
                conf_threshold=config.yolo_conf_threshold,
                iou_threshold=config.yolo_iou_threshold,
            )
        else:
            logger.warning("YOLO11n model not found at %s; non-face sharpness will use center 60%%.", yolo_path)

    def close(self) -> None:
        for attr in ("face_landmarker", "face_landmarker_single"):
            inst = getattr(self, attr, None)
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def __enter__(self) -> "QualityInspector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _run_landmarker_on_crop(
        self,
        rgb: np.ndarray,
        offset_x: int,
        offset_y: int,
        full_w: int,
        full_h: int,
        landmarker: Any,
        upscale_min_side: int = 0,
    ) -> list[dict[str, Any]]:
        ch, cw = rgb.shape[:2]
        if ch < 16 or cw < 16:
            return []
        work = rgb
        if upscale_min_side > 0 and min(cw, ch) < upscale_min_side:
            scale = upscale_min_side / float(min(cw, ch))
            new_w = max(1, int(round(cw * scale)))
            new_h = max(1, int(round(ch * scale)))
            work = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        wh, ww = work.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(work))
        result = landmarker.detect(mp_image)
        if not result.face_landmarks:
            return []

        frame_area = float(max(1, full_w * full_h))
        blendshapes_list = result.face_blendshapes or []
        faces: list[dict[str, Any]] = []

        for idx, landmarks in enumerate(result.face_landmarks):
            xs = [offset_x + lm.x * cw for lm in landmarks]
            ys = [offset_y + lm.y * ch for lm in landmarks]
            x1 = max(0, int(min(xs)))
            y1 = max(0, int(min(ys)))
            x2 = min(full_w, int(max(xs)))
            y2 = min(full_h, int(max(ys)))
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            # Sanity check: reject degenerate/extreme sliver boxes
            aspect = bw / float(bh)
            if aspect < 0.4 or aspect > 2.2:
                continue
            area_ratio = (bw * bh) / frame_area

            bs_map: dict[str, float] = {}
            if idx < len(blendshapes_list):
                for cat in blendshapes_list[idx]:
                    bs_map[cat.category_name] = float(cat.score)

            blink_l = bs_map.get("eyeBlinkLeft", 0.0)
            blink_r = bs_map.get("eyeBlinkRight", 0.0)
            smile_l = bs_map.get("mouthSmileLeft", 0.0)
            smile_r = bs_map.get("mouthSmileRight", 0.0)
            jaw_open = bs_map.get("jawOpen", 0.0)
            ear_l = _compute_eye_ear(landmarks, _LEFT_EYE_EAR, ww, wh)
            ear_r = _compute_eye_ear(landmarks, _RIGHT_EYE_EAR, ww, wh)

            faces.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(area_ratio, 5),
                    "center_norm": [
                        round(((x1 + x2) / 2.0) / full_w, 4),
                        round(((y1 + y2) / 2.0) / full_h, 4),
                    ],
                    "eye_blink_left": round(blink_l, 4),
                    "eye_blink_right": round(blink_r, 4),
                    "max_eye_blink": round(max(blink_l, blink_r), 4),
                    "ear_left": ear_l,
                    "ear_right": ear_r,
                    "min_ear": round(min(ear_l, ear_r), 4),
                    "smile_score": round(0.5 * (smile_l + smile_r), 4),
                    "jaw_open": round(jaw_open, 4),
                }
            )
        return faces

    def _detect_faces(self, rgb: np.ndarray, yolo_boxes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        h, w = rgb.shape[:2]
        faces: list[dict[str, Any]] = []

        # Stage 1: If YOLO found person boxes, run single-face Landmarker on each upper-body crop
        # (Solves P0-01 hallucinated dup faces & P1-02 small faces in wide group shots)
        person_boxes = [b for b in (yolo_boxes or []) if b.get("class_id") == 0]
        if person_boxes:
            for pb in person_boxes[:10]:
                bx1, by1, bx2, by2 = pb["bbox"]
                bw = max(1, bx2 - bx1)
                bh = max(1, by2 - by1)
                # Head/upper body ROI with gentle padding
                pad_x = int(bw * 0.15)
                cx1 = max(0, bx1 - pad_x)
                cy1 = max(0, by1 - int(bh * 0.08))
                cx2 = min(w, bx2 + pad_x)
                cy2 = min(h, by1 + int(bh * 0.60))
                if cx2 - cx1 >= 24 and cy2 - cy1 >= 24:
                    crop = rgb[cy1:cy2, cx1:cx2]
                    found = self._run_landmarker_on_crop(
                        crop,
                        offset_x=cx1,
                        offset_y=cy1,
                        full_w=w,
                        full_h=h,
                        landmarker=self.face_landmarker_single,
                        upscale_min_side=320,
                    )
                    faces.extend(found)

        # Stage 2: Full-frame fallback when no faces found via YOLO person crops (e.g. tight close-ups)
        if not faces:
            faces = self._run_landmarker_on_crop(
                rgb,
                offset_x=0,
                offset_y=0,
                full_w=w,
                full_h=h,
                landmarker=self.face_landmarker,
                upscale_min_side=0,
            )

        faces = _dedup_faces_nms(faces, iou_threshold=0.30)
        faces.sort(key=lambda f: f["area_ratio"], reverse=True)
        return faces

    def inspect_photo(self, photo: PhotoRecord) -> PhotoRecord:
        """Run exposure, MediaPipe face/eye-blink (blendshapes + EAR), and subject-aware sharpness inspection."""
        if not photo.preview_path or not Path(photo.preview_path).exists():
            logger.warning("Missing preview for %s", photo.photo_id)
            return photo

        bgr = load_cv2_bgr(Path(photo.preview_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        reject_reasons: list[str] = []

        # 1. Exposure check (Layer 1)
        exposure = compute_exposure_metrics(gray, self.config)
        if exposure["is_underexposed"]:
            reject_reasons.append("underexposed")
        if exposure["is_overexposed"]:
            reject_reasons.append("overexposed")

        # 2. YOLO11n subject detection (also feeds two-stage face detection)
        yolo_boxes: list[dict[str, Any]] = []
        if self.yolo_detector is not None and not (exposure["is_underexposed"] and exposure["is_overexposed"]):
            yolo_boxes = self.yolo_detector.detect(rgb)

        # 3. Two-stage face detection & dual-cue eye blink (Layer 2 - MediaPipe Tasks API)
        faces = self._detect_faces(rgb, yolo_boxes=yolo_boxes)
        primary_faces = [
            f for f in faces if f["area_ratio"] >= self.config.primary_face_min_area_ratio
        ][: self.config.primary_face_max_count]

        has_face = len(faces) > 0
        max_eye_blink = 0.0
        eyes_closed = False
        for pf in primary_faces:
            bl = pf["eye_blink_left"]
            br = pf["eye_blink_right"]
            bmax = max(bl, br)
            bmean = 0.5 * (bl + br)
            min_ear = pf.get("min_ear", 0.35)
            max_eye_blink = max(max_eye_blink, bmax)
            # Dual-cue check: strict blink threshold OR moderate blink backed by low EAR / bilateral closure
            if bmax > self.config.eye_blink_threshold or (
                bmax > 0.52 and (bmean > 0.55 or min_ear < 0.19)
            ):
                eyes_closed = True

        if eyes_closed:
            reject_reasons.append("eyes_closed")

        # 4. Subject-aware sharpness (Red Line #5 - Anti-bokeh false positive)
        whole_sharp = compute_roi_sharpness(gray, None)
        subject_boxes_used: list[list[int]] = []

        if primary_faces:
            sharpness_region = "face"
            face_scores: list[dict[str, float]] = []
            for pf in primary_faces:
                exp_box = expand_bbox(
                    tuple(pf["bbox"]),
                    self.config.face_crop_expand_ratio,
                    w,
                    h,
                )
                subject_boxes_used.append(list(exp_box))
                face_scores.append(compute_roi_sharpness(gray, exp_box))
            best_sharp = max(face_scores, key=lambda d: d["sharpness"])
            subject_sharp = best_sharp
        elif faces:
            sharpness_region = "face_small"
            exp_box = expand_bbox(tuple(faces[0]["bbox"]), self.config.face_crop_expand_ratio, w, h)
            subject_boxes_used.append(list(exp_box))
            subject_sharp = compute_roi_sharpness(gray, exp_box)
        else:
            if yolo_boxes:
                sharpness_region = "yolo_subject"
                top_boxes = yolo_boxes[:2]
                box_scores = []
                for yb in top_boxes:
                    bb = tuple(yb["bbox"])
                    subject_boxes_used.append(list(bb))
                    box_scores.append(compute_roi_sharpness(gray, bb))
                subject_sharp = max(box_scores, key=lambda d: d["sharpness"])
            else:
                sharpness_region = "center_60"
                cx1, cy1 = int(w * 0.2), int(h * 0.2)
                cx2, cy2 = int(w * 0.8), int(h * 0.8)
                subject_boxes_used.append([cx1, cy1, cx2, cy2])
                subject_sharp = compute_roi_sharpness(gray, (cx1, cy1, cx2, cy2))

        if subject_sharp["sharpness"] < self.config.sharpness_abs_min:
            reject_reasons.append("blurry")

        # Update record
        photo.has_face = has_face
        photo.face_count = len(faces)
        photo.reject_reasons = sorted(set(reject_reasons))
        photo.is_rejected = len(photo.reject_reasons) > 0
        photo.quality_metrics = {
            **exposure,
            "sharpness_region": sharpness_region,
            "subject_sharpness": subject_sharp["sharpness"],
            "subject_lap_var": subject_sharp["lap_var"],
            "subject_tenengrad": subject_sharp["tenengrad"],
            "whole_img_sharpness": whole_sharp["sharpness"],
            "subject_boxes": subject_boxes_used,
            "faces": faces,
            "primary_face_count": len(primary_faces),
            "max_eye_blink": round(max_eye_blink, 4),
            "yolo_boxes": yolo_boxes[:5],
        }
        return photo

    def inspect_batch(
        self,
        photos: list[PhotoRecord],
        progress_cb: ProgressCallback | None = None,
    ) -> list[PhotoRecord]:
        total = len(photos)
        for idx, photo in enumerate(photos, start=1):
            self.inspect_photo(photo)
            if progress_cb:
                progress_cb(idx, total, "quality")
        return photos


def apply_scene_relative_blur_check(
    photos: list[PhotoRecord],
    scenes: list[SceneRecord],
    config: CullConfig,
) -> None:
    """Apply scene-relative blur detection (docs/02: < 35% of scene median sharpness).

    Guarded by sharpness_safe_ceiling so genuinely crisp photos in ultra-sharp scenes
    are never falsely eliminated.
    """
    scene_map = {s.scene_id: s for s in scenes}
    by_scene: dict[str, list[PhotoRecord]] = {}
    for p in photos:
        by_scene.setdefault(p.scene_id, []).append(p)

    for scene_id, members in by_scene.items():
        sharp_vals = [
            float(m.quality_metrics.get("subject_sharpness", 0.0))
            for m in members
            if "underexposed" not in m.reject_reasons and "overexposed" not in m.reject_reasons
        ]
        if not sharp_vals:
            continue
        median_sharp = float(np.median(sharp_vals))
        if scene_id in scene_map:
            scene_map[scene_id].median_sharpness = round(median_sharp, 2)

        if len(sharp_vals) < 3 or median_sharp <= 0:
            continue

        rel_cutoff = median_sharp * config.sharpness_scene_rel_ratio
        for m in members:
            val = float(m.quality_metrics.get("subject_sharpness", 0.0))
            if val < rel_cutoff and val < config.sharpness_safe_ceiling:
                if "blurry" not in m.reject_reasons:
                    m.reject_reasons.append("blurry")
                    m.reject_reasons.sort()
                    m.is_rejected = True
                    m.quality_metrics["blur_trigger"] = "scene_relative"
