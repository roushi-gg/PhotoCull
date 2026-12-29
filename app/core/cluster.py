"""Layer 2: Level 1 Project time-gap splitting, ONNX CLIP visual embedding extraction,
Level 2 Scene clustering, and optional burst-duplicate tagging.

Strictly uses onnxruntime + scikit-learn + Pillow (ZERO PyTorch / CUDA).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.cluster import AgglomerativeClustering

from app.config import CullConfig
from app.core.image_io import load_pil_rgb
from app.models_db.session_store import PhotoRecord, ProjectRecord, SceneRecord

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def _preprocess_clip_image(path: Path, size: int = 224) -> np.ndarray:
    """Standard OpenAI CLIP preprocessing: shortest side -> 224 bicubic, center crop 224, normalize."""
    img = load_pil_rgb(path)
    try:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")
        if w < h:
            new_w = size
            new_h = max(size, int(round(h * (size / float(w)))))
        else:
            new_h = size
            new_w = max(size, int(round(w * (size / float(h)))))
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC
    finally:
        img.close()
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    arr = (arr - _CLIP_MEAN) / _CLIP_STD
    return np.ascontiguousarray(arr, dtype=np.float32)


class ClipVisualEncoder:
    """ONNXRuntime CLIP ViT-B/32 visual encoder producing L2-normalized 512-d embeddings."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"CLIP visual ONNX model not found: {self.model_path}. Run scripts/download_models.py first."
            )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Prefer output named 'image_embeds' (Xenova CLIP) or fallback to first 2D output
        output_names = [o.name for o in self.session.get_outputs()]
        if "image_embeds" in output_names:
            self.output_name = "image_embeds"
        else:
            chosen = output_names[0]
            for o in self.session.get_outputs():
                if len(o.shape) == 2:
                    chosen = o.name
                    break
            self.output_name = chosen

    def encode_paths(
        self,
        paths: list[Path],
        batch_size: int = 16,
        progress_cb: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Encode a list of preview image paths into [N, D] L2-normalized float32 vectors."""
        total = len(paths)
        if total == 0:
            return np.zeros((0, 512), dtype=np.float32)

        all_embeds: list[np.ndarray] = []
        processed = 0
        for start in range(0, total, batch_size):
            batch_paths = paths[start : start + batch_size]
            batch_tensors = np.stack([_preprocess_clip_image(p) for p in batch_paths], axis=0)
            outputs = self.session.run([self.output_name], {self.input_name: batch_tensors})
            emb = np.asarray(outputs[0], dtype=np.float32)
            if emb.ndim == 3:
                # Fallback if model returned pooled sequence [B, tokens, D]
                emb = emb[:, 0, :]
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            emb = emb / norms
            all_embeds.append(emb)
            processed += len(batch_paths)
            if progress_cb:
                progress_cb(processed, total, "clip_embed")

        return np.concatenate(all_embeds, axis=0)


def split_projects_by_time(
    photos: list[PhotoRecord],
    config: CullConfig,
) -> list[ProjectRecord]:
    """Level 1 grouping: split sorted photos into Projects whenever capture time gap > threshold."""
    if not photos:
        return []

    photos.sort(key=lambda p: (p.capture_timestamp, p.photo_id))
    gap_seconds = max(1.0, float(config.project_gap_minutes) * 60.0)

    buckets: list[list[PhotoRecord]] = [[photos[0]]]
    for p in photos[1:]:
        prev = buckets[-1][-1]
        if (p.capture_timestamp - prev.capture_timestamp) > gap_seconds:
            buckets.append([p])
        else:
            buckets[-1].append(p)

    projects: list[ProjectRecord] = []
    for idx, members in enumerate(buckets, start=1):
        project_id = f"Project_{idx:02d}"
        start_ts = members[0].capture_timestamp
        end_ts = members[-1].capture_timestamp
        start_dt = datetime.fromtimestamp(start_ts)
        end_dt = datetime.fromtimestamp(end_ts)

        date_part = start_dt.strftime("%Y%m%d")
        t_start = start_dt.strftime("%H%M")
        t_end = end_dt.strftime("%H%M")
        if t_start == t_end:
            display_name = f"{project_id}_{date_part}_{t_start}"
        else:
            display_name = f"{project_id}_{date_part}_{t_start}-{t_end}"

        for m in members:
            m.project_id = project_id

        projects.append(
            ProjectRecord(
                project_id=project_id,
                display_name=display_name,
                start_time=members[0].capture_time or start_dt.isoformat(timespec="seconds"),
                end_time=members[-1].capture_time or end_dt.isoformat(timespec="seconds"),
                photo_count=len(members),
            )
        )
    return projects


def _cluster_single_project(
    members: list[PhotoRecord],
    project_id: str,
    config: CullConfig,
) -> list[SceneRecord]:
    n = len(members)
    if n == 0:
        return []
    if n == 1:
        scene_id = f"{project_id}_Scene_01"
        members[0].scene_id = scene_id
        return [
            SceneRecord(
                scene_id=scene_id,
                project_id=project_id,
                display_name="Scene_01",
                photo_count=1,
            )
        ]

    # Build normalized visual embedding matrix
    embeds = np.stack([np.asarray(m.embedding, dtype=np.float32) for m in members], axis=0)
    norms = np.maximum(np.linalg.norm(embeds, axis=1, keepdims=True), 1e-12)
    embeds = embeds / norms

    cos_sim = np.clip(embeds @ embeds.T, -1.0, 1.0)
    cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
    np.fill_diagonal(cos_dist, 0.0)

    # Gentle temporal proximity factor within a project
    timestamps = np.array([m.capture_timestamp for m in members], dtype=np.float64)
    dt_minutes = np.abs(timestamps[:, None] - timestamps[None, :]) / 60.0
    time_dist = 1.0 - np.exp(-dt_minutes / max(1.0, float(config.cluster_time_scale_minutes)))
    w_t = max(0.0, min(0.5, float(config.cluster_time_weight)))
    combined_dist = (1.0 - w_t) * cos_dist + w_t * time_dist
    combined_dist = 0.5 * (combined_dist + combined_dist.T)
    np.fill_diagonal(combined_dist, 0.0)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=float(config.cluster_distance_threshold),
    )
    labels = clustering.fit_predict(combined_dist)

    # Group indices by raw label
    clusters: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        clusters.setdefault(int(lbl), []).append(idx)

    # Merge isolated singletons into nearest multi-photo cluster if reasonably close in visual space
    major_labels = [lbl for lbl, idxs in clusters.items() if len(idxs) >= config.cluster_min_scene_size]
    if major_labels:
        centroids: dict[int, np.ndarray] = {}
        for lbl in major_labels:
            c = np.mean(embeds[clusters[lbl]], axis=0)
            c = c / max(float(np.linalg.norm(c)), 1e-12)
            centroids[lbl] = c

        singleton_labels = [lbl for lbl, idxs in list(clusters.items()) if len(idxs) < config.cluster_min_scene_size]
        for s_lbl in singleton_labels:
            s_idx = clusters[s_lbl][0]
            s_emb = embeds[s_idx]
            best_lbl = None
            best_dist = 2.0
            for m_lbl, c_vec in centroids.items():
                d = float(1.0 - np.dot(s_emb, c_vec))
                if d < best_dist:
                    best_dist = d
                    best_lbl = m_lbl
            if best_lbl is not None and best_dist <= config.cluster_merge_singleton_threshold:
                clusters[best_lbl].append(s_idx)
                del clusters[s_lbl]

    # Sort scenes chronologically by earliest photo in each scene
    ordered_groups = sorted(
        clusters.values(),
        key=lambda idxs: min(members[i].capture_timestamp for i in idxs),
    )

    scenes: list[SceneRecord] = []
    has_multi = any(len(g) >= 2 for g in ordered_groups)
    for scene_num, idxs in enumerate(ordered_groups, start=1):
        scene_id = f"{project_id}_Scene_{scene_num:02d}"
        if has_multi and len(idxs) == 1:
            display_name = f"Scene_{scene_num:02d}_零散镜头"
        else:
            display_name = f"Scene_{scene_num:02d}"
        for i in idxs:
            members[i].scene_id = scene_id
        scenes.append(
            SceneRecord(
                scene_id=scene_id,
                project_id=project_id,
                display_name=display_name,
                photo_count=len(idxs),
            )
        )
    return scenes


def cluster_projects_and_scenes(
    photos: list[PhotoRecord],
    config: CullConfig,
    encoder: ClipVisualEncoder | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[list[ProjectRecord], list[SceneRecord]]:
    """Run Level 1 time-gap splitting + ONNX CLIP embedding + Level 2 visual scene clustering."""
    if not photos:
        return [], []

    projects = split_projects_by_time(photos, config)

    # Extract CLIP embeddings for photos missing them
    need_embed = [p for p in photos if p.embedding is None and p.preview_path]
    if need_embed:
        clip_encoder = encoder or ClipVisualEncoder(config.clip_model_path())
        paths = [Path(p.preview_path) for p in need_embed if p.preview_path]
        embeds = clip_encoder.encode_paths(paths, progress_cb=progress_cb)
        for p, emb in zip(need_embed, embeds):
            p.embedding = emb

    by_project: dict[str, list[PhotoRecord]] = {}
    for p in photos:
        by_project.setdefault(p.project_id, []).append(p)

    all_scenes: list[SceneRecord] = []
    for proj in projects:
        members = by_project.get(proj.project_id, [])
        proj_scenes = _cluster_single_project(members, proj.project_id, config)
        all_scenes.extend(proj_scenes)

    return projects, all_scenes


def detect_burst_duplicates(
    photos: list[PhotoRecord],
    config: CullConfig,
) -> int:
    """Optionally mark near-identical rapid burst shots (1-2s apart) within the same scene.

    Keeps the sharpest & most eyes-open frame in each burst group; tags others as 'burst_duplicate'.
    Returns number of photos newly tagged as burst duplicates.
    """
    if not config.enable_burst_dedup or not photos:
        return 0

    by_scene: dict[str, list[PhotoRecord]] = {}
    for p in photos:
        if not p.is_rejected and p.embedding is not None:
            by_scene.setdefault(p.scene_id, []).append(p)

    tagged_count = 0
    for _scene_id, members in by_scene.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m.capture_timestamp, m.photo_id))

        burst_groups: list[list[PhotoRecord]] = [[members[0]]]
        for p in members[1:]:
            prev = burst_groups[-1][-1]
            dt = p.capture_timestamp - prev.capture_timestamp
            sim = float(np.dot(p.embedding, prev.embedding))
            if dt <= config.burst_time_gap_seconds and sim >= config.burst_similarity_threshold:
                burst_groups[-1].append(p)
            else:
                burst_groups.append([p])

        for group in burst_groups:
            if len(group) < 2:
                continue

            def _keeper_rank(rec: PhotoRecord) -> tuple[int, float, float]:
                qm = rec.quality_metrics or {}
                blink = float(qm.get("max_eye_blink", 0.0))
                sharp = float(qm.get("subject_sharpness", 0.0))
                # Tiered eye openness avoids tiny blendshape jitter overriding sharpness
                if blink < 0.30:
                    eye_tier = 2
                elif blink < 0.50:
                    eye_tier = 1
                else:
                    eye_tier = 0
                return (eye_tier, sharp, -blink)

            best = max(group, key=_keeper_rank)
            for rec in group:
                if rec.uid != best.uid:
                    if "burst_duplicate" not in rec.reject_reasons:
                        rec.reject_reasons.append("burst_duplicate")
                        rec.reject_reasons.sort()
                        rec.is_rejected = True
                        rec.quality_metrics["burst_keeper_id"] = best.photo_id
                        tagged_count += 1

    return tagged_count
