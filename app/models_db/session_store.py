"""SQLite session persistence for PhotoCull.

Stores scan records, Level 1 projects, Level 2 scenes, quality inspection metrics,
unified Layer 3 PhotoScoreRecord rows (Path A/B/C), and archive action logs.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PhotoRecord:
    uid: str
    photo_id: str  # Short ID e.g. P001
    pair_status: str  # "paired" | "png_only" | "raw_only"
    png_path: str | None = None
    raw_path: str | None = None
    preview_path: str | None = None
    capture_time: str | None = None  # ISO8601 local/naive string
    capture_timestamp: float = 0.0
    exif_source: str = "mtime"  # "raw" | "image" | "mtime"
    preview_source: str = "image"  # "raw_thumb" | "raw_postprocess" | "image"
    exif_data: dict[str, Any] = field(default_factory=dict)
    width: int = 0
    height: int = 0
    project_id: str = ""
    scene_id: str = ""
    is_rejected: bool = False
    reject_reasons: list[str] = field(default_factory=list)
    rescued: bool = False
    has_face: bool = False
    face_count: int = 0
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None


@dataclass
class ProjectRecord:
    project_id: str
    display_name: str
    start_time: str
    end_time: str
    photo_count: int


@dataclass
class SceneRecord:
    scene_id: str
    project_id: str
    display_name: str
    photo_count: int
    median_sharpness: float = 0.0


@dataclass
class PhotoScoreRecord:
    """Unified Layer 3 scoring record across Path A (local), Path B (API), Path C (manual)."""

    uid: str
    photo_id: str
    source_path: str  # "local" | "api" | "manual"
    tech_score: float
    comp_score: float
    light_score: float
    expr_score: float  # -1 for non-person scenes
    total_score: float
    fixable: int = 0  # 0 or 1
    fix_tip: str = ""
    reason: str = ""
    locked_include: bool = False
    locked_exclude: bool = False


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    input_dir TEXT NOT NULL,
    output_dir TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'initialized'
);

CREATE TABLE IF NOT EXISTS projects (
    session_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    start_time TEXT,
    end_time TEXT,
    photo_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, project_id)
);

CREATE TABLE IF NOT EXISTS scenes (
    session_id TEXT NOT NULL,
    scene_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    photo_count INTEGER NOT NULL DEFAULT 0,
    median_sharpness REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (session_id, scene_id)
);

CREATE TABLE IF NOT EXISTS photos (
    uid TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    pair_status TEXT NOT NULL,
    png_path TEXT,
    raw_path TEXT,
    preview_path TEXT,
    capture_time TEXT,
    capture_timestamp REAL NOT NULL DEFAULT 0.0,
    exif_source TEXT NOT NULL DEFAULT 'mtime',
    preview_source TEXT NOT NULL DEFAULT 'image',
    exif_json TEXT NOT NULL DEFAULT '{}',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    project_id TEXT NOT NULL DEFAULT '',
    scene_id TEXT NOT NULL DEFAULT '',
    is_rejected INTEGER NOT NULL DEFAULT 0,
    reject_reasons_json TEXT NOT NULL DEFAULT '[]',
    rescued INTEGER NOT NULL DEFAULT 0,
    has_face INTEGER NOT NULL DEFAULT 0,
    face_count INTEGER NOT NULL DEFAULT 0,
    quality_metrics_json TEXT NOT NULL DEFAULT '{}',
    embedding_blob BLOB,
    UNIQUE(session_id, photo_id)
);

CREATE INDEX IF NOT EXISTS idx_photos_session_scene ON photos(session_id, project_id, scene_id);

CREATE TABLE IF NOT EXISTS scores (
    uid TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    source_path TEXT NOT NULL,
    tech_score REAL NOT NULL,
    comp_score REAL NOT NULL,
    light_score REAL NOT NULL,
    expr_score REAL NOT NULL,
    total_score REAL NOT NULL,
    fixable INTEGER NOT NULL DEFAULT 0,
    fix_tip TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    locked_include INTEGER NOT NULL DEFAULT 0,
    locked_exclude INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scores_session_total ON scores(session_id, total_score DESC);

CREATE TABLE IF NOT EXISTS action_logs (
    log_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    undone INTEGER NOT NULL DEFAULT 0
);
"""


class SessionStore:
    """SQLite-backed store for a PhotoCull workspace database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_session(
        self,
        session_id: str,
        input_dir: str,
        config_json: str,
        output_dir: str | None = None,
        status: str = "running",
    ) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, input_dir, output_dir, created_at, updated_at, config_json, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    input_dir=excluded.input_dir,
                    output_dir=COALESCE(excluded.output_dir, sessions.output_dir),
                    updated_at=excluded.updated_at,
                    config_json=excluded.config_json,
                    status=excluded.status
                """,
                (session_id, input_dir, output_dir, now, now, config_json, status),
            )

    def update_session_status(self, session_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET status=?, updated_at=? WHERE session_id=?",
                (status, _utc_now_iso(), session_id),
            )

    def save_projects(self, session_id: str, projects: list[ProjectRecord]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE session_id=?", (session_id,))
            conn.executemany(
                """
                INSERT INTO projects (session_id, project_id, display_name, start_time, end_time, photo_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (session_id, p.project_id, p.display_name, p.start_time, p.end_time, p.photo_count)
                    for p in projects
                ],
            )

    def save_scenes(self, session_id: str, scenes: list[SceneRecord]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM scenes WHERE session_id=?", (session_id,))
            conn.executemany(
                """
                INSERT INTO scenes (session_id, scene_id, project_id, display_name, photo_count, median_sharpness)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (session_id, s.scene_id, s.project_id, s.display_name, s.photo_count, s.median_sharpness)
                    for s in scenes
                ],
            )

    def upsert_photos(self, session_id: str, photos: list[PhotoRecord]) -> None:
        rows = []
        for p in photos:
            emb_blob = None
            if p.embedding is not None:
                emb_blob = np.asarray(p.embedding, dtype=np.float32).tobytes()
            rows.append(
                (
                    p.uid,
                    session_id,
                    p.photo_id,
                    p.pair_status,
                    p.png_path,
                    p.raw_path,
                    p.preview_path,
                    p.capture_time,
                    float(p.capture_timestamp),
                    p.exif_source,
                    p.preview_source,
                    json.dumps(p.exif_data, ensure_ascii=False),
                    int(p.width),
                    int(p.height),
                    p.project_id,
                    p.scene_id,
                    1 if p.is_rejected else 0,
                    json.dumps(p.reject_reasons, ensure_ascii=False),
                    1 if p.rescued else 0,
                    1 if p.has_face else 0,
                    int(p.face_count),
                    json.dumps(p.quality_metrics, ensure_ascii=False),
                    emb_blob,
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO photos (
                    uid, session_id, photo_id, pair_status, png_path, raw_path, preview_path,
                    capture_time, capture_timestamp, exif_source, preview_source, exif_json,
                    width, height, project_id, scene_id, is_rejected, reject_reasons_json,
                    rescued, has_face, face_count, quality_metrics_json, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(uid) DO UPDATE SET
                    photo_id=excluded.photo_id,
                    pair_status=excluded.pair_status,
                    png_path=excluded.png_path,
                    raw_path=excluded.raw_path,
                    preview_path=excluded.preview_path,
                    capture_time=excluded.capture_time,
                    capture_timestamp=excluded.capture_timestamp,
                    exif_source=excluded.exif_source,
                    preview_source=excluded.preview_source,
                    exif_json=excluded.exif_json,
                    width=excluded.width,
                    height=excluded.height,
                    project_id=excluded.project_id,
                    scene_id=excluded.scene_id,
                    is_rejected=excluded.is_rejected,
                    reject_reasons_json=excluded.reject_reasons_json,
                    rescued=excluded.rescued,
                    has_face=excluded.has_face,
                    face_count=excluded.face_count,
                    quality_metrics_json=excluded.quality_metrics_json,
                    embedding_blob=COALESCE(excluded.embedding_blob, photos.embedding_blob)
                """,
                rows,
            )

    def upsert_scores(self, session_id: str, scores: list[PhotoScoreRecord]) -> None:
        now = _utc_now_iso()
        rows = [
            (
                s.uid,
                session_id,
                s.photo_id,
                s.source_path,
                float(s.tech_score),
                float(s.comp_score),
                float(s.light_score),
                float(s.expr_score),
                float(s.total_score),
                int(s.fixable),
                s.fix_tip,
                s.reason,
                1 if s.locked_include else 0,
                1 if s.locked_exclude else 0,
                now,
            )
            for s in scores
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO scores (
                    uid, session_id, photo_id, source_path, tech_score, comp_score, light_score,
                    expr_score, total_score, fixable, fix_tip, reason, locked_include, locked_exclude,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(uid) DO UPDATE SET
                    source_path=excluded.source_path,
                    tech_score=excluded.tech_score,
                    comp_score=excluded.comp_score,
                    light_score=excluded.light_score,
                    expr_score=excluded.expr_score,
                    total_score=excluded.total_score,
                    fixable=excluded.fixable,
                    fix_tip=excluded.fix_tip,
                    reason=excluded.reason,
                    locked_include=excluded.locked_include,
                    locked_exclude=excluded.locked_exclude,
                    updated_at=excluded.updated_at
                """,
                rows,
            )

    def get_photos(self, session_id: str, include_embeddings: bool = False) -> list[PhotoRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM photos WHERE session_id=? ORDER BY capture_timestamp ASC, photo_id ASC",
                (session_id,),
            ).fetchall()
        result: list[PhotoRecord] = []
        for r in rows:
            emb = None
            if include_embeddings and r["embedding_blob"] is not None:
                emb = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
            result.append(
                PhotoRecord(
                    uid=r["uid"],
                    photo_id=r["photo_id"],
                    pair_status=r["pair_status"],
                    png_path=r["png_path"],
                    raw_path=r["raw_path"],
                    preview_path=r["preview_path"],
                    capture_time=r["capture_time"],
                    capture_timestamp=float(r["capture_timestamp"]),
                    exif_source=r["exif_source"],
                    preview_source=r["preview_source"],
                    exif_data=json.loads(r["exif_json"] or "{}"),
                    width=int(r["width"]),
                    height=int(r["height"]),
                    project_id=r["project_id"],
                    scene_id=r["scene_id"],
                    is_rejected=bool(r["is_rejected"]),
                    reject_reasons=json.loads(r["reject_reasons_json"] or "[]"),
                    rescued=bool(r["rescued"]),
                    has_face=bool(r["has_face"]),
                    face_count=int(r["face_count"]),
                    quality_metrics=json.loads(r["quality_metrics_json"] or "{}"),
                    embedding=emb,
                )
            )
        return result

    def get_projects(self, session_id: str) -> list[ProjectRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects WHERE session_id=? ORDER BY project_id ASC",
                (session_id,),
            ).fetchall()
        return [
            ProjectRecord(
                project_id=r["project_id"],
                display_name=r["display_name"],
                start_time=r["start_time"] or "",
                end_time=r["end_time"] or "",
                photo_count=int(r["photo_count"]),
            )
            for r in rows
        ]

    def get_scenes(self, session_id: str) -> list[SceneRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scenes WHERE session_id=? ORDER BY project_id ASC, scene_id ASC",
                (session_id,),
            ).fetchall()
        return [
            SceneRecord(
                scene_id=r["scene_id"],
                project_id=r["project_id"],
                display_name=r["display_name"],
                photo_count=int(r["photo_count"]),
                median_sharpness=float(r["median_sharpness"]),
            )
            for r in rows
        ]

    def get_joined_report_rows(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.photo_id,
                    p.uid,
                    p.project_id,
                    COALESCE(pr.display_name, p.project_id) AS project_name,
                    p.scene_id,
                    COALESCE(sc.display_name, p.scene_id) AS scene_name,
                    p.pair_status,
                    p.png_path,
                    p.raw_path,
                    p.capture_time,
                    p.exif_source,
                    p.preview_source,
                    p.has_face,
                    p.face_count,
                    p.is_rejected,
                    p.reject_reasons_json,
                    p.rescued,
                    p.quality_metrics_json,
                    s.source_path,
                    s.tech_score,
                    s.comp_score,
                    s.light_score,
                    s.expr_score,
                    s.total_score,
                    s.fixable,
                    s.fix_tip,
                    s.reason,
                    COALESCE(s.locked_include, 0) AS locked_include,
                    COALESCE(s.locked_exclude, 0) AS locked_exclude
                FROM photos p
                LEFT JOIN projects pr ON pr.session_id = p.session_id AND pr.project_id = p.project_id
                LEFT JOIN scenes sc ON sc.session_id = p.session_id AND sc.scene_id = p.scene_id
                LEFT JOIN scores s ON s.uid = p.uid
                WHERE p.session_id = ?
                ORDER BY p.project_id ASC, p.scene_id ASC, p.is_rejected ASC, COALESCE(s.total_score, -1) DESC, p.photo_id ASC
                """,
                (session_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["reject_reasons"] = json.loads(item.pop("reject_reasons_json") or "[]")
            item["quality_metrics"] = json.loads(item.pop("quality_metrics_json") or "{}")
            out.append(item)
        return out

    def export_report_csv(self, session_id: str, csv_path: Path) -> Path:
        """Export full photo quality & score table to UTF-8-SIG CSV (Excel-friendly on Windows)."""
        rows = self.get_joined_report_rows(session_id)
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "photo_id",
            "project_id",
            "project_name",
            "scene_id",
            "scene_name",
            "pair_status",
            "png_path",
            "raw_path",
            "capture_time",
            "exif_source",
            "preview_source",
            "has_face",
            "face_count",
            "is_rejected",
            "reject_reasons",
            "subject_sharpness",
            "sharpness_region",
            "max_eye_blink",
            "source_path",
            "tech_score",
            "comp_score",
            "light_score",
            "expr_score",
            "total_score",
            "fixable",
            "fix_tip",
            "reason",
        ]
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                qm = row.get("quality_metrics") or {}
                writer.writerow(
                    {
                        "photo_id": row["photo_id"],
                        "project_id": row["project_id"],
                        "project_name": row["project_name"],
                        "scene_id": row["scene_id"],
                        "scene_name": row["scene_name"],
                        "pair_status": row["pair_status"],
                        "png_path": row["png_path"] or "",
                        "raw_path": row["raw_path"] or "",
                        "capture_time": row["capture_time"] or "",
                        "exif_source": row["exif_source"],
                        "preview_source": row["preview_source"],
                        "has_face": int(bool(row["has_face"])),
                        "face_count": int(row["face_count"]),
                        "is_rejected": int(bool(row["is_rejected"])),
                        "reject_reasons": ";".join(row["reject_reasons"]),
                        "subject_sharpness": round(float(qm.get("subject_sharpness", 0.0)), 2),
                        "sharpness_region": qm.get("sharpness_region", ""),
                        "max_eye_blink": round(float(qm.get("max_eye_blink", 0.0)), 3),
                        "source_path": row["source_path"] or "",
                        "tech_score": row["tech_score"] if row["tech_score"] is not None else "",
                        "comp_score": row["comp_score"] if row["comp_score"] is not None else "",
                        "light_score": row["light_score"] if row["light_score"] is not None else "",
                        "expr_score": row["expr_score"] if row["expr_score"] is not None else "",
                        "total_score": row["total_score"] if row["total_score"] is not None else "",
                        "fixable": row["fixable"] if row["fixable"] is not None else 0,
                        "fix_tip": row["fix_tip"] or "",
                        "reason": row["reason"] or "",
                    }
                )
        return csv_path
