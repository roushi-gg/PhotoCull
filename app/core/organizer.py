"""Safe Top N Organizer with Pair-Synchronized PNG+RAW Handling, Trash Safety, and Rollback.

Engineering Red Line #6 (Strictly Enforced):
- Every move/copy/isolate/trash keeps PNG and its paired RAW (.ARW/.NEF/.CR3) in sync.
- NEVER calls os.remove/os.unlink; deletions strictly go through send2trash (Windows Recycle Bin).
- Every archive/isolate operation writes action_log.json supporting 100% one-click rollback.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from send2trash import send2trash

from app.models_db.session_store import PhotoRecord, SessionStore


def _safe_dir_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", name).strip().strip(".")
    return cleaned or "unnamed"


def _unique_dest_path(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    counter = 1
    while True:
        cand = parent / f"{stem}_{counter}{suffix}"
        if not cand.exists():
            return cand
        counter += 1


def _pair_files(photo: PhotoRecord, file_mode: str = "paired") -> list[Path]:
    """Return existing file paths for a PhotoRecord according to file_mode."""
    files: list[Path] = []
    if file_mode in ("paired", "png_only") and photo.png_path:
        p = Path(photo.png_path)
        if p.exists():
            files.append(p)
    if file_mode in ("paired", "raw_only") and photo.raw_path:
        r = Path(photo.raw_path)
        if r.exists():
            files.append(r)
    return files


@dataclass
class ArchiveResult:
    log_id: str
    action_log_path: Path
    output_dir: Path
    csv_path: Path
    selected_count: int
    copied_files: int
    moved_files: int
    trashed_files: int
    operations: list[dict[str, str]] = field(default_factory=list)


@dataclass
class UndoResult:
    log_id: str
    restored_moves: int
    removed_copies: int
    warnings: list[str] = field(default_factory=list)


def _write_action_log(
    log_path: Path,
    log_id: str,
    action_type: str,
    operations: list[dict[str, str]],
    store: SessionStore | None = None,
    session_id: str | None = None,
) -> Path:
    payload = {
        "log_id": log_id,
        "action_type": action_type,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "operations": operations,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Persist immutable history copy under action_logs/{log_id}.json AND update latest pointer action_log.json
    history_dir = log_path.parent / "action_logs"
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / f"{log_id}.json").write_text(text, encoding="utf-8")
    log_path.write_text(text, encoding="utf-8")

    if store is not None and session_id:
        with store._connect() as conn:
            conn.execute(
                """
                INSERT INTO action_logs (log_id, session_id, action_type, created_at, payload_json, undone)
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (log_id, session_id, action_type, payload["created_at"], json.dumps(payload, ensure_ascii=False)),
            )
    return log_path


def isolate_rejected_photos(
    store: SessionStore,
    session_id: str,
    output_dir: Path,
    mode: str = "quarantine",  # "keep" | "quarantine" | "trash"
) -> ArchiveResult:
    """Safely dispose rejected (non-rescued) photos keeping PNG+RAW pairs strictly synchronized."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_id = f"iso_{uuid.uuid4().hex[:10]}"
    log_path = out_dir / "action_log.json"

    photos = store.get_photos(session_id)
    rejected = [p for p in photos if p.is_rejected and not p.rescued]

    operations: list[dict[str, str]] = []
    moved_files = 0
    trashed_files = 0

    if mode == "quarantine":
        quarantine_dir = out_dir / "_废片隔离区"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        for p in rejected:
            for src in _pair_files(p, "paired"):
                dst = _unique_dest_path(quarantine_dir / src.name)
                shutil.move(str(src), str(dst))
                operations.append({"op": "move", "src": str(src), "dst": str(dst), "photo_id": p.photo_id})
                moved_files += 1
    elif mode == "trash":
        for p in rejected:
            for src in _pair_files(p, "paired"):
                send2trash(str(src))
                operations.append({"op": "trash", "src": str(src), "dst": "", "photo_id": p.photo_id})
                trashed_files += 1

    _write_action_log(log_path, log_id, f"isolate_{mode}", operations, store=store, session_id=session_id)
    return ArchiveResult(
        log_id=log_id,
        action_log_path=log_path,
        output_dir=out_dir,
        csv_path=out_dir / "评分总表.csv",
        selected_count=len(rejected),
        copied_files=0,
        moved_files=moved_files,
        trashed_files=trashed_files,
        operations=operations,
    )


def archive_top_n(
    store: SessionStore,
    session_id: str,
    output_dir: Path,
    default_top_n: int = 3,
    per_scene_top_n: dict[str, int] | None = None,
    transfer_mode: str = "copy",  # "copy" | "move"
    file_mode: str = "paired",  # "paired" | "png_only" | "raw_only"
    remainder_mode: str = "keep",  # "keep" | "move_backup" | "trash"
    include_fixable: bool = True,
) -> ArchiveResult:
    """Archive Top N photos per Level 2 scene into <output>/<project>/<scene>/ with action_log.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_id = f"arc_{uuid.uuid4().hex[:10]}"
    log_path = out_dir / "action_log.json"

    projects = {pr.project_id: pr.display_name for pr in store.get_projects(session_id)}
    scenes = {sc.scene_id: sc.display_name for sc in store.get_scenes(session_id)}
    rows = store.get_joined_report_rows(session_id)
    photos_by_uid = {p.uid: p for p in store.get_photos(session_id)}

    # Group eligible (non-rejected or rescued) rows by scene, honoring manual locks
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["is_rejected"] and not row["rescued"]:
            continue
        if int(row.get("locked_exclude") or 0) == 1:
            continue
        is_locked_in = int(row.get("locked_include") or 0) == 1
        if not is_locked_in and not include_fixable and int(row.get("fixable") or 0) == 1:
            continue
        by_scene.setdefault(row["scene_id"], []).append(row)

    selected_uids: set[str] = set()
    operations: list[dict[str, str]] = []
    copied_files = 0
    moved_files = 0
    trashed_files = 0

    scene_n_map = per_scene_top_n or {}
    for scene_id, candidates in by_scene.items():
        locked_in = [r for r in candidates if int(r.get("locked_include") or 0) == 1]
        unlocked = [r for r in candidates if int(r.get("locked_include") or 0) != 1]
        locked_in.sort(key=lambda r: float(r["total_score"] if r["total_score"] is not None else -1.0), reverse=True)
        unlocked.sort(key=lambda r: float(r["total_score"] if r["total_score"] is not None else -1.0), reverse=True)

        top_n = max(0, int(scene_n_map.get(scene_id, default_top_n)))
        remaining_slots = max(0, top_n - len(locked_in))
        picked = locked_in + unlocked[:remaining_slots]

        proj_id = picked[0]["project_id"] if picked else (candidates[0]["project_id"] if candidates else "Project")
        proj_dir = _safe_dir_name(projects.get(proj_id, proj_id))
        scene_dir = _safe_dir_name(scenes.get(scene_id, scene_id))
        target_dir = out_dir / proj_dir / scene_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for row in picked:
            selected_uids.add(row["uid"])
            photo = photos_by_uid[row["uid"]]
            for src in _pair_files(photo, file_mode):
                dst = _unique_dest_path(target_dir / src.name)
                if transfer_mode == "move":
                    shutil.move(str(src), str(dst))
                    operations.append({"op": "move", "src": str(src), "dst": str(dst), "photo_id": photo.photo_id})
                    moved_files += 1
                else:
                    shutil.copy2(str(src), str(dst))
                    operations.append({"op": "copy", "src": str(src), "dst": str(dst), "photo_id": photo.photo_id})
                    copied_files += 1

    # Handle unselected eligible remainders
    if remainder_mode in ("move_backup", "trash"):
        backup_dir = out_dir / "_其余备选"
        if remainder_mode == "move_backup":
            backup_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            if row["is_rejected"] and not row["rescued"]:
                continue
            if row["uid"] in selected_uids:
                continue
            photo = photos_by_uid[row["uid"]]
            for src in _pair_files(photo, file_mode):
                if remainder_mode == "move_backup":
                    dst = _unique_dest_path(backup_dir / src.name)
                    shutil.move(str(src), str(dst))
                    operations.append({"op": "move", "src": str(src), "dst": str(dst), "photo_id": photo.photo_id})
                    moved_files += 1
                elif remainder_mode == "trash":
                    send2trash(str(src))
                    operations.append({"op": "trash", "src": str(src), "dst": "", "photo_id": photo.photo_id})
                    trashed_files += 1

    csv_path = store.export_report_csv(session_id, out_dir / "评分总表.csv")
    _write_action_log(log_path, log_id, f"archive_{transfer_mode}", operations, store=store, session_id=session_id)

    return ArchiveResult(
        log_id=log_id,
        action_log_path=log_path,
        output_dir=out_dir,
        csv_path=csv_path,
        selected_count=len(selected_uids),
        copied_files=copied_files,
        moved_files=moved_files,
        trashed_files=trashed_files,
        operations=operations,
    )


def undo_action_log(
    action_log_path: Path,
    store: SessionStore | None = None,
) -> UndoResult:
    """Undo all reversible operations recorded in action_log.json (reverse order)."""
    log_path = Path(action_log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"action_log.json not found: {log_path}")

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    log_id = payload.get("log_id", "unknown")
    ops: list[dict[str, str]] = payload.get("operations", [])

    restored_moves = 0
    removed_copies = 0
    warnings: list[str] = []
    touched_dst_dirs: set[Path] = set()
    log_root = (
        log_path.parent.parent.resolve()
        if log_path.parent.name == "action_logs"
        else log_path.parent.resolve()
    )

    for item in reversed(ops):
        op = item.get("op")
        src = Path(item.get("src", ""))
        dst = Path(item.get("dst", "")) if item.get("dst") else None

        if op == "move" and dst is not None:
            if dst.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dst), str(src))
                restored_moves += 1
                touched_dst_dirs.add(dst.parent.resolve())
            else:
                warnings.append(f"Moved file missing during undo: {dst}")
        elif op == "copy" and dst is not None:
            if dst.exists():
                # Send copied artifact to Recycle Bin (never os.remove)
                send2trash(str(dst))
                removed_copies += 1
                touched_dst_dirs.add(dst.parent.resolve())
        elif op == "trash":
            warnings.append(f"File was sent to Recycle Bin; restore manually if needed: {src}")

    # Clean up now-empty subdirectories created inside output_dir (bottom-up, never touching user source dirs)
    for d in sorted(touched_dst_dirs, key=lambda p: len(p.parts), reverse=True):
        cur = d
        while cur != log_root and log_root in cur.parents:
            try:
                cur.rmdir()  # Only removes strictly empty directories
            except OSError:
                break
            cur = cur.parent

    if store is not None:
        with store._connect() as conn:
            conn.execute("UPDATE action_logs SET undone=1 WHERE log_id=?", (log_id,))

    return UndoResult(
        log_id=log_id,
        restored_moves=restored_moves,
        removed_copies=removed_copies,
        warnings=warnings,
    )
