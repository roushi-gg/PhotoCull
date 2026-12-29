"""FastAPI REST + SSE routes for PhotoCull Desktop GUI (Phase 3)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.config import CullConfig
from app.core.cluster import ClipVisualEncoder, cluster_projects_and_scenes, detect_burst_duplicates
from app.core.contact_sheet import PATH_C_PROMPT_TEMPLATE, export_contact_sheets
from app.core.organizer import archive_top_n, isolate_rejected_photos, undo_action_log
from app.core.quality import QualityInspector, apply_scene_relative_blur_check
from app.core.result_parser import merge_llm_results_into_store
from app.core.scanner import scan_directory
from app.core.scorer_api import ApiScorerConfig, OpenAIVisionScorer, test_api_connection
from app.core.scorer_local import LocalRuleScorer
from app.models_db.session_store import SessionStore

router = APIRouter(prefix="/api")


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.session_id: str | None = None
        self.input_dir: str = ""
        self.output_dir: str = ""
        self.db_path: Path | None = None
        self.store: SessionStore | None = None
        self.config: CullConfig = CullConfig()
        self.running: bool = False
        self.stage: str = "idle"
        self.message: str = "等待开始"
        self.current: int = 0
        self.total: int = 0
        self.error: str | None = None
        self.last_export_dir: str | None = None
        self.last_action_log: str | None = None

    def set_progress(self, stage: str, current: int, total: int, message: str) -> None:
        with self.lock:
            self.stage = stage
            self.current = current
            self.total = total
            self.message = message

    def snapshot_progress(self) -> dict[str, Any]:
        with self.lock:
            pct = int(round((self.current / self.total) * 100)) if self.total > 0 else 0
            return {
                "running": self.running,
                "stage": self.stage,
                "current": self.current,
                "total": self.total,
                "percent": max(0, min(100, pct)),
                "message": self.message,
                "error": self.error,
                "session_id": self.session_id,
                "output_dir": self.output_dir,
            }


STATE = AppState()


class StartTaskRequest(BaseModel):
    input_dir: str
    output_dir: str | None = None
    recursive: bool = False
    gap_minutes: float = 120.0
    cluster_threshold: float = 0.28
    enable_burst_dedup: bool = True


class RescueRequest(BaseModel):
    rescued: bool = True


class LockRequest(BaseModel):
    locked_include: bool = False
    locked_exclude: bool = False


class DisposeRejectsRequest(BaseModel):
    mode: str = "quarantine"  # "keep" | "quarantine" | "trash"


class ExportContactSheetRequest(BaseModel):
    grid_cols: int = 3
    grid_rows: int = 3
    batch_limit: int = 10
    include_rejected: bool = False


class ParseResultsRequest(BaseModel):
    raw_text: str
    source_path: str = "manual"


class ArchiveRequest(BaseModel):
    default_top_n: int = 3
    per_scene_top_n: dict[str, int] | None = None
    transfer_mode: str = "copy"  # "copy" | "move"
    file_mode: str = "paired"  # "paired" | "png_only" | "raw_only"
    remainder_mode: str = "keep"  # "keep" | "move_backup" | "trash"
    include_fixable: bool = True


class ApiScorerRequest(BaseModel):
    base_url: str
    api_key: str = ""
    model_name: str
    consent_upload: bool = False
    temperature: float = 0.15
    max_concurrency: int = 2
    grid_cols: int = 3
    grid_rows: int = 3
    skip_already_scored: bool = True


def _run_pipeline_bg(req: StartTaskRequest) -> None:
    try:
        in_dir = Path(req.input_dir).resolve()
        if not in_dir.exists() or not in_dir.is_dir():
            raise FileNotFoundError(f"输入目录不存在: {in_dir}")

        out_dir = Path(req.output_dir).resolve() if req.output_dir else (in_dir / "_photocull_output")
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = CullConfig(
            recursive=req.recursive,
            project_gap_minutes=req.gap_minutes,
            cluster_distance_threshold=req.cluster_threshold,
            enable_burst_dedup=req.enable_burst_dedup,
        )
        sid = uuid.uuid4().hex[:12]
        db_path = out_dir / "photocull_session.db"
        store = SessionStore(db_path)
        store.upsert_session(sid, str(in_dir), cfg.to_json(), output_dir=str(out_dir), status="scanning")

        with STATE.lock:
            STATE.session_id = sid
            STATE.input_dir = str(in_dir)
            STATE.output_dir = str(out_dir)
            STATE.db_path = db_path
            STATE.store = store
            STATE.config = cfg

        def _scan_cb(cur: int, tot: int, _st: str) -> None:
            STATE.set_progress("scan", cur, tot, f"扫描与抽图 {cur}/{tot}")

        STATE.set_progress("scan", 0, 1, "正在扫描目录与配对 PNG+RAW...")
        photos = scan_directory(in_dir, cfg, cache_dir=out_dir / cfg.cache_dir_name, progress_cb=_scan_cb)
        if not photos:
            store.update_session_status(sid, "empty")
            store.export_report_csv(sid, out_dir / "评分总表.csv")
            STATE.set_progress("done", 1, 1, "未发现可处理的图片文件")
            return

        def _q_cb(cur: int, tot: int, _st: str) -> None:
            STATE.set_progress("quality", cur, tot, f"本地视觉质检 {cur}/{tot}")

        STATE.set_progress("quality", 0, len(photos), "正在检测曝光、清晰度与闭眼...")
        with QualityInspector(cfg) as inspector:
            inspector.inspect_batch(photos, progress_cb=_q_cb)

        def _c_cb(cur: int, tot: int, _st: str) -> None:
            STATE.set_progress("cluster", cur, tot, f"CLIP 视觉特征提取 {cur}/{tot}")

        STATE.set_progress("cluster", 0, len(photos), "正在划分项目与二级场景...")
        encoder = ClipVisualEncoder(cfg.clip_model_path())
        projects, scenes = cluster_projects_and_scenes(photos, cfg, encoder=encoder, progress_cb=_c_cb)
        apply_scene_relative_blur_check(photos, scenes, cfg)
        detect_burst_duplicates(photos, cfg)

        def _s_cb(cur: int, tot: int, _st: str) -> None:
            STATE.set_progress("score", cur, tot, f"本地基础评分 {cur}/{tot}")

        scene_medians = {s.scene_id: s.median_sharpness for s in scenes}
        scores = LocalRuleScorer(cfg).score_batch(photos, scene_medians=scene_medians, progress_cb=_s_cb)

        store.save_projects(sid, projects)
        store.save_scenes(sid, scenes)
        store.upsert_photos(sid, photos)
        store.upsert_scores(sid, scores)
        store.update_session_status(sid, "completed")
        store.export_report_csv(sid, out_dir / "评分总表.csv")

        STATE.set_progress("done", len(photos), len(photos), f"完成：共 {len(photos)} 组照片")
    except Exception as exc:
        with STATE.lock:
            STATE.error = str(exc)
            STATE.stage = "error"
            STATE.message = f"任务失败: {exc}"
            if STATE.store and STATE.session_id:
                try:
                    STATE.store.update_session_status(STATE.session_id, "failed")
                except Exception:
                    pass
    finally:
        with STATE.lock:
            STATE.running = False


def _require_session() -> tuple[SessionStore, str, Path, CullConfig]:
    with STATE.lock:
        if not STATE.store or not STATE.session_id or not STATE.output_dir:
            raise HTTPException(status_code=400, detail="尚未运行初筛任务")
        return STATE.store, STATE.session_id, Path(STATE.output_dir), STATE.config


@router.post("/tasks/start")
def start_task(req: StartTaskRequest) -> dict[str, Any]:
    with STATE.lock:
        if STATE.running:
            raise HTTPException(status_code=409, detail="已有任务正在运行")
        STATE.running = True
        STATE.error = None
        STATE.stage = "starting"
        STATE.current = 0
        STATE.total = 0
        STATE.message = "正在启动流水线..."
    t = threading.Thread(target=_run_pipeline_bg, args=(req,), daemon=True)
    t.start()
    return {"ok": True, "message": "已启动"}


@router.get("/tasks/progress")
def get_progress() -> dict[str, Any]:
    return STATE.snapshot_progress()


@router.get("/tasks/stream")
async def stream_progress() -> StreamingResponse:
    async def event_gen():
        while True:
            snap = STATE.snapshot_progress()
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if not snap["running"] and snap["stage"] in ("done", "error", "idle"):
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/session")
def get_session() -> dict[str, Any]:
    with STATE.lock:
        if not STATE.store or not STATE.session_id:
            return {"loaded": False, "projects": [], "scenes": [], "rows": [], "prompt_template": PATH_C_PROMPT_TEMPLATE}
        store = STATE.store
        sid = STATE.session_id
        out_dir = STATE.output_dir
        last_export = STATE.last_export_dir
        last_log = STATE.last_action_log

    projects = [p.__dict__ for p in store.get_projects(sid)]
    scenes = [s.__dict__ for s in store.get_scenes(sid)]
    rows = store.get_joined_report_rows(sid)
    return {
        "loaded": True,
        "session_id": sid,
        "output_dir": out_dir,
        "last_export_dir": last_export,
        "last_action_log": last_log,
        "projects": projects,
        "scenes": scenes,
        "rows": rows,
        "prompt_template": PATH_C_PROMPT_TEMPLATE,
    }


@router.get("/preview/{uid}")
def get_preview(uid: str) -> FileResponse:
    store, sid, _out_dir, _cfg = _require_session()
    with store._connect() as conn:
        row = conn.execute("SELECT preview_path FROM photos WHERE session_id=? AND uid=?", (sid, uid)).fetchone()
    if not row or not row["preview_path"]:
        raise HTTPException(status_code=404, detail="预览图不存在")
    p = Path(row["preview_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="预览缓存文件丢失")
    return FileResponse(str(p), media_type="image/jpeg")


@router.post("/photos/{uid}/rescue")
def rescue_photo(uid: str, req: RescueRequest) -> dict[str, Any]:
    store, sid, _out_dir, _cfg = _require_session()
    with store._connect() as conn:
        conn.execute(
            "UPDATE photos SET rescued=? WHERE session_id=? AND uid=?",
            (1 if req.rescued else 0, sid, uid),
        )
    return {"ok": True, "uid": uid, "rescued": req.rescued}


@router.post("/photos/{uid}/lock")
def lock_photo(uid: str, req: LockRequest) -> dict[str, Any]:
    store, sid, _out_dir, _cfg = _require_session()
    with store._connect() as conn:
        conn.execute(
            "UPDATE scores SET locked_include=?, locked_exclude=? WHERE session_id=? AND uid=?",
            (1 if req.locked_include else 0, 1 if req.locked_exclude else 0, sid, uid),
        )
    return {"ok": True, "uid": uid}


@router.post("/rejects/dispose")
def dispose_rejects(req: DisposeRejectsRequest) -> dict[str, Any]:
    store, sid, out_dir, _cfg = _require_session()
    if req.mode not in ("keep", "quarantine", "trash"):
        raise HTTPException(status_code=400, detail="无效处置模式")
    res = isolate_rejected_photos(store, sid, out_dir, mode=req.mode)
    with STATE.lock:
        STATE.last_action_log = str(res.action_log_path)
    return {
        "ok": True,
        "log_id": res.log_id,
        "selected_count": res.selected_count,
        "moved_files": res.moved_files,
        "trashed_files": res.trashed_files,
        "action_log_path": str(res.action_log_path),
    }


@router.post("/contact-sheet/export")
def export_sheets(req: ExportContactSheetRequest) -> dict[str, Any]:
    store, sid, out_dir, _cfg = _require_session()
    photos = store.get_photos(sid)
    scenes = store.get_scenes(sid)
    sheet_dir = out_dir / "contact_sheets"
    res = export_contact_sheets(
        photos=photos,
        output_dir=sheet_dir,
        scenes=scenes,
        grid_cols=req.grid_cols,
        grid_rows=req.grid_rows,
        batch_limit=req.batch_limit,
        include_rejected=req.include_rejected,
    )
    with STATE.lock:
        STATE.last_export_dir = str(res.output_dir)
    return {
        "ok": True,
        "output_dir": str(res.output_dir),
        "prompt_path": str(res.prompt_path),
        "mapping_path": str(res.mapping_path),
        "total_candidates": res.total_candidates,
        "total_sheets": res.total_sheets,
        "batch_count": res.batch_count,
        "prompt_text": res.prompt_text,
    }


@router.post("/contact-sheet/open")
def open_export_dir() -> dict[str, Any]:
    with STATE.lock:
        target = STATE.last_export_dir or STATE.output_dir
    if not target or not Path(target).exists():
        raise HTTPException(status_code=404, detail="拼图目录尚不存在")
    if hasattr(os, "startfile"):
        os.startfile(target)
    return {"ok": True, "path": target}


@router.post("/results/parse")
def parse_results(req: ParseResultsRequest) -> dict[str, Any]:
    store, sid, _out_dir, cfg = _require_session()
    res = merge_llm_results_into_store(
        raw_text=req.raw_text,
        store=store,
        session_id=sid,
        config=cfg,
        source_path=req.source_path,
    )
    return {
        "ok": True,
        "detected_format": res.detected_format,
        "parsed_count": res.parsed_count,
        "matched_count": res.matched_count,
        "updated_count": res.updated_count,
        "missing_ids": res.missing_ids,
        "unknown_ids": res.unknown_ids,
        "unrecognized_lines": res.unrecognized_lines,
    }


@router.post("/archive/execute")
def execute_archive(req: ArchiveRequest) -> dict[str, Any]:
    store, sid, out_dir, _cfg = _require_session()
    res = archive_top_n(
        store=store,
        session_id=sid,
        output_dir=out_dir / "archived",
        default_top_n=req.default_top_n,
        per_scene_top_n=req.per_scene_top_n,
        transfer_mode=req.transfer_mode,
        file_mode=req.file_mode,
        remainder_mode=req.remainder_mode,
        include_fixable=req.include_fixable,
    )
    with STATE.lock:
        STATE.last_action_log = str(res.action_log_path)
    return {
        "ok": True,
        "log_id": res.log_id,
        "output_dir": str(res.output_dir),
        "csv_path": str(res.csv_path),
        "selected_count": res.selected_count,
        "copied_files": res.copied_files,
        "moved_files": res.moved_files,
        "trashed_files": res.trashed_files,
        "action_log_path": str(res.action_log_path),
    }


@router.post("/archive/undo")
def undo_last_archive() -> dict[str, Any]:
    store, _sid, _out_dir, _cfg = _require_session()
    with STATE.lock:
        log_path_str = STATE.last_action_log
    if not log_path_str or not Path(log_path_str).exists():
        raise HTTPException(status_code=404, detail="没有可撤销的操作日志")
    res = undo_action_log(Path(log_path_str), store=store)
    return {
        "ok": True,
        "log_id": res.log_id,
        "restored_moves": res.restored_moves,
        "removed_copies": res.removed_copies,
        "warnings": res.warnings,
    }


@router.post("/scorer-api/test")
def api_scorer_test(req: ApiScorerRequest) -> dict[str, Any]:
    if not req.consent_upload:
        raise HTTPException(status_code=400, detail="请先显式勾选隐私授权复选框，确认允许向该接口发起请求")
    api_cfg = ApiScorerConfig(
        base_url=req.base_url,
        api_key=req.api_key,
        model_name=req.model_name,
        consent_upload=req.consent_upload,
        temperature=req.temperature,
    )
    try:
        return test_api_connection(api_cfg)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"接口连通性测试失败: {exc}") from exc


@router.post("/scorer-api/run")
def api_scorer_run(req: ApiScorerRequest) -> dict[str, Any]:
    if not req.consent_upload:
        raise HTTPException(status_code=400, detail="未勾选上传授权，已禁止发送任何照片拼图数据")
    store, sid, out_dir, cfg = _require_session()

    api_cfg = ApiScorerConfig(
        base_url=req.base_url,
        api_key=req.api_key,
        model_name=req.model_name,
        consent_upload=req.consent_upload,
        temperature=req.temperature,
        max_concurrency=req.max_concurrency,
        skip_already_scored=req.skip_already_scored,
    )
    scorer = OpenAIVisionScorer(api_cfg=api_cfg, cull_cfg=cfg)
    res = scorer.score_session(
        store=store,
        session_id=sid,
        work_dir=out_dir,
        grid_cols=req.grid_cols,
        grid_rows=req.grid_rows,
    )
    store.export_report_csv(sid, out_dir / "评分总表.csv")
    return {
        "ok": True,
        "total_sheets": res.total_sheets,
        "completed_sheets": res.completed_sheets,
        "partial_sheets": res.partial_sheets,
        "partial_sheet_details": res.partial_sheet_details,
        "skipped_sheets": res.skipped_sheets,
        "failed_sheets": res.failed_sheets,
        "matched_photos": res.matched_photos,
        "missing_ids": res.missing_ids,
        "errors": res.errors,
    }
