"""Layer 3 - Path B: OpenAI-Compatible Vision API Concurrent Scorer.

Follows docs/02, docs/03 §3.2, and Engineering Red Line #7:
- Strictly requires explicit user consent (consent_upload=True) before ANY network call.
- Compatible with OpenAI /chat/completions endpoints (cloud APIs and local Ollama/vLLM).
- Sends 1 scene-isolated contact sheet JPEG (Base64) per request with temperature=0.15.
- Supports concurrent rate-limited requests, retries with exponential backoff, and
  checkpoint/resume (skips sheets whose photo_ids are already scored with source_path='api').
"""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from app.config import CullConfig
from app.core.contact_sheet import ExportedSheet, export_contact_sheets
from app.core.result_parser import merge_llm_results_into_store
from app.models_db.session_store import SessionStore

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]

PATH_B_SYSTEM_PROMPT = """你是一位经验丰富的政企宣传主管与新闻活动摄影编辑。
请严格按照【政务/企业新闻通稿与内部宣传标准】（非艺术摄影标准）对网格拼图中每一张带左上角短编号（如 P001、P002）的照片进行横向对比和量化打分。

打分维度（每项 0-100 整数）：
1. comp_score（构图分）：主体重心稳健、无切头切脸、背景会标/横幅完整、无话筒/水瓶/柱子挡脸、边缘无杂物。
2. light_score（光影分）：主体面部曝光均匀自然、无严重过曝死黑或明显偏色。
3. expr_score（表情体面分）：核心人物是否睁眼、姿态是否端庄沉稳或自然微笑；闭眼/张大嘴/歪嘴/翻白眼必须给低分（<60）；完全无人物空镜填 -1。

可微调修复标记：
- fixable：主体好但存在轻微歪斜、边缘路人或画面略松，简单裁剪/旋转可救活填 1，否则填 0。
- fix_tip：fixable=1 时不超过 15 字写出具体微调建议，否则留空。

严格输出要求：
1. 必须覆盖拼图中每一个编号，不可遗漏或编造。
2. 严格返回纯 CSV 文本，禁止输出开场白、解释或结束语。第一行为固定表头，英文逗号分隔，文字中勿含英文逗号：
photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason"""


@dataclass
class ApiScorerConfig:
    base_url: str
    api_key: str
    model_name: str
    consent_upload: bool = False
    temperature: float = 0.15
    max_concurrency: int = 2
    timeout_seconds: float = 90.0
    max_retries: int = 3
    skip_already_scored: bool = True


@dataclass
class ApiBatchResult:
    total_sheets: int
    completed_sheets: int
    skipped_sheets: int
    failed_sheets: int
    matched_photos: int
    partial_sheets: int = 0
    partial_sheet_details: list[dict[str, Any]] = field(default_factory=list)
    missing_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


def _encode_image_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _enforce_consent(api_cfg: ApiScorerConfig) -> None:
    if not api_cfg.consent_upload:
        raise PermissionError(
            "未获得用户显式勾选授权（consent_upload=False），已禁止发起任何外部 API 网络请求。"
        )
    if not api_cfg.base_url.strip():
        raise ValueError("API Base URL 不能为空")
    if not api_cfg.model_name.strip():
        raise ValueError("模型名称（model_name）不能为空")


async def test_api_connection_async(
    api_cfg: ApiScorerConfig,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Send a minimal text-only ping to verify OpenAI-compatible API connectivity."""
    _enforce_consent(api_cfg)
    endpoint = _normalize_chat_url(api_cfg.base_url)
    headers = {"Content-Type": "application/json"}
    if api_cfg.api_key.strip():
        headers["Authorization"] = f"Bearer {api_cfg.api_key.strip()}"

    payload = {
        "model": api_cfg.model_name.strip(),
        "temperature": 0.1,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with OK."}],
    }
    async with httpx.AsyncClient(timeout=min(20.0, api_cfg.timeout_seconds), transport=transport) as client:
        resp = await client.post(endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    content = ""
    choices = data.get("choices") or []
    if choices:
        content = str(choices[0].get("message", {}).get("content", "")).strip()
    return {"ok": True, "endpoint": endpoint, "model": api_cfg.model_name, "reply": content[:60]}


def test_api_connection(api_cfg: ApiScorerConfig) -> dict[str, Any]:
    return asyncio.run(test_api_connection_async(api_cfg))


class OpenAIVisionScorer:
    """Path B async concurrent vision scorer with retry, rate limiting, and checkpoint resume."""

    def __init__(
        self,
        api_cfg: ApiScorerConfig,
        cull_cfg: CullConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_cfg = api_cfg
        self.cull_cfg = cull_cfg
        self.transport = transport

    async def _score_single_sheet(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        sheet: ExportedSheet,
    ) -> tuple[ExportedSheet, str]:
        endpoint = _normalize_chat_url(self.api_cfg.base_url)
        headers = {"Content-Type": "application/json"}
        if self.api_cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {self.api_cfg.api_key.strip()}"

        data_url = _encode_image_data_url(Path(sheet.sheet_path))
        id_list_str = ", ".join(sheet.photo_ids)
        user_text = (
            f"请对这张网格拼图中的所有照片进行评分，必须完整覆盖以下编号：{id_list_str}。"
            f"直接输出纯 CSV，不要任何多余文字。"
        )
        payload = {
            "model": self.api_cfg.model_name.strip(),
            "temperature": max(0.0, min(0.3, float(self.api_cfg.temperature))),
            "messages": [
                {"role": "system", "content": PATH_B_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }

        last_err: Exception | None = None
        async with sem:
            for attempt in range(1, max(1, self.api_cfg.max_retries) + 1):
                try:
                    resp = await client.post(endpoint, headers=headers, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"Transient HTTP {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    if resp.status_code >= 400:
                        detail = resp.text[:200]
                        try:
                            err_json = resp.json()
                            if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                                detail = str(err_json["error"].get("message", detail))
                        except Exception:
                            pass
                        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise ValueError("API 返回缺少 choices 字段")
                    content = choices[0].get("message", {}).get("content", "")
                    if isinstance(content, list):
                        content = "\n".join(
                            str(part.get("text", "")) for part in content if isinstance(part, dict)
                        )
                    return sheet, str(content)
                except RuntimeError:
                    # Non-retryable client error (e.g. 400/401/403/404): fail immediately
                    raise
                except Exception as exc:
                    last_err = exc
                    if attempt < self.api_cfg.max_retries:
                        backoff = min(8.0, 0.5 * (2 ** (attempt - 1)))
                        await asyncio.sleep(backoff)
                    else:
                        break
        raise RuntimeError(f"拼图 {Path(sheet.sheet_path).name} 评分失败: {last_err}")

    async def score_session_async(
        self,
        store: SessionStore,
        session_id: str,
        work_dir: Path,
        grid_cols: int = 3,
        grid_rows: int = 3,
        progress_cb: ProgressCallback | None = None,
    ) -> ApiBatchResult:
        """Export scene-isolated contact sheets and score them concurrently with resume support."""
        _enforce_consent(self.api_cfg)

        photos = store.get_photos(session_id)
        scenes = store.get_scenes(session_id)
        export_res = export_contact_sheets(
            photos=photos,
            output_dir=Path(work_dir) / "api_contact_sheets",
            scenes=scenes,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            batch_limit=9999,
            include_rejected=False,
        )

        # Checkpoint: check which photo_ids already have source_path='api' scores
        already_scored: set[str] = set()
        if self.api_cfg.skip_already_scored:
            with store._connect() as conn:
                for r in conn.execute(
                    "SELECT photo_id FROM scores WHERE session_id=? AND source_path='api'",
                    (session_id,),
                ).fetchall():
                    already_scored.add(r["photo_id"])

        pending_sheets: list[ExportedSheet] = []
        skipped_sheets = 0
        for sh in export_res.sheets:
            if sh.photo_ids and all(pid in already_scored for pid in sh.photo_ids):
                skipped_sheets += 1
            else:
                pending_sheets.append(sh)

        total_sheets = len(export_res.sheets)
        completed_sheets = 0
        partial_sheets = 0
        partial_sheet_details: list[dict[str, Any]] = []
        failed_sheets = 0
        matched_photos = 0
        errors: list[str] = []

        if progress_cb:
            progress_cb(skipped_sheets, max(1, total_sheets), "api_score")

        if pending_sheets:
            sem = asyncio.Semaphore(max(1, int(self.api_cfg.max_concurrency)))
            async with httpx.AsyncClient(
                timeout=self.api_cfg.timeout_seconds,
                transport=self.transport,
            ) as client:
                tasks = [
                    asyncio.create_task(self._score_single_sheet(client, sem, sh))
                    for sh in pending_sheets
                ]
                done_count = skipped_sheets
                for coro in asyncio.as_completed(tasks):
                    try:
                        sheet_obj, raw_text = await coro
                        expected_set = set(sheet_obj.photo_ids)
                        merge_res = merge_llm_results_into_store(
                            raw_text=raw_text,
                            store=store,
                            session_id=session_id,
                            config=self.cull_cfg,
                            source_path="api",
                            expected_ids=expected_set,
                        )
                        matched_photos += merge_res.matched_count
                        returned_ids = {r.photo_id for r in merge_res.records}
                        sheet_missing = sorted(expected_set - returned_ids)
                        if sheet_missing:
                            partial_sheets += 1
                            partial_sheet_details.append(
                                {
                                    "sheet": Path(sheet_obj.sheet_path).name,
                                    "missing_ids": sheet_missing,
                                }
                            )
                        else:
                            completed_sheets += 1
                    except Exception as exc:
                        failed_sheets += 1
                        errors.append(str(exc))
                        logger.warning("API sheet scoring error: %s", exc)
                    done_count += 1
                    if progress_cb:
                        progress_cb(done_count, max(1, total_sheets), "api_score")

        # Compute remaining missing candidate IDs
        candidate_ids = {p.photo_id for p in photos if not p.is_rejected}
        now_scored: set[str] = set()
        with store._connect() as conn:
            for r in conn.execute(
                "SELECT photo_id FROM scores WHERE session_id=? AND source_path='api'",
                (session_id,),
            ).fetchall():
                now_scored.add(r["photo_id"])
        missing_ids = sorted(candidate_ids - now_scored)

        return ApiBatchResult(
            total_sheets=total_sheets,
            completed_sheets=completed_sheets,
            skipped_sheets=skipped_sheets,
            failed_sheets=failed_sheets,
            matched_photos=matched_photos,
            partial_sheets=partial_sheets,
            partial_sheet_details=partial_sheet_details,
            missing_ids=missing_ids,
            errors=errors,
        )

    def score_session(
        self,
        store: SessionStore,
        session_id: str,
        work_dir: Path,
        grid_cols: int = 3,
        grid_rows: int = 3,
        progress_cb: ProgressCallback | None = None,
    ) -> ApiBatchResult:
        return asyncio.run(
            self.score_session_async(
                store=store,
                session_id=session_id,
                work_dir=work_dir,
                grid_cols=grid_cols,
                grid_rows=grid_rows,
                progress_cb=progress_cb,
            )
        )
