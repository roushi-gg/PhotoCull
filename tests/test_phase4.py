"""Phase 4 Automated Acceptance Test Suite for PhotoCull.

Covers docs/04_分阶段开发与验收清单.md Section 4.3:
- Path B strict offline privacy guard (consent_upload=False blocks all outbound requests)
- OpenAI-compatible Vision API scoring with retry & checkpoint resume (no duplicate Token waste)
- FastAPI /api/scorer-api/* endpoints enforce explicit consent
- PyInstaller --onedir build artifact verification (dist/PhotoCull/PhotoCull.exe + external models/)
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import CullConfig
from app.core.scorer_api import ApiScorerConfig, OpenAIVisionScorer
from app.main import create_app
from tests.test_phase2 import _make_seeded_session

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_path_b_blocks_without_explicit_consent(tmp_path: Path) -> None:
    """Red Line #7: Without consent_upload=True, ZERO outbound network calls are permitted."""
    store, sid, _src, _photos = _make_seeded_session(tmp_path)
    cfg = CullConfig()
    called = {"count": 0}

    def _fail_if_called(request: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(200, json={})

    api_cfg = ApiScorerConfig(
        base_url="https://example.invalid/v1",
        api_key="sk-test",
        model_name="gpt-4o-mini",
        consent_upload=False,
    )
    scorer = OpenAIVisionScorer(api_cfg, cfg, transport=httpx.MockTransport(_fail_if_called))
    with pytest.raises(PermissionError):
        scorer.score_session(store, sid, work_dir=tmp_path / "out")
    assert called["count"] == 0


def test_path_b_api_scoring_retry_and_checkpoint_resume(tmp_path: Path) -> None:
    """Verify Path B concurrent API scoring, transient 503 retry, and checkpoint resume without re-sending scored sheets."""
    store, sid, _src, _photos = _make_seeded_session(tmp_path)
    cfg = CullConfig()

    # Seeded session has 2 scenes:
    #   Scene 1: P001, P002 (P003 rejected)
    #   Scene 2: P004, P005, P006
    # Run 1: Sheet 1 succeeds after 1 transient 503 retry; Sheet 2 fails persistently (500).
    state = {"calls": 0, "sheet1_calls": 0, "sheet2_calls": 0, "fail_sheet2": True}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["temperature"] == pytest.approx(0.15, abs=0.05)
        user_content = body["messages"][1]["content"]
        text_prompt = user_content[0]["text"]
        img_url = user_content[1]["image_url"]["url"]
        assert img_url.startswith("data:image/jpeg;base64,")

        if "P001" in text_prompt:
            state["sheet1_calls"] += 1
            if state["sheet1_calls"] == 1:
                return httpx.Response(503, text="Service Unavailable")
            csv_reply = (
                "photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason\n"
                "P001,91,88,94,0,,神态端庄会标完整\n"
                "P002,80,82,89,1,裁去右侧边缘,表情良好可微调"
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": csv_reply}}]})
        else:
            state["sheet2_calls"] += 1
            if state["fail_sheet2"]:
                return httpx.Response(500, text="Temporary Server Error")
            csv_reply = (
                "photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason\n"
                "P004,90,86,-1,0,,空镜端正\n"
                "P005,84,82,-1,0,,构图平稳\n"
                "P006,78,80,-1,1,右旋1.5度,轻微倾斜"
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": csv_reply}}]})

    api_cfg = ApiScorerConfig(
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        model_name="qwen2.5vl:7b",
        consent_upload=True,
        temperature=0.15,
        max_concurrency=2,
        max_retries=2,
        skip_already_scored=True,
    )

    # First run: Sheet 1 retries once & succeeds; Sheet 2 fails
    scorer1 = OpenAIVisionScorer(api_cfg, cfg, transport=httpx.MockTransport(_mock_handler))
    res1 = scorer1.score_session(store, sid, work_dir=tmp_path / "work")
    assert res1.total_sheets == 2
    assert res1.completed_sheets == 1
    assert res1.failed_sheets == 1
    assert res1.matched_photos == 2
    assert set(res1.missing_ids) == {"P004", "P005", "P006"}

    # Second run (resume): Sheet 1 MUST be skipped (0 extra calls!), Sheet 2 succeeds!
    sheet1_calls_before_resume = state["sheet1_calls"]
    state["fail_sheet2"] = False
    scorer2 = OpenAIVisionScorer(api_cfg, cfg, transport=httpx.MockTransport(_mock_handler))
    res2 = scorer2.score_session(store, sid, work_dir=tmp_path / "work")

    assert state["sheet1_calls"] == sheet1_calls_before_resume  # Zero wasted tokens!
    assert res2.skipped_sheets == 1
    assert res2.completed_sheets == 1
    assert res2.failed_sheets == 0
    assert res2.missing_ids == []

    # Verify SQLite scores updated with source_path='api'
    rows = {r["photo_id"]: r for r in store.get_joined_report_rows(sid)}
    assert rows["P001"]["source_path"] == "api"
    assert rows["P004"]["source_path"] == "api"
    assert float(rows["P004"]["expr_score"]) == -1.0


def test_api_routes_enforce_consent() -> None:
    app = create_app()
    client = TestClient(app)

    r_test = client.post(
        "/api/scorer-api/test",
        json={
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "",
            "model_name": "qwen2.5vl:7b",
            "consent_upload": False,
        },
    )
    assert r_test.status_code == 400

    r_run = client.post(
        "/api/scorer-api/run",
        json={
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "",
            "model_name": "qwen2.5vl:7b",
            "consent_upload": False,
        },
    )
    assert r_run.status_code == 400


def test_build_artifacts_and_external_models_layout() -> None:
    """Verify scripts/build_win.spec, build_win.bat, README.md, and (if built) dist/PhotoCull layout."""
    assert (REPO_ROOT / "scripts" / "build_win.spec").exists()
    assert (REPO_ROOT / "scripts" / "build_win.bat").exists()
    assert (REPO_ROOT / "README.md").exists()

    dist_dir = REPO_ROOT / "dist" / "PhotoCull"
    if dist_dir.exists():
        assert (dist_dir / "PhotoCull.exe").exists()
        assert (dist_dir / "models" / "clip_visual_int8.onnx").exists()
        assert (dist_dir / "models" / "face_landmarker.task").exists()
        assert (dist_dir / "models" / "yolo11n.onnx").exists()
