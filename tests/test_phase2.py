"""Phase 2 Automated Acceptance Test Suite for PhotoCull.

Covers docs/04_分阶段开发与验收清单.md Section 2.3:
- Scene-isolated contact sheet export, aspect ratio preservation, short ID badges, Batch_xx splitting
- Tolerant parsing of messy CSV / Markdown table / JSON responses with preamble & Chinese commas
- Incremental Batch_01 + Batch_02 upsert merge and dynamic weighted total calculation
- Top N paired PNG+RAW archiving, _废片隔离区 quarantine, and 100% rollback via action_log.json
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from app.config import CullConfig
from app.core.contact_sheet import export_contact_sheets
from app.core.organizer import archive_top_n, isolate_rejected_photos, undo_action_log
from app.core.result_parser import merge_llm_results_into_store, normalize_photo_id
from app.models_db.session_store import PhotoRecord, PhotoScoreRecord, ProjectRecord, SceneRecord, SessionStore


def _make_seeded_session(tmp_path: Path) -> tuple[SessionStore, str, Path, list[PhotoRecord]]:
    src_dir = tmp_path / "源照片 中文目录"
    cache_dir = tmp_path / "缓存目录"
    src_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    db_path = tmp_path / "photocull_phase2.db"
    store = SessionStore(db_path)
    sid = "sess_p2"
    cfg = CullConfig()
    store.upsert_session(sid, str(src_dir), cfg.to_json(), status="completed")

    projects = [ProjectRecord("Project_01", "会议_上午场", "2026-12-29T09:00:00", "2026-12-29T10:00:00", 6)]
    scenes = [
        SceneRecord("Project_01_Scene_01", "Project_01", "Scene_01_主席台", 3, 250.0),
        SceneRecord("Project_01_Scene_02", "Project_01", "Scene_02_空镜", 3, 300.0),
    ]
    store.save_projects(sid, projects)
    store.save_scenes(sid, scenes)

    photos: list[PhotoRecord] = []
    specs = [
        ("P001", "Project_01_Scene_01", True, False, (1200, 800), (60, 110, 180)),
        ("P002", "Project_01_Scene_01", True, False, (800, 1200), (80, 140, 190)),  # Portrait ratio!
        ("P003", "Project_01_Scene_01", True, True, (1200, 800), (140, 70, 70)),    # Rejected
        ("P004", "Project_01_Scene_02", False, False, (1200, 800), (50, 150, 90)),
        ("P005", "Project_01_Scene_02", False, False, (1200, 800), (60, 160, 100)),
        ("P006", "Project_01_Scene_02", False, False, (1200, 800), (70, 170, 110)),
    ]
    base_scores: list[PhotoScoreRecord] = []

    for idx, (pid, sc_id, has_face, rejected, size, color) in enumerate(specs, start=1):
        png_path = src_dir / f"{pid}_测试.png"
        raw_path = src_dir / f"{pid}_测试.ARW"
        preview_path = cache_dir / f"{pid}.jpg"

        img = Image.new("RGB", size, color)
        img.save(png_path)
        raw_path.write_bytes(b"RAWDATA_" + pid.encode("ascii"))
        img.resize((600, 400) if size[0] >= size[1] else (400, 600)).save(preview_path, quality=88)

        rec = PhotoRecord(
            uid=f"uid_{pid}",
            photo_id=pid,
            pair_status="paired",
            png_path=str(png_path),
            raw_path=str(raw_path),
            preview_path=str(preview_path),
            capture_time=f"2026-12-29T09:00:{idx:02d}",
            capture_timestamp=1798506000.0 + idx,
            width=size[0],
            height=size[1],
            project_id="Project_01",
            scene_id=sc_id,
            is_rejected=rejected,
            reject_reasons=["eyes_closed"] if rejected else [],
            has_face=has_face,
            face_count=1 if has_face else 0,
        )
        photos.append(rec)
        base_scores.append(
            PhotoScoreRecord(
                uid=rec.uid,
                photo_id=pid,
                source_path="local",
                tech_score=80.0,
                comp_score=70.0,
                light_score=70.0,
                expr_score=70.0 if has_face else -1.0,
                total_score=72.0,
            )
        )

    store.upsert_photos(sid, photos)
    store.upsert_scores(sid, base_scores)
    return store, sid, src_dir, photos


def test_contact_sheet_scene_isolation_and_batching(tmp_path: Path) -> None:
    store, sid, _src, photos = _make_seeded_session(tmp_path)
    scenes = store.get_scenes(sid)

    export_dir = tmp_path / "拼图送审包 中文"
    res = export_contact_sheets(photos, export_dir, scenes=scenes, grid_cols=3, grid_rows=3, batch_limit=1)

    assert res.total_candidates == 5  # P003 rejected excluded
    assert res.total_sheets == 2      # 2 scenes -> NEVER mixed!
    assert res.batch_count == 2       # batch_limit=1 -> Batch_01 & Batch_02
    assert res.prompt_path.exists()
    assert res.mapping_path.exists()
    assert "photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason" in res.prompt_path.read_text(encoding="utf-8")

    mapping = json.loads(res.mapping_path.read_text(encoding="utf-8"))
    assert set(mapping["photos"].keys()) == {"P001", "P002", "P004", "P005", "P006"}
    for sh in res.sheets:
        assert Path(sh.sheet_path).exists()
        assert sh.batch_name in ("Batch_01", "Batch_02")
        with Image.open(sh.sheet_path) as im:
            assert max(im.size) <= 2048
            # Pixel-level assertion (regression for P0-01): cell center MUST show photo content, NOT gray backdrop (44,46,52)
            w, h = im.size
            cx = w // (sh.cols * 2)
            cy = h // (sh.rows * 2)
            px = im.getpixel((cx, cy))
            assert max(abs(px[0] - 44), abs(px[1] - 46), abs(px[2] - 52)) > 25, f"Blank gray cell detected: {px}"

    # Confirm scenes are isolated
    scene_id_sets = [set(s.photo_ids) for s in res.sheets]
    assert {"P001", "P002"} in scene_id_sets
    assert {"P004", "P005", "P006"} in scene_id_sets


def test_tolerant_parser_csv_markdown_json_and_incremental_merge(tmp_path: Path) -> None:
    store, sid, _src, _photos = _make_seeded_session(tmp_path)
    cfg = CullConfig()

    # Short ID normalization
    known = {"P001", "P002", "P004", "P005", "P006"}
    assert normalize_photo_id("p1", known) == "P001"
    assert normalize_photo_id("002", known) == "P002"
    assert normalize_photo_id(" P006 ", known) == "P006"

    # 1. Messy CSV with conversational wrapper & accidental Chinese commas
    messy_csv = """好的！我已经帮您认真看完了第一批照片，评分如下：
```csv
photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason
p1，90，85，95，0，，主讲人神态端庄自然
P2,80,82,88,1,裁去右侧路人,表情不错但边缘略有干扰
```
希望这些结果对您有帮助！"""
    r1 = merge_llm_results_into_store(messy_csv, store, sid, cfg, source_path="manual")
    assert r1.detected_format == "csv"
    assert r1.matched_count == 2
    assert set(r1.missing_ids) == {"P004", "P005", "P006"}

    # 2. Markdown table (Batch 2, covers P004 & P005 as non-person expr_score=-1)
    messy_md = """第二批结果如下：
| photo_id | comp_score | light_score | expr_score | fixable | fix_tip | reason |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 004 | 92 | 88 | -1 | 0 | | 会场全景完整 |
| P5 | 76 | 80 | -1 | 1 | 右旋1.5度 | 轻微歪斜 |"""
    r2 = merge_llm_results_into_store(messy_md, store, sid, cfg, source_path="manual")
    assert r2.detected_format == "markdown"
    assert r2.matched_count == 2
    assert r2.missing_ids == ["P006"]

    # 3. JSON array (final missing photo P006 + score override for P002)
    messy_json = """补充最后一张并微调P002：
```json
[
  {"photo_id": "P006", "comp_score": 85, "light_score": 85, "expr_score": -1, "fixable": 0, "fix_tip": "", "reason": "构图端正"},
  {"photo_id": "p002", "comp_score": 84, "light_score": 82, "expr_score": 90, "fixable": 1, "fix_tip": "裁剪边缘", "reason": "微调复核"}
]
```"""
    r3 = merge_llm_results_into_store(messy_json, store, sid, cfg, source_path="manual")
    assert r3.detected_format == "json"
    assert r3.matched_count == 2
    assert r3.updated_count == 2
    assert r3.missing_ids == []

    # Verify dynamic weights in final SQLite rows
    rows = {r["photo_id"]: r for r in store.get_joined_report_rows(sid)}
    expected_p1 = cfg.compute_weighted_total(80.0, 90.0, 85.0, 95.0)
    expected_p4 = cfg.compute_weighted_total(80.0, 92.0, 88.0, -1.0)
    assert abs(float(rows["P001"]["total_score"]) - expected_p1) < 0.01
    assert abs(float(rows["P004"]["total_score"]) - expected_p4) < 0.01
    assert float(rows["P002"]["comp_score"]) == 84.0


def test_top_n_archive_paired_raw_quarantine_and_full_undo(tmp_path: Path) -> None:
    store, sid, src_dir, _photos = _make_seeded_session(tmp_path)
    out_dir = tmp_path / "归档输出 目录"

    # Quarantine rejected P003 (PNG + RAW pair)
    iso = isolate_rejected_photos(store, sid, out_dir, mode="quarantine")
    assert iso.selected_count == 1
    assert iso.moved_files == 2
    assert not (src_dir / "P003_测试.png").exists()
    assert not (src_dir / "P003_测试.ARW").exists()
    assert (out_dir / "_废片隔离区" / "P003_测试.png").exists()
    assert (out_dir / "_废片隔离区" / "P003_测试.ARW").exists()

    # Undo quarantine -> 100% restored
    undo_iso = undo_action_log(iso.action_log_path, store=store)
    assert undo_iso.restored_moves == 2
    assert (src_dir / "P003_测试.png").exists()
    assert (src_dir / "P003_测试.ARW").exists()

    # Archive Top 1 per scene in MOVE mode with paired PNG+RAW synchronization
    arc = archive_top_n(
        store=store,
        session_id=sid,
        output_dir=out_dir,
        default_top_n=1,
        transfer_mode="move",
        file_mode="paired",
        remainder_mode="keep",
    )
    assert arc.selected_count == 2
    assert arc.moved_files == 4  # 2 photos * (PNG + RAW)
    assert arc.action_log_path.exists()
    assert arc.csv_path.exists()

    # Undo archive -> 100% of moved PNG+RAW files restored to original locations
    undo_arc = undo_action_log(arc.action_log_path, store=store)
    assert undo_arc.restored_moves == 4
    for pid in ("P001", "P002", "P003", "P004", "P005", "P006"):
        assert (src_dir / f"{pid}_测试.png").exists()
        assert (src_dir / f"{pid}_测试.ARW").exists()

    # Verify manual lock_include / lock_exclude honored by archive_top_n (regression for P1-01)
    with store._connect() as conn:
        conn.execute("UPDATE scores SET total_score=99.0, locked_exclude=1 WHERE photo_id='P004'")
        conn.execute("UPDATE scores SET total_score=10.0, locked_include=1 WHERE photo_id='P006'")
    arc_lock = archive_top_n(
        store=store,
        session_id=sid,
        output_dir=tmp_path / "锁定归档目录",
        default_top_n=1,
        transfer_mode="copy",
        file_mode="paired",
    )
    archived_ids = {op["photo_id"] for op in arc_lock.operations}
    assert "P004" not in archived_ids
    assert "P006" in archived_ids
