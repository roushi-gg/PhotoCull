"""Path C & Path B Tolerant LLM Result Parser and Incremental Merger.

Follows docs/03_评分体系与拼图提示词规范.md Section 4:
- Strips conversational preamble/epilogue outside code fences.
- Supports CSV (including accidental Chinese commas), Markdown tables, and JSON arrays.
- Normalizes photo IDs (p001 / P1 / 001 -> P001).
- Clamps numeric scores to 0..100 (expr_score allows -1 for non-person shots).
- Incrementally upserts into SQLite SessionStore and reports matched / updated / missing / invalid lines.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import CullConfig
from app.models_db.session_store import PhotoRecord, PhotoScoreRecord, SessionStore

_CODE_FENCE_RE = re.compile(r"```(?:csv|json|markdown|md|txt)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_PHOTO_ID_RE = re.compile(r"^[pP]?0*(\d+)$")


@dataclass
class ParsedRow:
    photo_id: str
    comp_score: float
    light_score: float
    expr_score: float
    fixable: int = 0
    fix_tip: str = ""
    reason: str = ""


@dataclass
class ParseAndMergeResult:
    detected_format: str  # "csv" | "markdown" | "json" | "unknown"
    parsed_count: int
    matched_count: int
    updated_count: int
    missing_ids: list[str] = field(default_factory=list)
    unknown_ids: list[str] = field(default_factory=list)
    unrecognized_lines: list[str] = field(default_factory=list)
    records: list[PhotoScoreRecord] = field(default_factory=list)


def normalize_photo_id(raw: Any, known_ids: set[str] | None = None) -> str | None:
    """Normalize 'p001', 'P1', '001', ' P001 ' -> 'P001' (matching known pad width if provided)."""
    if raw is None:
        return None
    s = str(raw).strip().strip("`\"' ")
    if not s:
        return None
    if known_ids and s.upper() in known_ids:
        return s.upper()
    m = _PHOTO_ID_RE.match(s)
    if not m:
        return None
    num = int(m.group(1))
    if known_ids:
        for width in (3, 4, 5, 2, 1):
            cand = f"P{num:0{width}d}"
            if cand in known_ids:
                return cand
    return f"P{num:03d}"


def _clamp_score(val: Any, allow_negative_one: bool = False) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        num = float(s)
    except ValueError:
        return None
    if allow_negative_one and num < 0:
        return -1.0
    return round(max(0.0, min(100.0, num)), 2)


def _parse_fixable(val: Any) -> int:
    if val is None:
        return 0
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "是", "y"):
        return 1
    return 0


def _extract_candidate_blocks(text: str) -> list[str]:
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    return [text.strip()]


def _try_parse_json(block: str, known_ids: set[str] | None) -> tuple[list[ParsedRow], list[str]] | None:
    stripped = block.strip()
    # Try locating a JSON array inside the block
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        data = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None

    rows: list[ParsedRow] = []
    bad: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            bad.append(str(item)[:120])
            continue
        pid = normalize_photo_id(
            item.get("photo_id") or item.get("id") or item.get("编号"),
            known_ids,
        )
        comp = _clamp_score(item.get("comp_score") if "comp_score" in item else item.get("构图分"))
        light = _clamp_score(item.get("light_score") if "light_score" in item else item.get("光影分"))
        expr_raw = item.get("expr_score") if "expr_score" in item else item.get("表情分", -1)
        expr = _clamp_score(expr_raw, allow_negative_one=True)
        if not pid or comp is None or light is None or expr is None:
            bad.append(json.dumps(item, ensure_ascii=False)[:120])
            continue
        rows.append(
            ParsedRow(
                photo_id=pid,
                comp_score=comp,
                light_score=light,
                expr_score=expr,
                fixable=_parse_fixable(item.get("fixable")),
                fix_tip=str(item.get("fix_tip") or "").strip()[:30],
                reason=str(item.get("reason") or "").strip()[:200],
            )
        )
    return rows, bad


def _try_parse_markdown_table(block: str, known_ids: set[str] | None) -> tuple[list[ParsedRow], list[str]] | None:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("|") and ln.count("|") >= 4]
    if len(lines) < 2:
        return None

    rows: list[ParsedRow] = []
    bad: list[str] = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if not cells:
            continue
        first_low = cells[0].lower()
        if "photo_id" in first_low or "编号" in first_low or set(first_low) <= {"-", ":", " "}:
            continue
        if len(cells) < 4:
            bad.append(ln[:120])
            continue
        pid = normalize_photo_id(cells[0], known_ids)
        comp = _clamp_score(cells[1])
        light = _clamp_score(cells[2])
        expr = _clamp_score(cells[3], allow_negative_one=True)
        if not pid or comp is None or light is None or expr is None:
            bad.append(ln[:120])
            continue
        fixable = _parse_fixable(cells[4]) if len(cells) > 4 else 0
        fix_tip = cells[5].strip() if len(cells) > 5 else ""
        reason = cells[6].strip() if len(cells) > 6 else ""
        rows.append(
            ParsedRow(
                photo_id=pid,
                comp_score=comp,
                light_score=light,
                expr_score=expr,
                fixable=fixable,
                fix_tip=fix_tip[:30],
                reason=reason[:200],
            )
        )
    return (rows, bad) if rows or bad else None


def _try_parse_csv(block: str, known_ids: set[str] | None) -> tuple[list[ParsedRow], list[str]] | None:
    candidate_lines: list[str] = []
    started = False
    for raw_ln in block.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        # Normalize accidental full-width Chinese commas
        norm_ln = ln.replace("，", ",")
        if not started:
            low = norm_ln.lower()
            if "photo_id" in low and "," in norm_ln:
                started = True
                continue
            first_token = norm_ln.split(",", 1)[0].strip()
            if normalize_photo_id(first_token, known_ids) and norm_ln.count(",") >= 3:
                started = True
                candidate_lines.append(norm_ln)
        else:
            if norm_ln.count(",") >= 3:
                candidate_lines.append(norm_ln)
            elif len(norm_ln) < 60:
                # Likely trailing remark line after CSV table
                continue

    if not candidate_lines:
        return None

    rows: list[ParsedRow] = []
    bad: list[str] = []
    reader = csv.reader(io.StringIO("\n".join(candidate_lines)))
    for cells in reader:
        if not cells:
            continue
        if len(cells) < 4:
            bad.append(",".join(cells)[:120])
            continue
        pid = normalize_photo_id(cells[0], known_ids)
        comp = _clamp_score(cells[1])
        light = _clamp_score(cells[2])
        expr = _clamp_score(cells[3], allow_negative_one=True)
        if not pid or comp is None or light is None or expr is None:
            bad.append(",".join(cells)[:120])
            continue
        fixable = _parse_fixable(cells[4]) if len(cells) > 4 else 0
        fix_tip = cells[5].strip() if len(cells) > 5 else ""
        reason = ",".join(cells[6:]).strip() if len(cells) > 6 else ""
        rows.append(
            ParsedRow(
                photo_id=pid,
                comp_score=comp,
                light_score=light,
                expr_score=expr,
                fixable=fixable,
                fix_tip=fix_tip[:30],
                reason=reason[:200],
            )
        )
    return (rows, bad) if rows or bad else None


def parse_llm_response(
    raw_text: str,
    known_ids: set[str] | None = None,
) -> tuple[str, list[ParsedRow], list[str]]:
    """Parse messy LLM output across CSV, Markdown table, and JSON formats."""
    if not raw_text or not raw_text.strip():
        return "unknown", [], []

    blocks = _extract_candidate_blocks(raw_text)
    for block in blocks:
        # 1. JSON array
        json_res = _try_parse_json(block, known_ids)
        if json_res and json_res[0]:
            return "json", json_res[0], json_res[1]

        # 2. Markdown table
        md_res = _try_parse_markdown_table(block, known_ids)
        if md_res and md_res[0]:
            return "markdown", md_res[0], md_res[1]

        # 3. CSV (tolerant of preamble & Chinese commas)
        csv_res = _try_parse_csv(block, known_ids)
        if csv_res and csv_res[0]:
            return "csv", csv_res[0], csv_res[1]

    return "unknown", [], [ln.strip() for ln in raw_text.splitlines() if ln.strip()][:10]


def merge_llm_results_into_store(
    raw_text: str,
    store: SessionStore,
    session_id: str,
    config: CullConfig,
    source_path: str = "manual",
    expected_ids: set[str] | None = None,
) -> ParseAndMergeResult:
    """Parse LLM output and incrementally upsert into SQLite scores table."""
    photos = store.get_photos(session_id)
    photo_by_id: dict[str, PhotoRecord] = {p.photo_id: p for p in photos}
    known_ids = set(photo_by_id.keys())

    # Load existing scores to preserve tech_score and track updates
    existing_scores: dict[str, dict[str, Any]] = {}
    with store._connect() as conn:
        for r in conn.execute("SELECT * FROM scores WHERE session_id=?", (session_id,)).fetchall():
            existing_scores[r["photo_id"]] = dict(r)

    detected_format, parsed_rows, bad_lines = parse_llm_response(raw_text, known_ids=known_ids)

    matched_records: list[PhotoScoreRecord] = []
    unknown_ids: list[str] = []
    updated_count = 0

    for pr in parsed_rows:
        photo = photo_by_id.get(pr.photo_id)
        if photo is None:
            unknown_ids.append(pr.photo_id)
            continue

        prev = existing_scores.get(pr.photo_id)
        if prev is not None:
            updated_count += 1

        tech_score = float(prev["tech_score"]) if prev is not None else 75.0
        total_score = config.compute_weighted_total(
            tech_score=tech_score,
            comp_score=pr.comp_score,
            light_score=pr.light_score,
            expr_score=pr.expr_score,
        )
        matched_records.append(
            PhotoScoreRecord(
                uid=photo.uid,
                photo_id=photo.photo_id,
                source_path=source_path,
                tech_score=round(tech_score, 2),
                comp_score=pr.comp_score,
                light_score=pr.light_score,
                expr_score=pr.expr_score,
                total_score=total_score,
                fixable=pr.fixable,
                fix_tip=pr.fix_tip,
                reason=pr.reason,
                locked_include=bool(prev["locked_include"]) if prev else False,
                locked_exclude=bool(prev["locked_exclude"]) if prev else False,
            )
        )

    if matched_records:
        store.upsert_scores(session_id, matched_records)

    # Determine which expected candidate IDs still lack external LLM scores
    target_ids = expected_ids if expected_ids is not None else {
        p.photo_id for p in photos if not p.is_rejected
    }
    scored_with_source: set[str] = set()
    with store._connect() as conn:
        for r in conn.execute(
            "SELECT photo_id FROM scores WHERE session_id=? AND source_path=?",
            (session_id, source_path),
        ).fetchall():
            scored_with_source.add(r["photo_id"])
    missing_ids = sorted(target_ids - scored_with_source)

    return ParseAndMergeResult(
        detected_format=detected_format,
        parsed_count=len(parsed_rows),
        matched_count=len(matched_records),
        updated_count=updated_count,
        missing_ids=missing_ids,
        unknown_ids=unknown_ids,
        unrecognized_lines=bad_lines,
        records=matched_records,
    )
