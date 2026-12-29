"""Path C & Path B Contact Sheet (Grid Collage) Exporter.

Follows docs/03_评分体系与拼图提示词规范.md:
- Strict Level 2 scene isolation (different scenes are NEVER mixed on one sheet).
- Default 3x3 grid (optional 4x3; auto 2x2 for small scenes with <= 4 photos).
- Canvas long side 2048px, JPEG quality 88%, aspect ratio preserved (no stretching).
- Top-left high-contrast short ID badge (e.g. P001) with translucent dark rounded rect
  and bold bright yellow text (>= 8% tile height).
- Auto-splits into Batch_01/, Batch_02/ when sheet count exceeds batch_limit (default 10).
- Generates 提示词_请直接复制.txt and id_mapping.json in the export directory.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from app.core.image_io import load_pil_rgb
from app.models_db.session_store import PhotoRecord, SceneRecord

PATH_C_PROMPT_TEMPLATE = """你是一位经验丰富的政企宣传主管与新闻活动摄影编辑。
我将上传若干张"工作照片网格拼图"（每张拼图包含多张同一场景的活动/会议/调研原片，每张照片左上角都有唯一编号，例如 P001、P002）。

请你严格按照【政务/企业新闻通稿与内部宣传标准】（非艺术摄影标准）对每一张带编号的照片进行横向对比和量化打分：

【打分维度（每项 0-100 整数）】

1. comp_score（构图分）：主体重心是否稳健、人物是否完整无切头切脸、背景会标/横幅文字是否完整、有无话筒/柱子/水瓶挡脸、边缘有无抢镜杂物。
2. light_score（光影分）：主体面部曝光是否均匀自然、有无严重过曝死黑或明显偏色。
3. expr_score（表情体面分）：重点看核心人物（主讲人/领导/C位）是否睁眼、姿态是否端庄沉稳或自然微笑。注意：严肃认真可给高分，但闭眼、张大嘴、歪嘴、翻白眼等尴尬瞬间必须给低分（<60）。如果画面完全无人物（空镜/会场全景），此项填 -1。

【可微调修复标记】

* fixable：如果照片主体状态很好，但存在轻微歪斜、边缘路人入镜或画面略松，只需简单裁剪/旋转就能变成优秀成片，填 1；否则填 0。
* fix_tip：当 fixable=1 时，用不超过 15 个字写出具体微调建议（如"右旋2度并裁掉右侧半个路人"）；当 fixable=0 时留空。

【输出格式要求（极其重要）】

1. 必须覆盖拼图中出现的每一个编号，不可遗漏，不可自行编造编号。
2. 请仅输出一个标准的 csv 代码块，不要使用多余的说明文字，第一行为固定表头，字段之间用英文逗号分隔（文字内容中请勿包含英文逗号）：

```csv
photo_id,comp_score,light_score,expr_score,fixable,fix_tip,reason
P001,88,85,92,0,,主讲人神态端庄自然且会标完整
P002,78,84,90,1,裁去左侧半个路人,人物表情好但左侧边缘有路人干扰
P003,82,80,45,0,,主讲人正说话张大嘴且半闭眼
```
"""


@dataclass
class ExportedSheet:
    sheet_path: str
    batch_name: str
    scene_id: str
    cols: int
    rows: int
    photo_ids: list[str]


@dataclass
class ContactSheetExportResult:
    output_dir: Path
    prompt_path: Path
    mapping_path: Path
    total_candidates: int
    total_sheets: int
    batch_count: int
    sheets: list[ExportedSheet]
    prompt_text: str


def _load_badge_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp bold monospace/sans font on Windows with safe fallback."""
    candidates = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_image_in_cell(img: Image.Image, cell_w: int, cell_h: int) -> tuple[Image.Image, int, int]:
    """Proportionally resize image to fit inside cell without stretching."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img, 0, 0
    scale = min(cell_w / float(w), cell_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (cell_w - nw) // 2
    oy = (cell_h - nh) // 2
    return resized, ox, oy


def render_contact_sheet(
    photos: list[PhotoRecord],
    out_path: Path,
    cols: int = 3,
    rows: int = 3,
    canvas_max_side: int = 2048,
    jpeg_quality: int = 88,
    bg_color: tuple[int, int, int] = (32, 34, 38),
) -> Path:
    """Render a single grid contact sheet JPEG preserving aspect ratios with bold short-ID badges."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute balanced canvas geometry (3:2 cell aspect typical for camera photos)
    pad = 12
    cell_aspect = 3.0 / 2.0
    if cols >= rows:
        canvas_w = canvas_max_side
        cell_w = max(64, (canvas_w - pad * (cols + 1)) // cols)
        cell_h = max(48, int(round(cell_w / cell_aspect)))
        canvas_h = cell_h * rows + pad * (rows + 1)
        if canvas_h > canvas_max_side:
            scale = canvas_max_side / float(canvas_h)
            canvas_h = canvas_max_side
            cell_h = max(48, (canvas_h - pad * (rows + 1)) // rows)
            cell_w = max(64, int(round(cell_h * cell_aspect)))
            canvas_w = cell_w * cols + pad * (cols + 1)
    else:
        canvas_h = canvas_max_side
        cell_h = max(48, (canvas_h - pad * (rows + 1)) // rows)
        cell_w = max(64, int(round(cell_h * cell_aspect)))
        canvas_w = cell_w * cols + pad * (cols + 1)

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (*bg_color, 255))
    cdraw = ImageDraw.Draw(canvas)
    overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # Badge font size >= 9% of cell height per docs/03
    font_size = max(18, int(round(cell_h * 0.095)))
    font = _load_badge_font(font_size)

    for idx, photo in enumerate(photos[: cols * rows]):
        r = idx // cols
        c = idx % cols
        cell_x = pad + c * (cell_w + pad)
        cell_y = pad + r * (cell_h + pad)

        # Draw cell backdrop directly on canvas BEFORE pasting photo (never on overlay!)
        cdraw.rectangle([cell_x, cell_y, cell_x + cell_w, cell_y + cell_h], fill=(44, 46, 52, 255))

        src_path = photo.preview_path or photo.png_path
        if src_path and Path(src_path).exists():
            try:
                img = load_pil_rgb(Path(src_path))
                try:
                    fitted, ox, oy = _fit_image_in_cell(img, cell_w, cell_h)
                    canvas.paste(fitted.convert("RGBA"), (cell_x + ox, cell_y + oy))
                finally:
                    img.close()
            except Exception:
                pass

        # High-contrast top-left ID badge (black translucent rounded rect + bold bright yellow text)
        label = photo.photo_id
        bbox = odraw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        bx_pad = max(8, int(round(font_size * 0.30)))
        by_pad = max(5, int(round(font_size * 0.20)))
        badge_x1 = cell_x + 8
        badge_y1 = cell_y + 8
        badge_x2 = badge_x1 + tw + bx_pad * 2
        badge_y2 = badge_y1 + th + by_pad * 2
        odraw.rounded_rectangle(
            [badge_x1, badge_y1, badge_x2, badge_y2],
            radius=max(6, font_size // 4),
            fill=(0, 0, 0, 205),
        )
        odraw.text(
            (badge_x1 + bx_pad, badge_y1 + by_pad - bbox[1]),
            label,
            font=font,
            fill=(255, 232, 48, 255),
        )

    composed = Image.alpha_composite(canvas, overlay).convert("RGB")
    composed.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return out_path


def export_contact_sheets(
    photos: list[PhotoRecord],
    output_dir: Path,
    scenes: list[SceneRecord] | None = None,
    grid_cols: int = 3,
    grid_rows: int = 3,
    batch_limit: int = 10,
    include_rejected: bool = False,
    canvas_max_side: int = 2048,
    jpeg_quality: int = 88,
) -> ContactSheetExportResult:
    """Export scene-isolated contact sheets, id_mapping.json, and 提示词_请直接复制.txt."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [p for p in photos if include_rejected or not p.is_rejected]
    by_scene: dict[str, list[PhotoRecord]] = {}
    for p in candidates:
        by_scene.setdefault(p.scene_id or "UNASSIGNED", []).append(p)

    # Stable scene ordering
    scene_order: list[str]
    if scenes:
        known = [s.scene_id for s in scenes if s.scene_id in by_scene]
        extras = sorted(sid for sid in by_scene if sid not in set(known))
        scene_order = known + extras
    else:
        scene_order = sorted(by_scene.keys())

    # Plan all sheets strictly per scene (never mixing scenes)
    planned: list[tuple[str, int, int, list[PhotoRecord]]] = []
    max_per_sheet = max(1, grid_cols * grid_rows)
    for sid in scene_order:
        members = sorted(by_scene[sid], key=lambda p: (p.capture_timestamp, p.photo_id))
        for start in range(0, len(members), max_per_sheet):
            chunk = members[start : start + max_per_sheet]
            # Auto 2x2 layout only for small scenes / trailing chunks of 1-3 photos (docs/03)
            if len(chunk) <= 3:
                c, r = 2, 2
            else:
                c, r = grid_cols, grid_rows
            planned.append((sid, c, r, chunk))

    use_batches = len(planned) > batch_limit and batch_limit > 0
    batch_count = max(1, math.ceil(len(planned) / batch_limit)) if use_batches else 1

    exported_sheets: list[ExportedSheet] = []
    id_mapping: dict[str, dict[str, Any]] = {}

    for idx, (sid, cols, rows, chunk) in enumerate(planned):
        if use_batches:
            batch_idx = (idx // batch_limit) + 1
            batch_name = f"Batch_{batch_idx:02d}"
            sheet_dir = out_dir / batch_name
        else:
            batch_name = ""
            sheet_dir = out_dir

        sheet_filename = f"sheet_{idx + 1:03d}_{sid}.jpg"
        sheet_path = sheet_dir / sheet_filename
        render_contact_sheet(
            chunk,
            sheet_path,
            cols=cols,
            rows=rows,
            canvas_max_side=canvas_max_side,
            jpeg_quality=jpeg_quality,
        )

        pids = [p.photo_id for p in chunk]
        exported_sheets.append(
            ExportedSheet(
                sheet_path=str(sheet_path),
                batch_name=batch_name,
                scene_id=sid,
                cols=cols,
                rows=rows,
                photo_ids=pids,
            )
        )
        for p in chunk:
            id_mapping[p.photo_id] = {
                "uid": p.uid,
                "photo_id": p.photo_id,
                "project_id": p.project_id,
                "scene_id": p.scene_id,
                "png_path": p.png_path,
                "raw_path": p.raw_path,
                "preview_path": p.preview_path,
                "sheet_file": str(sheet_path),
                "batch_name": batch_name,
            }

    prompt_path = out_dir / "提示词_请直接复制.txt"
    prompt_path.write_text(PATH_C_PROMPT_TEMPLATE.strip() + "\n", encoding="utf-8")

    mapping_path = out_dir / "id_mapping.json"
    mapping_payload = {
        "total_candidates": len(candidates),
        "total_sheets": len(exported_sheets),
        "batch_count": batch_count,
        "sheets": [
            {
                "sheet_path": s.sheet_path,
                "batch_name": s.batch_name,
                "scene_id": s.scene_id,
                "grid": f"{s.cols}x{s.rows}",
                "photo_ids": s.photo_ids,
            }
            for s in exported_sheets
        ],
        "photos": id_mapping,
    }
    mapping_path.write_text(json.dumps(mapping_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return ContactSheetExportResult(
        output_dir=out_dir,
        prompt_path=prompt_path,
        mapping_path=mapping_path,
        total_candidates=len(candidates),
        total_sheets=len(exported_sheets),
        batch_count=batch_count,
        sheets=exported_sheets,
        prompt_text=PATH_C_PROMPT_TEMPLATE.strip() + "\n",
    )
