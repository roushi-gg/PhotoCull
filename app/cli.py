"""Phase 1 CLI runner: Layer 1 Scan -> Layer 1+2 Quality -> Level 1+2 Cluster -> Path A Local Score.

Usage:
    python -m app.cli --input "D:\\路径\\会议照片" --output "D:\\路径\\输出"
"""

from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.config import CullConfig
from app.core.cluster import (
    ClipVisualEncoder,
    cluster_projects_and_scenes,
    detect_burst_duplicates,
)
from app.core.quality import QualityInspector, apply_scene_relative_blur_check
from app.core.scanner import scan_directory
from app.core.scorer_local import LocalRuleScorer
from app.models_db.session_store import (
    PhotoRecord,
    PhotoScoreRecord,
    ProjectRecord,
    SceneRecord,
    SessionStore,
)


@dataclass
class Phase1PipelineResult:
    session_id: str
    db_path: Path
    csv_path: Path
    photos: list[PhotoRecord]
    projects: list[ProjectRecord]
    scenes: list[SceneRecord]
    scores: list[PhotoScoreRecord]


def run_phase1_pipeline(
    input_dir: Path,
    output_dir: Path | None = None,
    config: CullConfig | None = None,
    session_id: str | None = None,
    verbose: bool = True,
) -> Phase1PipelineResult:
    """Execute complete Phase 1 local engine pipeline and persist results to SQLite + CSV."""
    cfg = config or CullConfig()
    in_dir = Path(input_dir).resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {in_dir}")
    out_dir = Path(output_dir).resolve() if output_dir else (in_dir / "_photocull_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    sid = session_id or uuid.uuid4().hex[:12]
    cache_dir = out_dir / cfg.cache_dir_name
    db_path = out_dir / "photocull_session.db"
    csv_path = out_dir / "评分总表.csv"

    store = SessionStore(db_path)
    store.upsert_session(
        session_id=sid,
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        config_json=cfg.to_json(),
        status="scanning",
    )

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    try:
        _log(f"[1/5] 扫描与配对目录: {in_dir}")
        scan_warnings: list[str] = []
        photos = scan_directory(in_dir, cfg, cache_dir=cache_dir, warnings_out=scan_warnings)
        if scan_warnings:
            _log(f"      扫描告警 ({len(scan_warnings)} 条):")
            for w_msg in scan_warnings[:10]:
                _log(f"        - {w_msg}")
        if not photos:
            store.update_session_status(sid, "empty")
            store.export_report_csv(sid, csv_path)
            _log("      未发现可处理的图片文件。")
            return Phase1PipelineResult(
                session_id=sid,
                db_path=db_path,
                csv_path=csv_path,
                photos=[],
                projects=[],
                scenes=[],
                scores=[],
            )

        paired_n = sum(1 for p in photos if p.pair_status == "paired")
        png_only_n = sum(1 for p in photos if p.pair_status == "png_only")
        raw_only_n = sum(1 for p in photos if p.pair_status == "raw_only")
        raw_thumb_n = sum(1 for p in photos if p.preview_source == "raw_thumb")
        _log(
            f"      发现 {len(photos)} 组照片 (成对={paired_n}, 仅PNG={png_only_n}, 仅RAW={raw_only_n}; "
            f"RAW内嵌图极速提取={raw_thumb_n})"
        )

        store.update_session_status(sid, "inspecting")
        _log("[2/5] 执行本地视觉质检 (曝光 + MediaPipe Tasks 闭眼 + 主体区域锐度)...")
        with QualityInspector(cfg) as inspector:
            inspector.inspect_batch(photos)

        store.update_session_status(sid, "clustering")
        _log("[3/5] 执行一级项目时间切分 & ONNX CLIP 二级场景聚类...")
        clip_encoder = ClipVisualEncoder(cfg.clip_model_path())
        projects, scenes = cluster_projects_and_scenes(photos, cfg, encoder=clip_encoder)

        # Apply scene-relative blur refinement & optional burst dedup
        apply_scene_relative_blur_check(photos, scenes, cfg)
        burst_count = detect_burst_duplicates(photos, cfg)
        _log(
            f"      切分一级项目 {len(projects)} 个, 二级场景 {len(scenes)} 个"
            + (f", 标记连拍重复 {burst_count} 张" if burst_count else "")
        )

        store.update_session_status(sid, "scoring")
        _log("[4/5] 执行路径 A 纯本地动态权重评分...")
        scene_medians = {s.scene_id: s.median_sharpness for s in scenes}
        scorer = LocalRuleScorer(cfg)
        scores = scorer.score_batch(photos, scene_medians=scene_medians)

        _log("[5/5] 写入 SQLite 会话库并导出评分总表 CSV...")
        store.save_projects(sid, projects)
        store.save_scenes(sid, scenes)
        store.upsert_photos(sid, photos)
        store.upsert_scores(sid, scores)
        store.update_session_status(sid, "completed")
        store.export_report_csv(sid, csv_path)
    except Exception:
        store.update_session_status(sid, "failed")
        raise

    if verbose:
        _print_summary(projects, scenes, photos, scores, csv_path)

    return Phase1PipelineResult(
        session_id=sid,
        db_path=db_path,
        csv_path=csv_path,
        photos=photos,
        projects=projects,
        scenes=scenes,
        scores=scores,
    )


def _print_summary(
    projects: list[ProjectRecord],
    scenes: list[SceneRecord],
    photos: list[PhotoRecord],
    scores: list[PhotoScoreRecord],
    csv_path: Path,
) -> None:
    score_map = {s.uid: s for s in scores}
    print("\n================ PhotoCull 阶段一分析报告 ================")
    print(f"总照片组数: {len(photos)} | 通过初筛: {sum(1 for p in photos if not p.is_rejected)} | 待复核废片: {sum(1 for p in photos if p.is_rejected)}")

    print("\n--- 项目与场景结构 ---")
    for proj in projects:
        print(f"* [{proj.project_id}] {proj.display_name} ({proj.photo_count} 张)")
        for sc in [s for s in scenes if s.project_id == proj.project_id]:
            sc_photos = [p for p in photos if p.scene_id == sc.scene_id]
            rej_n = sum(1 for p in sc_photos if p.is_rejected)
            print(
                f"    - {sc.scene_id} ({sc.display_name}): {sc.photo_count} 张 "
                f"(合格 {sc.photo_count - rej_n} / 废片 {rej_n}, 场景中位锐度={sc.median_sharpness:.1f})"
            )

    rejected = [p for p in photos if p.is_rejected]
    print(f"\n--- 待复核废片清单 ({len(rejected)} 张) ---")
    for p in rejected:
        name = Path(p.png_path or p.raw_path or "").name
        qm = p.quality_metrics or {}
        print(
            f"  [{p.photo_id}] {name} | 原因={','.join(p.reject_reasons)} | "
            f"锐度={qm.get('subject_sharpness', 0):.1f} ({qm.get('sharpness_region', '')}) | "
            f"闭眼={qm.get('max_eye_blink', 0):.2f}"
        )

    print("\n--- 合格候选片本地基础分排行 (按总分降序) ---")
    passed = [p for p in photos if not p.is_rejected]
    passed.sort(key=lambda p: score_map[p.uid].total_score if p.uid in score_map else 0.0, reverse=True)
    for p in passed[:20]:
        sc = score_map[p.uid]
        name = Path(p.png_path or p.raw_path or "").name
        fix_tag = f" [可微调: {sc.fix_tip}]" if sc.fixable else ""
        print(
            f"  [{p.photo_id}] {p.scene_id} | 总分={sc.total_score:5.1f} "
            f"(技术={sc.tech_score:.0f} 构图={sc.comp_score:.0f} 光影={sc.light_score:.0f} "
            f"表情={sc.expr_score:.0f}) | {name}{fix_tag}"
        )

    print(f"\nCSV 报告已导出: {csv_path}")
    print("==========================================================\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photocull-cli",
        description="PhotoCull 阶段一本地核心引擎 CLI（Layer 1+2 初筛与路径 A 本地评分）",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="输入照片目录（支持中文路径）")
    parser.add_argument("--output", "-o", type=Path, default=None, help="输出缓存、SQLite 与 CSV 报告目录")
    parser.add_argument("--models-dir", type=Path, default=None, help="离线模型目录（默认 ./models）")
    parser.add_argument("--recursive", action="store_true", help="是否递归扫描子目录")
    parser.add_argument("--gap-minutes", type=float, default=120.0, help="一级项目切分时间断层阈值（分钟）")
    parser.add_argument("--cluster-threshold", type=float, default=0.28, help="二级场景聚类距离阈值（0.15-0.45）")
    parser.add_argument("--no-burst-dedup", action="store_true", help="关闭连拍极度重复自动标记")
    parser.add_argument("--quiet", action="store_true", help="静默模式（不打印详细控制台报告）")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 console output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    cfg = CullConfig(
        recursive=args.recursive,
        project_gap_minutes=args.gap_minutes,
        cluster_distance_threshold=args.cluster_threshold,
        enable_burst_dedup=not args.no_burst_dedup,
        models_dir=str(args.models_dir) if args.models_dir else None,
    )
    try:
        run_phase1_pipeline(
            input_dir=args.input,
            output_dir=args.output,
            config=cfg,
            verbose=not args.quiet,
        )
    except FileNotFoundError as exc:
        print(f"[错误] 文件或目录不存在: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[错误] 执行失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
