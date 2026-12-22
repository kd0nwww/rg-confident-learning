"""One-Command Artifact & Pipeline Reproduction Script (DEC-007, DEC-012 & DEC-013 / Phase 9).

Default (fast mode, ~5-15 seconds):
  Regenerates all 14 booktabs LaTeX tables (6 compact JGS main tables +
  8 full benchmark / Online Supplementary Information tables in manuscript/tables/)
  and all 6 publication figures (figures/fig1..fig6.pdf + .png) directly from
  frozen Phase 0-8A JSON logs in experiments/.

Full end-to-end mode (--full-pipeline):
  Re-executes Phases 0 -> 1 -> 2 -> 3 -> 3.5 -> 4 -> 5 sequentially from raw
  bwin archives placed in data/raw/bwin/ (multi-hour CPU run).

Usage:
  python src/reproduce_artifacts.py
  python src/reproduce_artifacts.py --full-pipeline
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import export_latex_tables  # noqa: E402
from src import plotting  # noqa: E402


FULL_PIPELINE_STEPS: tuple[tuple[str, list[str]], ...] = (
    (
        "Phase 0: Schema & Target-Integrity Audit",
        [
            sys.executable,
            "src/audit.py",
            "--mode",
            "full",
            "--mapping",
            "experiments/phase0_column_map.json",
            "--raw-dir",
            "data/raw",
            "--out-dir",
            "experiments",
            "--report",
            "reports/phase0_schema_audit.md",
        ],
    ),
    (
        "Phase 1: Leakage-Free Dual-bwin Feature Engineering",
        [
            sys.executable,
            "src/features.py",
            "--staged-dir",
            "data/processed/raw_parquet/bwin",
            "--out-dir",
            "data/processed",
            "--meta-out",
            "experiments/phase1_feature_schema.json",
            "--report",
            "reports/phase1_feature_audit.md",
        ],
    ),
    (
        "Phase 2: 5-Arm Core Modeling (LightGBM & CatBoost)",
        [sys.executable, "src/run_phase2.py"],
    ),
    (
        "Phase 3: 3-Contour Leakage-Free Validation",
        [
            sys.executable,
            "src/validation.py",
            "--out-json",
            "experiments/phase3_contours.json",
            "--report",
            "reports/phase3_validation_audit.md",
        ],
    ),
    (
        "Phase 3.5: Targeted Upgrades (Arms 6, 7, 8)",
        [sys.executable, "src/run_phase3_5_upgrades.py"],
    ),
    (
        "Phase 4: Triple-Estimator TreeSHAP Stability Audit",
        [
            sys.executable,
            "src/xai_audit.py",
            "--out-json",
            "experiments/phase4_xai_audit.json",
            "--report",
            "reports/phase4_xai_audit.md",
        ],
    ),
)


def reproduce_figures(exp_dir: Path, fig_dir: Path) -> list[Path]:
    """Regenerate publication figures deterministically from frozen artifacts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plotting.setup_pub_style()
    p3 = json.loads((exp_dir / "phase3_contours.json").read_text(encoding="utf-8"))
    p35 = json.loads((exp_dir / "phase3_5_upgrades.json").read_text(encoding="utf-8"))
    p4 = json.loads((exp_dir / "phase4_xai_audit.json").read_text(encoding="utf-8"))
    p6 = json.loads((exp_dir / "phase6a_hardening.json").read_text(encoding="utf-8"))

    plotting.plot_fig1_pareto_and_imbalance(p3, p35, fig_dir)
    plotting.plot_fig2_contour1_noise_recovery(p3, p35, fig_dir)

    lm_parquet = REPO_ROOT / "data" / "processed" / "livemonth_features.parquet"
    if lm_parquet.exists():
        plotting.plot_fig3_contour2_3_real_harm(p3, p35, fig_dir)
    else:
        src_fig3_pdf = REPO_ROOT / "figures" / "fig3_contour2_3_real_harm.pdf"
        src_fig3_png = REPO_ROOT / "figures" / "fig3_contour2_3_real_harm.png"
        dst_fig3_pdf = fig_dir / "fig3_contour2_3_real_harm.pdf"
        dst_fig3_png = fig_dir / "fig3_contour2_3_real_harm.png"
        if src_fig3_pdf.exists() and src_fig3_png.exists():
            if src_fig3_pdf.resolve() != dst_fig3_pdf.resolve():
                shutil.copy2(src_fig3_pdf, dst_fig3_pdf)
                shutil.copy2(src_fig3_png, dst_fig3_png)
            print(
                "[Reproduce] Note: data/processed/livemonth_features.parquet not present on raw-data-free clone; "
                "using pre-rendered figures/fig3_contour2_3_real_harm.{pdf,png}.",
                flush=True,
            )
        else:
            raise FileNotFoundError(
                f"Cannot generate Fig 3 without {lm_parquet} and pre-rendered {src_fig3_pdf} is missing."
            )

    plotting.plot_fig4_treeshap_group_shift(p4, fig_dir, p6=p6)
    plotting.plot_fig5_treeshap_oracle_and_stability(p4, fig_dir)
    plotting.plot_fig6_local_acute_explanations(p4, fig_dir, p6=p6)

    expected_stems = [
        "fig1_pareto_and_imbalance",
        "fig2_contour1_noise_recovery",
        "fig3_contour2_3_real_harm",
        "fig4_treeshap_group_shift",
        "fig5_treeshap_oracle_and_stability",
        "fig6_local_acute_explanations",
    ]
    outputs: list[Path] = []
    for stem in expected_stems:
        for ext in (".pdf", ".png"):
            p = fig_dir / f"{stem}{ext}"
            if not p.exists() or p.stat().st_size == 0:
                raise RuntimeError(f"Expected figure artifact missing or empty: {p}")
            outputs.append(p)
    return outputs


def run_full_pipeline() -> None:
    """Execute Phases 0-4 end-to-end from raw data in data/raw/bwin/."""
    raw_bwin = REPO_ROOT / "data" / "raw" / "bwin"
    if not raw_bwin.exists() or not any(p.name != ".gitkeep" for p in raw_bwin.iterdir()):
        raise FileNotFoundError(
            "Raw bwin archives not found in data/raw/bwin/. Download the public bwin LiveMonth and "
            "Cohort 3 packages from The Transparency Project (see README.md) before running --full-pipeline."
        )
    for title, cmd in FULL_PIPELINE_STEPS:
        print(f"\n[Full Pipeline] Starting {title} ...", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        elapsed = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"{title} failed with exit code {res.returncode} after {elapsed:.1f}s")
        print(f"[Full Pipeline] Completed {title} in {elapsed:.1f}s.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reproduce all manuscript LaTeX tables and publication figures (or full Phases 0-4 pipeline)."
    )
    ap.add_argument("--exp-dir", type=Path, default=REPO_ROOT / "experiments")
    ap.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "figures")
    ap.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "manuscript" / "tables")
    ap.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Re-run Phases 0-4 end-to-end from raw data/raw/bwin/ before regenerating figures and tables.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    if args.full_pipeline:
        run_full_pipeline()

    print("[Reproduce] Exporting 14 programmatic LaTeX tables (6 JGS main + 8 full/supplement) from frozen JSONs ...", flush=True)
    tables = export_latex_tables.export_all_tables(args.exp_dir, args.tables_dir)

    print("[Reproduce] Regenerating 6 publication figures (PDF + 300 DPI PNG) ...", flush=True)
    figs = reproduce_figures(args.exp_dir, args.fig_dir)

    elapsed = time.perf_counter() - t_start
    print(
        f"[Reproduce] Done in {elapsed:.2f}s — {len(tables)} LaTeX tables ({args.tables_dir}) "
        f"and {len(figs)} figure files ({args.fig_dir}) verified.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
