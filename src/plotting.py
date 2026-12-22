"""Phase 4 Publication-Grade Vector Figure Suite (DEC-006).

Generates all 6 colorblind-safe (Okabe-Ito) publication figures in vector PDF
AND 300 DPI PNG directly from frozen Phase 1/2/3/3.5/4 artifacts:
  1. fig1_pareto_and_imbalance.pdf (.png)
  2. fig2_contour1_noise_recovery.pdf (.png)
  3. fig3_contour2_3_real_harm.pdf (.png)
  4. fig4_treeshap_group_shift.pdf (.png)
  5. fig5_treeshap_oracle_and_stability.pdf (.png)
  6. fig6_local_acute_explanations.pdf (.png)

CLI: python src/plotting.py --out-dir figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.cleanlab_cal import RHO_MIN_DEFAULT  # noqa: E402
from src.models.upgrades import compute_shallow_probe_oof_cal, select_onesided_fp_prune_mask  # noqa: E402
from src.phase6a_part1 import COHORT3_SPLIT_GROUPS, LIVEMONTH_SPLIT_GROUPS  # noqa: E402
from src.run_phase2 import load_and_verify_cohorts  # noqa: E402

EXP_DIR = REPO_ROOT / "experiments"
DEFAULT_OUT_DIR = REPO_ROOT / "figures"

# Colorblind-safe Okabe-Ito palette
OI = {
    "black": "#111111",
    "grey": "#6E6E6E",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "light_grey": "#CCCCCC",
}

ARM_COLORS = {
    "oracle_clean": OI["black"],
    "oracle_clean_pg": OI["black"],
    "arm1a_raw": OI["grey"],
    "arm1b_raw_cal": "#999999",
    "arm2b_heur_gt30d": OI["sky"],
    "arm3a_pu_elkan_noto": OI["vermilion"],
    "arm3b_pu_pulsnar": "#A63603",
    "arm4a_cl_std_prune": "#B35806",
    "arm4b_cl_std_reweight": "#F1A340",
    "arm5a_cal_cl_prune": OI["orange"],
    "arm5b_cal_cl_reweight": "#E08214",
    "arm5c_cal_cl_reweight_bounded": "#8C510A",
    "arm6_am_cal_cl": OI["green"],
    "arm7_cl_pu_hybrid": OI["blue"],
    "arm8_prior_gce": OI["purple"],
}

ARM_LABELS = {
    "oracle_clean": "Oracle (Clean PG)",
    "oracle_clean_pg": "Oracle (Clean PG)",
    "arm1a_raw": "Arm 1a: Raw VSE",
    "arm1b_raw_cal": "Arm 1b: Raw Cal.",
    "arm2b_heur_gt30d": "Arm 2b: >30d Heur.",
    "arm3a_pu_elkan_noto": "Arm 3a: Elkan-Noto PU",
    "arm3b_pu_pulsnar": "Arm 3b: SNAR PU (PULSNAR-insp.)",
    "arm4a_cl_std_prune": "Arm 4a: Std. CL Prune",
    "arm4b_cl_std_reweight": "Arm 4b: Std. CL Rew.",
    "arm5a_cal_cl_prune": "Arm 5a: Cal-CL Prune",
    "arm5b_cal_cl_reweight": "Arm 5b: Cal-CL Rew.",
    "arm5c_cal_cl_reweight_bounded": "Arm 5c: Bounded Rew.",
    "arm6_am_cal_cl": "Arm 6: AM-Cal-CL (Ours)",
    "arm7_cl_pu_hybrid": "Arm 7: CL-PU Hybrid",
    "arm8_prior_gce": "Arm 8: Prior-GCE",
}

GROUP_COLORS = {
    "TENURE_VOLUME": OI["grey"],
    "TENURE_LONGEVITY": OI["grey"],
    "WAGERING_VOLUME": OI["sky"],
    "INTENSITY_STAKE": OI["blue"],
    "VOLATILITY_TRAJECTORY": OI["orange"],
    "LOSS_CHASING_BURN": OI["vermilion"],
    "PRODUCT_BREADTH": OI["purple"],
}

GROUP_SHORT = {
    "TENURE_VOLUME": "Tenure &\nVolume",
    "TENURE_LONGEVITY": "Tenure &\nLongevity",
    "WAGERING_VOLUME": "Wagering\nVolume",
    "INTENSITY_STAKE": "Intensity &\nStake",
    "VOLATILITY_TRAJECTORY": "Volatility &\nTrajectory",
    "LOSS_CHASING_BURN": "Loss-Chasing\n& Burn",
    "PRODUCT_BREADTH": "Product\nBreadth",
}

GROUP_SHORT_1L = {
    "TENURE_VOLUME": "Tenure/Vol",
    "TENURE_LONGEVITY": "Longevity",
    "WAGERING_VOLUME": "Volume",
    "INTENSITY_STAKE": "Intensity",
    "VOLATILITY_TRAJECTORY": "Volatility",
    "LOSS_CHASING_BURN": "Loss/Burn",
    "PRODUCT_BREADTH": "Prod.Br.",
}

GROUP_TAG_3 = {
    "TENURE_LONGEVITY": "LON",
    "WAGERING_VOLUME": "VOL",
    "INTENSITY_STAKE": "INT",
    "VOLATILITY_TRAJECTORY": "TRJ",
    "LOSS_CHASING_BURN": "LOS",
    "PRODUCT_BREADTH": "PRD",
}

_LM_FEAT_TO_SPLIT = {f: g for g, cols in LIVEMONTH_SPLIT_GROUPS.items() for f in cols}
_C3_FEAT_TO_SPLIT = {f: g for g, cols in COHORT3_SPLIT_GROUPS.items() for f in cols}


def _split_group_for_feat(cname: str, feat: str, fallback: str) -> str:
    mp = _LM_FEAT_TO_SPLIT if cname == "livemonth_doa" else _C3_FEAT_TO_SPLIT
    return mp.get(feat, fallback)


def setup_pub_style() -> None:
    """Configure clean publication-grade matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save figure as both vector PDF and 300 DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(
        f"  saved {stem}.pdf ({pdf_p.stat().st_size/1024:.1f} KB) & .png ({png_p.stat().st_size/1024:.1f} KB)",
        flush=True,
    )
    return pdf_p, png_p


def _clean_feat_name(f: str) -> str:
    return (
        f.replace("m1_", "")
        .replace("_log1p", " (log)")
        .replace("_signed_log", " (slog)")
        .replace("turnover", "turn.")
        .replace("active_days", "act. days")
        .replace("monetary", "mon.")
        .replace("distinct_products", "products")
        .replace("_", " ")
    )


def _merge_c2a(p3: dict[str, Any], p35: dict[str, Any], bb: str) -> dict[str, dict[str, float]]:
    merged = dict(p3["contour2"]["contour_2a_livemonth_prospective"]["backbones"][bb]["arms"])
    merged.update(p35["contour2"]["contour_2a_livemonth_prospective"]["backbones"][bb]["arms"])
    return merged


def _merge_c2c(p3: dict[str, Any], p35: dict[str, Any], prev: str, bb: str) -> dict[str, dict[str, Any]]:
    merged = dict(p3["contour2"]["contour_2c_imbalance_sweep"][prev]["backbones"][bb]["arms"])
    merged.update(p35["contour2"]["contour_2c_imbalance_sweep"][prev]["backbones"][bb]["arms"])
    return merged


def _merge_c1(p3: dict[str, Any], p35: dict[str, Any], regime: str, cfg: str, bb: str) -> dict[str, dict[str, Any]]:
    merged = dict(p3["contour1"][regime][cfg]["backbones"][bb]["arms"])
    merged.update(p35["contour1"][regime][cfg]["backbones"][bb]["arms"])
    return merged


def plot_fig1_pareto_and_imbalance(p3: dict[str, Any], p35: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: LiveMonth Pareto Frontier (log ECE_q vs Burn rho/Lift) & Cohort 3A Imbalance Sweep."""
    fig = plt.figure(figsize=(13.5, 5.6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.34)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # --- Panel A: LiveMonth DOA Prospective Harm vs R3 ECE_q (log x-axis) ---
    ax_a.axvspan(0.05, 0.72, color=OI["vermilion"], alpha=0.07, zorder=0)
    ax_a.text(0.18, 0.352, "Prior-Inflation\nDrift Zone\n(ECE_q > 0.05)", color=OI["vermilion"], fontsize=9, fontweight="bold", ha="center", va="top")

    plot_arms = [
        "arm1a_raw",
        "arm3a_pu_elkan_noto",
        "arm3b_pu_pulsnar",
        "arm4b_cl_std_reweight",
        "arm5a_cal_cl_prune",
        "arm5b_cal_cl_reweight",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    bb_markers = {"lightgbm": "o", "catboost": "D"}
    for bb in ("lightgbm", "catboost"):
        c2a = _merge_c2a(p3, p35, bb)
        for arm in plot_arms:
            if arm not in c2a:
                continue
            d = c2a[arm]
            x = max(d["clean_pg_ece_q"], 1e-4)
            y = d["all_spearman_fnl"]
            lift = d["all_burn_top5_lift5"]
            sz = 42.0 * (lift / 2.5) ** 1.4
            mk = "*" if arm == "arm6_am_cal_cl" else bb_markers[bb]
            if arm == "arm6_am_cal_cl":
                sz = 230 if bb == "lightgbm" else 200
            edge = OI["black"] if arm == "arm6_am_cal_cl" else "#222222"
            lw = 1.3 if arm == "arm6_am_cal_cl" else 0.7
            ax_a.scatter(
                x, y, s=sz, c=ARM_COLORS[arm], marker=mk, edgecolors=edge, linewidths=lw,
                alpha=0.92 if bb == "lightgbm" else 0.78, zorder=5 if arm == "arm6_am_cal_cl" else 3
            )

    # Connect LGB-CB pairs for key arms + clean annotations
    c2a_lgb = _merge_c2a(p3, p35, "lightgbm")
    c2a_cb = _merge_c2a(p3, p35, "catboost")
    annot_cfg = [
        ("arm6_am_cal_cl", "lightgbm", "Arm 6 AM-Cal-CL\n(ρ=0.336/0.342, Lift=4.0/4.3×)", (14, -6)),
        ("arm5a_cal_cl_prune", "catboost", "Arm 5a\nCal-CL", (-10, 14)),
        ("arm7_cl_pu_hybrid", "catboost", "Arm 7\nCL-PU", (12, 2)),
        ("arm1a_raw", "catboost", "Arm 1a Raw\n(LGB/CB)", (12, -16)),
        ("arm8_prior_gce", "lightgbm", "Arm 8 GCE", (10, 4)),
        ("arm5c_cal_cl_reweight_bounded", "catboost", "Arm 5c Bnd", (12, 4)),
        ("arm3a_pu_elkan_noto", "catboost", "Arm 3a PU\n(ECE=0.38/0.53)", (-76, 10)),
        ("arm5b_cal_cl_reweight", "catboost", "Arm 4b/5b\nUnb. Rew.", (-24, 18)),
        ("arm3b_pu_pulsnar", "catboost", "Arm 3b\nSNAR PU", (-22, 16)),
    ]
    for arm, bb_pick, txt, offset in annot_cfg:
        d = c2a_lgb[arm] if bb_pick == "lightgbm" else c2a_cb[arm]
        ax_a.annotate(
            txt,
            xy=(d["clean_pg_ece_q"], d["all_spearman_fnl"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if arm == "arm6_am_cal_cl" else "normal",
            color=OI["green"] if arm == "arm6_am_cal_cl" else "#222222",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "shrinkA": 0, "shrinkB": 4},
            zorder=6,
        )

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.006, 0.78)
    ax_a.set_ylim(0.140, 0.368)
    ax_a.set_xlabel("LiveMonth R3 Calibration Error — ECE_quantile (log scale, lower is better)")
    ax_a.set_ylabel("Prospective Months 2–24 Net-Loss Rank Correlation (Spearman ρ)")
    ax_a.set_title("(A) LiveMonth DOA Harm vs. Calibration Trade-Off")

    # Legend placed cleanly in open lower-left space below data cluster
    h_lgb = mlines.Line2D([], [], color="#444444", marker="o", linestyle="None", markersize=6.5, label="LightGBM (size ∝ Burn5 Lift@5%)")
    h_cb = mlines.Line2D([], [], color="#444444", marker="D", linestyle="None", markersize=6.0, label="CatBoost")
    h_star = mlines.Line2D([], [], color=OI["green"], marker="*", markeredgecolor=OI["black"], linestyle="None", markersize=11, label="Arm 6: AM-Cal-CL")
    ax_a.legend(handles=[h_lgb, h_cb, h_star], loc="lower left", frameon=True, fontsize=8.0)

    # --- Panel B1: Positive Retention across 10% -> 5% -> 2% ---
    prevs = ["10pct", "5pct", "2pct"]
    x_pos = np.arange(len(prevs))
    prev_labels = ["10% Pos", "5% Pos", "2% Pos"]
    for arm, ls_map in (
        ("arm4a_cl_std_prune", ("-", "--")),
        ("arm5a_cal_cl_prune", ("-", "--")),
        ("arm6_am_cal_cl", ("-", "--")),
    ):
        for bi, bb in enumerate(("lightgbm", "catboost")):
            vals = [_merge_c2c(p3, p35, pr, bb)[arm]["mean_pos_retained"] * 100.0 for pr in prevs]
            mk = "o" if bb == "lightgbm" else "s"
            lbl = f"{ARM_LABELS[arm].split(': ')[1]} ({'LGB' if bb=='lightgbm' else 'CB'})"
            ax_b1.plot(
                x_pos, vals, marker=mk, linestyle=ls_map[bi], color=ARM_COLORS[arm],
                linewidth=2.0 if arm == "arm6_am_cal_cl" else 1.5, markersize=5.5, label=lbl
            )
    ax_b1.axhline(25.0, color=OI["vermilion"], linestyle=":", linewidth=1.3, label="ρ_min = 25% Guardrail")
    ax_b1.set_xticks(x_pos)
    ax_b1.set_xticklabels(prev_labels)
    ax_b1.set_ylim(10, 86)
    ax_b1.set_ylabel("Retained Positives (%)")
    ax_b1.set_title("(B1) Cohort 3A Imbalance: Positive Retention")
    ax_b1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.20), ncol=2, fontsize=7.0, columnspacing=0.6)

    # --- Panel B2: Raw pi*/pi_obs prior inflation vs Arm 5c 1.0x Cap ---
    width = 0.24
    # Plot mean_pi_star_over_pi_obs for arm5b (raw inflation) vs effective 1.0x cap for arm5c
    for bi, bb in enumerate(("lightgbm", "catboost")):
        raw_infl = [_merge_c2c(p3, p35, pr, bb)["arm5b_cal_cl_reweight"]["mean_pi_star_over_pi_obs"] for pr in prevs]
        ece_5b = [_merge_c2c(p3, p35, pr, bb)["arm5b_cal_cl_reweight"]["mean"]["ece_quantile"] for pr in prevs]
        ece_5c = [_merge_c2c(p3, p35, pr, bb)["arm5c_cal_cl_reweight_bounded"]["mean"]["ece_quantile"] for pr in prevs]
        off = -width / 2 if bi == 0 else width / 2
        col = OI["vermilion"] if bi == 0 else OI["orange"]
        ax_b2.bar(
            x_pos + off, raw_infl, width=width * 0.9, color=col, alpha=0.85, edgecolor="#222222", linewidth=0.6,
            label=f"Raw π*/π_obs ({'LGB' if bi==0 else 'CB'})"
        )
        for xi, val in zip(x_pos + off, raw_infl):
            ax_b2.text(xi, val + 0.08, f"{val:.2f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_b2.axhline(1.0, color=OI["green"], linestyle="--", linewidth=1.8, label="Arm 5c Upper Cap (1.0× π_obs)")
    ax_b2.set_xticks(x_pos)
    ax_b2.set_xticklabels(prev_labels)
    ax_b2.set_ylim(0, max(raw_infl) * 1.32)
    ax_b2.set_ylabel("Prior Ratio (π* / π_obs)")
    ax_b2.set_title("(B2) Weak-Signal Prior Inflation vs. Arm 5c Cap")
    ax_b2.legend(loc="upper left", fontsize=7.8)

    save_fig(fig, out_dir, "fig1_pareto_and_imbalance")


def plot_fig2_contour1_noise_recovery(p3: dict[str, Any], p35: dict[str, Any], out_dir: Path) -> None:
    """Fig 2: Contour 1A PR-AUC & ECE_q Stress Test + RQ1 FP-Recall vs Acute <=30d PG Retention Trade-off."""
    fig = plt.figure(figsize=(13.5, 5.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.30)
    ax_pr = fig.add_subplot(gs[0, 0])
    ax_ece = fig.add_subplot(gs[1, 0], sharex=ax_pr)
    ax_rq1 = fig.add_subplot(gs[:, 1])

    cfgs = ["fp20_fn0", "fp35_fn0", "fp50_fn0", "fp35_fn20", "fp50_fn30"]
    cfg_labels = ["FP20\nFN0", "FP35\nFN0", "FP50\nFN0", "FP35\nFN20", "FP50\nFN30"]
    x = np.arange(len(cfgs))

    arms_show = [
        "oracle_clean",
        "arm1a_raw",
        "arm2b_heur_gt30d",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    markers = {
        "oracle_clean": "s",
        "arm1a_raw": "o",
        "arm2b_heur_gt30d": "^",
        "arm5a_cal_cl_prune": "D",
        "arm6_am_cal_cl": "*",
        "arm7_cl_pu_hybrid": "v",
        "arm8_prior_gce": "P",
    }

    # Plot mean across LGB & CB (with vertical range bars showing LGB vs CB) for clean crisp visualization
    for arm in arms_show:
        pr_lgb = [_merge_c1(p3, p35, "regime_1a_native", c, "lightgbm")[arm]["pooled"]["pr_auc"] for c in cfgs]
        pr_cb = [_merge_c1(p3, p35, "regime_1a_native", c, "catboost")[arm]["pooled"]["pr_auc"] for c in cfgs]
        pr_mean = 0.5 * (np.array(pr_lgb) + np.array(pr_cb))

        ece_lgb = [_merge_c1(p3, p35, "regime_1a_native", c, "lightgbm")[arm]["pooled"]["ece_quantile"] for c in cfgs]
        ece_cb = [_merge_c1(p3, p35, "regime_1a_native", c, "catboost")[arm]["pooled"]["ece_quantile"] for c in cfgs]
        ece_mean = 0.5 * (np.array(ece_lgb) + np.array(ece_cb))

        ls = "--" if arm == "oracle_clean" else ("-." if arm == "arm2b_heur_gt30d" else "-")
        lw = 2.4 if arm == "arm6_am_cal_cl" else (1.8 if arm == "oracle_clean" else 1.5)
        ms = 9.5 if arm == "arm6_am_cal_cl" else 5.8
        ax_pr.plot(x, pr_mean, marker=markers[arm], linestyle=ls, color=ARM_COLORS[arm], linewidth=lw, markersize=ms, label=ARM_LABELS[arm])
        ax_ece.plot(x, ece_mean, marker=markers[arm], linestyle=ls, color=ARM_COLORS[arm], linewidth=lw, markersize=ms)

    ax_pr.set_ylabel("Clean Test PR-AUC (↑)")
    ax_pr.set_title("(A) Contour 1A Semi-Synthetic Noise Stress Test (LGB/CB Mean)", pad=32)
    ax_pr.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.3, columnspacing=0.7, handlelength=1.6)
    plt.setp(ax_pr.get_xticklabels(), visible=False)

    ax_ece.set_xticks(x)
    ax_ece.set_xticklabels(cfg_labels)
    ax_ece.set_ylabel("Clean Test ECE_quantile (↓)")
    ax_ece.set_xlabel("Injected Training-Fold Noise Configuration")

    # --- Panel B: RQ1 Trade-off Scatter (FP-Recall % vs Acute <=30d PG Retention %) ---
    # Gather Contour 1A (fp20_fn0, fp35_fn0, fp35_fn20) and Contour 1B (fp35_fn0, fp35_fn20)
    tradeoff_specs = [
        ("regime_1a_native", "fp20_fn0", "1A: FP20", "o"),
        ("regime_1a_native", "fp35_fn20", "1A: FP35/FN20", "s"),
        ("regime_1b_imbalanced_5pct", "fp35_fn0", "1B (5%): FP35", "^"),
        ("regime_1b_imbalanced_5pct", "fp35_fn20", "1B (5%): FP35/FN20", "D"),
    ]
    for arm in ("arm2b_heur_gt30d", "arm5a_cal_cl_prune", "arm6_am_cal_cl"):
        for reg, cfg, tag, mk in tradeoff_specs:
            d_lgb = _merge_c1(p3, p35, reg, cfg, "lightgbm")[arm]["rq1"]
            d_cb = _merge_c1(p3, p35, reg, cfg, "catboost")[arm]["rq1"]
            fpr = 50.0 * (d_lgb["fp_prune_recall"] + d_cb["fp_prune_recall"])
            acr = 50.0 * (d_lgb["acute_le30d_pg_retention"] + d_cb["acute_le30d_pg_retention"])
            sz = 115 if arm == "arm6_am_cal_cl" else 85
            ax_rq1.scatter(
                fpr, acr, s=sz, c=ARM_COLORS[arm], marker=mk, edgecolors="#111111", linewidths=0.8, zorder=4
            )

    # Draw arrows from arm5a -> arm6 for each regime to show simultaneous dominance on BOTH axes!
    for reg, cfg, tag, _ in tradeoff_specs:
        d5l = _merge_c1(p3, p35, reg, cfg, "lightgbm")["arm5a_cal_cl_prune"]["rq1"]
        d5c = _merge_c1(p3, p35, reg, cfg, "catboost")["arm5a_cal_cl_prune"]["rq1"]
        d6l = _merge_c1(p3, p35, reg, cfg, "lightgbm")["arm6_am_cal_cl"]["rq1"]
        d6c = _merge_c1(p3, p35, reg, cfg, "catboost")["arm6_am_cal_cl"]["rq1"]
        x5, y5 = 50.0 * (d5l["fp_prune_recall"] + d5c["fp_prune_recall"]), 50.0 * (d5l["acute_le30d_pg_retention"] + d5c["acute_le30d_pg_retention"])
        x6, y6 = 50.0 * (d6l["fp_prune_recall"] + d6c["fp_prune_recall"]), 50.0 * (d6l["acute_le30d_pg_retention"] + d6c["acute_le30d_pg_retention"])
        ax_rq1.annotate(
            "", xy=(x6, y6), xytext=(x5, y5),
            arrowprops={"arrowstyle": "->", "color": OI["green"], "lw": 1.4, "shrinkA": 5, "shrinkB": 5},
            zorder=3,
        )

    ax_rq1.annotate(
        "Arm 2b (>30d Heuristic):\n81–99% FP-Recall, but\n0.0% Acute ≤30d PG Retained!",
        xy=(93.0, 2.0), xytext=(55.5, 18.0),
        fontsize=7.6, fontweight="bold", color=OI["blue"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EEF7FC", "ec": OI["sky"]},
        arrowprops={"arrowstyle": "->", "color": OI["sky"], "lw": 1.2},
    )
    ax_rq1.annotate(
        "Arm 6 improves BOTH\nFP-Recall (+10.1–17.7 pp) &\nAcute Retention (+13.5–17.4 pp)\nin 5% Imbalanced 1B!",
        xy=(52.0, 56.5), xytext=(42.5, 74.0),
        fontsize=7.8, fontweight="bold", color=OI["green"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EDF8F4", "ec": OI["green"]},
        arrowprops={"arrowstyle": "->", "color": OI["green"], "lw": 1.2},
    )

    ax_rq1.set_xlim(4, 102)
    ax_rq1.set_ylim(-6, 108)
    ax_rq1.set_xlabel("False-Positive Noise Recall — FP-Recall (%) (↑)")
    ax_rq1.set_ylabel("Acute ≤30d Clean PG Retention (%) (↑)")
    ax_rq1.set_title("(B) RQ1 Trade-Off: Noise Removal vs. Acute PG Safety")

    leg_arms = [
        mpatches.Patch(color=ARM_COLORS[a], label=ARM_LABELS[a])
        for a in ("arm6_am_cal_cl", "arm5a_cal_cl_prune", "arm2b_heur_gt30d")
    ]
    leg_reg = [
        mlines.Line2D([], [], color="#333333", marker=mk, linestyle="None", markersize=6.5, label=tag)
        for _, _, tag, mk in tradeoff_specs
    ]
    ax_rq1.legend(handles=leg_arms + leg_reg, loc="lower left", fontsize=7.3, ncol=1)

    save_fig(fig, out_dir, "fig2_contour1_noise_recovery")


def _reconstruct_lm_r3_arm6_flags() -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct exact arm6 majority-retain mask for LiveMonth R3 (n=176)."""
    cohorts, _ = load_and_verify_cohorts()
    c = cohorts["livemonth_doa"]
    X, y_noisy, folds = c["X"], c["y_noisy"], c["outer_fold"]
    prune_cnt = np.zeros(len(y_noisy), dtype=np.int32)
    for f in range(5):
        tr = folds != f
        psx_cal, _ = compute_shallow_probe_oof_cal(X[tr], y_noisy[tr], outer_fold=f, seed=42)
        km, _ = select_onesided_fp_prune_mask(y_noisy[tr], psx_cal, rho_min=RHO_MIN_DEFAULT)
        tr_idx = np.where(tr)[0]
        prune_cnt[tr_idx[~km]] += 1
    r3_mask = c["reason_ca"] == 3
    fnl_r3 = c["df"]["future_net_loss"].to_numpy().astype(np.float64)[r3_mask]
    retained_r3 = prune_cnt[r3_mask] < 2
    return fnl_r3, retained_r3


def plot_fig3_contour2_3_real_harm(p3: dict[str, Any], p35: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: LiveMonth R3 arm6 Retained vs Pruned Burn + Cohort 3A Acute Repeat-RG & Control Latent FN."""
    fnl_r3, ret_r3 = _reconstruct_lm_r3_arm6_flags()
    r3_stats = p35["contour3_arm6"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]
    assert int(np.sum(ret_r3)) == r3_stats["n_retained"], "Reconstructed R3 retained count mismatch!"

    fig = plt.figure(figsize=(13.6, 5.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.15, 0.95], wspace=0.32, hspace=0.40)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # --- Panel A1: LiveMonth R3 Retained vs Pruned signed log1p(future_net_loss) ---
    slog_fnl = np.sign(fnl_r3) * np.log1p(np.abs(fnl_r3))
    groups_a1 = [slog_fnl[~ret_r3], slog_fnl[ret_r3]]
    labels_a1 = [
        f"Arm 6 Pruned R3\n(n={int(np.sum(~ret_r3))}, Burn5={r3_stats['burn_top5pct_pru_pct']:.1f}%)",
        f"Arm 6 Retained R3\n(n={int(np.sum(ret_r3))}, Burn5={r3_stats['burn_top5pct_ret_pct']:.1f}%)",
    ]
    parts = ax_a1.violinplot(groups_a1, positions=[0, 1], widths=0.58, showmeans=False, showmedians=False, showextrema=False)
    for pc, col in zip(parts["bodies"], [OI["grey"], OI["green"]]):
        pc.set_facecolor(col)
        pc.set_alpha(0.35)
        pc.set_edgecolor(col)
    bp = ax_a1.boxplot(
        groups_a1, positions=[0, 1], widths=0.22, patch_artist=True, showfliers=False,
        medianprops={"color": OI["black"], "linewidth": 2.0}
    )
    for box, col in zip(bp["boxes"], [OI["grey"], OI["green"]]):
        box.set_facecolor(col)
        box.set_alpha(0.72)

    rng = np.random.default_rng(42)
    for idx_g, (vals_g, col) in enumerate(zip(groups_a1, [OI["grey"], OI["green"]])):
        jit = rng.normal(idx_g, 0.055, size=len(vals_g))
        ax_a1.scatter(jit, vals_g, s=14, color=col, alpha=0.55, edgecolors="none", zorder=3)

    ax_a1.set_xticks([0, 1])
    ax_a1.set_xticklabels(labels_a1, fontsize=9.0)
    ax_a1.set_ylabel("Signed log1p(M2–24 Loss)")
    ax_a1.set_title("(A1) LiveMonth R3 Prospective Harm: Arm 6 Retained vs. Pruned", pad=8)
    ax_a1.text(
        0.5, 0.94,
        f"Med €{r3_stats['features']['future_net_loss']['med_ret']:.0f} vs €{r3_stats['features']['future_net_loss']['med_pru']:.0f} "
        f"(Cliff's d={r3_stats['features']['future_net_loss']['cliffs_delta']:+.2f}, p={r3_stats['features']['future_net_loss']['mwu_p']:.1e})\n"
        f"Top-5% Burn Separation: 5.7× (28.0% vs 4.95%, Fisher p={r3_stats['burn_top5pct_fisher_p']:.1e})",
        transform=ax_a1.transAxes, ha="center", va="top", fontsize=8.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EDF8F4", "ec": OI["green"]},
    )
    ax_a1.set_ylim(min(slog_fnl) - 0.8, max(slog_fnl) + 3.2)

    # --- Panel A2: Month-1 Behavioral Cliff's delta (R3 Retained vs Pruned) ---
    m1_feats = [
        ("m1_total_stake_log1p", "M1 Total Stake"),
        ("m1_sd_daily_stake_log1p", "M1 Daily Stake SD"),
        ("m1_active_days", "M1 Active Days"),
        ("m1_stake_slope", "M1 Stake Slope"),
        ("m1_net_loss_signed_log", "M1 Net Loss"),
        ("m1_loss_chase_asymmetry", "M1 Loss-Chase Asym."),
    ]
    d_vals = [r3_stats["features"][k]["cliffs_delta"] for k, _ in m1_feats]
    y_a2 = np.arange(len(m1_feats))
    ax_a2.barh(y_a2, d_vals, color=OI["green"], alpha=0.85, edgecolor="#222222", linewidth=0.6)
    for yi, dv in zip(y_a2, d_vals):
        ax_a2.text(dv + 0.02, yi, f"d={dv:+.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold")
    ax_a2.set_yticks(y_a2)
    ax_a2.set_yticklabels([lbl for _, lbl in m1_feats], fontsize=8.6)
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0, 0.92)
    ax_a2.set_xlabel("Cliff's δ (Retained > Pruned)")
    ax_a2.set_title("(A2) Month-1 Behavioral Separation Inside R3 Closers")

    # --- Panel B1: Cohort 3A Acute <=30d Retention & Repeat-RG Rate ---
    ac_arm6 = p35["contour3_arm6"]["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]
    ac_arm5 = p3["contour3"]["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]
    cats_b1 = ["Arm 6\nAM-Cal-CL", "Arm 5a\nCal-CL", "Arm 2b\n>30d Heur."]
    x_b1 = np.arange(len(cats_b1))
    w_b1 = 0.27
    ret_rates = [ac_arm6["retained_pct"], ac_arm5["retained_pct"], 0.0]
    rep_ret = [ac_arm6["repeat_rg_rate"]["ret_pct"], ac_arm5["repeat_rg_rate"]["ret_pct"], 0.0]
    all_ac_rep = (
        ac_arm6["n_retained"] * ac_arm6["repeat_rg_rate"]["ret_pct"]
        + ac_arm6["n_pruned"] * ac_arm6["repeat_rg_rate"]["pru_pct"]
    ) / max(ac_arm6["n_total"], 1)
    rep_pru = [ac_arm6["repeat_rg_rate"]["pru_pct"], ac_arm5["repeat_rg_rate"]["pru_pct"], all_ac_rep]

    b_ret = ax_b1.bar(x_b1 - w_b1, ret_rates, width=w_b1, color=OI["green"], edgecolor="#222222", lw=0.6, label="Acute ≤30d Retained (%)")
    b_rr = ax_b1.bar(x_b1, rep_ret, width=w_b1, color=OI["blue"], edgecolor="#222222", lw=0.6, label="Repeat-RG in Retained (%)")
    b_rp = ax_b1.bar(x_b1 + w_b1, rep_pru, width=w_b1, color=OI["grey"], alpha=0.8, edgecolor="#222222", lw=0.6, label="Repeat-RG in Pruned (%)")
    for bars in (b_ret, b_rr, b_rp):
        for bar in bars:
            h = bar.get_height()
            ax_b1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax_b1.set_xticks(x_b1)
    ax_b1.set_xticklabels(cats_b1, fontsize=9.0)
    ax_b1.set_ylim(0, 78)
    ax_b1.set_ylabel("Percentage (%)")
    ax_b1.set_title("(B1) Cohort 3A Acute ≤30d Retention & Repeat-RG Rate")
    ax_b1.legend(loc="upper right", fontsize=7.6)

    # --- Panel B2: Cohort 3A CONTROL Latent FN Contrast (n=248 vs 1,496) ---
    ctrl_fn = p3["contour3"]["cohort3a_full"]["lightgbm"]["control_latent_fn"]
    fn_feats = [
        ("total_turnover_log1p", "Total Turnover (log)"),
        ("sd_daily_turnover_log1p", "Daily Turnover SD"),
        ("total_hold_signed_log", "Total Net Loss / Hold"),
        ("n_distinct_products_all", "Product Breadth"),
        ("loss_day_share", "Loss-Day Share"),
    ]
    d_fn = [ctrl_fn["features"][k]["cliffs_delta"] for k, _ in fn_feats]
    y_b2 = np.arange(len(fn_feats))
    ax_b2.barh(y_b2, d_fn, color=OI["vermilion"], alpha=0.85, edgecolor="#222222", linewidth=0.6)
    for yi, dv in zip(y_b2, d_fn):
        ax_b2.text(dv + 0.02, yi, f"d={dv:+.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold")
    ax_b2.set_yticks(y_b2)
    ax_b2.set_yticklabels([lbl for _, lbl in fn_feats], fontsize=8.6)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 1.0)
    ax_b2.set_xlabel("Cliff's δ (CL-Flagged Control Latent FN > Clean Control)")
    ax_b2.set_title(f"(B2) Cohort 3A Control Latent FNs (n={ctrl_fn['n_flagged_fn']} vs {ctrl_fn['n_clean_ctrl']})")

    save_fig(fig, out_dir, "fig3_contour2_3_real_harm")


def plot_fig4_treeshap_group_shift(
    p4: dict[str, Any],
    out_dir: Path,
    p6: dict[str, Any] | None = None,
) -> None:
    """Fig 4 (RQ3 Centerpiece): Orthogonal Split-Taxonomy Attribution Shares (Path, IPW-Interv & GPI)."""
    if p6 is None:
        p6 = json.loads((EXP_DIR / "phase6a_hardening.json").read_text(encoding="utf-8"))
    bi = p6["block_i"]["cohorts"]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.4))
    arms = [
        "arm1a_raw",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
        "oracle_clean_pg",
    ]
    arm_short = ["Arm 1a\nRaw", "Arm 5a\nCal-CL", "Arm 6\nAM-CL", "Arm 7\nCL-PU", "Arm 8\nGCE", "Oracle\nClean PG"]

    cohorts_cfg = [
        (
            "livemonth_doa",
            "LiveMonth DOA (N=16,989)",
            ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN"],
            "interventional_ipw",
            "gpi_burn5_split",
            ("Path-Dependent TreeSHAP (100% OOS)", "IPW Interventional TreeSHAP (200 BG)", "Burn5 Grouped Permutation Imp. (PR)"),
        ),
        (
            "cohort3a_full",
            "Cohort 3A (N=3,729)",
            ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN", "PRODUCT_BREADTH"],
            "interventional_unweighted",
            "gpi_c3_clean_strict_split",
            ("Path-Dependent TreeSHAP (100% OOS)", "Interventional TreeSHAP (200 BG)", "Clean-Strict Grouped Permutation Imp."),
        ),
    ]

    for row_i, (cname, ctitle, groups, iv_key, gpi_key, col_titles) in enumerate(cohorts_cfg):
        bd_lgb = bi[cname]["backbones"]["lightgbm"]
        bd_cb = bi[cname]["backbones"]["catboost"]
        x = np.arange(len(groups))
        n_arms = len(arms)
        bw = 0.82 / n_arms

        for col_i, (ekey, etitle) in enumerate((("tree_path_dependent", col_titles[0]), (iv_key, col_titles[1]), (gpi_key, col_titles[2]))):
            ax = axes[row_i, col_i]
            is_gpi = col_i == 2
            for ai, arm in enumerate(arms):
                offset = (ai - (n_arms - 1) / 2.0) * bw
                vals = []
                err_lo = []
                err_hi = []
                cb_vals = []
                for g in groups:
                    if is_gpi:
                        v = bd_lgb[ekey][arm]["groups"][g]["pr_positive_share"] * 100.0
                        vc = bd_cb[ekey][arm]["groups"][g]["pr_positive_share"] * 100.0
                        vals.append(v)
                        cb_vals.append(vc)
                        err_lo.append(0.0)
                        err_hi.append(0.0)
                    else:
                        gs_d = bd_lgb[ekey]["global_shares"][arm]["group_shares"][g]
                        gs_c = bd_cb[ekey]["global_shares"][arm]["group_shares"][g]
                        v = gs_d["est"] * 100.0
                        vals.append(v)
                        cb_vals.append(gs_c["est"] * 100.0)
                        err_lo.append(max(0.0, (gs_d["est"] - gs_d["ci_low"]) * 100.0))
                        err_hi.append(max(0.0, (gs_d["ci_high"] - gs_d["est"]) * 100.0))

                ax.bar(
                    x + offset, vals, width=bw * 0.92, color=ARM_COLORS[arm], alpha=0.88,
                    edgecolor="#111111" if arm in ("arm6_am_cal_cl", "oracle_clean_pg") else "#444444",
                    linewidth=1.0 if arm in ("arm6_am_cal_cl", "oracle_clean_pg") else 0.5,
                    label=arm_short[ai].replace("\n", " ") if (row_i == 0 and col_i == 0) else None,
                )
                if not is_gpi:
                    ax.errorbar(
                        x + offset, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111",
                        elinewidth=0.9, capsize=1.6, zorder=5
                    )
                ax.scatter(
                    x + offset, cb_vals, s=16, marker="D", facecolor="white",
                    edgecolor=ARM_COLORS[arm], linewidths=1.0, zorder=6
                )

            ax.set_xticks(x)
            ax.set_xticklabels([GROUP_SHORT[g] for g in groups], fontsize=8.0)
            ax.set_title(etitle, fontsize=10.0)
            if col_i == 0:
                ax.set_ylabel(f"{ctitle}\nAttribution Share (%)")
            if is_gpi:
                ax.set_ylim(0, 82 if row_i == 0 else 56)
                ax.set_ylabel("GPI Positive Share (%)", fontsize=8.8)
            else:
                ax.set_ylim(0, 44 if row_i == 0 else 36)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    cb_marker = mlines.Line2D([], [], color="white", marker="D", markeredgecolor="#222222", markersize=5.5, linestyle="None", label="CatBoost (bar=LightGBM, 95% CI)")
    handles.append(cb_marker)
    labels.append("CatBoost overlay (bars = LightGBM ± 95% CI)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=9.0, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, out_dir, "fig4_treeshap_group_shift")


def plot_fig5_treeshap_oracle_and_stability(p4: dict[str, Any], out_dir: Path) -> None:
    """Fig 5: Top-10 Feature Attribution Shift Dumbbell Plot + Oracle Alignment Gain Forest & Fold Stability."""
    fig = plt.figure(figsize=(14.5, 7.6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.05, 0.95], wspace=0.34, hspace=0.36)
    ax_lm = fig.add_subplot(gs[0, 0])
    ax_c3 = fig.add_subplot(gs[1, 0])
    ax_for = fig.add_subplot(gs[0, 1])
    ax_stab = fig.add_subplot(gs[1, 1])

    # --- Panel A (Left): Top-10 Feature Shift Dumbbell (arm1a -> arm6 vs oracle, LightGBM Path) ---
    for ax, cname, title in (
        (ax_lm, "livemonth_doa", "(A1) LiveMonth DOA: Top-10 Feature Attribution Shifts"),
        (ax_c3, "cohort3a_full", "(A2) Cohort 3A: Top-10 Feature Attribution Shifts"),
    ):
        top10 = p4["cohorts"][cname]["backbones"]["lightgbm"]["tree_path_dependent"]["feature_shifts_arm6_vs_1a"][:10]
        y = np.arange(len(top10))
        for yi, r in enumerate(top10):
            s1a = r["arm1a_share"] * 100.0
            s6 = r["arm6_share"] * 100.0
            sorc = r["oracle_share"] * 100.0
            sp_grp = _split_group_for_feat(cname, r["feature"], r["group"])
            gcol = GROUP_COLORS[sp_grp]
            ax.plot([s1a, s6], [yi, yi], color=gcol, linewidth=2.2, alpha=0.85, zorder=2)
            ax.scatter(s1a, yi, s=46, color=OI["grey"], edgecolors="#222222", lw=0.7, zorder=4, label="Arm 1a Raw" if yi == 0 else None)
            ax.scatter(s6, yi, s=56, marker="s", color=OI["green"], edgecolors="#111111", lw=0.8, zorder=5, label="Arm 6 AM-Cal-CL" if yi == 0 else None)
            ax.scatter(sorc, yi, s=85, marker="*", color=OI["black"], zorder=6, label="Oracle Clean PG" if yi == 0 else None)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [
                f"{_clean_feat_name(r['feature'])} [{GROUP_TAG_3.get(_split_group_for_feat(cname, r['feature'], r['group']), 'GRP')}]"
                for r in top10
            ],
            fontsize=8.4,
        )
        ax.invert_yaxis()
        ax.set_xlabel("Global Mean |TreeSHAP| Share (%)")
        ax.set_title(title, fontsize=10.3)
        if cname == "livemonth_doa":
            ax.legend(loc="lower right", fontsize=8.0)

    # --- Panel B1 (Top-Right): Forest Plot of Delta Cosine to Clean Oracle (95% CIs) ---
    arms_f = ["arm2b_heur_gt30d", "arm5a_cal_cl_prune", "arm6_am_cal_cl", "arm7_cl_pu_hybrid", "arm8_prior_gce"]
    arm_short = ["Arm 2b\n>30d", "Arm 5a\nCal-CL", "Arm 6\nAM-CL", "Arm 7\nCL-PU", "Arm 8\nGCE"]
    y_base = np.arange(len(arms_f))
    offsets = [
        ("livemonth_doa", "lightgbm", "tree_path_dependent", -0.24, "o", True, OI["green"], "LM LGB Path"),
        ("livemonth_doa", "lightgbm", "interventional", -0.10, "o", False, OI["green"], "LM LGB Interv"),
        ("livemonth_doa", "catboost", "tree_path_dependent", 0.04, "D", True, OI["blue"], "LM CB Path"),
        ("cohort3a_full", "lightgbm", "tree_path_dependent", 0.16, "s", True, OI["orange"], "C3A LGB Path"),
        ("cohort3a_full", "catboost", "tree_path_dependent", 0.28, "^", True, OI["purple"], "C3A CB Path"),
    ]
    ax_for.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=1)
    for cname, bb, mode, dy, mk, filled, col, lbl in offsets:
        ests, los, his = [], [], []
        for arm in arms_f:
            dc = p4["cohorts"][cname]["backbones"][bb][mode]["oracle_alignment"][arm]["delta_vs_arm1a"]["cosine_sim"]
            ests.append(dc["est"])
            los.append(max(0.0, dc["est"] - dc["ci_low"]))
            his.append(max(0.0, dc["ci_high"] - dc["est"]))
        ax_for.errorbar(
            ests, y_base + dy, xerr=[los, his], fmt=mk, color=col,
            mfc=col if filled else "white", mec=col, markersize=5.5, elinewidth=1.1, capsize=2.0, label=lbl, zorder=4
        )
    ax_for.set_yticks(y_base)
    ax_for.set_yticklabels(arm_short, fontsize=8.8)
    ax_for.invert_yaxis()
    ax_for.set_xlabel("Δ Cosine Similarity to Clean-PG Oracle vs. Arm 1a (95% CI)")
    ax_for.set_title("(B1) Clean-Oracle Attribution Alignment Gain (Forest Plot)")
    ax_for.legend(loc="lower left", fontsize=7.6, ncol=2)

    # --- Panel B2 (Bottom-Right): Cross-Fold Stability (Spearman rho across 10 fold pairs) ---
    arms_s = ["arm1a_raw", "arm2b_heur_gt30d", "arm5a_cal_cl_prune", "arm6_am_cal_cl", "arm7_cl_pu_hybrid", "arm8_prior_gce", "oracle_clean_pg"]
    s_labels = ["1a", "2b", "5a", "6", "7", "8", "Orc"]
    xs = np.arange(len(arms_s))
    w = 0.20
    stab_series = [
        ("livemonth_doa", "lightgbm", "tree_path_dependent", -1.5 * w, OI["green"], "LM LGB Path"),
        ("livemonth_doa", "lightgbm", "interventional", -0.5 * w, OI["sky"], "LM LGB Interv"),
        ("cohort3a_full", "lightgbm", "tree_path_dependent", 0.5 * w, OI["orange"], "C3A LGB Path"),
        ("cohort3a_full", "catboost", "tree_path_dependent", 1.5 * w, OI["purple"], "C3A CB Path"),
    ]
    for cname, bb, mode, dx, col, lbl in stab_series:
        means = [p4["cohorts"][cname]["backbones"][bb][mode]["cross_fold_stability"][a]["spearman_rho_mean"] for a in arms_s]
        stds = [p4["cohorts"][cname]["backbones"][bb][mode]["cross_fold_stability"][a]["spearman_rho_std"] for a in arms_s]
        ax_stab.bar(xs + dx, means, yerr=stds, width=w * 0.92, color=col, alpha=0.88, edgecolor="#222222", lw=0.5, capsize=1.8, label=lbl)
    ax_stab.set_xticks(xs)
    ax_stab.set_xticklabels(s_labels, fontsize=9.0)
    ax_stab.set_ylim(0.32, 1.06)
    ax_stab.set_ylabel("Cross-Fold Stability (Spearman ρ)")
    ax_stab.set_xlabel("Model Arm")
    ax_stab.set_title("(B2) Cross-Fold Explanation Stability (10 Outer-Fold Pairs)")
    ax_stab.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), fontsize=7.5, ncol=2, framealpha=0.92)

    save_fig(fig, out_dir, "fig5_treeshap_oracle_and_stability")


def plot_fig6_local_acute_explanations(
    p4: dict[str, Any],
    out_dir: Path,
    p6: dict[str, Any] | None = None,
) -> None:
    """Fig 6: Local Sub-Population Explanations under Orthogonal Split Taxonomy (LiveMonth R3 Burn & Cohort 3A Acute)."""
    if p6 is None:
        p6 = json.loads((EXP_DIR / "phase6a_hardening.json").read_text(encoding="utf-8"))
    bi = p6["block_i"]["cohorts"]

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 7.8), gridspec_kw={"height_ratios": [1.0, 1.15]})

    panels = [
        (
            0,
            "livemonth_doa",
            "livemonth_r3_top5pct_burn",
            "LiveMonth R3 Top-5% Prospective Burn",
            ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN"],
        ),
        (
            1,
            "cohort3a_full",
            "cohort3a_acute_le30d_verified_pg",
            "Cohort 3A Acute ≤30d VERIFIED_PG",
            ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN", "PRODUCT_BREADTH"],
        ),
    ]
    models_show = ["arm1a_raw", "arm6_am_cal_cl", "oracle_clean_pg"]
    m_labels = ["Arm 1a Raw", "Arm 6 AM-Cal-CL", "Oracle Clean PG"]

    for col_i, cname, subkey, ptitle, groups in panels:
        loc_pd4 = p4["cohorts"][cname]["backbones"]["lightgbm"]["local_subpop_audit"][subkey]["tree_path_dependent"]
        loc_iv4 = p4["cohorts"][cname]["backbones"]["lightgbm"]["local_subpop_audit"][subkey]["interventional"]
        loc_pd6 = bi[cname]["backbones"]["lightgbm"]["local_subpop_audit_split"][subkey]["tree_path_dependent"]
        loc_iv6 = bi[cname]["backbones"]["lightgbm"]["local_subpop_audit_split"][subkey]["interventional"]
        n_u = loc_pd4["n_users"]

        # Top row: Grouped orthogonal semantic group shares (Path bars + Interv diamonds)
        ax_top = axes[0, col_i]
        x = np.arange(len(groups))
        w = 0.26
        for mi, m in enumerate(models_show):
            off = (mi - 1) * w
            vp = [loc_pd6["models"][m]["group_shares"][g] * 100.0 for g in groups]
            vi = [loc_iv6["models"][m]["group_shares"][g] * 100.0 for g in groups]
            ax_top.bar(
                x + off, vp, width=w * 0.92, color=ARM_COLORS[m], alpha=0.88,
                edgecolor="#111111" if m != "arm1a_raw" else "#555555", lw=0.8,
                label=m_labels[mi] if col_i == 0 else None,
            )
            ax_top.scatter(x + off, vi, s=26, marker="D", facecolor="white", edgecolor=ARM_COLORS[m], lw=1.1, zorder=5)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([GROUP_SHORT[g] for g in groups], fontsize=8.2)
        ax_top.set_ylabel("Local Group |TreeSHAP| Share (%)")
        ax_top.set_ylim(0, 44 if col_i == 0 else 34)
        ax_top.set_title(f"({'A' if col_i==0 else 'B'}1) {ptitle} (n={n_u}): Orthogonal Group Shares")
        if col_i == 0:
            h, l = ax_top.get_legend_handles_labels()
            h.append(mlines.Line2D([], [], color="white", marker="D", mec="#222222", ms=5.5, ls="None"))
            l.append("Interventional (bars=Path)")
            ax_top.legend(h, l, loc="upper left", fontsize=8.0)

        # Bottom row: Top-5 signed positive local feature drivers for Arm 6 vs Arm 1a & Oracle
        ax_bot = axes[1, col_i]
        top5_arm6 = loc_pd4["models"]["arm6_am_cal_cl"]["top5_signed_positive_drivers"]
        feats5 = [r["feature"] for r in top5_arm6]
        iv_map6 = {r["feature"]: r["mean_signed_shap"] for r in loc_iv4["models"]["arm6_am_cal_cl"]["top5_signed_positive_drivers"]}
        pd_map1a = {r["feature"]: r["mean_signed_shap"] for r in loc_pd4["models"]["arm1a_raw"]["top5_signed_positive_drivers"]}
        pd_maporc = {r["feature"]: r["mean_signed_shap"] for r in loc_pd4["models"]["oracle_clean_pg"]["top5_signed_positive_drivers"]}

        y5 = np.arange(len(feats5))
        vals6 = [r["mean_signed_shap"] for r in top5_arm6]
        sp_grps5 = [_split_group_for_feat(cname, r["feature"], r["group"]) for r in top5_arm6]
        cols5 = [GROUP_COLORS[g] for g in sp_grps5]
        ax_bot.barh(y5, vals6, height=0.58, color=cols5, alpha=0.88, edgecolor="#111111", lw=0.7)
        max_x_row = max(vals6)
        for yi, (r, sp_g) in enumerate(zip(top5_arm6, sp_grps5)):
            fn = r["feature"]
            v6 = r["mean_signed_shap"]
            pts_row = [v6]
            if fn in iv_map6:
                ax_bot.scatter(iv_map6[fn], yi, s=36, marker="D", facecolor="white", edgecolor="#111111", lw=1.1, zorder=5)
                pts_row.append(iv_map6[fn])
            if fn in pd_map1a:
                ax_bot.scatter(pd_map1a[fn], yi, s=42, marker="o", facecolor=OI["grey"], edgecolor="#111111", lw=0.8, zorder=6)
                pts_row.append(pd_map1a[fn])
            if fn in pd_maporc:
                ax_bot.scatter(pd_maporc[fn], yi, s=70, marker="*", facecolor=OI["black"], edgecolor="#111111", lw=0.5, zorder=7)
                pts_row.append(pd_maporc[fn])
            x_txt = max(pts_row) + 0.028 * max(vals6)
            max_x_row = max(max_x_row, x_txt)
            ax_bot.text(x_txt, yi, f"+{v6:.3f} [{GROUP_TAG_3.get(sp_g, 'GRP')}]", va="center", ha="left", fontsize=8.2, fontweight="bold")

        ax_bot.set_yticks(y5)
        ax_bot.set_yticklabels([_clean_feat_name(f) for f in feats5], fontsize=8.8)
        ax_bot.invert_yaxis()
        ax_bot.set_xlim(0, max(max_x_row * 1.32, max(vals6) * 1.50))
        ax_bot.set_xlabel("Mean Signed Local TreeSHAP Log-Odds Contribution (+Risk)")
        sub_tag = "LiveMonth" if col_i == 0 else "Cohort 3A"
        ax_bot.set_title(f"({'A' if col_i==0 else 'B'}2) Arm 6 Top-5 Positive Risk Drivers ({sub_tag})")

        if col_i == 1:
            g_handles = [mpatches.Patch(color=GROUP_COLORS[g], label=f"{GROUP_SHORT_1L[g]} [{GROUP_TAG_3[g]}]") for g in groups]
            m_handles = [
                mlines.Line2D([], [], color="white", marker="D", mec="#111111", ms=5.5, ls="None", label="Arm 6 Interv."),
                mlines.Line2D([], [], color=OI["grey"], marker="o", mec="#111111", ms=5.5, ls="None", label="Arm 1a (if top-5)"),
                mlines.Line2D([], [], color=OI["black"], marker="*", ms=8.0, ls="None", label="Oracle (if top-5)"),
            ]
            fig.legend(
                handles=g_handles + m_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.02),
                fontsize=8.0,
                ncol=5,
                frameon=True,
                columnspacing=1.0,
                handletextpad=0.5,
            )

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig(fig, out_dir, "fig6_local_acute_explanations")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Phase 4 publication-grade vector figures (DEC-006).")
    ap.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pre-phase4-only", action="store_true", help="Generate only Figs 1-3 before phase4 JSON exists.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    setup_pub_style()
    print("[Plotting] Loading frozen experiment JSONs ...", flush=True)
    p3 = json.loads((args.exp_dir / "phase3_contours.json").read_text(encoding="utf-8"))
    p35 = json.loads((args.exp_dir / "phase3_5_upgrades.json").read_text(encoding="utf-8"))

    plot_fig1_pareto_and_imbalance(p3, p35, args.out_dir)
    plot_fig2_contour1_noise_recovery(p3, p35, args.out_dir)
    plot_fig3_contour2_3_real_harm(p3, p35, args.out_dir)

    if not args.pre_phase4_only:
        p4_path = args.exp_dir / "phase4_xai_audit.json"
        if not p4_path.exists():
            raise FileNotFoundError(f"Missing {p4_path}; run src/xai_audit.py first.")
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        p6 = json.loads((args.exp_dir / "phase6a_hardening.json").read_text(encoding="utf-8"))
        plot_fig4_treeshap_group_shift(p4, args.out_dir, p6=p6)
        plot_fig5_treeshap_oracle_and_stability(p4, args.out_dir)
        plot_fig6_local_acute_explanations(p4, args.out_dir, p6=p6)

    print(f"[Plotting] All figures saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
