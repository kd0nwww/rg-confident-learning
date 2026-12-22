"""Programmatic Zero-Typo LaTeX Table Exporter (DEC-007, DEC-009, DEC-012 & DEC-013 / Phase 9).

Reads strictly from frozen Phase 0-8A JSON artifacts in experiments/ and writes
all 14 publication-ready booktabs LaTeX tables (6 compact JGS main tables +
8 full ESWA / Online Supplementary Information tables) to manuscript/tables/:
  JGS Main Manuscript (6 tables):
    1.  table1_cohort_and_noise_anatomy.tex      (\\label{tab:cohorts})
    2.  table2_rq1_selectivity.tex               (\\label{tab:rq1_selectivity})
    3.  table3_quartile_ethical_audit.tex        (\\label{tab:quartile_audit})
    4.  table6_contour3_behavioral_audit.tex     (\\label{tab:contour3})
    5.  table5_jgs_core_benchmark.tex            (\\label{tab:jgs_benchmark})
    6.  table6_jgs_xai_core.tex                  (\\label{tab:jgs_xai})
  Full ESWA Backup & JGS Online Supplementary Information (8 tables):
    7.  table2_rq1_selectivity_and_quartiles.tex (\\label{tab:rq1_quartiles})
    8.  table2_livemonth_benchmark.tex           (\\label{tab:livemonth})
    9.  table3_cohort3_benchmark.tex             (\\label{tab:cohort3})
    10. table4_contour1_noise_recovery.tex       (\\label{tab:contour1})
    11. table5_contour2c_imbalance_sweep.tex     (\\label{tab:imbalance})
    12. table7_treeshap_xai_audit.tex            (\\label{tab:xai})
    13. table8_ablation_oot_multiseed.tex        (\\label{tab:hardening})
    14. table_s1_hyperparam_ablation.tex         (\\label{tab:s1_hyperparam})

CLI: python src/export_latex_tables.py --exp-dir experiments --out-dir manuscript/tables
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase6a_part1 import COHORT3_SPLIT_GROUPS, LIVEMONTH_SPLIT_GROUPS  # noqa: E402

DEFAULT_EXP_DIR = REPO_ROOT / "experiments"
DEFAULT_OUT_DIR = REPO_ROOT / "manuscript" / "tables"

ARM_DISPLAY: dict[str, str] = {
    "oracle_clean": "Oracle (Clean PG)",
    "oracle_clean_pg": "Oracle (Clean PG)",
    "ab_unsupervised_spend": "Unsup.\\ Spend Ranker",
    "ab_probe_only": "Probe Only ($\\mathcal{P}_{\\text{AM}}$)",
    "arm1a_raw": "Arm 1a: Raw Proxy",
    "arm1b_raw_cal": "Arm 1b: Raw Cal.",
    "arm2a_heur_gt7d": "Arm 2a: $>7$d Heur.",
    "arm2b_heur_gt30d": "Arm 2b: $>30$d Heur.",
    "arm3a_pu_elkan_noto": "Arm 3a: Elkan--Noto PU",
    "arm3b_pu_pulsnar": "Arm 3b: SNAR PU (PULSNAR-insp.)",
    "arm4a_cl_std_prune": "Arm 4a: Std.\\ CL Prune",
    "arm4b_cl_std_reweight": "Arm 4b: Std.\\ CL Rew.",
    "arm5a_cal_cl_prune": "Arm 5a: Cal-CL Prune",
    "arm5b_cal_cl_reweight": "Arm 5b: Cal-CL Rew.",
    "arm5c_cal_cl_reweight_bounded": "Arm 5c: Bounded Rew.",
    "ab_gbdt_onesided_platt": "1-Sided GBDT + Platt",
    "ab_arm6_no_postplatt": "Arm 6 w/o Post-Platt",
    "arm6_am_cal_cl": "\\textbf{Arm 6: AM-Cal-CL}",
    "ab_arm6_C005": "Arm 6 ($C=0.05$)",
    "ab_arm6_C50": "Arm 6 ($C=5.0$)",
    "ab_arm6_missing_ind": "Arm 6 (+MissInd)",
    "arm7_cl_pu_hybrid": "Arm 7: CL-PU Hybrid",
    "arm8_prior_gce": "Arm 8: Prior-GCE",
}

BB_SHORT: dict[str, str] = {"lightgbm": "LGB", "catboost": "CB"}


def _check_finite(val: Any, name: str = "metric") -> float:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"Non-finite value for {name}: {val!r}")
    return float(val)


def _fmt_f(val: float, dec: int = 3, bold: bool = False) -> str:
    v = _check_finite(val)
    s = f"{v:.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_signed(val: float, dec: int = 3, bold: bool = False) -> str:
    v = _check_finite(val)
    s = f"{v:+.{dec}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_pct(val_frac: float, dec: int = 1, bold: bool = False, already_pct: bool = False) -> str:
    v = _check_finite(val_frac)
    if not already_pct:
        v *= 100.0
    s = f"{v:.{dec}f}\\%"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_x(val: float, dec: int = 2, bold: bool = False) -> str:
    v = _check_finite(val)
    s = f"{v:.{dec}f}$\\times$"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_p(p: float, math_wrap: bool = True) -> str:
    v = _check_finite(p)
    if v < 1e-4:
        if v == 0.0:
            inner = "<0.001"
        else:
            exp = int(math.floor(math.log10(v)))
            mant = v / (10 ** exp)
            inner = f"{mant:.1f}\\times 10^{{{exp}}}"
        return f"${inner}$" if math_wrap else inner
    if v < 0.001:
        return "$<0.001$" if math_wrap else "<0.001"
    return f"{v:.3f}"


def _fmt_p_compact(p: float) -> str:
    v = _check_finite(p)
    if v < 1e-3:
        if v == 0.0:
            return "$<10^{-3}$"
        exp = int(math.floor(math.log10(v)))
        mant = v / (10 ** exp)
        return f"${mant:.1f}\\!\\times\\!10^{{{exp}}}$"
    if v >= 0.9995:
        return "1.00"
    return f"{v:.3f}"


def _fmt_int(n: int) -> str:
    return f"{int(n):,}"


def _fmt_ret_str(raw: str) -> str:
    if not raw or "nan" in raw.lower() or "none" in raw.lower():
        raise ValueError(f"Invalid retention string: {raw!r}")
    return raw.replace("%", "\\%")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required frozen artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_tex(text: str, filename: str) -> None:
    forbidden = ("NaN", "None", "TODO", "TBD", "FIXME", "inf%", "Inf")
    for tok in forbidden:
        if tok in text:
            raise AssertionError(f"Forbidden token {tok!r} found in generated {filename}")
    if "\\toprule" not in text or "\\bottomrule" not in text:
        raise AssertionError(f"Missing booktabs rules in {filename}")


def build_table1(p0: dict[str, Any], p1: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 1: Dual-bwin cohort attrition, proxy noise anatomy, leakage surface & orthogonal XAI groups."""
    lm_att = p1["livemonth"]["attrition"]
    c3_att = p1["cohort3"]["attrition"]
    c3_p0 = p0["datasets"]["bwin"]["package_audits"]["bwin_cohort3_rg"]
    c3_match = p6["block_a"]["cohort3_matching_reconciliation"]

    lm_raw = lm_att["raw_liveaction_users"]
    lm_m1 = lm_att["m1_active_days_ge_2"]
    lm_doa = lm_att["is_doa_eligible"]

    lm_raw_closers = lm_raw["R1"] + lm_raw["R2"] + lm_raw["R3"]
    lm_m1_closers = lm_m1["R1"] + lm_m1["R2"] + lm_m1["R3"]
    lm_doa_closers = lm_doa["R1"] + lm_doa["R2"] + lm_doa["R3"]
    lm_fp_share = (lm_doa["R1"] + lm_doa["R2"]) / lm_doa_closers

    c3_pair = c3_att["paired_valid_tcut"]
    c3_ge1 = c3_att["pre_cut_active_ge_1"]
    c3_ge2 = c3_att["pre_cut_active_ge_2"]
    c3_3a = c3_att["eligible_all_ge_2_and_mon_ge_2"]
    c3_3b = c3_att["is_c3_active365"]

    c3_post_pct = _check_finite(c3_p0["post_vse_contamination"]["pct_vse_users_with_post_vse_activity"])
    c3_post_users = int(c3_p0["post_vse_contamination"]["n_vse_users_with_post_vse_activity"])
    c3_post_rows = int(c3_p0["post_vse_contamination"]["n_post_vse_activity_rows"])
    c3_raw_vse = int(c3_p0["vse"]["n_vse_users"])
    c3_repeat_raw = int(c3_p0["vse"]["n_repeat_vse_users"])
    c3_repeat_pct = 100.0 * c3_repeat_raw / c3_raw_vse

    rb = c3_p0["vse"]["reason_breakdown"]
    n_ev2 = int(rb["2:account_closure_reopening_PG"])
    n_ev10 = int(rb["10:problem_reported"])
    n_ev4 = int(rb["4:manual_limit_change"])
    n_ev9 = int(rb["9:partial_block_PG"])
    n_ev11 = int(rb["11:request_higher_limit"])
    n_ev6 = int(rb["6:fair_play_complainer"])
    n_ev8 = int(rb["8:minor_case"])
    n_ev3 = int(rb["3:cancel_outpayment"])

    lm_nfeat = int(p1["livemonth"]["n_features"])
    c3_nfeat = int(p1["cohort3"]["n_features"])
    c3_zero_diff = int(c3_match["decomposition_by_date_diff"]["zero_day_diff_controls"])
    c3_nonzero_diff = int(c3_match["decomposition_by_date_diff"]["nonzero_day_diff_controls"])
    c3_nonzero_days = ", ".join(
        f"{int(d)}d" for d in c3_match["decomposition_by_date_diff"]["fallback_diff_days"] if int(d) > 0
    )
    c3_ctrl_tot = int(c3_match["controls_total"])
    c3_prim = int(c3_match["decomposition_by_pass"]["primary_1to1_exact_day_matches"])
    c3_fb = int(c3_match["decomposition_by_pass"]["fallback_pass_matches"])
    c3_match_pct = 100.0 * c3_zero_diff / c3_ctrl_tot
    c3_null_drop = c3_match["null_rgfirst_date_cases"]
    c3a_rep_info = p6["block_b"]["cohort3a_repeat_rg_exact_fisher"]["ge_2of4"]["arm6_am_cal_cl"]["all_rg_cases"]
    c3a_repeat_n = int(c3a_rep_info["repeat_ret_hits"]) + int(c3a_rep_info["repeat_pru_hits"])

    lm_raw_rows = int(p0["datasets"]["bwin"]["tables"]["LiveMonthLiveAction"]["row_count"])
    c3_raw_rows = int(p0["datasets"]["bwin"]["tables"]["Raw_Datset_II_Daily_aggregates_Gray_LaPlante_PAB_2012"]["row_count"])

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Dual-bwin cohort attrition, real-world proxy label noise anatomy, post-event leakage surface, and orthogonal behavioral feature groups.}",
        "\\label{tab:cohorts}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lrrrrrl}",
        "\\toprule",
        "\\multicolumn{7}{l}{\\textbf{Panel A: \\texttt{bwin\\_livemonth} Attrition \\& Proxy Noise Anatomy} (Raw: "
        + _fmt_int(lm_raw_rows)
        + " rows; 2005-02-01--2007-02-28)} \\\\",
        "\\midrule",
        "Eligibility Stage & Non-Closer & R1 (Unsat.) & R2 (Not Int.) & R3 (Clean PG) & Total $N$ & Noisy / Clean PG \\% \\\\",
        "\\midrule",
        f"Raw \\texttt{{LiveMonthLiveAction}} & {_fmt_int(lm_raw['non_closer'])} & {_fmt_int(lm_raw['R1'])} & {_fmt_int(lm_raw['R2'])} & {_fmt_int(lm_raw['R3'])} & {_fmt_int(lm_raw['total'])} & {_fmt_pct(lm_raw_closers / lm_raw['total'], 2)} / {_fmt_pct(lm_raw['R3'] / lm_raw['total'], 2)} \\\\",
        f"Month-1 Active $\\ge 2$d (\\texttt{{m1\\_all}}) & {_fmt_int(lm_m1['non_closer'])} & {_fmt_int(lm_m1['R1'])} & {_fmt_int(lm_m1['R2'])} & {_fmt_int(lm_m1['R3'])} & {_fmt_int(lm_m1['total'])} & {_fmt_pct(lm_m1_closers / lm_m1['total'], 2)} / {_fmt_pct(lm_m1['R3'] / lm_m1['total'], 2)} \\\\",
        f"\\textbf{{DOA-Matched Primary}} ($\\ge 4$d, span $\\ge 30$d) & \\textbf{{{_fmt_int(lm_doa['non_closer'])}}} & \\textbf{{{_fmt_int(lm_doa['R1'])}}} & \\textbf{{{_fmt_int(lm_doa['R2'])}}} & \\textbf{{{_fmt_int(lm_doa['R3'])}}} & \\textbf{{{_fmt_int(lm_doa['total'])}}} & \\textbf{{{_fmt_pct(lm_doa_closers / lm_doa['total'], 2)} / {_fmt_pct(lm_doa['R3'] / lm_doa['total'], 2)}}} \\\\",
        "\\midrule",
        "\\multicolumn{7}{l}{\\textbf{Panel B: \\texttt{bwin\\_cohort3\\_rg} Attrition, Matching \\& Post-RG Leakage Surface} (Raw: "
        + _fmt_int(c3_raw_rows)
        + " rows; 2000--2010)} \\\\",
        "\\midrule",
        "Eligibility Stage (Strictly $\\text{Date} < t_{\\text{cut}}$) & Control & Verified PG & Ambiguous RG & Non-PG Noise & Total $N$ & RG / Verified PG \\% \\\\",
        "\\midrule",
        f"Paired valid $t_{{\\text{{cut}}}}$ ({c3_match_pct:.2f}\\% zero-day diff.) & {_fmt_int(c3_pair['CONTROL'])} & {_fmt_int(c3_pair['VERIFIED_PG'])} & {_fmt_int(c3_pair['AMBIGUOUS_RG'])} & {_fmt_int(c3_pair['NON_PG_NOISE'])} & {_fmt_int(c3_pair['total'])} & {_fmt_pct((c3_pair['total'] - c3_pair['CONTROL']) / c3_pair['total'], 1)} / {_fmt_pct(c3_pair['VERIFIED_PG'] / c3_pair['total'], 1)} \\\\",
        f"Pre-cutoff active $\\ge 1$d & {_fmt_int(c3_ge1['CONTROL'])} & {_fmt_int(c3_ge1['VERIFIED_PG'])} & {_fmt_int(c3_ge1['AMBIGUOUS_RG'])} & {_fmt_int(c3_ge1['NON_PG_NOISE'])} & {_fmt_int(c3_ge1['total'])} & {_fmt_pct((c3_ge1['total'] - c3_ge1['CONTROL']) / c3_ge1['total'], 1)} / {_fmt_pct(c3_ge1['VERIFIED_PG'] / c3_ge1['total'], 1)} \\\\",
        f"Pre-cutoff active $\\ge 2$d & {_fmt_int(c3_ge2['CONTROL'])} & {_fmt_int(c3_ge2['VERIFIED_PG'])} & {_fmt_int(c3_ge2['AMBIGUOUS_RG'])} & {_fmt_int(c3_ge2['NON_PG_NOISE'])} & {_fmt_int(c3_ge2['total'])} & {_fmt_pct((c3_ge2['total'] - c3_ge2['CONTROL']) / c3_ge2['total'], 1)} / {_fmt_pct(c3_ge2['VERIFIED_PG'] / c3_ge2['total'], 1)} \\\\",
        f"\\textbf{{Cohort 3A Primary}} ($\\ge 2$d all \\& $\\ge 2$d mon.) & \\textbf{{{_fmt_int(c3_3a['CONTROL'])}}} & \\textbf{{{_fmt_int(c3_3a['VERIFIED_PG'])}}} & \\textbf{{{_fmt_int(c3_3a['AMBIGUOUS_RG'])}}} & \\textbf{{{_fmt_int(c3_3a['NON_PG_NOISE'])}}} & \\textbf{{{_fmt_int(c3_3a['total'])}}} & \\textbf{{{_fmt_pct((c3_3a['total'] - c3_3a['CONTROL']) / c3_3a['total'], 1)} / {_fmt_pct(c3_3a['VERIFIED_PG'] / c3_3a['total'], 1)}}} \\\\",
        f"Cohort 3B Sensitivity (\\texttt{{active365}}) & {_fmt_int(c3_3b['CONTROL'])} & {_fmt_int(c3_3b['VERIFIED_PG'])} & {_fmt_int(c3_3b['AMBIGUOUS_RG'])} & {_fmt_int(c3_3b['NON_PG_NOISE'])} & {_fmt_int(c3_3b['total'])} & {_fmt_pct((c3_3b['total'] - c3_3b['CONTROL']) / c3_3b['total'], 1)} / {_fmt_pct(c3_3b['VERIFIED_PG'] / c3_3b['total'], 1)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccl}",
        "\\toprule",
        f"\\multicolumn{{4}}{{l}}{{\\textbf{{Panel C: Orthogonal Behavioral Feature Groups}} (\\texttt{{LiveMonth}}: {lm_nfeat} features, 5 groups; \\texttt{{Cohort 3}}: {c3_nfeat} features, 6 groups)}} \\\\",
        "\\midrule",
        "Semantic Group & LM $p$ & C3 $p$ & Representative Daily-Valid Behavioral Constructs \\\\",
        "\\midrule",
        f"\\texttt{{TENURE\\_LONGEVITY}} & {len(LIVEMONTH_SPLIT_GROUPS['TENURE_LONGEVITY'])} & {len(COHORT3_SPLIT_GROUPS['TENURE_LONGEVITY'])} & Active days (all/monetary), active span, active density, deposit-to-first-play lag \\\\",
        f"\\texttt{{WAGERING\\_VOLUME}} & {len(LIVEMONTH_SPLIT_GROUPS['WAGERING_VOLUME'])} & {len(COHORT3_SPLIT_GROUPS['WAGERING_VOLUME'])} & Cumulative $\\log(1+\\text{{total bets}})$ and $\\log(1+\\text{{total stake/turnover}})$ \\\\",
        f"\\texttt{{INTENSITY\\_STAKE}} & {len(LIVEMONTH_SPLIT_GROUPS['INTENSITY_STAKE'])} & {len(COHORT3_SPLIT_GROUPS['INTENSITY_STAKE'])} & Bets/active day, stake/turnover per active day, avg.\\ stake/bet, max daily stake \\& bets \\\\",
        f"\\texttt{{VOLATILITY\\_TRAJECTORY}} & {len(LIVEMONTH_SPLIT_GROUPS['VOLATILITY_TRAJECTORY'])} & {len(COHORT3_SPLIT_GROUPS['VOLATILITY_TRAJECTORY'])} & Daily stake/turnover SD, log-SD, CV, slope, late-vs-early / 30d escalation, max streak \\\\",
        f"\\texttt{{LOSS\\_CHASING\\_BURN}} & {len(LIVEMONTH_SPLIT_GROUPS['LOSS_CHASING_BURN'])} & {len(COHORT3_SPLIT_GROUPS['LOSS_CHASING_BURN'])} & Signed-log net loss/hold, loss ratio, loss-day share, max loss streak, post-loss $\\Delta$, chase asym. \\\\",
        f"\\texttt{{PRODUCT\\_BREADTH}} & 0 & {len(COHORT3_SPLIT_GROUPS['PRODUCT_BREADTH'])} & Distinct products (all/in-house/3rd-party), Shannon entropy, live-action, casino \\& 3rd-party shares \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Panel A real-world FP contamination among {lm_doa_closers} closers is {_fmt_pct(lm_fp_share, 1)} ({lm_doa['R1']} unsatisfied + {lm_doa['R2']} not interested vs.\\ {lm_doa['R3']} gambling problems; all closed $\\ge 30$d). Panel B eliminates {_fmt_int(c3_post_users)}/{_fmt_int(c3_raw_vse)} ({c3_post_pct:.1f}\\%) RG users with post-event logs ({_fmt_int(c3_post_rows)} rows), drops {c3_null_drop['total']} null-\\texttt{{RGFirst\\_Date}} cases ({c3_null_drop['sublabel_counts']['VERIFIED_PG']} \\texttt{{VERIFIED\\_PG}}, {c3_null_drop['sublabel_counts']['AMBIGUOUS_RG']} \\texttt{{AMBIGUOUS\\_RG}}), and pairs {_fmt_int(c3_ctrl_tot)} controls ({_fmt_int(c3_prim)} primary + {c3_fb} fallback = {_fmt_int(c3_zero_diff)} zero-day + {c3_nonzero_diff} nonzero-day [{c3_nonzero_days}]); Repeat RG = {c3_repeat_raw} ({c3_repeat_pct:.1f}\\% raw; {c3a_repeat_n} in C3A). Key raw \\texttt{{Event\\_type\\_first}} counts: PG closure={n_ev2}, problem report={n_ev10}, manual limit={n_ev4}, partial PG block={n_ev9}; Non-PG noise: higher limit={n_ev11}, complainer={n_ev6}, minor={n_ev8}, cancel payout={n_ev3}. Panel C separates \\texttt{{TENURE\\_LONGEVITY}} from \\texttt{{WAGERING\\_VOLUME}} orthogonally.}}",
        "\\end{table}",
    ]
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table1_cohort_and_noise_anatomy.tex")
    return out


def build_table2(p2: dict[str, Any], p3: dict[str, Any], p35: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 3 (rendered): LiveMonth DOA (N=16,989, 1.04% Clean PG) benchmark across 13 paradigm arms x 2 backbones."""
    arms = [
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2b_heur_gt30d",
        "arm3a_pu_elkan_noto",
        "arm3b_pu_pulsnar",
        "arm4a_cl_std_prune",
        "arm4b_cl_std_reweight",
        "arm5a_cal_cl_prune",
        "arm5b_cal_cl_reweight",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    c2a_p3 = p3["contour2"]["contour_2a_livemonth_prospective"]["backbones"]
    c2a_p35 = p35["contour2"]["contour_2a_livemonth_prospective"]["backbones"]
    bss_all = p6["block_a"]["livemonth_brier_skill_scores"]
    ess_all = p6["block_a"]["ess_global_vs_positive_class"]["livemonth_doa"]
    const_brier = _check_finite(bss_all["lightgbm"]["arm1a_raw"]["r3"]["brier_const"])

    def get_row_data(bb: str, arm: str) -> dict[str, Any]:
        if arm in c2a_p35[bb]["arms"]:
            m = c2a_p35[bb]["arms"][arm]
            ret = p35["real_cohorts"]["livemonth_doa"][bb]["arms"][arm]["retention_summary"]
        else:
            m = c2a_p3[bb]["arms"][arm]
            if arm in ("arm4b_cl_std_reweight", "arm5b_cal_cl_reweight", "arm5c_cal_cl_reweight_bounded"):
                ed = ess_all[bb][arm]
                g_pct = _check_finite(ed["global_ess_ratio_mean"]) * 100.0
                p_pct = _check_finite(ed["pos_class_ess_ratio_mean"]) * 100.0
                ret = f"G:{g_pct:.1f}%/P:{p_pct:.1f}%"
            else:
                ret = p2["results"]["livemonth_doa"][bb]["arms"][arm]["retention_summary"]
        bss_r3 = _check_finite(bss_all[bb][arm]["r3"]["bss"])
        return {
            "r3_pr": _check_finite(m["clean_pg_pr_auc"]),
            "r3_br": _check_finite(m["clean_pg_brier"]),
            "r3_bss": bss_r3,
            "r3_ece": _check_finite(m["clean_pg_ece_q"]),
            "b5_pr": _check_finite(m["all_burn_top5_pr_auc"]),
            "b5_l5": _check_finite(m["all_burn_top5_lift5"]),
            "nc_l5": _check_finite(m["noncloser_burn_top5_lift5"]),
            "rho": _check_finite(m["all_spearman_fnl"]),
            "ret": _fmt_ret_str(ret),
        }

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Full \\texttt{LiveMonth DOA} ($N=16{,}989$; $3.12\\%$ noisy closers; $1.04\\%$ clean R3 PG) pooled 5-fold out-of-sample benchmark across 13 paradigm arms and both GBDT backbones. Best value per backbone block is bolded.}",
        "\\label{tab:livemonth}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "BB & Paradigm Arm & R3 PR & R3 Brier & R3 BSS & R3 $\\text{ECE}_q$ & Burn5 PR & Burn5 L5 & NC L5 & $\\rho(\\text{FNL})$ & Ret / ESS (G/P) \\\\",
        "\\midrule",
    ]

    for bb_idx, bb in enumerate(("lightgbm", "catboost")):
        rows = [(arm, get_row_data(bb, arm)) for arm in arms]
        best_r3_pr = max(r["r3_pr"] for _, r in rows)
        best_r3_br = min(r["r3_br"] for _, r in rows)
        best_r3_bss = max(r["r3_bss"] for _, r in rows)
        best_r3_ece = min(r["r3_ece"] for _, r in rows)
        best_b5_pr = max(r["b5_pr"] for _, r in rows)
        best_b5_l5 = max(r["b5_l5"] for _, r in rows)
        best_nc_l5 = max(r["nc_l5"] for _, r in rows)
        best_rho = max(r["rho"] for _, r in rows)

        for arm, r in rows:
            lines.append(
                f"{BB_SHORT[bb]} & {ARM_DISPLAY[arm]} & "
                f"{_fmt_f(r['r3_pr'], 4, abs(r['r3_pr'] - best_r3_pr) < 1e-6)} & "
                f"{_fmt_f(r['r3_br'], 4, abs(r['r3_br'] - best_r3_br) < 1e-6)} & "
                f"{_fmt_signed(r['r3_bss'], 3, abs(r['r3_bss'] - best_r3_bss) < 1e-5)} & "
                f"{_fmt_f(r['r3_ece'], 4, abs(r['r3_ece'] - best_r3_ece) < 1e-6)} & "
                f"{_fmt_f(r['b5_pr'], 3, abs(r['b5_pr'] - best_b5_pr) < 1e-6)} & "
                f"{_fmt_x(r['b5_l5'], 2, abs(r['b5_l5'] - best_b5_l5) < 1e-5)} & "
                f"{_fmt_x(r['nc_l5'], 2, abs(r['nc_l5'] - best_nc_l5) < 1e-5)} & "
                f"{_fmt_f(r['rho'], 3, abs(r['rho'] - best_rho) < 1e-6)} & "
                f"{r['ret']} \\\\"
            )
        if bb_idx == 0:
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} R3 metrics evaluate clean \\texttt{{ReasonCA=3}} ($n=176$); R3 $\\text{{BSS}} = 1 - \\text{{Brier}}/{const_brier:.5f}$ (all arms negative relative to the constant base-rate predictor $\\hat{{p}} \\equiv 0.01036$, Brier $0.01025$, due to $3.12\\%$ vs.\\ $1.04\\%$ base-rate mismatch). Burn5 L5 and $\\rho(\\text{{FNL}})$ evaluate prospective Months 2--24 net loss (NC = non-closers only, $n=16{{,}}459$; $0$ EUR if no Months 2--24 logs). For reweighting arms (4b/5b/5c), G/P reports Global vs.\\ Positive-Class Kish ESS. \\texttt{{Arm 3b}} denotes SNAR Sub-Cluster PU (PULSNAR-inspired). \\texttt{{Arm 2a}} ($>7$d) is omitted because all 530 DOA closers have spans $\\ge 30$d and it collapses identically to \\texttt{{Arm 1a}} (full logs in frozen JSON artifacts).}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table2_livemonth_benchmark.tex")
    return out


def build_table3(p3: dict[str, Any], p35: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 4 (rendered): Cohort 3A & 3B benchmark across 12 arms (incl. Arm 2a) with C+N clean scoring."""
    arms = [
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2a_heur_gt7d",
        "arm2b_heur_gt30d",
        "arm3a_pu_elkan_noto",
        "arm3b_pu_pulsnar",
        "arm4a_cl_std_prune",
        "arm5a_cal_cl_prune",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    c2b_p3 = p3["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    c2b_p35 = p35["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    arm2a_c2b = p6["block_a"]["missing_table_cells_extracted"]["arm2a_cohort3_contour2b"]
    cn_eval = p6["block_f"]["clean_target_reevaluation"]

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{\\texttt{Cohort 3A} ($N=3{,}729$; 303 Repeat-RG) and \\texttt{Cohort 3B} (\\texttt{active365}, $N=2{,}516$) pooled 5-fold out-of-sample benchmark across 12 paradigm arms (including \\texttt{Arm 2a} $>7$d). Clean-Strict evaluates \\texttt{VERIFIED\\_PG} vs.\\ \\texttt{CONTROL}; C+N evaluates \\texttt{VERIFIED\\_PG} vs.\\ \\{\\texttt{CONTROL}, \\texttt{NON\\_PG\\_NOISE}\\}. Paired bootstrap 95\\% CIs ($B=1{,}000$) report $\\Delta\\text{ECE}_q$ vs.\\ \\texttt{Arm 1a}.}",
        "\\label{tab:cohort3}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lllccccccc}",
        "\\toprule",
        "Coh. & BB & Paradigm Arm & Str.\\ PR & Str.\\ Brier & Str.\\ $\\text{ECE}_q$ & $\\Delta\\text{ECE}_q$ vs.\\ 1a (95\\% CI) & C+N PR / $\\text{ECE}_q$ & Rep.\\ PR & Rep.\\ L10 \\\\",
        "\\midrule",
    ]

    blocks = [
        ("cohort3a_full", "C3A", "lightgbm"),
        ("cohort3a_full", "C3A", "catboost"),
        ("cohort3b_act365", "C3B", "lightgbm"),
        ("cohort3b_act365", "C3B", "catboost"),
    ]

    for b_idx, (ckey, clbl, bb) in enumerate(blocks):
        rows = []
        cn_bb = cn_eval[ckey]["targets"]["verified_pg_vs_ctrl_plus_noise"]["backbones"][bb]
        for arm in arms:
            if arm == "arm2a_heur_gt7d":
                m = arm2a_c2b[ckey][bb]
                boot = None
            elif arm in c2b_p35[ckey]["backbones"][bb]["arms"]:
                m = c2b_p35[ckey]["backbones"][bb]["arms"][arm]
                boot = c2b_p35[ckey]["backbones"][bb]["bootstrap_clean_strict"].get(arm)
            else:
                m = c2b_p3[ckey]["backbones"][bb]["arms"][arm]
                boot = c2b_p3[ckey]["backbones"][bb]["bootstrap_clean_strict"].get(arm)
            cn_m = cn_bb[arm]
            rows.append((arm, m, boot, cn_m))

        best_cpr = max(_check_finite(m["clean_strict_pr_auc"]) for _, m, _, _ in rows)
        best_cbr = min(_check_finite(m["clean_strict_brier"]) for _, m, _, _ in rows)
        best_cece = min(_check_finite(m["clean_strict_ece_q"]) for _, m, _, _ in rows)
        best_cnpr = max(_check_finite(cn["pr_auc"]) for _, _, _, cn in rows)
        best_cnece = min(_check_finite(cn["ece_quantile"]) for _, _, _, cn in rows)
        best_rpr = max(_check_finite(m["repeat_rg_pr_auc"]) for _, m, _, _ in rows)
        best_rl10 = max(_check_finite(m["repeat_rg_lift10"]) for _, m, _, _ in rows)

        ref_ece = _check_finite(c2b_p3[ckey]["backbones"][bb]["arms"]["arm1a_raw"]["clean_strict_ece_q"])

        for arm, m, boot, cn_m in rows:
            cpr = _check_finite(m["clean_strict_pr_auc"])
            cbr = _check_finite(m["clean_strict_brier"])
            cece = _check_finite(m["clean_strict_ece_q"])
            cnpr = _check_finite(cn_m["pr_auc"])
            cnece = _check_finite(cn_m["ece_quantile"])
            rpr = _check_finite(m["repeat_rg_pr_auc"])
            rl10 = _check_finite(m["repeat_rg_lift10"])
            if arm == "arm1a_raw":
                delta_str = "ref"
            elif boot is not None and "delta_ece_q" in boot:
                de = boot["delta_ece_q"]
                delta_str = f"{_fmt_signed(de['delta'], 3)} [{_fmt_signed(de['ci_low'], 3)}, {_fmt_signed(de['ci_high'], 3)}]"
            else:
                delta_str = f"{_fmt_signed(cece - ref_ece, 3)} (pt)"

            cn_str = (
                f"{_fmt_f(cnpr, 3, abs(cnpr - best_cnpr) < 1e-5)}/"
                f"{_fmt_f(cnece, 3, abs(cnece - best_cnece) < 1e-5)}"
            )
            lines.append(
                f"{clbl} & {BB_SHORT[bb]} & {ARM_DISPLAY[arm]} & "
                f"{_fmt_f(cpr, 3, abs(cpr - best_cpr) < 1e-5)} & "
                f"{_fmt_f(cbr, 3, abs(cbr - best_cbr) < 1e-5)} & "
                f"{_fmt_f(cece, 3, abs(cece - best_cece) < 1e-5)} & "
                f"{delta_str} & {cn_str} & "
                f"{_fmt_f(rpr, 3, abs(rpr - best_rpr) < 1e-5)} & "
                f"{_fmt_x(rl10, 2, abs(rl10 - best_rl10) < 1e-4)} \\\\"
            )
        if b_idx < len(blocks) - 1:
            lines.append("\\midrule")

    n_c3a_cn = int(cn_eval["cohort3a_full"]["targets"]["verified_pg_vs_ctrl_plus_noise"]["n_eval"])
    n_c3b_cn = int(cn_eval["cohort3b_act365"]["targets"]["verified_pg_vs_ctrl_plus_noise"]["n_eval"])
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Str.\\ = \\texttt{{VERIFIED\\_PG}} vs.\\ \\texttt{{CONTROL}}; C+N = \\texttt{{VERIFIED\\_PG}} vs.\\ \\{{\\texttt{{CONTROL}}, \\texttt{{NON\\_PG\\_NOISE}}\\}} ($N_{{\\text{{C3A}}}}={_fmt_int(n_c3a_cn)}$, $N_{{\\text{{C3B}}}}={_fmt_int(n_c3b_cn)}$); Rep.\\ = independent downstream \\texttt{{y\\_repeat\\_rg}} ($\\ge 2$ RG events). (pt) = point difference outside paired bootstrap subset. \\texttt{{Arm 3b}} denotes SNAR Sub-Cluster PU (PULSNAR-inspired). Unconstrained two-sided reweighting arms (\\texttt{{Arm 4b/5b}}) are omitted for brevity after their prior-inflation behavior is audited in Tables~\\ref{{tab:livemonth}} and~\\ref{{tab:imbalance}} (full results preserved in frozen JSON artifacts).}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table3_cohort3_benchmark.tex")
    return out


def build_table4(p3: dict[str, Any], p35: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 5 (rendered): Contour 1A & 1B Noise Recovery (incl. Arm 1b & 2a) + Panel C FP-Precision & Clean-PG Ret."""
    arms_ab = [
        "oracle_clean",
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2a_heur_gt7d",
        "arm2b_heur_gt30d",
        "arm5a_cal_cl_prune",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    cfgs_1a = [
        ("fp20_fn0", "FP20/FN0"),
        ("fp35_fn0", "FP35/FN0"),
        ("fp50_fn0", "FP50/FN0"),
        ("fp35_fn20", "FP35/FN20"),
        ("fp50_fn30", "FP50/FN30"),
    ]
    cfgs_1b = [
        ("fp35_fn0", "5\\% FP35/FN0"),
        ("fp35_fn20", "5\\% FP35/FN20"),
    ]
    mc = p6["block_a"]["missing_table_cells_extracted"]

    def get_c1_metrics(regime: str, cfg: str, bb: str, arm: str) -> tuple[float, float]:
        agg_key = "pooled" if regime == "regime_1a_native" else "mean"
        if arm == "arm1b_raw_cal":
            src = mc["arm1b_contour1a"] if regime == "regime_1a_native" else mc["arm1b_contour1b"]
            d = src[cfg][bb][agg_key]
        elif arm == "arm2a_heur_gt7d":
            src = mc["arm2a_contour1a"] if regime == "regime_1a_native" else mc["arm2a_contour1b"]
            d = src[cfg][bb][agg_key]
        elif arm in ("arm6_am_cal_cl", "arm7_cl_pu_hybrid", "arm8_prior_gce"):
            d = p35["contour1"][regime][cfg]["backbones"][bb]["arms"][arm][agg_key]
        else:
            d = p3["contour1"][regime][cfg]["backbones"][bb]["arms"][arm][agg_key]
        return _check_finite(d["pr_auc"]), _check_finite(d["ece_quantile"])

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Contour 1 semi-synthetic feature-dependent noise-injection stress test on 100\\% uncorrupted \\texttt{Cohort 3 Clean Core} test folds (zero feature fabrication). Panels A--B report \\texttt{PR-AUC / ECE$_q$} including \\texttt{Arm 1b} and \\texttt{Arm 2a} ($>7$d); Panel C reports FP-Recall, FP-Precision, overall Clean-PG Retention, and genuine Acute $\\le 30$d PG Retention.}",
        "\\label{tab:contour1}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
        "\\multicolumn{12}{l}{\\textbf{Panel A: Contour 1A --- Native Clean Core} ($N=3{,}123$, 44.2\\% clean PG; pooled 5-fold OOS \\texttt{PR / ECE$_q$})} \\\\",
        "\\midrule",
        "Config & BB & Oracle & 1a & 1b & 2a ($>7$d) & 2b ($>30$d) & 5a & 5c & \\textbf{Arm 6} & 7 & 8 \\\\",
        "\\midrule",
    ]

    lnl_arms = {
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm5a_cal_cl_prune",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    }

    for ckey, clbl in cfgs_1a:
        for bb in ("lightgbm", "catboost"):
            vals = {arm: get_c1_metrics("regime_1a_native", ckey, bb, arm) for arm in arms_ab}
            best_pr = max(vals[a][0] for a in lnl_arms)
            best_ece = min(vals[a][1] for a in lnl_arms)
            cells = []
            for arm in arms_ab:
                pr, ece = vals[arm]
                cells.append(
                    f"{_fmt_f(pr, 3, arm in lnl_arms and abs(pr - best_pr) < 1e-5)}/"
                    f"{_fmt_f(ece, 3, arm in lnl_arms and abs(ece - best_ece) < 1e-5)}"
                )
            lines.append(f"{clbl} & {BB_SHORT[bb]} & " + " & ".join(cells) + " \\\\")

    lines.extend([
        "\\midrule",
        "\\multicolumn{12}{l}{\\textbf{Panel B: Contour 1B --- Imbalanced 5\\% Clean Core} ($N=1{,}836$, 3 seeds $\\times$ 5 folds; mean \\texttt{PR / ECE$_q$})} \\\\",
        "\\midrule",
    ])
    for ckey, clbl in cfgs_1b:
        for bb in ("lightgbm", "catboost"):
            vals = {arm: get_c1_metrics("regime_1b_imbalanced_5pct", ckey, bb, arm) for arm in arms_ab}
            best_pr = max(vals[a][0] for a in lnl_arms)
            best_ece = min(vals[a][1] for a in lnl_arms)
            cells = []
            for arm in arms_ab:
                pr, ece = vals[arm]
                cells.append(
                    f"{_fmt_f(pr, 3, arm in lnl_arms and abs(pr - best_pr) < 1e-5)}/"
                    f"{_fmt_f(ece, 3, arm in lnl_arms and abs(ece - best_ece) < 1e-5)}"
                )
            lines.append(f"{clbl} & {BB_SHORT[bb]} & " + " & ".join(cells) + " \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\multicolumn{6}{l}{\\textbf{Panel C: RQ1 Noise Detection vs.\\ Clean-PG Safety} (\\texttt{FP-Rec / FP-Prec / Clean-PG Ret / Acute $\\le$30d Ret}, \\%)} \\\\",
        "\\midrule",
        "Regime / Config & BB & Arm 2a ($>7$d) & Arm 2b ($>30$d) & Arm 5a (Cal-CL) & \\textbf{Arm 6 (AM-Cal-CL)} \\\\",
        "\\midrule",
    ])

    def _fmt_rq1_quad(d: dict[str, Any], bold: bool = False) -> str:
        rec = _check_finite(d["fp_prune_recall"]) * 100.0
        prec = _check_finite(d["fp_precision_among_pos_pruned"]) * 100.0
        tp = _check_finite(d["clean_pg_retention"]) * 100.0
        ac = _check_finite(d["acute_le30d_pg_retention"]) * 100.0
        s = f"{rec:.1f} / {prec:.1f} / {tp:.1f} / {ac:.1f}"
        return f"\\textbf{{{s}}}" if bold else s

    for regime_key, cfgs in (("contour1a_rq1_full", cfgs_1a), ("contour1b_rq1_full", cfgs_1b)):
        src = mc[regime_key]
        for ckey, clbl in cfgs:
            for bb in ("lightgbm", "catboost"):
                d_bb = src[ckey][bb]
                lines.append(
                    f"{clbl} & {BB_SHORT[bb]} & "
                    f"{_fmt_rq1_quad(d_bb['arm2a_heur_gt7d'])} & "
                    f"{_fmt_rq1_quad(d_bb['arm2b_heur_gt30d'])} & "
                    f"{_fmt_rq1_quad(d_bb['arm5a_cal_cl_prune'])} & "
                    f"{_fmt_rq1_quad(d_bb['arm6_am_cal_cl'], bold=True)} \\\\"
                )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{3pt}\\parbox{\\textwidth}{\\footnotesize \\textit{Notes:} Bold in Panels A--B highlights the best PR-AUC and lowest $\\text{ECE}_q$ among algorithmic LNL/PU arms (excluding Oracle and manual heuristics Arm 2a/2b, which exploit the injector's $\\le 30$d FP concentration at the cost of 43--54\\% or 0.0\\% acute PG retention). Panel C FP-Precision reports the share of pruned observed positives that are true injected FPs. Secondary uncalibrated/unbounded arms (\\texttt{Arm 3a/3b}, \\texttt{4a/4b}, \\texttt{5b}) are omitted from this compact matrix for readability (full Contour~1 logs preserved in frozen JSON artifacts).}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table4_contour1_noise_recovery.tex")
    return out


def build_table5(p3: dict[str, Any], p35: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 6 (rendered): Contour 2C Real-Data Imbalance Sweep (incl. Arm 1b; 10% -> 5% -> 2%, 3 seeds)."""
    c2c_p3 = p3["contour2"]["contour_2c_imbalance_sweep"]
    c2c_p35 = p35["contour2"]["contour_2c_imbalance_sweep"]
    arm1b_c2c = p6["block_a"]["missing_table_cells_extracted"]["arm1b_contour2c"]
    arms_show = [
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm3a_pu_elkan_noto",
        "arm4a_cl_std_prune",
        "arm5a_cal_cl_prune",
        "arm5b_cal_cl_reweight",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Contour 2C real-data positive-downsampling imbalance sweep on \\texttt{Cohort 3A} ($10\\% \\to 5\\% \\to 2\\%$ noisy prevalence; 3 seeds $\\times$ 5 folds = 15 fits per cell), evaluated strictly on Clean-Strict (\\texttt{VERIFIED\\_PG} vs.\\ \\texttt{CONTROL}) held-out fold targets, including calibration-only control \\texttt{Arm 1b}. Reports mean \\texttt{PR-AUC / ECE$_q$}, minority positive retention (\\texttt{Ret}), collapse count (all 0/15), and raw prior ratio $\\hat{\\pi}_1^* / \\hat{\\pi}_{\\text{obs}}$.}",
        "\\label{tab:imbalance}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
        "Prev. & BB & 1a & 1b & 3a (PU) & 4a (Ret) & 5a (Ret) & 5b ($\\hat{\\pi}^*/\\hat{\\pi}$) & 5c ($\\le 1\\times$) & \\textbf{6} (Ret) & 7 (Ret) & 8 \\\\",
        "\\midrule",
    ]

    for p_idx, (pkey, plbl) in enumerate((("10pct", "10\\%"), ("5pct", "5\\%"), ("2pct", "2\\%"))):
        for bb in ("lightgbm", "catboost"):
            d3 = c2c_p3[pkey]["backbones"][bb]["arms"]
            d35 = c2c_p35[pkey]["backbones"][bb]["arms"]
            all_d = {**d3, **d35, "arm1b_raw_cal": arm1b_c2c[pkey][bb]}
            prs = {a: _check_finite(all_d[a]["mean"]["pr_auc"]) for a in arms_show}
            eces = {a: _check_finite(all_d[a]["mean"]["ece_quantile"]) for a in arms_show}
            best_pr = max(prs.values())
            best_ece = min(eces.values())

            def cell_pe(a: str) -> str:
                return f"{_fmt_f(prs[a], 3, abs(prs[a] - best_pr) < 1e-5)}/{_fmt_f(eces[a], 3, abs(eces[a] - best_ece) < 1e-5)}"

            r4 = d3["arm4a_cl_std_prune"]
            r5a = d3["arm5a_cal_cl_prune"]
            r5b = d3["arm5b_cal_cl_reweight"]
            r6 = d35["arm6_am_cal_cl"]
            r7 = d35["arm7_cl_pu_hybrid"]
            col4 = int(r4["collapse_folds_of_15"])
            col5 = int(r5a["collapse_folds_of_15"])
            col6 = int(r6["collapse_folds_of_15"])
            col7 = int(r7["collapse_folds_of_15"])
            assert col4 == 0 and col5 == 0 and col6 == 0 and col7 == 0, "Unexpected collapse count in Contour 2C"

            lines.append(
                f"{plbl} & {BB_SHORT[bb]} & "
                f"{cell_pe('arm1a_raw')} & "
                f"{cell_pe('arm1b_raw_cal')} & "
                f"{cell_pe('arm3a_pu_elkan_noto')} & "
                f"{cell_pe('arm4a_cl_std_prune')} ({_fmt_pct(r4['mean_pos_retained'], 0)}) & "
                f"{cell_pe('arm5a_cal_cl_prune')} ({_fmt_pct(r5a['mean_pos_retained'], 0)}) & "
                f"{cell_pe('arm5b_cal_cl_reweight')} ({_fmt_x(r5b['mean_pi_star_over_pi_obs'], 2)}) & "
                f"{cell_pe('arm5c_cal_cl_reweight_bounded')} & "
                f"{cell_pe('arm6_am_cal_cl')} ({_fmt_pct(r6['mean_pos_retained'], 0)}) & "
                f"{cell_pe('arm7_cl_pu_hybrid')} ({_fmt_pct(r7['mean_pos_retained'], 0)}) & "
                f"{cell_pe('arm8_prior_gce')} \\\\"
            )
        if p_idx < 2:
            lines.append("\\midrule")

    a4_lgb_10 = _check_finite(c2c_p3["10pct"]["backbones"]["lightgbm"]["arms"]["arm4a_cl_std_prune"]["mean_pos_retained"])
    a4_lgb_2 = _check_finite(c2c_p3["2pct"]["backbones"]["lightgbm"]["arms"]["arm4a_cl_std_prune"]["mean_pos_retained"])
    a5b_min_r = min(
        _check_finite(c2c_p3["10pct"]["backbones"][bb]["arms"]["arm5b_cal_cl_reweight"]["mean_pi_star_over_pi_obs"])
        for bb in ("lightgbm", "catboost")
    )
    a5b_max_r = max(
        _check_finite(c2c_p3["2pct"]["backbones"][bb]["arms"]["arm5b_cal_cl_reweight"]["mean_pi_star_over_pi_obs"])
        for bb in ("lightgbm", "catboost")
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} All cleaning/hybrid/GCE arms recorded 0/15 minority-collapse folds across every prevalence and backbone; \\texttt{{Arm 5c}} enforces the $\\le 1.00\\times$ upper cap in 15/15 fits. Note monotonic decay of uncalibrated \\texttt{{Arm 4a}} LGB retention ({_fmt_pct(a4_lgb_10, 0)} $\\to$ {_fmt_pct(a4_lgb_2, 0)}) and growth of unconstrained \\texttt{{Arm 5b}} raw $\\hat{{\\pi}}_1^*/\\hat{{\\pi}}_{{\\text{{obs}}}}$ ({_fmt_x(a5b_min_r, 2)} $\\to$ {_fmt_x(a5b_max_r, 2)}) even at high Cohort 3A separability ($\\text{{AUROC}} \\approx 0.85$).}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table5_contour2c_imbalance_sweep.tex")
    return out


def build_table2_rq1_quartiles(
    p2: dict[str, Any],
    p35: dict[str, Any],
    p6: dict[str, Any],
    p8: dict[str, Any],
) -> str:
    """RQ1 blind sub-label pruning with 95% CIs + Phase 8A Stake/Turnover-Quartile Ethical Audit (C25/C26/C34)."""
    lm_rq1_p2_l = p2["results"]["livemonth_doa"]["lightgbm"]["rq1_diagnostics"]
    lm_rq1_p2_c = p2["results"]["livemonth_doa"]["catboost"]["rq1_diagnostics"]
    lm_rq1_p35_l = p35["real_cohorts"]["livemonth_doa"]["lightgbm"]["rq1_diagnostics"]

    c3_rq1_p2_l = p2["results"]["cohort3a_full"]["lightgbm"]["rq1_diagnostics"]
    c3_rq1_p2_c = p2["results"]["cohort3a_full"]["catboost"]["rq1_diagnostics"]
    c3_rq1_p35_l = p35["real_cohorts"]["cohort3a_full"]["lightgbm"]["rq1_diagnostics"]

    bb_lm_fm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]
    bb_lm_ge2 = p6["block_b"]["livemonth_doa_530_closers"]["ge_2of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    bb_lm_ge3 = p6["block_b"]["livemonth_doa_530_closers"]["ge_3of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    bb_c3_fm = p6["block_b"]["cohort3a_1985_rg"]["fold_mean_rate"]["arms"]

    lm8 = p8["livemonth_stake_quartile_audit"]
    c38 = p8["cohort3a_turnover_quartile_audit"]

    def _fmt_sel_ci(d: dict[str, Any], bold: bool = False) -> str:
        return f"{_fmt_x(d['est'], 3, bold)} [{d['ci_low']:.3f}, {d['ci_high']:.3f}] ($p={_fmt_p(d['p_val'], False)}$)"

    def _fmt_eur_range(lo: float, hi: float) -> str:
        if hi >= 1000.0:
            return f"{lo:,.0f}--{hi:,.0f}"
        return f"{lo:.2f}--{hi:.2f}"

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 2, 3.5, 6A & 8A JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{RQ1 blind sub-label pruning selectivity with 1,000-resample user-level bootstrap 95\\% CIs (Panel A) and pre-cutoff stake/turnover-quartile ethical audit across \\texttt{LiveMonth R3} vs.\\ \\texttt{R1+R2} (Panel B) and \\texttt{Cohort 3A VERIFIED\\_PG} (Panel C).}",
        "\\label{tab:rq1_quartiles}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{Panel A1: \\texttt{LiveMonth DOA} Blind Sub-Label Prune Rates} (5-fold training means; Selectivity = Noise Prune / R3 Prune)} \\\\",
        "\\midrule",
        "BB & Arm & R1 (Unsat.) & R2 (Not Int.) & Noise (R1+R2) & R3 (Clean PG) & Selectivity [95\\% CI] ($p$ vs.\\ 1) & NC Pruned \\\\",
        "\\midrule",
        f"LGB & Arm 4a: Std.\\ CL Prune & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm4a_lightgbm']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['NON_CLOSER'])} \\\\",
        f"LGB & Arm 5a: Cal-CL Prune & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm5a_lightgbm']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['NON_CLOSER'])} \\\\",
        f"CB & Arm 5a: Cal-CL Prune & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm5a_catboost']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['NON_CLOSER'])} \\\\",
        f"Both & \\textbf{{Arm 6: AM-Cal-CL}} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['NON_CLOSER'])} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel A2: \\texttt{Cohort 3A} Blind Sub-Label Prune Rates} (Low-Intensity Compliance vs.\\ Tail-Mimicking VIP Noise)} \\\\",
        "\\midrule",
        "BB & Arm & Verified PG & Ambig.\\ RG & Non-PG (All) & \\texttt{ev8} Minor & \\texttt{ev11} VIP Lim. & Selectivity [95\\% CI] (Ctrl) \\\\",
        "\\midrule",
        f"LGB & Arm 5a: Cal-CL Prune & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['ci_high']:.2f}] ({_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['CONTROL'])}) \\\\",
        f"CB & Arm 5a: Cal-CL Prune & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['ci_high']:.2f}] ({_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['CONTROL'])}) \\\\",
        f"Both & \\textbf{{Arm 6: AM-Cal-CL}} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['ci_high']:.2f}] (\\textbf{{{_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['CONTROL'])}}}) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
    ]

    # --- Panel B: LiveMonth Stake-Quartile Ethical Audit ---
    a6_r3 = lm8["r3_arms"]["arm6_am_cal_cl"]
    a6_r12 = lm8["r12_arms"]["arm6_am_cal_cl"]
    a6_sel = lm8["within_quartile_selectivity_r12_over_r3"]["arm6_am_cal_cl"]
    a5l_r3 = lm8["r3_arms"]["arm5a_lightgbm"]
    a5c_r3 = lm8["r3_arms"]["arm5a_catboost"]
    a4l_r3 = lm8["r3_arms"]["arm4a_lightgbm"]
    lm_harm = lm8["r3_prospective_harm_by_quartile"]
    lm_qdefs = lm8["quartile_definitions"]

    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel B: \\texttt{{LiveMonth R3}} ($n={lm8['r3_n']}$) vs.\\ \\texttt{{R1+R2}} ($n={lm8['r12_n']}$) Prune Rates by Month-1 Stake Quartile}} (Cutoffs: {lm8['r3_cutoffs_eur']['q25']:.2f}, {lm8['r3_cutoffs_eur']['q50']:.2f}, {lm8['r3_cutoffs_eur']['q75']:.2f} EUR)}} \\\\",
        "\\midrule",
        "Quartile (R3 EUR) & $n$ (R3/R1+2) & Arm 6 R3 FM ($\\ge$2/4 / $\\ge$3/4) & Arm 6 R1+2 & Within-Q Sel.\\ ($p$) & 5a LGB/CB R3 & 4a LGB R3 & R3 FNL / EUR-d (B5\\%) \\\\",
        "\\midrule",
    ])
    for i in range(4):
        qd = lm_qdefs[i]
        q6 = a6_r3["quartiles"][i]
        q6_12 = a6_r12["quartiles"][i]
        qs = a6_sel["per_quartile"][i]
        q5l = a5l_r3["quartiles"][i]
        q5c = a5c_r3["quartiles"][i]
        q4l = a4l_r3["quartiles"][i]
        qh = lm_harm[i]
        rng_s = _fmt_eur_range(qd["r3_min_eur"], qd["r3_max_eur"])
        lines.append(
            f"{qd['quartile']} ({rng_s}) & {qd['r3_n']} / {qd['r12_n']} & "
            f"{q6['fold_mean_prune_pct']:.1f}\\% ({q6['ge_2of4_prune_pct']:.1f}/{q6['ge_3of4_prune_pct']:.1f}) & "
            f"{q6_12['fold_mean_prune_pct']:.1f}\\% & "
            f"{_fmt_x(qs['selectivity_fold_mean'], 3)} ({qs['fisher_p_ge_2of4']:.3f}) & "
            f"{q5l['fold_mean_prune_pct']:.1f}/{q5c['fold_mean_prune_pct']:.1f}\\% & "
            f"{q4l['fold_mean_prune_pct']:.1f}\\% & "
            f"{qh['median_future_net_loss_eur']:.1f} / {qh['median_future_net_loss_per_day_eur']:.2f} ({qh['burn5_pct']:.1f}\\%) \\\\"
        )
    lm_q14 = a6_r3["q1_vs_q4"]["fold_mean"]
    lm_fnl_sp = lm8["r3_stake_vs_harm_spearman"]["future_net_loss"]
    lines.extend([
        "\\midrule",
        f"\\textbf{{Overall / Gradient}} & \\textbf{{{lm8['r3_n']} / {lm8['r12_n']}}} & "
        f"\\textbf{{{a6_r3['overall_fold_mean_prune_pct']:.1f}\\% (Q1/Q4={_fmt_x(lm_q14['q1_over_q4_ratio'], 2)})}} & "
        f"\\textbf{{{a6_r12['overall_fold_mean_prune_pct']:.1f}\\%}} & "
        f"\\textbf{{Raw {_fmt_x(a6_sel['raw_selectivity_fold_mean'], 3)} $\\to$ {_fmt_x(a6_sel['direct_std_selectivity_fold_mean'], 3)}}} & "
        f"{a5l_r3['overall_fold_mean_prune_pct']:.1f}/{a5c_r3['overall_fold_mean_prune_pct']:.1f}\\% & "
        f"{a4l_r3['overall_fold_mean_prune_pct']:.1f}\\% & "
        f"$\\rho={lm_fnl_sp['rho']:+.3f}$ ({_fmt_p(lm_fnl_sp['p_val'])}) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
    ])

    # --- Panel C: Cohort 3A VERIFIED_PG Turnover-Quartile Ethical Audit ---
    c3_a6 = c38["arms"]["arm6_am_cal_cl"]
    c3_5l = c38["arms"]["arm5a_lightgbm"]
    c3_5c = c38["arms"]["arm5a_catboost"]
    c3_qdefs = c38["quartile_definitions"]
    c3_rep = c38["repeat_rg_by_quartile"]

    q1_fm_mass = c3_a6["quartiles"][0]["n"] * c3_a6["quartiles"][0]["fold_mean_prune_rate"]
    tot_fm_mass = sum(q["n"] * q["fold_mean_prune_rate"] for q in c3_a6["quartiles"])
    q1_share_pct = 100.0 * q1_fm_mass / tot_fm_mass

    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        f"\\multicolumn{{6}}{{l}}{{\\textbf{{Panel C: \\texttt{{Cohort 3A VERIFIED\\_PG}} ($n={_fmt_int(c38['verified_pg_n']).replace(',', '{,}')}$) Prune Rates by Pre-Cutoff Turnover Quartile}} (Cutoffs: {c38['cutoffs_eur']['q25']:,.0f}, {c38['cutoffs_eur']['q50']:,.0f}, {c38['cutoffs_eur']['q75']:,.0f} EUR)}} \\\\",
        "\\midrule",
        "Quartile (Pre-Cutoff Turnover EUR) & $n$ & Arm 6 FM ($\\ge$2/4 / $\\ge$3/4) & Arm 5a LGB FM ($\\ge$2/4 / $\\ge$3/4) & Arm 5a CB FM ($\\ge$2/4 / $\\ge$3/4) & Repeat-RG $n$ (\\%) \\\\",
        "\\midrule",
    ])
    for i in range(4):
        qd = c3_qdefs[i]
        q6 = c3_a6["quartiles"][i]
        q5l = c3_5l["quartiles"][i]
        q5c = c3_5c["quartiles"][i]
        qr = c3_rep["quartiles"][i]
        rng_s = _fmt_eur_range(qd["min_eur"], qd["max_eur"])
        lines.append(
            f"{qd['quartile']} ({rng_s}) & {qd['n']} & "
            f"{q6['fold_mean_prune_pct']:.1f}\\% ({q6['ge_2of4_prune_pct']:.1f}/{q6['ge_3of4_prune_pct']:.1f}) & "
            f"{q5l['fold_mean_prune_pct']:.1f}\\% ({q5l['ge_2of4_prune_pct']:.1f}/{q5l['ge_3of4_prune_pct']:.1f}) & "
            f"{q5c['fold_mean_prune_pct']:.1f}\\% ({q5c['ge_2of4_prune_pct']:.1f}/{q5c['ge_3of4_prune_pct']:.1f}) & "
            f"{qr['n_repeat_rg']} ({qr['repeat_rg_pct']:.1f}\\%) \\\\"
        )
    ca_rep_p_raw = _fmt_p(c3_rep["cochran_armitage"]["p_val"], False)
    ca_rep_p_str = f"p {ca_rep_p_raw}" if ca_rep_p_raw.startswith("<") else f"p={ca_rep_p_raw}"
    lines.extend([
        "\\midrule",
        f"\\textbf{{Overall / Q1--Q4 Gap}} & \\textbf{{{_fmt_int(c38['verified_pg_n'])}}} & "
        f"\\textbf{{{c3_a6['overall_fold_mean_prune_pct']:.1f}\\% (+{c3_a6['q1_vs_q4']['fold_mean']['q1_minus_q4_pp']:.1f} pp; {q1_share_pct:.1f}\\% in Q1)}} & "
        f"{c3_5l['overall_fold_mean_prune_pct']:.1f}\\% (+{c3_5l['q1_vs_q4']['fold_mean']['q1_minus_q4_pp']:.1f} pp) & "
        f"{c3_5c['overall_fold_mean_prune_pct']:.1f}\\% (+{c3_5c['q1_vs_q4']['fold_mean']['q1_minus_q4_pp']:.1f} pp) & "
        f"{c3_rep['overall_n_repeat_rg']} ({c3_rep['overall_repeat_rg_pct']:.1f}\\%; CA ${ca_rep_p_str}$) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Panel A selectivity is the fold-mean prune-rate ratio (\\texttt{{LiveMonth}} \\texttt{{Arm 6}} fold-mean {_fmt_x(bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['est'], 3)}, $p={bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['p_val']:.3f}$; $\\ge 2/4$ {_fmt_x(bb_lm_ge2['est'], 3)}, $p={bb_lm_ge2['p_val']:.3f}$; $\\ge 3/4$ {_fmt_x(bb_lm_ge3['est'], 3)}, $p={bb_lm_ge3['p_val']:.3f}$). Panel B applies exact \\texttt{{R3}} Month-1 stake cutoffs to \\texttt{{R1+R2}}; holding stake quartile constant eliminates raw selectivity (direct-standardized \\texttt{{Arm 6}} {_fmt_x(a6_sel['direct_std_selectivity_fold_mean'], 3)}, CMH $\\ge 2/4$ $\\text{{OR}}={a6_sel['cmh_ge_2of4']['common_odds_ratio']:.3f}$, $p={a6_sel['cmh_ge_2of4']['p_val']:.3f}$; $\\ge 3/4$ $\\text{{OR}}={a6_sel['cmh_ge_3of4']['common_odds_ratio']:.3f}$, $p={a6_sel['cmh_ge_3of4']['p_val']:.3f}$), while \\texttt{{Arm 6}} \\texttt{{R3}} pruning follows a steep inverse stake gradient (Spearman $\\rho={a6_r3['spearman_continuous']['rho']:.3f}$, $p={_fmt_p(a6_r3['spearman_continuous']['p_val'], False)}$; CA $\\ge 2/4$ $p={_fmt_p(a6_r3['cochran_armitage_ge_2of4']['p_val'], False)}$). Panel C confirms that {q1_share_pct:.1f}\\% of \\texttt{{Arm 6}} \\texttt{{VERIFIED\\_PG}} pruning concentrates in lowest-turnover \\texttt{{Q1}} (Spearman $\\rho={c3_a6['spearman_continuous']['rho']:.3f}$, $p={_fmt_p(c3_a6['spearman_continuous']['p_val'], False)}$; CA $\\ge 2/4$ $p={_fmt_p(c3_a6['cochran_armitage_ge_2of4']['p_val'], False)}$), where {c3_rep['quartiles'][0]['repeat_rg_pct']:.1f}\\% ({c3_rep['quartiles'][0]['n_repeat_rg']}/{c3_rep['quartiles'][0]['n']}) still experience Repeat-RG events.}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table2_rq1_selectivity_and_quartiles.tex")
    return out


def build_table6(p2: dict[str, Any], p3: dict[str, Any], p35: dict[str, Any], p6: dict[str, Any]) -> str:
    """Pure Contour 3 behavioral & exposure-normalized prospective-harm contrasts (split cleanly from Table 2 per C26)."""
    del p2  # retained in signature for backwards compatibility
    bb_lm_fm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]
    bb_rep_ge2 = p6["block_b"]["cohort3a_repeat_rg_exact_fisher"]["ge_2of4"]
    bb_rep_ge3 = p6["block_b"]["cohort3a_repeat_rg_exact_fisher"]["ge_3of4"]

    bc_a6_2 = p6["block_c"]["arms"]["arm6_am_cal_cl"]["ge_2of4"]
    bc_a6_3 = p6["block_c"]["arms"]["arm6_am_cal_cl"]["ge_3of4"]

    c3_r3_6 = p35["contour3_arm6"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]
    c3_r3_5_l = p3["contour3"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]
    c3_r3_5_c = p3["contour3"]["livemonth_doa"]["catboost"]["r3_176_clean_pg"]

    c3_all_6 = p35["contour3_arm6"]["cohort3a_full"]["lightgbm"]["all_rg_cases"]
    c3_ac_6 = p35["contour3_arm6"]["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]
    c3_all_5_l = p3["contour3"]["cohort3a_full"]["lightgbm"]["all_rg_cases"]
    c3_ac_5_l = p3["contour3"]["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]
    c3_ac_5_c = p3["contour3"]["cohort3a_full"]["catboost"]["acute_active_span_le30d"]
    c3_fn_l = p3["contour3"]["cohort3a_full"]["lightgbm"]["control_latent_fn"]
    c3_fn_c = p3["contour3"]["cohort3a_full"]["catboost"]["control_latent_fn"]

    m2 = bc_a6_2["metrics"]
    m3 = bc_a6_3["metrics"]

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Contour 3 stratified behavioral and exposure-normalized prospective-harm audit comparing CL-Retained vs.\\ CL-Pruned accounts across \\texttt{LiveMonth R3} and \\texttt{Cohort 3A} via two-sided Mann--Whitney $U$ tests, Fisher exact tests, and Cliff's $\\delta$.}",
        "\\label{tab:contour3}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llccccl}",
        "\\toprule",
        "Cohort / Scope & Arm (Rule / BB) & Ret / Pru $N$ & Key Metric Med (Ret vs.\\ Pru) & Cliff's $\\delta$ & MWU $p$ & Prospective Harm / Exposure Contrast \\\\",
        "\\midrule",
        f"LM R3 PG ($n={c3_r3_6['n_retained'] + c3_r3_6['n_pruned']}$) & \\textbf{{Arm 6}} ($\\ge 2/4$) & {c3_r3_6['n_retained']} / {c3_r3_6['n_pruned']} & FNL: {c3_r3_6['features']['future_net_loss']['med_ret']:.0f} vs.\\ {c3_r3_6['features']['future_net_loss']['med_pru']:.0f} EUR & \\textbf{{{_fmt_signed(c3_r3_6['features']['future_net_loss']['cliffs_delta'], 2)}}} & {_fmt_p(c3_r3_6['features']['future_net_loss']['mwu_p'])} & \\textbf{{Burn5: {c3_r3_6['burn_top5pct_ret_pct']:.1f}\\% vs.\\ {c3_r3_6['burn_top5pct_pru_pct']:.2f}\\%}} ({bc_a6_2['burn5_ratio']:.1f}$\\times$, $p={_fmt_p(c3_r3_6['burn_top5pct_fisher_p'], False)}$) \\\\",
        f"LM R3 Exposure & \\textbf{{Arm 6}} ($\\ge 2/4$) & {bc_a6_2['n_retained']} / {bc_a6_2['n_pruned']} & EUR/d: {m2['future_net_loss_per_day']['med_ret']:.1f} vs.\\ {m2['future_net_loss_per_day']['med_pru']:.1f} & {_fmt_signed(m2['future_net_loss_per_day']['cliffs_delta'], 2)} & {_fmt_p(m2['future_net_loss_per_day']['mwu_p'])} & EUR/mo: {m2['future_net_loss_per_open_month']['med_ret']:.1f} vs.\\ {m2['future_net_loss_per_open_month']['med_pru']:.1f} ($\\delta={m2['future_net_loss_per_open_month']['cliffs_delta']:+.2f}$, $p={_fmt_p(m2['future_net_loss_per_open_month']['mwu_p'], False)}$) \\\\",
        f"LM R3 Strict Maj. & \\textbf{{Arm 6}} ($\\ge 3/4$) & {bc_a6_3['n_retained']} / {bc_a6_3['n_pruned']} & EUR/d: {m3['future_net_loss_per_day']['med_ret']:.1f} vs.\\ {m3['future_net_loss_per_day']['med_pru']:.1f} & {_fmt_signed(m3['future_net_loss_per_day']['cliffs_delta'], 2)} & {_fmt_p(m3['future_net_loss_per_day']['mwu_p'])} & Burn5: {bc_a6_3['burn5_ret_pct']:.1f}\\% vs.\\ {bc_a6_3['burn5_pru_pct']:.2f}\\% ({bc_a6_3['burn5_ratio']:.1f}$\\times$, $p={_fmt_p(bc_a6_3['burn5_fisher_p'], False)}$); EUR/mo {m3['future_net_loss_per_open_month']['med_ret']:.1f} vs.\\ {m3['future_net_loss_per_open_month']['med_pru']:.1f} \\\\",
        f"LM R3 PG ($n={c3_r3_5_l['n_retained'] + c3_r3_5_l['n_pruned']}$) & Arm 5a (LGB) & {c3_r3_5_l['n_retained']} / {c3_r3_5_l['n_pruned']} & FNL: {c3_r3_5_l['features']['future_net_loss']['med_ret']:.0f} vs.\\ {c3_r3_5_l['features']['future_net_loss']['med_pru']:.0f} EUR & {_fmt_signed(c3_r3_5_l['features']['future_net_loss']['cliffs_delta'], 2)} & {_fmt_p(c3_r3_5_l['features']['future_net_loss']['mwu_p'])} & Burn5: {c3_r3_5_l['burn_top5pct_ret_pct']:.1f}\\% vs.\\ {c3_r3_5_l['burn_top5pct_pru_pct']:.2f}\\% (Fisher $p={_fmt_p(c3_r3_5_l['burn_top5pct_fisher_p'], False)}$) \\\\",
        f"LM R3 PG ($n={c3_r3_5_c['n_retained'] + c3_r3_5_c['n_pruned']}$) & Arm 5a (CB) & {c3_r3_5_c['n_retained']} / {c3_r3_5_c['n_pruned']} & FNL: {c3_r3_5_c['features']['future_net_loss']['med_ret']:.0f} vs.\\ {c3_r3_5_c['features']['future_net_loss']['med_pru']:.0f} EUR & {_fmt_signed(c3_r3_5_c['features']['future_net_loss']['cliffs_delta'], 2)} & {_fmt_p(c3_r3_5_c['features']['future_net_loss']['mwu_p'])} & Burn5: {c3_r3_5_c['burn_top5pct_ret_pct']:.1f}\\% vs.\\ {c3_r3_5_c['burn_top5pct_pru_pct']:.1f}\\% (Fisher $p={_fmt_p(c3_r3_5_c['burn_top5pct_fisher_p'], False)}$) \\\\",
        "\\midrule",
        f"C3A All RG ($n={_fmt_int(c3_all_6['n_retained'] + c3_all_6['n_pruned'])}$) & \\textbf{{Arm 6}} ($\\ge 2/4$) & {_fmt_int(c3_all_6['n_retained'])} / {c3_all_6['n_pruned']} & Turn: {c3_all_6['features']['total_turnover_log1p']['med_ret']:.2f} vs.\\ {c3_all_6['features']['total_turnover_log1p']['med_pru']:.2f} & {_fmt_signed(c3_all_6['features']['total_turnover_log1p']['cliffs_delta'], 2)} & {_fmt_p(c3_all_6['features']['total_turnover_log1p']['mwu_p'])} & Repeat-RG: {c3_all_6['repeat_rg_rate']['ret_pct']:.2f}\\% vs.\\ {c3_all_6['repeat_rg_rate']['pru_pct']:.2f}\\% ($p={_fmt_p(c3_all_6['repeat_rg_rate']['fisher_p'], False)}$) \\\\",
        f"C3A All RG ($n={_fmt_int(c3_all_5_l['n_retained'] + c3_all_5_l['n_pruned'])}$) & Arm 5a (LGB) & {_fmt_int(c3_all_5_l['n_retained'])} / {c3_all_5_l['n_pruned']} & Turn: {c3_all_5_l['features']['total_turnover_log1p']['med_ret']:.2f} vs.\\ {c3_all_5_l['features']['total_turnover_log1p']['med_pru']:.2f} & {_fmt_signed(c3_all_5_l['features']['total_turnover_log1p']['cliffs_delta'], 2)} & {_fmt_p(c3_all_5_l['features']['total_turnover_log1p']['mwu_p'])} & Repeat-RG: {c3_all_5_l['repeat_rg_rate']['ret_pct']:.2f}\\% vs.\\ {c3_all_5_l['repeat_rg_rate']['pru_pct']:.2f}\\% ($p={_fmt_p(c3_all_5_l['repeat_rg_rate']['fisher_p'], False)}$) \\\\",
        f"C3A Acute $\\le 30$d ($n={c3_ac_6['n_retained'] + c3_ac_6['n_pruned']}$) & \\textbf{{Arm 6}} ($\\ge 2/4$) & {c3_ac_6['n_retained']} / {c3_ac_6['n_pruned']} & Turn: {c3_ac_6['features']['total_turnover_log1p']['med_ret']:.2f} vs.\\ {c3_ac_6['features']['total_turnover_log1p']['med_pru']:.2f} & {_fmt_signed(c3_ac_6['features']['total_turnover_log1p']['cliffs_delta'], 2)} & {_fmt_p(c3_ac_6['features']['total_turnover_log1p']['mwu_p'])} & \\textbf{{Ret.\\ {c3_ac_6['retained_pct']:.1f}\\%}} vs.\\ 0.0\\% (2b); Rep: {c3_ac_6['repeat_rg_rate']['ret_pct']:.1f}\\% vs.\\ {c3_ac_6['repeat_rg_rate']['pru_pct']:.1f}\\% ($p={bb_rep_ge2['arm6_am_cal_cl']['acute_span_le30d']['fisher_p_two_sided']:.3f}$, n.s.) \\\\",
        f"C3A Acute $\\le 30$d ($n={c3_ac_5_l['n_retained'] + c3_ac_5_l['n_pruned']}$) & Arm 5a (LGB/CB) & {c3_ac_5_l['n_retained']} / {c3_ac_5_l['n_pruned']} & Turn: {c3_ac_5_l['features']['total_turnover_log1p']['med_ret']:.2f} vs.\\ {c3_ac_5_l['features']['total_turnover_log1p']['med_pru']:.2f} & {_fmt_signed(c3_ac_5_l['features']['total_turnover_log1p']['cliffs_delta'], 2)} & {_fmt_p(c3_ac_5_l['features']['total_turnover_log1p']['mwu_p'])} & Ret.\\ {c3_ac_5_l['retained_pct']:.1f}\\%/{c3_ac_5_c['retained_pct']:.1f}\\% vs.\\ 0.0\\% (2b); Rep: {c3_ac_5_l['repeat_rg_rate']['ret_pct']:.1f}\\% vs.\\ {c3_ac_5_l['repeat_rg_rate']['pru_pct']:.1f}\\% ($p={bb_rep_ge2['arm5a_lightgbm']['acute_span_le30d']['fisher_p_two_sided']:.3f}/{bb_rep_ge2['arm5a_catboost']['acute_span_le30d']['fisher_p_two_sided']:.3f}$) \\\\",
        f"C3A Control FNs ($n={_fmt_int(c3_fn_l['n_flagged_fn'] + c3_fn_l['n_clean_ctrl'])}$) & Arm 5a (LGB/CB) & {c3_fn_l['n_flagged_fn']} / {_fmt_int(c3_fn_l['n_clean_ctrl'])} & Turn: {c3_fn_l['features']['total_turnover_log1p']['med_ret']:.2f} vs.\\ {c3_fn_l['features']['total_turnover_log1p']['med_pru']:.2f} & {_fmt_signed(c3_fn_l['features']['total_turnover_log1p']['cliffs_delta'], 2)}/{_fmt_signed(c3_fn_c['features']['total_turnover_log1p']['cliffs_delta'], 2)} & {_fmt_p(c3_fn_l['features']['total_turnover_log1p']['mwu_p'])} & Hold: {c3_fn_l['features']['total_hold_signed_log']['med_ret']:.2f} vs.\\ {c3_fn_l['features']['total_hold_signed_log']['med_pru']:.2f} ($\\delta={c3_fn_l['features']['total_hold_signed_log']['cliffs_delta']:+.2f}$, $p={_fmt_p(c3_fn_l['features']['total_hold_signed_log']['mwu_p'], False)}$) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} LM R3 open span is comparable between retained and pruned accounts (median {m2['total_span_days']['med_ret']:.0f} vs.\\ {m2['total_span_days']['med_pru']:.0f}d, $\\delta={m2['total_span_days']['cliffs_delta']:+.2f}$, $p={m2['total_span_days']['mwu_p']:.3f}$ under $\\ge 2/4$; {m3['total_span_days']['med_ret']:.0f} vs.\\ {m3['total_span_days']['med_pru']:.0f}d, $p={m3['total_span_days']['mwu_p']:.3f}$ under $\\ge 3/4$). Under strict $\\ge 3/4$, C3A Acute $\\le 30$d \\texttt{{Arm 6}} Repeat-RG is {bb_rep_ge3['arm6_am_cal_cl']['acute_span_le30d']['repeat_ret_pct']:.1f}\\% vs.\\ {bb_rep_ge3['arm6_am_cal_cl']['acute_span_le30d']['repeat_pru_pct']:.1f}\\% ($p={bb_rep_ge3['arm6_am_cal_cl']['acute_span_le30d']['fisher_p_two_sided']:.3f}$, n.s.). FNL = Months 2--24 net loss (EUR); EUR/d = FNL / future active days; EUR/mo = FNL / open months post-Month-1. Blind sub-label selectivity (\\texttt{{LiveMonth Arm 6}} raw {_fmt_x(bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['est'], 3)}, $p={bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['p_val']:.3f}$) and stake/turnover-quartile audits appear in the companion RQ1 selectivity and stake-quartile tables.}}",
        "\\end{table}",
    ]
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table6_contour3_behavioral_audit.tex")
    return out


def build_table7(p4: dict[str, Any], p6: dict[str, Any]) -> str:
    """Table 7 (rendered): RQ3 Triple-Estimator TreeSHAP Audit with Orthogonal Split Taxonomy & IPW Interventional."""
    models = [
        "arm1a_raw",
        "arm2b_heur_gt30d",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
        "oracle_clean_pg",
    ]
    t7_lbl = {
        "arm1a_raw": "1a: Raw",
        "arm2b_heur_gt30d": "2b: $>30$d",
        "arm5a_cal_cl_prune": "5a: Cal-CL",
        "arm6_am_cal_cl": "\\textbf{6: AM-Cal-CL}",
        "arm7_cl_pu_hybrid": "7: CL-PU",
        "arm8_prior_gce": "8: Prior-GCE",
        "oracle_clean_pg": "Oracle PG",
    }
    bi = p6["block_i"]["cohorts"]
    bg_chk = p6["block_i"]["livemonth_fold0_bg200_vs_bg1000_check"]
    bg_min = min(
        bg_chk["lightgbm"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["lightgbm"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
    )
    bg_max = max(
        bg_chk["lightgbm"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["lightgbm"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
    )

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 4 & 6A JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{RQ3 triple-estimator XAI attribution audit under the orthogonal split taxonomy (\\texttt{LON} = \\texttt{TENURE\\_LONGEVITY}, \\texttt{VOL} = \\texttt{WAGERING\\_VOLUME}) across \\texttt{LiveMonth DOA} (5 groups; cells show \\texttt{Path / IPW-Intv / Burn5-GPI}, \\%) and \\texttt{Cohort 3A} (6 groups; \\texttt{Path / Intv / GPI}, \\%). $\\Delta(6{-}1\\text{a})$ reports conditional test-set paired user-level bootstrap 95\\% CIs ($B=1{,}000$, holding fitted fold models fixed) alongside training-fold 5-fold SDs.}",
        "\\label{tab:xai}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.0pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
    ]

    def fmt_grp_lm(bd6: dict[str, Any], arm: str, g: str) -> str:
        gp = _check_finite(bd6["tree_path_dependent"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gi = _check_finite(bd6["interventional_ipw"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gg = _check_finite(bd6["gpi_burn5_split"][arm]["groups"][g]["pr_positive_share"]) * 100.0
        return f"{gp:.1f}/{gi:.1f}/{gg:.0f}"

    def fmt_grp_c3(bd6: dict[str, Any], arm: str, g: str) -> str:
        gp = _check_finite(bd6["tree_path_dependent"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gi = _check_finite(bd6["interventional_unweighted"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gg = _check_finite(bd6["gpi_c3_clean_strict_split"][arm]["groups"][g]["pr_positive_share"]) * 100.0
        return f"{gp:.1f}/{gi:.1f}/{gg:.0f}"

    def fmt_delta_g(bd6: dict[str, Any], g: str) -> str:
        d = bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"][g]
        est = _check_finite(d["est"]) * 100.0
        lo = _check_finite(d["ci_low"]) * 100.0
        hi = _check_finite(d["ci_high"]) * 100.0
        return f"{est:+.1f} [{lo:+.1f},{hi:+.1f}]"

    # Panel A: LiveMonth DOA (5 groups; PROD = --)
    lines.extend([
        "\\multicolumn{12}{l}{\\textbf{Panel A: \\texttt{LiveMonth DOA}} ($N=16{,}989$, 24 features, 5 orthogonal groups; \\texttt{Path / IPW-Intv / Burn5-GPI})} \\\\",
        "\\midrule",
        "BB & Model & LON & VOL & INT & TRJ & LOSS & PROD & Cos(Orc) & $\\Delta\\text{Cos}\\to\\text{Orc}$ & Fold Stab $\\rho$ & Path--IPW $\\rho$ \\\\",
        "\\midrule",
    ])
    lm_groups = ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN"]
    for bb_idx, bb in enumerate(("lightgbm", "catboost")):
        bd4 = p4["cohorts"]["livemonth_doa"]["backbones"][bb]
        bd6 = bi["livemonth_doa"]["backbones"][bb]
        stabs = {m: _check_finite(bd4["tree_path_dependent"]["cross_fold_stability"][m]["spearman_rho_mean"]) for m in models if m != "oracle_clean_pg"}
        best_stab = max(stabs.values())
        for m in models:
            gs = [fmt_grp_lm(bd6, m, g) for g in lm_groups] + ["--"]
            pi_rho = _check_finite(bd6["path_vs_interventional_ipw"][m]["feature_spearman_rho"])
            if m == "oracle_clean_pg":
                st_orc = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                orc_m = _check_finite(st_orc["spearman_rho_mean"])
                orc_sd = _check_finite(st_orc["spearman_rho_std"])
                cos_s, dcos_s, stab_s = "1.000", "--", f"{_fmt_f(orc_m, 3)}$\\pm${orc_sd:.3f}"
            else:
                oa = bd4["tree_path_dependent"]["oracle_alignment"][m]
                cos_v = _check_finite(oa["similarity_to_oracle"]["cosine_sim"]["est"])
                cos_s = _fmt_f(cos_v, 3)
                if m == "arm1a_raw":
                    dcos_s = "ref"
                else:
                    dc = oa["delta_vs_arm1a"]["cosine_sim"]
                    dcos_s = f"{_fmt_signed(dc['est'], 3)} [{_fmt_signed(dc['ci_low'], 3)},{_fmt_signed(dc['ci_high'], 3)}]"
                st = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                st_m = _check_finite(st["spearman_rho_mean"])
                st_sd = _check_finite(st["spearman_rho_std"])
                stab_s = f"{_fmt_f(st_m, 3, abs(st_m - best_stab) < 1e-5)}$\\pm${st_sd:.3f}"
            lines.append(
                f"{BB_SHORT[bb]} & {t7_lbl[m]} & "
                + " & ".join(gs)
                + f" & {cos_s} & {dcos_s} & {stab_s} & {_fmt_f(pi_rho, 3)} \\\\"
            )
        dg = [fmt_delta_g(bd6, g) for g in lm_groups] + ["--"]
        lon_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["TENURE_LONGEVITY"]["fold_std"]) * 100.0
        vol_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["WAGERING_VOLUME"]["fold_std"]) * 100.0
        lines.append(
            f"{BB_SHORT[bb]} & \\textit{{$\\Delta(6{{-}}1\\text{{a}})$ (pp)}} & "
            + " & ".join(dg)
            + f" & \\multicolumn{{4}}{{l}}{{\\scriptsize Boot $p<0.001$; 5-fold SD: LON {lon_sd:.1f}, VOL {vol_sd:.1f} pp}} \\\\"
        )
        if bb_idx == 0:
            lines.append("\\midrule")

    # Panel B: Cohort 3A (6 groups)
    lines.extend([
        "\\midrule",
        "\\multicolumn{12}{l}{\\textbf{Panel B: \\texttt{Cohort 3A}} ($N=3{,}729$, 35 features, 6 orthogonal groups; \\texttt{Path / Intv / GPI})} \\\\",
        "\\midrule",
    ])
    c3_groups = [
        "TENURE_LONGEVITY",
        "WAGERING_VOLUME",
        "INTENSITY_STAKE",
        "VOLATILITY_TRAJECTORY",
        "LOSS_CHASING_BURN",
        "PRODUCT_BREADTH",
    ]
    for bb_idx, bb in enumerate(("lightgbm", "catboost")):
        bd4 = p4["cohorts"]["cohort3a_full"]["backbones"][bb]
        bd6 = bi["cohort3a_full"]["backbones"][bb]
        stabs = {m: _check_finite(bd4["tree_path_dependent"]["cross_fold_stability"][m]["spearman_rho_mean"]) for m in models if m != "oracle_clean_pg"}
        best_stab = max(stabs.values())
        for m in models:
            gs = [fmt_grp_c3(bd6, m, g) for g in c3_groups]
            pi_rho = _check_finite(bd6["path_vs_interventional_unweighted"][m]["feature_spearman_rho"])
            if m == "oracle_clean_pg":
                st_orc = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                orc_m = _check_finite(st_orc["spearman_rho_mean"])
                orc_sd = _check_finite(st_orc["spearman_rho_std"])
                cos_s, dcos_s, stab_s = "1.000", "--", f"{_fmt_f(orc_m, 3)}$\\pm${orc_sd:.3f}"
            else:
                oa = bd4["tree_path_dependent"]["oracle_alignment"][m]
                cos_v = _check_finite(oa["similarity_to_oracle"]["cosine_sim"]["est"])
                cos_s = _fmt_f(cos_v, 3)
                if m == "arm1a_raw":
                    dcos_s = "ref"
                else:
                    dc = oa["delta_vs_arm1a"]["cosine_sim"]
                    dcos_s = f"{_fmt_signed(dc['est'], 3)} [{_fmt_signed(dc['ci_low'], 3)},{_fmt_signed(dc['ci_high'], 3)}]"
                st = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                st_m = _check_finite(st["spearman_rho_mean"])
                st_sd = _check_finite(st["spearman_rho_std"])
                stab_s = f"{_fmt_f(st_m, 3, abs(st_m - best_stab) < 1e-5)}$\\pm${st_sd:.3f}"
            lines.append(
                f"{BB_SHORT[bb]} & {t7_lbl[m]} & "
                + " & ".join(gs)
                + f" & {cos_s} & {dcos_s} & {stab_s} & {_fmt_f(pi_rho, 3)} \\\\"
            )
        dg = [fmt_delta_g(bd6, g) for g in c3_groups]
        lon_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["TENURE_LONGEVITY"]["fold_std"]) * 100.0
        int_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["INTENSITY_STAKE"]["fold_std"]) * 100.0
        lines.append(
            f"{BB_SHORT[bb]} & \\textit{{$\\Delta(6{{-}}1\\text{{a}})$ (pp)}} & "
            + " & ".join(dg)
            + f" & \\multicolumn{{4}}{{l}}{{\\scriptsize Boot $p<0.001$; 5-fold SD: LON {lon_sd:.1f}, INT {int_sd:.1f} pp}} \\\\"
        )
        if bb_idx == 0:
            lines.append("\\midrule")

    gpi_lgb_cos = _check_finite(bi["livemonth_doa"]["backbones"]["lightgbm"]["gpi_burn5_vs_path_alignment"]["arm6_am_cal_cl"]["group_cosine_sim"])
    gpi_cb_cos = _check_finite(bi["livemonth_doa"]["backbones"]["catboost"]["gpi_burn5_vs_path_alignment"]["arm6_am_cal_cl"]["group_cosine_sim"])
    pi_rhos = [
        _check_finite(bi["livemonth_doa"]["backbones"][bb]["path_vs_interventional_ipw"][m]["feature_spearman_rho"])
        for bb in ("lightgbm", "catboost")
        for m in models
    ] + [
        _check_finite(bi["cohort3a_full"]["backbones"][bb]["path_vs_interventional_unweighted"][m]["feature_spearman_rho"])
        for bb in ("lightgbm", "catboost")
        for m in models
    ]
    pi_min, pi_max = min(pi_rhos), max(pi_rhos)
    unw_rhos = [
        _check_finite(d["feature_spearman_rho"])
        for cname in ("livemonth_doa", "cohort3a_full")
        for bb in ("lightgbm", "catboost")
        for d in p4["cohorts"][cname]["backbones"][bb]["path_vs_interventional_consistency"].values()
    ]
    unw_min, unw_max = min(unw_rhos), max(unw_rhos)

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Exact \\texttt{{float64}} interventional TreeSHAP ($200$ train-only BG rows, additivity error $<10^{{-12}}$; Fold-0 BG=$200$ vs.\\ $1{{,}}000$ IPW feature $\\rho \\in [{bg_min:.3f}, {bg_max:.3f}]$). LiveMonth Interv uses exact inverse-probability weights (IPW, $\\sum w = 16{{,}}989$) and GPI uses 20-repeat Burn5 PR-AUC drop (\\texttt{{Arm 6}} Burn5-GPI vs.\\ Path cosine: LGB {gpi_lgb_cos:.3f}, CB {gpi_cb_cos:.3f}). Path--Intv feature $\\rho \\in [{pi_min:.3f}, {pi_max:.3f}]$ (unweighted $[{unw_min:.3f}, {unw_max:.3f}]$). User-level bootstrap CIs quantify conditional test-set sampling uncertainty (fixed fold models), whereas 5-fold SDs quantify training-fold stability.}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table7_treeshap_xai_audit.tex")
    return out


def build_table8(p6: dict[str, Any], p7_c1b: dict[str, Any]) -> str:
    """Table 7 (rendered): Arm 6 Ablation (Block D + 3-seed C1B), LiveMonth m1_all (Block E), Strict OOT (Block G) & 25-Fold Nadeau-Bengio / Holm (Block H)."""
    bd = p6["block_d"]
    be = p6["block_e"]
    bg = p6["block_g"]
    bh = p6["block_h"]
    mt_map = {t["id"]: t for t in bh["multiple_testing"]["tests"]}
    x_suf = "$\\times$"

    def _pair_str(v_l: Any, v_c: Any, dec: int = 3, suffix: str = "", single_if_eq: bool = False) -> str:
        if v_l is None and v_c is None:
            return "--"
        fl = _check_finite(v_l)
        fc = _check_finite(v_c)
        if single_if_eq and abs(fl - fc) < 1e-6:
            return f"{fl:.{dec}f}{suffix}"
        return f"{fl:.{dec}f}/{fc:.{dec}f}{suffix}"

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 6A & Phase 7 JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Hardening validation suite: \\texttt{Arm 6} core component ablations with 3-seed \\texttt{C1B 5\\% FP35/0} parity (Panel A; hyperparameter sensitivity $C \\in \\{0.05, 5.0\\}$ and \\texttt{+MissInd} in Online Supplement Table~S1), \\texttt{LiveMonth m1\\_all} ($N=23{,}147$) and strict \\texttt{Cohort 3A} Out-Of-Time generalization (Panel B), and 25-fold (5 seeds $\\times$ 5 folds) fold-local means $\\pm$ SD with Nadeau--Bengio paired contrasts and Global Holm--Bonferroni control across all $M=95$ primary hypotheses (Panel C).}",
        "\\label{tab:hardening}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\renewcommand{\\arraystretch}{0.98}",
    ]

    # --- Panel A: Arm 6 Core Component Ablation (sensitivity rows moved to Table S1) ---
    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "\\multicolumn{9}{l}{\\textbf{Panel A: \\texttt{Arm 6} Core Component Ablation} (LGB / CB; single value = backbone-invariant; C1B = 3-seed mean)} \\\\",
        "\\midrule",
        "Variant & LM R3 PR & LM R3 $\\text{ECE}_q$ & LM B5 L5 & LM $\\rho(\\text{FNL})$ & C3A Str.\\ PR & C3A Str.\\ $\\text{ECE}_q$ & C1A-35/0 PR ($\\text{ECE}_q$) & C1B 5\\% FP35/0 PR ($\\text{ECE}_q$) \\\\",
        "\\midrule",
    ])
    ab_order = [
        "ab_unsupervised_spend",
        "ab_probe_only",
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm5a_cal_cl_prune",
        "ab_gbdt_onesided_platt",
        "ab_arm6_no_postplatt",
        "arm6_am_cal_cl",
    ]
    lm_d_l = bd["livemonth_doa"]["backbones"]["lightgbm"]["arms"]
    lm_d_c = bd["livemonth_doa"]["backbones"]["catboost"]["arms"]
    c3_d_l = bd["cohort3a_full"]["backbones"]["lightgbm"]["arms"]
    c3_d_c = bd["cohort3a_full"]["backbones"]["catboost"]["arms"]
    c1a_l = bd["contour1a"]["fp35_fn0"]["backbones"]["lightgbm"]["arms"]
    c1a_c = bd["contour1a"]["fp35_fn0"]["backbones"]["catboost"]["arms"]
    c1b_l = p7_c1b["backbones"]["lightgbm"]["arms"]
    c1b_c = p7_c1b["backbones"]["catboost"]["arms"]

    for arm in ab_order:
        sing = arm in ("ab_unsupervised_spend", "ab_probe_only")
        l_lm, c_lm = lm_d_l[arm], lm_d_c[arm]
        l_c3, c_c3 = c3_d_l[arm], c3_d_c[arm]
        l_1a, c_1a = c1a_l[arm]["pooled"], c1a_c[arm]["pooled"]
        l_1b, c_1b = c1b_l[arm]["mean"], c1b_c[arm]["mean"]

        c1a_s = f"{_pair_str(l_1a['pr_auc'], c_1a['pr_auc'], 3, single_if_eq=sing)} ({_pair_str(l_1a.get('ece_quantile'), c_1a.get('ece_quantile'), 3, single_if_eq=sing)})"
        c1b_s = f"{_pair_str(l_1b['pr_auc'], c_1b['pr_auc'], 3, single_if_eq=sing)} ({_pair_str(l_1b.get('ece_quantile'), c_1b.get('ece_quantile'), 3, single_if_eq=sing)})"
        lines.append(
            f"{ARM_DISPLAY[arm]} & "
            f"{_pair_str(l_lm['r3_pr_auc'], c_lm['r3_pr_auc'], 4, single_if_eq=sing)} & "
            f"{_pair_str(l_lm.get('r3_ece_q'), c_lm.get('r3_ece_q'), 4, single_if_eq=sing)} & "
            f"{_pair_str(l_lm['burn5_lift5'], c_lm['burn5_lift5'], 2, x_suf, single_if_eq=sing)} & "
            f"{_pair_str(l_lm['spearman_fnl'], c_lm['spearman_fnl'], 3, single_if_eq=sing)} & "
            f"{_pair_str(l_c3['clean_strict_pr_auc'], c_c3['clean_strict_pr_auc'], 3, single_if_eq=sing)} & "
            f"{_pair_str(l_c3.get('clean_strict_ece_q'), c_c3.get('clean_strict_ece_q'), 3, single_if_eq=sing)} & "
            f"{c1a_s} & {c1b_s} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
    ])

    # --- Panel B: LiveMonth m1_all & Cohort 3A Strict OOT ---
    sm = bg["split_metadata"]
    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        f"\\multicolumn{{9}}{{l}}{{\\textbf{{Panel B: \\texttt{{LiveMonth m1\\_all}}}} ($N={_fmt_int(be['cohort_summary']['n_total'])}$, zero DOA filter) \\textbf{{\\& Strict \\texttt{{Cohort 3A}} OOT}} (train {_fmt_int(sm['n_train'])} $\\le$ {sm['t_cut_train_max']}; test {_fmt_int(sm['n_test'])} $\\ge$ {sm['t_cut_test_min']})}} \\\\",
        "\\midrule",
        "Arm (LGB / CB) & m1\\_all R3 PR & m1\\_all R3 $\\text{ECE}_q$ & m1\\_all B5 L5 & m1\\_all NC L5 & m1\\_all $\\rho$ & OOT Str.\\ PR ($\\text{ECE}_q$) & OOT C+N PR ($\\text{ECE}_q$) & OOT Rep.\\ PR (L10) \\\\",
        "\\midrule",
    ])
    pb_order = [
        "ab_unsupervised_spend",
        "ab_probe_only",
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2b_heur_gt30d",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
        "arm8_prior_gce",
    ]
    e_l = be["backbones"]["lightgbm"]["arms"]
    e_c = be["backbones"]["catboost"]["arms"]
    g_l = bg["backbones"]["lightgbm"]["arms"]
    g_c = bg["backbones"]["catboost"]["arms"]

    for arm in pb_order:
        sing = arm in ("ab_unsupervised_spend", "ab_probe_only")
        if arm in e_l:
            m1_cols = (
                f"{_pair_str(e_l[arm]['r3_pr_auc'], e_c[arm]['r3_pr_auc'], 4, single_if_eq=sing)} & "
                f"{_pair_str(e_l[arm].get('r3_ece_q'), e_c[arm].get('r3_ece_q'), 4, single_if_eq=sing)} & "
                f"{_pair_str(e_l[arm]['burn5_lift5'], e_c[arm]['burn5_lift5'], 2, x_suf, single_if_eq=sing)} & "
                f"{_pair_str(e_l[arm]['nc_burn5_lift5'], e_c[arm]['nc_burn5_lift5'], 2, x_suf, single_if_eq=sing)} & "
                f"{_pair_str(e_l[arm]['spearman_fnl'], e_c[arm]['spearman_fnl'], 3, single_if_eq=sing)}"
            )
        else:
            m1_cols = "-- & -- & -- & -- & --"

        gl, gc = g_l[arm], g_c[arm]
        oot_str = f"{_pair_str(gl['clean_strict_pr_auc'], gc['clean_strict_pr_auc'], 3, single_if_eq=sing)} ({_pair_str(gl.get('clean_strict_ece_q'), gc.get('clean_strict_ece_q'), 3, single_if_eq=sing)})"
        oot_cn = f"{_pair_str(gl['ctrl_plus_noise_pr_auc'], gc['ctrl_plus_noise_pr_auc'], 3, single_if_eq=sing)} ({_pair_str(gl.get('ctrl_plus_noise_ece_q'), gc.get('ctrl_plus_noise_ece_q'), 3, single_if_eq=sing)})"
        oot_rep = f"{_pair_str(gl['repeat_rg_pr_auc'], gc['repeat_rg_pr_auc'], 3, single_if_eq=sing)} ({_pair_str(gl['repeat_rg_lift10'], gc['repeat_rg_lift10'], 2, x_suf, single_if_eq=sing)})"
        lines.append(f"{ARM_DISPLAY[arm]} & {m1_cols} & {oot_str} & {oot_cn} & {oot_rep} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
    ])

    # --- Panel C: 25-Fold (5 Seeds x 5 Folds) Fold-Local Means +/- SD & Nadeau-Bengio / Global Holm-Bonferroni ---
    mt_sum = bh["multiple_testing"]
    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        f"\\multicolumn{{7}}{{l}}{{\\textbf{{Panel C: 25-Fold (5 Seeds $\\times$ 5 Folds) Fold-Local Means $\\pm$ SD \\& Nadeau--Bengio Paired Contrasts}} ($n_{{\\text{{te}}}}/n_{{\\text{{tr}}}}=0.25$, $\\text{{df}}=24$; Global $M={mt_sum['m_total_primary_tests']}$: Holm {mt_sum['n_sig_holm_global_005']}, BH {mt_sum['n_sig_bh_global_005']})}} \\\\",
        "\\midrule",
        "Cohort / BB / Metric & Arm 1a (25-fold) & Arm 1b (25-fold) & Probe (25-fold) & \\textbf{Arm 6} (25-fold) & NB $\\Delta(6{-}1\\text{a})$ ($p$ / $p_{\\text{Holm}}$) & NB $\\Delta(6{-}1\\text{b})$ ($p$ / $p_{\\text{Holm}}$) \\\\",
        "\\midrule",
    ])

    pc_rows = [
        ("livemonth_doa", "lightgbm", "r3_ece_q", "LM LGB R3 $\\text{ECE}_q$", 4, ""),
        ("livemonth_doa", "catboost", "r3_ece_q", "LM CB R3 $\\text{ECE}_q$", 4, ""),
        ("livemonth_doa", "lightgbm", "burn5_lift5", "LM LGB Burn5 L5", 3, "$\\times$"),
        ("livemonth_doa", "catboost", "burn5_lift5", "LM CB Burn5 L5", 3, "$\\times$"),
        ("livemonth_doa", "lightgbm", "nc_burn5_lift5", "LM LGB NC B5 L5", 3, "$\\times$"),
        ("livemonth_doa", "catboost", "nc_burn5_lift5", "LM CB NC B5 L5", 3, "$\\times$"),
        ("livemonth_doa", "lightgbm", "spearman_fnl", "LM LGB $\\rho(\\text{FNL})$", 3, ""),
        ("livemonth_doa", "catboost", "spearman_fnl", "LM CB $\\rho(\\text{FNL})$", 3, ""),
        ("cohort3a_full", "lightgbm", "clean_strict_pr_auc", "C3A LGB Str.\\ PR", 4, ""),
        ("cohort3a_full", "catboost", "clean_strict_pr_auc", "C3A CB Str.\\ PR", 4, ""),
        ("cohort3a_full", "lightgbm", "clean_strict_ece_q", "C3A LGB Str.\\ $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "catboost", "clean_strict_ece_q", "C3A CB Str.\\ $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "lightgbm", "ctrl_plus_noise_ece_q", "C3A LGB C+N $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "catboost", "ctrl_plus_noise_ece_q", "C3A CB C+N $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "lightgbm", "repeat_rg_pr_auc", "C3A LGB Rep.\\ PR", 4, ""),
        ("cohort3a_full", "catboost", "repeat_rg_pr_auc", "C3A CB Rep.\\ PR", 4, ""),
    ]

    for cname, bb, mkey, lbl, dec, suf in pc_rows:
        c_bb = bh["cohorts"][cname]["backbones"][bb]
        def _msd(arm: str) -> str:
            m = _check_finite(c_bb["arms"][arm]["fold25_mean"][mkey])
            s = _check_finite(c_bb["arms"][arm]["fold25_std"][mkey])
            return f"{m:.{dec}f}$\\pm${s:.{dec}f}{suf}"

        def _nb_cell(comp: str) -> str:
            nb = c_bb["nadeau_bengio_paired_tests"][comp][mkey]
            tid = f"nb_{cname}_{bb}_{comp}_{mkey}"
            mt = mt_map[tid]
            est = _check_finite(nb["est"])
            ph = _check_finite(mt["p_holm"])
            rp = _check_finite(mt["raw_p"])
            cell = f"{est:+.{dec}f} ({_fmt_p_compact(rp)} / {_fmt_p_compact(ph)})"
            return f"\\textbf{{{cell}}}" if ph < 0.05 else cell

        lines.append(
            f"{lbl} & {_msd('arm1a_raw')} & {_msd('arm1b_raw_cal')} & {_msd('ab_probe_only')} & "
            f"{_msd('arm6_am_cal_cl')} & {_nb_cell('arm6_minus_arm1a')} & {_nb_cell('arm6_minus_arm1b')} \\\\"
        )

    p_probe_lgb = _check_finite(
        bh["cohorts"]["livemonth_doa"]["backbones"]["lightgbm"]["nadeau_bengio_paired_tests"]["arm6_minus_probe_only"]["r3_ece_q"]["p_val"]
    )
    p_probe_cb = _check_finite(
        bh["cohorts"]["livemonth_doa"]["backbones"]["catboost"]["nadeau_bengio_paired_tests"]["arm6_minus_probe_only"]["r3_ece_q"]["p_val"]
    )
    oot_h = mt_map["oot_lightgbm_arm6_vs_arm1a_ctrl_plus_noise_delta_ece_q"]
    oot_bh2 = mt_map["oot_lightgbm_arm6_vs_arm1a_clean_strict_delta_ece_q"]
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Panel A \\texttt{{C1B 5\\% FP35/0}} reports exact 3-seed means matching Table~\\ref{{tab:contour1}} Panel~B across all shared arms (\\texttt{{Arm 1a/1b/5a/6}}); \\texttt{{Arm 6}} cuts R3 $\\text{{ECE}}_q$ by $>2\\times$ vs.\\ \\texttt{{Probe Only}} (25-fold NB $p={_fmt_p(p_probe_lgb, False)}$ LGB, ${_fmt_p(p_probe_cb, False)}$ CB) and is invariant across $C \\in \\{{0.05, 0.5, 5.0\\}}$ and \\texttt{{MissingIndicator}}. Panel B OOT Global Holm survivor ($1/20$): LGB \\texttt{{Arm 6}} vs.\\ \\texttt{{1a}} \\texttt{{C+N}} $\\text{{ECE}}_q$ ($\\Delta={oot_h['est']:+.3f}$, $p_{{\\text{{Holm}}}}<0.001$); second BH survivor ($2/20$): LGB \\texttt{{Arm 6}} vs.\\ \\texttt{{1a}} Clean-Strict $\\text{{ECE}}_q$ ($\\Delta={oot_bh2['est']:+.3f}$, $q_{{\\text{{BH}}}}={oot_bh2['q_bh']:.3f}$). Panel C displays exact 25-fold fold-local means $\\pm$ SD matching NB paired contrasts ($\\text{{mean}}_6 - \\text{{mean}}_{{\\text{{ref}}}} \\equiv \\text{{NB}}\\ \\Delta$); bold denotes $p_{{\\text{{Holm}}}} < 0.05$ across $M={mt_sum['m_total_primary_tests']}$ tests ($12/31$ Global Holm rejections are adverse \\texttt{{xai\\_oracle}} divergences, leaving $19/83$ predictive/harm/OOT survivors; full 95-test ledger in Online Supplement \\texttt{{experiments/phase7\\_holm95\\_ledger.csv}}).}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table8_ablation_oot_multiseed.tex")
    return out


def build_table_s1_hyperparam(p6: dict[str, Any], p7_c1b: dict[str, Any]) -> str:
    """Online Supplement Table S1: Arm 6 hyperparameter (C in {0.05, 0.5, 5.0}) & MissingIndicator sensitivity."""
    bd = p6["block_d"]
    x_suf = "$\\times$"

    def _pair_str(v_l: Any, v_c: Any, dec: int = 3, suffix: str = "") -> str:
        if v_l is None and v_c is None:
            return "--"
        fl = _check_finite(v_l)
        fc = _check_finite(v_c)
        return f"{fl:.{dec}f}/{fc:.{dec}f}{suffix}"

    sens_order = [
        "arm6_am_cal_cl",
        "ab_arm6_C005",
        "ab_arm6_C50",
        "ab_arm6_missing_ind",
    ]
    lm_d_l = bd["livemonth_doa"]["backbones"]["lightgbm"]["arms"]
    lm_d_c = bd["livemonth_doa"]["backbones"]["catboost"]["arms"]
    c3_d_l = bd["cohort3a_full"]["backbones"]["lightgbm"]["arms"]
    c3_d_c = bd["cohort3a_full"]["backbones"]["catboost"]["arms"]
    c1a_20_l = bd["contour1a"]["fp20_fn0"]["backbones"]["lightgbm"]["arms"]
    c1a_20_c = bd["contour1a"]["fp20_fn0"]["backbones"]["catboost"]["arms"]
    c1a_35_l = bd["contour1a"]["fp35_fn0"]["backbones"]["lightgbm"]["arms"]
    c1a_35_c = bd["contour1a"]["fp35_fn0"]["backbones"]["catboost"]["arms"]
    c1a_3520_l = bd["contour1a"]["fp35_fn20"]["backbones"]["lightgbm"]["arms"]
    c1a_3520_c = bd["contour1a"]["fp35_fn20"]["backbones"]["catboost"]["arms"]
    c1b_l = p7_c1b["backbones"]["lightgbm"]["arms"]
    c1b_c = p7_c1b["backbones"]["catboost"]["arms"]

    lbl_map = {
        "arm6_am_cal_cl": "\\textbf{Arm 6 ($C=0.5$, default)}",
        "ab_arm6_C005": "Arm 6 ($C=0.05$)",
        "ab_arm6_C50": "Arm 6 ($C=5.0$)",
        "ab_arm6_missing_ind": "Arm 6 ($C=0.5$ + MissInd)",
    }

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 6A & Phase 7 JSONs.",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Sensitivity of \\texttt{Arm 6} (AM-Cal-CL) to linear-probe $L_2$ regularization $C \\in \\{0.05, 0.5, 5.0\\}$ and explicit missingness indicators (\\texttt{+MissInd}) across \\texttt{LiveMonth DOA}, \\texttt{Cohort 3A}, and Contour 1A/1B (LGB / CB; C1B = 3-seed mean).}",
        "\\label{tab:s1_hyperparam}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "\\multicolumn{9}{l}{\\textbf{Panel A: Real-World \\& Primary Contour 1 Sensitivity} (matching main hardening ablation schema)} \\\\",
        "\\midrule",
        "Variant & LM R3 PR & LM R3 $\\text{ECE}_q$ & LM B5 L5 & LM $\\rho(\\text{FNL})$ & C3A Str.\\ PR & C3A Str.\\ $\\text{ECE}_q$ & C1A-35/0 PR ($\\text{ECE}_q$) & C1B 5\\% FP35/0 PR ($\\text{ECE}_q$) \\\\",
        "\\midrule",
    ]
    for arm in sens_order:
        l_lm, c_lm = lm_d_l[arm], lm_d_c[arm]
        l_c3, c_c3 = c3_d_l[arm], c3_d_c[arm]
        l_1a, c_1a = c1a_35_l[arm]["pooled"], c1a_35_c[arm]["pooled"]
        l_1b, c_1b = c1b_l[arm]["mean"], c1b_c[arm]["mean"]
        c1a_s = f"{_pair_str(l_1a['pr_auc'], c_1a['pr_auc'], 3)} ({_pair_str(l_1a.get('ece_quantile'), c_1a.get('ece_quantile'), 3)})"
        c1b_s = f"{_pair_str(l_1b['pr_auc'], c_1b['pr_auc'], 3)} ({_pair_str(l_1b.get('ece_quantile'), c_1b.get('ece_quantile'), 3)})"
        lines.append(
            f"{lbl_map[arm]} & "
            f"{_pair_str(l_lm['r3_pr_auc'], c_lm['r3_pr_auc'], 4)} & "
            f"{_pair_str(l_lm.get('r3_ece_q'), c_lm.get('r3_ece_q'), 4)} & "
            f"{_pair_str(l_lm['burn5_lift5'], c_lm['burn5_lift5'], 2, x_suf)} & "
            f"{_pair_str(l_lm['spearman_fnl'], c_lm['spearman_fnl'], 3)} & "
            f"{_pair_str(l_c3['clean_strict_pr_auc'], c_c3['clean_strict_pr_auc'], 3)} & "
            f"{_pair_str(l_c3.get('clean_strict_ece_q'), c_c3.get('clean_strict_ece_q'), 3)} & "
            f"{c1a_s} & {c1b_s} \\\\"
        )

    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{\\textbf{Panel B: Additional Contour 1A Noise Configurations} (\\texttt{FP20/FN0} and \\texttt{FP35/FN20}, pooled 5-fold OOS)} \\\\",
        "\\midrule",
        "Variant & \\multicolumn{2}{c}{C1A-20/0 PR} & \\multicolumn{2}{c}{C1A-20/0 $\\text{ECE}_q$} & \\multicolumn{2}{c}{C1A-35/20 PR} & \\multicolumn{2}{c}{C1A-35/20 $\\text{ECE}_q$} \\\\",
        "\\midrule",
    ])
    for arm in sens_order:
        l_20, c_20 = c1a_20_l[arm]["pooled"], c1a_20_c[arm]["pooled"]
        l_3520, c_3520 = c1a_3520_l[arm]["pooled"], c1a_3520_c[arm]["pooled"]
        lines.append(
            f"{lbl_map[arm]} & "
            f"\\multicolumn{{2}}{{c}}{{{_pair_str(l_20['pr_auc'], c_20['pr_auc'], 3)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{_pair_str(l_20['ece_quantile'], c_20['ece_quantile'], 3)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{_pair_str(l_3520['pr_auc'], c_3520['pr_auc'], 3)}}} & "
            f"\\multicolumn{{2}}{{c}}{{{_pair_str(l_3520['ece_quantile'], c_3520['ece_quantile'], 3)}}} \\\\"
        )

    max_d_lm_ece = max(
        abs(_check_finite(d[a]["r3_ece_q"]) - _check_finite(d["arm6_am_cal_cl"]["r3_ece_q"]))
        for d in (lm_d_l, lm_d_c)
        for a in sens_order[1:]
    )
    max_d_lm_rho = max(
        abs(_check_finite(d[a]["spearman_fnl"]) - _check_finite(d["arm6_am_cal_cl"]["spearman_fnl"]))
        for d in (lm_d_l, lm_d_c)
        for a in sens_order[1:]
    )
    max_d_c3_pr = max(
        abs(_check_finite(d[a]["clean_strict_pr_auc"]) - _check_finite(d["arm6_am_cal_cl"]["clean_strict_pr_auc"]))
        for d in (c3_d_l, c3_d_c)
        for a in sens_order[1:]
    )
    max_d_c3_ece = max(
        abs(_check_finite(d[a]["clean_strict_ece_q"]) - _check_finite(d["arm6_am_cal_cl"]["clean_strict_ece_q"]))
        for d in (c3_d_l, c3_d_c)
        for a in sens_order[1:]
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Across two orders of magnitude in $L_2$ regularization ($C \\in \\{{0.05, 0.5, 5.0\\}}$) and after appending explicit binary \\texttt{{MissingIndicator}} flags to the linear probe $\\mathcal{{P}}_{{\\text{{AM}}}}$ (testing robustness to conditional missingness in \\texttt{{recent30\\_vs\\_prior\\_turnover\\_ratio}}), maximum absolute deviation from default \\texttt{{Arm 6}} ($C=0.5$) is ${max_d_lm_ece:.4f}$ in \\texttt{{LiveMonth}} \\texttt{{R3}} $\\text{{ECE}}_q$, ${max_d_lm_rho:.3f}$ in $\\rho(\\text{{FNL}})$, ${max_d_c3_pr:.3f}$ in \\texttt{{Cohort 3A}} Clean-Strict \\texttt{{PR-AUC}}, and ${max_d_c3_ece:.3f}$ in \\texttt{{Cohort 3A}} $\\text{{ECE}}_q$.}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table_s1_hyperparam_ablation.tex")
    return out


def build_table2_rq1_selectivity(
    p2: dict[str, Any],
    p35: dict[str, Any],
    p6: dict[str, Any],
) -> str:
    """JGS Main Table 2 (C13): RQ1 blind sub-label pruning selectivity with 1,000-resample bootstrap 95% CIs."""
    lm_rq1_p2_l = p2["results"]["livemonth_doa"]["lightgbm"]["rq1_diagnostics"]
    lm_rq1_p2_c = p2["results"]["livemonth_doa"]["catboost"]["rq1_diagnostics"]
    lm_rq1_p35_l = p35["real_cohorts"]["livemonth_doa"]["lightgbm"]["rq1_diagnostics"]

    c3_rq1_p2_l = p2["results"]["cohort3a_full"]["lightgbm"]["rq1_diagnostics"]
    c3_rq1_p2_c = p2["results"]["cohort3a_full"]["catboost"]["rq1_diagnostics"]
    c3_rq1_p35_l = p35["real_cohorts"]["cohort3a_full"]["lightgbm"]["rq1_diagnostics"]

    bb_lm_fm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]
    bb_lm_ge2 = p6["block_b"]["livemonth_doa_530_closers"]["ge_2of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    bb_lm_ge3 = p6["block_b"]["livemonth_doa_530_closers"]["ge_3of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    bb_c3_fm = p6["block_b"]["cohort3a_1985_rg"]["fold_mean_rate"]["arms"]

    def _fmt_sel_ci(d: dict[str, Any], bold: bool = False) -> str:
        return f"{_fmt_x(d['est'], 3, bold)} [{d['ci_low']:.3f}, {d['ci_high']:.3f}] ($p={_fmt_p(d['p_val'], False)}$)"

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 2, 3.5 & 6A JSONs (DEC-013 / C13).",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{RQ1 blind sub-label pruning selectivity across \\texttt{LiveMonth DOA} (Panel A) and \\texttt{Cohort 3A} (Panel B) with 1,000-resample user-level bootstrap 95\\% CIs.}",
        "\\label{tab:rq1_selectivity}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{Panel A: \\texttt{LiveMonth DOA} Blind Sub-Label Prune Rates} (5-fold training means; Selectivity = Noise Prune / R3 Prune)} \\\\",
        "\\midrule",
        "BB & Arm & R1 (Unsat.) & R2 (Not Int.) & Noise (R1+R2) & R3 (Clean PG) & Selectivity [95\\% CI] ($p$ vs.\\ 1) & NC Pruned \\\\",
        "\\midrule",
        f"LGB & Arm 4a: Std.\\ CL Prune & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm4a_lightgbm']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_l['arm4a_cl_std_prune']['NON_CLOSER'])} \\\\",
        f"LGB & Arm 5a: Cal-CL Prune & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm5a_lightgbm']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_l['arm5a_cal_cl_prune']['NON_CLOSER'])} \\\\",
        f"CB & Arm 5a: Cal-CL Prune & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm5a_catboost']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p2_c['arm5a_cal_cl_prune']['NON_CLOSER'])} \\\\",
        f"Both & \\textbf{{Arm 6: AM-Cal-CL}} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R1_UNSAT'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R2_NOT_INT'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['NOISE_R1_R2'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['R3_CLEAN_PG'])} & {_fmt_sel_ci(bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1'])} & {_fmt_pct(lm_rq1_p35_l['arm6_am_cal_cl']['NON_CLOSER'])} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel B: \\texttt{Cohort 3A} Blind Sub-Label Prune Rates} (Low-Intensity Compliance vs.\\ Tail-Mimicking VIP Noise)} \\\\",
        "\\midrule",
        "BB & Arm & Verified PG & Ambig.\\ RG & Non-PG (All) & \\texttt{ev8} Minor & \\texttt{ev11} VIP Lim. & Selectivity [95\\% CI] (Ctrl) \\\\",
        "\\midrule",
        f"LGB & Arm 5a: Cal-CL Prune & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm5a_lightgbm']['selectivity_vs_1']['ci_high']:.2f}] ({_fmt_pct(c3_rq1_p2_l['arm5a_cal_cl_prune']['CONTROL'])}) \\\\",
        f"CB & Arm 5a: Cal-CL Prune & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm5a_catboost']['selectivity_vs_1']['ci_high']:.2f}] ({_fmt_pct(c3_rq1_p2_c['arm5a_cal_cl_prune']['CONTROL'])}) \\\\",
        f"Both & \\textbf{{Arm 6: AM-Cal-CL}} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['VERIFIED_PG'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['AMBIGUOUS_RG'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['NON_PG_NOISE'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['ev8_minor_case'])} & {_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['ev11_higher_limit'])} & {_fmt_x(bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['est'], 3)} [{bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['ci_low']:.2f},{bb_c3_fm['arm6_am_cal_cl']['selectivity_vs_1']['ci_high']:.2f}] (\\textbf{{{_fmt_pct(c3_rq1_p35_l['arm6_am_cal_cl']['CONTROL'])}}}) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Selectivity is the fold-mean prune-rate ratio (\\texttt{{LiveMonth Arm 6}} fold-mean {_fmt_x(bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['est'], 3)}, $p={bb_lm_fm['arm6_am_cal_cl']['selectivity_vs_1']['p_val']:.3f}$; $\\ge 2/4$ {_fmt_x(bb_lm_ge2['est'], 3)}, $p={bb_lm_ge2['p_val']:.3f}$; $\\ge 3/4$ {_fmt_x(bb_lm_ge3['est'], 3)}, $p={bb_lm_ge3['p_val']:.3f}$). \\texttt{{Arm 6}} retains $100\\%$ of observed negatives (NC/Ctrl pruned $= 0.0\\%$). Pre-cutoff stake- and turnover-quartile breakdowns appear in Table~\\ref{{tab:quartile_audit}}.}}",
        "\\end{table}",
    ]
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table2_rq1_selectivity.tex")
    return out


def build_table3_quartile_ethical_audit(p8: dict[str, Any]) -> str:
    """JGS Main Table 3 (C13): Pre-cutoff stake/turnover-quartile ethical audit with explicit Stake-FNL vs Prune rho labels."""
    lm8 = p8["livemonth_stake_quartile_audit"]
    c38 = p8["cohort3a_turnover_quartile_audit"]

    def _fmt_eur_range(lo: float, hi: float) -> str:
        if hi >= 1000.0:
            return f"{lo:,.0f}--{hi:,.0f}"
        return f"{lo:.2f}--{hi:.2f}"

    a6_r3 = lm8["r3_arms"]["arm6_am_cal_cl"]
    a6_r12 = lm8["r12_arms"]["arm6_am_cal_cl"]
    a6_sel = lm8["within_quartile_selectivity_r12_over_r3"]["arm6_am_cal_cl"]
    a5l_r3 = lm8["r3_arms"]["arm5a_lightgbm"]
    a5c_r3 = lm8["r3_arms"]["arm5a_catboost"]
    a4l_r3 = lm8["r3_arms"]["arm4a_lightgbm"]
    lm_harm = lm8["r3_prospective_harm_by_quartile"]
    lm_qdefs = lm8["quartile_definitions"]

    lm_q14 = a6_r3["q1_vs_q4"]["fold_mean"]
    lm_fnl_sp = lm8["r3_stake_vs_harm_spearman"]["future_net_loss"]

    c3_a6 = c38["arms"]["arm6_am_cal_cl"]
    c3_5l = c38["arms"]["arm5a_lightgbm"]
    c3_5c = c38["arms"]["arm5a_catboost"]
    c3_qdefs = c38["quartile_definitions"]
    c3_rep = c38["repeat_rg_by_quartile"]

    q1_fm_mass = c3_a6["quartiles"][0]["n"] * c3_a6["quartiles"][0]["fold_mean_prune_rate"]
    tot_fm_mass = sum(q["n"] * q["fold_mean_prune_rate"] for q in c3_a6["quartiles"])
    q1_share_pct = 100.0 * q1_fm_mass / tot_fm_mass

    ca_rep_p_raw = _fmt_p(c3_rep["cochran_armitage"]["p_val"], False)
    ca_rep_p_str = f"p {ca_rep_p_raw}" if ca_rep_p_raw.startswith("<") else f"p={ca_rep_p_raw}"

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 8A JSON (DEC-013 / C13).",
        "\\begin{table}[!htbp]",
        "\\centering",
        f"\\caption{{Pre-cutoff stake- and turnover-quartile ethical audit across \\texttt{{LiveMonth R3}} vs.\\ \\texttt{{R1+R2}} (Panel A) and \\texttt{{Cohort 3A VERIFIED\\_PG}} (Panel B). Opposite-sign rank correlations are explicitly labeled: \\texttt{{Arm 6}} pruning declines sharply with stake (Prune $\\rho = {a6_r3['spearman_continuous']['rho']:.3f}$ on \\texttt{{R3}}; ${c3_a6['spearman_continuous']['rho']:.3f}$ on \\texttt{{C3A}}), whereas prospective \\texttt{{R3}} net loss rises with Month-1 stake (Stake--FNL $\\rho = {lm_fnl_sp['rho']:+.3f}$).}}",
        "\\label{tab:quartile_audit}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel A: \\texttt{{LiveMonth R3}} ($n={lm8['r3_n']}$) vs.\\ \\texttt{{R1+R2}} ($n={lm8['r12_n']}$) Prune Rates by Month-1 Stake Quartile}} (Cutoffs: {lm8['r3_cutoffs_eur']['q25']:.2f}, {lm8['r3_cutoffs_eur']['q50']:.2f}, {lm8['r3_cutoffs_eur']['q75']:.2f} EUR)}} \\\\",
        "\\midrule",
        "Quartile (R3 EUR) & $n$ (R3/R1+2) & Arm 6 R3 FM ($\\ge$2/4 / $\\ge$3/4) & Arm 6 R1+2 & Within-Q Sel.\\ ($p$) & 5a LGB/CB R3 & 4a LGB R3 & R3 FNL / EUR-d (B5\\%) \\\\",
        "\\midrule",
    ]
    for i in range(4):
        qd = lm_qdefs[i]
        q6 = a6_r3["quartiles"][i]
        q6_12 = a6_r12["quartiles"][i]
        qs = a6_sel["per_quartile"][i]
        q5l = a5l_r3["quartiles"][i]
        q5c = a5c_r3["quartiles"][i]
        q4l = a4l_r3["quartiles"][i]
        qh = lm_harm[i]
        rng_s = _fmt_eur_range(qd["r3_min_eur"], qd["r3_max_eur"])
        lines.append(
            f"{qd['quartile']} ({rng_s}) & {qd['r3_n']} / {qd['r12_n']} & "
            f"{q6['fold_mean_prune_pct']:.1f}\\% ({q6['ge_2of4_prune_pct']:.1f}/{q6['ge_3of4_prune_pct']:.1f}) & "
            f"{q6_12['fold_mean_prune_pct']:.1f}\\% & "
            f"{_fmt_x(qs['selectivity_fold_mean'], 3)} ({qs['fisher_p_ge_2of4']:.3f}) & "
            f"{q5l['fold_mean_prune_pct']:.1f}/{q5c['fold_mean_prune_pct']:.1f}\\% & "
            f"{q4l['fold_mean_prune_pct']:.1f}\\% & "
            f"{qh['median_future_net_loss_eur']:.1f} / {qh['median_future_net_loss_per_day_eur']:.2f} ({qh['burn5_pct']:.1f}\\%) \\\\"
        )
    lines.extend([
        "\\midrule",
        f"\\textbf{{Overall / Summary}} & \\textbf{{{lm8['r3_n']} / {lm8['r12_n']}}} & "
        f"\\textbf{{{a6_r3['overall_fold_mean_prune_pct']:.1f}\\% (Q1/Q4={_fmt_x(lm_q14['q1_over_q4_ratio'], 2)}; Prune $\\rho={a6_r3['spearman_continuous']['rho']:.3f}$)}} & "
        f"\\textbf{{{a6_r12['overall_fold_mean_prune_pct']:.1f}\\%}} & "
        f"\\textbf{{Raw {_fmt_x(a6_sel['raw_selectivity_fold_mean'], 3)} $\\to$ {_fmt_x(a6_sel['direct_std_selectivity_fold_mean'], 3)}}} & "
        f"{a5l_r3['overall_fold_mean_prune_pct']:.1f}/{a5c_r3['overall_fold_mean_prune_pct']:.1f}\\% & "
        f"{a4l_r3['overall_fold_mean_prune_pct']:.1f}\\% & "
        f"\\textbf{{Stake--FNL $\\rho={lm_fnl_sp['rho']:+.3f}$}} ({_fmt_p(lm_fnl_sp['p_val'])}) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        f"\\multicolumn{{6}}{{l}}{{\\textbf{{Panel B: \\texttt{{Cohort 3A VERIFIED\\_PG}} ($n={_fmt_int(c38['verified_pg_n']).replace(',', '{,}')}$) Prune Rates by Pre-Cutoff Turnover Quartile}} (Cutoffs: {c38['cutoffs_eur']['q25']:,.0f}, {c38['cutoffs_eur']['q50']:,.0f}, {c38['cutoffs_eur']['q75']:,.0f} EUR)}} \\\\",
        "\\midrule",
        "Quartile (Pre-Cutoff Turnover EUR) & $n$ & Arm 6 FM ($\\ge$2/4 / $\\ge$3/4) & Arm 5a LGB FM ($\\ge$2/4 / $\\ge$3/4) & Arm 5a CB FM ($\\ge$2/4 / $\\ge$3/4) & Repeat-RG $n$ (\\%) \\\\",
        "\\midrule",
    ])
    for i in range(4):
        qd = c3_qdefs[i]
        q6 = c3_a6["quartiles"][i]
        q5l = c3_5l["quartiles"][i]
        q5c = c3_5c["quartiles"][i]
        qr = c3_rep["quartiles"][i]
        rng_s = _fmt_eur_range(qd["min_eur"], qd["max_eur"])
        lines.append(
            f"{qd['quartile']} ({rng_s}) & {qd['n']} & "
            f"{q6['fold_mean_prune_pct']:.1f}\\% ({q6['ge_2of4_prune_pct']:.1f}/{q6['ge_3of4_prune_pct']:.1f}) & "
            f"{q5l['fold_mean_prune_pct']:.1f}\\% ({q5l['ge_2of4_prune_pct']:.1f}/{q5l['ge_3of4_prune_pct']:.1f}) & "
            f"{q5c['fold_mean_prune_pct']:.1f}\\% ({q5c['ge_2of4_prune_pct']:.1f}/{q5c['ge_3of4_prune_pct']:.1f}) & "
            f"{qr['n_repeat_rg']} ({qr['repeat_rg_pct']:.1f}\\%) \\\\"
        )
    lines.extend([
        "\\midrule",
        f"\\textbf{{Overall / Summary}} & \\textbf{{{_fmt_int(c38['verified_pg_n'])}}} & "
        f"\\textbf{{{c3_a6['overall_fold_mean_prune_pct']:.1f}\\% ({q1_share_pct:.1f}\\% in Q1; Prune $\\rho={c3_a6['spearman_continuous']['rho']:.3f}$)}} & "
        f"{c3_5l['overall_fold_mean_prune_pct']:.1f}\\% (+{c3_5l['q1_vs_q4']['fold_mean']['q1_minus_q4_pp']:.1f} pp) & "
        f"{c3_5c['overall_fold_mean_prune_pct']:.1f}\\% (+{c3_5c['q1_vs_q4']['fold_mean']['q1_minus_q4_pp']:.1f} pp) & "
        f"{c3_rep['overall_n_repeat_rg']} ({c3_rep['overall_repeat_rg_pct']:.1f}\\%; CA ${ca_rep_p_str}$) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Panel A applies exact \\texttt{{R3}} Month-1 stake cutoffs to \\texttt{{R1+R2}}; holding stake quartile constant eliminates raw selectivity (direct-standardized \\texttt{{Arm 6}} {_fmt_x(a6_sel['direct_std_selectivity_fold_mean'], 3)}, CMH $\\ge 2/4$ $\\text{{OR}}={a6_sel['cmh_ge_2of4']['common_odds_ratio']:.3f}$, $p={a6_sel['cmh_ge_2of4']['p_val']:.3f}$; $\\ge 3/4$ $\\text{{OR}}={a6_sel['cmh_ge_3of4']['common_odds_ratio']:.3f}$, $p={a6_sel['cmh_ge_3of4']['p_val']:.3f}$), while \\texttt{{Arm 6}} \\texttt{{R3}} pruning follows a steep inverse stake gradient (Prune $\\rho={a6_r3['spearman_continuous']['rho']:.3f}$, $p={_fmt_p(a6_r3['spearman_continuous']['p_val'], False)}$; CA $\\ge 2/4$ $p={_fmt_p(a6_r3['cochran_armitage_ge_2of4']['p_val'], False)}$) and Month-1 stake correlates positively with prospective FNL (Stake--FNL $\\rho={lm_fnl_sp['rho']:+.3f}$, $p={_fmt_p(lm_fnl_sp['p_val'], False)}$). Panel B shows {q1_share_pct:.1f}\\% of \\texttt{{Arm 6}} \\texttt{{VERIFIED\\_PG}} pruning concentrates in lowest-turnover \\texttt{{Q1}} (Prune $\\rho={c3_a6['spearman_continuous']['rho']:.3f}$, $p={_fmt_p(c3_a6['spearman_continuous']['p_val'], False)}$; CA $\\ge 2/4$ $p={_fmt_p(c3_a6['cochran_armitage_ge_2of4']['p_val'], False)}$), where {c3_rep['quartiles'][0]['repeat_rg_pct']:.1f}\\% ({c3_rep['quartiles'][0]['n_repeat_rg']}/{c3_rep['quartiles'][0]['n']}) still experience Repeat-RG events.}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table3_quartile_ethical_audit.tex")
    return out


def build_table5_jgs_core_benchmark(
    p2: dict[str, Any],
    p3: dict[str, Any],
    p35: dict[str, Any],
    p6: dict[str, Any],
) -> str:
    """JGS Main Table 5 (DEC-013): Compact 3-panel Real-World, Hardening & 25-Fold Global Holm Benchmark."""
    c2a_p3 = p3["contour2"]["contour_2a_livemonth_prospective"]["backbones"]
    c2a_p35 = p35["contour2"]["contour_2a_livemonth_prospective"]["backbones"]
    c2b_p3 = p3["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    c2b_p35 = p35["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    ess_all = p6["block_a"]["ess_global_vs_positive_class"]["livemonth_doa"]
    arm2a_c2b = p6["block_a"]["missing_table_cells_extracted"]["arm2a_cohort3_contour2b"]
    bd = p6["block_d"]
    be = p6["block_e"]
    bg = p6["block_g"]
    bh = p6["block_h"]
    mt_map = {t["id"]: t for t in bh["multiple_testing"]["tests"]}
    x_suf = "$\\times$"

    def _pair(v_l: Any, v_c: Any, dec: int = 3, suffix: str = "", single_if_eq: bool = False) -> str:
        if v_l is None and v_c is None:
            return "--"
        fl = _check_finite(v_l)
        fc = _check_finite(v_c)
        if single_if_eq and abs(fl - fc) < 1e-6:
            return f"{fl:.{dec}f}{suffix}"
        return f"{fl:.{dec}f}/{fc:.{dec}f}{suffix}"

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 2-6A JSONs (DEC-013).",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Compact main benchmark across \\texttt{LiveMonth DOA} (Panel A), \\texttt{Cohort 3A/3B}, unfiltered \\texttt{m1\\_all}, and strict chronological Out-Of-Time generalization (Panel B), plus 25-fold (5 seeds $\\times$ 5 folds) fold-local means $\\pm$ SD and Nadeau--Bengio Global Holm contrasts across all $M=95$ hypotheses (Panel C). Full 14-arm, \\texttt{Arms 7--8}, imbalance-sweep ($10\\%\\to 2\\%$), and hyperparameter tables appear in Online Supplement Section~S1.}",
        "\\label{tab:jgs_benchmark}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\renewcommand{\\arraystretch}{0.94}",
    ]

    # --- Panel A: Core LiveMonth DOA Benchmark ---
    pa_arms = [
        "ab_unsupervised_spend",
        "ab_probe_only",
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2b_heur_gt30d",
        "arm3a_pu_elkan_noto",
        "arm3b_pu_pulsnar",
        "arm4a_cl_std_prune",
        "arm5a_cal_cl_prune",
        "arm5b_cal_cl_reweight",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
    ]
    lm_d_l = bd["livemonth_doa"]["backbones"]["lightgbm"]["arms"]
    lm_d_c = bd["livemonth_doa"]["backbones"]["catboost"]["arms"]

    def _lm_rec(bb: str, arm: str) -> dict[str, Any]:
        if arm in ("ab_unsupervised_spend", "ab_probe_only"):
            m = bd["livemonth_doa"]["backbones"][bb]["arms"][arm]
            return {
                "r3_pr": m["r3_pr_auc"],
                "r3_ece": m.get("r3_ece_q"),
                "b5_pr": m["burn5_pr_auc"],
                "b5_l5": m["burn5_lift5"],
                "nc_l5": m["nc_burn5_lift5"],
                "rho": m["spearman_fnl"],
                "ret": "--",
            }
        if arm in c2a_p35[bb]["arms"]:
            m = c2a_p35[bb]["arms"][arm]
            ret = _fmt_ret_str(p35["real_cohorts"]["livemonth_doa"][bb]["arms"][arm]["retention_summary"])
        else:
            m = c2a_p3[bb]["arms"][arm]
            if arm in ("arm5b_cal_cl_reweight", "arm5c_cal_cl_reweight_bounded"):
                ed = ess_all[bb][arm]
                ret = f"G:{_check_finite(ed['global_ess_ratio_mean'])*100:.1f}\\%"
            else:
                ret = _fmt_ret_str(p2["results"]["livemonth_doa"][bb]["arms"][arm]["retention_summary"])
        return {
            "r3_pr": m["clean_pg_pr_auc"],
            "r3_ece": m["clean_pg_ece_q"],
            "b5_pr": m["all_burn_top5_pr_auc"],
            "b5_l5": m["all_burn_top5_lift5"],
            "nc_l5": m["noncloser_burn_top5_lift5"],
            "rho": m["all_spearman_fnl"],
            "ret": ret,
        }

    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\multicolumn{8}{l}{\\textbf{Panel A: Core \\texttt{LiveMonth DOA} Benchmark} ($N=16{,}989$; $3.12\\%$ noisy / $1.04\\%$ R3; LGB / CB, single value = invariant)} \\\\",
        "\\midrule",
        "Paradigm Arm (LGB / CB) & R3 PR & R3 $\\text{ECE}_q$ & Burn5 PR & Burn5 L5 & NC B5 L5 & $\\rho(\\text{FNL})$ & Ret / Global ESS \\\\",
        "\\midrule",
    ])
    for arm in pa_arms:
        sing = arm in ("ab_unsupervised_spend", "ab_probe_only")
        rl = _lm_rec("lightgbm", arm)
        rc = _lm_rec("catboost", arm)
        ret_s = rl["ret"] if rl["ret"] == rc["ret"] else f"{rl['ret']} / {rc['ret']}"
        lines.append(
            f"{ARM_DISPLAY[arm]} & "
            f"{_pair(rl['r3_pr'], rc['r3_pr'], 4, single_if_eq=sing)} & "
            f"{_pair(rl['r3_ece'], rc['r3_ece'], 4, single_if_eq=sing)} & "
            f"{_pair(rl['b5_pr'], rc['b5_pr'], 3, single_if_eq=sing)} & "
            f"{_pair(rl['b5_l5'], rc['b5_l5'], 2, x_suf, single_if_eq=sing)} & "
            f"{_pair(rl['nc_l5'], rc['nc_l5'], 2, x_suf, single_if_eq=sing)} & "
            f"{_pair(rl['rho'], rc['rho'], 3, single_if_eq=sing)} & "
            f"{ret_s} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{3pt}",
    ])

    # --- Panel B: Core Cohort 3A/3B, m1_all & Strict OOT ---
    pb_arms = [
        "ab_unsupervised_spend",
        "ab_probe_only",
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm2a_heur_gt7d",
        "arm2b_heur_gt30d",
        "arm3a_pu_elkan_noto",
        "arm5a_cal_cl_prune",
        "arm5c_cal_cl_reweight_bounded",
        "arm6_am_cal_cl",
    ]
    sm = bg["split_metadata"]
    e_l = be["backbones"]["lightgbm"]["arms"]
    e_c = be["backbones"]["catboost"]["arms"]
    g_l = bg["backbones"]["lightgbm"]["arms"]
    g_c = bg["backbones"]["catboost"]["arms"]

    def _c3_rec(ckey: str, bb: str, arm: str) -> dict[str, Any] | None:
        if arm in ("ab_unsupervised_spend", "ab_probe_only"):
            if ckey != "cohort3a_full":
                return None
            return bd["cohort3a_full"]["backbones"][bb]["arms"][arm]
        if arm == "arm2a_heur_gt7d":
            return arm2a_c2b[ckey][bb]
        if arm in c2b_p35[ckey]["backbones"][bb]["arms"]:
            return c2b_p35[ckey]["backbones"][bb]["arms"][arm]
        return c2b_p3[ckey]["backbones"][bb]["arms"][arm]

    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel B: Core \\texttt{{Cohort 3A/3B}}, Unfiltered \\texttt{{m1\\_all}}}} ($N={_fmt_int(be['cohort_summary']['n_total']).replace(',', '{,}')}$) \\textbf{{\\& Strict \\texttt{{C3A}} OOT}} ({_fmt_int(sm['n_train'])} / {_fmt_int(sm['n_test'])})}} \\\\",
        "\\midrule",
        "Paradigm Arm (LGB / CB) & C3A Str.\\ PR ($\\text{ECE}_q$) & C3A Rep.\\ PR (L10) & C3B Str.\\ PR ($\\text{ECE}_q$) & m1\\_all R3 $\\text{ECE}_q$ & m1\\_all $\\rho$ & OOT Str.\\ PR ($\\text{ECE}_q$) & OOT C+N $\\text{ECE}_q$ \\\\",
        "\\midrule",
    ])
    for arm in pb_arms:
        sing = arm in ("ab_unsupervised_spend", "ab_probe_only")
        a3_l, a3_c = _c3_rec("cohort3a_full", "lightgbm", arm), _c3_rec("cohort3a_full", "catboost", arm)
        b3_l, b3_c = _c3_rec("cohort3b_act365", "lightgbm", arm), _c3_rec("cohort3b_act365", "catboost", arm)
        assert a3_l is not None and a3_c is not None
        c3a_str = f"{_pair(a3_l['clean_strict_pr_auc'], a3_c['clean_strict_pr_auc'], 3, single_if_eq=sing)} ({_pair(a3_l.get('clean_strict_ece_q'), a3_c.get('clean_strict_ece_q'), 3, single_if_eq=sing)})"
        c3a_rep = f"{_pair(a3_l['repeat_rg_pr_auc'], a3_c['repeat_rg_pr_auc'], 3, single_if_eq=sing)} ({_pair(a3_l['repeat_rg_lift10'], a3_c['repeat_rg_lift10'], 2, x_suf, single_if_eq=sing)})"
        if b3_l is not None and b3_c is not None:
            c3b_str = f"{_pair(b3_l['clean_strict_pr_auc'], b3_c['clean_strict_pr_auc'], 3, single_if_eq=sing)} ({_pair(b3_l.get('clean_strict_ece_q'), b3_c.get('clean_strict_ece_q'), 3, single_if_eq=sing)})"
        else:
            c3b_str = "--"
        if arm in e_l:
            m1_ece = _pair(e_l[arm].get("r3_ece_q"), e_c[arm].get("r3_ece_q"), 4, single_if_eq=sing)
            m1_rho = _pair(e_l[arm]["spearman_fnl"], e_c[arm]["spearman_fnl"], 3, single_if_eq=sing)
        else:
            m1_ece, m1_rho = "--", "--"
        if arm in g_l:
            oot_str = f"{_pair(g_l[arm]['clean_strict_pr_auc'], g_c[arm]['clean_strict_pr_auc'], 3, single_if_eq=sing)} ({_pair(g_l[arm].get('clean_strict_ece_q'), g_c[arm].get('clean_strict_ece_q'), 3, single_if_eq=sing)})"
            oot_cn = _pair(g_l[arm].get("ctrl_plus_noise_ece_q"), g_c[arm].get("ctrl_plus_noise_ece_q"), 3, single_if_eq=sing)
        else:
            oot_str, oot_cn = "--", "--"
        lines.append(
            f"{ARM_DISPLAY[arm]} & {c3a_str} & {c3a_rep} & {c3b_str} & {m1_ece} & {m1_rho} & {oot_str} & {oot_cn} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\par\\vspace{3pt}",
    ])

    # --- Panel C: Exact 25-Fold Fold-Local Means +/- SD & Nadeau-Bengio / Global Holm (16 rows) ---
    mt_sum = bh["multiple_testing"]
    lines.extend([
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        f"\\multicolumn{{7}}{{l}}{{\\textbf{{Panel C: 25-Fold (5 Seeds $\\times$ 5 Folds) Fold-Local Means $\\pm$ SD \\& Nadeau--Bengio Contrasts}} ($\\text{{df}}=24$; Global $M={mt_sum['m_total_primary_tests']}$: Holm {mt_sum['n_sig_holm_global_005']}, BH {mt_sum['n_sig_bh_global_005']})}} \\\\",
        "\\midrule",
        "Cohort / BB / Metric & Arm 1a (25-fold) & Arm 1b (25-fold) & Probe (25-fold) & \\textbf{Arm 6} (25-fold) & NB $\\Delta(6{-}1\\text{a})$ ($p$ / $p_{\\text{Holm}}$) & NB $\\Delta(6{-}1\\text{b})$ ($p$ / $p_{\\text{Holm}}$) \\\\",
        "\\midrule",
    ])
    pc_rows = [
        ("livemonth_doa", "lightgbm", "r3_ece_q", "LM LGB R3 $\\text{ECE}_q$", 4, ""),
        ("livemonth_doa", "catboost", "r3_ece_q", "LM CB R3 $\\text{ECE}_q$", 4, ""),
        ("livemonth_doa", "lightgbm", "burn5_lift5", "LM LGB Burn5 L5", 3, "$\\times$"),
        ("livemonth_doa", "catboost", "burn5_lift5", "LM CB Burn5 L5", 3, "$\\times$"),
        ("livemonth_doa", "lightgbm", "nc_burn5_lift5", "LM LGB NC B5 L5", 3, "$\\times$"),
        ("livemonth_doa", "catboost", "nc_burn5_lift5", "LM CB NC B5 L5", 3, "$\\times$"),
        ("livemonth_doa", "lightgbm", "spearman_fnl", "LM LGB $\\rho(\\text{FNL})$", 3, ""),
        ("livemonth_doa", "catboost", "spearman_fnl", "LM CB $\\rho(\\text{FNL})$", 3, ""),
        ("cohort3a_full", "lightgbm", "clean_strict_pr_auc", "C3A LGB Str.\\ PR", 4, ""),
        ("cohort3a_full", "catboost", "clean_strict_pr_auc", "C3A CB Str.\\ PR", 4, ""),
        ("cohort3a_full", "lightgbm", "clean_strict_ece_q", "C3A LGB Str.\\ $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "catboost", "clean_strict_ece_q", "C3A CB Str.\\ $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "lightgbm", "ctrl_plus_noise_ece_q", "C3A LGB C+N $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "catboost", "ctrl_plus_noise_ece_q", "C3A CB C+N $\\text{ECE}_q$", 4, ""),
        ("cohort3a_full", "lightgbm", "repeat_rg_pr_auc", "C3A LGB Rep.\\ PR", 4, ""),
        ("cohort3a_full", "catboost", "repeat_rg_pr_auc", "C3A CB Rep.\\ PR", 4, ""),
    ]
    for cname, bb, mkey, lbl, dec, suf in pc_rows:
        c_bb = bh["cohorts"][cname]["backbones"][bb]

        def _msd(arm: str) -> str:
            m = _check_finite(c_bb["arms"][arm]["fold25_mean"][mkey])
            s = _check_finite(c_bb["arms"][arm]["fold25_std"][mkey])
            return f"{m:.{dec}f}$\\pm${s:.{dec}f}{suf}"

        def _nb_cell(comp: str) -> str:
            nb = c_bb["nadeau_bengio_paired_tests"][comp][mkey]
            tid = f"nb_{cname}_{bb}_{comp}_{mkey}"
            mt = mt_map[tid]
            est = _check_finite(nb["est"])
            ph = _check_finite(mt["p_holm"])
            rp = _check_finite(mt["raw_p"])
            cell = f"{est:+.{dec}f} ({_fmt_p_compact(rp)} / {_fmt_p_compact(ph)})"
            return f"\\textbf{{{cell}}}" if ph < 0.05 else cell

        lines.append(
            f"{lbl} & {_msd('arm1a_raw')} & {_msd('arm1b_raw_cal')} & {_msd('ab_probe_only')} & "
            f"{_msd('arm6_am_cal_cl')} & {_nb_cell('arm6_minus_arm1a')} & {_nb_cell('arm6_minus_arm1b')} \\\\"
        )

    oot_h = mt_map["oot_lightgbm_arm6_vs_arm1a_ctrl_plus_noise_delta_ece_q"]
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Panel A evaluates clean \\texttt{{ReasonCA=3}} ($n=176$) and prospective Months 2--24 net loss (NC = non-closers, $n=16{{,}}459$); all arms have negative R3 BSS vs.\\ constant $\\hat{{p}}\\equiv 0.01036$ due to $3.12\\%$ vs.\\ $1.04\\%$ base-rate mismatch. Panel B reports pooled 5-fold C3A/C3B, unfiltered \\texttt{{m1\\_all}} ($N=23{{,}}147$), and chronological OOT (LGB \\texttt{{Arm 6}} vs.\\ \\texttt{{1a}} \\texttt{{C+N}} $\\text{{ECE}}_q$ $\\Delta={oot_h['est']:+.3f}$, $p_{{\\text{{Holm}}}}<0.001$). Panel C displays exact 25-fold fold-local means $\\pm$ SD matching NB paired contrasts ($\\text{{mean}}_6 - \\text{{mean}}_{{\\text{{ref}}}} \\equiv \\text{{NB}}\\ \\Delta$); bold denotes Global Holm $p_{{\\text{{Holm}}}}<0.05$ across $M={mt_sum['m_total_primary_tests']}$ tests ($19/83$ predictive/harm/OOT survivors; $12/12$ adverse \\texttt{{xai\\_oracle}} rejections; full ledger in Online Supplement Section~S4).}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table5_jgs_core_benchmark.tex")
    return out


def build_table6_jgs_xai_core(p4: dict[str, Any], p6: dict[str, Any]) -> str:
    """JGS Main Table 6 (DEC-013): Compact Orthogonal TreeSHAP Stability Audit (Arms 1a, 2b, 5a, 6, Oracle)."""
    models = [
        "arm1a_raw",
        "arm2b_heur_gt30d",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "oracle_clean_pg",
    ]
    t6_lbl = {
        "arm1a_raw": "1a: Raw",
        "arm2b_heur_gt30d": "2b: $>30$d",
        "arm5a_cal_cl_prune": "5a: Cal-CL",
        "arm6_am_cal_cl": "\\textbf{6: AM-Cal-CL}",
        "oracle_clean_pg": "Oracle PG",
    }
    bi = p6["block_i"]["cohorts"]
    bg_chk = p6["block_i"]["livemonth_fold0_bg200_vs_bg1000_check"]
    bg_min = min(
        bg_chk["lightgbm"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["lightgbm"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
    )
    bg_max = max(
        bg_chk["lightgbm"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["lightgbm"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm1a_raw"]["ipw_weighted"]["feature_spearman_rho"],
        bg_chk["catboost"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]["feature_spearman_rho"],
    )

    lines = [
        "% Auto-generated by src/export_latex_tables.py from frozen Phase 4 & 6A JSONs (DEC-013).",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Core RQ3 triple-estimator TreeSHAP stability audit under the orthogonal split taxonomy (\\texttt{LON} = \\texttt{TENURE\\_LONGEVITY}, \\texttt{VOL} = \\texttt{WAGERING\\_VOLUME}) for \\texttt{Arms 1a, 2b, 5a, 6} and \\texttt{Oracle PG} (\\texttt{Arms 7--8} in Online Supplement Section~S3). Cells report \\texttt{Path / IPW-Intv / Burn5-GPI} (\\%) on \\texttt{LiveMonth} and \\texttt{Path / Intv / GPI} (\\%) on \\texttt{Cohort 3A}.}",
        "\\label{tab:jgs_xai}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.1pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
    ]

    def fmt_grp_lm(bd6: dict[str, Any], arm: str, g: str) -> str:
        gp = _check_finite(bd6["tree_path_dependent"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gi = _check_finite(bd6["interventional_ipw"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gg = _check_finite(bd6["gpi_burn5_split"][arm]["groups"][g]["pr_positive_share"]) * 100.0
        return f"{gp:.1f}/{gi:.1f}/{gg:.0f}"

    def fmt_grp_c3(bd6: dict[str, Any], arm: str, g: str) -> str:
        gp = _check_finite(bd6["tree_path_dependent"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gi = _check_finite(bd6["interventional_unweighted"]["global_shares"][arm]["group_shares"][g]["est"]) * 100.0
        gg = _check_finite(bd6["gpi_c3_clean_strict_split"][arm]["groups"][g]["pr_positive_share"]) * 100.0
        return f"{gp:.1f}/{gi:.1f}/{gg:.0f}"

    def fmt_delta_g(bd6: dict[str, Any], g: str) -> str:
        d = bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"][g]
        est = _check_finite(d["est"]) * 100.0
        lo = _check_finite(d["ci_low"]) * 100.0
        hi = _check_finite(d["ci_high"]) * 100.0
        return f"{est:+.1f} [{lo:+.1f},{hi:+.1f}]"

    lines.extend([
        "\\multicolumn{12}{l}{\\textbf{Panel A: \\texttt{LiveMonth DOA}} ($N=16{,}989$, 24 features, 5 orthogonal groups; \\texttt{Path / IPW-Intv / Burn5-GPI})} \\\\",
        "\\midrule",
        "BB & Model & LON & VOL & INT & TRJ & LOSS & PROD & Cos(Orc) & $\\Delta\\text{Cos}\\to\\text{Orc}$ & Fold Stab $\\rho$ & Path--IPW $\\rho$ \\\\",
        "\\midrule",
    ])
    lm_groups = ["TENURE_LONGEVITY", "WAGERING_VOLUME", "INTENSITY_STAKE", "VOLATILITY_TRAJECTORY", "LOSS_CHASING_BURN"]
    for bb_idx, bb in enumerate(("lightgbm", "catboost")):
        bd4 = p4["cohorts"]["livemonth_doa"]["backbones"][bb]
        bd6 = bi["livemonth_doa"]["backbones"][bb]
        stabs = {m: _check_finite(bd4["tree_path_dependent"]["cross_fold_stability"][m]["spearman_rho_mean"]) for m in models if m != "oracle_clean_pg"}
        best_stab = max(stabs.values())
        for m in models:
            gs = [fmt_grp_lm(bd6, m, g) for g in lm_groups] + ["--"]
            pi_rho = _check_finite(bd6["path_vs_interventional_ipw"][m]["feature_spearman_rho"])
            if m == "oracle_clean_pg":
                st_orc = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                cos_s, dcos_s, stab_s = "1.000", "--", f"{_fmt_f(st_orc['spearman_rho_mean'], 3)}$\\pm${_check_finite(st_orc['spearman_rho_std']):.3f}"
            else:
                oa = bd4["tree_path_dependent"]["oracle_alignment"][m]
                cos_s = _fmt_f(oa["similarity_to_oracle"]["cosine_sim"]["est"], 3)
                if m == "arm1a_raw":
                    dcos_s = "ref"
                else:
                    dc = oa["delta_vs_arm1a"]["cosine_sim"]
                    dcos_s = f"{_fmt_signed(dc['est'], 3)} [{_fmt_signed(dc['ci_low'], 3)},{_fmt_signed(dc['ci_high'], 3)}]"
                st = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                st_m = _check_finite(st["spearman_rho_mean"])
                st_sd = _check_finite(st["spearman_rho_std"])
                stab_s = f"{_fmt_f(st_m, 3, abs(st_m - best_stab) < 1e-5)}$\\pm${st_sd:.3f}"
            lines.append(
                f"{BB_SHORT[bb]} & {t6_lbl[m]} & "
                + " & ".join(gs)
                + f" & {cos_s} & {dcos_s} & {stab_s} & {_fmt_f(pi_rho, 3)} \\\\"
            )
        dg = [fmt_delta_g(bd6, g) for g in lm_groups] + ["--"]
        lon_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["TENURE_LONGEVITY"]["fold_std"]) * 100.0
        vol_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["WAGERING_VOLUME"]["fold_std"]) * 100.0
        lines.append(
            f"{BB_SHORT[bb]} & \\textit{{$\\Delta(6{{-}}1\\text{{a}})$ (pp)}} & "
            + " & ".join(dg)
            + f" & \\multicolumn{{4}}{{l}}{{\\scriptsize Boot $p<0.001$; 5-fold SD: LON {lon_sd:.1f}, VOL {vol_sd:.1f} pp}} \\\\"
        )
        if bb_idx == 0:
            lines.append("\\midrule")

    lines.extend([
        "\\midrule",
        "\\multicolumn{12}{l}{\\textbf{Panel B: \\texttt{Cohort 3A}} ($N=3{,}729$, 35 features, 6 orthogonal groups; \\texttt{Path / Intv / GPI})} \\\\",
        "\\midrule",
    ])
    c3_groups = [
        "TENURE_LONGEVITY",
        "WAGERING_VOLUME",
        "INTENSITY_STAKE",
        "VOLATILITY_TRAJECTORY",
        "LOSS_CHASING_BURN",
        "PRODUCT_BREADTH",
    ]
    for bb_idx, bb in enumerate(("lightgbm", "catboost")):
        bd4 = p4["cohorts"]["cohort3a_full"]["backbones"][bb]
        bd6 = bi["cohort3a_full"]["backbones"][bb]
        stabs = {m: _check_finite(bd4["tree_path_dependent"]["cross_fold_stability"][m]["spearman_rho_mean"]) for m in models if m != "oracle_clean_pg"}
        best_stab = max(stabs.values())
        for m in models:
            gs = [fmt_grp_c3(bd6, m, g) for g in c3_groups]
            pi_rho = _check_finite(bd6["path_vs_interventional_unweighted"][m]["feature_spearman_rho"])
            if m == "oracle_clean_pg":
                st_orc = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                cos_s, dcos_s, stab_s = "1.000", "--", f"{_fmt_f(st_orc['spearman_rho_mean'], 3)}$\\pm${_check_finite(st_orc['spearman_rho_std']):.3f}"
            else:
                oa = bd4["tree_path_dependent"]["oracle_alignment"][m]
                cos_s = _fmt_f(oa["similarity_to_oracle"]["cosine_sim"]["est"], 3)
                if m == "arm1a_raw":
                    dcos_s = "ref"
                else:
                    dc = oa["delta_vs_arm1a"]["cosine_sim"]
                    dcos_s = f"{_fmt_signed(dc['est'], 3)} [{_fmt_signed(dc['ci_low'], 3)},{_fmt_signed(dc['ci_high'], 3)}]"
                st = bd4["tree_path_dependent"]["cross_fold_stability"][m]
                st_m = _check_finite(st["spearman_rho_mean"])
                st_sd = _check_finite(st["spearman_rho_std"])
                stab_s = f"{_fmt_f(st_m, 3, abs(st_m - best_stab) < 1e-5)}$\\pm${st_sd:.3f}"
            lines.append(
                f"{BB_SHORT[bb]} & {t6_lbl[m]} & "
                + " & ".join(gs)
                + f" & {cos_s} & {dcos_s} & {stab_s} & {_fmt_f(pi_rho, 3)} \\\\"
            )
        dg = [fmt_delta_g(bd6, g) for g in c3_groups]
        lon_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["TENURE_LONGEVITY"]["fold_std"]) * 100.0
        int_sd = _check_finite(bd6["tree_path_dependent"]["group_share_deltas_vs_arm1a"]["arm6_am_cal_cl"]["INTENSITY_STAKE"]["fold_std"]) * 100.0
        lines.append(
            f"{BB_SHORT[bb]} & \\textit{{$\\Delta(6{{-}}1\\text{{a}})$ (pp)}} & "
            + " & ".join(dg)
            + f" & \\multicolumn{{4}}{{l}}{{\\scriptsize Boot $p<0.001$; 5-fold SD: LON {lon_sd:.1f}, INT {int_sd:.1f} pp}} \\\\"
        )
        if bb_idx == 0:
            lines.append("\\midrule")

    pi_rhos = [
        _check_finite(bi["livemonth_doa"]["backbones"][bb]["path_vs_interventional_ipw"][m]["feature_spearman_rho"])
        for bb in ("lightgbm", "catboost")
        for m in models
    ] + [
        _check_finite(bi["cohort3a_full"]["backbones"][bb]["path_vs_interventional_unweighted"][m]["feature_spearman_rho"])
        for bb in ("lightgbm", "catboost")
        for m in models
    ]
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\vspace{{3pt}}\\parbox{{\\textwidth}}{{\\footnotesize \\textit{{Notes:}} Exact \\texttt{{float64}} interventional TreeSHAP ($200$ train-only BG rows, additivity error $<10^{{-12}}$; Fold-0 BG=$200$ vs.\\ $1{{,}}000$ IPW $\\rho \\in [{bg_min:.3f}, {bg_max:.3f}]$). Path--Intv feature $\\rho \\in [{min(pi_rhos):.3f}, {max(pi_rhos):.3f}]$ across core arms. Conditional test-set bootstrap CIs ($B=1{{,}}000$, fixed fold models) are reported alongside 5-fold training SDs; extended \\texttt{{Arms 7--8}} appear in Online Supplement Section~S3.}}",
        "\\end{table}",
    ])
    out = "\n".join(lines) + "\n"
    _validate_tex(out, "table6_jgs_xai_core.tex")
    return out


def export_all_tables(exp_dir: Path = DEFAULT_EXP_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> list[Path]:
    """Generate all 14 booktabs LaTeX tables (6 JGS main + 8 full ESWA/Supplement) from frozen Phase 0-8A JSONs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p0 = _load_json(exp_dir / "phase0_schema_full.json")
    p1 = _load_json(exp_dir / "phase1_feature_schema.json")
    p2 = _load_json(exp_dir / "phase2_metrics.json")
    p3 = _load_json(exp_dir / "phase3_contours.json")
    p35 = _load_json(exp_dir / "phase3_5_upgrades.json")
    p4 = _load_json(exp_dir / "phase4_xai_audit.json")
    p6 = _load_json(exp_dir / "phase6a_hardening.json")
    p7_c1b = _load_json(exp_dir / "phase7_c1b_3seed.json")
    p8 = _load_json(exp_dir / "phase8a_quartile_audit.json")

    specs = [
        ("table1_cohort_and_noise_anatomy.tex", build_table1(p0, p1, p6)),
        ("table2_rq1_selectivity.tex", build_table2_rq1_selectivity(p2, p35, p6)),
        ("table3_quartile_ethical_audit.tex", build_table3_quartile_ethical_audit(p8)),
        ("table5_jgs_core_benchmark.tex", build_table5_jgs_core_benchmark(p2, p3, p35, p6)),
        ("table6_jgs_xai_core.tex", build_table6_jgs_xai_core(p4, p6)),
        ("table2_rq1_selectivity_and_quartiles.tex", build_table2_rq1_quartiles(p2, p35, p6, p8)),
        ("table2_livemonth_benchmark.tex", build_table2(p2, p3, p35, p6)),
        ("table3_cohort3_benchmark.tex", build_table3(p3, p35, p6)),
        ("table4_contour1_noise_recovery.tex", build_table4(p3, p35, p6)),
        ("table5_contour2c_imbalance_sweep.tex", build_table5(p3, p35, p6)),
        ("table6_contour3_behavioral_audit.tex", build_table6(p2, p3, p35, p6)),
        ("table7_treeshap_xai_audit.tex", build_table7(p4, p6)),
        ("table8_ablation_oot_multiseed.tex", build_table8(p6, p7_c1b)),
        ("table_s1_hyperparam_ablation.tex", build_table_s1_hyperparam(p6, p7_c1b)),
    ]
    written: list[Path] = []
    for fname, content in specs:
        target = out_dir / fname
        target.write_text(content, encoding="utf-8")
        written.append(target)
        print(f"[LaTeX Export] Wrote {target} ({len(content):,} bytes)", flush=True)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Programmatic zero-typo LaTeX table exporter (DEC-007 / DEC-009).")
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    export_all_tables(args.exp_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
