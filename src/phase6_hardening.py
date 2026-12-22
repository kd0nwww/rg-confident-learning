"""Phase 6A Forensic Hardening Suite (Blocks A-I, DEC-008).

Executes all 9 quantitative hardening and forensic audit blocks deterministically
without modifying any frozen Phase 1-4 JSON/Parquet artifacts or manuscript/main.tex:
  - Block A: Forensic Code-vs-Manuscript Audit (Arm 3a, Arm 1b, 2,066 matching,
             Fig 1A2 vs p.15, LiveMonth BSS, Global vs Positive-Class ESS, missing table cells).
  - Block B: Selectivity Bootstrap 95% CIs (>=2/4 vs >=3/4) & Acute Repeat-RG exact Fisher p.
  - Block C: Exposure-Normalized LiveMonth R3 Harm Analysis (total_span_days, future_active_days,
             future_net_loss_per_day, future_net_loss_per_open_month; >=2/4 vs >=3/4).
  - Block D: Arm 6 Component Ablation Suite (7 ablation variants across LiveMonth DOA,
             Cohort 3A, Contour 1A [FP20/35/FP35FN20], Contour 1B [5% FP35/FN0 seed 42]).
  - Block E: LiveMonth m1_all (N=23,147, zero future-conditioned filtering) Sensitivity Benchmark.
  - Block F: Cohort 3 Clean Scoring with NON_PG_NOISE as Clean-Negative + 418 active365 audit
             + recent30_vs_prior_turnover_ratio NaN-rate audit.
  - Block G: Strict Out-Of-Time (OOT) Validation on Cohort 3A (t_cut <= 2009-05-15 vs > 2009-05-15).
  - Block H: 5-Seed Repeated-CV Sensitivity Audit ({42,101,202,303,404} x 5 folds) +
             Nadeau-Bengio corrected paired t-tests + Holm-Bonferroni & BH-FDR adjustments.
  - Block I: XAI Taxonomy Split (TENURE_LONGEVITY vs WAGERING_VOLUME), IPW LiveMonth
             Interventional TreeSHAP, 200-vs-1,000 BG Check, and 20-Repeat Burn5 GPI.

Outputs:
  - experiments/phase6a_hardening.json (zero NaNs)
  - reports/phase6a_hardening_audit.md (strictly <= 200 lines)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (  # noqa: E402
    assign_cohort3_sublabel,
    assign_stratified_folds,
    open_duckdb,
    pair_controls_to_cases,
    sql_str,
)
from src.models.cleanlab_cal import (  # noqa: E402
    RHO_MAX_DEFAULT,
    RHO_MIN_DEFAULT,
    compute_class_balanced_reweights,
    select_cl_prune_mask,
)
from src.models.gbdt import (  # noqa: E402
    VALID_BACKBONES,
    ProbabilityCalibrator,
    compute_binary_metrics,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
    fit_predict_proba,
)
from src.models.heuristics import apply_tenure_heuristic_filter  # noqa: E402
from src.models.pu_learning import compute_elkan_noto_weights, fit_predict_elkan_noto  # noqa: E402
from src.models.upgrades import (  # noqa: E402
    GCE_Q_DEFAULT,
    compute_shallow_probe_oof_cal,
    fit_predict_arm6_am_cal_cl,
    fit_predict_arm7_cl_pu_hybrid,
    fit_predict_arm8_prior_gce,
    select_onesided_fp_prune_mask,
)
from src.run_phase2 import (  # noqa: E402
    ARM_NAMES as PHASE2_ARM_NAMES,
    COHORT_NAMES,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SCHEMA_PATH,
    load_and_verify_cohorts,
    verify_split_hash,
)
from src.validation import (  # noqa: E402
    CONTOUR1A_GRID,
    CONTOUR1B_GRID,
    CONTOUR1B_SEEDS,
    _subsample_stratified_indices,
    cliffs_delta_and_mwu,
    compute_fold_burn_targets,
    compute_lift_at_q,
    inject_rg_noise,
    paired_stratified_bootstrap,
)
from src.xai_audit import (  # noqa: E402
    COHORT_MODELS,
    GPI_REPEATS,
    INTERV_BG_SIZE,
    N_BOOT,
    PRIMARY_MODELS,
    _l1_normalize,
    _safe_cosine,
    _safe_spearman,
    _summarize_boot,
    aggregate_gpi_across_folds,
    compute_gpi_fold,
    compute_interventional_shap,
    compute_local_subpop_audit,
    compute_path_dependent_shap,
    fit_fold_models,
    sample_stratified_background,
    select_interventional_eval_indices,
)

SEED = 42
REPEATED_CV_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
OOT_CUTOFF = date(2009, 5, 15)

EXP_DIR = REPO_ROOT / "experiments"
RAW_PARQUET_BWIN = DEFAULT_PROCESSED_DIR / "raw_parquet" / "bwin"
DEFAULT_JSON_OUT = EXP_DIR / "phase6a_hardening.json"
DEFAULT_REPORT_OUT = REPO_ROOT / "reports" / "phase6a_hardening_audit.md"

ALL_13_LM_ARMS: tuple[str, ...] = (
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
)
ALL_14_C3_ARMS: tuple[str, ...] = (
    "arm1a_raw",
    "arm1b_raw_cal",
    "arm2a_heur_gt7d",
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
)

# Pre-specified orthogonal split XAI taxonomy (DEC-008 / R5)
LIVEMONTH_SPLIT_GROUPS: dict[str, list[str]] = {
    "TENURE_LONGEVITY": [
        "m1_active_days",
        "m1_span_days",
        "m1_active_density",
    ],
    "WAGERING_VOLUME": [
        "m1_total_bets_log1p",
        "m1_total_stake_log1p",
    ],
    "INTENSITY_STAKE": [
        "m1_bets_per_active_day",
        "m1_stake_per_active_day_log1p",
        "m1_avg_stake_per_bet_log1p",
        "m1_max_daily_stake_log1p",
        "m1_max_daily_bets",
    ],
    "VOLATILITY_TRAJECTORY": [
        "m1_sd_daily_stake_log1p",
        "m1_cv_daily_stake",
        "m1_sd_log_daily_stake",
        "m1_spike_ratio_stake",
        "m1_sd_daily_bets",
        "m1_stake_slope",
        "m1_late_vs_early_stake_ratio",
    ],
    "LOSS_CHASING_BURN": [
        "m1_net_loss_signed_log",
        "m1_loss_ratio",
        "m1_loss_day_share",
        "m1_post_loss_stake_delta",
        "m1_loss_chase_asymmetry",
        "m1_max_consec_active_days",
        "m1_max_consec_loss_days",
    ],
}

COHORT3_SPLIT_GROUPS: dict[str, list[str]] = {
    "TENURE_LONGEVITY": [
        "active_days_all",
        "active_days_monetary",
        "active_span_days",
        "active_density",
        "days_dep1_to_first_act",
    ],
    "WAGERING_VOLUME": [
        "total_bets_log1p",
        "total_turnover_log1p",
    ],
    "INTENSITY_STAKE": [
        "bets_per_active_day",
        "turnover_per_mon_day_log1p",
        "avg_stake_per_bet_log1p",
        "max_daily_turnover_log1p",
        "max_daily_bets",
    ],
    "VOLATILITY_TRAJECTORY": [
        "sd_daily_turnover_log1p",
        "cv_daily_turnover",
        "sd_log_daily_turnover",
        "spike_ratio_turnover",
        "sd_daily_bets",
        "turnover_slope_last30act",
        "late_vs_early_turnover_ratio",
        "recent30_vs_prior_turnover_ratio",
    ],
    "LOSS_CHASING_BURN": [
        "total_hold_signed_log",
        "hold_per_mon_day_signed_log",
        "loss_ratio",
        "loss_day_share",
        "post_loss_turnover_delta",
        "loss_chase_asymmetry",
        "max_consec_active_days",
        "max_consec_loss_days",
    ],
    "PRODUCT_BREADTH": [
        "n_distinct_products_all",
        "n_distinct_products_inhouse",
        "third_party_day_share",
        "product_turnover_entropy",
        "live_action_turnover_share",
        "casino_turnover_share",
        "fixed_odds_turnover_share",
    ],
}

# Official Cohort 3 SPSS codebook value labels (verified via pyreadstat on Raw Datset III)
EVENT_TYPE_CODEBOOK: dict[int, str] = {
    1: "3rd_person_contact",
    2: "account_closure_reopening",
    3: "cancel_outpayment",
    4: "manual_limit_change",
    5: "vip_limit_change",
    6: "fair_play_heavy_complainer",
    7: "inpayment_block_request",
    8: "minor_case",
    9: "partial_block",
    10: "problem_reported",
    11: "request_higher_limit",
    12: "two_events_same_day",
    13: "not_reported_by_bwin",
}

INTERVENTION_CODEBOOK: dict[int, str] = {
    1: "additional_rg_advice",
    2: "reopened_after_closure_or_se_elapsed",
    3: "request_technically_not_possible",
    4: "blocked_for_investigation",
    5: "vip_deposit_limit_changed",
    6: "partial_block_incomplete",
    7: "third_party_advised_account_open",
    8: "partially_blocked_as_wished",
    9: "inpayment_not_blocked",
    10: "inpayment_method_blocked",
    11: "higher_limit_denied",
    12: "higher_limit_accepted",
    13: "personal_deposit_limit_changed",
    14: "imposed_account_block_by_bwin",
    15: "betting_limit_changed",
    16: "account_remains_closed",
    17: "blocked_and_reimbursement_given",
    18: "partial_block_not_possible",
}


# ---------------------------------------------------------------------------
# Shared Helpers (Zero NaNs, Leakage-Free Probes, Calibration, Statistics)
# ---------------------------------------------------------------------------


def _safe_spearman_val(x: np.ndarray, y: np.ndarray) -> float:
    val = float(spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(val) else val


def _brier_skill_score(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))
    p_bar = float(np.mean(y))
    brier_const = p_bar * (1.0 - p_bar)
    bss = 1.0 - (brier / brier_const) if brier_const > 1e-12 else 0.0
    return {
        "brier": round(brier, 6),
        "brier_const": round(brier_const, 6),
        "bss": round(bss, 6),
        "prevalence": round(p_bar, 6),
    }


def _load_merged_oos_preds(processed_dir: Path = DEFAULT_PROCESSED_DIR) -> pl.DataFrame:
    p2 = pl.read_parquet(processed_dir / "phase2_oos_preds.parquet")
    p5c = pl.read_parquet(processed_dir / "phase3_arm5c_oos_preds.parquet")
    p35 = pl.read_parquet(processed_dir / "phase3_5_upgrades_oos_preds.parquet").select(
        [
            "cohort",
            "UserID",
            "lgbm_arm6_am_cal_cl",
            "lgbm_arm7_cl_pu_hybrid",
            "lgbm_arm8_prior_gce",
            "catboost_arm6_am_cal_cl",
            "catboost_arm7_cl_pu_hybrid",
            "catboost_arm8_prior_gce",
        ]
    )
    return p2.join(p5c, on=["cohort", "UserID"], how="inner").join(p35, on=["cohort", "UserID"], how="inner")


def fit_predict_probe_variant(
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    seed: int = SEED,
    c_reg: float = 0.5,
    add_missing_indicator: bool = False,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Fit inner-OOF Platt-calibrated L2-LR probe P_AM and return (psx_probe_cal, p_test_cal, inner_splits).

    Strictly inside D_train^(k): test predictions apply full-train Platt calibrator fit on inner OOF probs.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)
    n = len(y_tr)
    min_class = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    eff_splits = min(n_splits, max(min_class, 2))

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed + outer_fold)
    inner_splits = list(skf.split(X_tr, y_tr))

    def _make_pipe() -> Pipeline:
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=add_missing_indicator,
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=float(c_reg), max_iter=500, random_state=seed)),
            ]
        )

    p_probe = np.empty(n, dtype=np.float64)
    for tr_idx, va_idx in inner_splits:
        pipe = _make_pipe()
        pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
        p_probe[va_idx] = np.clip(pipe.predict_proba(X_tr[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)

    p_probe_cal = np.empty(n, dtype=np.float64)
    for tr_idx, va_idx in inner_splits:
        cal = ProbabilityCalibrator("platt").fit(p_probe[tr_idx], y_tr[tr_idx])
        p_probe_cal[va_idx] = cal.predict(p_probe[va_idx])
    p_probe_cal = np.clip(p_probe_cal, 1e-6, 1.0 - 1e-6)
    psx_probe_cal = np.column_stack([1.0 - p_probe_cal, p_probe_cal])

    # Standalone probe test prediction with full-train inner-OOF Platt calibration
    full_pipe = _make_pipe()
    full_pipe.fit(X_tr, y_tr)
    p_te_raw = np.clip(full_pipe.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    full_cal = ProbabilityCalibrator("platt").fit(p_probe, y_tr)
    p_te_cal = full_cal.predict(p_te_raw)
    return psx_probe_cal, p_te_cal, inner_splits


def fit_predict_arm6_variant(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    seed: int = SEED,
    c_reg: float = 0.5,
    add_missing_indicator: bool = False,
    apply_post_platt: bool = True,
    psx_override: np.ndarray | None = None,
    rho_min: float = RHO_MIN_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run parameterized Arm 6 variant strictly inside D_train^(k)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)

    if psx_override is not None:
        psx_use = psx_override
    else:
        psx_use, _, _ = fit_predict_probe_variant(
            X_train=X_tr,
            y_noisy=y_tr,
            X_test=X_te,
            outer_fold=outer_fold,
            seed=seed,
            c_reg=c_reg,
            add_missing_indicator=add_missing_indicator,
        )

    keep_mask, prune_diag = select_onesided_fp_prune_mask(
        y_noisy=y_tr,
        psx=psx_use,
        rho_min=rho_min,
    )
    X_clean = X_tr[keep_mask]
    y_clean_sub = y_tr[keep_mask]

    p_test_raw = fit_predict_proba(
        backbone=backbone,
        X_train=X_clean,
        y_train=y_clean_sub,
        X_test=X_te,
        seed=seed,
    )

    if apply_post_platt:
        n_pos_c = int(np.sum(y_clean_sub == 1))
        n_neg_c = int(np.sum(y_clean_sub == 0))
        n_splits_clean = min(5, n_pos_c, n_neg_c)
        if n_splits_clean >= 2:
            psx_clean_oof, _ = compute_inner_oof_probs(
                backbone=backbone,
                X_train=X_clean,
                y_noisy=y_clean_sub,
                outer_fold=outer_fold,
                seed=seed,
                n_splits=n_splits_clean,
            )
            cal_clean = ProbabilityCalibrator("platt").fit(psx_clean_oof[:, 1], y_clean_sub)
            p_test = cal_clean.predict(p_test_raw)
            calibrated = True
        else:
            p_test = np.clip(p_test_raw, 1e-6, 1.0 - 1e-6)
            calibrated = False
    else:
        p_test = np.clip(p_test_raw, 1e-6, 1.0 - 1e-6)
        calibrated = False

    return p_test, keep_mask, {**prune_diag, "post_platt_applied": calibrated}


def _compute_rq1_contour1_metrics(
    keep_mask: np.ndarray,
    y_true_tr: np.ndarray,
    y_tilde_tr: np.ndarray,
    is_fp_tr: np.ndarray,
    span_tr: np.ndarray,
) -> dict[str, float]:
    """Compute exact FP-Recall, FP-Precision (pos & all), Clean-PG Retention, and Acute <=30d Retention."""
    pruned = ~keep_mask
    clean_rem = (y_true_tr == 1) & (y_tilde_tr == 1)
    acute_m = clean_rem & (span_tr <= 30.0)
    pos_pruned = pruned & (y_tilde_tr == 1)

    tp_fp = int(np.sum(pruned & is_fp_tr))
    n_fp = int(np.sum(is_fp_tr))
    n_pos_pruned = int(np.sum(pos_pruned))
    n_all_pruned = int(np.sum(pruned))

    fp_rec = float(tp_fp / n_fp) if n_fp > 0 else 0.0
    fp_prec_pos = float(tp_fp / n_pos_pruned) if n_pos_pruned > 0 else 0.0
    fp_prec_all = float(tp_fp / n_all_pruned) if n_all_pruned > 0 else 0.0
    clean_ret = float(np.mean(keep_mask[clean_rem])) if np.any(clean_rem) else 1.0
    acute_ret = float(np.mean(keep_mask[acute_m])) if np.any(acute_m) else 1.0
    return {
        "fp_prune_recall": fp_rec,
        "fp_precision_among_pos_pruned": fp_prec_pos,
        "fp_precision_all_pruned": fp_prec_all,
        "clean_pg_retention": clean_ret,
        "acute_le30d_pg_retention": acute_ret,
    }


def _eval_livemonth_vector(
    p: np.ndarray,
    y_clean: np.ndarray,
    y_noisy: np.ndarray,
    fnl: np.ndarray,
    fnl_pd: np.ndarray,
    burn5_all: np.ndarray,
    burn5_nc: np.ndarray,
    unsupervised: bool = False,
) -> dict[str, Any]:
    nc_mask = y_noisy == 0
    out: dict[str, Any] = {
        "r3_pr_auc": round(float(average_precision_score(y_clean, p)), 6),
        "r3_auroc": round(float(roc_auc_score(y_clean, p)), 6),
        "r3_lift5": round(compute_lift_at_q(y_clean, p, 0.05), 4),
        "burn5_pr_auc": round(float(average_precision_score(burn5_all, p)), 6),
        "burn5_lift5": round(compute_lift_at_q(burn5_all, p, 0.05), 4),
        "nc_burn5_pr_auc": round(float(average_precision_score(burn5_nc[nc_mask], p[nc_mask])), 6),
        "nc_burn5_lift5": round(compute_lift_at_q(burn5_nc[nc_mask], p[nc_mask], 0.05), 4),
        "spearman_fnl": round(_safe_spearman_val(p, fnl), 4),
        "spearman_fnl_per_day": round(_safe_spearman_val(p, fnl_pd), 4),
        "nc_spearman_fnl": round(_safe_spearman_val(p[nc_mask], fnl[nc_mask]), 4),
        "prob_metrics_applicable": not unsupervised,
    }
    if not unsupervised:
        m_pg = compute_binary_metrics(y_clean, p)
        bss_r3 = _brier_skill_score(y_clean, p)
        out["r3_brier"] = round(m_pg["brier"], 6)
        out["r3_bss"] = bss_r3["bss"]
        out["r3_ece_q"] = round(m_pg["ece_quantile"], 6)
        out["r3_ece_u"] = round(m_pg["ece_uniform"], 6)
    return out


def _eval_cohort3_vector(
    p: np.ndarray,
    sublabel: np.ndarray,
    y_repeat: np.ndarray,
    unsupervised: bool = False,
) -> dict[str, Any]:
    m_strict = (sublabel == "CONTROL") | (sublabel == "VERIFIED_PG")
    y_strict = (sublabel[m_strict] == "VERIFIED_PG").astype(np.int32)

    m_cn = (sublabel == "CONTROL") | (sublabel == "NON_PG_NOISE") | (sublabel == "VERIFIED_PG")
    y_cn = (sublabel[m_cn] == "VERIFIED_PG").astype(np.int32)

    y_all = (sublabel == "VERIFIED_PG").astype(np.int32)

    out: dict[str, Any] = {
        "clean_strict_pr_auc": round(float(average_precision_score(y_strict, p[m_strict])), 6),
        "clean_strict_auroc": round(float(roc_auc_score(y_strict, p[m_strict])), 6),
        "ctrl_plus_noise_pr_auc": round(float(average_precision_score(y_cn, p[m_cn])), 6),
        "ctrl_plus_noise_auroc": round(float(roc_auc_score(y_cn, p[m_cn])), 6),
        "all_others_pr_auc": round(float(average_precision_score(y_all, p)), 6),
        "repeat_rg_pr_auc": round(float(average_precision_score(y_repeat, p)), 6),
        "repeat_rg_auroc": round(float(roc_auc_score(y_repeat, p)), 6),
        "repeat_rg_lift10": round(compute_lift_at_q(y_repeat, p, 0.10), 4),
        "prob_metrics_applicable": not unsupervised,
    }
    if not unsupervised:
        ms = compute_binary_metrics(y_strict, p[m_strict])
        mcn = compute_binary_metrics(y_cn, p[m_cn])
        mall = compute_binary_metrics(y_all, p)
        out["clean_strict_brier"] = round(ms["brier"], 6)
        out["clean_strict_ece_q"] = round(ms["ece_quantile"], 6)
        out["ctrl_plus_noise_brier"] = round(mcn["brier"], 6)
        out["ctrl_plus_noise_ece_q"] = round(mcn["ece_quantile"], 6)
        out["all_others_brier"] = round(mall["brier"], 6)
        out["all_others_ece_q"] = round(mall["ece_quantile"], 6)
    return out


def holm_bonferroni_and_bh(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact step-down Holm-Bonferroni and Benjamini-Hochberg FDR adjusted p-values."""
    m = len(tests)
    if m == 0:
        return []
    raw_ps = np.array([min(1.0, max(0.0, float(t["raw_p"]))) for t in tests], dtype=np.float64)
    order = np.argsort(raw_ps, kind="mergesort")

    # Step-down Holm-Bonferroni
    p_holm_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = (m - rank_i) * raw_ps[idx]
        running_max = max(running_max, val)
        p_holm_sorted[rank_i] = min(1.0, max(raw_ps[idx], running_max))
    p_holm = np.empty(m, dtype=np.float64)
    p_holm[order] = p_holm_sorted

    # Step-up Benjamini-Hochberg FDR
    q_bh_sorted = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank_i in range(m - 1, -1, -1):
        idx = order[rank_i]
        val = (m / float(rank_i + 1)) * raw_ps[idx]
        running_min = min(running_min, val)
        q_bh_sorted[rank_i] = min(1.0, max(raw_ps[idx], running_min))
    q_bh = np.empty(m, dtype=np.float64)
    q_bh[order] = q_bh_sorted

    out: list[dict[str, Any]] = []
    for i, t in enumerate(tests):
        out.append(
            {
                **t,
                "raw_p": float(f"{raw_ps[i]:.6g}"),
                "p_holm": float(f"{p_holm[i]:.6g}"),
                "q_bh": float(f"{q_bh[i]:.6g}"),
                "sig_holm_005": bool(p_holm[i] < 0.05),
                "sig_bh_005": bool(q_bh[i] < 0.05),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Shared Cache Builders (Inner OOF & Pruning Masks to Avoid Duplicate Compute)
# ---------------------------------------------------------------------------


def build_real_fold_oof_and_masks(
    cohorts: dict[str, dict[str, Any]],
    seed: int = SEED,
) -> dict[str, Any]:
    """Deterministically compute inner-OOF psx_raw, psx_cal, Platt params, and pruning masks on real cohorts."""
    print("[Phase 6A | Precompute] Computing deterministic real-cohort inner-OOF & masks ...", flush=True)
    cache: dict[str, Any] = {
        "psx_raw": {},
        "psx_cal": {},
        "platt_params": {},
        "prune_masks_folds": {},
        "prune_counts": {},
    }

    for cname in COHORT_NAMES:
        c = cohorts[cname]
        X, y_noisy, folds = c["X"], c["y_noisy"], c["outer_fold"]
        n = len(y_noisy)
        cache["psx_raw"][cname] = {}
        cache["psx_cal"][cname] = {}
        cache["platt_params"][cname] = {}
        cache["prune_masks_folds"][cname] = {}
        cache["prune_counts"][cname] = {}

        # Backbone-agnostic Arm 6 probe masks
        if cname in ("livemonth_doa", "cohort3a_full"):
            arm6_folds_masks: list[tuple[np.ndarray, np.ndarray]] = []
            arm6_cnt = np.zeros(n, dtype=np.int32)
            for f in range(5):
                tr = folds != f
                psx_p, _ = compute_shallow_probe_oof_cal(X[tr], y_noisy[tr], outer_fold=f, seed=seed)
                km6, _ = select_onesided_fp_prune_mask(y_noisy[tr], psx_p, rho_min=RHO_MIN_DEFAULT)
                tr_idx = np.where(tr)[0]
                arm6_folds_masks.append((tr_idx, km6))
                arm6_cnt[tr_idx[~km6]] += 1
            cache["prune_masks_folds"][cname]["arm6_am_cal_cl"] = arm6_folds_masks
            cache["prune_counts"][cname]["arm6_am_cal_cl"] = arm6_cnt

        for bb in VALID_BACKBONES:
            cache["psx_raw"][cname][bb] = []
            cache["psx_cal"][cname][bb] = []
            cache["platt_params"][cname][bb] = []
            arm4a_cnt = np.zeros(n, dtype=np.int32)
            arm5a_cnt = np.zeros(n, dtype=np.int32)
            arm4a_fm: list[tuple[np.ndarray, np.ndarray]] = []
            arm5a_fm: list[tuple[np.ndarray, np.ndarray]] = []

            for f in range(5):
                tr = folds != f
                psx_raw, inner_splits = compute_inner_oof_probs(
                    backbone=bb, X_train=X[tr], y_noisy=y_noisy[tr], outer_fold=f, seed=seed
                )
                psx_cal, full_cal, cal_d = cross_fit_oof_calibrator(psx_raw, y_noisy[tr], inner_splits)
                cache["psx_raw"][cname][bb].append(psx_raw)
                cache["psx_cal"][cname][bb].append(psx_cal)

                # Capture exact calibrator slope/intercept for Block A Arm 1b audit
                p_info: dict[str, Any] = {"outer_fold": f, "chosen": cal_d["chosen_calibrator"]}
                if cal_d["chosen_calibrator"] == "platt" and getattr(full_cal, "_model", None) is not None:
                    p_info["slope"] = round(float(full_cal._model.coef_[0, 0]), 6)
                    p_info["intercept"] = round(float(full_cal._model.intercept_[0]), 6)
                cache["platt_params"][cname][bb].append(p_info)

                if cname in ("livemonth_doa", "cohort3a_full"):
                    tr_idx = np.where(tr)[0]
                    km4a, _ = select_cl_prune_mask(y_noisy[tr], psx_raw, rho_min=None)
                    km5a, _ = select_cl_prune_mask(y_noisy[tr], psx_cal, rho_min=RHO_MIN_DEFAULT)
                    arm4a_fm.append((tr_idx, km4a))
                    arm5a_fm.append((tr_idx, km5a))
                    arm4a_cnt[tr_idx[~km4a]] += 1
                    arm5a_cnt[tr_idx[~km5a]] += 1

            if cname in ("livemonth_doa", "cohort3a_full"):
                cache["prune_masks_folds"][cname][f"arm4a_{bb}"] = arm4a_fm
                cache["prune_masks_folds"][cname][f"arm5a_{bb}"] = arm5a_fm
                cache["prune_counts"][cname][f"arm4a_{bb}"] = arm4a_cnt
                cache["prune_counts"][cname][f"arm5a_{bb}"] = arm5a_cnt

    return cache


# ---------------------------------------------------------------------------
# BLOCK A: Forensic Code-vs-Manuscript Audit, BSS, Global ESS & Missing Cells
# ---------------------------------------------------------------------------


def run_block_a(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
    p2: dict[str, Any],
    p3: dict[str, Any],
    p35: dict[str, Any],
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Block A: Code-vs-manuscript audit, BSS, global vs pos-class ESS, and missing Table 4-6 cells."""
    t0 = time.perf_counter()
    print("[Phase 6A | Block A] Running forensic code-vs-manuscript & accounting audit ...", flush=True)

    # 1. Arm 3a code verification
    src_en = inspect.getsource(compute_elkan_noto_weights) + "\n" + inspect.getsource(fit_predict_elkan_noto)
    arm3a_audit = {
        "file": "src/models/pu_learning.py",
        "functions": ["compute_elkan_noto_weights", "fit_predict_elkan_noto", "_fit_pu_weighted_backbone"],
        "implements_weighted_unlabeled_refit": "_fit_pu_weighted_backbone" in src_en and "w_pos_u" in src_en,
        "implements_posthoc_p_over_c_rescaling": False,
        "exact_formula": (
            "c_raw = mean(g[y==1]); c = clip(c_raw, max(pi_obs, 0.05), 0.99); "
            "w_pos_u = clip(((1-c)/c)*(g_u/(1-g_u)), 0, 1); w_neg_u = 1 - w_pos_u; "
            "refit GBDT on (P, 1, 1.0) U (U, 1, w_pos_u) U (U, 0, w_neg_u)."
        ),
        "manuscript_line187_conflict": (
            "main.tex line 187 erroneously stated p_PU(x) = clip(p(x)/c, 0, 1); actual code executes "
            "Elkan & Noto (2008) Section 3 weighted-unlabeled refit. Must fix text & Eq. in Phase 6B."
        ),
    }

    # 2. Arm 1b cross-fold calibration PR-AUC reconciliation
    arm1b_audit: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        t1a = p2["results"]["livemonth_doa"][bb]["arms"]["arm1a_raw"]["targets"]["y_clean_pg"]
        t1b = p2["results"]["livemonth_doa"][bb]["arms"]["arm1b_raw_cal"]["targets"]["y_clean_pg"]
        f1a = [round(f["pr_auc"], 6) for f in t1a["folds"]]
        f1b = [round(f["pr_auc"], 6) for f in t1b["folds"]]
        max_fold_diff = float(max(abs(a - b) for a, b in zip(f1a, f1b)))
        arm1b_audit[bb] = {
            "arm1a_pooled_pr_auc": t1a["pooled"]["pr_auc"],
            "arm1b_pooled_pr_auc": t1b["pooled"]["pr_auc"],
            "pooled_delta": round(t1b["pooled"]["pr_auc"] - t1a["pooled"]["pr_auc"], 6),
            "arm1a_mean_fold_pr_auc": t1a["mean"]["pr_auc"],
            "arm1b_mean_fold_pr_auc": t1b["mean"]["pr_auc"],
            "max_abs_fold_pr_auc_diff": round(max_fold_diff, 8),
            "fold_pr_auc_arm1a": f1a,
            "fold_pr_auc_arm1b": f1b,
            "fold_platt_params": oof_cache["platt_params"]["livemonth_doa"][bb],
            "explanation": (
                "Within every outer fold, Platt sigmoid (slope > 0) is strictly monotonic, so fold-local PR-AUC "
                "is identical (max diff ~0). Pooling across 5 folds with fold-varying Platt (slope_f, intercept_f) "
                "shifts cross-fold relative thresholds, changing pooled CatBoost PR-AUC from 0.014895 to 0.012693 "
                "while mean fold-local PR-AUC remains strictly 0.017768."
            ),
        }

    # 3. Exact Cohort 3 control-matching counts + 3 null-RGFirst_Date cases
    demo_raw = pl.read_parquet(RAW_PARQUET_BWIN / "Raw_Datset_I_Demographics_Gray_LaPlante_PAB_2012.parquet")
    rg_raw = pl.read_parquet(RAW_PARQUET_BWIN / "Raw_Datset_III_Responsible_gambling_details_Gray_LaPlante_PAB_2012.parquet")
    _, mdiag = pair_controls_to_cases(demo_raw, rg_raw, seed=seed)
    fb_diffs: list[int] = list(mdiag["fallback_diff_days"])
    n_fb_zero = sum(1 for d in fb_diffs if d == 0)
    n_fb_nonzero = sum(1 for d in fb_diffs if d > 0)
    n_primary_1to1_exact = int(mdiag["controls_total"]) - int(mdiag["controls_fallback_matched"])

    null_rg_rows = rg_raw.filter(pl.col("RGFirst_Date").is_null()).select(
        ["RGsumevents", "Event_type_first", "Interventiontype_first"]
    )
    null_cases_breakdown: list[dict[str, Any]] = []
    null_sublabel_counts = {"VERIFIED_PG": 0, "AMBIGUOUS_RG": 0, "NON_PG_NOISE": 0}
    for rgs, ev, iv in null_rg_rows.iter_rows():
        ev_i = int(ev) if ev is not None else None
        iv_i = int(iv) if iv is not None else None
        sl = assign_cohort3_sublabel(1, ev_i, iv_i)
        null_sublabel_counts[sl] += 1
        null_cases_breakdown.append(
            {
                "rg_sum_events": int(rgs) if rgs is not None else 0,
                "event_type_first": ev_i,
                "event_label": EVENT_TYPE_CODEBOOK.get(ev_i, "null") if ev_i is not None else "null",
                "intervention_type_first": iv_i,
                "intervention_label": INTERVENTION_CODEBOOK.get(iv_i, "null") if iv_i is not None else "null",
                "sublabel_group": sl,
            }
        )

    matching_reconciliation = {
        "cases_total_raw": int(mdiag["cases_total_raw"]),
        "cases_dropped_missing_rgfirst_date": int(mdiag["cases_dropped_missing_rgfirst_date"]),
        "cases_valid": int(mdiag["cases_valid"]),
        "controls_total": int(mdiag["controls_total"]),
        "decomposition_by_pass": {
            "primary_1to1_exact_day_matches": n_primary_1to1_exact,
            "fallback_pass_matches": int(mdiag["controls_fallback_matched"]),
            "sum_check": n_primary_1to1_exact + int(mdiag["controls_fallback_matched"]),
        },
        "decomposition_by_date_diff": {
            "zero_day_diff_controls": int(mdiag["controls_exact_day_match"]),
            "nonzero_day_diff_controls": n_fb_nonzero,
            "sum_check": int(mdiag["controls_exact_day_match"]) + n_fb_nonzero,
            "fallback_zero_day_overlap": n_fb_zero,
            "fallback_diff_days": fb_diffs,
        },
        "reconciliation_note": (
            f"1 of the {len(fb_diffs)} fallback controls matched an already-paired valid case on the exact same "
            f"First_Deposit_Date (diff=0d), so 2,063 primary + 3 fallback = 2,066 AND 2,064 zero-day-diff + 2 "
            f"nonzero-diff (123d, 601d) = 2,066. main.tex erroneously juxtaposed 2,064 with 3 fallbacks."
        ),
        "null_rgfirst_date_cases": {
            "total": len(null_cases_breakdown),
            "sublabel_counts": null_sublabel_counts,
            "details": null_cases_breakdown,
        },
    }

    # 4. Fig 1A2 (fig3_contour2_3_real_harm Panel A2) vs main.tex p.15 reconciliation
    r3_6 = p35["contour3_arm6"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]["features"]
    r3_5l = p3["contour3"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]["features"]
    r3_5c = p3["contour3"]["livemonth_doa"]["catboost"]["r3_176_clean_pg"]["features"]
    fig1a2_reconciliation = {
        "features": {
            feat: {
                "arm6_cliffs_d": r3_6[feat]["cliffs_delta"],
                "arm5a_lgb_cliffs_d": r3_5l[feat]["cliffs_delta"],
                "arm5a_cb_cliffs_d": r3_5c[feat]["cliffs_delta"],
            }
            for feat in (
                "m1_total_stake_log1p",
                "m1_sd_daily_stake_log1p",
                "m1_active_days",
                "m1_stake_slope",
                "m1_net_loss_signed_log",
                "m1_loss_chase_asymmetry",
                "future_net_loss",
                "future_net_loss_per_day",
            )
        },
        "reconciliation_note": (
            "main.tex p.15 text quoted delta = +0.52 to +0.64 (which are Arm 5a LGB/CB stake & SD values: "
            "+0.52 to +0.64), whereas Fig 1A2 (fig3_contour2_3_real_harm Panel A2) plots Arm 6 values "
            "(+0.74 total stake, +0.69 daily stake SD, +0.45 active days, +0.38 stake slope)."
        ),
    }

    # 5. Exact Brier Skill Score (BSS) across all 13 arms on LiveMonth R3 & Burn5
    merged_oos = _load_merged_oos_preds()
    lm_feat = cohorts["livemonth_doa"]["df"]
    lm_oos = (
        merged_oos.filter(pl.col("cohort") == "livemonth_doa")
        .join(lm_feat.select(["UserID", "future_net_loss"]), on="UserID", how="inner")
        .sort("UserID")
    )
    y_r3 = lm_oos["y_clean_pg"].to_numpy().astype(np.int32)
    burn5_all, _ = compute_fold_burn_targets(
        lm_oos["future_net_loss"].to_numpy().astype(np.float64),
        lm_oos["outer_fold"].to_numpy().astype(np.int32),
    )
    bss_table: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        bp = "lgbm" if bb == "lightgbm" else "catboost"
        bss_table[bb] = {}
        for arm in ALL_13_LM_ARMS:
            p_vec = lm_oos[f"{bp}_{arm}"].to_numpy().astype(np.float64)
            bss_table[bb][arm] = {
                "r3": _brier_skill_score(y_r3, p_vec),
                "burn5": _brier_skill_score(burn5_all, p_vec),
            }

    # 6. Exact Global Kish ESS vs Within-Positive-Class ESS for Arms 4b, 5b, 5c
    ess_audit: dict[str, Any] = {}
    for cname in COHORT_NAMES:
        c = cohorts[cname]
        y_noisy = c["y_noisy"]
        folds = c["outer_fold"]
        ess_audit[cname] = {}
        for bb in VALID_BACKBONES:
            ess_audit[cname][bb] = {}
            for arm_key, use_cal, rmin, rmax in (
                ("arm4b_cl_std_reweight", False, None, None),
                ("arm5b_cal_cl_reweight", True, RHO_MIN_DEFAULT, None),
                ("arm5c_cal_cl_reweight_bounded", True, RHO_MIN_DEFAULT, RHO_MAX_DEFAULT),
            ):
                g_ratios, p_ratios, g_vals, p_vals, w_pos_means, w_neg_means = [], [], [], [], [], []
                for f in range(5):
                    tr = folds != f
                    y_tr = y_noisy[tr]
                    psx_f = oof_cache["psx_cal"][cname][bb][f] if use_cal else oof_cache["psx_raw"][cname][bb][f]
                    w, diag_w = compute_class_balanced_reweights(y_tr, psx_f, rho_min=rmin, rho_max=rmax)
                    n_all = len(w)
                    ess_g = float((np.sum(w) ** 2) / np.sum(w ** 2))
                    g_vals.append(ess_g)
                    g_ratios.append(ess_g / n_all)
                    p_vals.append(float(diag_w["ess_pos"]))
                    p_ratios.append(float(diag_w["ess_pos_ratio"]))
                    w_pos_means.append(float(np.mean(w[y_tr == 1])))
                    w_neg_means.append(float(np.mean(w[y_tr == 0])))
                ess_audit[cname][bb][arm_key] = {
                    "global_ess_mean": round(float(np.mean(g_vals)), 2),
                    "global_ess_ratio_mean": round(float(np.mean(g_ratios)), 6),
                    "pos_class_ess_mean": round(float(np.mean(p_vals)), 2),
                    "pos_class_ess_ratio_mean": round(float(np.mean(p_ratios)), 6),
                    "mean_w_pos": round(float(np.mean(w_pos_means)), 4),
                    "mean_w_neg": round(float(np.mean(w_neg_means)), 4),
                }

    # 7. Extract ALL missing table cells (Arm 2a, Arm 1b) + compute exact Contour 1A/1B FP-Precision & Clean-PG Retention
    missing_cells: dict[str, Any] = {
        "arm2a_cohort3": {},
        "arm2a_contour1a": {},
        "arm2a_contour1b": {},
        "arm1b_contour1a": {},
        "arm1b_contour1b": {},
        "arm1b_contour2c": {},
        "contour1a_rq1_full": {},
        "contour1b_rq1_full": {},
    }
    for cname in ("cohort3a_full", "cohort3b_act365"):
        missing_cells["arm2a_cohort3"][cname] = {
            bb: p3["contour2"]["contour_2b_cohort3_repeat_and_boot"][cname]["backbones"][bb]["arms"]["arm2a_heur_gt7d"]
            for bb in VALID_BACKBONES
        }
    for cfg_key in p3["contour1"]["regime_1a_native"]:
        missing_cells["arm2a_contour1a"][cfg_key] = {
            bb: p3["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"]["arm2a_heur_gt7d"]
            for bb in VALID_BACKBONES
        }
        missing_cells["arm1b_contour1a"][cfg_key] = {
            bb: p3["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"]["arm1b_raw_cal"]
            for bb in VALID_BACKBONES
        }
    for cfg_key in p3["contour1"]["regime_1b_imbalanced_5pct"]:
        missing_cells["arm2a_contour1b"][cfg_key] = {
            bb: p3["contour1"]["regime_1b_imbalanced_5pct"][cfg_key]["backbones"][bb]["arms"]["arm2a_heur_gt7d"]
            for bb in VALID_BACKBONES
        }
        missing_cells["arm1b_contour1b"][cfg_key] = {
            bb: p3["contour1"]["regime_1b_imbalanced_5pct"][cfg_key]["backbones"][bb]["arms"]["arm1b_raw_cal"]
            for bb in VALID_BACKBONES
        }
    for prev_k in ("10pct", "5pct", "2pct"):
        missing_cells["arm1b_contour2c"][prev_k] = {
            bb: p3["contour2"]["contour_2c_imbalance_sweep"][prev_k]["backbones"][bb]["arms"]["arm1b_raw_cal"]
            for bb in VALID_BACKBONES
        }

    # Compute exact FP-Precision, FP-Recall, Clean-PG Retention, and Acute<=30d Retention across Contour 1A & 1B
    # Also cache psx_cal for Contour 1A (fp20_fn0, fp35_fn0, fp35_fn20) and Contour 1B (fp35_fn0 seed 42) for Block D!
    print("  [Block A] Computing exact Contour 1A/1B FP-Precision & Clean-PG Retention ...", flush=True)
    c3 = cohorts["cohort3a_full"]
    clean_mask = (c3["sublabel"] == "CONTROL") | (c3["sublabel"] == "VERIFIED_PG")
    Xc = c3["X"][clean_mask]
    yc = c3["y_clean_pg"][clean_mask].astype(np.int32)
    fc = c3["outer_fold"][clean_mask]
    fcols = c3["feature_cols"]
    sp_c = Xc[:, fcols.index("active_span_days")]
    tn_c = Xc[:, fcols.index("total_turnover_log1p")]
    hd_c = Xc[:, fcols.index("total_hold_signed_log")]

    c1_psx_cache: dict[str, Any] = {"1a": {}, "1b_s42": {}}
    rq1_arms = ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm4a_cl_std_prune", "arm5a_cal_cl_prune", "arm6_am_cal_cl", "arm7_cl_pu_hybrid")

    for eta_fp, eta_fn in CONTOUR1A_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        missing_cells["contour1a_rq1_full"][cfg_key] = {}
        save_for_d = cfg_key in ("fp20_fn0", "fp35_fn0", "fp35_fn20")
        if save_for_d:
            c1_psx_cache["1a"][cfg_key] = {bb: [] for bb in VALID_BACKBONES}

        # Precompute backbone-agnostic masks (arm2a, arm2b, arm6) per fold
        fold_inj: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        agnostic_rq1: dict[str, list[dict[str, float]]] = {a: [] for a in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm6_am_cal_cl")}
        for f in range(5):
            tr = fc != f
            inj_seed = seed + 1000 * int(round(eta_fp * 100)) + 10 * int(round(eta_fn * 100)) + f
            yt_tr, fp_tr, fn_tr = inject_rg_noise(
                Xc[tr], yc[tr], sp_c[tr], eta_fp, eta_fn, seed=inj_seed,
                total_turnover_log1p=tn_c[tr], total_hold_signed_log=hd_c[tr],
            )
            fold_inj.append((yt_tr, fp_tr, fn_tr))
            km2a, _ = apply_tenure_heuristic_filter(yt_tr, sp_c[tr], 7)
            km2b, _ = apply_tenure_heuristic_filter(yt_tr, sp_c[tr], 30)
            psx6, _ = compute_shallow_probe_oof_cal(Xc[tr], yt_tr, outer_fold=f, seed=seed)
            km6, _ = select_onesided_fp_prune_mask(yt_tr, psx6, rho_min=RHO_MIN_DEFAULT)
            agnostic_rq1["arm2a_heur_gt7d"].append(_compute_rq1_contour1_metrics(km2a, yc[tr], yt_tr, fp_tr, sp_c[tr]))
            agnostic_rq1["arm2b_heur_gt30d"].append(_compute_rq1_contour1_metrics(km2b, yc[tr], yt_tr, fp_tr, sp_c[tr]))
            agnostic_rq1["arm6_am_cal_cl"].append(_compute_rq1_contour1_metrics(km6, yc[tr], yt_tr, fp_tr, sp_c[tr]))

        for bb in VALID_BACKBONES:
            accum: dict[str, list[dict[str, float]]] = {
                "arm2a_heur_gt7d": agnostic_rq1["arm2a_heur_gt7d"],
                "arm2b_heur_gt30d": agnostic_rq1["arm2b_heur_gt30d"],
                "arm6_am_cal_cl": agnostic_rq1["arm6_am_cal_cl"],
                "arm4a_cl_std_prune": [],
                "arm5a_cal_cl_prune": [],
                "arm7_cl_pu_hybrid": [],
            }
            for f in range(5):
                tr = fc != f
                yt_tr, fp_tr, _ = fold_inj[f]
                psx_raw, inner_splits = compute_inner_oof_probs(bb, Xc[tr], yt_tr, outer_fold=f, seed=seed)
                psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, yt_tr, inner_splits)
                if save_for_d:
                    c1_psx_cache["1a"][cfg_key][bb].append(psx_cal)
                km4a, _ = select_cl_prune_mask(yt_tr, psx_raw, rho_min=None)
                km5a, _ = select_cl_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                km7, _ = select_onesided_fp_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                accum["arm4a_cl_std_prune"].append(_compute_rq1_contour1_metrics(km4a, yc[tr], yt_tr, fp_tr, sp_c[tr]))
                accum["arm5a_cal_cl_prune"].append(_compute_rq1_contour1_metrics(km5a, yc[tr], yt_tr, fp_tr, sp_c[tr]))
                accum["arm7_cl_pu_hybrid"].append(_compute_rq1_contour1_metrics(km7, yc[tr], yt_tr, fp_tr, sp_c[tr]))

            missing_cells["contour1a_rq1_full"][cfg_key][bb] = {
                a: {k: round(float(np.mean([d[k] for d in accum[a]])), 4) for k in accum[a][0]}
                for a in rq1_arms
            }

    # Contour 1B (3 seeds x 5 folds, both configs)
    ctrl_idx_all = np.where(yc == 0)[0]
    pos_idx_all = np.where(yc == 1)[0]
    sub_by_seed = {
        s_val: np.sort(np.concatenate([ctrl_idx_all, _subsample_stratified_indices(pos_idx_all, fc[pos_idx_all], target_n=92, seed=s_val)]))
        for s_val in CONTOUR1B_SEEDS
    }
    for eta_fp, eta_fn in CONTOUR1B_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        missing_cells["contour1b_rq1_full"][cfg_key] = {}
        save_1b_s42 = cfg_key == "fp35_fn0"
        if save_1b_s42:
            c1_psx_cache["1b_s42"][cfg_key] = {bb: [] for bb in VALID_BACKBONES}

        # Backbone-agnostic per (seed, fold)
        inj_1b: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        agn_1b: dict[str, list[dict[str, float]]] = {a: [] for a in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm6_am_cal_cl")}
        for s_val in CONTOUR1B_SEEDS:
            sub_idx = sub_by_seed[s_val]
            Xs, ys, fs = Xc[sub_idx], yc[sub_idx], fc[sub_idx]
            sp_s, tn_s, hd_s = sp_c[sub_idx], tn_c[sub_idx], hd_c[sub_idx]
            for f in range(5):
                tr = fs != f
                inj_seed = s_val * 10000 + int(round(eta_fp * 100)) * 100 + int(round(eta_fn * 100)) + f
                yt_tr, fp_tr, _ = inject_rg_noise(
                    Xs[tr], ys[tr], sp_s[tr], eta_fp, eta_fn, seed=inj_seed,
                    total_turnover_log1p=tn_s[tr], total_hold_signed_log=hd_s[tr],
                )
                inj_1b[(s_val, f)] = (yt_tr, fp_tr)
                km2a, _ = apply_tenure_heuristic_filter(yt_tr, sp_s[tr], 7)
                km2b, _ = apply_tenure_heuristic_filter(yt_tr, sp_s[tr], 30)
                psx6, _ = compute_shallow_probe_oof_cal(Xs[tr], yt_tr, outer_fold=f, seed=seed)
                km6, _ = select_onesided_fp_prune_mask(yt_tr, psx6, rho_min=RHO_MIN_DEFAULT)
                agn_1b["arm2a_heur_gt7d"].append(_compute_rq1_contour1_metrics(km2a, ys[tr], yt_tr, fp_tr, sp_s[tr]))
                agn_1b["arm2b_heur_gt30d"].append(_compute_rq1_contour1_metrics(km2b, ys[tr], yt_tr, fp_tr, sp_s[tr]))
                agn_1b["arm6_am_cal_cl"].append(_compute_rq1_contour1_metrics(km6, ys[tr], yt_tr, fp_tr, sp_s[tr]))

        for bb in VALID_BACKBONES:
            accum_b: dict[str, list[dict[str, float]]] = {
                "arm2a_heur_gt7d": agn_1b["arm2a_heur_gt7d"],
                "arm2b_heur_gt30d": agn_1b["arm2b_heur_gt30d"],
                "arm6_am_cal_cl": agn_1b["arm6_am_cal_cl"],
                "arm4a_cl_std_prune": [],
                "arm5a_cal_cl_prune": [],
                "arm7_cl_pu_hybrid": [],
            }
            for s_val in CONTOUR1B_SEEDS:
                sub_idx = sub_by_seed[s_val]
                Xs, ys, fs, sp_s = Xc[sub_idx], yc[sub_idx], fc[sub_idx], sp_c[sub_idx]
                for f in range(5):
                    tr = fs != f
                    yt_tr, fp_tr = inj_1b[(s_val, f)]
                    psx_raw, inner_splits = compute_inner_oof_probs(bb, Xs[tr], yt_tr, outer_fold=f, seed=seed)
                    psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, yt_tr, inner_splits)
                    if save_1b_s42 and s_val == 42:
                        c1_psx_cache["1b_s42"][cfg_key][bb].append(psx_cal)
                    km4a, _ = select_cl_prune_mask(yt_tr, psx_raw, rho_min=None)
                    km5a, _ = select_cl_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                    km7, _ = select_onesided_fp_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                    accum_b["arm4a_cl_std_prune"].append(_compute_rq1_contour1_metrics(km4a, ys[tr], yt_tr, fp_tr, sp_s[tr]))
                    accum_b["arm5a_cal_cl_prune"].append(_compute_rq1_contour1_metrics(km5a, ys[tr], yt_tr, fp_tr, sp_s[tr]))
                    accum_b["arm7_cl_pu_hybrid"].append(_compute_rq1_contour1_metrics(km7, ys[tr], yt_tr, fp_tr, sp_s[tr]))

            missing_cells["contour1b_rq1_full"][cfg_key][bb] = {
                a: {k: round(float(np.mean([d[k] for d in accum_b[a]])), 4) for k in accum_b[a][0]}
                for a in rq1_arms
            }

    block_a = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "arm3a_code_audit": arm3a_audit,
        "arm1b_calibration_pr_audit": arm1b_audit,
        "cohort3_matching_reconciliation": matching_reconciliation,
        "fig1a2_vs_p15_reconciliation": fig1a2_reconciliation,
        "livemonth_brier_skill_scores": bss_table,
        "ess_global_vs_positive_class": ess_audit,
        "missing_table_cells_extracted": missing_cells,
    }
    print(f"  [Block A] Done in {block_a['runtime_sec']}s", flush=True)
    return block_a, c1_psx_cache


# ---------------------------------------------------------------------------
# BLOCK B: Selectivity Bootstrap 95% CIs (>=2/4 vs >=3/4) & Acute Repeat-RG p
# ---------------------------------------------------------------------------


def _bootstrap_selectivity_cohort(
    sub_arr: np.ndarray,
    noise_groups: tuple[str, ...],
    clean_group: str,
    scores_by_arm: dict[str, np.ndarray],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Stratified user-level bootstrap (B=1,000) for selectivity vs 1.0 and paired arm6 - arm5a diffs."""
    n = len(sub_arr)
    uniq_strata = sorted(set(sub_arr.tolist()))
    strata_indices = {s: np.where(sub_arr == s)[0] for s in uniq_strata}

    is_noise = np.isin(sub_arr, list(noise_groups))
    is_clean = sub_arr == clean_group

    def _sel(vals: np.ndarray, idx: np.ndarray | None = None) -> float:
        v = vals if idx is None else vals[idx]
        nm = is_noise if idx is None else is_noise[idx]
        cm = is_clean if idx is None else is_clean[idx]
        r_noise = float(np.mean(v[nm])) if np.any(nm) else 0.0
        r_clean = float(np.mean(v[cm])) if np.any(cm) else 0.0
        return r_noise / max(r_clean, 1e-9)

    obs_sel: dict[str, float] = {a: _sel(v) for a, v in scores_by_arm.items()}
    boot_sel: dict[str, np.ndarray] = {a: np.empty(n_boot, dtype=np.float64) for a in scores_by_arm}

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        parts = [rng.choice(strata_indices[s], size=len(strata_indices[s]), replace=True) for s in uniq_strata]
        idx = np.concatenate(parts)
        for a, v in scores_by_arm.items():
            boot_sel[a][b] = _sel(v, idx)

    def _sum_vs_target(obs: float, arr: np.ndarray, h0: float) -> dict[str, float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        lo_f = min(float(lo), obs)
        hi_f = max(float(hi), obs)
        p_le = float(np.mean(arr <= h0))
        p_ge = float(np.mean(arr >= h0))
        pval = min(1.0, max(0.0, 2.0 * min(p_le, p_ge)))
        return {
            "est": round(float(obs), 4),
            "ci_low": round(lo_f, 4),
            "ci_high": round(hi_f, 4),
            "p_val": round(pval, 4),
        }

    arms_out: dict[str, Any] = {}
    for a, v in scores_by_arm.items():
        arms_out[a] = {
            "noise_prune_rate": round(float(np.mean(v[is_noise])), 4),
            "clean_prune_rate": round(float(np.mean(v[is_clean])), 4),
            "n_noise_pruned_equiv": round(float(np.sum(v[is_noise])), 2),
            "n_clean_pruned_equiv": round(float(np.sum(v[is_clean])), 2),
            "selectivity_vs_1": _sum_vs_target(obs_sel[a], boot_sel[a], h0=1.0),
        }

    paired_diffs: dict[str, Any] = {}
    if "arm6_am_cal_cl" in scores_by_arm:
        for ref_arm in ("arm5a_lightgbm", "arm5a_catboost", "arm4a_lightgbm", "arm4a_catboost"):
            if ref_arm in scores_by_arm:
                d_obs = obs_sel["arm6_am_cal_cl"] - obs_sel[ref_arm]
                d_boot = boot_sel["arm6_am_cal_cl"] - boot_sel[ref_arm]
                paired_diffs[f"arm6_minus_{ref_arm}"] = _sum_vs_target(d_obs, d_boot, h0=0.0)

    return {"arms": arms_out, "paired_diffs": paired_diffs}


def run_block_b(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Block B: Selectivity 95% bootstrap CIs (>=2/4 vs >=3/4 & fold-mean) + exact Acute Repeat-RG Fisher p."""
    t0 = time.perf_counter()
    print("[Phase 6A | Block B] Computing selectivity bootstrap CIs & exact Acute Repeat-RG p-values ...", flush=True)

    arms_map = ("arm4a_lightgbm", "arm4a_catboost", "arm5a_lightgbm", "arm5a_catboost", "arm6_am_cal_cl")

    # 1. LiveMonth DOA (530 closers)
    lm = cohorts["livemonth_doa"]
    pos_lm = lm["y_noisy"] == 1
    sub_lm = lm["sublabel"][pos_lm]
    cnts_lm = {a: oof_cache["prune_counts"]["livemonth_doa"][a][pos_lm] for a in arms_map}

    lm_rules: dict[str, Any] = {}
    for rule_name, fn in (
        ("fold_mean_rate", lambda c: c.astype(np.float64) / 4.0),
        ("ge_2of4", lambda c: (c >= 2).astype(np.float64)),
        ("ge_3of4", lambda c: (c >= 3).astype(np.float64)),
    ):
        scores = {a: fn(cnts_lm[a]) for a in arms_map}
        res = _bootstrap_selectivity_cohort(
            sub_arr=sub_lm,
            noise_groups=("R1_UNSAT", "R2_NOT_INT"),
            clean_group="R3_CLEAN_PG",
            scores_by_arm=scores,
            n_boot=N_BOOT,
            seed=seed,
        )
        # Add exact sub-group pruned counts for R1, R2, R3
        for a in arms_map:
            v = scores[a]
            res["arms"][a]["r1_prune_rate"] = round(float(np.mean(v[sub_lm == "R1_UNSAT"])), 4)
            res["arms"][a]["r2_prune_rate"] = round(float(np.mean(v[sub_lm == "R2_NOT_INT"])), 4)
            res["arms"][a]["r3_prune_rate"] = round(float(np.mean(v[sub_lm == "R3_CLEAN_PG"])), 4)
            res["arms"][a]["total_closers_pruned"] = (
                int(np.sum(v)) if rule_name != "fold_mean_rate" else round(float(np.sum(v)), 2)
            )
            res["arms"][a]["r3_pruned"] = (
                int(np.sum(v[sub_lm == "R3_CLEAN_PG"]))
                if rule_name != "fold_mean_rate"
                else round(float(np.sum(v[sub_lm == "R3_CLEAN_PG"])), 2)
            )
        lm_rules[rule_name] = res

    # 2. Cohort 3A (1,985 RG cases)
    c3 = cohorts["cohort3a_full"]
    pos_c3 = c3["y_noisy"] == 1
    sub_c3 = c3["sublabel"][pos_c3]
    cnts_c3 = {a: oof_cache["prune_counts"]["cohort3a_full"][a][pos_c3] for a in arms_map}

    c3_rules: dict[str, Any] = {}
    for rule_name, fn in (
        ("fold_mean_rate", lambda c: c.astype(np.float64) / 4.0),
        ("ge_2of4", lambda c: (c >= 2).astype(np.float64)),
        ("ge_3of4", lambda c: (c >= 3).astype(np.float64)),
    ):
        scores = {a: fn(cnts_c3[a]) for a in arms_map}
        res = _bootstrap_selectivity_cohort(
            sub_arr=sub_c3,
            noise_groups=("NON_PG_NOISE",),
            clean_group="VERIFIED_PG",
            scores_by_arm=scores,
            n_boot=N_BOOT,
            seed=seed,
        )
        for a in arms_map:
            v = scores[a]
            res["arms"][a]["total_rg_pruned"] = (
                int(np.sum(v)) if rule_name != "fold_mean_rate" else round(float(np.sum(v)), 2)
            )
            res["arms"][a]["ambiguous_prune_rate"] = round(float(np.mean(v[sub_c3 == "AMBIGUOUS_RG"])), 4)
        c3_rules[rule_name] = res

    # 3. Exact Fisher two-sided p-values for Cohort 3A Acute <= 30d & All RG Repeat-RG (>=2/4 & >=3/4)
    c3_df = c3["df"]
    rg_mask = c3_df["y_noisy"].to_numpy() == 1
    span_le30 = c3_df["active_span_days"].to_numpy() <= 30.0
    rep_rg = c3_df["y_repeat_rg"].to_numpy() == 1
    ver_pg = c3_df["y_clean_pg"].to_numpy() == 1

    repeat_rg_tests: dict[str, Any] = {}
    for rule_name, thresh in (("ge_2of4", 2), ("ge_3of4", 3)):
        repeat_rg_tests[rule_name] = {}
        for a in arms_map:
            pruned = oof_cache["prune_counts"]["cohort3a_full"][a] >= thresh
            repeat_rg_tests[rule_name][a] = {}
            for scope_name, smask in (("acute_span_le30d", rg_mask & span_le30), ("all_rg_cases", rg_mask)):
                ret_m = smask & (~pruned)
                pru_m = smask & pruned
                h_ret, z_ret = int(np.sum(rep_rg[ret_m])), int(np.sum(~rep_rg[ret_m]))
                h_pru, z_pru = int(np.sum(rep_rg[pru_m])), int(np.sum(~rep_rg[pru_m]))
                if (h_ret + z_ret) > 0 and (h_pru + z_pru) > 0:
                    ft = fisher_exact([[h_ret, z_ret], [h_pru, z_pru]], alternative="two-sided")
                    fp = float(ft.pvalue)
                    odds = float(ft.statistic) if math.isfinite(float(ft.statistic)) else 999.0
                else:
                    fp, odds = 1.0, 1.0
                v_ret = round(100.0 * float(np.mean(ver_pg[ret_m])), 2) if np.any(ret_m) else 0.0
                v_pru = round(100.0 * float(np.mean(ver_pg[pru_m])), 2) if np.any(pru_m) else 0.0
                repeat_rg_tests[rule_name][a][scope_name] = {
                    "n_total": int(np.sum(smask)),
                    "n_retained": int(np.sum(ret_m)),
                    "n_pruned": int(np.sum(pru_m)),
                    "retained_pct": round(100.0 * int(np.sum(ret_m)) / max(int(np.sum(smask)), 1), 2),
                    "repeat_ret_hits": h_ret,
                    "repeat_pru_hits": h_pru,
                    "repeat_ret_pct": round(100.0 * h_ret / max(h_ret + z_ret, 1), 2),
                    "repeat_pru_pct": round(100.0 * h_pru / max(h_pru + z_pru, 1), 2),
                    "odds_ratio": round(odds, 4),
                    "fisher_p_two_sided": float(f"{fp:.6g}"),
                    "verified_pg_ret_pct": v_ret,
                    "verified_pg_pru_pct": v_pru,
                }

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_bootstrap": N_BOOT,
        "livemonth_doa_530_closers": lm_rules,
        "cohort3a_1985_rg": c3_rules,
        "cohort3a_repeat_rg_exact_fisher": repeat_rg_tests,
    }
    print(f"  [Block B] Done in {out['runtime_sec']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# BLOCK C: Exposure-Normalized LiveMonth R3 Harm Analysis (>=2/4 & >=3/4)
# ---------------------------------------------------------------------------


def run_block_c(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
) -> dict[str, Any]:
    """Block C: Exposure-normalized LiveMonth R3 (n=176) harm audit under >=2/4 and >=3/4 rules."""
    t0 = time.perf_counter()
    print("[Phase 6A | Block C] Running exposure-normalized LiveMonth R3 harm analysis ...", flush=True)

    # Fetch exact total_span_days and total_active_days out-of-core via DuckDB from LiveMonthLiveAction.parquet
    lm_pq = RAW_PARQUET_BWIN / "LiveMonthLiveAction.parquet"
    with open_duckdb(DEFAULT_PROCESSED_DIR / "_duckdb_tmp_p6a_c") as con:
        spans_df = pl.from_arrow(
            con.sql(
                f"""
                SELECT
                    CAST(UserID AS BIGINT) AS UserID,
                    DATE_DIFF('day', MIN(Date), MAX(Date)) AS total_span_days,
                    COUNT(DISTINCT Date) AS total_active_days
                FROM read_parquet({sql_str(str(lm_pq))})
                GROUP BY UserID
                """
            ).to_arrow_table()
        )

    lm_df = cohorts["livemonth_doa"]["df"].join(spans_df, on="UserID", how="inner").sort("UserID")
    assert lm_df.height == 16989, f"Expected 16,989 DOA users, got {lm_df.height}"

    folds = lm_df["outer_fold"].to_numpy().astype(np.int32)
    fnl = lm_df["future_net_loss"].to_numpy().astype(np.float64)
    f_days = lm_df["future_active_days"].to_numpy().astype(np.float64)
    tot_span = lm_df["total_span_days"].to_numpy().astype(np.float64)
    burn5_all, _ = compute_fold_burn_targets(fnl, folds)

    fnl_per_day = fnl / np.maximum(f_days, 1.0)
    open_months = np.maximum((tot_span - 30.0) / 30.0, 1.0)
    fnl_per_open_month = fnl / open_months

    metrics_map: dict[str, np.ndarray] = {
        "total_span_days": tot_span,
        "future_active_days": f_days,
        "future_net_loss": fnl,
        "future_net_loss_per_day": fnl_per_day,
        "future_net_loss_per_open_month": fnl_per_open_month,
    }

    r3_mask = lm_df["y_clean_pg"].to_numpy() == 1
    assert int(np.sum(r3_mask)) == 176
    r3_zero_future_days = int(np.sum(f_days[r3_mask] == 0))

    results: dict[str, Any] = {}
    for arm_key in ("arm6_am_cal_cl", "arm5a_lightgbm", "arm5a_catboost"):
        results[arm_key] = {}
        cnt = oof_cache["prune_counts"]["livemonth_doa"][arm_key]
        for rule_name, thresh in (("ge_2of4", 2), ("ge_3of4", 3)):
            pruned = cnt >= thresh
            ret_m = r3_mask & (~pruned)
            pru_m = r3_mask & pruned
            a_hit, a_no = int(np.sum(burn5_all[ret_m] == 1)), int(np.sum(burn5_all[ret_m] == 0))
            b_hit, b_no = int(np.sum(burn5_all[pru_m] == 1)), int(np.sum(burn5_all[pru_m] == 0))
            fp_b5 = float(fisher_exact([[a_hit, a_no], [b_hit, b_no]]).pvalue) if (a_hit + a_no > 0 and b_hit + b_no > 0) else 1.0
            ret_pct_b5 = 100.0 * a_hit / max(a_hit + a_no, 1)
            pru_pct_b5 = 100.0 * b_hit / max(b_hit + b_no, 1)

            feat_stats = {
                mname: cliffs_delta_and_mwu(arr[ret_m], arr[pru_m])
                for mname, arr in metrics_map.items()
            }
            results[arm_key][rule_name] = {
                "n_retained": int(np.sum(ret_m)),
                "n_pruned": int(np.sum(pru_m)),
                "burn5_ret_hits": a_hit,
                "burn5_pru_hits": b_hit,
                "burn5_ret_pct": round(ret_pct_b5, 2),
                "burn5_pru_pct": round(pru_pct_b5, 2),
                "burn5_ratio": round(ret_pct_b5 / max(pru_pct_b5, 1e-6), 2),
                "burn5_fisher_p": float(f"{fp_b5:.6g}"),
                "metrics": feat_stats,
            }

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "r3_n_total": 176,
        "r3_n_with_zero_future_active_days": r3_zero_future_days,
        "arms": results,
    }
    print(f"  [Block C] Done in {out['runtime_sec']}s", flush=True)
    return out
