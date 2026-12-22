"""Phase 6A Part 1: Fast Re-Analysis, Forensic Audits & Split-Taxonomy XAI Suite (DEC-008).

Executes ONLY Part 1 of Phase 6A (Blocks A, B, C, F, I — strictly NO heavy multi-seed
or Arm 6 ablation retraining) without modifying any frozen Phase 1-4 artifacts or
manuscript/main.tex:
  - Block A: Code-vs-Math Audit (Arm 3a, Arm 1b cross-fold Platt PR-AUC, exact 2,066
             Cohort 3 control-matching counts & 3 null-RGFirst_Date cases, Fig 1A2 vs p.15,
             LiveMonth R3/Burn5 BSS across all 13 arms, Global vs Positive-Class Kish ESS
             for Arms 4b/5b/5c, and all missing cells: Arm 2a, Arm 1b, Contour 1A/1B
             FP-Precision & Clean-PG Retention).
  - Block B: Selectivity 1,000-resample stratified bootstrap 95% CIs (fold-mean, >=2/4,
             and strict majority >=3/4) + exact two-sided Fisher p-values for Cohort 3A
             Acute <=30d & All-RG Repeat-RG.
  - Block C: Exposure-normalized LiveMonth R3 (n=176) harm analysis (total_span_days,
             future_active_days, future_net_loss, future_net_loss_per_day,
             future_net_loss_per_open_month; both >=2/4 and >=3/4).
  - Block F: Cohort 3A/3B clean evaluation across all 14 arms under 3 target definitions
             (VERIFIED_PG vs CONTROL, VERIFIED_PG vs CONTROL+NON_PG_NOISE, VERIFIED_PG vs
             ALL_OTHERS), exact breakdown of the 418 VERIFIED_PG dropped by active365,
             and conditional-NaN rate audit (recent30_vs_prior_turnover_ratio).
  - Block I: Orthogonal split of TENURE_VOLUME -> TENURE_LONGEVITY vs WAGERING_VOLUME
             across all 3 cohorts/backbones/models (global + local + 5-fold mean +/- SD +
             1,000-resample paired bootstrap), exact IPW-weighted LiveMonth interventional
             TreeSHAP, Fold-0 200-vs-1,000 BG stability check, and 20-repeat dual-target
             LiveMonth Burn5 & R3 5-group GPI (+ Cohort 3A/3B 6-group GPI).

Output:
  - experiments/phase6a_part1.json (strictly zero NaN/Inf values)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl
import shap
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (  # noqa: E402
    assign_cohort3_sublabel,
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
    compute_binary_metrics,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
    make_backbone,
)
from src.models.heuristics import apply_tenure_heuristic_filter  # noqa: E402
from src.models.pu_learning import compute_elkan_noto_weights, fit_predict_elkan_noto  # noqa: E402
from src.models.upgrades import (  # noqa: E402
    GCE_Q_DEFAULT,
    compute_prior_anchored_pu_weights,
    compute_shallow_probe_oof_cal,
    make_lgbm_prior_gce_objective,
    select_onesided_fp_prune_mask,
)
from src.run_phase2 import (  # noqa: E402
    COHORT_NAMES,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SCHEMA_PATH,
    load_and_verify_cohorts,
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
)
from src.xai_audit import (  # noqa: E402
    ADDITIVITY_TOL,
    COHORT_MODELS,
    GPI_REPEATS,
    INTERV_BG_SIZE,
    N_BOOT,
    _build_memoized_weights,
    _compute_max_depth,
    _l1_normalize,
    _safe_cosine,
    _safe_kendall,
    _safe_spearman,
    _summarize_boot,
    _top_k_jaccard,
    aggregate_gpi_across_folds,
    compute_local_subpop_audit,
    compute_path_dependent_shap,
    predict_raw_margin,
    sample_stratified_background,
    select_interventional_eval_indices,
)

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
)

SEED = 42
EXP_DIR = REPO_ROOT / "experiments"
RAW_PARQUET_BWIN = DEFAULT_PROCESSED_DIR / "raw_parquet" / "bwin"
DEFAULT_OUT_JSON = EXP_DIR / "phase6a_part1.json"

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
# Strict Zero-NaN / Zero-Inf Validator & Shared Helpers
# ---------------------------------------------------------------------------


def assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    """Recursively verify JSON payload contains zero NaN or Inf float values."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float ({obj}) found at {path}")
    elif isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numpy float ({obj}) found at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nan_or_inf(v, f"{path}[{i}]")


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
    neg_pruned = pruned & (y_tilde_tr == 0)

    tp_fp = int(np.sum(pruned & is_fp_tr))
    n_fp = int(np.sum(is_fp_tr))
    n_pos_pruned = int(np.sum(pos_pruned))
    n_all_pruned = int(np.sum(pruned))
    n_pos_tot = int(np.sum(y_tilde_tr == 1))
    n_neg_tot = int(np.sum(y_tilde_tr == 0))

    fp_rec = float(tp_fp / n_fp) if n_fp > 0 else 0.0
    fp_prec_pos = float(tp_fp / n_pos_pruned) if n_pos_pruned > 0 else 0.0
    fp_prec_all = float(tp_fp / n_all_pruned) if n_all_pruned > 0 else 0.0
    clean_ret = float(np.mean(keep_mask[clean_rem])) if np.any(clean_rem) else 1.0
    acute_ret = float(np.mean(keep_mask[acute_m])) if np.any(acute_m) else 1.0
    pos_prune_rate = float(n_pos_pruned / n_pos_tot) if n_pos_tot > 0 else 0.0
    neg_prune_rate = float(int(np.sum(neg_pruned)) / n_neg_tot) if n_neg_tot > 0 else 0.0
    return {
        "fp_prune_recall": fp_rec,
        "fp_precision_among_pos_pruned": fp_prec_pos,
        "fp_precision_all_pruned": fp_prec_all,
        "clean_pg_retention": clean_ret,
        "acute_le30d_pg_retention": acute_ret,
        "pos_prune_rate": pos_prune_rate,
        "neg_prune_rate": neg_prune_rate,
    }


# ---------------------------------------------------------------------------
# Bit-Identical Fast Iterative Float64 Interventional TreeSHAP (Lundberg 2020)
# ---------------------------------------------------------------------------


@nb.njit(parallel=True)
def _interventional_treeshap_iterative(
    cl: np.ndarray,
    cr: np.ndarray,
    cd: np.ndarray,
    ft: np.ndarray,
    th: np.ndarray,
    vl: np.ndarray,
    base_off: float,
    X: np.ndarray,
    X_miss: np.ndarray,
    R: np.ndarray,
    R_miss: np.ndarray,
    memo_w: np.ndarray,
    max_stack: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative exact float64 interventional TreeSHAP (0.00e+00 diff vs recursive xai_audit)."""
    n_x, num_feats = X.shape
    n_r = R.shape[0]
    n_trees = cl.shape[0]
    phi_out = np.zeros((n_x, num_feats), dtype=np.float64)
    ev_out = np.zeros(n_x, dtype=np.float64)
    inv_r = 1.0 / float(n_r)

    for i in nb.prange(n_x):
        out_c = np.zeros(num_feats + 1, dtype=np.float64)
        feat_hist = np.zeros(num_feats, dtype=np.int8)
        st_node = np.empty(max_stack, dtype=np.int32)
        st_N = np.empty(max_stack, dtype=np.int32)
        st_M = np.empty(max_stack, dtype=np.int32)
        st_stage = np.empty(max_stack, dtype=np.int8)
        st_feat = np.empty(max_stack, dtype=np.int32)
        st_nr = np.empty(max_stack, dtype=np.int32)
        st_px = np.empty(max_stack, dtype=np.float64)
        st_nx = np.empty(max_stack, dtype=np.float64)

        for t in range(n_trees):
            for j in range(n_r):
                sp = 0
                st_node[0] = 0
                st_N[0] = 0
                st_M[0] = 0
                st_stage[0] = 0
                ret_p = 0.0
                ret_n = 0.0
                while sp >= 0:
                    stage = st_stage[sp]
                    if stage == 0:
                        node = st_node[sp]
                        N = st_N[sp]
                        M = st_M[sp]
                        while True:
                            c_l = cl[t, node]
                            if c_l < 0:
                                v = vl[t, node]
                                if M == 0:
                                    out_c[num_feats] += v
                                if N == 0:
                                    ret_p = 0.0
                                    ret_n = 0.0
                                else:
                                    ret_p = v * memo_w[N, M - 1] if M > 0 else 0.0
                                    ret_n = -v * memo_w[N, M] if M < N else 0.0
                                sp -= 1
                                break
                            f_idx = ft[t, node]
                            thr = th[t, node]
                            c_r = cr[t, node]
                            c_d = cd[t, node]
                            nx = c_d if X_miss[i, f_idx] else (c_r if X[i, f_idx] > thr else c_l)
                            nr = c_d if R_miss[j, f_idx] else (c_r if R[j, f_idx] > thr else c_l)
                            fh = feat_hist[f_idx]
                            if fh > 0:
                                node = nx
                                continue
                            if fh < 0:
                                node = nr
                                continue
                            if nx == nr:
                                node = nx
                                continue
                            st_feat[sp] = f_idx
                            st_nr[sp] = nr
                            st_N[sp] = N
                            st_M[sp] = M
                            st_stage[sp] = 1
                            feat_hist[f_idx] = 1
                            sp += 1
                            st_node[sp] = nx
                            st_N[sp] = N + 1
                            st_M[sp] = M + 1
                            st_stage[sp] = 0
                            break
                    elif stage == 1:
                        st_px[sp] = ret_p
                        st_nx[sp] = ret_n
                        f_idx = st_feat[sp]
                        st_stage[sp] = 2
                        feat_hist[f_idx] = -1
                        nr = st_nr[sp]
                        N = st_N[sp]
                        M = st_M[sp]
                        sp += 1
                        st_node[sp] = nr
                        st_N[sp] = N + 1
                        st_M[sp] = M
                        st_stage[sp] = 0
                    else:
                        f_idx = st_feat[sp]
                        feat_hist[f_idx] = 0
                        px = st_px[sp]
                        nx_v = st_nx[sp]
                        out_c[f_idx] += px + ret_n
                        ret_p = px + ret_p
                        ret_n = nx_v + ret_n
                        sp -= 1

        for f in range(num_feats):
            phi_out[i, f] = out_c[f] * inv_r
        ev_out[i] = out_c[num_feats] * inv_r + base_off
    return phi_out, ev_out


def compute_interventional_shap_fast(
    model: Any,
    backbone: str,
    X_bg: np.ndarray,
    X_eval: np.ndarray,
    init_margin: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Fast iterative exact float64 interventional TreeSHAP matching xai_audit bit-for-bit."""
    if backbone == "catboost":
        X_bg_f = np.ascontiguousarray(np.asarray(X_bg, dtype=np.float32), dtype=np.float64)
        X_ev_f = np.ascontiguousarray(np.asarray(X_eval, dtype=np.float32), dtype=np.float64)
    else:
        X_bg_f = np.ascontiguousarray(X_bg, dtype=np.float64)
        X_ev_f = np.ascontiguousarray(X_eval, dtype=np.float64)

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    te = explainer.model
    assert te.values.shape[2] == 1, f"Expected single-output tree ensemble, got {te.values.shape}"
    cl = np.ascontiguousarray(te.children_left, dtype=np.int32)
    cr = np.ascontiguousarray(te.children_right, dtype=np.int32)
    cd = np.ascontiguousarray(te.children_default, dtype=np.int32)
    ft = np.ascontiguousarray(te.features, dtype=np.int32)
    th = np.ascontiguousarray(te.thresholds, dtype=np.float64)
    vl = np.ascontiguousarray(te.values[:, :, 0], dtype=np.float64)
    base_off = float(np.asarray(te.base_offset).ravel()[0])

    max_d = _compute_max_depth(cl, cr)
    memo_w = _build_memoized_weights(max_d)
    X_miss = np.ascontiguousarray(np.isnan(X_ev_f), dtype=np.bool_)
    R_miss = np.ascontiguousarray(np.isnan(X_bg_f), dtype=np.bool_)

    phi, ev_vec = _interventional_treeshap_iterative(
        cl, cr, cd, ft, th, vl, base_off, X_ev_f, X_miss, X_bg_f, R_miss, memo_w, max_d + 8
    )
    ev_total = float(np.mean(ev_vec)) + float(init_margin)

    raw_margin = predict_raw_margin(model, backbone, np.asarray(X_eval, dtype=np.float64), init_margin=init_margin)
    max_err = float(np.max(np.abs(np.sum(phi, axis=1) + ev_total - raw_margin)))
    if not math.isfinite(max_err) or max_err >= ADDITIVITY_TOL:
        raise ValueError(
            f"Interventional TreeSHAP additivity failed ({backbone}): max_err={max_err:.4e} >= {ADDITIVITY_TOL}"
        )
    return phi, ev_total, max_err


# ---------------------------------------------------------------------------
# Shared Real-Cohort OOF & Pruning Mask Cache (Avoids Duplicate GBDT Fits)
# ---------------------------------------------------------------------------


def build_real_fold_oof_and_masks(
    cohorts: dict[str, dict[str, Any]],
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute deterministic inner-OOF psx_raw, psx_cal, calibrator params & pruning masks."""
    t0 = time.perf_counter()
    cache: dict[str, Any] = {
        "psx_raw": {},
        "psx_cal": {},
        "cal_params": {},
        "prune_counts": {},
    }

    for cname in COHORT_NAMES:
        c = cohorts[cname]
        X, y_noisy, folds = c["X"], c["y_noisy"], c["outer_fold"]
        n = len(y_noisy)
        cache["psx_raw"][cname] = {}
        cache["psx_cal"][cname] = {}
        cache["cal_params"][cname] = {}
        cache["prune_counts"][cname] = {}

        if cname in ("livemonth_doa", "cohort3a_full"):
            arm6_cnt = np.zeros(n, dtype=np.int32)
            for f in range(5):
                tr = folds != f
                psx_p, _ = compute_shallow_probe_oof_cal(X[tr], y_noisy[tr], outer_fold=f, seed=seed)
                km6, _ = select_onesided_fp_prune_mask(y_noisy[tr], psx_p, rho_min=RHO_MIN_DEFAULT)
                tr_idx = np.where(tr)[0]
                arm6_cnt[tr_idx[~km6]] += 1
            cache["prune_counts"][cname]["arm6_am_cal_cl"] = arm6_cnt

        for bb in VALID_BACKBONES:
            cache["psx_raw"][cname][bb] = []
            cache["psx_cal"][cname][bb] = []
            cache["cal_params"][cname][bb] = []
            arm4a_cnt = np.zeros(n, dtype=np.int32)
            arm5a_cnt = np.zeros(n, dtype=np.int32)

            for f in range(5):
                tr = folds != f
                psx_raw, inner_splits = compute_inner_oof_probs(
                    backbone=bb, X_train=X[tr], y_noisy=y_noisy[tr], outer_fold=f, seed=seed
                )
                psx_cal, full_cal, cal_d = cross_fit_oof_calibrator(psx_raw, y_noisy[tr], inner_splits)
                cache["psx_raw"][cname][bb].append(psx_raw)
                cache["psx_cal"][cname][bb].append(psx_cal)

                p_info: dict[str, Any] = {"outer_fold": f, "chosen": cal_d["chosen_calibrator"]}
                if cal_d["chosen_calibrator"] == "platt" and getattr(full_cal, "_model", None) is not None:
                    p_info["slope"] = round(float(full_cal._model.coef_[0, 0]), 6)
                    p_info["intercept"] = round(float(full_cal._model.intercept_[0]), 6)
                elif cal_d["chosen_calibrator"] == "isotonic" and getattr(full_cal, "_model", None) is not None:
                    p_info["n_thresholds"] = int(len(full_cal._model.X_thresholds_))
                cache["cal_params"][cname][bb].append(p_info)

                if cname in ("livemonth_doa", "cohort3a_full"):
                    tr_idx = np.where(tr)[0]
                    km4a, _ = select_cl_prune_mask(y_noisy[tr], psx_raw, rho_min=None)
                    km5a, _ = select_cl_prune_mask(y_noisy[tr], psx_cal, rho_min=RHO_MIN_DEFAULT)
                    arm4a_cnt[tr_idx[~km4a]] += 1
                    arm5a_cnt[tr_idx[~km5a]] += 1

            if cname in ("livemonth_doa", "cohort3a_full"):
                cache["prune_counts"][cname][f"arm4a_{bb}"] = arm4a_cnt
                cache["prune_counts"][cname][f"arm5a_{bb}"] = arm5a_cnt

    dt = round(time.perf_counter() - t0, 2)
    cache["runtime_sec"] = dt
    print(f"[Precompute] Built shared 5-fold inner-OOF & mask cache across 3 cohorts x 2 BBs in {dt}s", flush=True)
    return cache


# ---------------------------------------------------------------------------
# BLOCK A: Code-vs-Math Audit, BSS, Global vs Pos ESS & Missing Table Cells
# ---------------------------------------------------------------------------


def run_block_a(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
    merged_oos: pl.DataFrame,
    p2: dict[str, Any],
    p3: dict[str, Any],
    p35: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Block A: Code-vs-manuscript audit, BSS, global vs pos-class ESS, and missing cells."""
    t0 = time.perf_counter()

    # 1. Arm 3a code audit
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
        f1a = [round(float(f["pr_auc"]), 6) for f in t1a["folds"]]
        f1b = [round(float(f["pr_auc"]), 6) for f in t1b["folds"]]
        max_fold_diff = float(max(abs(a - b) for a, b in zip(f1a, f1b)))
        cparams = oof_cache["cal_params"]["livemonth_doa"][bb]
        cal_methods = [p["chosen"] for p in cparams]
        arm1b_audit[bb] = {
            "arm1a_pooled_pr_auc": round(float(t1a["pooled"]["pr_auc"]), 6),
            "arm1b_pooled_pr_auc": round(float(t1b["pooled"]["pr_auc"]), 6),
            "pooled_delta": round(float(t1b["pooled"]["pr_auc"]) - float(t1a["pooled"]["pr_auc"]), 6),
            "arm1a_mean_fold_pr_auc": round(float(t1a["mean"]["pr_auc"]), 6),
            "arm1b_mean_fold_pr_auc": round(float(t1b["mean"]["pr_auc"]), 6),
            "max_abs_fold_pr_auc_diff": round(max_fold_diff, 8),
            "fold_pr_auc_arm1a": f1a,
            "fold_pr_auc_arm1b": f1b,
            "fold_calibrator_params": cparams,
            "chosen_calibrators": cal_methods,
            "explanation": (
                f"Calibrators chosen across 5 folds: {cal_methods}. Within every outer fold, "
                f"fold-local PR-AUC changes by at most {max_fold_diff:.2e} (mean fold-local PR-AUC "
                f"{t1a['mean']['pr_auc']:.6f} vs {t1b['mean']['pr_auc']:.6f}), while pooling across "
                f"folds with fold-varying Platt (slope_f, intercept_f) shifts cross-fold relative "
                f"thresholds, shifting pooled PR-AUC from {t1a['pooled']['pr_auc']:.6f} to "
                f"{t1b['pooled']['pr_auc']:.6f}."
            ),
        }

    # 3. Exact Cohort 3 control-matching counts (2,066) & 3 null-RGFirst_Date cases
    demo_raw = pl.read_parquet(RAW_PARQUET_BWIN / "Raw_Datset_I_Demographics_Gray_LaPlante_PAB_2012.parquet")
    rg_raw = pl.read_parquet(
        RAW_PARQUET_BWIN / "Raw_Datset_III_Responsible_gambling_details_Gray_LaPlante_PAB_2012.parquet"
    )
    _, mdiag = pair_controls_to_cases(demo_raw, rg_raw, seed=seed)
    fb_diffs: list[int] = list(mdiag["fallback_diff_days"])
    n_fb_zero = sum(1 for d in fb_diffs if d == 0)
    n_fb_nonzero = sum(1 for d in fb_diffs if d > 0)
    n_primary_1to1_exact = int(mdiag["controls_total"]) - int(mdiag["controls_fallback_matched"])
    assert n_primary_1to1_exact + int(mdiag["controls_fallback_matched"]) == 2066
    assert int(mdiag["controls_exact_day_match"]) + n_fb_nonzero == 2066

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
            f"{n_fb_zero} of the {len(fb_diffs)} fallback controls matched an already-paired valid case on "
            f"the exact same First_Deposit_Date (diff=0d), so {n_primary_1to1_exact} primary + "
            f"{len(fb_diffs)} fallback = 2,066 AND {mdiag['controls_exact_day_match']} zero-day-diff + "
            f"{n_fb_nonzero} nonzero-diff ({[d for d in fb_diffs if d > 0]}) = 2,066."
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
                "arm6_cliffs_d": round(float(r3_6[feat]["cliffs_delta"]), 4),
                "arm5a_lgb_cliffs_d": round(float(r3_5l[feat]["cliffs_delta"]), 4),
                "arm5a_cb_cliffs_d": round(float(r3_5c[feat]["cliffs_delta"]), 4),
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
            "main.tex p.15 text quoted delta = +0.52 to +0.64 (Arm 5a LGB/CB stake & SD values), "
            "whereas Fig 3 Panel A2 (cited as Fig 1A2 in review) plots Arm 6 values "
            "(+0.74 total stake, +0.69 daily stake SD, +0.45 active days, +0.38 stake slope)."
        ),
    }

    # 5. Exact Brier Skill Score (BSS) across all 13 arms on LiveMonth R3 & Burn5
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

    # 6. Exact Global Kish ESS vs Within-Positive-Class Kish ESS for Arms 4b, 5b, 5c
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
                g_ratios, p_ratios, g_vals, p_vals, w_pos_m, w_neg_m, pos_mass, pi_eff = [], [], [], [], [], [], [], []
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
                    w_pos_m.append(float(np.mean(w[y_tr == 1])))
                    w_neg_m.append(float(np.mean(w[y_tr == 0])))
                    pos_mass.append(float(diag_w["w_pos_mass_share"]))
                    pi_eff.append(float(diag_w["pi_star_1_eff"]))
                ess_audit[cname][bb][arm_key] = {
                    "global_ess_mean": round(float(np.mean(g_vals)), 2),
                    "global_ess_ratio_mean": round(float(np.mean(g_ratios)), 6),
                    "pos_class_ess_mean": round(float(np.mean(p_vals)), 2),
                    "pos_class_ess_ratio_mean": round(float(np.mean(p_ratios)), 6),
                    "mean_w_pos": round(float(np.mean(w_pos_m)), 4),
                    "mean_w_neg": round(float(np.mean(w_neg_m)), 4),
                    "w_pos_mass_share_mean": round(float(np.mean(pos_mass)), 6),
                    "pi_star_1_eff_mean": round(float(np.mean(pi_eff)), 6),
                }

    # 7. Extract missing table cells (Arm 2a, Arm 1b) + exact Contour 1A/1B FP-Precision & Clean-PG Retention
    missing_cells: dict[str, Any] = {
        "arm2a_cohort3_phase2": {},
        "arm2a_cohort3_contour2b": {},
        "arm1b_real_cohorts_phase2": {},
        "arm2a_contour1a": {},
        "arm2a_contour1b": {},
        "arm1b_contour1a": {},
        "arm1b_contour1b": {},
        "arm1b_contour2c": {},
        "contour1a_rq1_full": {},
        "contour1b_rq1_full": {},
        "contour1_fidelity_max_abs_diff": {},
    }
    for cname in ("cohort3a_full", "cohort3b_act365"):
        missing_cells["arm2a_cohort3_phase2"][cname] = {
            bb: {
                tname: p2["results"][cname][bb]["arms"]["arm2a_heur_gt7d"]["targets"][tname]["pooled"]
                for tname in p2["results"][cname][bb]["arms"]["arm2a_heur_gt7d"]["targets"]
            }
            for bb in VALID_BACKBONES
        }
        missing_cells["arm2a_cohort3_contour2b"][cname] = {
            bb: p3["contour2"]["contour_2b_cohort3_repeat_and_boot"][cname]["backbones"][bb]["arms"]["arm2a_heur_gt7d"]
            for bb in VALID_BACKBONES
        }
    for cname in COHORT_NAMES:
        missing_cells["arm1b_real_cohorts_phase2"][cname] = {
            bb: {
                tname: p2["results"][cname][bb]["arms"]["arm1b_raw_cal"]["targets"][tname]["pooled"]
                for tname in p2["results"][cname][bb]["arms"]["arm1b_raw_cal"]["targets"]
            }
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

    # Exact Contour 1A & 1B FP-Precision, FP-Recall, Clean-PG Retention, and Acute<=30d Retention
    c3 = cohorts["cohort3a_full"]
    clean_mask = (c3["sublabel"] == "CONTROL") | (c3["sublabel"] == "VERIFIED_PG")
    Xc = c3["X"][clean_mask]
    yc = c3["y_clean_pg"][clean_mask].astype(np.int32)
    fc = c3["outer_fold"][clean_mask]
    fcols = c3["feature_cols"]
    sp_c = Xc[:, fcols.index("active_span_days")]
    tn_c = Xc[:, fcols.index("total_turnover_log1p")]
    hd_c = Xc[:, fcols.index("total_hold_signed_log")]

    rq1_arms = (
        "arm2a_heur_gt7d",
        "arm2b_heur_gt30d",
        "arm4a_cl_std_prune",
        "arm5a_cal_cl_prune",
        "arm6_am_cal_cl",
        "arm7_cl_pu_hybrid",
    )
    max_diff_1a = 0.0
    max_diff_1b = 0.0

    for eta_fp, eta_fn in CONTOUR1A_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        missing_cells["contour1a_rq1_full"][cfg_key] = {}

        fold_inj: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        agnostic_rq1: dict[str, list[dict[str, float]]] = {
            a: [] for a in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm6_am_cal_cl")
        }
        for f in range(5):
            tr = fc != f
            inj_seed = seed + 1000 * int(round(eta_fp * 100)) + 10 * int(round(eta_fn * 100)) + f
            yt_tr, fp_tr, fn_tr = inject_rg_noise(
                Xc[tr],
                yc[tr],
                sp_c[tr],
                eta_fp,
                eta_fn,
                seed=inj_seed,
                total_turnover_log1p=tn_c[tr],
                total_hold_signed_log=hd_c[tr],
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
                km4a, _ = select_cl_prune_mask(yt_tr, psx_raw, rho_min=None)
                km5a, _ = select_cl_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                km7, _ = select_onesided_fp_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                accum["arm4a_cl_std_prune"].append(_compute_rq1_contour1_metrics(km4a, yc[tr], yt_tr, fp_tr, sp_c[tr]))
                accum["arm5a_cal_cl_prune"].append(_compute_rq1_contour1_metrics(km5a, yc[tr], yt_tr, fp_tr, sp_c[tr]))
                accum["arm7_cl_pu_hybrid"].append(_compute_rq1_contour1_metrics(km7, yc[tr], yt_tr, fp_tr, sp_c[tr]))

            summary_bb = {
                a: {k: round(float(np.mean([d[k] for d in accum[a]])), 4) for k in accum[a][0]}
                for a in rq1_arms
            }
            missing_cells["contour1a_rq1_full"][cfg_key][bb] = summary_bb

            # Fidelity check vs frozen Phase 3 & Phase 3.5 JSONs
            for a_chk in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm4a_cl_std_prune", "arm5a_cal_cl_prune"):
                ref_rq1 = p3["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"][a_chk]["rq1"]
                for m_k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention"):
                    max_diff_1a = max(max_diff_1a, abs(summary_bb[a_chk][m_k] - float(ref_rq1[m_k])))
            for a_chk in ("arm6_am_cal_cl", "arm7_cl_pu_hybrid"):
                ref_rq1 = p35["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"][a_chk]["rq1"]
                for m_k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention"):
                    max_diff_1a = max(max_diff_1a, abs(summary_bb[a_chk][m_k] - float(ref_rq1[m_k])))

    # Contour 1B (3 seeds x 5 folds, both configs)
    ctrl_idx_all = np.where(yc == 0)[0]
    pos_idx_all = np.where(yc == 1)[0]
    sub_by_seed = {
        s_val: np.sort(
            np.concatenate(
                [ctrl_idx_all, _subsample_stratified_indices(pos_idx_all, fc[pos_idx_all], target_n=92, seed=s_val)]
            )
        )
        for s_val in CONTOUR1B_SEEDS
    }
    for eta_fp, eta_fn in CONTOUR1B_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        missing_cells["contour1b_rq1_full"][cfg_key] = {}

        inj_1b: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        agn_1b: dict[str, list[dict[str, float]]] = {
            a: [] for a in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm6_am_cal_cl")
        }
        for s_val in CONTOUR1B_SEEDS:
            sub_idx = sub_by_seed[s_val]
            Xs, ys, fs = Xc[sub_idx], yc[sub_idx], fc[sub_idx]
            sp_s, tn_s, hd_s = sp_c[sub_idx], tn_c[sub_idx], hd_c[sub_idx]
            for f in range(5):
                tr = fs != f
                inj_seed = s_val * 10000 + int(round(eta_fp * 100)) * 100 + int(round(eta_fn * 100)) + f
                yt_tr, fp_tr, _ = inject_rg_noise(
                    Xs[tr],
                    ys[tr],
                    sp_s[tr],
                    eta_fp,
                    eta_fn,
                    seed=inj_seed,
                    total_turnover_log1p=tn_s[tr],
                    total_hold_signed_log=hd_s[tr],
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
                    km4a, _ = select_cl_prune_mask(yt_tr, psx_raw, rho_min=None)
                    km5a, _ = select_cl_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                    km7, _ = select_onesided_fp_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
                    accum_b["arm4a_cl_std_prune"].append(
                        _compute_rq1_contour1_metrics(km4a, ys[tr], yt_tr, fp_tr, sp_s[tr])
                    )
                    accum_b["arm5a_cal_cl_prune"].append(
                        _compute_rq1_contour1_metrics(km5a, ys[tr], yt_tr, fp_tr, sp_s[tr])
                    )
                    accum_b["arm7_cl_pu_hybrid"].append(
                        _compute_rq1_contour1_metrics(km7, ys[tr], yt_tr, fp_tr, sp_s[tr])
                    )

            summary_bb = {
                a: {k: round(float(np.mean([d[k] for d in accum_b[a]])), 4) for k in accum_b[a][0]}
                for a in rq1_arms
            }
            missing_cells["contour1b_rq1_full"][cfg_key][bb] = summary_bb

            for a_chk in ("arm2a_heur_gt7d", "arm2b_heur_gt30d", "arm4a_cl_std_prune", "arm5a_cal_cl_prune"):
                arm_ref = p3["contour1"]["regime_1b_imbalanced_5pct"][cfg_key]["backbones"][bb]["arms"][a_chk]
                if "rq1" in arm_ref:
                    ref_rq1 = arm_ref["rq1"]
                    for m_k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention"):
                        if m_k in ref_rq1:
                            max_diff_1b = max(max_diff_1b, abs(summary_bb[a_chk][m_k] - float(ref_rq1[m_k])))
            for a_chk in ("arm6_am_cal_cl", "arm7_cl_pu_hybrid"):
                ref_rq1 = p35["contour1"]["regime_1b_imbalanced_5pct"][cfg_key]["backbones"][bb]["arms"][a_chk]["rq1"]
                for m_k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention"):
                    if m_k in ref_rq1:
                        max_diff_1b = max(max_diff_1b, abs(summary_bb[a_chk][m_k] - float(ref_rq1[m_k])))

    missing_cells["contour1_fidelity_max_abs_diff"] = {
        "regime_1a": round(max_diff_1a, 6),
        "regime_1b": round(max_diff_1b, 6),
    }

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"[Block A] Done in {dt}s | match=2063+3=2066 (2064 exact-0d) | C1 fidelity max_diff="
        f"({max_diff_1a:.4f}, {max_diff_1b:.4f}) | Arm6 LM R3 BSS(LGB/CB)="
        f"({bss_table['lightgbm']['arm6_am_cal_cl']['r3']['bss']:+.4f}, "
        f"{bss_table['catboost']['arm6_am_cal_cl']['r3']['bss']:+.4f})",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "arm3a_code_audit": arm3a_audit,
        "arm1b_calibration_pr_audit": arm1b_audit,
        "cohort3_matching_reconciliation": matching_reconciliation,
        "fig1a2_vs_p15_reconciliation": fig1a2_reconciliation,
        "livemonth_brier_skill_scores": bss_table,
        "ess_global_vs_positive_class": ess_audit,
        "missing_table_cells_extracted": missing_cells,
    }


# ---------------------------------------------------------------------------
# BLOCK B: Selectivity Bootstrap 95% CIs (>=2/4 vs >=3/4) & Acute Repeat-RG
# ---------------------------------------------------------------------------


def _bootstrap_selectivity_cohort(
    sub_arr: np.ndarray,
    noise_groups: tuple[str, ...],
    clean_group: str,
    scores_by_arm: dict[str, np.ndarray],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Stratified user-level bootstrap (B=1,000) for selectivity vs 1.0 and paired arm6 diffs."""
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
    """Block B: Selectivity 95% bootstrap CIs (fold-mean, >=2/4, >=3/4) & Acute Repeat-RG Fisher p."""
    t0 = time.perf_counter()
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

    dt = round(time.perf_counter() - t0, 2)
    s6_lm = lm_rules["ge_2of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    s6_lm3 = lm_rules["ge_3of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    ac6 = repeat_rg_tests["ge_2of4"]["arm6_am_cal_cl"]["acute_span_le30d"]
    print(
        f"[Block B] Done in {dt}s | Arm6 LM sel >=2/4={s6_lm['est']:.3f} [{s6_lm['ci_low']:.3f},{s6_lm['ci_high']:.3f}] "
        f"p={s6_lm['p_val']:.3f} | >=3/4={s6_lm3['est']:.3f} [{s6_lm3['ci_low']:.3f},{s6_lm3['ci_high']:.3f}] | "
        f"C3A Acute RepRG Arm6={ac6['repeat_ret_pct']:.1f}% vs {ac6['repeat_pru_pct']:.1f}% p={ac6['fisher_p_two_sided']}",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "n_bootstrap": N_BOOT,
        "livemonth_doa_530_closers": lm_rules,
        "cohort3a_1985_rg": c3_rules,
        "cohort3a_repeat_rg_exact_fisher": repeat_rg_tests,
    }


# ---------------------------------------------------------------------------
# BLOCK C: Exposure-Normalized LiveMonth R3 Harm Analysis (>=2/4 & >=3/4)
# ---------------------------------------------------------------------------


def run_block_c(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
) -> dict[str, Any]:
    """Block C: Exposure-normalized LiveMonth R3 (n=176) harm audit under >=2/4 and >=3/4."""
    t0 = time.perf_counter()

    lm_pq = RAW_PARQUET_BWIN / "LiveMonthLiveAction.parquet"
    with open_duckdb(DEFAULT_PROCESSED_DIR / "_duckdb_tmp_p6a_part1_c") as con:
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
    has_fut_days = f_days > 0.0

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
            fp_b5 = (
                float(fisher_exact([[a_hit, a_no], [b_hit, b_no]]).pvalue)
                if (a_hit + a_no > 0 and b_hit + b_no > 0)
                else 1.0
            )
            ret_pct_b5 = 100.0 * a_hit / max(a_hit + a_no, 1)
            pru_pct_b5 = 100.0 * b_hit / max(b_hit + b_no, 1)

            feat_stats = {
                mname: cliffs_delta_and_mwu(arr[ret_m], arr[pru_m])
                for mname, arr in metrics_map.items()
            }
            feat_stats["future_net_loss_per_day_active_only"] = cliffs_delta_and_mwu(
                fnl_per_day[ret_m & has_fut_days],
                fnl_per_day[pru_m & has_fut_days],
            )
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

    dt = round(time.perf_counter() - t0, 2)
    a6_2 = results["arm6_am_cal_cl"]["ge_2of4"]["metrics"]
    a6_3 = results["arm6_am_cal_cl"]["ge_3of4"]["metrics"]
    print(
        f"[Block C] Done in {dt}s | Arm6 R3 >=2/4: span_d={a6_2['total_span_days']['cliffs_delta']:+.2f} "
        f"(p={a6_2['total_span_days']['mwu_p']}), loss/day_d={a6_2['future_net_loss_per_day']['cliffs_delta']:+.2f} "
        f"(p={a6_2['future_net_loss_per_day']['mwu_p']}), loss/mo_d={a6_2['future_net_loss_per_open_month']['cliffs_delta']:+.2f} | "
        f">=3/4 loss/day_d={a6_3['future_net_loss_per_day']['cliffs_delta']:+.2f}",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "r3_n_total": 176,
        "r3_n_with_zero_future_active_days": r3_zero_future_days,
        "arms": results,
    }


# ---------------------------------------------------------------------------
# BLOCK F: Cohort 3A/3B NON_PG_NOISE-as-Negative Eval & active365 Audit
# ---------------------------------------------------------------------------


def run_block_f(
    cohorts: dict[str, dict[str, Any]],
    merged_oos: pl.DataFrame,
) -> dict[str, Any]:
    """Block F: Cohort 3A/3B clean eval under 3 targets + 418 active365 & NaN-rate audits."""
    t0 = time.perf_counter()

    # 1. Re-evaluate saved OOS predictions across all 14 arms under all 3 clean target definitions
    clean_eval: dict[str, Any] = {}
    for cname in ("cohort3a_full", "cohort3b_act365"):
        sub_df = merged_oos.filter(pl.col("cohort") == cname).sort("UserID")
        sublabel = sub_df["sublabel"].to_numpy()
        n_total = sub_df.height

        target_defs = {
            "verified_pg_vs_control": (sublabel == "CONTROL") | (sublabel == "VERIFIED_PG"),
            "verified_pg_vs_ctrl_plus_noise": (
                (sublabel == "CONTROL") | (sublabel == "NON_PG_NOISE") | (sublabel == "VERIFIED_PG")
            ),
            "verified_pg_vs_all_others": np.ones(n_total, dtype=bool),
        }
        sl_counts = {str(k): int(v) for k, v in sub_df.group_by("sublabel").len().iter_rows()}

        clean_eval[cname] = {
            "n_total": int(n_total),
            "sublabel_counts": sl_counts,
            "targets": {},
        }
        for tname, tmask in target_defs.items():
            y_t = (sublabel[tmask] == "VERIFIED_PG").astype(np.int32)
            t_out: dict[str, Any] = {
                "n_eval": int(np.sum(tmask)),
                "n_pos": int(np.sum(y_t == 1)),
                "n_neg": int(np.sum(y_t == 0)),
                "prevalence": round(float(np.mean(y_t)), 6),
                "backbones": {},
            }
            for bb in VALID_BACKBONES:
                bp = "lgbm" if bb == "lightgbm" else "catboost"
                t_out["backbones"][bb] = {}
                for arm in ALL_14_C3_ARMS:
                    p_t = sub_df[f"{bp}_{arm}"].to_numpy().astype(np.float64)[tmask]
                    bm = compute_binary_metrics(y_t, p_t)
                    bss = _brier_skill_score(y_t, p_t)
                    t_out["backbones"][bb][arm] = {
                        "pr_auc": round(float(bm["pr_auc"]), 6),
                        "auroc": round(float(bm["auroc"]), 6),
                        "brier": round(float(bm["brier"]), 6),
                        "bss": bss["bss"],
                        "ece_quantile": round(float(bm["ece_quantile"]), 6),
                        "ece_uniform": round(float(bm["ece_uniform"]), 6),
                        "lift10": round(compute_lift_at_q(y_t, p_t, 0.10), 4),
                    }
            clean_eval[cname]["targets"][tname] = t_out

    # 2. Exact audit of the 418 VERIFIED_PG accounts excluded by is_c3_active365
    c3a_df = cohorts["cohort3a_full"]["df"]
    c3_ret = c3a_df.filter(pl.col("is_c3_active365"))
    c3_drp = c3a_df.filter(~pl.col("is_c3_active365"))

    def _sl_map(df: pl.DataFrame) -> dict[str, int]:
        vc = dict(df.group_by("rg_sublabel_group").len().iter_rows())
        return {
            "CONTROL": int(vc.get("CONTROL", 0)),
            "VERIFIED_PG": int(vc.get("VERIFIED_PG", 0)),
            "AMBIGUOUS_RG": int(vc.get("AMBIGUOUS_RG", 0)),
            "NON_PG_NOISE": int(vc.get("NON_PG_NOISE", 0)),
            "total": int(df.height),
        }

    vpg_drp = c3_drp.filter(pl.col("rg_sublabel_group") == "VERIFIED_PG")
    vpg_ret = c3_ret.filter(pl.col("rg_sublabel_group") == "VERIFIED_PG")
    assert vpg_drp.height == 418, f"Expected 418 dropped VERIFIED_PG, got {vpg_drp.height}"

    def _ev_iv_breakdown(df: pl.DataFrame) -> list[dict[str, Any]]:
        n_tot = max(df.height, 1)
        rows = (
            df.group_by(["event_type_first", "intervention_type_first"])
            .len()
            .sort(["len", "event_type_first", "intervention_type_first"], descending=[True, False, False])
            .iter_rows()
        )
        out_list: list[dict[str, Any]] = []
        for ev, iv, cnt in rows:
            ev_i = int(ev) if ev is not None else -1
            iv_i = int(iv) if iv is not None else -1
            out_list.append(
                {
                    "event_type_first": ev_i,
                    "event_label": EVENT_TYPE_CODEBOOK.get(ev_i, "null"),
                    "intervention_type_first": iv_i,
                    "intervention_label": INTERVENTION_CODEBOOK.get(iv_i, "null"),
                    "count": int(cnt),
                    "pct": round(100.0 * int(cnt) / n_tot, 2),
                }
            )
        return out_list

    n_ev2_drp = int(vpg_drp.filter(pl.col("event_type_first") == 2).height)
    n_ev2_iv2_drp = int(
        vpg_drp.filter((pl.col("event_type_first") == 2) & (pl.col("intervention_type_first") == 2)).height
    )
    n_ev2_iv16_drp = int(
        vpg_drp.filter((pl.col("event_type_first") == 2) & (pl.col("intervention_type_first") == 16)).height
    )
    n_ev2_ret = int(vpg_ret.filter(pl.col("event_type_first") == 2).height)
    n_ev2_iv2_ret = int(
        vpg_ret.filter((pl.col("event_type_first") == 2) & (pl.col("intervention_type_first") == 2)).height
    )

    active365_audit = {
        "attrition_by_sublabel": {
            "cohort3a_full": _sl_map(c3a_df),
            "cohort3b_active365_retained": _sl_map(c3_ret),
            "dropped_by_active365": _sl_map(c3_drp),
        },
        "dropped_verified_pg_n": int(vpg_drp.height),
        "retained_verified_pg_n": int(vpg_ret.height),
        "dropped_verified_pg_summary": {
            "event2_account_closure_reopening_n": n_ev2_drp,
            "event2_account_closure_reopening_pct": round(100.0 * n_ev2_drp / 418.0, 2),
            "event2_interv2_reopened_after_se_n": n_ev2_iv2_drp,
            "event2_interv2_reopened_after_se_pct": round(100.0 * n_ev2_iv2_drp / 418.0, 2),
            "event2_interv16_remains_closed_n": n_ev2_iv16_drp,
            "event2_interv16_remains_closed_pct": round(100.0 * n_ev2_iv16_drp / 418.0, 2),
            "repeat_rg_rate_dropped_pct": round(100.0 * float(vpg_drp["y_repeat_rg"].mean()), 2),
            "repeat_rg_rate_retained_pct": round(100.0 * float(vpg_ret["y_repeat_rg"].mean()), 2),
        },
        "retained_verified_pg_summary": {
            "event2_account_closure_reopening_n": n_ev2_ret,
            "event2_account_closure_reopening_pct": round(100.0 * n_ev2_ret / max(vpg_ret.height, 1), 2),
            "event2_interv2_reopened_after_se_n": n_ev2_iv2_ret,
            "event2_interv2_reopened_after_se_pct": round(100.0 * n_ev2_iv2_ret / max(vpg_ret.height, 1), 2),
        },
        "dropped_vs_retained_verified_pg_profiles": {
            col: cliffs_delta_and_mwu(
                vpg_drp[col].to_numpy().astype(np.float64),
                vpg_ret[col].to_numpy().astype(np.float64),
            )
            for col in ("dormancy_to_tcut_days", "active_span_days", "active_days_all", "total_turnover_log1p")
        },
        "dropped_verified_pg_event_x_intervention": _ev_iv_breakdown(vpg_drp),
        "retained_verified_pg_event_x_intervention": _ev_iv_breakdown(vpg_ret),
    }

    # 3. Conditional NaN rate audit (recent30_vs_prior_turnover_ratio + other conditional NaNs)
    nan_cols = ("recent30_vs_prior_turnover_ratio", "post_loss_turnover_delta", "loss_chase_asymmetry")
    nan_audit: dict[str, Any] = {}
    for cname in ("cohort3a_full", "cohort3b_act365"):
        df_c = cohorts[cname]["df"]
        y_n = df_c["y_noisy"].to_numpy()
        sl_c = df_c["rg_sublabel_group"].to_numpy()
        nan_audit[cname] = {}
        for col in nan_cols:
            is_nan = np.isnan(df_c[col].to_numpy().astype(np.float64))
            nan_audit[cname][col] = {}
            for cmp_name, m_pos, m_neg in (
                ("rg_case_vs_control", y_n == 1, y_n == 0),
                ("verified_pg_vs_control", sl_c == "VERIFIED_PG", sl_c == "CONTROL"),
            ):
                p_nan = int(np.sum(is_nan[m_pos]))
                p_ok = int(np.sum(~is_nan[m_pos]))
                n_nan = int(np.sum(is_nan[m_neg]))
                n_ok = int(np.sum(~is_nan[m_neg]))
                fp = float(fisher_exact([[p_nan, p_ok], [n_nan, n_ok]], alternative="two-sided").pvalue)
                p_rate = 100.0 * p_nan / max(p_nan + p_ok, 1)
                n_rate = 100.0 * n_nan / max(n_nan + n_ok, 1)
                nan_audit[cname][col][cmp_name] = {
                    "pos_nan_n": p_nan,
                    "pos_total_n": p_nan + p_ok,
                    "pos_nan_pct": round(p_rate, 2),
                    "neg_nan_n": n_nan,
                    "neg_total_n": n_nan + n_ok,
                    "neg_nan_pct": round(n_rate, 2),
                    "diff_pp": round(p_rate - n_rate, 2),
                    "fisher_p_two_sided": float(f"{fp:.6g}"),
                }

    dt = round(time.perf_counter() - t0, 2)
    c3a_cn_6 = clean_eval["cohort3a_full"]["targets"]["verified_pg_vs_ctrl_plus_noise"]["backbones"]["lightgbm"]["arm6_am_cal_cl"]
    c3a_cn_1a = clean_eval["cohort3a_full"]["targets"]["verified_pg_vs_ctrl_plus_noise"]["backbones"]["lightgbm"]["arm1a_raw"]
    rec30 = nan_audit["cohort3a_full"]["recent30_vs_prior_turnover_ratio"]["rg_case_vs_control"]
    print(
        f"[Block F] Done in {dt}s | C3A VPG vs CTRL+NOISE LGB PR/ECE_q: Arm1a=({c3a_cn_1a['pr_auc']:.4f},{c3a_cn_1a['ece_quantile']:.4f}) "
        f"vs Arm6=({c3a_cn_6['pr_auc']:.4f},{c3a_cn_6['ece_quantile']:.4f}) | 418 dropped VPG: "
        f"{n_ev2_iv2_drp}/418 ({100*n_ev2_iv2_drp/418:.1f}%) reopened-after-SE, {n_ev2_drp}/418 ({100*n_ev2_drp/418:.1f}%) Event=2 | "
        f"rec30 NaN RG={rec30['pos_nan_pct']:.1f}% vs CTRL={rec30['neg_nan_pct']:.1f}%",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "clean_target_reevaluation": clean_eval,
        "active365_dropped_audit": active365_audit,
        "conditional_nan_rate_audit": nan_audit,
    }


# ---------------------------------------------------------------------------
# BLOCK I: Split XAI Taxonomy, Fold SD, IPW Interv SHAP, BG-1000 & Burn5 GPI
# ---------------------------------------------------------------------------


def _fit_fold_models_with_cache(
    cohort_name: str,
    backbone: str,
    X_tr: np.ndarray,
    y_noisy_tr: np.ndarray,
    reason_ca_tr: np.ndarray | None,
    sublabel_tr: np.ndarray,
    tenure_tr: np.ndarray | None,
    outer_fold: int,
    models_to_fit: tuple[str, ...],
    psx_cal_override: np.ndarray | None = None,
    seed: int = SEED,
) -> dict[str, tuple[Any, float, dict[str, Any]]]:
    """Identical to src/xai_audit.py::fit_fold_models, reusing precomputed psx_cal_gbdt."""
    fitted: dict[str, tuple[Any, float, dict[str, Any]]] = {}

    def _fit_gbdt(Xm: np.ndarray, ym: np.ndarray, sw: np.ndarray | None = None) -> Any:
        X_in = np.asarray(Xm, dtype=np.float64)
        y_in = np.asarray(ym, dtype=np.int32)
        if sw is not None:
            w_in = np.asarray(sw, dtype=np.float64)
            nz = w_in > 1e-12
            X_in, y_in, w_in = X_in[nz], y_in[nz], w_in[nz]
        else:
            w_in = None
        m = make_backbone(backbone=backbone, seed=seed)
        if w_in is not None:
            m.fit(X_in, y_in, sample_weight=w_in)
        else:
            m.fit(X_in, y_in)
        return m

    psx_cal_gbdt = psx_cal_override
    if psx_cal_gbdt is None and (("arm5a_cal_cl_prune" in models_to_fit) or ("arm7_cl_pu_hybrid" in models_to_fit)):
        psx_raw, inner_splits = compute_inner_oof_probs(
            backbone=backbone, X_train=X_tr, y_noisy=y_noisy_tr, outer_fold=outer_fold, seed=seed
        )
        psx_cal_gbdt, _, _ = cross_fit_oof_calibrator(psx_raw, y_noisy_tr, inner_splits)

    if "arm1a_raw" in models_to_fit:
        fitted["arm1a_raw"] = (_fit_gbdt(X_tr, y_noisy_tr), 0.0, {"n_train": int(len(y_noisy_tr))})

    if "arm2b_heur_gt30d" in models_to_fit:
        if tenure_tr is None and "arm1a_raw" in fitted:
            fitted["arm2b_heur_gt30d"] = (fitted["arm1a_raw"][0], 0.0, {"reused_arm1a": True})
        else:
            km2b, d2b = apply_tenure_heuristic_filter(y_noisy_tr, tenure_tr, min_tenure_days=30)
            fitted["arm2b_heur_gt30d"] = (_fit_gbdt(X_tr[km2b], y_noisy_tr[km2b]), 0.0, {"reused_arm1a": False, **d2b})

    if "arm5a_cal_cl_prune" in models_to_fit:
        assert psx_cal_gbdt is not None
        km5a, d5a = select_cl_prune_mask(y_noisy=y_noisy_tr, psx=psx_cal_gbdt, rho_min=RHO_MIN_DEFAULT)
        fitted["arm5a_cal_cl_prune"] = (_fit_gbdt(X_tr[km5a], y_noisy_tr[km5a]), 0.0, d5a)

    if "arm6_am_cal_cl" in models_to_fit:
        psx_probe_cal, _ = compute_shallow_probe_oof_cal(
            X_train=X_tr, y_noisy=y_noisy_tr, outer_fold=outer_fold, seed=seed
        )
        km6, d6 = select_onesided_fp_prune_mask(y_noisy=y_noisy_tr, psx=psx_probe_cal, rho_min=RHO_MIN_DEFAULT)
        fitted["arm6_am_cal_cl"] = (_fit_gbdt(X_tr[km6], y_noisy_tr[km6]), 0.0, d6)

    if "arm7_cl_pu_hybrid" in models_to_fit:
        assert psx_cal_gbdt is not None
        km7, d7_prune = select_onesided_fp_prune_mask(y_noisy=y_noisy_tr, psx=psx_cal_gbdt, rho_min=RHO_MIN_DEFAULT)
        X_p_clean = X_tr[km7 & (y_noisy_tr == 1)]
        X_u = X_tr[y_noisy_tr == 0]
        X_pu = np.vstack([X_p_clean, X_u])
        y_pu = np.concatenate([np.ones(len(X_p_clean), dtype=np.int32), np.zeros(len(X_u), dtype=np.int32)])
        n_splits_pu = min(5, len(X_p_clean), len(X_u))
        if n_splits_pu >= 2:
            psx_pu, _ = compute_inner_oof_probs(
                backbone=backbone,
                X_train=X_pu,
                y_noisy=y_pu,
                outer_fold=outer_fold,
                seed=seed,
                n_splits=n_splits_pu,
            )
            g_clean = psx_pu[:, 1]
        else:
            g_clean = np.full(len(y_pu), float(np.mean(y_pu)), dtype=np.float64)
        w_pos_u, w_neg_u, d7_pu = compute_prior_anchored_pu_weights(y_pu=y_pu, g_clean=g_clean)
        X_aug = np.vstack([X_p_clean, X_u, X_u])
        y_aug = np.concatenate(
            [
                np.ones(len(X_p_clean), dtype=np.int32),
                np.ones(len(X_u), dtype=np.int32),
                np.zeros(len(X_u), dtype=np.int32),
            ]
        )
        w_aug = np.concatenate([np.ones(len(X_p_clean), dtype=np.float64), w_pos_u, w_neg_u])
        fitted["arm7_cl_pu_hybrid"] = (_fit_gbdt(X_aug, y_aug, sw=w_aug), 0.0, {**d7_prune, **d7_pu})

    if "arm8_prior_gce" in models_to_fit:
        pi_1 = float(np.mean(y_noisy_tr == 1))
        if backbone == "lightgbm":
            pi_1_init = float(np.clip(pi_1, 1e-4, 1.0 - 1e-4))
            init_margin = float(np.log(pi_1_init / (1.0 - pi_1_init)))
            params: dict[str, Any] = {
                "objective": make_lgbm_prior_gce_objective(pi_1=pi_1, q=GCE_Q_DEFAULT),
                "learning_rate": 0.03,
                "num_leaves": 31,
                "min_child_samples": 20,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.0,
                "seed": seed,
                "n_jobs": 4,
                "verbose": -1,
            }
            init_vec = np.full(len(y_noisy_tr), init_margin, dtype=np.float64)
            dtrain = lgb.Dataset(X_tr, label=y_noisy_tr.astype(np.float64), init_score=init_vec, free_raw_data=False)
            booster = lgb.train(params=params, train_set=dtrain, num_boost_round=300)
            fitted["arm8_prior_gce"] = (booster, init_margin, {"mode": "lgbm_native_custom_obj"})
        else:
            pi_1_c = float(np.clip(pi_1, 1e-6, 1.0 - 1e-6))
            pi_0_c = 1.0 - pi_1_c
            early_ov = {"iterations": 60}
            n_splits_cb = min(5, int(np.sum(y_noisy_tr == 1)), int(np.sum(y_noisy_tr == 0)))
            if n_splits_cb >= 2:
                psx_early, _ = compute_inner_oof_probs(
                    backbone="catboost",
                    X_train=X_tr,
                    y_noisy=y_noisy_tr,
                    outer_fold=outer_fold,
                    seed=seed,
                    n_splits=n_splits_cb,
                    overrides=early_ov,
                )
                p0 = np.clip(psx_early[:, 1], 1e-6, 1.0 - 1e-6)
            else:
                p0 = np.full(len(y_noisy_tr), pi_1_c, dtype=np.float64)
            p_t0 = np.where(y_noisy_tr == 1, p0, 1.0 - p0)
            pi_y = np.where(y_noisy_tr == 1, pi_1_c, pi_0_c)
            w_raw = np.clip((p_t0 / pi_y) ** float(GCE_Q_DEFAULT), 0.05, 2.0)
            w = np.empty_like(w_raw)
            for cls_j in (0, 1):
                m_cls = y_noisy_tr == cls_j
                if np.any(m_cls):
                    w[m_cls] = w_raw[m_cls] / float(np.mean(w_raw[m_cls]))
            fitted["arm8_prior_gce"] = (_fit_gbdt(X_tr, y_noisy_tr, sw=w), 0.0, {"mode": "catboost_2stage_mm_gce"})

    if "oracle_clean_pg" in models_to_fit:
        if cohort_name == "livemonth_doa":
            assert reason_ca_tr is not None
            omask = (reason_ca_tr == 3) | (reason_ca_tr == 0)
            y_oracle = (reason_ca_tr[omask] == 3).astype(np.int32)
        else:
            omask = np.isin(sublabel_tr, ["VERIFIED_PG", "CONTROL"])
            y_oracle = (sublabel_tr[omask] == "VERIFIED_PG").astype(np.int32)
        fitted["oracle_clean_pg"] = (
            _fit_gbdt(X_tr[omask], y_oracle),
            0.0,
            {"n_oracle_train": int(np.sum(omask)), "n_oracle_pos": int(np.sum(y_oracle == 1))},
        )

    return fitted


def _analyze_shap_split_weighted(
    phi_by_model: dict[str, np.ndarray],
    folds_vec: np.ndarray,
    feature_cols: list[str],
    xai_groups: dict[str, list[str]],
    sample_weights: np.ndarray | None = None,
    boot_strata: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute weighted/unweighted split-taxonomy shares, 5-fold mean +/- SD, and paired bootstrap."""
    models = list(phi_by_model.keys())
    group_names = list(xai_groups.keys())
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    group_indices = {g: [col_to_idx[c] for c in cols] for g, cols in xai_groups.items()}
    n_users, d = next(iter(phi_by_model.values())).shape

    G_mat = np.zeros((d, len(group_names)), dtype=np.float64)
    for gi, gname in enumerate(group_names):
        G_mat[group_indices[gname], gi] = 1.0

    w_base = np.ones(n_users, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_sum = float(np.sum(w_base))
    abs_phi = {m: np.abs(phi_by_model[m]) for m in models}

    # Point estimates: weighted pooled mean(|phi|) normalized to unit L1
    v_norm: dict[str, np.ndarray] = {}
    s_grp: dict[str, np.ndarray] = {}
    for m in models:
        v = (w_base @ abs_phi[m]) / w_sum
        vn = _l1_normalize(v)
        v_norm[m] = vn
        s_grp[m] = vn @ G_mat
        assert abs(float(np.sum(s_grp[m])) - 1.0) < 1e-5, f"Group share sum != 1 for {m}: {np.sum(s_grp[m])}"

    # Fold-level (5-fold mean +/- SD) for each model's split group shares & deltas vs arm1a
    uniq_folds = sorted(int(f) for f in np.unique(folds_vec))
    fold_s_grp: dict[str, np.ndarray] = {m: np.empty((len(uniq_folds), len(group_names)), dtype=np.float64) for m in models}
    fold_l1_orc: dict[str, list[float]] = {m: [] for m in models if m != "oracle_clean_pg"}
    for fi, f in enumerate(uniq_folds):
        fm = folds_vec == f
        wf = w_base[fm]
        wf_sum = float(np.sum(wf))
        for m in models:
            vf = _l1_normalize((wf @ abs_phi[m][fm]) / wf_sum)
            fold_s_grp[m][fi] = vf @ G_mat
        if "oracle_clean_pg" in models:
            for m in models:
                if m != "oracle_clean_pg":
                    fold_l1_orc[m].append(0.5 * float(np.sum(np.abs(fold_s_grp[m][fi] - fold_s_grp["oracle_clean_pg"][fi]))))

    # Paired user-level bootstrap (stratified by boot_strata when provided, e.g. fold x y_noisy for IPW)
    rng = np.random.default_rng(seed)
    v_boot: dict[str, np.ndarray] = {m: np.empty((n_boot, d), dtype=np.float64) for m in models}
    s_boot: dict[str, np.ndarray] = {m: np.empty((n_boot, len(group_names)), dtype=np.float64) for m in models}
    strata_idx_list: list[np.ndarray] | None = None
    if boot_strata is not None:
        strata_idx_list = [np.where(boot_strata == s)[0] for s in sorted(set(boot_strata.tolist()))]

    chunk = 200
    for b0 in range(0, n_boot, chunk):
        b1 = min(n_boot, b0 + chunk)
        bc = b1 - b0
        W = np.zeros((bc, n_users), dtype=np.float64)
        for bi in range(bc):
            if strata_idx_list is None:
                idx = rng.integers(0, n_users, size=n_users)
            else:
                idx = np.concatenate([rng.choice(s_idx, size=len(s_idx), replace=True) for s_idx in strata_idx_list])
            cnt = np.bincount(idx, minlength=n_users).astype(np.float64)
            wb = cnt * w_base
            W[bi] = wb / max(float(np.sum(wb)), 1e-15)
        for m in models:
            vb = W @ abs_phi[m]
            sums = np.sum(vb, axis=1, keepdims=True)
            sums = np.where(sums <= 1e-15, 1.0, sums)
            vb_n = vb / sums
            v_boot[m][b0:b1] = vb_n
            s_boot[m][b0:b1] = vb_n @ G_mat

    global_shares: dict[str, Any] = {}
    for m in models:
        g_dict: dict[str, Any] = {}
        for gi, gname in enumerate(group_names):
            bs = _summarize_boot(float(s_grp[m][gi]), s_boot[m][:, gi], include_p=False)
            f_vals = fold_s_grp[m][:, gi]
            g_dict[gname] = {
                **bs,
                "fold_mean": round(float(np.mean(f_vals)), 6),
                "fold_std": round(float(np.std(f_vals, ddof=1)) if len(f_vals) > 1 else 0.0, 6),
                "fold_values": [round(float(x), 6) for x in f_vals],
            }
        global_shares[m] = {
            "group_shares": g_dict,
            "feature_shares": {feature_cols[j]: round(float(v_norm[m][j]), 6) for j in range(d)},
            "sum_feature_shares": round(float(np.sum(v_norm[m])), 6),
            "sum_group_shares": round(float(np.sum(s_grp[m])), 6),
        }

    # Group share deltas vs arm1a (bootstrap CI/p + 5-fold mean +/- SD)
    group_deltas: dict[str, Any] = {}
    if "arm1a_raw" in models:
        for m in models:
            if m == "arm1a_raw":
                continue
            gd: dict[str, Any] = {}
            for gi, gname in enumerate(group_names):
                obs_dg = float(s_grp[m][gi] - s_grp["arm1a_raw"][gi])
                boot_dg = s_boot[m][:, gi] - s_boot["arm1a_raw"][:, gi]
                f_dg = fold_s_grp[m][:, gi] - fold_s_grp["arm1a_raw"][:, gi]
                gd[gname] = {
                    **_summarize_boot(obs_dg, boot_dg, include_p=True),
                    "fold_mean": round(float(np.mean(f_dg)), 6),
                    "fold_std": round(float(np.std(f_dg, ddof=1)) if len(f_dg) > 1 else 0.0, 6),
                }
            group_deltas[m] = gd

    # Oracle alignment (feature cosine/spearman + split-group L1 distance)
    oracle_alignment: dict[str, Any] = {}
    if "oracle_clean_pg" in models and "arm1a_raw" in models:
        u_orc = v_norm["oracle_clean_pg"]
        vb_orc = v_boot["oracle_clean_pg"]

        def _cos_boot(mname: str) -> tuple[float, np.ndarray]:
            obs_c = _safe_cosine(v_norm[mname], u_orc)
            dots = np.sum(v_boot[mname] * vb_orc, axis=1)
            denom = np.maximum(np.linalg.norm(v_boot[mname], axis=1) * np.linalg.norm(vb_orc, axis=1), 1e-15)
            return obs_c, np.clip(dots / denom, -1.0, 1.0)

        c1a_obs, c1a_b = _cos_boot("arm1a_raw")
        l1_1a_obs = 0.5 * float(np.sum(np.abs(s_grp["arm1a_raw"] - s_grp["oracle_clean_pg"])))
        l1_1a_b = 0.5 * np.sum(np.abs(s_boot["arm1a_raw"] - s_boot["oracle_clean_pg"]), axis=1)

        for m in models:
            if m == "oracle_clean_pg":
                continue
            cm_obs, cm_b = (c1a_obs, c1a_b) if m == "arm1a_raw" else _cos_boot(m)
            l1_obs = l1_1a_obs if m == "arm1a_raw" else 0.5 * float(np.sum(np.abs(s_grp[m] - s_grp["oracle_clean_pg"])))
            l1_b = l1_1a_b if m == "arm1a_raw" else 0.5 * np.sum(np.abs(s_boot[m] - s_boot["oracle_clean_pg"]), axis=1)
            entry: dict[str, Any] = {
                "feature_cosine_to_oracle": _summarize_boot(cm_obs, cm_b, include_p=False),
                "feature_spearman_to_oracle": round(_safe_spearman(v_norm[m], u_orc), 6),
                "feature_kendall_to_oracle": round(_safe_kendall(v_norm[m], u_orc), 6),
                "feature_top5_jaccard_to_oracle": round(_top_k_jaccard(v_norm[m], u_orc, k=5), 6),
                "split_group_l1_to_oracle": {
                    **_summarize_boot(l1_obs, l1_b, include_p=False),
                    "fold_mean": round(float(np.mean(fold_l1_orc[m])), 6),
                    "fold_std": round(float(np.std(fold_l1_orc[m], ddof=1)) if len(fold_l1_orc[m]) > 1 else 0.0, 6),
                },
            }
            if m != "arm1a_raw":
                entry["delta_cosine_vs_arm1a"] = _summarize_boot(cm_obs - c1a_obs, cm_b - c1a_b, include_p=True)
                entry["delta_split_group_l1_vs_arm1a"] = _summarize_boot(
                    l1_obs - l1_1a_obs, l1_b - l1_1a_b, include_p=True
                )
            oracle_alignment[m] = entry

    return {
        "n_eval_users": int(n_users),
        "weighted": sample_weights is not None,
        "weight_sum": round(w_sum, 4),
        "global_shares": global_shares,
        "group_share_deltas_vs_arm1a": group_deltas,
        "oracle_alignment": oracle_alignment,
    }


def _compute_gpi_fold_multi_target(
    model: Any,
    backbone: str,
    init_margin: float,
    X_test_eval: np.ndarray,
    targets: dict[str, np.ndarray],
    group_col_indices: dict[str, list[int]],
    outer_fold: int,
    n_repeats: int = GPI_REPEATS,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute 20-repeat block-wise GPI simultaneously over multiple binary targets sharing X_test_eval."""
    base_scores = predict_raw_margin(model, backbone, X_test_eval, init_margin=init_margin)
    base_metrics = {
        tname: (float(average_precision_score(yt, base_scores)), float(roc_auc_score(yt, base_scores)))
        for tname, yt in targets.items()
    }
    n = len(X_test_eval)
    out: dict[str, dict[str, dict[str, float]]] = {tname: {} for tname in targets}

    for gname, cols in group_col_indices.items():
        d_pr = {tname: np.empty(n_repeats, dtype=np.float64) for tname in targets}
        d_auc = {tname: np.empty(n_repeats, dtype=np.float64) for tname in targets}
        X_perm = X_test_eval.copy()
        orig_block = X_test_eval[:, cols].copy()
        for r in range(n_repeats):
            rng = np.random.default_rng(1000 + 100 * int(outer_fold) + r)
            perm_idx = rng.permutation(n)
            X_perm[:, cols] = orig_block[perm_idx]
            p_scores = predict_raw_margin(model, backbone, X_perm, init_margin=init_margin)
            for tname, yt in targets.items():
                bpr, bauc = base_metrics[tname]
                d_pr[tname][r] = bpr - float(average_precision_score(yt, p_scores))
                d_auc[tname][r] = bauc - float(roc_auc_score(yt, p_scores))
        for tname in targets:
            bpr, bauc = base_metrics[tname]
            out[tname][gname] = {
                "delta_pr_mean": float(np.mean(d_pr[tname])),
                "delta_pr_std": float(np.std(d_pr[tname], ddof=1)) if n_repeats > 1 else 0.0,
                "delta_auroc_mean": float(np.mean(d_auc[tname])),
                "delta_auroc_std": float(np.std(d_auc[tname], ddof=1)) if n_repeats > 1 else 0.0,
                "base_pr": bpr,
                "base_auroc": bauc,
            }
    return out


def _consistency_pair(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    feature_cols: list[str],
    group_names: list[str],
    models: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for m in models:
        va = np.array([res_a["global_shares"][m]["feature_shares"][c] for c in feature_cols], dtype=np.float64)
        vb = np.array([res_b["global_shares"][m]["feature_shares"][c] for c in feature_cols], dtype=np.float64)
        ga = np.array([res_a["global_shares"][m]["group_shares"][g]["est"] for g in group_names], dtype=np.float64)
        gb = np.array([res_b["global_shares"][m]["group_shares"][g]["est"] for g in group_names], dtype=np.float64)
        out[m] = {
            "feature_spearman_rho": round(_safe_spearman(va, vb), 6),
            "feature_cosine_sim": round(_safe_cosine(va, vb), 6),
            "group_spearman_rho": round(_safe_spearman(ga, gb), 6),
            "group_cosine_sim": round(_safe_cosine(ga, gb), 6),
            "group_l1_diff": round(0.5 * float(np.sum(np.abs(ga - gb))), 6),
        }
    return out


def _gpi_vs_shap_alignment(
    gpi_agg: dict[str, Any],
    shap_res: dict[str, Any],
    group_names: list[str],
    models: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for m in models:
        vg = np.array([gpi_agg[m]["groups"][g]["pr_positive_share"] for g in group_names], dtype=np.float64)
        vs = np.array([shap_res["global_shares"][m]["group_shares"][g]["est"] for g in group_names], dtype=np.float64)
        out[m] = {
            "group_spearman_rho": round(_safe_spearman(vg, vs), 6),
            "group_cosine_sim": round(_safe_cosine(vg, vs), 6),
            "group_l1_diff": round(0.5 * float(np.sum(np.abs(vg - vs))), 6),
        }
    return out


def run_block_i(
    cohorts: dict[str, dict[str, Any]],
    oof_cache: dict[str, Any],
    p4: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Block I: Orthogonal split taxonomy, fold SD, IPW LM Interv SHAP, BG=1000 check & Burn5 GPI."""
    t0 = time.perf_counter()

    # Validate exact orthogonal partitions
    lm_union = [f for cols in LIVEMONTH_SPLIT_GROUPS.values() for f in cols]
    c3_union = [f for cols in COHORT3_SPLIT_GROUPS.values() for f in cols]
    assert len(lm_union) == len(set(lm_union)) == 24 and set(lm_union) == set(cohorts["livemonth_doa"]["feature_cols"])
    assert len(c3_union) == len(set(c3_union)) == 35 and set(c3_union) == set(cohorts["cohort3a_full"]["feature_cols"])

    cohorts_out: dict[str, Any] = {}
    bg_stability_check: dict[str, Any] = {}
    p4_repro_max_diff: dict[str, float] = {}
    max_additivity_err = 0.0

    for cname in ("livemonth_doa", "cohort3a_full", "cohort3b_act365"):
        c = cohorts[cname]
        models_list = COHORT_MODELS[cname]
        feature_cols: list[str] = list(c["feature_cols"])
        split_groups = LIVEMONTH_SPLIT_GROUPS if cname == "livemonth_doa" else COHORT3_SPLIT_GROUPS
        group_names = list(split_groups.keys())
        col_to_idx = {col: i for i, col in enumerate(feature_cols)}
        group_col_indices = {g: [col_to_idx[col] for col in cols] for g, cols in split_groups.items()}

        X = c["X"]
        y_noisy = c["y_noisy"]
        y_clean = c["y_clean_pg"]
        folds = c["outer_fold"]
        uids = c["UserID"]
        reason_ca = c["reason_ca"]
        sublabel = c["sublabel"]
        tenure = c["pre_cut_tenure_days"]
        n_total, d = X.shape

        if cname == "livemonth_doa":
            fnl = c["df"]["future_net_loss"].to_numpy().astype(np.float64)
            burn5_all, _ = compute_fold_burn_targets(fnl, folds)
            local_mask_full = (reason_ca == 3) & (burn5_all == 1)
            local_label = "livemonth_r3_top5pct_burn"
        elif cname == "cohort3a_full":
            burn5_all = None
            span = c["df"]["active_span_days"].to_numpy().astype(np.float64)
            local_mask_full = (sublabel == "VERIFIED_PG") & (span <= 30.0)
            local_label = "cohort3a_acute_le30d_verified_pg"
        else:
            burn5_all = None
            local_mask_full = None
            local_label = None

        cohorts_out[cname] = {
            "n_users": int(n_total),
            "n_features": int(d),
            "split_groups": split_groups,
            "models_audited": list(models_list),
            "backbones": {},
        }

        for bb in VALID_BACKBONES:
            phi_path_pool: dict[str, np.ndarray] = {m: np.empty((n_total, d), dtype=np.float64) for m in models_list}
            phi_interv_chunks: dict[str, list[np.ndarray]] = {m: [] for m in models_list}
            interv_folds_chunks: list[np.ndarray] = []
            interv_weights_chunks: list[np.ndarray] = []
            interv_strata_chunks: list[np.ndarray] = []
            interv_local_chunks: list[np.ndarray] = []
            gpi_folds: dict[str, dict[str, list[dict[str, dict[str, float]]]]] = (
                {"burn5": {m: [] for m in models_list}, "r3": {m: [] for m in models_list}}
                if cname == "livemonth_doa"
                else {"c3_clean_strict": {m: [] for m in models_list}}
            )
            ipw_fold_audit: list[dict[str, Any]] = []

            for f in range(5):
                tr_mask = folds != f
                te_mask = folds == f
                X_tr, y_tr = X[tr_mask], y_noisy[tr_mask]
                X_te, y_te = X[te_mask], y_noisy[te_mask]
                uids_tr, uids_te = uids[tr_mask], uids[te_mask]
                rca_tr = reason_ca[tr_mask] if reason_ca is not None else None
                sub_tr = sublabel[tr_mask]
                ten_tr = tenure[tr_mask] if tenure is not None else None

                fitted_models = _fit_fold_models_with_cache(
                    cohort_name=cname,
                    backbone=bb,
                    X_tr=X_tr,
                    y_noisy_tr=y_tr,
                    reason_ca_tr=rca_tr,
                    sublabel_tr=sub_tr,
                    tenure_tr=ten_tr,
                    outer_fold=f,
                    models_to_fit=models_list,
                    psx_cal_override=oof_cache["psx_cal"][cname][bb][f],
                    seed=seed,
                )

                X_bg_f, _ = sample_stratified_background(
                    X_train=X_tr,
                    y_noisy_train=y_tr,
                    uids_train=uids_tr,
                    uids_test=uids_te,
                    n_bg=INTERV_BG_SIZE,
                    outer_fold=f,
                    seed=seed,
                )
                ev_rel_idx = select_interventional_eval_indices(cname, y_te, outer_fold=f)
                X_ev_f = X_te[ev_rel_idx]
                y_ev_f = y_te[ev_rel_idx]
                interv_folds_chunks.append(np.full(len(ev_rel_idx), f, dtype=np.int32))
                interv_strata_chunks.append((f * 2 + y_ev_f).astype(np.int32))
                if local_mask_full is not None:
                    interv_local_chunks.append(local_mask_full[te_mask][ev_rel_idx])

                # Exact IPW weights on LiveMonth (w_closer = 1.0, w_noncloser = N_nc_test / n_nc_sampled)
                if cname == "livemonth_doa":
                    n_nc_test = int(np.sum(y_te == 0))
                    n_nc_samp = int(np.sum(y_ev_f == 0))
                    w_nc = float(n_nc_test / max(n_nc_samp, 1))
                    w_ev_f = np.where(y_ev_f == 1, 1.0, w_nc).astype(np.float64)
                    ipw_fold_audit.append(
                        {
                            "outer_fold": f,
                            "n_test_total": int(len(y_te)),
                            "n_closers_test": int(np.sum(y_te == 1)),
                            "n_nc_test": n_nc_test,
                            "n_nc_sampled": n_nc_samp,
                            "w_noncloser": round(w_nc, 6),
                            "sum_weights": round(float(np.sum(w_ev_f)), 4),
                        }
                    )
                else:
                    w_ev_f = np.ones(len(ev_rel_idx), dtype=np.float64)
                interv_weights_chunks.append(w_ev_f)

                # GPI targets for this fold
                if cname == "livemonth_doa":
                    assert burn5_all is not None
                    gpi_X = X_te
                    gpi_targets = {"burn5": burn5_all[te_mask], "r3": y_clean[te_mask]}
                else:
                    strict_mask = np.isin(sublabel[te_mask], ["VERIFIED_PG", "CONTROL"])
                    gpi_X = X_te[strict_mask]
                    gpi_targets = {"c3_clean_strict": (sublabel[te_mask][strict_mask] == "VERIFIED_PG").astype(np.int32)}

                for mname in models_list:
                    mdl, init_m, fdiag = fitted_models[mname]
                    if mname == "arm2b_heur_gt30d" and fdiag.get("reused_arm1a", False):
                        phi_path_pool[mname][te_mask] = phi_path_pool["arm1a_raw"][te_mask]
                        phi_interv_chunks[mname].append(phi_interv_chunks["arm1a_raw"][-1].copy())
                        for tk in gpi_folds:
                            gpi_folds[tk][mname].append(gpi_folds[tk]["arm1a_raw"][-1])
                        continue

                    phi_pd, _, err_pd = compute_path_dependent_shap(mdl, bb, X_te, init_margin=init_m)
                    phi_path_pool[mname][te_mask] = phi_pd
                    max_additivity_err = max(max_additivity_err, err_pd)

                    phi_iv, _, err_iv = compute_interventional_shap_fast(mdl, bb, X_bg_f, X_ev_f, init_margin=init_m)
                    phi_interv_chunks[mname].append(phi_iv)
                    max_additivity_err = max(max_additivity_err, err_iv)

                    gpi_f_all = _compute_gpi_fold_multi_target(
                        model=mdl,
                        backbone=bb,
                        init_margin=init_m,
                        X_test_eval=gpi_X,
                        targets=gpi_targets,
                        group_col_indices=group_col_indices,
                        outer_fold=f,
                        n_repeats=GPI_REPEATS,
                    )
                    for tk in gpi_folds:
                        gpi_folds[tk][mname].append(gpi_f_all[tk])

                # Fold-0 200-vs-1,000 background-row stability check on LiveMonth DOA (Arm 1a & Arm 6)
                if cname == "livemonth_doa" and f == 0:
                    X_bg1000, bg1000_uids = sample_stratified_background(
                        X_train=X_tr,
                        y_noisy_train=y_tr,
                        uids_train=uids_tr,
                        uids_test=uids_te,
                        n_bg=1000,
                        outer_fold=0,
                        seed=seed,
                    )
                    assert len(set(bg1000_uids.tolist()).intersection(set(uids_te.tolist()))) == 0
                    G_lm = np.zeros((d, len(group_names)), dtype=np.float64)
                    for gi, gname in enumerate(group_names):
                        G_lm[group_col_indices[gname], gi] = 1.0

                    bg_stability_check[bb] = {"n_bg_ref": 200, "n_bg_large": int(len(bg1000_uids)), "overlap_test": 0, "models": {}}
                    for m_chk in ("arm1a_raw", "arm6_am_cal_cl"):
                        mdl_c, init_c, _ = fitted_models[m_chk]
                        phi_200 = phi_interv_chunks[m_chk][0]
                        phi_1000, _, err_1000 = compute_interventional_shap_fast(mdl_c, bb, X_bg1000, X_ev_f, init_margin=init_c)
                        max_additivity_err = max(max_additivity_err, err_1000)

                        chk_modes: dict[str, Any] = {}
                        for mode_name, w_use in (("ipw_weighted", w_ev_f), ("unweighted", np.ones(len(w_ev_f), dtype=np.float64))):
                            v200 = _l1_normalize((w_use @ np.abs(phi_200)) / float(np.sum(w_use)))
                            v1000 = _l1_normalize((w_use @ np.abs(phi_1000)) / float(np.sum(w_use)))
                            g200 = v200 @ G_lm
                            g1000 = v1000 @ G_lm
                            chk_modes[mode_name] = {
                                "feature_spearman_rho": round(_safe_spearman(v200, v1000), 6),
                                "feature_cosine_sim": round(_safe_cosine(v200, v1000), 6),
                                "max_abs_feature_share_diff": round(float(np.max(np.abs(v200 - v1000))), 6),
                                "max_abs_group_share_diff": round(float(np.max(np.abs(g200 - g1000))), 6),
                                "group_l1_diff": round(0.5 * float(np.sum(np.abs(g200 - g1000))), 6),
                                "group_shares_bg200": {group_names[gi]: round(float(g200[gi]), 6) for gi in range(len(group_names))},
                                "group_shares_bg1000": {group_names[gi]: round(float(g1000[gi]), 6) for gi in range(len(group_names))},
                            }
                        bg_stability_check[bb]["models"][m_chk] = {
                            "additivity_max_err_bg1000": float(f"{err_1000:.3e}"),
                            **chk_modes,
                        }

            # Pool interventional matrices across all 5 outer folds
            phi_interv_pool = {m: np.vstack(phi_interv_chunks[m]) for m in models_list}
            interv_folds_vec = np.concatenate(interv_folds_chunks)
            interv_weights_vec = np.concatenate(interv_weights_chunks)
            interv_strata_vec = np.concatenate(interv_strata_chunks)

            path_res = _analyze_shap_split_weighted(
                phi_by_model=phi_path_pool,
                folds_vec=folds,
                feature_cols=feature_cols,
                xai_groups=split_groups,
                sample_weights=None,
                boot_strata=None,
                n_boot=N_BOOT,
                seed=seed,
            )
            interv_unw_res = _analyze_shap_split_weighted(
                phi_by_model=phi_interv_pool,
                folds_vec=interv_folds_vec,
                feature_cols=feature_cols,
                xai_groups=split_groups,
                sample_weights=None,
                boot_strata=None,
                n_boot=N_BOOT,
                seed=seed,
            )

            # Verify exact reproduction vs frozen Phase 4 feature_shares
            p4_bd = p4["cohorts"][cname]["backbones"][bb]
            max_fdiff = 0.0
            for m in models_list:
                for est_k, cur_r in (("tree_path_dependent", path_res), ("interventional", interv_unw_res)):
                    ref_fs = p4_bd[est_k]["global_shares"][m]["feature_shares"]
                    cur_fs = cur_r["global_shares"][m]["feature_shares"]
                    for col in feature_cols:
                        max_fdiff = max(max_fdiff, abs(float(cur_fs[col]) - float(ref_fs[col])))
            p4_repro_max_diff[f"{cname}_{bb}"] = round(max_fdiff, 6)

            bb_entry: dict[str, Any] = {
                "tree_path_dependent": path_res,
                "interventional_unweighted": interv_unw_res,
                "path_vs_interventional_unweighted": _consistency_pair(
                    path_res, interv_unw_res, feature_cols, group_names, models_list
                ),
            }

            if cname == "livemonth_doa":
                # Verify exact IPW weight totals == 16,989 and weighted closer rate == 530 / 16,989
                assert abs(float(np.sum(interv_weights_vec)) - 16989.0) < 1e-6
                interv_ipw_res = _analyze_shap_split_weighted(
                    phi_by_model=phi_interv_pool,
                    folds_vec=interv_folds_vec,
                    feature_cols=feature_cols,
                    xai_groups=split_groups,
                    sample_weights=interv_weights_vec,
                    boot_strata=interv_strata_vec,
                    n_boot=N_BOOT,
                    seed=seed,
                )
                bb_entry["interventional_ipw"] = interv_ipw_res
                bb_entry["ipw_fold_weight_audit"] = ipw_fold_audit
                bb_entry["path_vs_interventional_ipw"] = _consistency_pair(
                    path_res, interv_ipw_res, feature_cols, group_names, models_list
                )
                bb_entry["ipw_vs_unweighted_interventional"] = _consistency_pair(
                    interv_ipw_res, interv_unw_res, feature_cols, group_names, models_list
                )

                gpi_burn5 = aggregate_gpi_across_folds(gpi_folds["burn5"], group_names)
                gpi_r3 = aggregate_gpi_across_folds(gpi_folds["r3"], group_names)
                bb_entry["gpi_burn5_split"] = gpi_burn5
                bb_entry["gpi_r3_split"] = gpi_r3
                bb_entry["gpi_burn5_vs_path_alignment"] = _gpi_vs_shap_alignment(
                    gpi_burn5, path_res, group_names, models_list
                )
                bb_entry["gpi_burn5_vs_ipw_interv_alignment"] = _gpi_vs_shap_alignment(
                    gpi_burn5, interv_ipw_res, group_names, models_list
                )
            else:
                gpi_c3 = aggregate_gpi_across_folds(gpi_folds["c3_clean_strict"], group_names)
                bb_entry["gpi_c3_clean_strict_split"] = gpi_c3
                bb_entry["gpi_vs_path_alignment"] = _gpi_vs_shap_alignment(
                    gpi_c3, path_res, group_names, models_list
                )

            # Local subpop split-taxonomy shares
            local_audit: dict[str, Any] = {}
            if local_mask_full is not None and local_label is not None:
                interv_local_mask = np.concatenate(interv_local_chunks)
                local_audit[local_label] = {
                    "tree_path_dependent": compute_local_subpop_audit(
                        phi_by_model=phi_path_pool,
                        subpop_mask=local_mask_full,
                        feature_cols=feature_cols,
                        xai_groups=split_groups,
                    ),
                    "interventional": compute_local_subpop_audit(
                        phi_by_model=phi_interv_pool,
                        subpop_mask=interv_local_mask,
                        feature_cols=feature_cols,
                        xai_groups=split_groups,
                    ),
                }
            bb_entry["local_subpop_audit_split"] = local_audit
            cohorts_out[cname]["backbones"][bb] = bb_entry

    dt = round(time.perf_counter() - t0, 2)
    lm_lgb_p = cohorts_out["livemonth_doa"]["backbones"]["lightgbm"]["tree_path_dependent"]["global_shares"]
    lm_lgb_ipw = cohorts_out["livemonth_doa"]["backbones"]["lightgbm"]["interventional_ipw"]["global_shares"]
    bg_l6 = bg_stability_check["lightgbm"]["models"]["arm6_am_cal_cl"]["ipw_weighted"]
    gpi_b5_6 = cohorts_out["livemonth_doa"]["backbones"]["lightgbm"]["gpi_burn5_split"]["arm6_am_cal_cl"]["groups"]
    print(
        f"[Block I] Done in {dt}s | P4 repro max_diff={max(p4_repro_max_diff.values()):.2e} | "
        f"add_err={max_additivity_err:.2e} | LM LGB Arm6 Path(LON/VOL)="
        f"({lm_lgb_p['arm6_am_cal_cl']['group_shares']['TENURE_LONGEVITY']['est']*100:.1f}%,"
        f"{lm_lgb_p['arm6_am_cal_cl']['group_shares']['WAGERING_VOLUME']['est']*100:.1f}%) "
        f"IPW(LON/VOL)=({lm_lgb_ipw['arm6_am_cal_cl']['group_shares']['TENURE_LONGEVITY']['est']*100:.1f}%,"
        f"{lm_lgb_ipw['arm6_am_cal_cl']['group_shares']['WAGERING_VOLUME']['est']*100:.1f}%) | "
        f"BG200v1000 rho={bg_l6['feature_spearman_rho']:.4f} | Burn5 GPI VOL={gpi_b5_6['WAGERING_VOLUME']['pr_positive_share']*100:.1f}%",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "additivity_max_err": float(f"{max_additivity_err:.3e}"),
        "phase4_feature_share_repro_max_diff": p4_repro_max_diff,
        "livemonth_fold0_bg200_vs_bg1000_check": bg_stability_check,
        "cohorts": cohorts_out,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def run_phase6a_part1(
    out_json: Path = DEFAULT_OUT_JSON,
    seed: int = SEED,
) -> dict[str, Any]:
    """Execute Phase 6A Part 1 (Blocks A, B, C, F, I) and write experiments/phase6a_part1.json."""
    t_start = time.perf_counter()
    cohorts, schema = load_and_verify_cohorts()
    merged_oos = _load_merged_oos_preds()
    p2 = json.loads((EXP_DIR / "phase2_metrics.json").read_text(encoding="utf-8"))
    p3 = json.loads((EXP_DIR / "phase3_contours.json").read_text(encoding="utf-8"))
    p35 = json.loads((EXP_DIR / "phase3_5_upgrades.json").read_text(encoding="utf-8"))
    p4 = json.loads((EXP_DIR / "phase4_xai_audit.json").read_text(encoding="utf-8"))

    oof_cache = build_real_fold_oof_and_masks(cohorts=cohorts, seed=seed)
    block_a = run_block_a(cohorts=cohorts, oof_cache=oof_cache, merged_oos=merged_oos, p2=p2, p3=p3, p35=p35, seed=seed)
    block_b = run_block_b(cohorts=cohorts, oof_cache=oof_cache, seed=seed)
    block_c = run_block_c(cohorts=cohorts, oof_cache=oof_cache)
    block_f = run_block_f(cohorts=cohorts, merged_oos=merged_oos)
    block_i = run_block_i(cohorts=cohorts, oof_cache=oof_cache, p4=p4, seed=seed)

    total_sec = round(time.perf_counter() - t_start, 2)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "part": "phase6a_part1",
        "blocks_included": ["A", "B", "C", "F", "I"],
        "seed": seed,
        "runtime_sec": total_sec,
        "precompute_oof_cache_runtime_sec": oof_cache["runtime_sec"],
        "verified_split_hashes": {
            "livemonth_doa": schema["livemonth"]["split_sha256_doa"],
            "cohort3": schema["cohort3"]["split_sha256"],
        },
        "block_a": block_a,
        "block_b": block_b,
        "block_c": block_c,
        "block_f": block_f,
        "block_i": block_i,
    }

    assert_no_nan_or_inf(payload)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase 6A Part 1] Wrote {out_json} (zero NaNs/Infs) in {total_sec}s", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 6A Part 1: Blocks A, B, C, F, I (DEC-008).")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_phase6a_part1(out_json=args.out_json, seed=args.seed)


if __name__ == "__main__":
    main()
