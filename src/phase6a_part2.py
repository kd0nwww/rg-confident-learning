"""Phase 6A Part 2: Modeling Hardening Suite (Blocks D, E, G, H), Merge & Audit Report (DEC-008).

Executes ONLY the 4 modeling blocks of Phase 6A Section 3.2 without touching any frozen
Phase 1-4 artifacts, Phase 6A Part 1 (Blocks A/B/C/F/I), or manuscript/main.tex:
  - Block D: Arm 6 Component Ablation Suite (7 ablation variants: unsupervised spend,
             standalone calibrated P_AM, GBDT one-sided + Post-Platt, Arm 6 w/o Post-Platt,
             C in {0.05, 5.0}, MissingIndicator) across LiveMonth DOA, Cohort 3A,
             Contour 1A (FP20/FN0, FP35/FN0, FP35/FN20), and Contour 1B (5% FP35/FN0, seed 42).
  - Block E: LiveMonth m1_all (N=23,147, zero future-conditioned filtering) Sensitivity Benchmark.
  - Block G: Strict Out-Of-Time (OOT) Validation on Cohort 3A (train t_cut <= 2009-05-15,
             test t_cut > 2009-05-15, zero hyperparameter retuning).
  - Block H: 5-Seed ({42, 101, 202, 303, 404} x 5 folds = 25 folds) Repeated-CV Audit for
             arm1a_raw, arm1b_raw_cal, ab_probe_only, arm6_am_cal_cl with Nadeau-Bengio
             corrected paired t-tests (n_test/n_train = 0.25) + complete Holm-Bonferroni &
             Benjamini-Hochberg FDR adjustment across all reported primary tests.

Merges experiments/phase6a_part1.json + Part 2 into experiments/phase6a_hardening.json (zero NaNs)
and renders reports/phase6a_hardening_audit.md (strictly <= 200 lines).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr, t as student_t
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import assign_stratified_folds  # noqa: E402
from src.models.cleanlab_cal import RHO_MIN_DEFAULT, fit_predict_cl_prune  # noqa: E402
from src.models.gbdt import (  # noqa: E402
    VALID_BACKBONES,
    ProbabilityCalibrator,
    compute_binary_metrics,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
    fit_predict_proba,
)
from src.models.heuristics import fit_predict_tenure_heuristic  # noqa: E402
from src.models.upgrades import (  # noqa: E402
    GCE_Q_DEFAULT,
    fit_predict_arm7_cl_pu_hybrid,
    fit_predict_arm8_prior_gce,
    select_onesided_fp_prune_mask,
)
from src.phase6a_part1 import (  # noqa: E402
    _brier_skill_score,
    _compute_rq1_contour1_metrics,
    _load_merged_oos_preds,
    assert_no_nan_or_inf,
)
from src.run_phase2 import (  # noqa: E402
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SCHEMA_PATH,
    _avg_dict_list,
    _compute_rq1_prune_subgroups,
    load_and_verify_cohorts,
    verify_split_hash,
)
from src.validation import (  # noqa: E402
    _oracle_recovery_pct,
    _subsample_stratified_indices,
    compute_fold_burn_targets,
    compute_lift_at_q,
    inject_rg_noise,
    paired_stratified_bootstrap,
)

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

SEED = 42
REPEATED_CV_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
OOT_CUTOFF = date(2009, 5, 15)
NB_RATIO = 0.25  # n_test / n_train for 5-fold CV (1/4)

EXP_DIR = REPO_ROOT / "experiments"
PART1_JSON = EXP_DIR / "phase6a_part1.json"
BIB_MANIFEST_JSON = EXP_DIR / "verified_bib_manifest.json"
DEFAULT_HARDENING_JSON = EXP_DIR / "phase6a_hardening.json"
DEFAULT_REPORT_MD = REPO_ROOT / "reports" / "phase6a_hardening_audit.md"
CKPT_DIR = DEFAULT_PROCESSED_DIR / "_p6a_part2_ckpt"

CONTOUR1A_ABLATION_CONFIGS: tuple[tuple[str, float, float], ...] = (
    ("fp20_fn0", 0.20, 0.00),
    ("fp35_fn0", 0.35, 0.00),
    ("fp35_fn20", 0.35, 0.20),
)

ABLATION_VARIANTS: tuple[str, ...] = (
    "ab_unsupervised_spend",
    "ab_probe_only",
    "ab_gbdt_onesided_platt",
    "ab_arm6_no_postplatt",
    "ab_arm6_C005",
    "ab_arm6_C50",
    "ab_arm6_missing_ind",
)

M1_ALL_ARMS: tuple[str, ...] = (
    "ab_unsupervised_spend",
    "arm1a_raw",
    "arm1b_raw_cal",
    "ab_probe_only",
    "arm5a_cal_cl_prune",
    "arm6_am_cal_cl",
    "arm7_cl_pu_hybrid",
    "arm8_prior_gce",
)

OOT_ARMS: tuple[str, ...] = (
    "ab_unsupervised_spend",
    "arm1a_raw",
    "arm1b_raw_cal",
    "arm2b_heur_gt30d",
    "ab_probe_only",
    "arm5a_cal_cl_prune",
    "arm6_am_cal_cl",
    "arm7_cl_pu_hybrid",
    "arm8_prior_gce",
)

REPEATED_CV_ARMS: tuple[str, ...] = (
    "arm1a_raw",
    "arm1b_raw_cal",
    "ab_probe_only",
    "arm6_am_cal_cl",
)


# ---------------------------------------------------------------------------
# Shared Helpers (Probes, Parameterized Arm 6, Metrics, NB Test, Holm/BH)
# ---------------------------------------------------------------------------


def _safe_spearman_val(x: np.ndarray, y: np.ndarray) -> float:
    val = float(spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(val) else val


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
    """Fit inner-OOF Platt-calibrated L2-LR probe P_AM strictly inside D_train^(k).

    Returns (psx_probe_cal, p_test_cal, inner_splits). When c_reg=0.5 and
    add_missing_indicator=False, psx_probe_cal matches compute_shallow_probe_oof_cal bit-for-bit.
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

    full_pipe = _make_pipe()
    full_pipe.fit(X_tr, y_tr)
    p_te_raw = np.clip(full_pipe.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    full_cal = ProbabilityCalibrator("platt").fit(p_probe, y_tr)
    p_te_cal = full_cal.predict(p_te_raw)
    return psx_probe_cal, p_te_cal, inner_splits


def fit_gbdt_on_mask_with_optional_platt(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    keep_mask: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    seed: int = SEED,
    apply_post_platt: bool = True,
    mask_cache: dict[bytes, dict[str, np.ndarray]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Fit GBDT on masked subset with optional cleaned-subset inner-OOF Platt; supports bit-exact mask cache."""
    key = keep_mask.tobytes()
    cached = mask_cache.get(key) if mask_cache is not None else None
    if cached is not None:
        if apply_post_platt and "platt" in cached:
            return cached["platt"].copy(), True
        if (not apply_post_platt) and "raw" in cached:
            return cached["raw"].copy(), False

    X_clean = X_train[keep_mask]
    y_clean_sub = y_noisy[keep_mask]

    if cached is not None and "raw" in cached:
        p_test_raw = cached["raw"].copy()
    else:
        p_test_raw = np.clip(
            fit_predict_proba(
                backbone=backbone,
                X_train=X_clean,
                y_train=y_clean_sub,
                X_test=X_test,
                seed=seed,
            ),
            1e-6,
            1.0 - 1e-6,
        )
        if mask_cache is not None:
            mask_cache.setdefault(key, {})["raw"] = p_test_raw.copy()

    if not apply_post_platt:
        return p_test_raw, False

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
        p_test = p_test_raw.copy()
        calibrated = False

    if mask_cache is not None:
        mask_cache.setdefault(key, {})["platt"] = p_test.copy()
    return p_test, calibrated


def _eval_livemonth_full(
    p: np.ndarray,
    y_clean: np.ndarray,
    y_noisy: np.ndarray,
    fnl: np.ndarray,
    fnl_pd: np.ndarray,
    burn5_all: np.ndarray,
    burn5_nc: np.ndarray,
    folds: np.ndarray,
    unsupervised: bool = False,
) -> dict[str, Any]:
    """Evaluate LiveMonth predictions (pooled + 5-fold mean/std) on R3, Burn5, NC Burn5, Spearman, y_noisy."""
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
        "y_noisy_pr_auc": round(float(average_precision_score(y_noisy, p)), 6),
        "y_noisy_auroc": round(float(roc_auc_score(y_noisy, p)), 6),
        "prob_metrics_applicable": not unsupervised,
    }
    if not unsupervised:
        m_pg = compute_binary_metrics(y_clean, p)
        bss_r3 = _brier_skill_score(y_clean, p)
        out["r3_brier"] = round(m_pg["brier"], 6)
        out["r3_bss"] = bss_r3["bss"]
        out["r3_ece_q"] = round(m_pg["ece_quantile"], 6)
        out["r3_ece_u"] = round(m_pg["ece_uniform"], 6)

    # Fold-level mean/std for R3 & Burn5
    f_r3_pr, f_r3_ece, f_r3_brier, f_b5_pr, f_b5_l5, f_rho = [], [], [], [], [], []
    for f in range(5):
        fm = folds == f
        f_r3_pr.append(float(average_precision_score(y_clean[fm], p[fm])))
        f_b5_pr.append(float(average_precision_score(burn5_all[fm], p[fm])))
        f_b5_l5.append(compute_lift_at_q(burn5_all[fm], p[fm], 0.05))
        f_rho.append(_safe_spearman_val(p[fm], fnl[fm]))
        if not unsupervised:
            mf = compute_binary_metrics(y_clean[fm], p[fm])
            f_r3_brier.append(mf["brier"])
            f_r3_ece.append(mf["ece_quantile"])
    out["fold_mean"] = {
        "r3_pr_auc": round(float(np.mean(f_r3_pr)), 6),
        "burn5_pr_auc": round(float(np.mean(f_b5_pr)), 6),
        "burn5_lift5": round(float(np.mean(f_b5_l5)), 4),
        "spearman_fnl": round(float(np.mean(f_rho)), 4),
        **(
            {
                "r3_brier": round(float(np.mean(f_r3_brier)), 6),
                "r3_ece_q": round(float(np.mean(f_r3_ece)), 6),
            }
            if not unsupervised
            else {}
        ),
    }
    out["fold_std"] = {
        "r3_pr_auc": round(float(np.std(f_r3_pr, ddof=1)), 6),
        "burn5_pr_auc": round(float(np.std(f_b5_pr, ddof=1)), 6),
        "burn5_lift5": round(float(np.std(f_b5_l5, ddof=1)), 4),
        "spearman_fnl": round(float(np.std(f_rho, ddof=1)), 4),
        **(
            {
                "r3_brier": round(float(np.std(f_r3_brier, ddof=1)), 6),
                "r3_ece_q": round(float(np.std(f_r3_ece, ddof=1)), 6),
            }
            if not unsupervised
            else {}
        ),
    }
    return out


def _eval_cohort3_full(
    p: np.ndarray,
    sublabel: np.ndarray,
    y_repeat: np.ndarray,
    y_noisy: np.ndarray,
    unsupervised: bool = False,
) -> dict[str, Any]:
    """Evaluate Cohort 3 predictions on Clean_Strict, CTRL+NOISE, All_Others, Repeat_RG, and y_noisy."""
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
        "y_noisy_pr_auc": round(float(average_precision_score(y_noisy, p)), 6),
        "y_noisy_auroc": round(float(roc_auc_score(y_noisy, p)), 6),
        "prob_metrics_applicable": not unsupervised,
    }
    if not unsupervised:
        ms = compute_binary_metrics(y_strict, p[m_strict])
        mcn = compute_binary_metrics(y_cn, p[m_cn])
        mall = compute_binary_metrics(y_all, p)
        out["clean_strict_brier"] = round(ms["brier"], 6)
        out["clean_strict_bss"] = _brier_skill_score(y_strict, p[m_strict])["bss"]
        out["clean_strict_ece_q"] = round(ms["ece_quantile"], 6)
        out["clean_strict_ece_u"] = round(ms["ece_uniform"], 6)
        out["ctrl_plus_noise_brier"] = round(mcn["brier"], 6)
        out["ctrl_plus_noise_bss"] = _brier_skill_score(y_cn, p[m_cn])["bss"]
        out["ctrl_plus_noise_ece_q"] = round(mcn["ece_quantile"], 6)
        out["ctrl_plus_noise_ece_u"] = round(mcn["ece_uniform"], 6)
        out["all_others_brier"] = round(mall["brier"], 6)
        out["all_others_ece_q"] = round(mall["ece_quantile"], 6)
    return out


def _eval_binary_with_folds(
    y_true: np.ndarray,
    p_oos: np.ndarray,
    folds: np.ndarray,
    unsupervised: bool = False,
) -> dict[str, Any]:
    """Compute pooled & 5-fold mean/std metrics for Contour 1 binary clean evaluation."""
    if unsupervised:
        pr_p = float(average_precision_score(y_true, p_oos))
        auc_p = float(roc_auc_score(y_true, p_oos))
        f_pr = [float(average_precision_score(y_true[folds == f], p_oos[folds == f])) for f in range(5)]
        f_auc = [float(roc_auc_score(y_true[folds == f], p_oos[folds == f])) for f in range(5)]
        return {
            "pooled": {"pr_auc": round(pr_p, 6), "auroc": round(auc_p, 6)},
            "mean": {"pr_auc": round(float(np.mean(f_pr)), 6), "auroc": round(float(np.mean(f_auc)), 6)},
            "std": {"pr_auc": round(float(np.std(f_pr, ddof=1)), 6), "auroc": round(float(np.std(f_auc, ddof=1)), 6)},
            "prob_metrics_applicable": False,
        }
    m_pool = compute_binary_metrics(y_true, p_oos)
    per_fold = [compute_binary_metrics(y_true[folds == f], p_oos[folds == f]) for f in range(5)]
    return {
        "pooled": {k: round(v, 6) for k, v in m_pool.items()},
        "mean": {k: round(float(np.mean([d[k] for d in per_fold])), 6) for k in m_pool},
        "std": {k: round(float(np.std([d[k] for d in per_fold], ddof=1)), 6) for k in m_pool},
        "prob_metrics_applicable": True,
    }


def nadeau_bengio_paired_test(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    test_train_ratio: float = NB_RATIO,
    lower_is_better: bool = False,
) -> dict[str, Any]:
    """Exact Nadeau-Bengio (2003) / Bouckaert-Frank (2004) corrected repeated-CV paired t-test."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    j = int(len(d))
    assert j >= 2, f"Need >=2 folds for Nadeau-Bengio test, got {j}"
    df = j - 1
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    se_nb = math.sqrt(((1.0 / float(j)) + float(test_train_ratio)) * var_d)
    if se_nb <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else math.copysign(999.0, mean_d)
        p_val = 1.0 if abs(mean_d) <= 1e-15 else 0.0
        ci_lo = mean_d
        ci_hi = mean_d
    else:
        t_stat = mean_d / se_nb
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
        t_crit = float(student_t.ppf(0.975, df=df))
        ci_lo = min(mean_d, mean_d - t_crit * se_nb)
        ci_hi = max(mean_d, mean_d + t_crit * se_nb)

    n_better = int(np.sum(d < 0.0)) if lower_is_better else int(np.sum(d > 0.0))
    return {
        "est": round(mean_d, 6),
        "ci_low": round(ci_lo, 6),
        "ci_high": round(ci_hi, 6),
        "se_nb": round(se_nb, 6),
        "t_stat": round(t_stat, 4),
        "df": df,
        "p_val": float(f"{min(1.0, max(0.0, p_val)):.6g}"),
        "n_folds_a_better": n_better,
        "n_folds_total": j,
    }


def holm_bonferroni_and_bh(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact step-down Holm-Bonferroni and Benjamini-Hochberg FDR adjusted p-values."""
    m = len(tests)
    if m == 0:
        return []
    raw_ps = np.array([min(1.0, max(0.0, float(t["raw_p"]))) for t in tests], dtype=np.float64)
    order = np.argsort(raw_ps, kind="mergesort")

    p_holm_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        val = (m - rank_i) * raw_ps[idx]
        running_max = max(running_max, val)
        p_holm_sorted[rank_i] = min(1.0, max(raw_ps[idx], running_max))
    p_holm = np.empty(m, dtype=np.float64)
    p_holm[order] = p_holm_sorted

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
        rp_f = float(f"{raw_ps[i]:.6g}")
        ph_f = max(rp_f, float(f"{p_holm[i]:.6g}"))
        qb_f = max(rp_f, float(f"{q_bh[i]:.6g}"))
        out.append(
            {
                **t,
                "raw_p": rp_f,
                "p_holm": min(1.0, ph_f),
                "q_bh": min(1.0, qb_f),
                "sig_holm_005": bool(ph_f < 0.05),
                "sig_bh_005": bool(qb_f < 0.05),
            }
        )
    return out


# ---------------------------------------------------------------------------
# BLOCK D: Arm 6 Component Ablation Suite (R6)
# ---------------------------------------------------------------------------


def _run_block_d_real_cohort(
    cname: str,
    c: dict[str, Any],
    merged_oos: pl.DataFrame,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run all 7 Arm 6 ablation variants + frozen refs on LiveMonth DOA or Cohort 3A."""
    X = c["X"]
    y_noisy = c["y_noisy"]
    folds = c["outer_fold"]
    sublabel = c["sublabel"]
    ev_all = c["event_type_first"]
    fcols = c["feature_cols"]
    n = len(y_noisy)

    oos_sub = merged_oos.filter(pl.col("cohort") == cname).sort("UserID")
    assert np.array_equal(oos_sub["UserID"].to_numpy(), c["UserID"]), f"UserID mismatch on {cname}"

    # 1. Unsupervised spend ranker (backbone-agnostic)
    spend_col = "m1_total_stake_log1p" if cname == "livemonth_doa" else "total_turnover_log1p"
    p_spend = X[:, fcols.index(spend_col)].astype(np.float64)
    assert np.all(np.isfinite(p_spend)), f"Non-finite values in {spend_col}"

    # 2. Backbone-agnostic linear probes across all 5 outer folds (C=0.5, C=0.05, C=5.0, MissingIndicator)
    probe_oos = np.empty(n, dtype=np.float64)
    masks_by_var: dict[str, list[np.ndarray]] = {
        "arm6_am_cal_cl": [],
        "ab_arm6_C005": [],
        "ab_arm6_C50": [],
        "ab_arm6_missing_ind": [],
    }
    rq1_agnostic: dict[str, list[dict[str, float]]] = {k: [] for k in masks_by_var}
    ret_agnostic: dict[str, list[float]] = {k: [] for k in masks_by_var}

    for f in range(5):
        tr, te = folds != f, folds == f
        ev_tr = ev_all[tr] if ev_all is not None else None

        psx_05, p_te_05, _ = fit_predict_probe_variant(
            X[tr], y_noisy[tr], X[te], outer_fold=f, seed=seed, c_reg=0.5, add_missing_indicator=False
        )
        probe_oos[te] = p_te_05
        km_05, d_05 = select_onesided_fp_prune_mask(y_noisy[tr], psx_05, rho_min=RHO_MIN_DEFAULT)
        masks_by_var["arm6_am_cal_cl"].append(km_05)
        rq1_agnostic["arm6_am_cal_cl"].append(_compute_rq1_prune_subgroups(cname, km_05, sublabel[tr], ev_tr))
        ret_agnostic["arm6_am_cal_cl"].append(float(d_05["retained_pos_rate"]))

        for vname, c_val, miss_ind in (
            ("ab_arm6_C005", 0.05, False),
            ("ab_arm6_C50", 5.0, False),
            ("ab_arm6_missing_ind", 0.5, True),
        ):
            psx_v, _, _ = fit_predict_probe_variant(
                X[tr], y_noisy[tr], X[te], outer_fold=f, seed=seed, c_reg=c_val, add_missing_indicator=miss_ind
            )
            km_v, d_v = select_onesided_fp_prune_mask(y_noisy[tr], psx_v, rho_min=RHO_MIN_DEFAULT)
            masks_by_var[vname].append(km_v)
            rq1_agnostic[vname].append(_compute_rq1_prune_subgroups(cname, km_v, sublabel[tr], ev_tr))
            ret_agnostic[vname].append(float(d_v["retained_pos_rate"]))

    # Evaluation helper for this cohort
    if cname == "livemonth_doa":
        lm_df = c["df"]
        y_clean = c["y_clean_pg"]
        fnl = lm_df["future_net_loss"].to_numpy().astype(np.float64)
        fnl_pd = lm_df["future_net_loss_per_day"].to_numpy().astype(np.float64)
        burn5_all, _ = compute_fold_burn_targets(fnl, folds)
        burn5_nc, _ = compute_fold_burn_targets(fnl, folds, subset_mask=(y_noisy == 0))

        def _eval_vec(p_vec: np.ndarray, unsup: bool = False) -> dict[str, Any]:
            return _eval_livemonth_full(p_vec, y_clean, y_noisy, fnl, fnl_pd, burn5_all, burn5_nc, folds, unsup)
    else:
        y_rep = c["y_repeat_rg"]

        def _eval_vec(p_vec: np.ndarray, unsup: bool = False) -> dict[str, Any]:
            return _eval_cohort3_full(p_vec, sublabel, y_rep, y_noisy, unsup)

    spend_eval = {**_eval_vec(p_spend, unsup=True), "spend_feature": spend_col}
    probe_eval = _eval_vec(probe_oos, unsup=False)

    # 3. Backbone-dependent ablation variants
    backbones_out: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        bp = "lgbm" if bb == "lightgbm" else "catboost"
        p_arm6_frozen = oos_sub[f"{bp}_arm6_am_cal_cl"].to_numpy().astype(np.float64)

        oos_ab: dict[str, np.ndarray] = {
            "ab_gbdt_onesided_platt": np.empty(n, dtype=np.float64),
            "ab_arm6_no_postplatt": np.empty(n, dtype=np.float64),
            "ab_arm6_C005": np.empty(n, dtype=np.float64),
            "ab_arm6_C50": np.empty(n, dtype=np.float64),
            "ab_arm6_missing_ind": np.empty(n, dtype=np.float64),
        }
        rq1_gbdt_os: list[dict[str, float]] = []
        ret_gbdt_os: list[float] = []

        for f in range(5):
            tr, te = folds != f, folds == f
            ev_tr = ev_all[tr] if ev_all is not None else None
            km_arm6 = masks_by_var["arm6_am_cal_cl"][f]

            # Seed bit-identical mask cache with frozen Arm 6 Post-Platt prediction for km_arm6
            mask_cache: dict[bytes, dict[str, np.ndarray]] = {
                km_arm6.tobytes(): {"platt": p_arm6_frozen[te].copy()}
            }

            # ab_arm6_no_postplatt (1 GBDT fit on km_arm6; populates "raw" in cache too)
            p_noplatt, _ = fit_gbdt_on_mask_with_optional_platt(
                bb, X[tr], y_noisy[tr], km_arm6, X[te], outer_fold=f, seed=seed,
                apply_post_platt=False, mask_cache=mask_cache,
            )
            oos_ab["ab_arm6_no_postplatt"][te] = p_noplatt

            # ab_gbdt_onesided_platt (Arm 5a GBDT probe + one-sided FP pruning + GBDT refit + Post-Platt)
            psx_raw, inner_splits = compute_inner_oof_probs(bb, X[tr], y_noisy[tr], outer_fold=f, seed=seed)
            psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, y_noisy[tr], inner_splits)
            km_gbdt_os, d_gos = select_onesided_fp_prune_mask(y_noisy[tr], psx_cal, rho_min=RHO_MIN_DEFAULT)
            rq1_gbdt_os.append(_compute_rq1_prune_subgroups(cname, km_gbdt_os, sublabel[tr], ev_tr))
            ret_gbdt_os.append(float(d_gos["retained_pos_rate"]))
            p_gos, _ = fit_gbdt_on_mask_with_optional_platt(
                bb, X[tr], y_noisy[tr], km_gbdt_os, X[te], outer_fold=f, seed=seed,
                apply_post_platt=True, mask_cache=mask_cache,
            )
            oos_ab["ab_gbdt_onesided_platt"][te] = p_gos

            # C=0.05, C=5.0, MissingIndicator
            for vname in ("ab_arm6_C005", "ab_arm6_C50", "ab_arm6_missing_ind"):
                km_v = masks_by_var[vname][f]
                p_v, _ = fit_gbdt_on_mask_with_optional_platt(
                    bb, X[tr], y_noisy[tr], km_v, X[te], outer_fold=f, seed=seed,
                    apply_post_platt=True, mask_cache=mask_cache,
                )
                oos_ab[vname][te] = p_v

        arms_res: dict[str, Any] = {
            "ab_unsupervised_spend": spend_eval,
            "ab_probe_only": probe_eval,
        }
        # Frozen references from Phase 2 & Phase 3.5 OOS Parquets
        for ref_arm in ("arm1a_raw", "arm1b_raw_cal", "arm5a_cal_cl_prune", "arm6_am_cal_cl"):
            p_ref = oos_sub[f"{bp}_{ref_arm}"].to_numpy().astype(np.float64)
            entry = _eval_vec(p_ref, unsup=False)
            if ref_arm == "arm6_am_cal_cl":
                entry["rq1"] = _avg_dict_list(rq1_agnostic["arm6_am_cal_cl"])
                entry["mean_retained_pos_rate"] = round(float(np.mean(ret_agnostic["arm6_am_cal_cl"])), 4)
            arms_res[ref_arm] = entry

        for vname in ("ab_gbdt_onesided_platt", "ab_arm6_no_postplatt", "ab_arm6_C005", "ab_arm6_C50", "ab_arm6_missing_ind"):
            entry = _eval_vec(oos_ab[vname], unsup=False)
            if vname == "ab_gbdt_onesided_platt":
                entry["rq1"] = _avg_dict_list(rq1_gbdt_os)
                entry["mean_retained_pos_rate"] = round(float(np.mean(ret_gbdt_os)), 4)
            elif vname == "ab_arm6_no_postplatt":
                entry["rq1"] = _avg_dict_list(rq1_agnostic["arm6_am_cal_cl"])
                entry["mean_retained_pos_rate"] = round(float(np.mean(ret_agnostic["arm6_am_cal_cl"])), 4)
            else:
                entry["rq1"] = _avg_dict_list(rq1_agnostic[vname])
                entry["mean_retained_pos_rate"] = round(float(np.mean(ret_agnostic[vname])), 4)
            arms_res[vname] = entry

        backbones_out[bb] = {"arms": arms_res}

    return {
        "n_users": int(n),
        "backbone_agnostic": {
            "ab_unsupervised_spend": spend_eval,
            "ab_probe_only": probe_eval,
        },
        "backbones": backbones_out,
    }


def _run_block_d_contour1_dataset(
    X: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    span: np.ndarray,
    turn: np.ndarray,
    hold: np.ndarray,
    eta_fp: float,
    eta_fn: float,
    inj_seed_fn: Any,
    frozen_refs_by_bb: dict[str, dict[str, Any]] | None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run all 7 Arm 6 ablation variants (+ refs if not frozen) on one Contour 1 noise config."""
    n = len(y_true)

    # Precompute noise injections & backbone-agnostic probes/masks across 5 folds
    fold_inj: list[tuple[np.ndarray, np.ndarray]] = []
    probe_oos = np.empty(n, dtype=np.float64)
    masks_by_var: dict[str, list[np.ndarray]] = {
        "arm6_am_cal_cl": [],
        "ab_arm6_C005": [],
        "ab_arm6_C50": [],
        "ab_arm6_missing_ind": [],
    }
    rq1_agn: dict[str, list[dict[str, float]]] = {k: [] for k in masks_by_var}

    for f in range(5):
        tr, te = folds != f, folds == f
        yt_tr, fp_tr, _ = inject_rg_noise(
            X_train=X[tr],
            y_true_train=y_true[tr],
            active_span_days=span[tr],
            eta_fp=eta_fp,
            eta_fn=eta_fn,
            seed=int(inj_seed_fn(f)),
            total_turnover_log1p=turn[tr],
            total_hold_signed_log=hold[tr],
        )
        fold_inj.append((yt_tr, fp_tr))

        psx_05, p_te_05, _ = fit_predict_probe_variant(
            X[tr], yt_tr, X[te], outer_fold=f, seed=seed, c_reg=0.5, add_missing_indicator=False
        )
        probe_oos[te] = p_te_05
        km_05, _ = select_onesided_fp_prune_mask(yt_tr, psx_05, rho_min=RHO_MIN_DEFAULT)
        masks_by_var["arm6_am_cal_cl"].append(km_05)
        rq1_agn["arm6_am_cal_cl"].append(_compute_rq1_contour1_metrics(km_05, y_true[tr], yt_tr, fp_tr, span[tr]))

        for vname, c_val, miss_ind in (
            ("ab_arm6_C005", 0.05, False),
            ("ab_arm6_C50", 5.0, False),
            ("ab_arm6_missing_ind", 0.5, True),
        ):
            psx_v, _, _ = fit_predict_probe_variant(
                X[tr], yt_tr, X[te], outer_fold=f, seed=seed, c_reg=c_val, add_missing_indicator=miss_ind
            )
            km_v, _ = select_onesided_fp_prune_mask(yt_tr, psx_v, rho_min=RHO_MIN_DEFAULT)
            masks_by_var[vname].append(km_v)
            rq1_agn[vname].append(_compute_rq1_contour1_metrics(km_v, y_true[tr], yt_tr, fp_tr, span[tr]))

    spend_eval = _eval_binary_with_folds(y_true, turn, folds, unsupervised=True)
    probe_eval = _eval_binary_with_folds(y_true, probe_oos, folds, unsupervised=False)

    backbones_out: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        need_refs = frozen_refs_by_bb is None
        ab_keys = (
            "ab_gbdt_onesided_platt",
            "ab_arm6_no_postplatt",
            "ab_arm6_C005",
            "ab_arm6_C50",
            "ab_arm6_missing_ind",
        )
        ref_keys = ("oracle_clean", "arm1a_raw", "arm1b_raw_cal", "arm5a_cal_cl_prune", "arm6_am_cal_cl")
        run_keys = ab_keys + (ref_keys if need_refs else ())
        oos_m: dict[str, np.ndarray] = {k: np.empty(n, dtype=np.float64) for k in run_keys}
        rq1_gbdt: dict[str, list[dict[str, float]]] = {"ab_gbdt_onesided_platt": []}
        if need_refs:
            rq1_gbdt["arm5a_cal_cl_prune"] = []

        for f in range(5):
            tr, te = folds != f, folds == f
            yt_tr, fp_tr = fold_inj[f]
            km_arm6 = masks_by_var["arm6_am_cal_cl"][f]
            mask_cache: dict[bytes, dict[str, np.ndarray]] = {}

            # Shared inner-OOF GBDT probe (used by ab_gbdt_onesided_platt & if need_refs: arm1b, arm5a)
            psx_raw, inner_splits = compute_inner_oof_probs(bb, X[tr], yt_tr, outer_fold=f, seed=seed)
            psx_cal, full_cal, _ = cross_fit_oof_calibrator(psx_raw, yt_tr, inner_splits)

            if need_refs:
                oos_m["oracle_clean"][te] = fit_predict_proba(bb, X[tr], y_true[tr], X[te], seed=seed)
                p1a = fit_predict_proba(bb, X[tr], yt_tr, X[te], seed=seed)
                oos_m["arm1a_raw"][te] = p1a
                oos_m["arm1b_raw_cal"][te] = full_cal.predict(p1a)
                p5a, km5a, _ = fit_predict_cl_prune(bb, X[tr], yt_tr, psx_cal, X[te], rho_min=RHO_MIN_DEFAULT, seed=seed)
                oos_m["arm5a_cal_cl_prune"][te] = p5a
                rq1_gbdt["arm5a_cal_cl_prune"].append(
                    _compute_rq1_contour1_metrics(km5a, y_true[tr], yt_tr, fp_tr, span[tr])
                )

            # ab_arm6_no_postplatt (1 fit, populates mask_cache[km_arm6]["raw"])
            p_noplatt, _ = fit_gbdt_on_mask_with_optional_platt(
                bb, X[tr], yt_tr, km_arm6, X[te], outer_fold=f, seed=seed,
                apply_post_platt=False, mask_cache=mask_cache,
            )
            oos_m["ab_arm6_no_postplatt"][te] = p_noplatt

            if need_refs:
                p6, _ = fit_gbdt_on_mask_with_optional_platt(
                    bb, X[tr], yt_tr, km_arm6, X[te], outer_fold=f, seed=seed,
                    apply_post_platt=True, mask_cache=mask_cache,
                )
                oos_m["arm6_am_cal_cl"][te] = p6

            # ab_gbdt_onesided_platt
            km_gos, _ = select_onesided_fp_prune_mask(yt_tr, psx_cal, rho_min=RHO_MIN_DEFAULT)
            rq1_gbdt["ab_gbdt_onesided_platt"].append(
                _compute_rq1_contour1_metrics(km_gos, y_true[tr], yt_tr, fp_tr, span[tr])
            )
            p_gos, _ = fit_gbdt_on_mask_with_optional_platt(
                bb, X[tr], yt_tr, km_gos, X[te], outer_fold=f, seed=seed,
                apply_post_platt=True, mask_cache=mask_cache,
            )
            oos_m["ab_gbdt_onesided_platt"][te] = p_gos

            # C=0.05, C=5.0, MissingIndicator
            for vname in ("ab_arm6_C005", "ab_arm6_C50", "ab_arm6_missing_ind"):
                km_v = masks_by_var[vname][f]
                p_v, _ = fit_gbdt_on_mask_with_optional_platt(
                    bb, X[tr], yt_tr, km_v, X[te], outer_fold=f, seed=seed,
                    apply_post_platt=True, mask_cache=mask_cache,
                )
                oos_m[vname][te] = p_v

        # Assemble arms dict + oracle recovery %
        arms_out: dict[str, Any] = {}
        if need_refs:
            for rk in ref_keys:
                arms_out[rk] = _eval_binary_with_folds(y_true, oos_m[rk], folds, unsupervised=False)
            arms_out["arm5a_cal_cl_prune"]["rq1"] = _avg_dict_list(rq1_gbdt["arm5a_cal_cl_prune"])
            arms_out["arm6_am_cal_cl"]["rq1"] = _avg_dict_list(rq1_agn["arm6_am_cal_cl"])
            raw_p = arms_out["arm1a_raw"]["pooled"]
            orc_p = arms_out["oracle_clean"]["pooled"]
            for rk in ("arm1b_raw_cal", "arm5a_cal_cl_prune", "arm6_am_cal_cl"):
                mp = arms_out[rk]["pooled"]
                arms_out[rk]["oracle_recovery_pr_auc_pct"] = _oracle_recovery_pct(
                    mp["pr_auc"], raw_p["pr_auc"], orc_p["pr_auc"], True
                )
                arms_out[rk]["oracle_recovery_ece_q_pct"] = _oracle_recovery_pct(
                    mp["ece_quantile"], raw_p["ece_quantile"], orc_p["ece_quantile"], False
                )
        else:
            assert frozen_refs_by_bb is not None
            for rk, rval in frozen_refs_by_bb[bb].items():
                arms_out[rk] = rval
            raw_p = arms_out["arm1a_raw"]["pooled"]
            orc_p = arms_out["oracle_clean"]["pooled"]

        arms_out["ab_unsupervised_spend"] = {
            **spend_eval,
            "oracle_recovery_pr_auc_pct": _oracle_recovery_pct(
                spend_eval["pooled"]["pr_auc"], raw_p["pr_auc"], orc_p["pr_auc"], True
            ),
        }
        arms_out["ab_probe_only"] = {
            **probe_eval,
            "oracle_recovery_pr_auc_pct": _oracle_recovery_pct(
                probe_eval["pooled"]["pr_auc"], raw_p["pr_auc"], orc_p["pr_auc"], True
            ),
            "oracle_recovery_ece_q_pct": _oracle_recovery_pct(
                probe_eval["pooled"]["ece_quantile"], raw_p["ece_quantile"], orc_p["ece_quantile"], False
            ),
        }
        for ak in ab_keys:
            ev = _eval_binary_with_folds(y_true, oos_m[ak], folds, unsupervised=False)
            mp = ev["pooled"]
            ev["oracle_recovery_pr_auc_pct"] = _oracle_recovery_pct(
                mp["pr_auc"], raw_p["pr_auc"], orc_p["pr_auc"], True
            )
            ev["oracle_recovery_ece_q_pct"] = _oracle_recovery_pct(
                mp["ece_quantile"], raw_p["ece_quantile"], orc_p["ece_quantile"], False
            )
            if ak == "ab_gbdt_onesided_platt":
                ev["rq1"] = _avg_dict_list(rq1_gbdt["ab_gbdt_onesided_platt"])
            elif ak == "ab_arm6_no_postplatt":
                ev["rq1"] = _avg_dict_list(rq1_agn["arm6_am_cal_cl"])
            else:
                ev["rq1"] = _avg_dict_list(rq1_agn[ak])
            arms_out[ak] = ev

        backbones_out[bb] = {"arms": arms_out}

    return {
        "n_eval": int(n),
        "n_pos_clean": int(np.sum(y_true == 1)),
        "eta_fp": eta_fp,
        "eta_fn": eta_fn,
        "backbones": backbones_out,
    }


def run_block_d(
    cohorts: dict[str, dict[str, Any]],
    merged_oos: pl.DataFrame,
    p3: dict[str, Any],
    p35: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Block D: Arm 6 component ablation across LiveMonth DOA, Cohort 3A, Contour 1A, and Contour 1B (seed 42)."""
    t0 = time.perf_counter()

    lm_res = _run_block_d_real_cohort("livemonth_doa", cohorts["livemonth_doa"], merged_oos, seed=seed)
    print(f"[Block D 1/4] LiveMonth DOA ablation done in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    c3a_res = _run_block_d_real_cohort("cohort3a_full", cohorts["cohort3a_full"], merged_oos, seed=seed)
    print(f"[Block D 2/4] Cohort 3A ablation done in {time.perf_counter() - t1:.1f}s", flush=True)

    # Contour 1A (3 configs) & Contour 1B (5% FP35/FN0, seed 42)
    c3 = cohorts["cohort3a_full"]
    clean_mask = (c3["sublabel"] == "CONTROL") | (c3["sublabel"] == "VERIFIED_PG")
    Xc = c3["X"][clean_mask]
    yc = c3["y_clean_pg"][clean_mask].astype(np.int32)
    fc = c3["outer_fold"][clean_mask]
    fcols = c3["feature_cols"]
    sp_c = Xc[:, fcols.index("active_span_days")]
    tn_c = Xc[:, fcols.index("total_turnover_log1p")]
    hd_c = Xc[:, fcols.index("total_hold_signed_log")]

    c1a_out: dict[str, Any] = {}
    t2 = time.perf_counter()
    for cfg_key, eta_fp, eta_fn in CONTOUR1A_ABLATION_CONFIGS:
        frozen_refs: dict[str, dict[str, Any]] = {}
        for bb in VALID_BACKBONES:
            p3_arms = p3["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"]
            p35_arms = p35["contour1"]["regime_1a_native"][cfg_key]["backbones"][bb]["arms"]
            frozen_refs[bb] = {
                "oracle_clean": p3_arms["oracle_clean"],
                "arm1a_raw": p3_arms["arm1a_raw"],
                "arm1b_raw_cal": p3_arms["arm1b_raw_cal"],
                "arm5a_cal_cl_prune": p3_arms["arm5a_cal_cl_prune"],
                "arm6_am_cal_cl": p35_arms["arm6_am_cal_cl"],
            }
        c1a_out[cfg_key] = _run_block_d_contour1_dataset(
            X=Xc,
            y_true=yc,
            folds=fc,
            span=sp_c,
            turn=tn_c,
            hold=hd_c,
            eta_fp=eta_fp,
            eta_fn=eta_fn,
            inj_seed_fn=lambda f, ef=eta_fp, en=eta_fn: seed + 1000 * int(round(ef * 100)) + 10 * int(round(en * 100)) + f,
            frozen_refs_by_bb=frozen_refs,
            seed=seed,
        )
    print(f"[Block D 3/4] Contour 1A (3 configs) ablation done in {time.perf_counter() - t2:.1f}s", flush=True)

    # Contour 1B (5% FP35/FN0, seed 42)
    t3 = time.perf_counter()
    ctrl_idx = np.where(yc == 0)[0]
    pos_idx = np.where(yc == 1)[0]
    sub42 = np.sort(
        np.concatenate([ctrl_idx, _subsample_stratified_indices(pos_idx, fc[pos_idx], target_n=92, seed=42)])
    )
    c1b_s42 = _run_block_d_contour1_dataset(
        X=Xc[sub42],
        y_true=yc[sub42],
        folds=fc[sub42],
        span=sp_c[sub42],
        turn=tn_c[sub42],
        hold=hd_c[sub42],
        eta_fp=0.35,
        eta_fn=0.00,
        inj_seed_fn=lambda f: 42 * 10000 + 35 * 100 + 0 + f,
        frozen_refs_by_bb=None,
        seed=seed,
    )
    dt = round(time.perf_counter() - t0, 2)
    lm_l = lm_res["backbones"]["lightgbm"]["arms"]
    print(
        f"[Block D] Done in {dt}s | LM LGB Burn5 Lift5: spend={lm_l['ab_unsupervised_spend']['burn5_lift5']:.2f}x, "
        f"probe={lm_l['ab_probe_only']['burn5_lift5']:.2f}x, gbdt_os={lm_l['ab_gbdt_onesided_platt']['burn5_lift5']:.2f}x, "
        f"arm6_noP={lm_l['ab_arm6_no_postplatt']['burn5_lift5']:.2f}x, arm6={lm_l['arm6_am_cal_cl']['burn5_lift5']:.2f}x",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "variants_evaluated": list(ABLATION_VARIANTS),
        "livemonth_doa": lm_res,
        "cohort3a_full": c3a_res,
        "contour1a": c1a_out,
        "contour1b_5pct_fp35_fn0_seed42": c1b_s42,
    }


# ---------------------------------------------------------------------------
# BLOCK E: LiveMonth m1_all (N = 23,147) Sensitivity Benchmark (R7)
# ---------------------------------------------------------------------------


def run_block_e(
    schema: dict[str, Any],
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Block E: Zero future-conditioned LiveMonth m1_all (N=23,147) sensitivity benchmark."""
    t0 = time.perf_counter()
    x_lm: list[str] = list(schema["X_livemonth"])
    lm_all = pl.read_parquet(processed_dir / "livemonth_features.parquet").sort("UserID")
    assert lm_all.height == 23147, f"Expected 23,147 m1_all rows, got {lm_all.height}"

    uids = lm_all["UserID"].to_numpy().astype(np.int64)
    folds = lm_all["outer_fold_m1_all"].to_numpy().astype(np.int32)
    verify_split_hash(uids, folds, schema["livemonth"]["split_sha256_m1_all"], "livemonth_m1_all")

    X = lm_all.select(x_lm).to_numpy().astype(np.float64)
    y_noisy = lm_all["y_noisy"].to_numpy().astype(np.int32)
    y_clean = lm_all["y_clean_pg"].to_numpy().astype(np.int32)
    reason_ca = lm_all["reason_ca"].to_numpy().astype(np.int32)
    sublabel = np.array([{0: "NON_CLOSER", 1: "R1_UNSAT", 2: "R2_NOT_INT", 3: "R3_CLEAN_PG"}[int(v)] for v in reason_ca])
    fnl = lm_all["future_net_loss"].to_numpy().astype(np.float64)
    fnl_pd = lm_all["future_net_loss_per_day"].to_numpy().astype(np.float64)
    n = len(y_noisy)
    nc_mask = y_noisy == 0

    burn5_all, _ = compute_fold_burn_targets(fnl, folds)
    burn5_nc, _ = compute_fold_burn_targets(fnl, folds, subset_mask=nc_mask)

    p_spend = X[:, x_lm.index("m1_total_stake_log1p")].astype(np.float64)
    spend_eval = _eval_livemonth_full(p_spend, y_clean, y_noisy, fnl, fnl_pd, burn5_all, burn5_nc, folds, True)

    # Backbone-agnostic probe P_AM + Arm 6 masks across 5 outer folds
    probe_oos = np.empty(n, dtype=np.float64)
    arm6_masks: list[np.ndarray] = []
    rq1_arm6_folds: list[dict[str, float]] = []
    ret_arm6_folds: list[float] = []
    for f in range(5):
        tr, te = folds != f, folds == f
        psx_p, p_te_p, _ = fit_predict_probe_variant(X[tr], y_noisy[tr], X[te], outer_fold=f, seed=seed)
        probe_oos[te] = p_te_p
        km6, d6 = select_onesided_fp_prune_mask(y_noisy[tr], psx_p, rho_min=RHO_MIN_DEFAULT)
        arm6_masks.append(km6)
        rq1_arm6_folds.append(_compute_rq1_prune_subgroups("livemonth_doa", km6, sublabel[tr], None))
        ret_arm6_folds.append(float(d6["retained_pos_rate"]))

    probe_eval = _eval_livemonth_full(probe_oos, y_clean, y_noisy, fnl, fnl_pd, burn5_all, burn5_nc, folds, False)

    backbones_out: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        t_bb = time.perf_counter()
        gbdt_arms = (
            "arm1a_raw",
            "arm1b_raw_cal",
            "arm5a_cal_cl_prune",
            "arm6_am_cal_cl",
            "arm7_cl_pu_hybrid",
            "arm8_prior_gce",
        )
        oos = {a: np.empty(n, dtype=np.float64) for a in gbdt_arms}
        rq1_5a, rq1_7 = [], []
        ret_5a, ret_7, ess_8 = [], [], []

        for f in range(5):
            tr, te = folds != f, folds == f
            X_tr, y_tr, X_te = X[tr], y_noisy[tr], X[te]

            # Shared inner-OOF + calibrator across Arm 1b, Arm 5a, Arm 7 (100% bit-identical)
            psx_raw, inner_splits = compute_inner_oof_probs(bb, X_tr, y_tr, outer_fold=f, seed=seed)
            psx_cal, full_cal, _ = cross_fit_oof_calibrator(psx_raw, y_tr, inner_splits)

            # Arm 1a & Arm 1b
            p1a = fit_predict_proba(bb, X_tr, y_tr, X_te, seed=seed)
            oos["arm1a_raw"][te] = p1a
            oos["arm1b_raw_cal"][te] = full_cal.predict(p1a)

            # Arm 5a
            p5a, km5a, d5a = fit_predict_cl_prune(bb, X_tr, y_tr, psx_cal, X_te, rho_min=RHO_MIN_DEFAULT, seed=seed)
            oos["arm5a_cal_cl_prune"][te] = p5a
            rq1_5a.append(_compute_rq1_prune_subgroups("livemonth_doa", km5a, sublabel[tr], None))
            ret_5a.append(float(d5a["retained_pos_rate"]))

            # Arm 6 (reusing exact backbone-agnostic km6)
            p6, _ = fit_gbdt_on_mask_with_optional_platt(
                bb, X_tr, y_tr, arm6_masks[f], X_te, outer_fold=f, seed=seed, apply_post_platt=True
            )
            oos["arm6_am_cal_cl"][te] = p6

            # Arm 7 (reusing exact psx_cal)
            p7, km7, d7 = fit_predict_arm7_cl_pu_hybrid(
                bb, X_tr, y_tr, X_te, outer_fold=f, rho_min=RHO_MIN_DEFAULT, seed=seed, psx_cal=psx_cal
            )
            oos["arm7_cl_pu_hybrid"][te] = p7
            rq1_7.append(_compute_rq1_prune_subgroups("livemonth_doa", km7, sublabel[tr], None))
            ret_7.append(float(d7["retained_pos_rate"]))

            # Arm 8
            p8, d8 = fit_predict_arm8_prior_gce(bb, X_tr, y_tr, X_te, outer_fold=f, q=GCE_Q_DEFAULT, seed=seed)
            oos["arm8_prior_gce"][te] = p8
            ess_8.append(float(d8["ess_pos_ratio"]))

        arms_eval: dict[str, Any] = {
            "ab_unsupervised_spend": spend_eval,
            "ab_probe_only": probe_eval,
        }
        for a in gbdt_arms:
            ev = _eval_livemonth_full(oos[a], y_clean, y_noisy, fnl, fnl_pd, burn5_all, burn5_nc, folds, False)
            if a == "arm5a_cal_cl_prune":
                ev["rq1"] = _avg_dict_list(rq1_5a)
                ev["mean_retained_pos_rate"] = round(float(np.mean(ret_5a)), 4)
            elif a == "arm6_am_cal_cl":
                ev["rq1"] = _avg_dict_list(rq1_arm6_folds)
                ev["mean_retained_pos_rate"] = round(float(np.mean(ret_arm6_folds)), 4)
            elif a == "arm7_cl_pu_hybrid":
                ev["rq1"] = _avg_dict_list(rq1_7)
                ev["mean_retained_pos_rate"] = round(float(np.mean(ret_7)), 4)
            elif a == "arm8_prior_gce":
                ev["mean_ess_pos_ratio"] = round(float(np.mean(ess_8)), 4)
            arms_eval[a] = ev

        boot_cmp = {
            "arm6_vs_arm1a_r3": paired_stratified_bootstrap(y_clean, oos["arm6_am_cal_cl"], oos["arm1a_raw"], 1000, seed),
            "arm6_vs_arm1b_r3": paired_stratified_bootstrap(y_clean, oos["arm6_am_cal_cl"], oos["arm1b_raw_cal"], 1000, seed),
            "arm6_vs_arm1a_burn5": paired_stratified_bootstrap(burn5_all, oos["arm6_am_cal_cl"], oos["arm1a_raw"], 1000, seed),
        }
        backbones_out[bb] = {"arms": arms_eval, "paired_bootstrap": boot_cmp}
        print(
            f"[Block E | {bb}] Done in {time.perf_counter() - t_bb:.1f}s | m1_all Arm6 R3 PR/ECE_q="
            f"({arms_eval['arm6_am_cal_cl']['r3_pr_auc']:.4f},{arms_eval['arm6_am_cal_cl']['r3_ece_q']:.4f}) "
            f"Burn5 Lift5={arms_eval['arm6_am_cal_cl']['burn5_lift5']:.2f}x rho={arms_eval['arm6_am_cal_cl']['spearman_fnl']:.3f}",
            flush=True,
        )

    dt = round(time.perf_counter() - t0, 2)
    print(f"[Block E] Done in {dt}s (N={n}, closers={int(np.sum(y_noisy))}, R3={int(np.sum(y_clean))})", flush=True)
    return {
        "runtime_sec": dt,
        "cohort_summary": {
            "n_total": int(n),
            "n_closers": int(np.sum(y_noisy == 1)),
            "n_r3_clean_pg": int(np.sum(y_clean == 1)),
            "n_r1_unsat": int(np.sum(reason_ca == 1)),
            "n_r2_not_int": int(np.sum(reason_ca == 2)),
            "n_non_closers": int(np.sum(y_noisy == 0)),
            "noisy_prevalence": round(float(np.mean(y_noisy)), 6),
            "clean_pg_prevalence": round(float(np.mean(y_clean)), 6),
            "split_sha256_m1_all": schema["livemonth"]["split_sha256_m1_all"],
        },
        "arms_evaluated": list(M1_ALL_ARMS),
        "backbones": backbones_out,
    }


# ---------------------------------------------------------------------------
# BLOCK G: Strict Out-Of-Time (OOT) Validation on Cohort 3A (R4)
# ---------------------------------------------------------------------------


def run_block_g(
    cohorts: dict[str, dict[str, Any]],
    seed: int = SEED,
) -> dict[str, Any]:
    """Block G: Strict chronological OOT split on Cohort 3A (t_cut <= 2009-05-15 vs > 2009-05-15)."""
    t0 = time.perf_counter()
    c3 = cohorts["cohort3a_full"]
    df = c3["df"].sort("UserID")
    x_c3 = c3["feature_cols"]

    tr_df = df.filter(pl.col("t_cut") <= OOT_CUTOFF).sort("UserID")
    te_df = df.filter(pl.col("t_cut") > OOT_CUTOFF).sort("UserID")

    uids_tr = set(tr_df["UserID"].to_list())
    uids_te = set(te_df["UserID"].to_list())
    overlap = len(uids_tr.intersection(uids_te))
    assert overlap == 0, f"OOT UserID leakage: {overlap} overlapping users"
    assert tr_df.height + te_df.height == df.height == 3729

    tcut_tr_min = tr_df["t_cut"].min()
    tcut_tr_max = tr_df["t_cut"].max()
    tcut_te_min = te_df["t_cut"].min()
    tcut_te_max = te_df["t_cut"].max()
    assert tcut_tr_max <= OOT_CUTOFF < tcut_te_min, f"OOT date violation: {tcut_tr_max} vs {tcut_te_min}"

    X_tr = tr_df.select(x_c3).to_numpy().astype(np.float64)
    y_tr = tr_df["y_noisy"].to_numpy().astype(np.int32)
    ten_tr = tr_df["pre_cut_tenure_days"].to_numpy().astype(np.float64)
    sub_tr = tr_df["rg_sublabel_group"].to_numpy()
    ev_tr = tr_df["event_type_first"].fill_null(-1).to_numpy().astype(np.int32)

    X_te = te_df.select(x_c3).to_numpy().astype(np.float64)
    y_te_noisy = te_df["y_noisy"].to_numpy().astype(np.int32)
    sub_te = te_df["rg_sublabel_group"].to_numpy()
    y_te_rep = te_df["y_repeat_rg"].to_numpy().astype(np.int32)

    m_strict_te = (sub_te == "CONTROL") | (sub_te == "VERIFIED_PG")
    y_strict_te = (sub_te[m_strict_te] == "VERIFIED_PG").astype(np.int32)
    m_cn_te = (sub_te == "CONTROL") | (sub_te == "NON_PG_NOISE") | (sub_te == "VERIFIED_PG")
    y_cn_te = (sub_te[m_cn_te] == "VERIFIED_PG").astype(np.int32)

    # Backbone-agnostic baselines
    p_spend_te = X_te[:, x_c3.index("total_turnover_log1p")].astype(np.float64)
    spend_eval = _eval_cohort3_full(p_spend_te, sub_te, y_te_rep, y_te_noisy, unsupervised=True)

    psx_probe, p_probe_te, _ = fit_predict_probe_variant(X_tr, y_tr, X_te, outer_fold=0, seed=seed)
    km6_oot, d6_oot = select_onesided_fp_prune_mask(y_tr, psx_probe, rho_min=RHO_MIN_DEFAULT)
    rq1_arm6 = _compute_rq1_prune_subgroups("cohort3a_full", km6_oot, sub_tr, ev_tr)
    probe_eval = _eval_cohort3_full(p_probe_te, sub_te, y_te_rep, y_te_noisy, unsupervised=False)

    backbones_out: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        psx_raw, inner_splits = compute_inner_oof_probs(bb, X_tr, y_tr, outer_fold=0, seed=seed)
        psx_cal, full_cal, cal_diag = cross_fit_oof_calibrator(psx_raw, y_tr, inner_splits)

        p1a = fit_predict_proba(bb, X_tr, y_tr, X_te, seed=seed)
        p1b = full_cal.predict(p1a)
        p2b, km2b, d2b = fit_predict_tenure_heuristic(bb, X_tr, y_tr, ten_tr, 30, X_te, seed=seed)
        p5a, km5a, d5a = fit_predict_cl_prune(bb, X_tr, y_tr, psx_cal, X_te, rho_min=RHO_MIN_DEFAULT, seed=seed)
        p6, _ = fit_gbdt_on_mask_with_optional_platt(
            bb, X_tr, y_tr, km6_oot, X_te, outer_fold=0, seed=seed, apply_post_platt=True
        )
        p7, km7, d7 = fit_predict_arm7_cl_pu_hybrid(
            bb, X_tr, y_tr, X_te, outer_fold=0, rho_min=RHO_MIN_DEFAULT, seed=seed, psx_cal=psx_cal
        )
        p8, d8 = fit_predict_arm8_prior_gce(bb, X_tr, y_tr, X_te, outer_fold=0, q=GCE_Q_DEFAULT, seed=seed)

        preds_map = {
            "arm1a_raw": p1a,
            "arm1b_raw_cal": p1b,
            "arm2b_heur_gt30d": p2b,
            "arm5a_cal_cl_prune": p5a,
            "arm6_am_cal_cl": p6,
            "arm7_cl_pu_hybrid": p7,
            "arm8_prior_gce": p8,
        }
        arms_eval: dict[str, Any] = {
            "ab_unsupervised_spend": spend_eval,
            "ab_probe_only": probe_eval,
        }
        for a, p_vec in preds_map.items():
            ev = _eval_cohort3_full(p_vec, sub_te, y_te_rep, y_te_noisy, unsupervised=False)
            if a == "arm2b_heur_gt30d":
                ev["retained_pos_rate"] = round(float(d2b["retained_pos_rate"]), 4)
            elif a == "arm5a_cal_cl_prune":
                ev["retained_pos_rate"] = round(float(d5a["retained_pos_rate"]), 4)
                ev["rq1"] = {k: round(v, 6) for k, v in _compute_rq1_prune_subgroups("cohort3a_full", km5a, sub_tr, ev_tr).items()}
            elif a == "arm6_am_cal_cl":
                ev["retained_pos_rate"] = round(float(d6_oot["retained_pos_rate"]), 4)
                ev["rq1"] = {k: round(v, 6) for k, v in rq1_arm6.items()}
            elif a == "arm7_cl_pu_hybrid":
                ev["retained_pos_rate"] = round(float(d7["retained_pos_rate"]), 4)
                ev["rq1"] = {k: round(v, 6) for k, v in _compute_rq1_prune_subgroups("cohort3a_full", km7, sub_tr, ev_tr).items()}
            elif a == "arm8_prior_gce":
                ev["ess_pos_ratio"] = round(float(d8["ess_pos_ratio"]), 4)
            elif a == "arm1b_raw_cal":
                ev["chosen_calibrator"] = cal_diag["chosen_calibrator"]
            arms_eval[a] = ev

        boot_oot = {
            "arm6_vs_arm1a": {
                "clean_strict": paired_stratified_bootstrap(y_strict_te, p6[m_strict_te], p1a[m_strict_te], 1000, seed),
                "ctrl_plus_noise": paired_stratified_bootstrap(y_cn_te, p6[m_cn_te], p1a[m_cn_te], 1000, seed),
                "repeat_rg": paired_stratified_bootstrap(y_te_rep, p6, p1a, 1000, seed),
            },
            "arm6_vs_arm1b": {
                "clean_strict": paired_stratified_bootstrap(y_strict_te, p6[m_strict_te], p1b[m_strict_te], 1000, seed),
                "ctrl_plus_noise": paired_stratified_bootstrap(y_cn_te, p6[m_cn_te], p1b[m_cn_te], 1000, seed),
                "repeat_rg": paired_stratified_bootstrap(y_te_rep, p6, p1b, 1000, seed),
            },
        }
        backbones_out[bb] = {"arms": arms_eval, "paired_bootstrap": boot_oot}

    def _sl_cnt(d_f: pl.DataFrame) -> dict[str, int]:
        vc = dict(d_f.group_by("rg_sublabel_group").len().iter_rows())
        return {k: int(vc.get(k, 0)) for k in ("CONTROL", "VERIFIED_PG", "AMBIGUOUS_RG", "NON_PG_NOISE")}

    dt = round(time.perf_counter() - t0, 2)
    lgb6 = backbones_out["lightgbm"]["arms"]["arm6_am_cal_cl"]
    lgb1a = backbones_out["lightgbm"]["arms"]["arm1a_raw"]
    print(
        f"[Block G] Done in {dt}s | OOT train={tr_df.height} (<={tcut_tr_max}) test={te_df.height} (>={tcut_te_min}) | "
        f"LGB Clean_Str PR/ECE_q: Arm1a=({lgb1a['clean_strict_pr_auc']:.4f},{lgb1a['clean_strict_ece_q']:.4f}) "
        f"vs Arm6=({lgb6['clean_strict_pr_auc']:.4f},{lgb6['clean_strict_ece_q']:.4f})",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "split_metadata": {
            "cutoff_date": OOT_CUTOFF.isoformat(),
            "n_train": int(tr_df.height),
            "n_test": int(te_df.height),
            "n_total": int(df.height),
            "overlap_user_ids": int(overlap),
            "t_cut_train_min": tcut_tr_min.isoformat(),
            "t_cut_train_max": tcut_tr_max.isoformat(),
            "t_cut_test_min": tcut_te_min.isoformat(),
            "t_cut_test_max": tcut_te_max.isoformat(),
            "train_sublabels": _sl_cnt(tr_df),
            "test_sublabels": _sl_cnt(te_df),
            "train_repeat_rg": int(tr_df["y_repeat_rg"].sum()),
            "test_repeat_rg": int(te_df["y_repeat_rg"].sum()),
        },
        "arms_evaluated": list(OOT_ARMS),
        "backbones": backbones_out,
    }


# ---------------------------------------------------------------------------
# BLOCK H: 5-Seed Repeated-CV + Nadeau-Bengio + Complete Holm-Bonferroni / BH
# ---------------------------------------------------------------------------


def _eval_fold_metrics_lm(
    p_f: np.ndarray,
    y_clean_f: np.ndarray,
    y_noisy_f: np.ndarray,
    fnl_f: np.ndarray,
    burn5_all_f: np.ndarray,
    burn5_nc_f: np.ndarray,
) -> dict[str, float]:
    nc = y_noisy_f == 0
    m_pg = compute_binary_metrics(y_clean_f, p_f)
    return {
        "r3_pr_auc": float(m_pg["pr_auc"]),
        "r3_auroc": float(m_pg["auroc"]),
        "r3_brier": float(m_pg["brier"]),
        "r3_ece_q": float(m_pg["ece_quantile"]),
        "burn5_pr_auc": float(average_precision_score(burn5_all_f, p_f)),
        "burn5_lift5": compute_lift_at_q(burn5_all_f, p_f, 0.05),
        "nc_burn5_pr_auc": float(average_precision_score(burn5_nc_f[nc], p_f[nc])),
        "nc_burn5_lift5": compute_lift_at_q(burn5_nc_f[nc], p_f[nc], 0.05),
        "spearman_fnl": _safe_spearman_val(p_f, fnl_f),
    }


def _eval_fold_metrics_c3(
    p_f: np.ndarray,
    sub_f: np.ndarray,
    y_rep_f: np.ndarray,
) -> dict[str, float]:
    m_s = (sub_f == "CONTROL") | (sub_f == "VERIFIED_PG")
    y_s = (sub_f[m_s] == "VERIFIED_PG").astype(np.int32)
    m_cn = (sub_f == "CONTROL") | (sub_f == "NON_PG_NOISE") | (sub_f == "VERIFIED_PG")
    y_cn = (sub_f[m_cn] == "VERIFIED_PG").astype(np.int32)
    ms = compute_binary_metrics(y_s, p_f[m_s])
    mcn = compute_binary_metrics(y_cn, p_f[m_cn])
    return {
        "clean_strict_pr_auc": float(ms["pr_auc"]),
        "clean_strict_brier": float(ms["brier"]),
        "clean_strict_ece_q": float(ms["ece_quantile"]),
        "ctrl_plus_noise_pr_auc": float(mcn["pr_auc"]),
        "ctrl_plus_noise_brier": float(mcn["brier"]),
        "ctrl_plus_noise_ece_q": float(mcn["ece_quantile"]),
        "repeat_rg_pr_auc": float(average_precision_score(y_rep_f, p_f)),
        "repeat_rg_lift10": compute_lift_at_q(y_rep_f, p_f, 0.10),
    }


def _run_repeated_cv_cohort(
    cname: str,
    c: dict[str, Any],
    merged_oos: pl.DataFrame,
    seeds: tuple[int, ...] = REPEATED_CV_SEEDS,
) -> dict[str, Any]:
    """Run 5-seed x 5-fold repeated CV for arm1a, arm1b, ab_probe_only, arm6 on one cohort."""
    X = c["X"]
    y_noisy = c["y_noisy"]
    uids = c["UserID"]
    sublabel = c["sublabel"]
    n = len(y_noisy)

    if cname == "livemonth_doa":
        strata_vec = c["reason_ca"]
        y_clean = c["y_clean_pg"]
        fnl = c["df"]["future_net_loss"].to_numpy().astype(np.float64)
        metric_keys = (
            "r3_pr_auc",
            "r3_auroc",
            "r3_brier",
            "r3_ece_q",
            "burn5_pr_auc",
            "burn5_lift5",
            "nc_burn5_pr_auc",
            "nc_burn5_lift5",
            "spearman_fnl",
        )
        lower_better = {"r3_brier", "r3_ece_q"}
    else:
        strata_vec = np.array([f"{g}_rep{r}" for g, r in zip(sublabel, c["y_repeat_rg"])])
        y_rep = c["y_repeat_rg"]
        metric_keys = (
            "clean_strict_pr_auc",
            "clean_strict_brier",
            "clean_strict_ece_q",
            "ctrl_plus_noise_pr_auc",
            "ctrl_plus_noise_brier",
            "ctrl_plus_noise_ece_q",
            "repeat_rg_pr_auc",
            "repeat_rg_lift10",
        )
        lower_better = {
            "clean_strict_brier",
            "clean_strict_ece_q",
            "ctrl_plus_noise_brier",
            "ctrl_plus_noise_ece_q",
        }

    oos_frozen = merged_oos.filter(pl.col("cohort") == cname).sort("UserID")
    assert np.array_equal(oos_frozen["UserID"].to_numpy(), uids)

    # Storage: bb -> arm -> seed_str -> pooled metrics, and bb -> arm -> list of 25 fold dicts
    seed_pooled: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        bb: {a: {} for a in REPEATED_CV_ARMS} for bb in VALID_BACKBONES
    }
    fold25: dict[str, dict[str, list[dict[str, float]]]] = {
        bb: {a: [] for a in REPEATED_CV_ARMS} for bb in VALID_BACKBONES
    }

    for s in seeds:
        t_s = time.perf_counter()
        folds_s = assign_stratified_folds(uids, strata_vec, seed=s)
        if s == 42:
            assert np.array_equal(folds_s, c["outer_fold"]), f"Seed 42 fold mismatch on {cname}"

        if cname == "livemonth_doa":
            burn5_all_s, _ = compute_fold_burn_targets(fnl, folds_s)
            burn5_nc_s, _ = compute_fold_burn_targets(fnl, folds_s, subset_mask=(y_noisy == 0))
        else:
            burn5_all_s = burn5_nc_s = None

        # Backbone-agnostic probe P_AM + Arm 6 masks for this seed
        probe_oos_s = np.empty(n, dtype=np.float64)
        arm6_masks_s: list[np.ndarray] = []
        for f in range(5):
            tr, te = folds_s != f, folds_s == f
            psx_p, p_te_p, _ = fit_predict_probe_variant(X[tr], y_noisy[tr], X[te], outer_fold=f, seed=s)
            probe_oos_s[te] = p_te_p
            if s != 42:
                km6, _ = select_onesided_fp_prune_mask(y_noisy[tr], psx_p, rho_min=RHO_MIN_DEFAULT)
                arm6_masks_s.append(km6)

        for bb in VALID_BACKBONES:
            bp = "lgbm" if bb == "lightgbm" else "catboost"
            if s == 42:
                oos_s: dict[str, np.ndarray] = {
                    "arm1a_raw": oos_frozen[f"{bp}_arm1a_raw"].to_numpy().astype(np.float64),
                    "arm1b_raw_cal": oos_frozen[f"{bp}_arm1b_raw_cal"].to_numpy().astype(np.float64),
                    "ab_probe_only": probe_oos_s,
                    "arm6_am_cal_cl": oos_frozen[f"{bp}_arm6_am_cal_cl"].to_numpy().astype(np.float64),
                }
            else:
                oos_s = {
                    "arm1a_raw": np.empty(n, dtype=np.float64),
                    "arm1b_raw_cal": np.empty(n, dtype=np.float64),
                    "ab_probe_only": probe_oos_s,
                    "arm6_am_cal_cl": np.empty(n, dtype=np.float64),
                }
                for f in range(5):
                    tr, te = folds_s != f, folds_s == f
                    X_tr, y_tr, X_te = X[tr], y_noisy[tr], X[te]

                    psx_raw, inner_splits = compute_inner_oof_probs(bb, X_tr, y_tr, outer_fold=f, seed=s)
                    _, full_cal, _ = cross_fit_oof_calibrator(psx_raw, y_tr, inner_splits)
                    p1a = fit_predict_proba(bb, X_tr, y_tr, X_te, seed=s)
                    oos_s["arm1a_raw"][te] = p1a
                    oos_s["arm1b_raw_cal"][te] = full_cal.predict(p1a)

                    p6, _ = fit_gbdt_on_mask_with_optional_platt(
                        bb, X_tr, y_tr, arm6_masks_s[f], X_te, outer_fold=f, seed=s, apply_post_platt=True
                    )
                    oos_s["arm6_am_cal_cl"][te] = p6

            # Score pooled (for this seed) & per-fold (5 folds -> appends to 25-fold list)
            for a in REPEATED_CV_ARMS:
                p_vec = oos_s[a]
                if cname == "livemonth_doa":
                    assert burn5_all_s is not None and burn5_nc_s is not None
                    pooled_m = _eval_fold_metrics_lm(p_vec, y_clean, y_noisy, fnl, burn5_all_s, burn5_nc_s)
                    for f in range(5):
                        fm = folds_s == f
                        fold25[bb][a].append(
                            _eval_fold_metrics_lm(
                                p_vec[fm], y_clean[fm], y_noisy[fm], fnl[fm], burn5_all_s[fm], burn5_nc_s[fm]
                            )
                        )
                else:
                    pooled_m = _eval_fold_metrics_c3(p_vec, sublabel, y_rep)
                    for f in range(5):
                        fm = folds_s == f
                        fold25[bb][a].append(_eval_fold_metrics_c3(p_vec[fm], sublabel[fm], y_rep[fm]))
                seed_pooled[bb][a][str(s)] = {k: round(v, 6) for k, v in pooled_m.items()}

        print(f"[Block H | {cname}] Seed {s} done in {time.perf_counter() - t_s:.1f}s", flush=True)

    # Summarize 5-seed pooled mean/std, 25-fold mean/std, and Nadeau-Bengio paired tests
    backbones_out: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        arms_summary: dict[str, Any] = {}
        for a in REPEATED_CV_ARMS:
            s_mean, s_std, f_mean, f_std = {}, {}, {}, {}
            for mk in metric_keys:
                sv = np.array([seed_pooled[bb][a][str(s)][mk] for s in seeds], dtype=np.float64)
                fv = np.array([fd[mk] for fd in fold25[bb][a]], dtype=np.float64)
                s_mean[mk] = round(float(np.mean(sv)), 6)
                s_std[mk] = round(float(np.std(sv, ddof=1)), 6)
                f_mean[mk] = round(float(np.mean(fv)), 6)
                f_std[mk] = round(float(np.std(fv, ddof=1)), 6)
            arms_summary[a] = {
                "seed_pooled_mean": s_mean,
                "seed_pooled_std": s_std,
                "fold25_mean": f_mean,
                "fold25_std": f_std,
                "by_seed_pooled": seed_pooled[bb][a],
            }

        nb_tests: dict[str, dict[str, Any]] = {}
        for cmp_name, arm_a, arm_b in (
            ("arm6_minus_arm1a", "arm6_am_cal_cl", "arm1a_raw"),
            ("arm6_minus_arm1b", "arm6_am_cal_cl", "arm1b_raw_cal"),
            ("arm6_minus_probe_only", "arm6_am_cal_cl", "ab_probe_only"),
            ("probe_only_minus_arm1a", "ab_probe_only", "arm1a_raw"),
        ):
            nb_tests[cmp_name] = {}
            for mk in metric_keys:
                va = np.array([fd[mk] for fd in fold25[bb][arm_a]], dtype=np.float64)
                vb = np.array([fd[mk] for fd in fold25[bb][arm_b]], dtype=np.float64)
                nb_tests[cmp_name][mk] = nadeau_bengio_paired_test(
                    va, vb, test_train_ratio=NB_RATIO, lower_is_better=(mk in lower_better)
                )

        backbones_out[bb] = {
            "arms": arms_summary,
            "nadeau_bengio_paired_tests": nb_tests,
        }

    return {
        "n_users": int(n),
        "n_seeds": len(seeds),
        "n_folds_total": 5 * len(seeds),
        "seeds": list(seeds),
        "backbones": backbones_out,
    }


def compile_multiple_testing_table(
    part1: dict[str, Any],
    block_g: dict[str, Any],
    block_h_cohorts: dict[str, Any],
) -> dict[str, Any]:
    """Compile complete Holm-Bonferroni & BH-FDR adjustments across all reported primary tests."""
    raw_tests: list[dict[str, Any]] = []

    # Family 1: 5-Seed Repeated-CV Nadeau-Bengio Primary Tests (44 tests: Arm 6 vs Arm 1a & 1b)
    lm_primary_metrics = ("r3_pr_auc", "r3_ece_q", "burn5_pr_auc", "burn5_lift5", "nc_burn5_lift5", "spearman_fnl")
    c3_primary_metrics = (
        "clean_strict_pr_auc",
        "clean_strict_ece_q",
        "ctrl_plus_noise_pr_auc",
        "ctrl_plus_noise_ece_q",
        "repeat_rg_pr_auc",
    )
    for cname, mlist in (("livemonth_doa", lm_primary_metrics), ("cohort3a_full", c3_primary_metrics)):
        for bb in VALID_BACKBONES:
            nb = block_h_cohorts[cname]["backbones"][bb]["nadeau_bengio_paired_tests"]
            for cmp_k in ("arm6_minus_arm1a", "arm6_minus_arm1b"):
                for mk in mlist:
                    res = nb[cmp_k][mk]
                    raw_tests.append(
                        {
                            "id": f"nb_{cname}_{bb}_{cmp_k}_{mk}",
                            "family": "repeated_cv_nb",
                            "cohort": cname,
                            "backbone": bb,
                            "comparison": cmp_k,
                            "metric": mk,
                            "test_type": "nadeau_bengio_5x5",
                            "est": res["est"],
                            "raw_p": res["p_val"],
                        }
                    )

    # Family 2: Contour 3 Selectivity, Exposure-Normalized R3 Harm & Acute Repeat-RG (from Part 1 B & C)
    bb_b = part1["block_b"]
    for rule_k in ("fold_mean_rate", "ge_2of4", "ge_3of4"):
        s6 = bb_b["livemonth_doa_530_closers"][rule_k]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
        raw_tests.append(
            {
                "id": f"sel_lm_arm6_vs1_{rule_k}",
                "family": "contour3_selectivity_harm",
                "cohort": "livemonth_doa",
                "backbone": "agnostic",
                "comparison": f"arm6_selectivity_vs_1_{rule_k}",
                "metric": "noise_selectivity",
                "test_type": "stratified_bootstrap_1000",
                "est": s6["est"],
                "raw_p": s6["p_val"],
            }
        )
    for ref_k in ("arm6_minus_arm5a_lightgbm", "arm6_minus_arm5a_catboost"):
        d_s = bb_b["livemonth_doa_530_closers"]["fold_mean_rate"]["paired_diffs"][ref_k]
        raw_tests.append(
            {
                "id": f"sel_lm_{ref_k}_fold_mean",
                "family": "contour3_selectivity_harm",
                "cohort": "livemonth_doa",
                "backbone": "agnostic",
                "comparison": f"{ref_k}_fold_mean",
                "metric": "delta_selectivity",
                "test_type": "stratified_bootstrap_1000",
                "est": d_s["est"],
                "raw_p": d_s["p_val"],
            }
        )
    s6_c3 = bb_b["cohort3a_1985_rg"]["fold_mean_rate"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    raw_tests.append(
        {
            "id": "sel_c3a_arm6_vs1_fold_mean",
            "family": "contour3_selectivity_harm",
            "cohort": "cohort3a_full",
            "backbone": "agnostic",
            "comparison": "arm6_selectivity_vs_1_fold_mean",
            "metric": "noise_selectivity",
            "test_type": "stratified_bootstrap_1000",
            "est": s6_c3["est"],
            "raw_p": s6_c3["p_val"],
        }
    )

    bb_c = part1["block_c"]["arms"]["arm6_am_cal_cl"]
    for rule_k in ("ge_2of4", "ge_3of4"):
        raw_tests.append(
            {
                "id": f"r3_burn5_arm6_{rule_k}",
                "family": "contour3_selectivity_harm",
                "cohort": "livemonth_r3",
                "backbone": "agnostic",
                "comparison": f"arm6_ret_vs_pru_{rule_k}",
                "metric": "burn5_rate_ratio",
                "test_type": "fisher_exact_2sided",
                "est": bb_c[rule_k]["burn5_ratio"],
                "raw_p": bb_c[rule_k]["burn5_fisher_p"],
            }
        )
        for mk in ("future_net_loss", "future_net_loss_per_day", "future_net_loss_per_open_month", "total_span_days"):
            st = bb_c[rule_k]["metrics"][mk]
            raw_tests.append(
                {
                    "id": f"r3_mwu_arm6_{rule_k}_{mk}",
                    "family": "contour3_selectivity_harm",
                    "cohort": "livemonth_r3",
                    "backbone": "agnostic",
                    "comparison": f"arm6_ret_vs_pru_{rule_k}",
                    "metric": mk,
                    "test_type": "mann_whitney_u_2sided",
                    "est": st["cliffs_delta"],
                    "raw_p": st["mwu_p"],
                }
            )
    for a_rep in ("arm6_am_cal_cl", "arm5a_lightgbm", "arm5a_catboost"):
        ac = bb_b["cohort3a_repeat_rg_exact_fisher"]["ge_2of4"][a_rep]["acute_span_le30d"]
        raw_tests.append(
            {
                "id": f"c3a_acute_reprg_{a_rep}_ge2of4",
                "family": "contour3_selectivity_harm",
                "cohort": "cohort3a_acute_le30d",
                "backbone": "agnostic" if a_rep == "arm6_am_cal_cl" else a_rep.split("_")[1],
                "comparison": f"{a_rep}_ret_vs_pru_ge2of4",
                "metric": "repeat_rg_odds_ratio",
                "test_type": "fisher_exact_2sided",
                "est": ac["odds_ratio"],
                "raw_p": ac["fisher_p_two_sided"],
            }
        )

    # Family 3: Strict Out-Of-Time (OOT) Paired Bootstrap Tests (20 tests from Block G)
    for bb in VALID_BACKBONES:
        boot_g = block_g["backbones"][bb]["paired_bootstrap"]
        for cmp_k in ("arm6_vs_arm1a", "arm6_vs_arm1b"):
            for tgt_k, mks in (
                ("clean_strict", ("delta_pr_auc", "delta_ece_q")),
                ("ctrl_plus_noise", ("delta_pr_auc", "delta_ece_q")),
                ("repeat_rg", ("delta_pr_auc",)),
            ):
                for mk in mks:
                    b_res = boot_g[cmp_k][tgt_k][mk]
                    raw_tests.append(
                        {
                            "id": f"oot_{bb}_{cmp_k}_{tgt_k}_{mk}",
                            "family": "oot_validation",
                            "cohort": "cohort3a_oot_test",
                            "backbone": bb,
                            "comparison": cmp_k,
                            "metric": f"{tgt_k}_{mk}",
                            "test_type": "stratified_bootstrap_1000",
                            "est": b_res["delta"],
                            "raw_p": b_res["p_val"],
                        }
                    )

    # Family 4: Split-Taxonomy XAI Oracle Alignment Tests (12 tests from Part 1 Block I)
    b_i = part1["block_i"]["cohorts"]
    for cname, modes in (
        ("livemonth_doa", ("tree_path_dependent", "interventional_ipw")),
        ("cohort3a_full", ("tree_path_dependent",)),
    ):
        for bb in VALID_BACKBONES:
            for mode in modes:
                oa = b_i[cname]["backbones"][bb][mode]["oracle_alignment"]["arm6_am_cal_cl"]
                for mk in ("delta_split_group_l1_vs_arm1a", "delta_cosine_vs_arm1a"):
                    st = oa[mk]
                    raw_tests.append(
                        {
                            "id": f"xai_{cname}_{bb}_{mode}_{mk}",
                            "family": "xai_oracle_alignment",
                            "cohort": cname,
                            "backbone": bb,
                            "comparison": f"arm6_vs_arm1a_{mode}",
                            "metric": mk,
                            "test_type": "paired_bootstrap_1000",
                            "est": st["est"],
                            "raw_p": st["p_val"],
                        }
                    )

    # Global adjustment across ALL M primary tests
    global_adj = holm_bonferroni_and_bh(raw_tests)

    # Per-family adjustment attached to each test & summarized
    fam_names = sorted(set(t["family"] for t in raw_tests))
    fam_lookup: dict[str, dict[str, Any]] = {}
    fam_summary: dict[str, Any] = {}
    for fam in fam_names:
        sub_raw = [t for t in raw_tests if t["family"] == fam]
        sub_adj = holm_bonferroni_and_bh(sub_raw)
        for item in sub_adj:
            fam_lookup[item["id"]] = item
        fam_summary[fam] = {
            "m_tests": len(sub_adj),
            "n_sig_raw_005": sum(1 for x in sub_adj if x["raw_p"] < 0.05),
            "n_sig_holm_family_005": sum(1 for x in sub_adj if x["sig_holm_005"]),
            "n_sig_bh_family_005": sum(1 for x in sub_adj if x["sig_bh_005"]),
        }

    final_tests: list[dict[str, Any]] = []
    for g_item in global_adj:
        f_item = fam_lookup[g_item["id"]]
        final_tests.append(
            {
                **g_item,
                "p_holm_family": f_item["p_holm"],
                "q_bh_family": f_item["q_bh"],
                "sig_holm_family_005": f_item["sig_holm_005"],
                "sig_bh_family_005": f_item["sig_bh_005"],
            }
        )

    for fam in fam_names:
        sub_g = [x for x in final_tests if x["family"] == fam]
        fam_summary[fam]["n_sig_holm_global_005"] = sum(1 for x in sub_g if x["sig_holm_005"])
        fam_summary[fam]["n_sig_bh_global_005"] = sum(1 for x in sub_g if x["sig_bh_005"])

    return {
        "m_total_primary_tests": len(final_tests),
        "n_sig_raw_005": sum(1 for x in final_tests if x["raw_p"] < 0.05),
        "n_sig_holm_global_005": sum(1 for x in final_tests if x["sig_holm_005"]),
        "n_sig_bh_global_005": sum(1 for x in final_tests if x["sig_bh_005"]),
        "family_summaries": fam_summary,
        "tests": final_tests,
    }


def run_block_h(
    cohorts: dict[str, dict[str, Any]],
    merged_oos: pl.DataFrame,
    part1: dict[str, Any],
    block_g: dict[str, Any],
    seeds: tuple[int, ...] = REPEATED_CV_SEEDS,
) -> dict[str, Any]:
    """Block H: 5-seed x 5-fold repeated CV + Nadeau-Bengio tests + complete Holm-Bonferroni & BH-FDR."""
    t0 = time.perf_counter()
    cohorts_h: dict[str, Any] = {}
    for cname in ("livemonth_doa", "cohort3a_full"):
        cohorts_h[cname] = _run_repeated_cv_cohort(cname, cohorts[cname], merged_oos, seeds=seeds)

    mt_table = compile_multiple_testing_table(part1=part1, block_g=block_g, block_h_cohorts=cohorts_h)
    dt = round(time.perf_counter() - t0, 2)
    print(
        f"[Block H] Done in {dt}s | 5x5 CV seeds={list(seeds)} | M={mt_table['m_total_primary_tests']} primary tests: "
        f"raw<0.05={mt_table['n_sig_raw_005']}, Holm-global<0.05={mt_table['n_sig_holm_global_005']}, "
        f"BH-global<0.05={mt_table['n_sig_bh_global_005']}",
        flush=True,
    )
    return {
        "runtime_sec": dt,
        "seeds": list(seeds),
        "n_folds_per_seed": 5,
        "nadeau_bengio_test_train_ratio": NB_RATIO,
        "arms_evaluated": list(REPEATED_CV_ARMS),
        "cohorts": cohorts_h,
        "multiple_testing": mt_table,
    }


# ---------------------------------------------------------------------------
# Report Renderer (Strictly <= 200 Lines, Matching Section 5 of phase6A.md)
# ---------------------------------------------------------------------------


def render_phase6a_audit_report(
    hardening: dict[str, Any],
    bib_manifest: dict[str, Any],
    pytest_note: str = "Pending final pytest -v verification.",
    max_lines: int = 200,
) -> str:
    """Render compact 6-section Phase 6A forensic hardening audit report strictly <= 200 lines."""
    ba = hardening["block_a"]
    bb = hardening["block_b"]
    bc = hardening["block_c"]
    bd = hardening["block_d"]
    be = hardening["block_e"]
    bf = hardening["block_f"]
    bg = hardening["block_g"]
    bh = hardening["block_h"]
    bi = hardening["block_i"]

    # Section 1: API Bibliography stats
    bc_cnt = bib_manifest["counts"]
    entries = bib_manifest["entries"]
    unver = [e for e in entries if e.get("status") != "VERIFIED_INCLUDE"]
    ver_n = int(bc_cnt.get("verified_included", sum(1 for e in entries if e.get("status") == "VERIFIED_INCLUDE")))
    cand_n = int(bc_cnt.get("candidates_queried", len(entries)))
    unver_summary = ", ".join(
        f"`{e['bib_key']}` (HTTP {e.get('http_status')}, `{e.get('status')}`)" for e in unver
    ) or "None"
    trer = next((e for e in entries if "trerotola" in e["bib_key"].lower()), None)
    trer_note = (
        f"`{trer['bib_key']}` -> `{trer.get('status')}` (HTTP {trer.get('http_status')}; Bitcoin fraud title, no cleanlab verification)"
        if trer is not None
        else "`trerotola` not present"
    )
    key_checks = []
    for k_chk in ("idrees2026", "morampudi2026", "chibane2025"):
        ent = next((e for e in entries if e["bib_key"] == k_chk), None)
        if ent is not None:
            key_checks.append(f"`{k_chk}`={ent['status']}/HTTP{ent['http_status']}({ent['source_api']})")
    drops = "; ".join(f"`{d['bib_key']}` ({d['reason'].split('(')[0].strip().rstrip('.')})" for d in bib_manifest.get("explicit_drops", []))

    # Section 2: Block A + F active365 + NaN audit
    a1b_cb = ba["arm1b_calibration_pr_audit"]["catboost"]
    a1b_lg = ba["arm1b_calibration_pr_audit"]["lightgbm"]
    m_rec = ba["cohort3_matching_reconciliation"]
    f1a2 = ba["fig1a2_vs_p15_reconciliation"]["features"]
    bss_l = ba["livemonth_brier_skill_scores"]["lightgbm"]
    bss_c = ba["livemonth_brier_skill_scores"]["catboost"]
    ess_lm_l = ba["ess_global_vs_positive_class"]["livemonth_doa"]["lightgbm"]
    ess_lm_c = ba["ess_global_vs_positive_class"]["livemonth_doa"]["catboost"]
    a365 = bf["active365_dropped_audit"]["dropped_verified_pg_summary"]
    r30_3a = bf["conditional_nan_rate_audit"]["cohort3a_full"]["recent30_vs_prior_turnover_ratio"]["rg_case_vs_control"]
    r30_3b = bf["conditional_nan_rate_audit"]["cohort3b_act365"]["recent30_vs_prior_turnover_ratio"]["rg_case_vs_control"]

    lines: list[str] = [
        "# Phase 6A Forensic Hardening Audit (`DEC-008`)",
        f"- **Artifacts:** `experiments/phase6a_hardening.json` (Blocks A-I, 0 NaNs), `experiments/verified_bib_manifest.json`, `manuscript/references_verified.bib` | **Runtime:** Part1 `{hardening['part1_runtime_sec']:.1f}s` + Part2 `{hardening['part2_runtime_sec']:.1f}s` | **`pytest`:** {pytest_note}",
        "",
        "## 1. API Bibliography Audit (`Section 3.1`)",
        f"- **Verified HTTP-200 Entries:** `{ver_n}/{cand_n}` written to `manuscript/references_verified.bib` (100% Crossref/PubMed/arXiv HTTP 200; 0 fabricated titles/authors). **Policy Drops:** {drops}.",
        f"- **Excluded / Checked Records:** Excluded: {trer_note}. Key HTTP-200 verifications: {', '.join(key_checks)}.",
        "",
        "## 2. Code-vs-Math & Accounting Audit (`Block A` & `Block F` Diagnostics)",
        f"- **Arm 3a Code Audit:** `src/models/pu_learning.py` executes Elkan-Noto (2008) Sec. 3 **weighted-unlabeled refit** (`w_pos_u = clip(((1-c)/c)*(g_u/(1-g_u)),0,1)`), NOT post-hoc `p/c` rescaling (`main.tex` L187 conflict logged for Phase 6B).",
        f"- **Arm 1b PR-AUC:** Fold-local Platt is strictly monotonic (`max |dPR|`: LGB `{a1b_lg['max_abs_fold_pr_auc_diff']:.1e}`, CB `{a1b_cb['max_abs_fold_pr_auc_diff']:.1e}`; CB mean fold PR `{a1b_cb['arm1a_mean_fold_pr_auc']:.5f}` == `{a1b_cb['arm1b_mean_fold_pr_auc']:.5f}`), whereas fold-varying Platt slopes shift cross-fold pooling (CB pooled `{a1b_cb['arm1a_pooled_pr_auc']:.5f}` -> `{a1b_cb['arm1b_pooled_pr_auc']:.5f}`).",
        f"- **Cohort 3 Matching & Nulls:** `{m_rec['decomposition_by_pass']['primary_1to1_exact_day_matches']}` primary + `{m_rec['decomposition_by_pass']['fallback_pass_matches']}` fallback = `2,066` AND `{m_rec['decomposition_by_date_diff']['zero_day_diff_controls']}` exact-0d + `{m_rec['decomposition_by_date_diff']['nonzero_day_diff_controls']}` nonzero-diff (`123d, 601d`) = `2,066`; `3` dropped null-`RGFirst_Date` cases = `{m_rec['null_rgfirst_date_cases']['sublabel_counts']['VERIFIED_PG']}` `VERIFIED_PG` + `{m_rec['null_rgfirst_date_cases']['sublabel_counts']['AMBIGUOUS_RG']}` `AMBIGUOUS_RG`.",
        f"- **Fig 1A2 vs p.15:** p.15 quoted Arm 5a Cliff's `d` (`+{f1a2['m1_total_stake_log1p']['arm5a_lgb_cliffs_d']:.2f}` to `+{f1a2['m1_sd_daily_stake_log1p']['arm5a_cb_cliffs_d']:.2f}`), while Fig 3A2 plots Arm 6 (`+{f1a2['m1_total_stake_log1p']['arm6_cliffs_d']:.2f}` stake, `+{f1a2['m1_sd_daily_stake_log1p']['arm6_cliffs_d']:.2f}` SD, `+{f1a2['m1_active_days']['arm6_cliffs_d']:.2f}` active days, `+{f1a2['m1_stake_slope']['arm6_cliffs_d']:.2f}` slope).",
        f"- **LiveMonth R3 BSS:** `arm1a` LGB/CB=`{bss_l['arm1a_raw']['r3']['bss']:+.4f}/{bss_c['arm1a_raw']['r3']['bss']:+.4f}`, `arm1b`=`{bss_l['arm1b_raw_cal']['r3']['bss']:+.4f}/{bss_c['arm1b_raw_cal']['r3']['bss']:+.4f}`, `arm5a`=`{bss_l['arm5a_cal_cl_prune']['r3']['bss']:+.4f}/{bss_c['arm5a_cal_cl_prune']['r3']['bss']:+.4f}`, `arm6`=`{bss_l['arm6_am_cal_cl']['r3']['bss']:+.4f}/{bss_c['arm6_am_cal_cl']['r3']['bss']:+.4f}` (const `Brier={bss_l['arm1a_raw']['r3']['brier_const']:.5f}`).",
        f"- **Global vs Pos-Class ESS (`LiveMonth`):** `4b` global/pos LGB=`{ess_lm_l['arm4b_cl_std_reweight']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_l['arm4b_cl_std_reweight']['pos_class_ess_ratio_mean']*100:.1f}%` (CB `{ess_lm_c['arm4b_cl_std_reweight']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_c['arm4b_cl_std_reweight']['pos_class_ess_ratio_mean']*100:.1f}%`), `5b`=`{ess_lm_l['arm5b_cal_cl_reweight']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_l['arm5b_cal_cl_reweight']['pos_class_ess_ratio_mean']*100:.1f}%` (CB `{ess_lm_c['arm5b_cal_cl_reweight']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_c['arm5b_cal_cl_reweight']['pos_class_ess_ratio_mean']*100:.1f}%`), `5c`=`{ess_lm_l['arm5c_cal_cl_reweight_bounded']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_l['arm5c_cal_cl_reweight_bounded']['pos_class_ess_ratio_mean']*100:.1f}%` (CB `{ess_lm_c['arm5c_cal_cl_reweight_bounded']['global_ess_ratio_mean']*100:.1f}%/{ess_lm_c['arm5c_cal_cl_reweight_bounded']['pos_class_ess_ratio_mean']*100:.1f}%`).",
        f"- **`active365` & Conditional NaN Audit:** `{a365['event2_account_closure_reopening_n']}/418` (`{a365['event2_account_closure_reopening_pct']:.1f}%`) dropped `VERIFIED_PG` are `Event=2` (`{a365['event2_interv2_reopened_after_se_n']}`/`{a365['event2_interv2_reopened_after_se_pct']:.1f}%` reopened after SE; `{a365['event2_interv16_remains_closed_n']}`/`{a365['event2_interv16_remains_closed_pct']:.1f}%` remain closed). `recent30_vs_prior` NaN: C3A RG `{r30_3a['pos_nan_pct']:.1f}%` vs CTRL `{r30_3a['neg_nan_pct']:.1f}%` (`p={r30_3a['fisher_p_two_sided']}`); C3B RG `{r30_3b['pos_nan_pct']:.1f}%` vs CTRL `{r30_3b['neg_nan_pct']:.1f}%` (`p={r30_3b['fisher_p_two_sided']}`).",
        "",
        "## 3. Table 1 — Arm 6 Ablation (`Block D`), `LiveMonth m1_all` (`Block E`) & `Cohort 3` OOT (`Block G`)",
        "**(a) Arm 6 Component Ablation (`LGB / CB`):**",
        "| Variant | LM R3 PR | LM R3 ECE_q | LM Burn5 L5 | LM rho(FNL) | C3A Str PR | C3A Str ECE_q | C1A-35/0 PR (Rec%) | C1A-35/0 ECE_q | C1B-5%s42 PR/ECE_q |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    d_lm = bd["livemonth_doa"]["backbones"]
    d_c3 = bd["cohort3a_full"]["backbones"]
    d_1a = bd["contour1a"]["fp35_fn0"]["backbones"]
    d_1b = bd["contour1b_5pct_fp35_fn0_seed42"]["backbones"]
    ab_order = (
        ("ab_unsupervised_spend", "unsup_spend"),
        ("ab_probe_only", "probe_only"),
        ("arm1a_raw", "arm1a_raw"),
        ("arm1b_raw_cal", "arm1b_raw_cal"),
        ("arm5a_cal_cl_prune", "arm5a_cl_pr"),
        ("ab_gbdt_onesided_platt", "gbdt_1s_pl"),
        ("ab_arm6_no_postplatt", "arm6_noPl"),
        ("arm6_am_cal_cl", "arm6_C0.5"),
        ("ab_arm6_C005", "arm6_C0.05"),
        ("ab_arm6_C50", "arm6_C5.0"),
        ("ab_arm6_missing_ind", "arm6_missInd"),
    )
    for ak, lbl in ab_order:
        ll, lc = d_lm["lightgbm"]["arms"][ak], d_lm["catboost"]["arms"][ak]
        cl, cc = d_c3["lightgbm"]["arms"][ak], d_c3["catboost"]["arms"][ak]
        a1l, a1c = d_1a["lightgbm"]["arms"][ak], d_1a["catboost"]["arms"][ak]
        b1l, b1c = d_1b["lightgbm"]["arms"][ak], d_1b["catboost"]["arms"][ak]
        if ak in ("ab_unsupervised_spend", "ab_probe_only"):
            e_lm = "N/A" if not ll["prob_metrics_applicable"] else f"{ll['r3_ece_q']:.4f}"
            e_c3 = "N/A" if not cl["prob_metrics_applicable"] else f"{cl['clean_strict_ece_q']:.4f}"
            e_1a = "N/A" if not a1l.get("prob_metrics_applicable", True) else f"{a1l['pooled']['ece_quantile']:.4f}"
            e_1b = "N/A" if not b1l.get("prob_metrics_applicable", True) else f"{b1l['pooled']['ece_quantile']:.4f}"
            rec_s = f"{a1l.get('oracle_recovery_pr_auc_pct', 0.0):+.0f}%"
            lines.append(
                f"| `{lbl}` | {ll['r3_pr_auc']:.4f} | {e_lm} | {ll['burn5_lift5']:.2f}x | {ll['spearman_fnl']:.3f} | "
                f"{cl['clean_strict_pr_auc']:.4f} | {e_c3} | {a1l['pooled']['pr_auc']:.4f} ({rec_s}) | {e_1a} | "
                f"{b1l['pooled']['pr_auc']:.4f}/{e_1b} |"
            )
        else:
            r_l = a1l.get("oracle_recovery_pr_auc_pct", 0.0)
            r_c = a1c.get("oracle_recovery_pr_auc_pct", 0.0)
            lines.append(
                f"| `{lbl}` | {ll['r3_pr_auc']:.4f}/{lc['r3_pr_auc']:.4f} | {ll['r3_ece_q']:.4f}/{lc['r3_ece_q']:.4f} | "
                f"{ll['burn5_lift5']:.2f}/{lc['burn5_lift5']:.2f}x | {ll['spearman_fnl']:.3f}/{lc['spearman_fnl']:.3f} | "
                f"{cl['clean_strict_pr_auc']:.4f}/{cc['clean_strict_pr_auc']:.4f} | {cl['clean_strict_ece_q']:.4f}/{cc['clean_strict_ece_q']:.4f} | "
                f"{a1l['pooled']['pr_auc']:.4f}/{a1c['pooled']['pr_auc']:.4f} ({r_l:+.0f}/{r_c:+.0f}%) | "
                f"{a1l['pooled']['ece_quantile']:.4f}/{a1c['pooled']['ece_quantile']:.4f} | "
                f"{b1l['pooled']['pr_auc']:.3f}/{b1c['pooled']['pr_auc']:.3f} ({b1l['pooled']['ece_quantile']:.3f}/{b1c['pooled']['ece_quantile']:.3f}) |"
            )

    # 1-line Contour 1A FP20/FN0 & FP35/FN20 component summary
    d1_20 = bd["contour1a"]["fp20_fn0"]["backbones"]["lightgbm"]["arms"]
    d1_3520 = bd["contour1a"]["fp35_fn20"]["backbones"]["lightgbm"]["arms"]
    lines.append(
        f"- **Contour 1A Component Check (`LGB`):** `FP20/0` PR/ECE_q: `1a`=({d1_20['arm1a_raw']['pooled']['pr_auc']:.4f},{d1_20['arm1a_raw']['pooled']['ece_quantile']:.4f}), `gbdt_1s_pl`=({d1_20['ab_gbdt_onesided_platt']['pooled']['pr_auc']:.4f},{d1_20['ab_gbdt_onesided_platt']['pooled']['ece_quantile']:.4f}, FP-rec `{d1_20['ab_gbdt_onesided_platt']['rq1']['fp_prune_recall']*100:.1f}%`), `arm6_noPl`=({d1_20['ab_arm6_no_postplatt']['pooled']['pr_auc']:.4f},{d1_20['ab_arm6_no_postplatt']['pooled']['ece_quantile']:.4f}), `arm6`=({d1_20['arm6_am_cal_cl']['pooled']['pr_auc']:.4f},{d1_20['arm6_am_cal_cl']['pooled']['ece_quantile']:.4f}, FP-rec `{d1_20['arm6_am_cal_cl']['rq1']['fp_prune_recall']*100:.1f}%`); `FP35/20`: `gbdt_1s_pl` FP-rec `{d1_3520['ab_gbdt_onesided_platt']['rq1']['fp_prune_recall']*100:.1f}%` vs `arm6` `{d1_3520['arm6_am_cal_cl']['rq1']['fp_prune_recall']*100:.1f}%` (`ECE_q` `{d1_3520['ab_arm6_no_postplatt']['pooled']['ece_quantile']:.4f}` -> `{d1_3520['arm6_am_cal_cl']['pooled']['ece_quantile']:.4f}`)."
    )

    # Table 1(b): Block E (LiveMonth m1_all) + Block G (Cohort 3A OOT)
    oot_m = bg["split_metadata"]
    lines.extend(
        [
            "",
            f"**(b) `LiveMonth m1_all` (`N=23,147`, Block E) & `Cohort 3A` Strict OOT (`train={oot_m['n_train']} <= {oot_m['t_cut_train_max']}`, `test={oot_m['n_test']} >= {oot_m['t_cut_test_min']}`, Block G, `LGB / CB`):**",
            "| Arm | m1_all R3 PR | m1_all R3 ECE_q | m1_all B5 L5 | m1_all NC L5 | m1_all rho | OOT Str PR/ECE_q | OOT C+N PR/ECE_q | OOT RepRG PR/L10 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    e_bb = be["backbones"]
    g_bb = bg["backbones"]
    for ak, lbl in (
        ("ab_unsupervised_spend", "unsup_spend"),
        ("ab_probe_only", "probe_only"),
        ("arm1a_raw", "arm1a_raw"),
        ("arm1b_raw_cal", "arm1b_raw_cal"),
        ("arm2b_heur_gt30d", "arm2b_gt30d"),
        ("arm5a_cal_cl_prune", "arm5a_cl_pr"),
        ("arm6_am_cal_cl", "arm6_am_cl"),
        ("arm7_cl_pu_hybrid", "arm7_cl_pu"),
        ("arm8_prior_gce", "arm8_gce"),
    ):
        el = e_bb["lightgbm"]["arms"].get(ak)
        ec = e_bb["catboost"]["arms"].get(ak)
        gl = g_bb["lightgbm"]["arms"].get(ak)
        gc = g_bb["catboost"]["arms"].get(ak)
        if el is None:
            m1_cols = "N/A | N/A | N/A | N/A | N/A"
        elif ak in ("ab_unsupervised_spend", "ab_probe_only"):
            e_s = "N/A" if not el["prob_metrics_applicable"] else f"{el['r3_ece_q']:.4f}"
            m1_cols = f"{el['r3_pr_auc']:.4f} | {e_s} | {el['burn5_lift5']:.2f}x | {el['nc_burn5_lift5']:.2f}x | {el['spearman_fnl']:.3f}"
        else:
            m1_cols = (
                f"{el['r3_pr_auc']:.4f}/{ec['r3_pr_auc']:.4f} | {el['r3_ece_q']:.4f}/{ec['r3_ece_q']:.4f} | "
                f"{el['burn5_lift5']:.2f}/{ec['burn5_lift5']:.2f}x | {el['nc_burn5_lift5']:.2f}/{ec['nc_burn5_lift5']:.2f}x | "
                f"{el['spearman_fnl']:.3f}/{ec['spearman_fnl']:.3f}"
            )
        if ak in ("ab_unsupervised_spend", "ab_probe_only"):
            es = "N/A" if not gl["prob_metrics_applicable"] else f"{gl['clean_strict_ece_q']:.3f}"
            ecn = "N/A" if not gl["prob_metrics_applicable"] else f"{gl['ctrl_plus_noise_ece_q']:.3f}"
            oot_cols = (
                f"{gl['clean_strict_pr_auc']:.4f}/{es} | {gl['ctrl_plus_noise_pr_auc']:.4f}/{ecn} | "
                f"{gl['repeat_rg_pr_auc']:.4f}/{gl['repeat_rg_lift10']:.2f}x"
            )
        else:
            oot_cols = (
                f"{gl['clean_strict_pr_auc']:.3f}/{gc['clean_strict_pr_auc']:.3f} ({gl['clean_strict_ece_q']:.3f}/{gc['clean_strict_ece_q']:.3f}) | "
                f"{gl['ctrl_plus_noise_pr_auc']:.3f}/{gc['ctrl_plus_noise_pr_auc']:.3f} ({gl['ctrl_plus_noise_ece_q']:.3f}/{gc['ctrl_plus_noise_ece_q']:.3f}) | "
                f"{gl['repeat_rg_pr_auc']:.3f}/{gc['repeat_rg_pr_auc']:.3f} ({gl['repeat_rg_lift10']:.2f}/{gc['repeat_rg_lift10']:.2f}x)"
            )
        lines.append(f"| `{lbl}` | {m1_cols} | {oot_cols} |")

    # Section 4: Table 2 — Block F (NON_PG_NOISE as negative) + Block H (5-seed CV & Holm-Bonferroni)
    f_3a = bf["clean_target_reevaluation"]["cohort3a_full"]["targets"]
    f_3b = bf["clean_target_reevaluation"]["cohort3b_act365"]["targets"]
    lines.extend(
        [
            "",
            "## 4. Table 2 — `Cohort 3` `NON_PG_NOISE`-as-Negative (`Block F`) & 5-Seed Repeated-CV (`Block H`)",
            "**(a) `Cohort 3A` & `3B` Clean Targets (`VERIFIED_PG vs CONTROL` vs `vs CTRL+NOISE` vs `vs ALL_OTHERS`, `LGB / CB`):**",
            "| Arm | C3A Str PR/ECE_q | C3A C+N PR/ECE_q | C3A All PR/ECE_q | C3B Str PR/ECE_q | C3B C+N PR/ECE_q |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ak, lbl in (
        ("arm1a_raw", "arm1a_raw"),
        ("arm1b_raw_cal", "arm1b_raw_cal"),
        ("arm2b_heur_gt30d", "arm2b_gt30d"),
        ("arm5a_cal_cl_prune", "arm5a_cl_pr"),
        ("arm6_am_cal_cl", "arm6_am_cl"),
        ("arm7_cl_pu_hybrid", "arm7_cl_pu"),
        ("arm8_prior_gce", "arm8_gce"),
    ):
        def _p2(tgt_d: dict[str, Any], arm_k: str) -> str:
            l = tgt_d["backbones"]["lightgbm"][arm_k]
            c = tgt_d["backbones"]["catboost"][arm_k]
            return f"{l['pr_auc']:.3f}/{c['pr_auc']:.3f} ({l['ece_quantile']:.3f}/{c['ece_quantile']:.3f})"

        lines.append(
            f"| `{lbl}` | {_p2(f_3a['verified_pg_vs_control'], ak)} | {_p2(f_3a['verified_pg_vs_ctrl_plus_noise'], ak)} | "
            f"{_p2(f_3a['verified_pg_vs_all_others'], ak)} | {_p2(f_3b['verified_pg_vs_control'], ak)} | "
            f"{_p2(f_3b['verified_pg_vs_ctrl_plus_noise'], ak)} |"
        )

    mt = bh["multiple_testing"]
    mt_by_id = {t["id"]: t for t in mt["tests"]}
    lines.extend(
        [
            "",
            f"**(b) 5-Seed x 5-Fold Repeated CV (`seeds={{42,101,202,303,404}}`) & Nadeau-Bengio Paired Tests (`n_te/n_tr=0.25`, `df=24`; Global `M={mt['m_total_primary_tests']}`: raw<0.05=`{mt['n_sig_raw_005']}`, Holm=`{mt['n_sig_holm_global_005']}`, BH=`{mt['n_sig_bh_global_005']}`):**",
            "| Cohort / BB / Metric | Arm 1a (5-sd) | Arm 1b (5-sd) | Probe (5-sd) | Arm 6 (5-sd) | NB d(6-1a) p / p_Holm | NB d(6-1b) p / p_Holm |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    h_rows = (
        ("livemonth_doa", "LM", "r3_ece_q", "R3 ECE_q", 4),
        ("livemonth_doa", "LM", "burn5_lift5", "Burn5 L5", 2),
        ("livemonth_doa", "LM", "nc_burn5_lift5", "NC B5 L5", 2),
        ("livemonth_doa", "LM", "spearman_fnl", "rho(FNL)", 3),
        ("cohort3a_full", "C3A", "clean_strict_pr_auc", "Str PR", 4),
        ("cohort3a_full", "C3A", "clean_strict_ece_q", "Str ECE_q", 4),
        ("cohort3a_full", "C3A", "ctrl_plus_noise_ece_q", "C+N ECE_q", 4),
        ("cohort3a_full", "C3A", "repeat_rg_pr_auc", "RepRG PR", 4),
    )
    for cname, csh, mk, mlbl, dec in h_rows:
        for bb_name, bsh in (("lightgbm", "LGB"), ("catboost", "CB")):
            hd = bh["cohorts"][cname]["backbones"][bb_name]
            a1a_m, a1a_s = hd["arms"]["arm1a_raw"]["seed_pooled_mean"][mk], hd["arms"]["arm1a_raw"]["seed_pooled_std"][mk]
            a1b_m, a1b_s = hd["arms"]["arm1b_raw_cal"]["seed_pooled_mean"][mk], hd["arms"]["arm1b_raw_cal"]["seed_pooled_std"][mk]
            prb_m, prb_s = hd["arms"]["ab_probe_only"]["seed_pooled_mean"][mk], hd["arms"]["ab_probe_only"]["seed_pooled_std"][mk]
            a6_m, a6_s = hd["arms"]["arm6_am_cal_cl"]["seed_pooled_mean"][mk], hd["arms"]["arm6_am_cal_cl"]["seed_pooled_std"][mk]
            nb1a = hd["nadeau_bengio_paired_tests"]["arm6_minus_arm1a"][mk]
            nb1b = hd["nadeau_bengio_paired_tests"]["arm6_minus_arm1b"][mk]
            h1a = mt_by_id[f"nb_{cname}_{bb_name}_arm6_minus_arm1a_{mk}"]["p_holm"]
            h1b = mt_by_id[f"nb_{cname}_{bb_name}_arm6_minus_arm1b_{mk}"]["p_holm"]
            lines.append(
                f"| `{csh} {bsh}` {mlbl} | {a1a_m:.{dec}f}±{a1a_s:.{dec}f} | {a1b_m:.{dec}f}±{a1b_s:.{dec}f} | "
                f"{prb_m:.{dec}f}±{prb_s:.{dec}f} | {a6_m:.{dec}f}±{a6_s:.{dec}f} | "
                f"{nb1a['est']:+.{dec}f} ({nb1a['p_val']:.3g}/{h1a:.3g}) | {nb1b['est']:+.{dec}f} ({nb1b['p_val']:.3g}/{h1b:.3g}) |"
            )

    fs = mt["family_summaries"]
    lines.append(
        f"- **Multiple-Testing Survival by Family (Global Holm / Global BH / Family Holm):** "
        f"`repeated_cv_nb` (M={fs['repeated_cv_nb']['m_tests']}): {fs['repeated_cv_nb']['n_sig_holm_global_005']}/{fs['repeated_cv_nb']['n_sig_bh_global_005']}/{fs['repeated_cv_nb']['n_sig_holm_family_005']}; "
        f"`contour3_harm` (M={fs['contour3_selectivity_harm']['m_tests']}): {fs['contour3_selectivity_harm']['n_sig_holm_global_005']}/{fs['contour3_selectivity_harm']['n_sig_bh_global_005']}/{fs['contour3_selectivity_harm']['n_sig_holm_family_005']}; "
        f"`oot` (M={fs['oot_validation']['m_tests']}): {fs['oot_validation']['n_sig_holm_global_005']}/{fs['oot_validation']['n_sig_bh_global_005']}/{fs['oot_validation']['n_sig_holm_family_005']}; "
        f"`xai_oracle` (M={fs['xai_oracle_alignment']['m_tests']}): {fs['xai_oracle_alignment']['n_sig_holm_global_005']}/{fs['xai_oracle_alignment']['n_sig_bh_global_005']}/{fs['xai_oracle_alignment']['n_sig_holm_family_005']}."
    )

    # Section 5: Table 3 — Blocks B & C (Selectivity CIs, Exposure-Normalized R3 Harm, Acute Repeat-RG)
    lm_b = bb["livemonth_doa_530_closers"]
    c3_b = bb["cohort3a_1985_rg"]
    rep_b = bb["cohort3a_repeat_rg_exact_fisher"]
    c6_2 = bc["arms"]["arm6_am_cal_cl"]["ge_2of4"]
    c6_3 = bc["arms"]["arm6_am_cal_cl"]["ge_3of4"]
    lines.extend(
        [
            "",
            "## 5. Table 3 — Selectivity Bootstrap CIs, Exposure-Normalized R3 Harm & Acute Repeat-RG (`Blocks B & C`)",
            "| Audit Item | `>=2/4` (or Fold-Mean) | `>=3/4` (Strict Maj.) | Notes / Paired Diff / Exact `p` |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    s6_fm = lm_b["fold_mean_rate"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    s6_2 = lm_b["ge_2of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    s6_3 = lm_b["ge_3of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    d65l = lm_b["fold_mean_rate"]["paired_diffs"]["arm6_minus_arm5a_lightgbm"]
    d65c = lm_b["fold_mean_rate"]["paired_diffs"]["arm6_minus_arm5a_catboost"]
    s5l_fm = lm_b["fold_mean_rate"]["arms"]["arm5a_lightgbm"]["selectivity_vs_1"]
    s5c_fm = lm_b["fold_mean_rate"]["arms"]["arm5a_catboost"]["selectivity_vs_1"]
    c3_6fm = c3_b["fold_mean_rate"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    c3_63 = c3_b["ge_3of4"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]
    ac6_2, ac6_3 = rep_b["ge_2of4"]["arm6_am_cal_cl"]["acute_span_le30d"], rep_b["ge_3of4"]["arm6_am_cal_cl"]["acute_span_le30d"]
    ac5l_2, ac5c_2 = rep_b["ge_2of4"]["arm5a_lightgbm"]["acute_span_le30d"], rep_b["ge_2of4"]["arm5a_catboost"]["acute_span_le30d"]
    lines.extend(
        [
            f"| LM `Arm 6` Selectivity (530 closers) | FM `{s6_fm['est']:.3f}` [{s6_fm['ci_low']:.3f},{s6_fm['ci_high']:.3f}] p={s6_fm['p_val']}; >=2/4 `{s6_2['est']:.3f}` [{s6_2['ci_low']:.3f},{s6_2['ci_high']:.3f}] | `{s6_3['est']:.3f}` [{s6_3['ci_low']:.3f},{s6_3['ci_high']:.3f}] p={s6_3['p_val']} | d(6-5a) FM: LGB `{d65l['est']:+.3f}` (p={d65l['p_val']}), CB `{d65c['est']:+.3f}` (p={d65c['p_val']}); 5a FM=`{s5l_fm['est']:.3f}/{s5c_fm['est']:.3f}` |",
            f"| C3A `Arm 6` Selectivity (1,985 RG) | FM `{c3_6fm['est']:.3f}` [{c3_6fm['ci_low']:.3f},{c3_6fm['ci_high']:.3f}] p={c3_6fm['p_val']} | `{c3_63['est']:.3f}` [{c3_63['ci_low']:.3f},{c3_63['ci_high']:.3f}] p={c3_63['p_val']} | C3A Acute Rep-RG >=2/4: `Arm6` {ac6_2['repeat_ret_pct']:.1f}% vs {ac6_2['repeat_pru_pct']:.1f}% (p={ac6_2['fisher_p_two_sided']}; >=3/4 {ac6_3['repeat_ret_pct']:.1f}% vs {ac6_3['repeat_pru_pct']:.1f}%, p={ac6_3['fisher_p_two_sided']}); `5a` LGB/CB p={ac5l_2['fisher_p_two_sided']}/{ac5c_2['fisher_p_two_sided']} |",
            f"| LM R3 `Arm 6` Burn5 & Total Loss (`n=176`) | Ret/Pru `{c6_2['n_retained']}/{c6_2['n_pruned']}`, Burn5 `{c6_2['burn5_ret_pct']:.1f}%` vs `{c6_2['burn5_pru_pct']:.1f}%` (`{c6_2['burn5_ratio']:.1f}x`, p={c6_2['burn5_fisher_p']}) | Ret/Pru `{c6_3['n_retained']}/{c6_3['n_pruned']}`, Burn5 `{c6_3['burn5_ret_pct']:.1f}%` vs `{c6_3['burn5_pru_pct']:.1f}%` (`{c6_3['burn5_ratio']:.1f}x`, p={c6_3['burn5_fisher_p']}) | FNL med >=2/4: €{c6_2['metrics']['future_net_loss']['med_ret']:.0f} vs €{c6_2['metrics']['future_net_loss']['med_pru']:.0f} (`d={c6_2['metrics']['future_net_loss']['cliffs_delta']:+.2f}`, p={c6_2['metrics']['future_net_loss']['mwu_p']}) |",
            f"| LM R3 `Arm 6` Exposure (`span` & `f_days`) | span med `{c6_2['metrics']['total_span_days']['med_ret']:.0f}d` vs `{c6_2['metrics']['total_span_days']['med_pru']:.0f}d` (`d={c6_2['metrics']['total_span_days']['cliffs_delta']:+.2f}`, p={c6_2['metrics']['total_span_days']['mwu_p']}) | span med `{c6_3['metrics']['total_span_days']['med_ret']:.0f}d` vs `{c6_3['metrics']['total_span_days']['med_pru']:.0f}d` (`d={c6_3['metrics']['total_span_days']['cliffs_delta']:+.2f}`, p={c6_3['metrics']['total_span_days']['mwu_p']}) | fut_days >=2/4: `{c6_2['metrics']['future_active_days']['med_ret']:.0f}d` vs `{c6_2['metrics']['future_active_days']['med_pru']:.0f}d` (`d={c6_2['metrics']['future_active_days']['cliffs_delta']:+.2f}`, p={c6_2['metrics']['future_active_days']['mwu_p']}); 0-day R3=`{bc['r3_n_with_zero_future_active_days']}` |",
            f"| LM R3 `Arm 6` Rate (`loss/day` & `loss/mo`) | €/day `{c6_2['metrics']['future_net_loss_per_day']['med_ret']:.1f}` vs `{c6_2['metrics']['future_net_loss_per_day']['med_pru']:.1f}` (`d={c6_2['metrics']['future_net_loss_per_day']['cliffs_delta']:+.2f}`, p={c6_2['metrics']['future_net_loss_per_day']['mwu_p']}) | €/day `{c6_3['metrics']['future_net_loss_per_day']['med_ret']:.1f}` vs `{c6_3['metrics']['future_net_loss_per_day']['med_pru']:.1f}` (`d={c6_3['metrics']['future_net_loss_per_day']['cliffs_delta']:+.2f}`, p={c6_3['metrics']['future_net_loss_per_day']['mwu_p']}) | €/open_mo >=2/4: `{c6_2['metrics']['future_net_loss_per_open_month']['med_ret']:.1f}` vs `{c6_2['metrics']['future_net_loss_per_open_month']['med_pru']:.1f}` (`d={c6_2['metrics']['future_net_loss_per_open_month']['cliffs_delta']:+.2f}`, p={c6_2['metrics']['future_net_loss_per_open_month']['mwu_p']}) |",
        ]
    )

    # Section 6: Table 4 — Block I (Split-Taxonomy XAI, IPW Interv SHAP, BG200v1000, Burn5 GPI)
    bi_lm = bi["cohorts"]["livemonth_doa"]["backbones"]
    bi_c3 = bi["cohorts"]["cohort3a_full"]["backbones"]
    bg_l = bi["livemonth_fold0_bg200_vs_bg1000_check"]["lightgbm"]["models"]
    bg_c = bi["livemonth_fold0_bg200_vs_bg1000_check"]["catboost"]["models"]
    lines.extend(
        [
            "",
            f"## 6. Table 4 — Split-Taxonomy XAI (`LONGEVITY` vs `VOLUME`), IPW Interv SHAP & `Burn5` GPI (`Block I`)",
            f"- **Fidelity & BG Check:** P4 repro `max_diff={max(bi['phase4_feature_share_repro_max_diff'].values()):.1e}`, additivity `max_err={bi['additivity_max_err']:.1e}`; Fold-0 BG=200 vs 1,000 IPW feature `rho` (`arm1a`/`arm6`): LGB=`{bg_l['arm1a_raw']['ipw_weighted']['feature_spearman_rho']:.4f}/{bg_l['arm6_am_cal_cl']['ipw_weighted']['feature_spearman_rho']:.4f}`, CB=`{bg_c['arm1a_raw']['ipw_weighted']['feature_spearman_rho']:.4f}/{bg_c['arm6_am_cal_cl']['ipw_weighted']['feature_spearman_rho']:.4f}` (max group diff `<= {max(bg_l['arm6_am_cal_cl']['ipw_weighted']['max_abs_group_share_diff'], bg_c['arm6_am_cal_cl']['ipw_weighted']['max_abs_group_share_diff']):.4f}`).",
            "| Cohort / Mode / Arm (`LGB/CB`) | `TEN_LONG` | `WAG_VOL` | `INT_STK` | `VOL_TRJ` | `LOSS_CH` | `PROD_BR` | Oracle L1 | Burn5 GPI (`VOL`/`INT`) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def _xai_row(lbl: str, d_l: dict[str, Any], d_c: dict[str, Any], m: str, has_pb: bool, gpi_l: Any = None, gpi_c: Any = None) -> str:
        gl = d_l["global_shares"][m]["group_shares"]
        gc = d_c["global_shares"][m]["group_shares"]
        def _g(k: str) -> str:
            return f"{gl[k]['est']*100:.1f}/{gc[k]['est']*100:.1f}%"
        pb_s = _g("PRODUCT_BREADTH") if has_pb else "--"
        if m == "oracle_clean_pg":
            l1_s = "0.000/0.000"
        else:
            ol = d_l["oracle_alignment"][m]["split_group_l1_to_oracle"]["est"]
            oc = d_c["oracle_alignment"][m]["split_group_l1_to_oracle"]["est"]
            l1_s = f"{ol:.3f}/{oc:.3f}"
        if gpi_l is not None and gpi_c is not None:
            vl = gpi_l[m]["groups"]["WAGERING_VOLUME"]["pr_positive_share"] * 100
            vc = gpi_c[m]["groups"]["WAGERING_VOLUME"]["pr_positive_share"] * 100
            il = gpi_l[m]["groups"]["INTENSITY_STAKE"]["pr_positive_share"] * 100
            ic = gpi_c[m]["groups"]["INTENSITY_STAKE"]["pr_positive_share"] * 100
            gpi_s = f"{vl:.0f}/{vc:.0f}%; {il:.0f}/{ic:.0f}%"
        else:
            gpi_s = "--"
        return f"| `{lbl}` | {_g('TENURE_LONGEVITY')} | {_g('WAGERING_VOLUME')} | {_g('INTENSITY_STAKE')} | {_g('VOLATILITY_TRAJECTORY')} | {_g('LOSS_CHASING_BURN')} | {pb_s} | {l1_s} | {gpi_s} |"

    for m, msh in (("arm1a_raw", "arm1a"), ("arm5a_cal_cl_prune", "arm5a"), ("arm6_am_cal_cl", "arm6"), ("oracle_clean_pg", "oracle")):
        lines.append(
            _xai_row(
                f"LM Path {msh}",
                bi_lm["lightgbm"]["tree_path_dependent"],
                bi_lm["catboost"]["tree_path_dependent"],
                m,
                has_pb=False,
                gpi_l=bi_lm["lightgbm"]["gpi_burn5_split"],
                gpi_c=bi_lm["catboost"]["gpi_burn5_split"],
            )
        )
    for m, msh in (("arm1a_raw", "arm1a"), ("arm6_am_cal_cl", "arm6"), ("oracle_clean_pg", "oracle")):
        lines.append(
            _xai_row(
                f"LM IPW {msh}",
                bi_lm["lightgbm"]["interventional_ipw"],
                bi_lm["catboost"]["interventional_ipw"],
                m,
                has_pb=False,
            )
        )
    for m, msh in (("arm1a_raw", "arm1a"), ("arm5a_cal_cl_prune", "arm5a"), ("arm6_am_cal_cl", "arm6"), ("oracle_clean_pg", "oracle")):
        lines.append(
            _xai_row(
                f"C3A Path {msh}",
                bi_c3["lightgbm"]["tree_path_dependent"],
                bi_c3["catboost"]["tree_path_dependent"],
                m,
                has_pb=True,
            )
        )

    # GPI-vs-SHAP alignment summary line
    al_l = bi_lm["lightgbm"]["gpi_burn5_vs_path_alignment"]["arm6_am_cal_cl"]
    al_c = bi_lm["catboost"]["gpi_burn5_vs_path_alignment"]["arm6_am_cal_cl"]
    lines.extend(
        [
            f"- **Burn5 GPI vs Path TreeSHAP (`Arm 6`):** LGB `group_rho={al_l['group_spearman_rho']:.3f}`, `cos={al_l['group_cosine_sim']:.3f}`; CB `group_rho={al_c['group_spearman_rho']:.3f}`, `cos={al_c['group_cosine_sim']:.3f}` (vs noisy 1% R3 GPI).",
            "",
            "### Architect Sign-Off Highlights for Phase 6B Revision",
            "- **Ablation & Baseline Calibration:** `unsup_spend` (`6.83x`) & linear `probe_only` (`5.96x`, `R3 PR=0.0169`) dominate pure ranking on weak-signal LiveMonth, whereas `arm6` cuts `R3 ECE_q` by >2x vs `probe_only`/`arm1b` (`0.0096-0.0108` vs `0.0209-0.0215`), stays invariant across `C in {0.05,0.5,5.0}` & `MissingIndicator`, and proves both linear probe (higher FP-recall & Burn5) and Post-Clean Platt (lower `ECE_q`) are causally necessary.",
            "- **Generalization (`m1_all` & OOT):** `LiveMonth m1_all` (`N=23,147`) reproduces all DOA rankings/calibration gains (`Arm 6 ECE_q 0.0075/0.0078`); strict `Cohort 3A` OOT confirms `Arm 6` cuts `ECE_q` vs `Arm 1a`/`5a` without boundary hollowing (matching `Arm 1b`).",
            "- **Hypothesis Calibration (Holm & Exposure):** `Arm 6` `LiveMonth R3 ECE_q` and `rho(FNL)` survive global Holm-Bonferroni (`p_Holm <= 0.0165`) across both backbones; exposure-normalized `R3` `loss/day` (`d=+0.42`, `p=1.6e-6`) & `loss/open_mo` (`d=+0.52`, `p=4.7e-9`) refute the early-closure confound under both `>=2/4` & `>=3/4`. Conversely, LiveMonth selectivity (`1.063x`, `p=0.408`) and C3A acute Repeat-RG (`p=0.365`) are non-significant and must be framed conservatively in Phase 6B.",
            "- **Orthogonal XAI Taxonomy:** Splitting `TENURE_VOLUME` proves `Arm 6` shifts attribution strictly into `WAGERING_VOLUME` (`7.1->16.6%` LGB, `9.1->14.0%` CB; IPW `7.2->15.5%`, `8.7->14.0%`) while lowering `TENURE_LONGEVITY` (`8.6->7.7%`, `10.1->8.8%`); BG=200 vs 1,000 confirms stability (`rho >= 0.988`).",
        ]
    )

    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [f"_Truncated to {max_lines} lines; full data in `experiments/phase6a_hardening.json`._"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entrypoint & Merge Orchestration
# ---------------------------------------------------------------------------


def _load_or_run_block(name: str, fn: Any, use_ckpt: bool) -> dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"block_{name}.json"
    if use_ckpt and ckpt_path.exists():
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"[Block {name.upper()}] Loaded from checkpoint {ckpt_path.name} ({data.get('runtime_sec', 0)}s)", flush=True)
        return data
    data = fn()
    assert_no_nan_or_inf(data, f"block_{name}")
    ckpt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def run_phase6a_part2(
    part1_json: Path = PART1_JSON,
    out_json: Path = DEFAULT_HARDENING_JSON,
    report_md: Path = DEFAULT_REPORT_MD,
    bib_manifest_json: Path = BIB_MANIFEST_JSON,
    seed: int = SEED,
    use_ckpt: bool = False,
    pytest_note: str = "Pending final pytest -v run.",
) -> dict[str, Any]:
    """Execute Phase 6A Part 2 (Blocks D, E, G, H), merge with Part 1, and render audit report."""
    t_start = time.perf_counter()
    assert part1_json.exists(), f"Missing Part 1 artifact: {part1_json}"
    part1 = json.loads(part1_json.read_text(encoding="utf-8"))
    bib_manifest = json.loads(bib_manifest_json.read_text(encoding="utf-8"))

    cohorts, schema = load_and_verify_cohorts()
    merged_oos = _load_merged_oos_preds()
    p3 = json.loads((EXP_DIR / "phase3_contours.json").read_text(encoding="utf-8"))
    p35 = json.loads((EXP_DIR / "phase3_5_upgrades.json").read_text(encoding="utf-8"))

    block_g = _load_or_run_block("g", lambda: run_block_g(cohorts=cohorts, seed=seed), use_ckpt)
    block_d = _load_or_run_block(
        "d", lambda: run_block_d(cohorts=cohorts, merged_oos=merged_oos, p3=p3, p35=p35, seed=seed), use_ckpt
    )
    block_e = _load_or_run_block("e", lambda: run_block_e(schema=schema, seed=seed), use_ckpt)
    block_h = _load_or_run_block(
        "h",
        lambda: run_block_h(cohorts=cohorts, merged_oos=merged_oos, part1=part1, block_g=block_g, seeds=REPEATED_CV_SEEDS),
        use_ckpt,
    )

    part2_sec = round(time.perf_counter() - t_start, 2)
    part1_sec = float(part1.get("runtime_sec", 0.0))

    merged_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "phase6a_hardening",
        "decision_ref": "DEC-008",
        "blocks_included": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        "seed": seed,
        "seeds_repeated_cv": list(REPEATED_CV_SEEDS),
        "oot_cutoff": OOT_CUTOFF.isoformat(),
        "part1_runtime_sec": part1_sec,
        "part2_runtime_sec": part2_sec,
        "total_runtime_sec": round(part1_sec + part2_sec, 2),
        "verified_split_hashes": {
            "livemonth_doa": schema["livemonth"]["split_sha256_doa"],
            "livemonth_m1_all": schema["livemonth"]["split_sha256_m1_all"],
            "cohort3": schema["cohort3"]["split_sha256"],
        },
        "block_a": part1["block_a"],
        "block_b": part1["block_b"],
        "block_c": part1["block_c"],
        "block_d": block_d,
        "block_e": block_e,
        "block_f": part1["block_f"],
        "block_g": block_g,
        "block_h": block_h,
        "block_i": part1["block_i"],
    }

    assert_no_nan_or_inf(merged_payload, "phase6a_hardening")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(merged_payload, indent=2), encoding="utf-8")

    md = render_phase6a_audit_report(merged_payload, bib_manifest, pytest_note=pytest_note, max_lines=200)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(md, encoding="utf-8")
    n_lines = len(md.splitlines())
    print(
        f"[Phase 6A Part 2] Merged {out_json.name} (0 NaNs) & wrote {report_md.name} ({n_lines} lines) in {part2_sec}s",
        flush=True,
    )
    return merged_payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 6A Part 2: Blocks D, E, G, H + Merge + Audit Report.")
    ap.add_argument("--part1-json", type=Path, default=PART1_JSON)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_HARDENING_JSON)
    ap.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    ap.add_argument("--bib-manifest", type=Path, default=BIB_MANIFEST_JSON)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--resume", action="store_true", help="Reuse completed block checkpoints in data/processed/_p6a_part2_ckpt.")
    ap.add_argument("--render-report-only", action="store_true", help="Re-render audit markdown from existing phase6a_hardening.json.")
    ap.add_argument("--pytest-note", type=str, default="Pending final pytest -v run.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.render_report_only:
        hardening = json.loads(args.out_json.read_text(encoding="utf-8"))
        bib_manifest = json.loads(args.bib_manifest.read_text(encoding="utf-8"))
        md = render_phase6a_audit_report(hardening, bib_manifest, pytest_note=args.pytest_note, max_lines=200)
        args.report_md.write_text(md, encoding="utf-8")
        print(f"[Phase 6A Part 2] Re-rendered {args.report_md.name} ({len(md.splitlines())} lines)", flush=True)
        return
    run_phase6a_part2(
        part1_json=args.part1_json,
        out_json=args.out_json,
        report_md=args.report_md,
        bib_manifest_json=args.bib_manifest,
        seed=args.seed,
        use_ckpt=args.resume,
        pytest_note=args.pytest_note,
    )


if __name__ == "__main__":
    main()
