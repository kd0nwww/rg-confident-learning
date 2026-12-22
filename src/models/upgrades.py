"""Phase 3.5 Targeted Method Upgrades (Arms 6, 7, 8) per DEC-005.

Strictly adheres to DEC-005, specs/phase_briefs/phase3.5.md, and GEMINI.md:
- Arm 6 (`arm6_am_cal_cl`): Anti-Memorization shallow monotonic L2-LR OOF probe +
  cross-fitted Platt calibration + one-sided FP-only CL pruning (rho_min=0.25, 0% neg pruned) +
  GBDT refit with cleaned-subset inner-OOF Platt calibration.
- Arm 7 (`arm7_cl_pu_hybrid`): Clean-first Stage-1 calibrated CL positive purification
  (rho_min=0.25) + Stage-2 prior-anchored Elkan-Noto PU with universal label-frequency floor.
- Arm 8 (`arm8_prior_gce`): Prior-Normalized Imbalance-Aware Generalized Cross-Entropy (q=0.5),
  native custom objective in LightGBM and 2-stage Early-Learning MM-GCE in CatBoost.

IRON RULE: Every estimation step (imputation, scaling, OOF probing, calibration, pruning,
PU prior estimation, GCE early-learning) executes strictly inside outer training fold D_train^(k).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.cleanlab_cal import RHO_MIN_DEFAULT
from src.models.gbdt import (
    VALID_BACKBONES,
    ProbabilityCalibrator,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
    fit_predict_proba,
)
from src.models.pu_learning import _fit_pu_weighted_backbone

UPGRADE_ARM_NAMES: tuple[str, ...] = (
    "arm6_am_cal_cl",
    "arm7_cl_pu_hybrid",
    "arm8_prior_gce",
)
GCE_Q_DEFAULT: float = 0.5


def compute_shallow_probe_oof_cal(
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    outer_fold: int = 0,
    seed: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Fit 5-fold inner OOF L2-LogisticRegression probe + cross-fitted Platt calibration strictly inside D_train."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    n = len(y_tr)
    min_class = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    eff_splits = min(n_splits, max(min_class, 2))

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed + outer_fold)
    inner_splits = list(skf.split(X_tr, y_tr))

    p_probe = np.empty(n, dtype=np.float64)
    for tr_idx, va_idx in inner_splits:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=seed)),
            ]
        )
        pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
        p_probe[va_idx] = np.clip(pipe.predict_proba(X_tr[va_idx])[:, 1], 1e-6, 1.0 - 1e-6)

    # Cross-fitted inner-OOF Platt calibration on logit(clip(psx_probe[:, 1], 1e-6, 1-1e-6))
    p_probe_cal = np.empty(n, dtype=np.float64)
    for tr_idx, va_idx in inner_splits:
        cal = ProbabilityCalibrator("platt").fit(p_probe[tr_idx], y_tr[tr_idx])
        p_probe_cal[va_idx] = cal.predict(p_probe[va_idx])

    p_probe_cal = np.clip(p_probe_cal, 1e-6, 1.0 - 1e-6)
    psx_probe_cal = np.column_stack([1.0 - p_probe_cal, p_probe_cal])
    return psx_probe_cal, inner_splits


def select_onesided_fp_prune_mask(
    y_noisy: np.ndarray,
    psx: np.ndarray,
    rho_min: float = RHO_MIN_DEFAULT,
) -> tuple[np.ndarray, dict[str, Any]]:
    """One-sided FP-only CL pruning retaining 100% of negatives and >= rho_min of positives."""
    y = np.asarray(y_noisy, dtype=np.int32)
    probs = np.asarray(psx, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    issue_mask = np.asarray(
        find_label_issues(
            labels=y,
            pred_probs=probs,
            filter_by="prune_by_noise_rate",
            n_jobs=1,
            verbose=False,
        ),
        dtype=bool,
    )
    quality = np.asarray(
        get_label_quality_scores(labels=y, pred_probs=probs, method="normalized_margin"),
        dtype=np.float64,
    )

    raw_flagged_pos = int(np.sum(issue_mask & (y == 1)))
    raw_flagged_neg = int(np.sum(issue_mask & (y == 0)))

    # One-sided: NEVER prune negatives (y == 0)
    final_issue = np.zeros(len(y), dtype=bool)
    pos_idx = np.where(y == 1)[0]
    max_prune_pos = int(math.floor((1.0 - float(rho_min)) * n_pos))
    if n_pos >= 2:
        max_prune_pos = min(max_prune_pos, n_pos - 2)
    else:
        max_prune_pos = 0

    pos_cap_triggered = False
    if raw_flagged_pos > max_prune_pos:
        pos_cap_triggered = True
        if max_prune_pos > 0:
            order_pos = np.lexsort((pos_idx, quality[pos_idx]))
            final_issue[pos_idx[order_pos[:max_prune_pos]]] = True
    else:
        final_issue = issue_mask & (y == 1)

    keep_mask = ~final_issue
    n_pos_kept = int(np.sum(keep_mask & (y == 1)))
    n_neg_kept = int(np.sum(keep_mask & (y == 0)))
    pruned_neg = n_neg - n_neg_kept
    retained_pos_rate = float(n_pos_kept / n_pos) if n_pos > 0 else 1.0

    diag: dict[str, Any] = {
        "n_pos_total": n_pos,
        "n_neg_total": n_neg,
        "raw_flagged_pos": raw_flagged_pos,
        "raw_flagged_neg": raw_flagged_neg,
        "n_pos_kept": n_pos_kept,
        "n_neg_kept": n_neg_kept,
        "pruned_neg": pruned_neg,
        "retained_pos_rate": round(retained_pos_rate, 6),
        "pruned_pos_rate": round(1.0 - retained_pos_rate, 6),
        "pruned_neg_rate": 0.0,
        "pos_cap_triggered": pos_cap_triggered,
        "minority_collapse_flag": n_pos_kept < 2,
        "below_25pct_retention": retained_pos_rate < 0.25,
    }
    return keep_mask, diag


def fit_predict_arm6_am_cal_cl(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    rho_min: float = RHO_MIN_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Arm 6 (DEC-005): Anti-Memorization Shallow-Probe One-Sided Calibrated CL."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)

    # 1. Low-capacity monotonic L2-LR OOF probe + cross-fitted Platt calibration
    psx_probe_cal, _ = compute_shallow_probe_oof_cal(
        X_train=X_tr,
        y_noisy=y_tr,
        outer_fold=outer_fold,
        seed=seed,
    )

    # 2. One-sided FP-only pruning with rho_min=0.25 guardrail (0% negatives pruned)
    keep_mask, prune_diag = select_onesided_fp_prune_mask(
        y_noisy=y_tr,
        psx=psx_probe_cal,
        rho_min=rho_min,
    )

    X_clean = X_tr[keep_mask]
    y_clean_sub = y_tr[keep_mask]

    # 3. Final GBDT refit + cleaned-subset inner-OOF Platt calibration (NEVER fit calibrator on noisy y!)
    n_pos_c = int(np.sum(y_clean_sub == 1))
    n_neg_c = int(np.sum(y_clean_sub == 0))
    n_splits_clean = min(5, n_pos_c, n_neg_c)

    p_test_raw = fit_predict_proba(
        backbone=backbone,
        X_train=X_clean,
        y_train=y_clean_sub,
        X_test=X_te,
        seed=seed,
        overrides=overrides,
    )

    if n_splits_clean >= 2:
        psx_clean_oof, _ = compute_inner_oof_probs(
            backbone=backbone,
            X_train=X_clean,
            y_noisy=y_clean_sub,
            outer_fold=outer_fold,
            seed=seed,
            n_splits=n_splits_clean,
            overrides=overrides,
        )
        cal_clean = ProbabilityCalibrator("platt").fit(psx_clean_oof[:, 1], y_clean_sub)
        p_test = cal_clean.predict(p_test_raw)
        calibrated = True
    else:
        p_test = np.clip(p_test_raw, 1e-6, 1.0 - 1e-6)
        calibrated = False

    diag: dict[str, Any] = {
        **prune_diag,
        "cleaned_subset_platt_calibrated": calibrated,
        "cleaned_subset_n": int(len(y_clean_sub)),
    }
    return p_test, keep_mask, diag


def compute_prior_anchored_pu_weights(
    y_pu: np.ndarray,
    g_clean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute Stage-2 universal prior-anchored Elkan-Noto weights over (P_clean, U)."""
    y = np.asarray(y_pu, dtype=np.int32)
    g = np.clip(np.asarray(g_clean, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pos_mask = y == 1
    u_mask = y == 0

    n_p_clean = int(np.sum(pos_mask))
    n_u = int(np.sum(u_mask))
    pi_clean = float(n_p_clean / max(n_p_clean + n_u, 1))
    c_raw = float(np.mean(g[pos_mask])) if n_p_clean > 0 else 0.99

    pi_pu_cap = min(1.30 * pi_clean, 0.65)
    c_floor = pi_clean / max(pi_pu_cap, 1e-12)
    c_low = min(c_floor, 0.99)
    c_safe = float(np.clip(c_raw, c_low, 0.99))

    g_u = g[u_mask]
    w_pos_u = np.clip(((1.0 - c_safe) / c_safe) * (g_u / (1.0 - g_u)), 0.0, 1.0)
    w_neg_u = 1.0 - w_pos_u

    implied_pu_prior = float((n_p_clean + float(np.sum(w_pos_u))) / max(n_p_clean + n_u, 1))
    diag: dict[str, Any] = {
        "n_p_clean": n_p_clean,
        "n_u": n_u,
        "pi_clean": round(pi_clean, 6),
        "pi_pu_cap": round(pi_pu_cap, 6),
        "c_raw": round(c_raw, 6),
        "c_floor": round(c_floor, 6),
        "c_safe": round(c_safe, 6),
        "c_floor_triggered": c_raw < c_low,
        "mean_w_pos_u": round(float(np.mean(w_pos_u)) if n_u > 0 else 0.0, 6),
        "implied_pu_prior": round(implied_pu_prior, 6),
    }
    return w_pos_u, w_neg_u, diag


def fit_predict_arm7_cl_pu_hybrid(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    rho_min: float = RHO_MIN_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
    psx_cal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Arm 7 (DEC-005): Two-Stage Clean-First + Prior-Anchored Calibrated PU."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)

    # Stage 1: Calibrated CL FP Purification (exact Arm 5a Stage A + one-sided FP drop)
    cal_diag: dict[str, Any] = {}
    if psx_cal is None:
        psx_raw, inner_splits = compute_inner_oof_probs(
            backbone=backbone,
            X_train=X_tr,
            y_noisy=y_tr,
            outer_fold=outer_fold,
            seed=seed,
            overrides=overrides,
        )
        psx_cal, _, cal_diag = cross_fit_oof_calibrator(psx_raw, y_tr, inner_splits)

    keep_mask, prune_diag = select_onesided_fp_prune_mask(
        y_noisy=y_tr,
        psx=psx_cal,
        rho_min=rho_min,
    )

    p_clean_mask = keep_mask & (y_tr == 1)
    u_mask = y_tr == 0
    X_p_clean = X_tr[p_clean_mask]
    X_u = X_tr[u_mask]

    X_pu = np.vstack([X_p_clean, X_u])
    y_pu = np.concatenate(
        [
            np.ones(len(X_p_clean), dtype=np.int32),
            np.zeros(len(X_u), dtype=np.int32),
        ]
    )

    # Stage 2: 5-fold inner OOF backbone on P_clean U U -> universal prior-anchored Elkan-Noto
    n_splits_pu = min(5, len(X_p_clean), len(X_u))
    if n_splits_pu >= 2:
        psx_pu, _ = compute_inner_oof_probs(
            backbone=backbone,
            X_train=X_pu,
            y_noisy=y_pu,
            outer_fold=outer_fold,
            seed=seed,
            n_splits=n_splits_pu,
            overrides=overrides,
        )
        g_clean = psx_pu[:, 1]
    else:
        g_clean = np.full(len(y_pu), float(np.mean(y_pu)), dtype=np.float64)

    w_pos_u, w_neg_u, pu_diag = compute_prior_anchored_pu_weights(y_pu=y_pu, g_clean=g_clean)

    p_test = _fit_pu_weighted_backbone(
        backbone=backbone,
        X_pos=X_p_clean,
        X_u=X_u,
        w_pos_u=w_pos_u,
        w_neg_u=w_neg_u,
        X_test=X_te,
        seed=seed,
        overrides=overrides,
    )
    p_test = np.clip(p_test, 1e-6, 1.0 - 1e-6)

    diag: dict[str, Any] = {
        **prune_diag,
        **pu_diag,
        **({"stage1_calibration": cal_diag} if cal_diag else {}),
    }
    return p_test, keep_mask, diag


def prior_normalized_gce_grad_hess(
    y_true: np.ndarray,
    raw_margin: np.ndarray,
    pi_1: float,
    q: float = GCE_Q_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Prior-Normalized GCE stabilized gradient & strictly positive Gauss-Newton Hessian."""
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(raw_margin, dtype=np.float64)
    p = np.clip(expit(z), 1e-6, 1.0 - 1e-6)
    pi_1_c = float(np.clip(pi_1, 1e-6, 1.0 - 1e-6))
    pi_0_c = 1.0 - pi_1_c

    p_t = y * p + (1.0 - y) * (1.0 - p)
    pi_y = y * pi_1_c + (1.0 - y) * pi_0_c
    alpha_rel = np.clip((p_t / pi_y) ** float(q), 0.05, 2.0)

    grad = alpha_rel * (p - y)
    hess = np.maximum(alpha_rel * p * (1.0 - p), 1e-5)
    return grad, hess


def make_lgbm_prior_gce_objective(
    pi_1: float,
    q: float = GCE_Q_DEFAULT,
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """Create LightGBM custom objective callable for Prior-Normalized GCE."""
    pi_1_f = float(pi_1)
    q_f = float(q)

    def _obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y_t = train_data.get_label()
        return prior_normalized_gce_grad_hess(y_true=y_t, raw_margin=preds, pi_1=pi_1_f, q=q_f)

    return _obj


def _fit_predict_arm8_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    q: float = GCE_Q_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """LightGBM native Prior-Normalized GCE initialized from exact class log-odds."""
    pi_1 = float(np.mean(y_tr == 1))
    pi_1_init = float(np.clip(pi_1, 1e-4, 1.0 - 1e-4))
    init_margin = float(np.log(pi_1_init / (1.0 - pi_1_init)))

    ov = dict(overrides or {})
    num_boost_round = int(ov.pop("n_estimators", 300))
    if "random_state" in ov:
        ov["seed"] = ov.pop("random_state")

    params: dict[str, Any] = {
        "objective": make_lgbm_prior_gce_objective(pi_1=pi_1, q=q),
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
    params.update(ov)

    init_vec = np.full(len(y_tr), init_margin, dtype=np.float64)
    dtrain = lgb.Dataset(X_tr, label=y_tr.astype(np.float64), init_score=init_vec, free_raw_data=False)
    booster = lgb.train(params=params, train_set=dtrain, num_boost_round=num_boost_round)

    z_te = init_margin + np.asarray(booster.predict(X_te, raw_score=True), dtype=np.float64)
    p_te = np.clip(expit(z_te), 1e-6, 1.0 - 1e-6)

    # Diagnostic effective sample size of final GCE damping weights on positives
    z_tr = init_margin + np.asarray(booster.predict(X_tr, raw_score=True), dtype=np.float64)
    p_tr = np.clip(expit(z_tr), 1e-6, 1.0 - 1e-6)
    p_t = np.where(y_tr == 1, p_tr, 1.0 - p_tr)
    pi_y = np.where(y_tr == 1, max(pi_1, 1e-6), max(1.0 - pi_1, 1e-6))
    alpha_tr = np.clip((p_t / pi_y) ** float(q), 0.05, 2.0)
    pos_a = alpha_tr[y_tr == 1]
    n_pos = int(len(pos_a))
    ess_pos = float((np.sum(pos_a) ** 2) / np.sum(pos_a ** 2)) if n_pos > 0 else 0.0
    ess_pos_ratio = ess_pos / n_pos if n_pos > 0 else 0.0

    diag: dict[str, Any] = {
        "mode": "lgbm_native_custom_obj",
        "q": float(q),
        "pi_obs_1": round(pi_1, 6),
        "init_margin": round(init_margin, 6),
        "mean_alpha_pos": round(float(np.mean(pos_a)) if n_pos > 0 else 0.0, 4),
        "mean_alpha_neg": round(float(np.mean(alpha_tr[y_tr == 0])), 4),
        "ess_pos": round(ess_pos, 2),
        "ess_pos_ratio": round(ess_pos_ratio, 6),
        "retained_pos_rate": 1.0,
        "minority_collapse_flag": False,
    }
    return p_te, diag


def _fit_predict_arm8_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    outer_fold: int = 0,
    q: float = GCE_Q_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """CatBoost 2-Stage Early-Learning Majorization-Minimization GCE (iterations=60 OOF -> MM refit)."""
    pi_1 = float(np.mean(y_tr == 1))
    pi_1_c = float(np.clip(pi_1, 1e-6, 1.0 - 1e-6))
    pi_0_c = 1.0 - pi_1_c

    ov = dict(overrides or {})
    early_iters = min(60, int(ov.get("iterations", 60)))
    early_ov = {**ov, "iterations": early_iters}

    # Stage A: 5-fold inner OOF early-learning CatBoost (iterations=60, DEC-003 params)
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    n_splits_cb = min(5, n_pos, n_neg)
    if n_splits_cb >= 2:
        psx_early, _ = compute_inner_oof_probs(
            backbone="catboost",
            X_train=X_tr,
            y_noisy=y_tr,
            outer_fold=outer_fold,
            seed=seed,
            n_splits=n_splits_cb,
            overrides=early_ov,
        )
        p0 = np.clip(psx_early[:, 1], 1e-6, 1.0 - 1e-6)
    else:
        p0 = np.full(len(y_tr), pi_1_c, dtype=np.float64)

    # Stage B: Prior-Normalized GCE MM weights normalized per class (mean(w | y=j) = 1.0)
    p_t0 = np.where(y_tr == 1, p0, 1.0 - p0)
    pi_y = np.where(y_tr == 1, pi_1_c, pi_0_c)
    w_raw = np.clip((p_t0 / pi_y) ** float(q), 0.05, 2.0)

    w = np.empty_like(w_raw)
    for cls_j in (0, 1):
        m = y_tr == cls_j
        if np.any(m):
            w[m] = w_raw[m] / float(np.mean(w_raw[m]))

    p_te = fit_predict_proba(
        backbone="catboost",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        sample_weight=w,
        seed=seed,
        overrides=overrides,
    )
    p_te = np.clip(p_te, 1e-6, 1.0 - 1e-6)

    w_pos = w[y_tr == 1]
    ess_pos = float((np.sum(w_pos) ** 2) / np.sum(w_pos ** 2)) if n_pos > 0 else 0.0
    ess_pos_ratio = ess_pos / n_pos if n_pos > 0 else 0.0

    diag: dict[str, Any] = {
        "mode": "catboost_2stage_mm_gce",
        "early_iterations": early_iters,
        "q": float(q),
        "pi_obs_1": round(pi_1, 6),
        "mean_w_raw_pos": round(float(np.mean(w_raw[y_tr == 1])) if n_pos > 0 else 0.0, 4),
        "mean_w_raw_neg": round(float(np.mean(w_raw[y_tr == 0])) if n_neg > 0 else 0.0, 4),
        "w_pos_mass_share": round(float(np.sum(w_pos) / np.sum(w)), 6),
        "ess_pos": round(ess_pos, 2),
        "ess_pos_ratio": round(ess_pos_ratio, 6),
        "retained_pos_rate": 1.0,
        "minority_collapse_flag": False,
    }
    return p_te, diag


def fit_predict_arm8_prior_gce(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    q: float = GCE_Q_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arm 8 (DEC-005): Prior-Normalized Imbalance-Aware GCE (q=0.5)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)

    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        const_p = float(uniq[0]) if len(uniq) == 1 else 0.0
        return np.full(len(X_te), const_p, dtype=np.float64), {
            "mode": "constant_fallback",
            "ess_pos_ratio": 1.0,
            "retained_pos_rate": 1.0,
            "minority_collapse_flag": False,
        }

    if backbone == "lightgbm":
        return _fit_predict_arm8_lgbm(X_tr=X_tr, y_tr=y_tr, X_te=X_te, q=q, seed=seed, overrides=overrides)
    if backbone == "catboost":
        return _fit_predict_arm8_catboost(
            X_tr=X_tr, y_tr=y_tr, X_te=X_te, outer_fold=outer_fold, q=q, seed=seed, overrides=overrides
        )
    raise ValueError(f"Unsupported backbone '{backbone}'. Expected one of {VALID_BACKBONES}.")


def run_upgrade_arms_fold(
    X_train: np.ndarray,
    y_noisy_train: np.ndarray,
    X_test: np.ndarray,
    backbone: str,
    outer_fold: int = 0,
    arms: tuple[str, ...] = UPGRADE_ARM_NAMES,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Run requested Phase 3.5 upgrade arms strictly inside outer training fold D_train^(k)."""
    preds: dict[str, np.ndarray] = {}
    keep_masks: dict[str, np.ndarray] = {}
    diags: dict[str, Any] = {}

    if "arm6_am_cal_cl" in arms:
        p6, km6, d6 = fit_predict_arm6_am_cal_cl(
            backbone=backbone,
            X_train=X_train,
            y_noisy=y_noisy_train,
            X_test=X_test,
            outer_fold=outer_fold,
            rho_min=RHO_MIN_DEFAULT,
            seed=seed,
            overrides=overrides,
        )
        preds["arm6_am_cal_cl"] = p6
        keep_masks["arm6_am_cal_cl"] = km6
        diags["arm6_am_cal_cl"] = d6

    if "arm7_cl_pu_hybrid" in arms:
        p7, km7, d7 = fit_predict_arm7_cl_pu_hybrid(
            backbone=backbone,
            X_train=X_train,
            y_noisy=y_noisy_train,
            X_test=X_test,
            outer_fold=outer_fold,
            rho_min=RHO_MIN_DEFAULT,
            seed=seed,
            overrides=overrides,
        )
        preds["arm7_cl_pu_hybrid"] = p7
        keep_masks["arm7_cl_pu_hybrid"] = km7
        diags["arm7_cl_pu_hybrid"] = d7

    if "arm8_prior_gce" in arms:
        p8, d8 = fit_predict_arm8_prior_gce(
            backbone=backbone,
            X_train=X_train,
            y_noisy=y_noisy_train,
            X_test=X_test,
            outer_fold=outer_fold,
            q=GCE_Q_DEFAULT,
            seed=seed,
            overrides=overrides,
        )
        preds["arm8_prior_gce"] = p8
        diags["arm8_prior_gce"] = d8

    return preds, keep_masks, diags
