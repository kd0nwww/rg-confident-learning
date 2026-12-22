"""Arms 4 & 5 Confident Learning: Standard vs. Imbalance-Aware Calibrated CL.

Strictly adheres to DEC-003 and specs/phase_briefs/phase2.md:
- Arm 4a: Standard uncalibrated CL pruning (UNGUARDED; fallback only if <2 positives remain).
- Arm 4b: Standard uncalibrated CL Class-Balanced Inverse-Noise Soft Reweighting.
- Arm 5a: Calibrated CL pruning with strict rho_min=0.25 minority retention guardrail.
- Arm 5b: Calibrated CL Class-Balanced Inverse-Noise Soft Reweighting with rho_min=0.25 prior floor.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from cleanlab.count import compute_confident_joint
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

from src.models.gbdt import fit_predict_proba

RHO_MIN_DEFAULT = 0.25
RHO_MAX_DEFAULT = 1.0


def compute_class_balanced_reweights(
    y_noisy: np.ndarray,
    psx: np.ndarray,
    rho_min: float | None = None,
    rho_max: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact Class-Balanced Inverse-Noise Soft Weights preserving clean class prior pi_1*."""
    y = np.asarray(y_noisy, dtype=np.int32)
    probs = np.asarray(psx, dtype=np.float64)
    n = len(y)
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    pi_obs = np.array([n_neg / n, n_pos / n], dtype=np.float64)
    C = compute_confident_joint(labels=y, pred_probs=probs, calibrate=True)
    total_c = float(np.sum(C))
    if total_c > 0.0:
        Q = C / total_c
        pi_star_raw = Q.sum(axis=0).astype(np.float64)
    else:
        Q = np.diag(pi_obs)
        pi_star_raw = pi_obs.copy()

    pi_1_est = float(pi_star_raw[1])
    prior_floor_triggered = False
    prior_ceil_triggered = False
    if rho_min is not None:
        floor_val = float(rho_min) * float(pi_obs[1])
        if pi_1_est < floor_val:
            prior_floor_triggered = True
        pi_1_eff = max(pi_1_est, floor_val)
    else:
        pi_1_eff = max(pi_1_est, 1e-4)

    if rho_max is not None:
        ceil_val = float(rho_max) * float(pi_obs[1])
        if pi_1_eff > ceil_val:
            prior_ceil_triggered = True
        pi_1_eff = min(pi_1_eff, ceil_val)

    pi_1_eff = min(max(pi_1_eff, 1e-4), 1.0 - 1e-4)
    pi_star_eff = np.array([1.0 - pi_1_eff, pi_1_eff], dtype=np.float64)

    # Self-confidence s_i = clip(psx[i, y_noisy[i]], 1e-4, 1.0)
    s = np.clip(probs[np.arange(n), y], 1e-4, 1.0)
    w_raw = np.empty(n, dtype=np.float64)
    for cls_j, mask in ((0, neg_mask), (1, pos_mask)):
        mean_s_j = float(np.mean(s[mask]))
        w_raw[mask] = (s[mask] / mean_s_j) * (pi_star_eff[cls_j] / max(pi_obs[cls_j], 1e-12))

    w = w_raw / float(np.mean(w_raw))

    w_pos = w[pos_mask]
    ess_pos = float((np.sum(w_pos) ** 2) / np.sum(w_pos ** 2)) if n_pos > 0 else 0.0
    ess_pos_ratio = ess_pos / n_pos if n_pos > 0 else 0.0

    diag: dict[str, Any] = {
        "pi_obs_1": round(float(pi_obs[1]), 6),
        "pi_star_1_raw": round(pi_1_est, 6),
        "pi_star_1_eff": round(float(pi_star_eff[1]), 6),
        "pi_ratio_raw_to_obs": round(pi_1_est / max(float(pi_obs[1]), 1e-12), 4),
        "prior_floor_triggered": prior_floor_triggered,
        "prior_ceil_triggered": prior_ceil_triggered,
        "w_mean": round(float(np.mean(w)), 6),
        "w_pos_mass_share": round(float(np.sum(w_pos) / np.sum(w)), 6),
        "ess_pos": round(ess_pos, 2),
        "ess_pos_ratio": round(ess_pos_ratio, 6),
        "confident_joint": [[int(C[0, 0]), int(C[0, 1])], [int(C[1, 0]), int(C[1, 1])]],
    }
    return w, diag


def select_cl_prune_mask(
    y_noisy: np.ndarray,
    psx: np.ndarray,
    rho_min: float | None = None,
    max_neg_prune_frac: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Identify label issues via cleanlab; optionally enforce Arm 5 rho_min minority guardrail."""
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
    raw_flagged_pos = int(np.sum(issue_mask & (y == 1)))
    raw_flagged_neg = int(np.sum(issue_mask & (y == 0)))

    pos_cap_triggered = False
    neg_cap_triggered = False
    minority_collapse_flag = False

    if rho_min is not None:
        # Arm 5a guarded pruning using normalized_margin quality ranking
        quality = np.asarray(
            get_label_quality_scores(labels=y, pred_probs=probs, method="normalized_margin"),
            dtype=np.float64,
        )
        final_issue = issue_mask.copy()

        pos_idx = np.where(y == 1)[0]
        max_prune_pos = int(math.floor((1.0 - float(rho_min)) * n_pos))
        if raw_flagged_pos > max_prune_pos:
            pos_cap_triggered = True
            final_issue[pos_idx] = False
            if max_prune_pos > 0:
                # Deterministic tie-breaking by index after quality score
                order_pos = np.lexsort((pos_idx, quality[pos_idx]))
                final_issue[pos_idx[order_pos[:max_prune_pos]]] = True

        neg_idx = np.where(y == 0)[0]
        max_prune_neg = int(math.floor(float(max_neg_prune_frac) * n_neg))
        if raw_flagged_neg > max_prune_neg:
            neg_cap_triggered = True
            final_issue[neg_idx] = False
            if max_prune_neg > 0:
                order_neg = np.lexsort((neg_idx, quality[neg_idx]))
                final_issue[neg_idx[order_neg[:max_prune_neg]]] = True

        keep_mask = ~final_issue
    else:
        # Arm 4a UNGUARDED standard CL pruning
        keep_mask = ~issue_mask
        n_pos_kept = int(np.sum(keep_mask & (y == 1)))
        if n_pos_kept < 2:
            minority_collapse_flag = True
            pos_idx = np.where(y == 1)[0]
            k_keep = min(5, len(pos_idx))
            # Deterministic top-k highest psx[:, 1] positives solely to keep GBDT runnable
            top_order = np.lexsort((pos_idx, -probs[pos_idx, 1]))
            keep_mask[pos_idx[top_order[:k_keep]]] = True

    n_pos_kept_final = int(np.sum(keep_mask & (y == 1)))
    n_neg_kept_final = int(np.sum(keep_mask & (y == 0)))
    retained_pos_rate = float(n_pos_kept_final / n_pos) if n_pos > 0 else 1.0
    pruned_neg_rate = float((n_neg - n_neg_kept_final) / n_neg) if n_neg > 0 else 0.0

    diag: dict[str, Any] = {
        "n_pos_total": n_pos,
        "n_neg_total": n_neg,
        "raw_flagged_pos": raw_flagged_pos,
        "raw_flagged_neg": raw_flagged_neg,
        "n_pos_kept": n_pos_kept_final,
        "n_neg_kept": n_neg_kept_final,
        "retained_pos_rate": round(retained_pos_rate, 6),
        "pruned_pos_rate": round(1.0 - retained_pos_rate, 6),
        "pruned_neg_rate": round(pruned_neg_rate, 6),
        "minority_collapse_flag": minority_collapse_flag,
        "below_25pct_retention": retained_pos_rate < 0.25,
        "pos_cap_triggered": pos_cap_triggered,
        "neg_cap_triggered": neg_cap_triggered,
    }
    return keep_mask, diag


def fit_predict_cl_prune(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    psx: np.ndarray,
    X_test: np.ndarray,
    rho_min: float | None = None,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit Arm 4a (rho_min=None) or Arm 5a (rho_min=0.25) pruned model."""
    keep_mask, diag = select_cl_prune_mask(y_noisy=y_noisy, psx=psx, rho_min=rho_min)
    p_test = fit_predict_proba(
        backbone=backbone,
        X_train=X_train[keep_mask],
        y_train=y_noisy[keep_mask],
        X_test=X_test,
        seed=seed,
        overrides=overrides,
    )
    return p_test, keep_mask, diag


def fit_predict_cl_reweight(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    psx: np.ndarray,
    X_test: np.ndarray,
    rho_min: float | None = None,
    rho_max: float | None = None,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit Arm 4b (rho_min=None), Arm 5b (rho_min=0.25), or Arm 5c (rho_min=0.25, rho_max=1.0)."""
    weights, diag = compute_class_balanced_reweights(
        y_noisy=y_noisy, psx=psx, rho_min=rho_min, rho_max=rho_max
    )
    p_test = fit_predict_proba(
        backbone=backbone,
        X_train=X_train,
        y_train=y_noisy,
        X_test=X_test,
        sample_weight=weights,
        seed=seed,
        overrides=overrides,
    )
    return p_test, weights, diag


def fit_predict_cl_reweight_bounded(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    psx: np.ndarray,
    X_test: np.ndarray,
    rho_min: float = RHO_MIN_DEFAULT,
    rho_max: float = RHO_MAX_DEFAULT,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Arm 5c (DEC-004): Two-sided prior-bounded Calibrated CL reweighting [0.25*pi_obs, 1.0*pi_obs]."""
    return fit_predict_cl_reweight(
        backbone=backbone,
        X_train=X_train,
        y_noisy=y_noisy,
        psx=psx,
        X_test=X_test,
        rho_min=rho_min,
        rho_max=rho_max,
        seed=seed,
        overrides=overrides,
    )
