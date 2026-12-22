"""Arm 3 PU Learning baselines: Elkan-Noto (SCAR) and PULSNAR (SNAR, Kumar & Lambert 2024).

Strictly adheres to DEC-003 and specs/phase_briefs/phase2.md:
- Backbone-matched over CatBoost/LightGBM.
- Clustering standardization/imputation happens strictly inside D_train labeled positives P;
  GBDT fitting always uses original X_train with native NaNs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.models.gbdt import fit_predict_proba


def compute_elkan_noto_weights(
    y_noisy: np.ndarray,
    psx_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute Elkan-Noto SCAR label frequency c and unlabeled positive/negative weights."""
    y = np.asarray(y_noisy, dtype=np.int32)
    g = np.clip(np.asarray(psx_raw[:, 1], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pos_mask = y == 1
    u_mask = y == 0

    pi_obs = float(np.mean(pos_mask))
    c_raw = float(np.mean(g[pos_mask]))
    c = float(np.clip(c_raw, max(pi_obs, 0.05), 0.99))

    g_u = g[u_mask]
    w_pos_u = np.clip(((1.0 - c) / c) * (g_u / (1.0 - g_u)), 0.0, 1.0)
    w_neg_u = 1.0 - w_pos_u

    diag: dict[str, Any] = {
        "pi_obs": round(pi_obs, 6),
        "c_raw": round(c_raw, 6),
        "c_clipped": round(c, 6),
        "implied_alpha": round(float(np.mean(w_pos_u)), 6),
        "mean_w_pos_u": round(float(np.mean(w_pos_u)), 6),
    }
    return w_pos_u, w_neg_u, diag


def _fit_pu_weighted_backbone(
    backbone: str,
    X_pos: np.ndarray,
    X_u: np.ndarray,
    w_pos_u: np.ndarray,
    w_neg_u: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fit backbone on (P, 1, 1.0) U (U, 1, w_pos_u) U (U, 0, w_neg_u)."""
    X_aug = np.vstack([X_pos, X_u, X_u])
    y_aug = np.concatenate(
        [
            np.ones(len(X_pos), dtype=np.int32),
            np.ones(len(X_u), dtype=np.int32),
            np.zeros(len(X_u), dtype=np.int32),
        ]
    )
    w_aug = np.concatenate(
        [
            np.ones(len(X_pos), dtype=np.float64),
            np.asarray(w_pos_u, dtype=np.float64),
            np.asarray(w_neg_u, dtype=np.float64),
        ]
    )
    return fit_predict_proba(
        backbone=backbone,
        X_train=X_aug,
        y_train=y_aug,
        X_test=X_test,
        sample_weight=w_aug,
        seed=seed,
        overrides=overrides,
    )


def fit_predict_elkan_noto(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    psx_raw: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arm 3a: Elkan-Noto SCAR PU baseline."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_noisy, dtype=np.int32)
    w_pos_u, w_neg_u, diag = compute_elkan_noto_weights(y, psx_raw)
    p_test = _fit_pu_weighted_backbone(
        backbone=backbone,
        X_pos=X_tr[y == 1],
        X_u=X_tr[y == 0],
        w_pos_u=w_pos_u,
        w_neg_u=w_neg_u,
        X_test=X_test,
        seed=seed,
        overrides=overrides,
    )
    return p_test, diag


def select_pulsnar_clusters(
    X_pos: np.ndarray,
    seed: int = 42,
    min_cluster_size: int = 20,
    k_candidates: tuple[int, ...] = (2, 3, 4, 5),
) -> tuple[np.ndarray, int, list[int]]:
    """Median-impute & standardize X_pos strictly inside D_train and pick K maximizing silhouette."""
    Xp = np.asarray(X_pos, dtype=np.float64).copy()
    n_pos = Xp.shape[0]
    if n_pos < 4:
        return np.zeros(n_pos, dtype=np.int32), 1, [n_pos]

    # Median-impute conditional NaNs strictly inside X_pos (fallback 0.0 if whole column is NaN)
    for col_idx in range(Xp.shape[1]):
        col = Xp[:, col_idx]
        nan_mask = ~np.isfinite(col)
        if np.any(nan_mask):
            valid = col[~nan_mask]
            med = float(np.median(valid)) if len(valid) > 0 else 0.0
            col[nan_mask] = med

    X_std = StandardScaler().fit_transform(Xp)

    best_k: int | None = None
    best_sil = -2.0
    best_labels: np.ndarray | None = None

    for k in k_candidates:
        if k >= n_pos:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_std)
        _, counts = np.unique(labels, return_counts=True)
        if len(counts) < k or int(np.min(counts)) < min_cluster_size:
            continue
        sil = float(silhouette_score(X_std, labels))
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    if best_labels is None or best_k is None:
        # Fallback K=2 per Phase 2 spec
        km = KMeans(n_clusters=2, n_init=10, random_state=seed)
        best_labels = km.fit_predict(X_std)
        best_k = 2

    sizes = [int(np.sum(best_labels == j)) for j in range(best_k)]
    return best_labels.astype(np.int32), int(best_k), sizes


def fit_predict_pulsnar(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    X_test: np.ndarray,
    outer_fold: int = 0,
    seed: int = 42,
    alpha_cap: float = 0.50,
    min_cluster_size: int = 20,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arm 3b: PULSNAR SNAR sub-cluster PU wrapper over CatBoost/LightGBM."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_noisy, dtype=np.int32)
    X_pos = X_tr[y == 1]
    X_u = X_tr[y == 0]
    n_u = len(X_u)

    cluster_labels, chosen_k, cluster_sizes = select_pulsnar_clusters(
        X_pos=X_pos,
        seed=seed + outer_fold,
        min_cluster_size=min_cluster_size,
    )

    r_list: list[np.ndarray] = []
    c_j_list: list[float] = []
    alpha_j_list: list[float] = []

    for j in range(chosen_k):
        X_pj = X_pos[cluster_labels == j]
        n_pj = len(X_pj)
        if n_pj < 2:
            continue
        X_sub = np.vstack([X_pj, X_u])
        y_sub = np.concatenate([np.ones(n_pj, dtype=np.int32), np.zeros(n_u, dtype=np.int32)])
        n_splits_j = min(5, n_pj)
        skf = StratifiedKFold(n_splits=n_splits_j, shuffle=True, random_state=seed + outer_fold + 100 + j)
        g_j = np.empty(len(y_sub), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X_sub, y_sub):
            g_j[va_idx] = fit_predict_proba(
                backbone=backbone,
                X_train=X_sub[tr_idx],
                y_train=y_sub[tr_idx],
                X_test=X_sub[va_idx],
                seed=seed,
                overrides=overrides,
            )
        g_j = np.clip(g_j, 1e-6, 1.0 - 1e-6)
        g_pos_j = g_j[:n_pj]
        g_u_j = g_j[n_pj:]
        pi_j = n_pj / (n_pj + n_u)
        c_j = float(np.clip(np.mean(g_pos_j), max(pi_j, 0.05), 0.99))
        r_j = np.clip(((1.0 - c_j) / c_j) * (g_u_j / (1.0 - g_u_j)), 0.0, 1.0)
        r_list.append(r_j)
        c_j_list.append(round(c_j, 6))
        alpha_j_list.append(float(np.mean(r_j)))

    if not r_list:
        w_pos_u = np.zeros(n_u, dtype=np.float64)
        alpha_raw = 0.0
        alpha_bounded = 0.0
    else:
        alpha_raw = float(sum(alpha_j_list))
        if alpha_raw > alpha_cap:
            scale = alpha_cap / alpha_raw
            r_list = [r * scale for r in r_list]
        w_pos_u = np.clip(np.sum(r_list, axis=0), 0.0, 1.0)
        alpha_bounded = float(np.mean(w_pos_u))

    w_neg_u = 1.0 - w_pos_u
    p_test = _fit_pu_weighted_backbone(
        backbone=backbone,
        X_pos=X_pos,
        X_u=X_u,
        w_pos_u=w_pos_u,
        w_neg_u=w_neg_u,
        X_test=X_test,
        seed=seed,
        overrides=overrides,
    )
    diag: dict[str, Any] = {
        "chosen_k": chosen_k,
        "cluster_sizes": cluster_sizes,
        "c_j": c_j_list,
        "alpha_raw": round(alpha_raw, 6),
        "alpha_bounded": round(alpha_bounded, 6),
        "mean_w_pos_u": round(float(np.mean(w_pos_u)), 6),
    }
    return p_test, diag
