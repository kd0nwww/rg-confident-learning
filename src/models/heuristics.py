"""Arm 2 manual tenure heuristic filters (>7d, >30d) per DEC-003."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.gbdt import fit_predict_proba


def apply_tenure_heuristic_filter(
    y_noisy: np.ndarray,
    pre_cut_tenure_days: np.ndarray | None,
    min_tenure_days: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Drop training positives with tenure <= min_tenure_days; keep all negatives untouched."""
    y = np.asarray(y_noisy, dtype=np.int32)
    n_pos_before = int(np.sum(y == 1))
    n_neg_before = int(np.sum(y == 0))

    if pre_cut_tenure_days is None:
        keep_mask = np.ones(len(y), dtype=bool)
        dropped_pos = 0
    else:
        tenure = np.asarray(pre_cut_tenure_days, dtype=np.float64)
        drop_mask = (y == 1) & (tenure <= float(min_tenure_days))
        keep_mask = ~drop_mask
        dropped_pos = int(np.sum(drop_mask))

    n_pos_after = int(np.sum(keep_mask & (y == 1)))
    retained_pos_rate = float(n_pos_after / n_pos_before) if n_pos_before > 0 else 1.0
    diag: dict[str, Any] = {
        "min_tenure_days": int(min_tenure_days),
        "n_pos_before": n_pos_before,
        "n_pos_after": n_pos_after,
        "n_neg_before": n_neg_before,
        "dropped_pos": dropped_pos,
        "retained_pos_rate": round(retained_pos_rate, 6),
    }
    return keep_mask, diag


def fit_predict_tenure_heuristic(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    pre_cut_tenure_days: np.ndarray | None,
    min_tenure_days: int,
    X_test: np.ndarray,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply tenure filter strictly inside D_train and fit backbone on remaining rows."""
    keep_mask, diag = apply_tenure_heuristic_filter(
        y_noisy=y_noisy,
        pre_cut_tenure_days=pre_cut_tenure_days,
        min_tenure_days=min_tenure_days,
    )
    p_test = fit_predict_proba(
        backbone=backbone,
        X_train=X_train[keep_mask],
        y_train=y_noisy[keep_mask],
        X_test=X_test,
        seed=seed,
        overrides=overrides,
    )
    return p_test, keep_mask, diag
