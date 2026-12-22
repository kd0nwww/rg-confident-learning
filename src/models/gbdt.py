"""GBDT backbone factories, nested inner-OOF generator, cross-fitted calibrator, and metrics.

Strictly adheres to DEC-003 and specs/phase_briefs/phase2.md:
- Natural class priors only (NO auto_class_weights / is_unbalance).
- Strictly nested 5-fold inner OOF stratified on binary y_noisy only.
- Cross-fitted inner-OOF Platt vs. Isotonic calibration selected by lower inner-OOF Brier.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

VALID_BACKBONES: tuple[str, ...] = ("lightgbm", "catboost")


def make_backbone(
    backbone: str,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> LGBMClassifier | CatBoostClassifier:
    """Create a locked natural-prior GBDT backbone per DEC-003."""
    ov = overrides or {}
    if backbone == "lightgbm":
        params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": 4,
            "verbose": -1,
        }
        params.update(ov)
        return LGBMClassifier(**params)
    if backbone == "catboost":
        params = {
            "iterations": 400,
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "loss_function": "Logloss",
            "random_seed": seed,
            "thread_count": 4,
            "verbose": 0,
            "allow_writing_files": False,
        }
        params.update(ov)
        return CatBoostClassifier(**params)
    raise ValueError(f"Unsupported backbone '{backbone}'. Expected one of {VALID_BACKBONES}.")


def fit_predict_proba(
    backbone: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fit backbone on (X_train, y_train[, sample_weight]) and return P(y=1 | X_test)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int32)
    X_te = np.asarray(X_test, dtype=np.float64)

    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64)
        nz = w > 1e-12
        X_tr = X_tr[nz]
        y_tr = y_tr[nz]
        w = w[nz]
    else:
        w = None

    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        const_p = float(uniq[0]) if len(uniq) == 1 else 0.0
        return np.full(X_te.shape[0], const_p, dtype=np.float64)

    model = make_backbone(backbone=backbone, seed=seed, overrides=overrides)
    if w is not None:
        model.fit(X_tr, y_tr, sample_weight=w)
    else:
        model.fit(X_tr, y_tr)
    proba = np.asarray(model.predict_proba(X_te)[:, 1], dtype=np.float64)
    return np.clip(proba, 0.0, 1.0)


def compute_inner_oof_probs(
    backbone: str,
    X_train: np.ndarray,
    y_noisy: np.ndarray,
    outer_fold: int = 0,
    seed: int = 42,
    n_splits: int = 5,
    overrides: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Compute strictly nested 5-fold inner OOF probabilities stratified on binary y_noisy only."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + outer_fold)
    inner_splits = list(skf.split(X_tr, y_tr))

    p_oof = np.empty(len(y_tr), dtype=np.float64)
    for m, (tr_idx, va_idx) in enumerate(inner_splits):
        p_oof[va_idx] = fit_predict_proba(
            backbone=backbone,
            X_train=X_tr[tr_idx],
            y_train=y_tr[tr_idx],
            X_test=X_tr[va_idx],
            seed=seed,
            overrides=overrides,
        )
    p_oof = np.clip(p_oof, 0.0, 1.0)
    psx_raw = np.column_stack([1.0 - p_oof, p_oof])
    return psx_raw, inner_splits


def _safe_logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


class ProbabilityCalibrator:
    """Wrapper for Platt (logistic regression on logit) or Isotonic probability calibration."""

    def __init__(self, method: str) -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._model: Any = None
        self._const_p: float | None = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(p_raw, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)
        if len(np.unique(y_arr)) < 2:
            self._const_p = float(np.mean(y_arr))
            return self
        if self.method == "platt":
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(_safe_logit(p).reshape(-1, 1), y_arr)
            self._model = lr
        else:
            iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
            iso.fit(p, y_arr.astype(np.float64))
            self._model = iso
        return self

    def predict(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.asarray(p_raw, dtype=np.float64)
        if self._const_p is not None:
            return np.full(len(p), self._const_p, dtype=np.float64)
        if self.method == "platt":
            out = self._model.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1]
        else:
            out = self._model.predict(p)
        return np.clip(np.asarray(out, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def cross_fit_oof_calibrator(
    psx_raw: np.ndarray,
    y_noisy: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, ProbabilityCalibrator, dict[str, Any]]:
    """Cross-fit Platt & Isotonic on inner folds, pick lower inner-OOF Brier, return psx_cal & test calibrator."""
    p_raw = np.asarray(psx_raw[:, 1], dtype=np.float64)
    y_tr = np.asarray(y_noisy, dtype=np.int32)

    p_platt_oof = np.empty(len(y_tr), dtype=np.float64)
    p_iso_oof = np.empty(len(y_tr), dtype=np.float64)

    for tr_idx, va_idx in inner_splits:
        cal_p = ProbabilityCalibrator("platt").fit(p_raw[tr_idx], y_tr[tr_idx])
        p_platt_oof[va_idx] = cal_p.predict(p_raw[va_idx])

        cal_i = ProbabilityCalibrator("isotonic").fit(p_raw[tr_idx], y_tr[tr_idx])
        p_iso_oof[va_idx] = cal_i.predict(p_raw[va_idx])

    brier_raw = float(brier_score_loss(y_tr, p_raw))
    brier_platt = float(brier_score_loss(y_tr, p_platt_oof))
    brier_iso = float(brier_score_loss(y_tr, p_iso_oof))

    if brier_platt <= brier_iso:
        chosen = "platt"
        p_cal_oof = p_platt_oof
    else:
        chosen = "isotonic"
        p_cal_oof = p_iso_oof

    p_cal_oof = np.clip(p_cal_oof, 1e-6, 1.0 - 1e-6)
    psx_cal = np.column_stack([1.0 - p_cal_oof, p_cal_oof])

    # Full-train calibrator fit strictly on (psx_raw[:, 1], y_noisy) inside D_train for Arm 1b test transform
    full_cal = ProbabilityCalibrator(chosen).fit(p_raw, y_tr)
    diag = {
        "chosen_calibrator": chosen,
        "inner_brier_raw": round(brier_raw, 6),
        "inner_brier_platt": round(brier_platt, 6),
        "inner_brier_isotonic": round(brier_iso, 6),
    }
    return psx_cal, full_cal, diag


def compute_ece_quantile(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with n_bins equal-mass quantile bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, min(n_bins, n))
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(np.mean(y[idx])) - float(np.mean(p[idx])))
    return float(ece)


def compute_ece_uniform(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with n_bins equal-width bins on [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    """Compute exact PR-AUC, AUROC, Brier Score, ECE_quantile, and ECE_uniform."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece_quantile": compute_ece_quantile(y, p, n_bins=10),
        "ece_uniform": compute_ece_uniform(y, p, n_bins=10),
    }
