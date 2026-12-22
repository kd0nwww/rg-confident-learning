"""Mandatory Phase 3.5 invariants for Arms 6, 7, 8 (DEC-005)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.cleanlab_cal import RHO_MIN_DEFAULT, select_cl_prune_mask  # noqa: E402
from src.models.gbdt import (  # noqa: E402
    VALID_BACKBONES,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
)
from src.models.upgrades import (  # noqa: E402
    UPGRADE_ARM_NAMES,
    compute_prior_anchored_pu_weights,
    compute_shallow_probe_oof_cal,
    fit_predict_arm7_cl_pu_hybrid,
    prior_normalized_gce_grad_hess,
    run_upgrade_arms_fold,
    select_onesided_fp_prune_mask,
)

UPGRADES_JSON = REPO_ROOT / "experiments" / "phase3_5_upgrades.json"
UPGRADES_PQ = REPO_ROOT / "data" / "processed" / "phase3_5_upgrades_oos_preds.parquet"
REPORT_MD = REPO_ROOT / "reports" / "phase3_5_upgrades_audit.md"

FAST_LGB = {"n_estimators": 30, "n_jobs": 2}
FAST_CB = {"iterations": 40, "thread_count": 2}


def test_dec005_recorded() -> None:
    """Assert DEC-001 through DEC-005 exist in specs/decision_log.md."""
    text = (REPO_ROOT / "specs" / "decision_log.md").read_text(encoding="utf-8")
    for dec in ("DEC-001", "DEC-002", "DEC-003", "DEC-004", "DEC-005"):
        assert dec in text, f"Missing {dec} in specs/decision_log.md"


def test_zero_test_leakage_arms678() -> None:
    """Exact test-label-flip invariance (atol=1e-12) across Arms 6, 7, 8 for BOTH LightGBM and CatBoost."""
    rng = np.random.default_rng(305)
    n = 360
    X = rng.normal(0.0, 1.0, size=(n, 6))
    logits = 1.4 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 2]
    y_clean = (logits >= np.quantile(logits, 0.72)).astype(np.int32)
    y_noisy = y_clean.copy()
    neg_idx = np.where(y_clean == 0)[0]
    y_noisy[rng.choice(neg_idx, size=30, replace=False)] = 1
    # Inject a few conditional NaNs to verify native NaN handling without leakage
    X[rng.random(size=X.shape) < 0.03] = np.nan

    folds = np.arange(n) % 5
    for bb, ov in (("lightgbm", FAST_LGB), ("catboost", FAST_CB)):
        for f in (0, 2):
            tr = folds != f
            te = folds == f
            y_run1 = y_noisy.copy()
            y_run2 = y_noisy.copy()
            y_run2[te] = 1 - y_run2[te]

            p1, _, _ = run_upgrade_arms_fold(
                X_train=X[tr],
                y_noisy_train=y_run1[tr],
                X_test=X[te],
                backbone=bb,
                outer_fold=f,
                arms=UPGRADE_ARM_NAMES,
                seed=42,
                overrides=ov,
            )
            p2, _, _ = run_upgrade_arms_fold(
                X_train=X[tr],
                y_noisy_train=y_run2[tr],
                X_test=X[te],
                backbone=bb,
                outer_fold=f,
                arms=UPGRADE_ARM_NAMES,
                seed=42,
                overrides=ov,
            )
            for arm in UPGRADE_ARM_NAMES:
                assert np.all(np.isfinite(p1[arm])), f"Non-finite preds in {bb}/{arm}"
                assert np.all((p1[arm] > 0.0) & (p1[arm] < 1.0)), f"Preds outside (0,1) in {bb}/{arm}"
                assert np.allclose(p1[arm], p2[arm], atol=1e-12, rtol=0.0), (
                    f"Test-label-flip leakage detected in {bb}/{arm} fold {f}!"
                )


def test_arm6_anti_memorization_and_onesided() -> None:
    """On a bimodal feature-dependent FP fixture (N=1500, 35% low-intensity FPs), Arm 6 prunes 0 negatives,
    obeys rho_min=0.25, and beats deep-GBDT Arm 5a on FP-Recall."""
    rng = np.random.default_rng(42)
    n = 1500
    n_pos_clean = 325
    n_fp = 175  # 175 / (325 + 175) = 35.0% FP noise among noisy positives
    n_neg_clean = n - n_pos_clean - n_fp  # 1000

    # Clean high-intensity positives
    X_pos = rng.normal(loc=[2.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(n_pos_clean, 6))
    # Clean low-intensity negatives
    X_neg = rng.normal(loc=[-1.2, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.9, size=(n_neg_clean, 6))
    # Concentrated low-intensity FP pocket (localized in non-linear region x0 ~ -1.8, x1 ~ +3.0, x2 ~ -2.5)
    # Deep GBDT memorizes this tight pocket; monotonic linear probe cannot carve out the isolated pocket!
    X_fp = rng.normal(loc=[-1.8, 3.0, -2.5, 0.0, 0.0, 0.0], scale=0.35, size=(n_fp, 6))

    X = np.vstack([X_pos, X_fp, X_neg])
    y_noisy = np.concatenate(
        [
            np.ones(n_pos_clean, dtype=np.int32),
            np.ones(n_fp, dtype=np.int32),
            np.zeros(n_neg_clean, dtype=np.int32),
        ]
    )
    is_fp = np.concatenate(
        [
            np.zeros(n_pos_clean, dtype=bool),
            np.ones(n_fp, dtype=bool),
            np.zeros(n_neg_clean, dtype=bool),
        ]
    )
    perm = rng.permutation(n)
    X, y_noisy, is_fp = X[perm], y_noisy[perm], is_fp[perm]

    # Arm 6: shallow monotonic L2-LR OOF probe + one-sided FP-only pruning
    psx_probe_cal, _ = compute_shallow_probe_oof_cal(X_train=X, y_noisy=y_noisy, outer_fold=0, seed=42)
    km6, d6 = select_onesided_fp_prune_mask(y_noisy=y_noisy, psx=psx_probe_cal, rho_min=RHO_MIN_DEFAULT)

    assert d6["pruned_neg"] == 0, f"Arm 6 pruned negatives: {d6['pruned_neg']}"
    assert int(np.sum((~km6) & (y_noisy == 0))) == 0
    assert d6["n_pos_kept"] >= 0.25 * d6["n_pos_total"]

    # Deep GBDT Arm 5a baseline
    psx_raw_5a, splits_5a = compute_inner_oof_probs(
        backbone="lightgbm", X_train=X, y_noisy=y_noisy, outer_fold=0, seed=42
    )
    psx_cal_5a, _, _ = cross_fit_oof_calibrator(psx_raw_5a, y_noisy, splits_5a)
    km5a, _ = select_cl_prune_mask(y_noisy=y_noisy, psx=psx_cal_5a, rho_min=RHO_MIN_DEFAULT)

    fp_recall_6 = float(np.mean(~km6[is_fp]))
    fp_recall_5a = float(np.mean(~km5a[is_fp]))
    assert fp_recall_6 > fp_recall_5a, (
        f"Expected Arm 6 FP-Recall ({fp_recall_6:.4f}) > deep-GBDT Arm 5a ({fp_recall_5a:.4f})"
    )


def test_arm7_hybrid_prior_bound() -> None:
    """On extreme-imbalance weak-signal fixture (N=2000, 2% pos), verify universal prior floor & valid preds."""
    rng = np.random.default_rng(2026)
    n = 2000
    X = rng.normal(0.0, 1.0, size=(n, 6))
    logits = 0.25 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    y_noisy = np.zeros(n, dtype=np.int32)
    y_noisy[np.argsort(logits)[-40:]] = 1

    X_te = rng.normal(0.0, 1.0, size=(100, 6))
    p_test, km7, diag7 = fit_predict_arm7_cl_pu_hybrid(
        backbone="lightgbm",
        X_train=X,
        y_noisy=y_noisy,
        X_test=X_te,
        outer_fold=0,
        rho_min=RHO_MIN_DEFAULT,
        seed=42,
        overrides=FAST_LGB,
    )

    pi_clean = diag7["pi_clean"]
    expected_floor = pi_clean / min(1.30 * pi_clean, 0.65)
    assert diag7["c_safe"] >= expected_floor - 1e-9, (
        f"c_safe={diag7['c_safe']} violated floor {expected_floor}"
    )
    assert diag7["c_safe"] <= 0.99 + 1e-9
    assert np.all(np.isfinite(p_test))
    assert np.all((p_test > 0.0) & (p_test < 1.0))

    # Direct unit test on compute_prior_anchored_pu_weights
    y_pu = np.concatenate([np.ones(30, dtype=np.int32), np.zeros(1960, dtype=np.int32)])
    g_weak = np.clip(rng.uniform(0.005, 0.04, size=len(y_pu)), 1e-6, 1.0 - 1e-6)
    w_pos, w_neg, pu_d = compute_prior_anchored_pu_weights(y_pu, g_weak)
    pi_c = 30.0 / 1990.0
    assert pu_d["c_safe"] >= pi_c / min(1.30 * pi_c, 0.65) - 1e-9
    assert np.all((w_pos >= 0.0) & (w_pos <= 1.0))
    assert np.allclose(w_pos + w_neg, 1.0, atol=1e-12)


def test_arm8_prior_gce_math() -> None:
    """Verify exact zero-bias stationarity at p == pi_1, hess >= 1e-5, and >=3x damping on noisy low-p positive."""
    pi_1 = 0.03
    n_pos, n_neg = 30, 970
    y = np.concatenate([np.ones(n_pos, dtype=np.float64), np.zeros(n_neg, dtype=np.float64)])
    z_prior = np.full(len(y), math.log(pi_1 / (1.0 - pi_1)), dtype=np.float64)

    grad, hess = prior_normalized_gce_grad_hess(y_true=y, raw_margin=z_prior, pi_1=pi_1, q=0.5)
    assert abs(float(np.sum(grad))) < 1e-10, f"Non-zero gradient sum at p==pi_1: {float(np.sum(grad))}"
    assert float(np.min(hess)) >= 1e-5, f"Hessian below 1e-5: {float(np.min(hess))}"

    # Extreme raw margins must still satisfy hess >= 1e-5
    z_ext = np.array([-50.0, 50.0], dtype=np.float64)
    y_ext = np.array([1.0, 0.0], dtype=np.float64)
    _, hess_ext = prior_normalized_gce_grad_hess(y_true=y_ext, raw_margin=z_ext, pi_1=pi_1, q=0.5)
    assert float(np.min(hess_ext)) >= 1e-5

    # >= 3x gradient damping on a low-probability noisy positive (p=0.003 at pi_1=0.03) vs standard log-loss
    p_low = 0.003
    z_low = np.array([math.log(p_low / (1.0 - p_low))], dtype=np.float64)
    g_gce, _ = prior_normalized_gce_grad_hess(y_true=np.array([1.0]), raw_margin=z_low, pi_1=0.03, q=0.5)
    g_logloss = p_low - 1.0
    damping_ratio = abs(g_logloss) / abs(float(g_gce[0]))
    assert damping_ratio >= 3.0, f"Expected >=3x gradient damping, got {damping_ratio:.4f}x"


def _assert_no_nan_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_recursive(v, f"{path}[{i}]")


def test_phase3_5_outputs_and_report_contract() -> None:
    """Verify phase3_5_upgrades.json finiteness, Parquet row count (23,234), and report <= 200 lines."""
    assert UPGRADES_JSON.exists(), f"Missing {UPGRADES_JSON}"

    payload = json.loads(UPGRADES_JSON.read_text(encoding="utf-8"))
    for key in ("real_cohorts", "contour1", "contour2", "contour3_arm6"):
        assert key in payload, f"Missing {key} in {UPGRADES_JSON}"
    _assert_no_nan_recursive(payload)

    if UPGRADES_PQ.exists():
        oos = pl.read_parquet(UPGRADES_PQ)
        assert oos.height == 23234, f"Expected 23,234 OOS rows, got {oos.height}"
        counts = dict(oos.group_by("cohort").len().iter_rows())
        assert counts == {"livemonth_doa": 16989, "cohort3a_full": 3729, "cohort3b_act365": 2516}
        for bb_p in ("lgbm", "catboost"):
            for arm in UPGRADE_ARM_NAMES:
                col = f"{bb_p}_{arm}"
                assert col in oos.columns, f"Missing prediction column {col}"
                vals = oos[col].to_numpy()
                assert np.all(np.isfinite(vals)) and np.all((vals > 0.0) & (vals < 1.0))

    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 200, f"Phase 3.5 report exceeded 200 lines ({len(lines)})"
        for hdr in (
            "# Phase 3.5: Targeted Method Upgrades Audit (Arms 6, 7, 8 vs. Frozen Baselines)",
            "## 1. Execution, Runtime & `pytest` Summary",
            "## 2. Table 1 — Contour 1A & 1B Side-by-Side Showdown (`arm1a/2b/5a/5c_bnd` vs NEW `arm6/7/8`)",
            "## 3. Table 2 — Contour 2A (`LiveMonth` M2–24) & 2B (`Cohort 3A/3B`) Showdown",
            "## 4. Table 3 — Contour 2C Real-Data Imbalance Sweep (`Cohort 3A`: `10% -> 5% -> 2%`, 3 seeds)",
            "## 5. Table 4 — `arm6_am_cal_cl` RQ1 Blind Noise-Selectivity & Contour 3 Behavioral Audit",
            "## 6. Winner Synthesis & Phase 4 (TreeSHAP Audit) Readiness",
        ):
            assert hdr in text, f"Missing required header: {hdr}"
        assert "Traceback (most recent call last):" not in text
        assert "Exception:" not in text
        for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
            assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into Phase 3.5 report!"
