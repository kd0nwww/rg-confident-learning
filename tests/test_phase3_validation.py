"""Mandatory Phase 3 invariants for 3-Contour Validation Protocol & Arm 5c guardrail."""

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

from src import validation as val_mod  # noqa: E402
from src.models.cleanlab_cal import (  # noqa: E402
    RHO_MAX_DEFAULT,
    RHO_MIN_DEFAULT,
    compute_class_balanced_reweights,
)
from src.models.gbdt import compute_inner_oof_probs, cross_fit_oof_calibrator  # noqa: E402

CONTOURS_JSON = REPO_ROOT / "experiments" / "phase3_contours.json"
REPORT_MD = REPO_ROOT / "reports" / "phase3_validation_audit.md"
ARM5C_PQ = REPO_ROOT / "data" / "processed" / "phase3_arm5c_oos_preds.parquet"

FAST_LGB = {"n_estimators": 30, "n_jobs": 2}


def test_dec004_recorded() -> None:
    """Assert DEC-001 through DEC-004 exist in specs/decision_log.md."""
    text = (REPO_ROOT / "specs" / "decision_log.md").read_text(encoding="utf-8")
    for dec in ("DEC-001", "DEC-002", "DEC-003", "DEC-004"):
        assert dec in text, f"Missing {dec} in specs/decision_log.md"


def test_contour1_noise_injector_contracts() -> None:
    """Verify inject_rg_noise rates, zero X/y_test mutation, and genuine feature-dependent bias."""
    c3 = pl.read_parquet(REPO_ROOT / "data" / "processed" / "cohort3_features.parquet")
    schema = json.loads((REPO_ROOT / "experiments" / "phase1_feature_schema.json").read_text(encoding="utf-8"))
    fcols = list(schema["X_cohort3"])

    clean = c3.filter(pl.col("rg_sublabel_group").is_in(["CONTROL", "VERIFIED_PG"])).sort("UserID")
    X = clean.select(fcols).to_numpy().astype(np.float64)
    y_true = clean["y_clean_pg"].to_numpy().astype(np.int32)
    folds = clean["outer_fold"].to_numpy()
    span = clean["active_span_days"].to_numpy().astype(np.float64)
    turn = clean["total_turnover_log1p"].to_numpy().astype(np.float64)
    hold = clean["total_hold_signed_log"].to_numpy().astype(np.float64)

    tr = folds != 0
    te = folds == 0
    X_tr_copy = X[tr].copy()
    y_te_orig = y_true[te].copy()

    for eta_fp, eta_fn in ((0.20, 0.00), (0.35, 0.00), (0.35, 0.20)):
        y_tilde, is_fp, is_fn = val_mod.inject_rg_noise(
            X_train=X[tr],
            y_true_train=y_true[tr],
            active_span_days=span[tr],
            eta_fp=eta_fp,
            eta_fn=eta_fn,
            seed=42,
            total_turnover_log1p=turn[tr],
            total_hold_signed_log=hold[tr],
        )
        # 1. Zero feature values altered & test labels untouched
        assert np.array_equal(X[tr], X_tr_copy, equal_nan=True)
        assert np.array_equal(y_true[te], y_te_orig)

        # 2. Realized FP and FN fractions match targets within +-0.02
        realized_fp = float(np.sum(is_fp) / np.sum(y_tilde == 1))
        realized_fn = float(np.sum(is_fn) / np.sum(y_true[tr] == 1))
        assert abs(realized_fp - eta_fp) <= 0.02, f"Realized FP {realized_fp} vs target {eta_fp}"
        assert abs(realized_fn - eta_fn) <= 0.02, f"Realized FN {realized_fn} vs target {eta_fn}"

        # 3. Genuine feature-dependent short-span / low-turnover FP bias
        unflipped_ctrl = (y_true[tr] == 0) & (~is_fp)
        assert float(np.mean(span[tr][is_fp])) < float(np.mean(span[tr][unflipped_ctrl]))
        assert float(np.mean(turn[tr][is_fp])) < float(np.mean(turn[tr][unflipped_ctrl]))

    # 4. Verify 50% FP rate on lower-prevalence subset (uncapped) AND 0.5*n_neg_clean safety cap on 44.2% native
    neg_tr_idx = np.where(y_true[tr] == 0)[0]
    pos_tr_idx = np.where(y_true[tr] == 1)[0][:200]
    sub = np.sort(np.concatenate([neg_tr_idx, pos_tr_idx]))
    yt_sub, fp_sub, fn_sub = val_mod.inject_rg_noise(
        X_train=X[tr][sub],
        y_true_train=y_true[tr][sub],
        active_span_days=span[tr][sub],
        eta_fp=0.50,
        eta_fn=0.20,
        seed=42,
        total_turnover_log1p=turn[tr][sub],
        total_hold_signed_log=hold[tr][sub],
    )
    assert abs(float(np.sum(fp_sub) / np.sum(yt_sub == 1)) - 0.50) <= 0.02
    assert abs(float(np.sum(fn_sub) / np.sum(y_true[tr][sub] == 1)) - 0.20) <= 0.02

    _, fp_cap, _ = val_mod.inject_rg_noise(
        X_train=X[tr],
        y_true_train=y_true[tr],
        active_span_days=span[tr],
        eta_fp=0.50,
        eta_fn=0.00,
        seed=42,
        total_turnover_log1p=turn[tr],
        total_hold_signed_log=hold[tr],
    )
    assert int(np.sum(fp_cap)) == int(0.5 * int(np.sum(y_true[tr] == 0)))


def test_arm5c_two_sided_prior_guardrail() -> None:
    """Verify Arm 5c prevents both minority collapse and prior explosion without altering Arm 5b."""
    rng = np.random.default_rng(2026)
    n = 2000
    X = rng.normal(0.0, 1.0, size=(n, 6))
    # Extreme imbalance (2% positives = 40) with weak signal so confident joint inflates pi_star_1
    logits = 0.25 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    y_noisy = np.zeros(n, dtype=np.int32)
    y_noisy[np.argsort(logits)[-40:]] = 1
    pi_obs = float(np.mean(y_noisy == 1))

    psx_raw, inner_splits = compute_inner_oof_probs(
        backbone="lightgbm", X_train=X, y_noisy=y_noisy, outer_fold=0, seed=42, overrides=FAST_LGB
    )
    psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, y_noisy, inner_splits)

    w_5c, d_5c = compute_class_balanced_reweights(
        y_noisy, psx_cal, rho_min=RHO_MIN_DEFAULT, rho_max=RHO_MAX_DEFAULT
    )
    assert np.all(np.isfinite(w_5c)) and np.all(w_5c > 0.0)
    assert abs(float(np.mean(w_5c)) - 1.0) < 1e-6
    pos_share = float(np.sum(w_5c[y_noisy == 1]) / np.sum(w_5c))
    assert 0.25 * pi_obs - 1e-6 <= pos_share <= 1.0 * pi_obs + 1e-6, (
        f"Arm 5c pos_share={pos_share} outside [{0.25*pi_obs}, {pi_obs}]"
    )

    # Backward compatibility: Arm 5b with default rho_max=None matches explicit rho_max=None bit-for-bit
    w_5b_a, _ = compute_class_balanced_reweights(y_noisy, psx_cal, rho_min=RHO_MIN_DEFAULT)
    w_5b_b, _ = compute_class_balanced_reweights(y_noisy, psx_cal, rho_min=RHO_MIN_DEFAULT, rho_max=None)
    assert np.array_equal(w_5b_a, w_5b_b)


def test_contour2_prospective_and_bootstrap_invariants() -> None:
    """Verify fold-local burn thresholds (zero cross-fold leakage), non-negative Lift@5%, and valid bootstrap CIs."""
    rng = np.random.default_rng(7)
    n = 1000
    folds = np.arange(n) % 5
    fnl = rng.normal(100.0, 50.0, size=n)

    b5_orig, b1_orig = val_mod.compute_fold_burn_targets(fnl, folds)
    # Perturb fold 0 massively -> folds 1..4 binary targets MUST remain bit-for-bit identical!
    fnl_pert = fnl.copy()
    fnl_pert[folds == 0] = 1e9
    b5_pert, b1_pert = val_mod.compute_fold_burn_targets(fnl_pert, folds)
    assert np.array_equal(b5_orig[folds != 0], b5_pert[folds != 0])
    assert np.array_equal(b1_orig[folds != 0], b1_pert[folds != 0])

    p_arm = np.clip(rng.beta(2, 10, size=n) + 0.2 * b5_orig, 0.0, 1.0)
    p_ref = np.clip(rng.beta(2, 10, size=n) + 0.1 * b5_orig, 0.0, 1.0)
    lift5 = val_mod.compute_lift_at_q(b5_orig, p_arm, q=0.05)
    assert lift5 >= 0.0 and math.isfinite(lift5)

    boot = val_mod.paired_stratified_bootstrap(b5_orig, p_arm, p_ref, n_boot=200, seed=42)
    for key in ("delta_pr_auc", "delta_ece_q"):
        d = boot[key]
        assert d["ci_low"] <= d["delta"] <= d["ci_high"]
        assert 0.0 <= d["p_val"] <= 1.0


def _assert_no_nan_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_recursive(v, f"{path}[{i}]")


def test_contour3_stats_and_report_contract() -> None:
    """Verify Cliff's delta bounds, phase3_contours.json completeness/finiteness, and report <= 200 lines."""
    # Unit check on Cliff's delta bounds
    d_pos = val_mod.cliffs_delta_and_mwu(np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0]))
    d_neg = val_mod.cliffs_delta_and_mwu(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]))
    assert d_pos["cliffs_delta"] == 1.0
    assert d_neg["cliffs_delta"] == -1.0

    assert CONTOURS_JSON.exists(), f"Missing {CONTOURS_JSON}"

    payload = json.loads(CONTOURS_JSON.read_text(encoding="utf-8"))
    for key in ("contour1", "contour2", "contour3"):
        assert key in payload, f"Missing {key} in {CONTOURS_JSON}"
    _assert_no_nan_recursive(payload)

    # Check all Cliff's delta values in Contour 3 are strictly in [-1, 1]
    for bb in ("lightgbm", "catboost"):
        for scope in ("all_530_closers", "r3_176_clean_pg"):
            for fstat in payload["contour3"]["livemonth_doa"][bb][scope]["features"].values():
                assert -1.0 <= fstat["cliffs_delta"] <= 1.0
        for scope in ("all_rg_cases", "acute_active_span_le30d", "acute_pre_cut_tenure_le30d", "control_latent_fn"):
            for fstat in payload["contour3"]["cohort3a_full"][bb][scope]["features"].values():
                assert -1.0 <= fstat["cliffs_delta"] <= 1.0

    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 200, f"Phase 3 report exceeded 200 lines ({len(lines)})"
        for hdr in (
            "# Phase 3: 3-Contour Leakage-Free Validation Audit",
            "## 1. Execution, Runtime & `pytest` Summary",
            "## 2. Table 1 — Contour 1A (`Native Clean Core`, `N=3,123`) & 1B (`Imbalanced 5%`, `3 seeds`) Noise Recovery",
            "## 3. Table 2 — Contour 2A & 2B Downstream Real-World Harm Validation",
            "## 4. Table 3 — Contour 2C Real-Data Imbalance Sweep (`Cohort 3A`: `10% -> 5% -> 2%`, 3 seeds)",
            "## 5. Table 4 — Contour 3 Stratified Behavioral & Prospective-Harm Audit (`arm5a` Majority Flags)",
            "## 6. Key Conclusions & Phase 4 (TreeSHAP Audit) Readiness Notes",
        ):
            assert hdr in text, f"Missing required header: {hdr}"
        assert "Traceback (most recent call last):" not in text
        assert "Exception:" not in text
        for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
            assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into Phase 3 report!"
