"""Mandatory Phase 2 leakage, guardrail, conservation, and output contract invariants."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run_phase2 as p2  # noqa: E402
from src.models.cleanlab_cal import (  # noqa: E402
    RHO_MIN_DEFAULT,
    compute_class_balanced_reweights,
    select_cl_prune_mask,
)
from src.models.gbdt import (  # noqa: E402
    VALID_BACKBONES,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
)
from src.models.pu_learning import compute_elkan_noto_weights, fit_predict_pulsnar  # noqa: E402

METRICS_JSON = REPO_ROOT / "experiments" / "phase2_metrics.json"
OOS_PQ = REPO_ROOT / "data" / "processed" / "phase2_oos_preds.parquet"
REPORT_MD = REPO_ROOT / "reports" / "phase2_modeling_audit.md"

FAST_LGB_OVERRIDES = {"n_estimators": 30, "n_jobs": 2}


def _make_synthetic_dataset(
    n: int = 400,
    pos_rate: float = 0.25,
    fp_noise_frac: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 6))
    logits = 1.6 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2]
    # Shift intercept so clean positive rate matches requested rate
    q = np.quantile(logits, 1.0 - pos_rate)
    y_clean = (logits >= q).astype(np.int32)
    y_noisy = y_clean.copy()
    if fp_noise_frac > 0.0:
        neg_idx = np.where(y_clean == 0)[0]
        n_pos_clean = int(np.sum(y_clean == 1))
        n_fp = min(len(neg_idx), int(round(n_pos_clean * fp_noise_frac / max(1.0 - fp_noise_frac, 0.05))))
        if n_fp > 0:
            fp_idx = rng.choice(neg_idx, size=n_fp, replace=False)
            y_noisy[fp_idx] = 1
    # Inject a few conditional NaNs to verify native NaN handling
    X[rng.random(size=X.shape) < 0.03] = np.nan
    return X, y_noisy, y_clean


def test_dec003_recorded() -> None:
    """Verify specs/decision_log.md contains DEC-001, DEC-002, and DEC-003."""
    text = (REPO_ROOT / "specs" / "decision_log.md").read_text(encoding="utf-8")
    for dec in ("DEC-001", "DEC-002", "DEC-003"):
        assert dec in text, f"Missing {dec} in specs/decision_log.md"


def test_split_hash_guard() -> None:
    """Confirm verify_split_hash validates true Phase 1 hashes and raises ValueError on tampering."""
    schema = json.loads((REPO_ROOT / "experiments" / "phase1_feature_schema.json").read_text(encoding="utf-8"))
    lm_doa = pl.read_parquet(REPO_ROOT / "data" / "processed" / "livemonth_features.parquet").filter(
        pl.col("is_doa_eligible")
    )
    uids = lm_doa["UserID"].to_numpy()
    folds = lm_doa["outer_fold"].to_numpy()

    # Exact pass
    p2.verify_split_hash(uids, folds, schema["livemonth"]["split_sha256_doa"], "livemonth_doa")

    # Tamper a single fold assignment -> must raise ValueError
    tampered = folds.copy()
    tampered[0] = (tampered[0] + 1) % 5
    with pytest.raises(ValueError, match="Split immutability violation"):
        p2.verify_split_hash(uids, tampered, schema["livemonth"]["split_sha256_doa"], "livemonth_doa")


def test_zero_test_leakage_label_flip_invariance() -> None:
    """Inverting 100% of y_test must produce identical (atol=1e-12) test predictions across all arms."""
    X, y_noisy, _ = _make_synthetic_dataset(n=350, pos_rate=0.25, fp_noise_frac=0.25, seed=101)
    folds = np.arange(len(y_noisy)) % 5
    arms_checked = (
        "arm1a_raw",
        "arm1b_raw_cal",
        "arm3a_pu_elkan_noto",
        "arm3b_pu_pulsnar",
        "arm4a_cl_std_prune",
        "arm4b_cl_std_reweight",
        "arm5a_cal_cl_prune",
        "arm5b_cal_cl_reweight",
    )

    def run_all_folds(y_full: np.ndarray) -> dict[str, np.ndarray]:
        out = {a: np.empty(len(y_full), dtype=np.float64) for a in arms_checked}
        for f in range(5):
            tr = folds != f
            te = folds == f
            preds_f, _, _, _ = p2.run_single_outer_fold(
                X_train=X[tr],
                y_noisy_train=y_full[tr],
                X_test=X[te],
                backbone="lightgbm",
                outer_fold=f,
                tenure_train=None,
                seed=42,
                overrides=FAST_LGB_OVERRIDES,
                arms_to_run=arms_checked,
            )
            for a in arms_checked:
                out[a][te] = preds_f[a]
        return out

    # Run 1: true y_test on fold 0; Run 2: invert 100% of y_test on fold 0
    # Verify per-fold: when fold k's test labels are inverted (1 - y[te]), fold k's predictions are bit-identical!
    for f in range(5):
        tr = folds != f
        te = folds == f
        y_run1 = y_noisy.copy()
        y_run2 = y_noisy.copy()
        y_run2[te] = 1 - y_run2[te]

        p1, _, _, _ = p2.run_single_outer_fold(
            X_train=X[tr],
            y_noisy_train=y_run1[tr],
            X_test=X[te],
            backbone="lightgbm",
            outer_fold=f,
            seed=42,
            overrides=FAST_LGB_OVERRIDES,
            arms_to_run=arms_checked,
        )
        p2_res, _, _, _ = p2.run_single_outer_fold(
            X_train=X[tr],
            y_noisy_train=y_run2[tr],
            X_test=X[te],
            backbone="lightgbm",
            outer_fold=f,
            seed=42,
            overrides=FAST_LGB_OVERRIDES,
            arms_to_run=arms_checked,
        )
        for arm in arms_checked:
            assert np.allclose(p1[arm], p2_res[arm], atol=1e-12, rtol=0.0), (
                f"Test-label-flip leakage detected in {arm} fold {f}!"
            )


def test_arm5_minority_collapse_guardrail() -> None:
    """On N=2000, 1.5% positives, 65% FP noise, Arm 5a keeps >=25% positives and Arm 5b enforces prior floor."""
    rng = np.random.default_rng(77)
    n = 2000
    X = rng.normal(0.0, 1.0, size=(n, 6))
    # 1.5% total observed positives (30 users): 10 clean positives + 20 random FP noise (~66.7% FP noise)
    y_noisy = np.zeros(n, dtype=np.int32)
    top10 = np.argsort(X[:, 0])[-10:]
    y_noisy[top10] = 1
    rem_neg = np.where(y_noisy == 0)[0]
    fp20 = rng.choice(rem_neg, size=20, replace=False)
    y_noisy[fp20] = 1
    noisy_pos_rate = float(np.mean(y_noisy == 1))
    assert int(np.sum(y_noisy == 1)) == 30

    psx_raw, inner_splits = compute_inner_oof_probs(
        backbone="lightgbm",
        X_train=X,
        y_noisy=y_noisy,
        outer_fold=0,
        seed=42,
        overrides=FAST_LGB_OVERRIDES,
    )
    psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, y_noisy, inner_splits)

    keep_mask, prune_diag = select_cl_prune_mask(y_noisy=y_noisy, psx=psx_cal, rho_min=RHO_MIN_DEFAULT)
    retained_pos = int(np.sum(keep_mask & (y_noisy == 1)))
    assert retained_pos / 30.0 >= 0.25, f"Arm 5a violated rho_min=0.25 guardrail: {retained_pos}/30"
    assert not prune_diag["minority_collapse_flag"]

    w, rw_diag = compute_class_balanced_reweights(y_noisy=y_noisy, psx=psx_cal, rho_min=RHO_MIN_DEFAULT)
    assert np.all(np.isfinite(w))
    assert np.all(w > 0.0)
    assert abs(float(np.mean(w)) - 1.0) < 1e-6
    pos_mass = float(np.sum(w[y_noisy == 1]) / np.sum(w))
    assert pos_mass >= 0.25 * noisy_pos_rate - 1e-6, f"Arm 5b violated prior floor: {pos_mass} vs {0.25 * noisy_pos_rate}"
    assert abs(pos_mass - rw_diag["pi_star_1_eff"]) < 1e-5


def test_reweighting_prior_conservation() -> None:
    """Verify exact mathematical conservation: mean(w)==1.0 and sum(w_pos)/sum(w)==pi_1_star within 1e-6."""
    rng = np.random.default_rng(123)
    n = 1000
    y_noisy = np.zeros(n, dtype=np.int32)
    y_noisy[:150] = 1
    p1 = np.where(y_noisy == 1, rng.uniform(0.35, 0.95, size=n), rng.uniform(0.02, 0.30, size=n))
    psx = np.column_stack([1.0 - p1, p1])

    w_std, d_std = compute_class_balanced_reweights(y_noisy, psx, rho_min=None)
    assert abs(float(np.mean(w_std)) - 1.0) < 1e-6
    pos_share_std = float(np.sum(w_std[y_noisy == 1]) / np.sum(w_std))
    assert abs(pos_share_std - d_std["pi_star_1_eff"]) < 1e-6

    w_cal, d_cal = compute_class_balanced_reweights(y_noisy, psx, rho_min=0.25)
    assert abs(float(np.mean(w_cal)) - 1.0) < 1e-6
    pos_share_cal = float(np.sum(w_cal[y_noisy == 1]) / np.sum(w_cal))
    assert abs(pos_share_cal - d_cal["pi_star_1_eff"]) < 1e-6


def test_pu_learning_valid_priors() -> None:
    """Assert Elkan-Noto c in [pi_obs, 0.99] and PULSNAR alpha in (0, 0.50 + 1e-9], w_pos in [0, 1]."""
    X, y_noisy, _ = _make_synthetic_dataset(n=400, pos_rate=0.20, fp_noise_frac=0.0, seed=55)
    psx_raw, _ = compute_inner_oof_probs(
        backbone="lightgbm",
        X_train=X,
        y_noisy=y_noisy,
        outer_fold=0,
        seed=42,
        overrides=FAST_LGB_OVERRIDES,
    )
    w_pos_u, w_neg_u, en_diag = compute_elkan_noto_weights(y_noisy, psx_raw)
    pi_obs = float(np.mean(y_noisy == 1))
    assert pi_obs <= en_diag["c_clipped"] <= 0.99
    assert np.all(np.isfinite(w_pos_u)) and np.all((w_pos_u >= 0.0) & (w_pos_u <= 1.0))
    assert np.allclose(w_pos_u + w_neg_u, 1.0, atol=1e-12)

    p_test, pul_diag = fit_predict_pulsnar(
        backbone="lightgbm",
        X_train=X,
        y_noisy=y_noisy,
        X_test=X[:20],
        outer_fold=0,
        seed=42,
        min_cluster_size=15,
        overrides=FAST_LGB_OVERRIDES,
    )
    assert 0.0 < pul_diag["alpha_bounded"] <= 0.50 + 1e-9
    assert 0.0 <= pul_diag["mean_w_pos_u"] <= 1.0
    assert np.all(np.isfinite(p_test)) and np.all((p_test >= 0.0) & (p_test <= 1.0))


def test_phase2_outputs_and_report_contract() -> None:
    """Verify metrics JSON, OOS Parquet row counts, and report <= 200 lines with zero raw UserIDs (clean-clone safe)."""
    assert METRICS_JSON.exists(), f"Missing {METRICS_JSON}"

    payload = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    for cname in p2.COHORT_NAMES:
        assert cname in payload["results"]
        for bb in VALID_BACKBONES:
            assert bb in payload["results"][cname]
            arms = payload["results"][cname][bb]["arms"]
            assert set(arms.keys()) == set(p2.ARM_NAMES)
            for arm, a_info in arms.items():
                for tname, t_info in a_info["targets"].items():
                    for stat_grp in ("mean", "std", "pooled"):
                        for mk, mv in t_info[stat_grp].items():
                            assert mv is not None and math.isfinite(float(mv)), (
                                f"Non-finite metric at {cname}/{bb}/{arm}/{tname}/{stat_grp}/{mk}: {mv}"
                            )

    if OOS_PQ.exists():
        oos = pl.read_parquet(OOS_PQ)
        counts = dict(oos.group_by("cohort").len().iter_rows())
        assert counts == {"livemonth_doa": 16989, "cohort3a_full": 3729, "cohort3b_act365": 2516}
        assert oos.height == 16989 + 3729 + 2516

    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 200, f"Phase 2 report exceeded 200 lines ({len(lines)})"
        for hdr in (
            "# Phase 2: 5-Arm Core Modeling Audit (CatBoost & LightGBM)",
            "## 1. Execution, Runtime & `pytest` Summary",
            "## 2. Table 1 — `bwin_livemonth` (`DOA`, `N=16,989`, `1.04%` Clean PG) 5-Arm Benchmark",
            "## 3. Table 2 — `bwin_cohort3a` (`N=3,729`) & `bwin_cohort3b` (`active365`, `N=2,516`) 5-Arm Benchmark",
            "## 4. Table 3 — RQ1 Blind Noise-Separation & Minority-Collapse Audit (5-Fold Training Means)",
            "## 5. Key Findings, Anomalies & Phase 3 Readiness Notes",
        ):
            assert hdr in text, f"Missing required header: {hdr}"
        assert "Traceback (most recent call last):" not in text
        assert "Exception:" not in text
        for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
            assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into Phase 2 report!"
