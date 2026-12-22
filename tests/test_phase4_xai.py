"""Mandatory Phase 4 invariants for TreeSHAP Stability Audit & Publication Figures (DEC-006)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import shap

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gbdt import make_backbone  # noqa: E402
from src.models.upgrades import make_lgbm_prior_gce_objective  # noqa: E402
from src.run_phase2 import load_and_verify_cohorts  # noqa: E402
from src.xai_audit import (  # noqa: E402
    ADDITIVITY_TOL,
    INTERV_BG_SIZE,
    compute_interventional_shap,
    compute_path_dependent_shap,
    sample_stratified_background,
)

XAI_JSON = REPO_ROOT / "experiments" / "phase4_xai_audit.json"
REPORT_MD = REPO_ROOT / "reports" / "phase4_xai_audit.md"
FIGURES_DIR = REPO_ROOT / "figures"

EXPECTED_FIGURE_STEMS: tuple[str, ...] = (
    "fig1_pareto_and_imbalance",
    "fig2_contour1_noise_recovery",
    "fig3_contour2_3_real_harm",
    "fig4_treeshap_group_shift",
    "fig5_treeshap_oracle_and_stability",
    "fig6_local_acute_explanations",
)


def test_dec006_recorded() -> None:
    """Assert DEC-001 through DEC-006 exist in specs/decision_log.md."""
    text = (REPO_ROOT / "specs" / "decision_log.md").read_text(encoding="utf-8")
    for dec in ("DEC-001", "DEC-002", "DEC-003", "DEC-004", "DEC-005", "DEC-006"):
        assert dec in text, f"Missing {dec} in specs/decision_log.md"


def test_shap_additivity_both_modes() -> None:
    """Verify exact SHAP additivity (<1e-3) for tree_path_dependent AND interventional across LGB, arm8 GCE, and CB."""
    rng = np.random.default_rng(42)
    n, d = 320, 8
    X = rng.normal(0.0, 1.0, size=(n, d))
    logits = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2] - 0.4 * X[:, 3]
    y = (logits >= np.quantile(logits, 0.70)).astype(np.int32)
    # Inject conditional NaNs to confirm native NaN handling with zero imputation
    X[rng.random(X.shape) < 0.04] = np.nan

    X_tr, y_tr = X[:260], y[:260]
    X_te = X[260:]
    X_bg = X_tr[:40]

    # 1. Standard LightGBM & CatBoost (plus exact numerical match vs shap C++ on tie-free fixture)
    for bb, ov in (("lightgbm", {"n_estimators": 25, "n_jobs": 2}), ("catboost", {"iterations": 25, "thread_count": 2})):
        model = make_backbone(backbone=bb, seed=42, overrides=ov)
        model.fit(X_tr, y_tr)

        phi_pd, ev_pd, err_pd = compute_path_dependent_shap(model, bb, X_te)
        phi_iv, ev_iv, err_iv = compute_interventional_shap(model, bb, X_bg, X_te)

        assert phi_pd.shape == X_te.shape
        assert phi_iv.shape == X_te.shape
        assert np.all(np.isfinite(phi_pd)) and np.all(np.isfinite(phi_iv))
        assert err_pd < ADDITIVITY_TOL, f"{bb} path_dependent err={err_pd:.3e}"
        assert err_iv < ADDITIVITY_TOL, f"{bb} interventional err={err_iv:.3e}"

        # Cross-check exact interventional equivalence against shap.TreeExplainer on clean tie-free fixture
        masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
        exp_ref = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional")
        sv_ref = exp_ref.shap_values(X_te, check_additivity=True)
        if isinstance(sv_ref, list):
            sv_ref = sv_ref[1]
        assert float(np.max(np.abs(phi_iv - sv_ref))) < 1e-4, f"{bb} interventional diverged from shap reference!"

    # 2. LightGBM custom-objective arm8_prior_gce Booster with init_score
    pi_1 = float(np.mean(y_tr == 1))
    init_margin = float(np.log(pi_1 / (1.0 - pi_1)))
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr.astype(np.float64),
        init_score=np.full(len(y_tr), init_margin, dtype=np.float64),
        free_raw_data=False,
    )
    booster = lgb.train(
        {
            "objective": make_lgbm_prior_gce_objective(pi_1=pi_1, q=0.5),
            "learning_rate": 0.03,
            "num_leaves": 15,
            "seed": 42,
            "n_jobs": 2,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=25,
    )
    phi_pd8, _, err_pd8 = compute_path_dependent_shap(booster, "lightgbm", X_te, init_margin=init_margin)
    phi_iv8, _, err_iv8 = compute_interventional_shap(booster, "lightgbm", X_bg, X_te, init_margin=init_margin)
    assert phi_pd8.shape == X_te.shape and phi_iv8.shape == X_te.shape
    assert err_pd8 < ADDITIVITY_TOL, f"arm8_prior_gce path_dependent err={err_pd8:.3e}"
    assert err_iv8 < ADDITIVITY_TOL, f"arm8_prior_gce interventional err={err_iv8:.3e}"


def test_interventional_background_zero_test_leakage() -> None:
    """Verify X_bg_k UserID set is strictly disjoint from X_test_k across all 5 folds on all cohorts."""
    cohorts, _ = load_and_verify_cohorts()
    for cname in ("livemonth_doa", "cohort3a_full", "cohort3b_act365"):
        c = cohorts[cname]
        X, y, folds, uids = c["X"], c["y_noisy"], c["outer_fold"], c["UserID"]
        for f in range(5):
            tr = folds != f
            te = folds == f
            X_bg, bg_uids = sample_stratified_background(
                X_train=X[tr],
                y_noisy_train=y[tr],
                uids_train=uids[tr],
                uids_test=uids[te],
                n_bg=INTERV_BG_SIZE,
                outer_fold=f,
                seed=42,
            )
            assert len(X_bg) == INTERV_BG_SIZE
            assert len(bg_uids) == INTERV_BG_SIZE
            overlap = set(bg_uids.tolist()).intersection(set(uids[te].tolist()))
            assert len(overlap) == 0, f"Leakage in {cname} fold {f}: {len(overlap)} overlapping UserIDs!"
            assert set(bg_uids.tolist()).issubset(set(uids[tr].tolist()))


def _assert_no_nan_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_recursive(v, f"{path}[{i}]")


def _check_ci_entry(d: dict[str, float], lo_bound: float, hi_bound: float, has_p: bool, ctx: str) -> None:
    est, lo, hi = d["est"], d["ci_low"], d["ci_high"]
    assert lo <= est + 1e-9 and est <= hi + 1e-9, f"Invalid CI ordering at {ctx}: {d}"
    assert lo_bound - 1e-6 <= lo and hi <= hi_bound + 1e-6, f"Out of range [{lo_bound},{hi_bound}] at {ctx}: {d}"
    if has_p:
        assert 0.0 <= d["p_val"] <= 1.0, f"Invalid p_val at {ctx}: {d['p_val']}"


def test_xai_json_normalization_and_bounds() -> None:
    """Verify zero NaNs, exact L1 normalization (1.0 +- 1e-5), correlation bounds [-1,1], and valid CIs."""
    assert XAI_JSON.exists(), f"Missing {XAI_JSON}"
    payload = json.loads(XAI_JSON.read_text(encoding="utf-8"))
    _assert_no_nan_recursive(payload)

    for bb in ("lightgbm", "catboost"):
        for mode in ("tree_path_dependent", "interventional"):
            assert payload["additivity_max_error_summary"][bb][mode] < ADDITIVITY_TOL

    for cname in ("livemonth_doa", "cohort3a_full", "cohort3b_act365"):
        cd = payload["cohorts"][cname]
        for bb in ("lightgbm", "catboost"):
            bd = cd["backbones"][bb]
            for mode in ("tree_path_dependent", "interventional"):
                est = bd[mode]
                for mname, gs in est["global_shares"].items():
                    f_sum = sum(gs["feature_shares"].values())
                    g_sum = sum(v["est"] for v in gs["group_shares"].values())
                    assert abs(f_sum - 1.0) <= 1e-4, f"Feature shares sum={f_sum} at {cname}/{bb}/{mode}/{mname}"
                    assert abs(g_sum - 1.0) <= 1e-4, f"Group shares sum={g_sum} at {cname}/{bb}/{mode}/{mname}"
                    assert abs(gs["sum_feature_shares"] - 1.0) <= 1e-5
                    assert abs(gs["sum_group_shares"] - 1.0) <= 1e-5
                    for gname, gci in gs["group_shares"].items():
                        _check_ci_entry(gci, 0.0, 1.0, False, f"{cname}/{bb}/{mode}/{mname}/{gname}")

                for mname, sh in est["shift_vs_arm1a"].items():
                    for k in ("spearman_rho", "kendall_tau", "cosine_sim"):
                        _check_ci_entry(sh[k], -1.0, 1.0, False, f"shift/{cname}/{bb}/{mode}/{mname}/{k}")
                    _check_ci_entry(sh["top5_jaccard"], 0.0, 1.0, False, f"shift/{cname}/{bb}/{mode}/{mname}/j5")

                for mname, oa in est["oracle_alignment"].items():
                    for k in ("spearman_rho", "kendall_tau", "cosine_sim"):
                        _check_ci_entry(
                            oa["similarity_to_oracle"][k], -1.0, 1.0, False, f"orc/{cname}/{bb}/{mode}/{mname}/{k}"
                        )
                    _check_ci_entry(oa["group_l1_dist_to_oracle"], 0.0, 1.0, False, f"orc_l1/{cname}/{bb}/{mode}/{mname}")
                    if "delta_vs_arm1a" in oa:
                        for k in ("spearman_rho", "kendall_tau", "cosine_sim"):
                            _check_ci_entry(
                                oa["delta_vs_arm1a"][k], -2.0, 2.0, True, f"dorc/{cname}/{bb}/{mode}/{mname}/{k}"
                            )
                        _check_ci_entry(
                            oa["delta_group_l1_vs_arm1a"], -1.0, 1.0, True, f"dl1/{cname}/{bb}/{mode}/{mname}"
                        )

                for mname, dg in est["group_share_deltas_vs_arm1a"].items():
                    for gname, gci in dg.items():
                        _check_ci_entry(gci, -1.0, 1.0, True, f"dg/{cname}/{bb}/{mode}/{mname}/{gname}")

                for mname, fs in est["cross_fold_stability"].items():
                    assert fs["n_pairs"] == 10
                    for k in ("spearman_rho_mean", "kendall_tau_mean", "cosine_sim_mean"):
                        assert -1.0 <= fs[k] <= 1.0


def test_publication_figures_and_report_contract() -> None:
    """Assert all 6 PDF + 6 PNG figures exist (>10 KB each) and report <= 200 lines with zero tracebacks/UserIDs."""
    for stem in EXPECTED_FIGURE_STEMS:
        pdf_p = FIGURES_DIR / f"{stem}.pdf"
        png_p = FIGURES_DIR / f"{stem}.png"
        assert pdf_p.exists(), f"Missing figure PDF: {pdf_p}"
        assert png_p.exists(), f"Missing figure PNG: {png_p}"
        assert pdf_p.stat().st_size > 10_240, f"{pdf_p.name} too small ({pdf_p.stat().st_size} B <= 10 KB)"
        assert png_p.stat().st_size > 10_240, f"{png_p.name} too small ({png_p.stat().st_size} B <= 10 KB)"

    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 200, f"Phase 4 report exceeded 200 lines ({len(lines)})"
        for hdr in (
            "# Phase 4: TreeSHAP Attribution Shift, Stability Audit & Publication Figures",
            "## 1. Execution, Runtime, `pytest` & Additivity Proof",
            "## 2. Table 1 — RQ3 Semantic Group Attribution Shares (`path_dependent` vs `interventional` vs `GPI`)",
            "## 3. Table 2 — Attribution Shift vs `arm1a`, Clean-Oracle Alignment Gain & Cross-Fold Stability",
            "## 4. Table 3 — Top-8 Feature Attribution Shifts (`arm1a` -> `arm6` vs `oracle`) & Local Acute Audit",
            "## 5. Figure Inventory (`figures/fig1..fig6`)",
            "## 6. RQ3 Verdict & Phase 5 (Manuscript & Release) Readiness Notes",
        ):
            assert hdr in text, f"Missing required header: {hdr}"
        assert "Traceback (most recent call last):" not in text
        assert "Exception:" not in text
        for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
            assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into Phase 4 report!"
