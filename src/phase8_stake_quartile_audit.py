"""Phase 8A: Stake/Turnover-Quartile Ethical Audit (C25/C34) & ESWA Crossref Additions (DEC-011).

Strictly adheres to DEC-011, specs/phase_briefs/phase8A.md, and GEMINI.md:
1. Reconstructs the exact deterministic 5-fold training-fold pruning masks (seed=42,
   identical to src/phase6a_part1.py Block B) for Arm 6, Arm 5a (LGB/CB), and Arm 4a (LGB/CB)
   on LiveMonth DOA (N=16,989) and Cohort 3A (N=3,729), verifying exact parity with
   experiments/phase6a_hardening.json Table 2 fold-mean prune rates.
2. Stratifies prune rates (fold-mean, >=2/4, strict >=3/4) across exact quartiles (Q1..Q4):
   - LiveMonth R3 (n=176) by m1_total_stake_log1p (+ median Months 2-24 future_net_loss,
     EUR/active-day, and Burn5 %).
   - LiveMonth R1+R2 (n=354) using the EXACT SAME R3 EUR quartile cutoffs, computing
     within-quartile selectivity prune(R1+R2 | Q_k) / prune(R3 | Q_k), Fisher exact tests,
     direct-standardized selectivity, and Cochran-Mantel-Haenszel stratified tests.
   - Cohort 3A VERIFIED_PG (n=1,379) by pre-cutoff total_turnover_log1p (+ Repeat-RG % per quartile).
3. Verifies 3 target Expert Systems with Applications (ESWA) DOIs directly via Crossref
   REST API (HTTP 200 mandatory; zero fabricated fields) and writes verified BibTeX entries
   to manuscript/eswa_additions.bib (staged for Phase 8B merge so all 60 existing tests stay green).

Outputs:
  - experiments/phase8a_quartile_audit.json (strictly zero NaN/Inf)
  - manuscript/eswa_additions.bib
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, fisher_exact, mannwhitneyu, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fetch_verified_bib import (  # noqa: E402
    fetch_crossref_doi,
    format_bibtex_entry,
)
from src.models.cleanlab_cal import RHO_MIN_DEFAULT, select_cl_prune_mask  # noqa: E402
from src.models.gbdt import (  # noqa: E402
    VALID_BACKBONES,
    compute_inner_oof_probs,
    cross_fit_oof_calibrator,
)
from src.models.upgrades import (  # noqa: E402
    compute_shallow_probe_oof_cal,
    select_onesided_fp_prune_mask,
)
from src.phase6a_part1 import assert_no_nan_or_inf  # noqa: E402
from src.run_phase2 import (  # noqa: E402
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SCHEMA_PATH,
    load_and_verify_cohorts,
)
from src.validation import compute_fold_burn_targets  # noqa: E402

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
)

SEED = 42
EXP_DIR = REPO_ROOT / "experiments"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
DEFAULT_OUT_JSON = EXP_DIR / "phase8a_quartile_audit.json"
DEFAULT_ESWA_BIB = MANUSCRIPT_DIR / "eswa_additions.bib"
PHASE6A_JSON = EXP_DIR / "phase6a_hardening.json"

QUARTILE_LABELS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
ARM_KEYS_ORDERED: tuple[str, ...] = (
    "arm6_am_cal_cl",
    "arm5a_lightgbm",
    "arm5a_catboost",
    "arm4a_lightgbm",
    "arm4a_catboost",
)

ESWA_CANDIDATE_DOIS: list[dict[str, Any]] = [
    {
        "doi": "10.1016/j.eswa.2025.128920",
        "intended": "Nikpour et al., imbalanced classification data-level review in ESWA",
        "expected_surnames": ["nikpour"],
        "expected_journal": "Expert Systems with Applications",
    },
    {
        "doi": "10.1016/j.eswa.2024.124710",
        "intended": "Abusitta, Li, & Fung (2024), XAI survey in ESWA",
        "expected_surnames": ["abusitta", "fung"],
        "expected_journal": "Expert Systems with Applications",
    },
    {
        "doi": "10.1016/j.eswa.2017.09.057",
        "intended": "Abellan et al., rough class noise estimator in ESWA",
        "expected_surnames": ["abellan"],
        "expected_journal": "Expert Systems with Applications",
    },
]


# ---------------------------------------------------------------------------
# Statistical Helpers (Finite-Guarded, Zero NaN/Inf)
# ---------------------------------------------------------------------------


def _safe_ratio(num: float, den: float, digits: int = 4) -> float | None:
    """Return num / den rounded to digits when den > 0, else None (never Inf/NaN)."""
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 1e-12:
        return None
    val = float(num / den)
    return round(val, digits) if math.isfinite(val) else None


def _fmt_pval(p: float) -> float:
    """Format finite probability in [0, 1] with compact scientific precision."""
    if not math.isfinite(p):
        return 1.0
    p_clamped = min(max(float(p), 0.0), 1.0)
    return float(f"{p_clamped:.6g}")


def cochran_armitage_trend(
    x_counts: np.ndarray,
    n_counts: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Two-sided Cochran-Armitage trend test across ordered groups Q1..Q4.

    Formula:
        T = sum_k x_k (t_k - t_bar)
        Var_0(T) = p_hat (1 - p_hat) sum_k n_k (t_k - t_bar)^2
        Z = T / sqrt(Var_0(T)), chi2_trend = Z^2 ~ chi2(df=1)
    """
    x = np.asarray(x_counts, dtype=np.float64)
    n = np.asarray(n_counts, dtype=np.float64)
    if scores is None:
        t = np.arange(1, len(x) + 1, dtype=np.float64)
    else:
        t = np.asarray(scores, dtype=np.float64)

    n_tot = float(np.sum(n))
    x_tot = float(np.sum(x))
    if n_tot <= 0.0:
        return {"z_stat": 0.0, "chi2_trend": 0.0, "p_val": 1.0, "df": 1}

    p_hat = x_tot / n_tot
    t_bar = float(np.sum(n * t) / n_tot)
    t_centered = t - t_bar
    num = float(np.sum(x * t_centered))
    var_t = p_hat * (1.0 - p_hat) * float(np.sum(n * (t_centered ** 2)))

    if var_t <= 1e-15:
        return {"z_stat": 0.0, "chi2_trend": 0.0, "p_val": 1.0, "df": 1}

    z_stat = num / math.sqrt(var_t)
    chi2_stat = z_stat * z_stat
    p_val = float(chi2.sf(chi2_stat, df=1))
    return {
        "z_stat": round(float(z_stat), 4),
        "chi2_trend": round(float(chi2_stat), 4),
        "p_val": _fmt_pval(p_val),
        "df": 1,
    }


def cochran_mantel_haenszel(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    c_arr: np.ndarray,
    d_arr: np.ndarray,
) -> dict[str, Any]:
    """Cochran-Mantel-Haenszel stratified test across K 2x2 strata (R1+R2 vs R3 | Q_k).

    Each stratum k has 2x2 table:
        Group 1 (R1+R2): a_k pruned, b_k retained
        Group 2 (R3):    c_k pruned, d_k retained
    """
    a = np.asarray(a_arr, dtype=np.float64)
    b = np.asarray(b_arr, dtype=np.float64)
    c = np.asarray(c_arr, dtype=np.float64)
    d = np.asarray(d_arr, dtype=np.float64)
    n = a + b + c + d

    sum_diff = 0.0
    sum_var = 0.0
    or_num = 0.0
    or_den = 0.0
    for ak, bk, ck, dk, nk in zip(a, b, c, d, n):
        if nk <= 1.0:
            continue
        m1 = ak + bk
        m2 = ck + dk
        t1 = ak + ck
        t2 = bk + dk
        ek = (m1 * t1) / nk
        vk = (m1 * m2 * t1 * t2) / ((nk ** 2) * (nk - 1.0))
        sum_diff += ak - ek
        sum_var += vk
        or_num += (ak * dk) / nk
        or_den += (bk * ck) / nk

    if sum_var <= 1e-15:
        chi2_cmh = 0.0
        p_cmh = 1.0
    else:
        chi2_cmh = (sum_diff ** 2) / sum_var
        p_cmh = float(chi2.sf(chi2_cmh, df=1))

    return {
        "common_odds_ratio": _safe_ratio(or_num, or_den, digits=4),
        "chi2_cmh": round(float(chi2_cmh), 4),
        "p_val": _fmt_pval(p_cmh),
        "df": 1,
    }


def spearman_safe(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Finite-guarded Spearman rank correlation."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(xv) < 3 or float(np.std(xv)) <= 1e-15 or float(np.std(yv)) <= 1e-15:
        return {"rho": 0.0, "p_val": 1.0}
    res = spearmanr(xv, yv)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(rho) and math.isfinite(pval)):
        return {"rho": 0.0, "p_val": 1.0}
    return {"rho": round(rho, 4), "p_val": _fmt_pval(pval)}


def assign_quartile_bins(values: np.ndarray, cutoffs: tuple[float, float, float]) -> np.ndarray:
    """Assign each observation to Q1..Q4 (0..3) using exact cutoffs (q25, q50, q75)."""
    v = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = cutoffs
    bins = np.empty(len(v), dtype=np.int32)
    bins[v <= q25] = 0
    bins[(v > q25) & (v <= q50)] = 1
    bins[(v > q50) & (v <= q75)] = 2
    bins[v > q75] = 3
    return bins


def summarize_arm_across_quartiles(
    metric_log1p: np.ndarray,
    q_bins: np.ndarray,
    prune_counts: np.ndarray,
) -> dict[str, Any]:
    """Compute per-quartile and trend statistics for one arm's 0..4 fold prune counts."""
    n_tot = len(prune_counts)
    frac = prune_counts.astype(np.float64) / 4.0
    ge2 = (prune_counts >= 2).astype(np.int32)
    ge3 = (prune_counts >= 3).astype(np.int32)

    q_list: list[dict[str, Any]] = []
    n_vec = np.zeros(4, dtype=np.int32)
    x2_vec = np.zeros(4, dtype=np.int32)
    x3_vec = np.zeros(4, dtype=np.int32)
    fm_rates = np.zeros(4, dtype=np.float64)
    g2_rates = np.zeros(4, dtype=np.float64)
    g3_rates = np.zeros(4, dtype=np.float64)

    for k, qlbl in enumerate(QUARTILE_LABELS):
        m = q_bins == k
        nk = int(np.sum(m))
        n_vec[k] = nk
        x2k = int(np.sum(ge2[m]))
        x3k = int(np.sum(ge3[m]))
        x2_vec[k] = x2k
        x3_vec[k] = x3k
        fmk = float(np.mean(frac[m])) if nk > 0 else 0.0
        g2k = float(x2k / nk) if nk > 0 else 0.0
        g3k = float(x3k / nk) if nk > 0 else 0.0
        fm_rates[k] = fmk
        g2_rates[k] = g2k
        g3_rates[k] = g3k
        q_list.append(
            {
                "quartile": qlbl,
                "n": nk,
                "fold_mean_prune_pct": round(100.0 * fmk, 2),
                "fold_mean_prune_rate": round(fmk, 6),
                "ge_2of4_n_pruned": x2k,
                "ge_2of4_prune_pct": round(100.0 * g2k, 2),
                "ge_3of4_n_pruned": x3k,
                "ge_3of4_prune_pct": round(100.0 * g3k, 2),
            }
        )

    assert int(np.sum(n_vec)) == n_tot
    ov_fm = float(np.mean(frac))
    ov_g2 = float(np.mean(ge2))
    ov_g3 = float(np.mean(ge3))

    return {
        "n_total": int(n_tot),
        "overall_fold_mean_prune_pct": round(100.0 * ov_fm, 2),
        "overall_fold_mean_prune_rate": round(ov_fm, 6),
        "overall_ge_2of4_n_pruned": int(np.sum(ge2)),
        "overall_ge_2of4_prune_pct": round(100.0 * ov_g2, 2),
        "overall_ge_3of4_n_pruned": int(np.sum(ge3)),
        "overall_ge_3of4_prune_pct": round(100.0 * ov_g3, 2),
        "quartiles": q_list,
        "q1_vs_q4": {
            "fold_mean": {
                "q1_over_q4_ratio": _safe_ratio(fm_rates[0], fm_rates[3], digits=4),
                "q1_minus_q4_pp": round(100.0 * float(fm_rates[0] - fm_rates[3]), 2),
            },
            "ge_2of4": {
                "q1_over_q4_ratio": _safe_ratio(g2_rates[0], g2_rates[3], digits=4),
                "q1_minus_q4_pp": round(100.0 * float(g2_rates[0] - g2_rates[3]), 2),
            },
            "ge_3of4": {
                "q1_over_q4_ratio": _safe_ratio(g3_rates[0], g3_rates[3], digits=4),
                "q1_minus_q4_pp": round(100.0 * float(g3_rates[0] - g3_rates[3]), 2),
            },
        },
        "spearman_continuous": spearman_safe(metric_log1p, frac),
        "spearman_quartile": spearman_safe(q_bins.astype(np.float64) + 1.0, frac),
        "cochran_armitage_ge_2of4": cochran_armitage_trend(x2_vec, n_vec),
        "cochran_armitage_ge_3of4": cochran_armitage_trend(x3_vec, n_vec),
    }


# ---------------------------------------------------------------------------
# 1. Exact Deterministic 5-Fold Pruning Mask Reconstruction & Parity Check
# ---------------------------------------------------------------------------


def reconstruct_phase8a_masks(
    cohorts: dict[str, dict[str, Any]],
    seed: int = SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Reconstruct exact 5-fold training-fold prune counts (0..4) identical to Phase 6A Block B."""
    t0 = time.perf_counter()
    prune_counts: dict[str, dict[str, np.ndarray]] = {}

    for cname in ("livemonth_doa", "cohort3a_full"):
        c = cohorts[cname]
        X, y_noisy, folds = c["X"], c["y_noisy"], c["outer_fold"]
        n = len(y_noisy)
        prune_counts[cname] = {}

        # Arm 6 (backbone-agnostic shallow monotonic probe + one-sided FP-only CL)
        arm6_cnt = np.zeros(n, dtype=np.int32)
        for f in range(5):
            tr = folds != f
            psx_p, _ = compute_shallow_probe_oof_cal(X[tr], y_noisy[tr], outer_fold=f, seed=seed)
            km6, _ = select_onesided_fp_prune_mask(y_noisy[tr], psx_p, rho_min=RHO_MIN_DEFAULT)
            tr_idx = np.where(tr)[0]
            arm6_cnt[tr_idx[~km6]] += 1
        prune_counts[cname]["arm6_am_cal_cl"] = arm6_cnt

        # Arms 4a & 5a (LightGBM and CatBoost)
        for bb in VALID_BACKBONES:
            arm4a_cnt = np.zeros(n, dtype=np.int32)
            arm5a_cnt = np.zeros(n, dtype=np.int32)
            for f in range(5):
                tr = folds != f
                tr_idx = np.where(tr)[0]
                psx_raw, inner_splits = compute_inner_oof_probs(
                    backbone=bb, X_train=X[tr], y_noisy=y_noisy[tr], outer_fold=f, seed=seed
                )
                psx_cal, _, _ = cross_fit_oof_calibrator(psx_raw, y_noisy[tr], inner_splits)
                km4a, _ = select_cl_prune_mask(y_noisy[tr], psx_raw, rho_min=None)
                km5a, _ = select_cl_prune_mask(y_noisy[tr], psx_cal, rho_min=RHO_MIN_DEFAULT)
                arm4a_cnt[tr_idx[~km4a]] += 1
                arm5a_cnt[tr_idx[~km5a]] += 1
            prune_counts[cname][f"arm4a_{bb}"] = arm4a_cnt
            prune_counts[cname][f"arm5a_{bb}"] = arm5a_cnt

        print(f"[Masks] Reconstructed 5-fold prune masks for {cname} (N={n}) in {time.perf_counter() - t0:.1f}s", flush=True)

    return prune_counts


def verify_phase6a_parity(
    cohorts: dict[str, dict[str, Any]],
    prune_counts: dict[str, dict[str, np.ndarray]],
    phase6a_path: Path = PHASE6A_JSON,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Assert reconstructed fold-mean prune rates match Phase 6A Block B within 0.01 pp."""
    p6 = json.loads(phase6a_path.read_text(encoding="utf-8"))
    b_lm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]
    b_c3 = p6["block_b"]["cohort3a_1985_rg"]["fold_mean_rate"]["arms"]

    lm_r3 = cohorts["livemonth_doa"]["y_clean_pg"] == 1
    lm_r12 = np.isin(cohorts["livemonth_doa"]["reason_ca"], [1, 2])
    c3_vpg = cohorts["cohort3a_full"]["sublabel"] == "VERIFIED_PG"

    checks: dict[str, Any] = {"livemonth_r3": {}, "livemonth_r12": {}, "cohort3a_verified_pg": {}}
    max_abs_diff = 0.0

    for arm in ARM_KEYS_ORDERED:
        act_r3 = float(np.mean(prune_counts["livemonth_doa"][arm][lm_r3] / 4.0))
        ref_r3 = float(b_lm[arm]["r3_prune_rate"])
        diff_r3 = abs(act_r3 - ref_r3)
        max_abs_diff = max(max_abs_diff, diff_r3)
        if diff_r3 > tol:
            raise ValueError(f"Parity mismatch LM R3 {arm}: actual={act_r3:.6f} vs ref={ref_r3:.6f}")
        checks["livemonth_r3"][arm] = {
            "actual_rate": round(act_r3, 6),
            "phase6a_ref_rate": round(ref_r3, 6),
            "abs_diff": round(diff_r3, 6),
        }

        act_r12 = float(np.mean(prune_counts["livemonth_doa"][arm][lm_r12] / 4.0))
        ref_r12 = float(b_lm[arm]["noise_prune_rate"])
        diff_r12 = abs(act_r12 - ref_r12)
        max_abs_diff = max(max_abs_diff, diff_r12)
        if diff_r12 > tol:
            raise ValueError(f"Parity mismatch LM R1+R2 {arm}: actual={act_r12:.6f} vs ref={ref_r12:.6f}")
        checks["livemonth_r12"][arm] = {
            "actual_rate": round(act_r12, 6),
            "phase6a_ref_rate": round(ref_r12, 6),
            "abs_diff": round(diff_r12, 6),
        }

        act_c3 = float(np.mean(prune_counts["cohort3a_full"][arm][c3_vpg] / 4.0))
        ref_c3 = float(b_c3[arm]["clean_prune_rate"])
        diff_c3 = abs(act_c3 - ref_c3)
        max_abs_diff = max(max_abs_diff, diff_c3)
        if diff_c3 > tol:
            raise ValueError(f"Parity mismatch C3A VERIFIED_PG {arm}: actual={act_c3:.6f} vs ref={ref_c3:.6f}")
        checks["cohort3a_verified_pg"][arm] = {
            "actual_rate": round(act_c3, 6),
            "phase6a_ref_rate": round(ref_c3, 6),
            "abs_diff": round(diff_c3, 6),
        }

    checks["max_abs_diff_rate"] = round(max_abs_diff, 6)
    checks["max_abs_diff_pp"] = round(100.0 * max_abs_diff, 4)
    print(f"[Parity] Verified exact match with Phase 6A Table 2 (max diff = {100.0 * max_abs_diff:.4f} pp)", flush=True)
    return checks


# ---------------------------------------------------------------------------
# 2. Stake / Turnover Quartile Audits
# ---------------------------------------------------------------------------


def run_livemonth_quartile_audit(
    lm_cohort: dict[str, Any],
    lm_prune_counts: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit LiveMonth R3 (n=176) and R1+R2 (n=354) across exact R3 Month-1 stake quartiles."""
    lm_df = lm_cohort["df"]
    stake_all = lm_df["m1_total_stake_log1p"].to_numpy().astype(np.float64)
    fnl_all = lm_df["future_net_loss"].to_numpy().astype(np.float64)
    fnl_day_all = lm_df["future_net_loss_per_day"].to_numpy().astype(np.float64)
    f_days_all = lm_df["future_active_days"].to_numpy().astype(np.float64)
    folds_all = lm_cohort["outer_fold"]
    reason_all = lm_cohort["reason_ca"]

    burn5_all, _ = compute_fold_burn_targets(fnl_all, folds_all)

    r3_mask = reason_all == 3
    r12_mask = np.isin(reason_all, [1, 2])
    r1_mask = reason_all == 1
    r2_mask = reason_all == 2
    assert int(np.sum(r3_mask)) == 176
    assert int(np.sum(r12_mask)) == 354

    stake_r3 = stake_all[r3_mask]
    stake_r12 = stake_all[r12_mask]
    q25, q50, q75 = (float(v) for v in np.quantile(stake_r3, [0.25, 0.50, 0.75]))
    cutoffs = (q25, q50, q75)

    q_bins_r3 = assign_quartile_bins(stake_r3, cutoffs)
    q_bins_r12 = assign_quartile_bins(stake_r12, cutoffs)
    assert [int(np.sum(q_bins_r3 == k)) for k in range(4)] == [44, 44, 44, 44]
    assert int(len(q_bins_r12)) == 354

    # Quartile EUR range definitions & R3 prospective harm profile
    r3_fnl = fnl_all[r3_mask]
    r3_fnl_day = fnl_day_all[r3_mask]
    r3_fdays = f_days_all[r3_mask]
    r3_burn5 = burn5_all[r3_mask]
    r12_reason = reason_all[r12_mask]

    quartile_defs: list[dict[str, Any]] = []
    r3_harm_by_q: list[dict[str, Any]] = []
    r12_composition_by_q: list[dict[str, Any]] = []
    for k, qlbl in enumerate(QUARTILE_LABELS):
        m3 = q_bins_r3 == k
        m12 = q_bins_r12 == k
        eur3 = np.expm1(stake_r3[m3])
        eur12 = np.expm1(stake_r12[m12])

        quartile_defs.append(
            {
                "quartile": qlbl,
                "r3_n": int(np.sum(m3)),
                "r3_min_eur": round(float(np.min(eur3)), 2),
                "r3_max_eur": round(float(np.max(eur3)), 2),
                "r3_median_eur": round(float(np.median(eur3)), 2),
                "r12_n": int(np.sum(m12)),
                "r12_min_eur": round(float(np.min(eur12)), 2),
                "r12_max_eur": round(float(np.max(eur12)), 2),
                "r12_median_eur": round(float(np.median(eur12)), 2),
            }
        )

        f3_k = r3_fnl[m3]
        d3_k = r3_fnl_day[m3]
        b5_hits = int(np.sum(r3_burn5[m3] == 1))
        r3_harm_by_q.append(
            {
                "quartile": qlbl,
                "n": int(np.sum(m3)),
                "median_future_net_loss_eur": round(float(np.median(f3_k)), 2),
                "iqr_future_net_loss_eur": [
                    round(float(np.quantile(f3_k, 0.25)), 2),
                    round(float(np.quantile(f3_k, 0.75)), 2),
                ],
                "mean_future_net_loss_eur": round(float(np.mean(f3_k)), 2),
                "median_future_net_loss_per_day_eur": round(float(np.median(d3_k)), 2),
                "iqr_future_net_loss_per_day_eur": [
                    round(float(np.quantile(d3_k, 0.25)), 2),
                    round(float(np.quantile(d3_k, 0.75)), 2),
                ],
                "median_future_active_days": round(float(np.median(r3_fdays[m3])), 1),
                "burn5_hits": b5_hits,
                "burn5_pct": round(100.0 * b5_hits / int(np.sum(m3)), 2),
            }
        )

        n_r1_k = int(np.sum(r12_reason[m12] == 1))
        n_r2_k = int(np.sum(r12_reason[m12] == 2))
        r12_composition_by_q.append(
            {
                "quartile": qlbl,
                "n_r12": int(np.sum(m12)),
                "share_of_r12_pct": round(100.0 * int(np.sum(m12)) / 354.0, 2),
                "n_r1_unsat": n_r1_k,
                "n_r2_not_int": n_r2_k,
            }
        )

    # Per-arm quartile breakdowns & within-quartile selectivity (R1+R2 vs R3)
    r3_arms: dict[str, Any] = {}
    r12_arms: dict[str, Any] = {}
    within_q_selectivity: dict[str, Any] = {}

    for arm in ARM_KEYS_ORDERED:
        cnt_r3 = lm_prune_counts[arm][r3_mask]
        cnt_r12 = lm_prune_counts[arm][r12_mask]
        r3_arms[arm] = summarize_arm_across_quartiles(stake_r3, q_bins_r3, cnt_r3)
        r12_arms[arm] = summarize_arm_across_quartiles(stake_r12, q_bins_r12, cnt_r12)

        per_q_sel: list[dict[str, Any]] = []
        a2, b2, c2, d2 = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        a3, b3, c3, d3 = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        r12_fm_vec = np.zeros(4)

        for k, qlbl in enumerate(QUARTILE_LABELS):
            m3 = q_bins_r3 == k
            m12 = q_bins_r12 == k
            f3 = cnt_r3[m3].astype(np.float64) / 4.0
            f12 = cnt_r12[m12].astype(np.float64) / 4.0
            r3_fm = float(np.mean(f3))
            r12_fm = float(np.mean(f12))
            r12_fm_vec[k] = r12_fm

            # MWU on per-user fold-prune fraction (0/4..4/4) inside quartile k
            if float(np.std(np.concatenate([f3, f12]))) <= 1e-15:
                mwu_p = 1.0
            else:
                mwu_p = float(mannwhitneyu(f12, f3, alternative="two-sided").pvalue)

            # Binary >=2/4 and >=3/4 within-quartile 2x2 tables
            g2_12 = cnt_r12[m12] >= 2
            g2_3 = cnt_r3[m3] >= 2
            a2[k], b2[k] = int(np.sum(g2_12)), int(np.sum(~g2_12))
            c2[k], d2[k] = int(np.sum(g2_3)), int(np.sum(~g2_3))
            p_f2 = float(fisher_exact([[int(a2[k]), int(b2[k])], [int(c2[k]), int(d2[k])]]).pvalue)

            g3_12 = cnt_r12[m12] >= 3
            g3_3 = cnt_r3[m3] >= 3
            a3[k], b3[k] = int(np.sum(g3_12)), int(np.sum(~g3_12))
            c3[k], d3[k] = int(np.sum(g3_3)), int(np.sum(~g3_3))
            p_f3 = float(fisher_exact([[int(a3[k]), int(b3[k])], [int(c3[k]), int(d3[k])]]).pvalue)

            r12_g2 = float(np.mean(g2_12))
            r3_g2 = float(np.mean(g2_3))
            r12_g3 = float(np.mean(g3_12))
            r3_g3 = float(np.mean(g3_3))

            per_q_sel.append(
                {
                    "quartile": qlbl,
                    "r12_n": int(np.sum(m12)),
                    "r3_n": int(np.sum(m3)),
                    "r12_fold_mean_pct": round(100.0 * r12_fm, 2),
                    "r3_fold_mean_pct": round(100.0 * r3_fm, 2),
                    "selectivity_fold_mean": _safe_ratio(r12_fm, r3_fm, digits=4),
                    "diff_pp_fold_mean": round(100.0 * (r12_fm - r3_fm), 2),
                    "mwu_p_fold_frac": _fmt_pval(mwu_p),
                    "r12_ge_2of4_pct": round(100.0 * r12_g2, 2),
                    "r3_ge_2of4_pct": round(100.0 * r3_g2, 2),
                    "selectivity_ge_2of4": _safe_ratio(r12_g2, r3_g2, digits=4),
                    "diff_pp_ge_2of4": round(100.0 * (r12_g2 - r3_g2), 2),
                    "fisher_p_ge_2of4": _fmt_pval(p_f2),
                    "r12_ge_3of4_pct": round(100.0 * r12_g3, 2),
                    "r3_ge_3of4_pct": round(100.0 * r3_g3, 2),
                    "selectivity_ge_3of4": _safe_ratio(r12_g3, r3_g3, digits=4),
                    "diff_pp_ge_3of4": round(100.0 * (r12_g3 - r3_g3), 2),
                    "fisher_p_ge_3of4": _fmt_pval(p_f3),
                }
            )

        raw_r12_fm = float(np.mean(cnt_r12 / 4.0))
        raw_r3_fm = float(np.mean(cnt_r3 / 4.0))
        direct_std_r12_fm = float(np.mean(r12_fm_vec))  # R3 weights = [0.25, 0.25, 0.25, 0.25]

        within_q_selectivity[arm] = {
            "per_quartile": per_q_sel,
            "raw_selectivity_fold_mean": _safe_ratio(raw_r12_fm, raw_r3_fm, digits=4),
            "direct_std_r12_fold_mean_pct": round(100.0 * direct_std_r12_fm, 2),
            "direct_std_selectivity_fold_mean": _safe_ratio(direct_std_r12_fm, raw_r3_fm, digits=4),
            "cmh_ge_2of4": cochran_mantel_haenszel(a2, b2, c2, d2),
            "cmh_ge_3of4": cochran_mantel_haenszel(a3, b3, c3, d3),
        }

    # Check whether R1+R2 itself has lower Month-1 stake than R3 (explaining residual raw 1.063x)
    mwu_stake = float(mannwhitneyu(stake_r3, stake_r12, alternative="two-sided").pvalue)
    a6_r3 = r3_arms["arm6_am_cal_cl"]
    a6_sel = within_q_selectivity["arm6_am_cal_cl"]
    print(
        f"[LiveMonth] Arm6 R3 Q1..Q4 FM={[q['fold_mean_prune_pct'] for q in a6_r3['quartiles']]} "
        f"(rho={a6_r3['spearman_continuous']['rho']}, CA>=2/4 p={a6_r3['cochran_armitage_ge_2of4']['p_val']}) | "
        f"raw_sel={a6_sel['raw_selectivity_fold_mean']} -> stake-std_sel={a6_sel['direct_std_selectivity_fold_mean']} "
        f"(CMH>=2/4 p={a6_sel['cmh_ge_2of4']['p_val']})",
        flush=True,
    )

    return {
        "feature_column": "m1_total_stake_log1p",
        "r3_n": 176,
        "r12_n": 354,
        "r1_n": int(np.sum(r1_mask)),
        "r2_n": int(np.sum(r2_mask)),
        "r3_cutoffs_log1p": {"q25": round(q25, 6), "q50": round(q50, 6), "q75": round(q75, 6)},
        "r3_cutoffs_eur": {
            "q25": round(float(np.expm1(q25)), 2),
            "q50": round(float(np.expm1(q50)), 2),
            "q75": round(float(np.expm1(q75)), 2),
        },
        "r3_vs_r12_m1_stake": {
            "r3_median_eur": round(float(np.median(np.expm1(stake_r3))), 2),
            "r12_median_eur": round(float(np.median(np.expm1(stake_r12))), 2),
            "mwu_p_two_sided": _fmt_pval(mwu_stake),
        },
        "quartile_definitions": quartile_defs,
        "r3_prospective_harm_by_quartile": r3_harm_by_q,
        "r3_stake_vs_harm_spearman": {
            "future_net_loss": spearman_safe(stake_r3, r3_fnl),
            "future_net_loss_per_day": spearman_safe(stake_r3, r3_fnl_day),
            "burn5_cochran_armitage": cochran_armitage_trend(
                np.array([q["burn5_hits"] for q in r3_harm_by_q]),
                np.array([q["n"] for q in r3_harm_by_q]),
            ),
        },
        "r12_composition_by_r3_quartile": r12_composition_by_q,
        "r3_arms": r3_arms,
        "r12_arms": r12_arms,
        "within_quartile_selectivity_r12_over_r3": within_q_selectivity,
    }


def run_cohort3a_quartile_audit(
    c3_cohort: dict[str, Any],
    c3_prune_counts: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit Cohort 3A VERIFIED_PG (n=1,379) across pre-cutoff total_turnover_log1p quartiles."""
    c3_df = c3_cohort["df"]
    vpg_mask = c3_cohort["sublabel"] == "VERIFIED_PG"
    assert int(np.sum(vpg_mask)) == 1379

    turn_vpg = c3_df["total_turnover_log1p"].to_numpy().astype(np.float64)[vpg_mask]
    rep_vpg = c3_cohort["y_repeat_rg"][vpg_mask].astype(np.int32)
    q25, q50, q75 = (float(v) for v in np.quantile(turn_vpg, [0.25, 0.50, 0.75]))
    cutoffs = (q25, q50, q75)

    q_bins = assign_quartile_bins(turn_vpg, cutoffs)
    q_counts = [int(np.sum(q_bins == k)) for k in range(4)]
    assert sum(q_counts) == 1379

    quartile_defs: list[dict[str, Any]] = []
    repeat_by_q: list[dict[str, Any]] = []
    rep_hits_vec = np.zeros(4, dtype=np.int32)
    n_vec = np.zeros(4, dtype=np.int32)
    for k, qlbl in enumerate(QUARTILE_LABELS):
        m = q_bins == k
        nk = int(np.sum(m))
        n_vec[k] = nk
        eur = np.expm1(turn_vpg[m])
        rh = int(np.sum(rep_vpg[m] == 1))
        rep_hits_vec[k] = rh
        quartile_defs.append(
            {
                "quartile": qlbl,
                "n": nk,
                "min_eur": round(float(np.min(eur)), 2),
                "max_eur": round(float(np.max(eur)), 2),
                "median_eur": round(float(np.median(eur)), 2),
            }
        )
        repeat_by_q.append(
            {
                "quartile": qlbl,
                "n": nk,
                "n_repeat_rg": rh,
                "repeat_rg_pct": round(100.0 * rh / nk, 2),
            }
        )

    arms_out: dict[str, Any] = {}
    for arm in ARM_KEYS_ORDERED:
        cnt_vpg = c3_prune_counts[arm][vpg_mask]
        arms_out[arm] = summarize_arm_across_quartiles(turn_vpg, q_bins, cnt_vpg)

    a6 = arms_out["arm6_am_cal_cl"]
    print(
        f"[Cohort 3A] Arm6 VERIFIED_PG Q1..Q4 FM={[q['fold_mean_prune_pct'] for q in a6['quartiles']]} "
        f"(rho={a6['spearman_continuous']['rho']}, CA>=2/4 p={a6['cochran_armitage_ge_2of4']['p_val']}) | "
        f"Repeat-RG Q1..Q4={[q['repeat_rg_pct'] for q in repeat_by_q]}",
        flush=True,
    )

    return {
        "feature_column": "total_turnover_log1p",
        "verified_pg_n": 1379,
        "cutoffs_log1p": {"q25": round(q25, 6), "q50": round(q50, 6), "q75": round(q75, 6)},
        "cutoffs_eur": {
            "q25": round(float(np.expm1(q25)), 2),
            "q50": round(float(np.expm1(q50)), 2),
            "q75": round(float(np.expm1(q75)), 2),
        },
        "quartile_definitions": quartile_defs,
        "repeat_rg_by_quartile": {
            "overall_n_repeat_rg": int(np.sum(rep_vpg)),
            "overall_repeat_rg_pct": round(100.0 * float(np.mean(rep_vpg)), 2),
            "quartiles": repeat_by_q,
            "cochran_armitage": cochran_armitage_trend(rep_hits_vec, n_vec),
        },
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# 3. Crossref HTTP-200 Verification of 3 ESWA Additions
# ---------------------------------------------------------------------------


def _ascii_slug(text: str) -> str:
    """Fold Unicode accents (NFKD) to lowercase ASCII alphanumeric string."""
    norm = unicodedata.normalize("NFKD", text)
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9\s-]", "", ascii_only)


def _surnames_match_nfkd(rec: dict[str, Any], expected_surnames: list[str]) -> bool:
    """Accent-insensitive surname verification (handles e.g. Abellán -> abellan)."""
    fam_ascii = " ".join(_ascii_slug(a.get("family", "")) for a in rec.get("exact_authors", []))
    return all(_ascii_slug(s) in fam_ascii for s in expected_surnames)


def _make_bib_key(first_author_family: str, year: int) -> str:
    """Create clean ASCII lowercase BibTeX key from first-author family name + year."""
    slug = re.sub(r"[^a-z]", "", _ascii_slug(first_author_family))
    return f"{slug}{year}"


def verify_and_write_eswa_bib(
    bib_out: Path = DEFAULT_ESWA_BIB,
) -> dict[str, Any]:
    """Query Crossref REST API for the 3 ESWA DOIs and write strictly HTTP-200 entries."""
    entries: list[dict[str, Any]] = []
    bib_blocks: list[str] = []

    for idx, spec in enumerate(ESWA_CANDIDATE_DOIS, start=1):
        doi = spec["doi"]
        status, rec, err = fetch_crossref_doi(doi)
        if status != 200 or rec is None:
            entries.append(
                {
                    "doi": doi,
                    "intended": spec["intended"],
                    "http_status": int(status),
                    "status": "SKIPPED_NON_200",
                    "error": err,
                }
            )
            print(f"[Crossref {idx}/3] SKIPPED {doi} (HTTP {status}: {err})", flush=True)
            continue

        matched_surnames = _surnames_match_nfkd(rec, spec["expected_surnames"])
        venue_ok = rec.get("venue", "").strip().lower() == spec["expected_journal"].strip().lower()
        non_empty_core = bool(
            rec.get("exact_title", "").strip()
            and len(rec.get("exact_authors", [])) >= 1
            and rec.get("year") is not None
            and venue_ok
        )

        if not (matched_surnames and non_empty_core):
            entries.append(
                {
                    "doi": doi,
                    "intended": spec["intended"],
                    "http_status": int(status),
                    "status": "SKIPPED_MISMATCH",
                    "error": f"surname_match={matched_surnames}, venue_ok={venue_ok}, venue={rec.get('venue')}",
                }
            )
            print(f"[Crossref {idx}/3] SKIPPED {doi} (validation mismatch)", flush=True)
            continue

        bib_key = _make_bib_key(rec["exact_authors"][0]["family"], int(rec["year"]))
        bib_entry = format_bibtex_entry(bib_key, rec)
        bib_blocks.append(bib_entry)

        entries.append(
            {
                "bib_key": bib_key,
                "doi": rec["doi"],
                "intended": spec["intended"],
                "http_status": int(status),
                "source_api": rec["source_api"],
                "status": "VERIFIED_INCLUDE",
                "exact_title": rec["exact_title"],
                "exact_authors": rec["exact_authors"],
                "authors_formatted": [f"{a['given']} {a['family']}".strip() for a in rec["exact_authors"]],
                "venue": rec["venue"],
                "volume": rec["volume"],
                "number": rec["number"],
                "pages": rec["pages"],
                "year": int(rec["year"]),
            }
        )
        print(
            f"[Crossref {idx}/3] HTTP 200 VERIFIED {bib_key} ({rec['year']}, vol {rec['volume']}, {rec['pages']})",
            flush=True,
        )
        time.sleep(0.25)

    bib_out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "% Phase 8A HTTP-200 Crossref-verified Expert Systems with Applications (ESWA) additions (DEC-011).\n"
        "% Staged here for Phase 8B merge into manuscript/references.bib (zero fabricated fields).\n\n"
    )
    bib_out.write_text(header + "\n\n".join(bib_blocks) + "\n", encoding="utf-8")

    return {
        "bib_file": str(bib_out.relative_to(REPO_ROOT)).replace("\\", "/"),
        "n_queried": len(ESWA_CANDIDATE_DOIS),
        "n_verified_http200": sum(1 for e in entries if e["status"] == "VERIFIED_INCLUDE"),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8A Stake/Turnover Quartile Audit & ESWA Crossref Verifier")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--eswa-bib", type=Path, default=DEFAULT_ESWA_BIB)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument(
        "--refresh-eswa-bib-only",
        action="store_true",
        help="Refresh only the Crossref ESWA bibliography section on an existing audit JSON.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.refresh_eswa_bib_only and args.out_json.exists():
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        payload["eswa_crossref_additions"] = verify_and_write_eswa_bib(bib_out=args.eswa_bib)
        payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        cohorts, _ = load_and_verify_cohorts(processed_dir=args.processed_dir, schema_path=args.schema_path)
        prune_counts = reconstruct_phase8a_masks(cohorts, seed=SEED)
        parity = verify_phase6a_parity(cohorts, prune_counts, phase6a_path=PHASE6A_JSON, tol=1e-4)

        lm_audit = run_livemonth_quartile_audit(cohorts["livemonth_doa"], prune_counts["livemonth_doa"])
        c3_audit = run_cohort3a_quartile_audit(cohorts["cohort3a_full"], prune_counts["cohort3a_full"])
        eswa_bib = verify_and_write_eswa_bib(bib_out=args.eswa_bib)

        payload = {
            "phase": "8A",
            "decision_ref": "DEC-011",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "runtime_sec": round(time.perf_counter() - t_start, 2),
            "phase6a_table2_parity": parity,
            "livemonth_stake_quartile_audit": lm_audit,
            "cohort3a_turnover_quartile_audit": c3_audit,
            "eswa_crossref_additions": eswa_bib,
        }

    assert_no_nan_or_inf(payload, "phase8a_quartile_audit")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[Phase 8A] Completed in {payload['runtime_sec']}s -> "
        f"{args.out_json.relative_to(REPO_ROOT)} & {args.eswa_bib.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
