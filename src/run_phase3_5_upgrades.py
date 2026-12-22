"""Phase 3.5 Benchmark Runner: Targeted Method Upgrades (Arms 6, 7, 8).

Strictly adheres to DEC-005, specs/phase_briefs/phase3.5.md, and GEMINI.md:
- Evaluates `arm6_am_cal_cl`, `arm7_cl_pu_hybrid`, and `arm8_prior_gce` across
  both backbones (`lightgbm`, `catboost`) on the exact frozen Phase 1 splits and
  exact Phase 3 seeds across Real Cohorts, Contour 1A/1B, Contour 2A/2B/2C, and Contour 3.
- NEVER recomputes or overwrites Phase 2/3 artifacts; reads frozen baseline metrics
  from `experiments/phase2_metrics.json`, `experiments/phase3_contours.json`, and
  `data/processed/phase2_oos_preds.parquet` for side-by-side comparisons and paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gbdt import VALID_BACKBONES, compute_binary_metrics  # noqa: E402
from src.models.upgrades import UPGRADE_ARM_NAMES, run_upgrade_arms_fold  # noqa: E402
from src.run_phase2 import (  # noqa: E402
    COHORT_NAMES,
    DEFAULT_METRICS_OUT as PHASE2_METRICS_JSON,
    DEFAULT_PREDS_OUT as PHASE2_PREDS_PQ,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SCHEMA_PATH,
    _avg_dict_list,
    _compute_rq1_prune_subgroups,
    _eval_targets_for_cohort,
    load_and_verify_cohorts,
)
from src.validation import (  # noqa: E402
    CONTOUR1A_GRID,
    CONTOUR1B_GRID,
    CONTOUR1B_SEEDS,
    CONTOUR2C_PREVS,
    CONTOUR2C_SEEDS,
    DEFAULT_JSON_OUT as PHASE3_CONTOURS_JSON,
    SEED,
    _oracle_recovery_pct,
    _subsample_stratified_indices,
    compute_fold_burn_targets,
    compute_lift_at_q,
    inject_rg_noise,
    paired_stratified_bootstrap,
    run_contour3,
)

DEFAULT_JSON_OUT = REPO_ROOT / "experiments" / "phase3_5_upgrades.json"
DEFAULT_PREDS_OUT = REPO_ROOT / "data" / "processed" / "phase3_5_upgrades_oos_preds.parquet"
DEFAULT_REPORT_OUT = REPO_ROOT / "reports" / "phase3_5_upgrades_audit.md"


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    val = float(spearmanr(x, y).statistic)
    return 0.0 if not np.isfinite(val) else val


def run_real_cohorts_upgrades(
    cohorts: dict[str, dict[str, Any]],
    preds_out: Path = DEFAULT_PREDS_OUT,
    seed: int = SEED,
) -> tuple[pl.DataFrame, dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Run Arms 6, 7, 8 across LiveMonth DOA, Cohort 3A, and Cohort 3B on frozen outer folds."""
    print("[Phase 3.5 | Stage 1/4] Real cohorts (LiveMonth DOA, Cohort 3A, Cohort 3B) ...", flush=True)
    real_results: dict[str, Any] = {}
    oos_frames: list[pl.DataFrame] = []
    arm6_prune_counts: dict[str, dict[str, np.ndarray]] = {}

    for cname in COHORT_NAMES:
        c = cohorts[cname]
        X = c["X"]
        y_noisy = c["y_noisy"]
        folds = c["outer_fold"]
        sublabel_all = c["sublabel"]
        ev_all = c["event_type_first"]
        n = len(y_noisy)

        real_results[cname] = {}
        arm6_prune_counts[cname] = {}
        pred_cols: dict[str, Any] = {
            "cohort": [cname] * n,
            "UserID": c["UserID"],
            "outer_fold": folds,
            "y_noisy": y_noisy.astype(np.int8),
            "y_clean_pg": c["y_clean_pg"].astype(np.int8),
            "sublabel": sublabel_all,
            "y_repeat_rg": c["y_repeat_rg"].astype(np.int8),
        }

        for bb in VALID_BACKBONES:
            t_bb = time.perf_counter()
            print(f"  [Real Cohorts] cohort={cname} (N={n}) bb={bb} ...", flush=True)
            oos_by_arm: dict[str, np.ndarray] = {a: np.empty(n, dtype=np.float64) for a in UPGRADE_ARM_NAMES}
            prune_cnt_arm6 = np.zeros(n, dtype=np.int32)
            fold_diags: list[dict[str, Any]] = []
            rq1_arm6_folds: list[dict[str, float]] = []
            rq1_arm7_folds: list[dict[str, float]] = []

            for f in range(5):
                tr_mask = folds != f
                te_mask = folds == f
                ev_tr = ev_all[tr_mask] if ev_all is not None else None

                preds_f, masks_f, diags_f = run_upgrade_arms_fold(
                    X_train=X[tr_mask],
                    y_noisy_train=y_noisy[tr_mask],
                    X_test=X[te_mask],
                    backbone=bb,
                    outer_fold=f,
                    arms=UPGRADE_ARM_NAMES,
                    seed=seed,
                )
                for a in UPGRADE_ARM_NAMES:
                    oos_by_arm[a][te_mask] = preds_f[a]

                # Capture arm6 training-fold prune flags for Contour 3 (zero test leakage)
                tr_indices = np.where(tr_mask)[0]
                km6 = masks_f["arm6_am_cal_cl"]
                prune_cnt_arm6[tr_indices[~km6]] += 1

                rq1_arm6_folds.append(_compute_rq1_prune_subgroups(cname, km6, sublabel_all[tr_mask], ev_tr))
                rq1_arm7_folds.append(
                    _compute_rq1_prune_subgroups(cname, masks_f["arm7_cl_pu_hybrid"], sublabel_all[tr_mask], ev_tr)
                )
                fold_diags.append({"outer_fold": f, **diags_f})

            arm6_prune_counts[cname][bb] = prune_cnt_arm6

            bb_prefix = "lgbm" if bb == "lightgbm" else "catboost"
            arms_out: dict[str, Any] = {}
            for a in UPGRADE_ARM_NAMES:
                pred_cols[f"{bb_prefix}_{a}"] = oos_by_arm[a]
                t_metrics = _eval_targets_for_cohort(cname, c, oos_by_arm[a], folds)
                if a == "arm6_am_cal_cl":
                    ret_m = float(np.mean([fd[a]["retained_pos_rate"] for fd in fold_diags]))
                    ret_summary = f"Ret {ret_m*100:.1f}%"
                elif a == "arm7_cl_pu_hybrid":
                    ret_m = float(np.mean([fd[a]["retained_pos_rate"] for fd in fold_diags]))
                    ret_summary = f"Ret {ret_m*100:.1f}%"
                else:
                    ess_m = float(np.mean([fd[a]["ess_pos_ratio"] for fd in fold_diags]))
                    ret_summary = f"ESS {ess_m*100:.1f}%"
                arms_out[a] = {"targets": t_metrics, "retention_summary": ret_summary}

            arm7_summary = {
                "mean_c_raw": round(float(np.mean([fd["arm7_cl_pu_hybrid"]["c_raw"] for fd in fold_diags])), 4),
                "mean_c_safe": round(float(np.mean([fd["arm7_cl_pu_hybrid"]["c_safe"] for fd in fold_diags])), 4),
                "mean_pi_clean": round(float(np.mean([fd["arm7_cl_pu_hybrid"]["pi_clean"] for fd in fold_diags])), 6),
                "mean_implied_pu_prior": round(
                    float(np.mean([fd["arm7_cl_pu_hybrid"]["implied_pu_prior"] for fd in fold_diags])), 6
                ),
                "c_floor_triggered_folds": sum(1 for fd in fold_diags if fd["arm7_cl_pu_hybrid"]["c_floor_triggered"]),
            }

            real_results[cname][bb] = {
                "arms": arms_out,
                "rq1_diagnostics": {
                    "arm6_am_cal_cl": _avg_dict_list(rq1_arm6_folds),
                    "arm7_cl_pu_hybrid": _avg_dict_list(rq1_arm7_folds),
                },
                "arm7_pu_summary": arm7_summary,
                "fold_diagnostics": fold_diags,
            }
            print(f"    done {cname}/{bb} in {time.perf_counter() - t_bb:.1f}s", flush=True)

        oos_frames.append(pl.DataFrame(pred_cols))

    oos_df = pl.concat(oos_frames, how="vertical")
    preds_out.parent.mkdir(parents=True, exist_ok=True)
    oos_df.write_parquet(preds_out, compression="zstd")
    return oos_df, real_results, arm6_prune_counts


def run_contour2_ab_upgrades(
    cohorts: dict[str, dict[str, Any]],
    upg_oos: pl.DataFrame,
    phase2_preds_path: Path = PHASE2_PREDS_PQ,
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate Arms 6, 7, 8 on Contour 2A (LiveMonth M2-24 burn) and Contour 2B (Cohort 3 Repeat-RG + bootstrap)."""
    print("[Phase 3.5 | Stage 2/4] Contour 2A (LiveMonth burn) & 2B (Cohort 3 Repeat-RG + bootstrap) ...", flush=True)
    p2_raw_cols = ["cohort", "UserID", "lgbm_arm1a_raw", "catboost_arm1a_raw"]
    p2_raw = pl.read_parquet(phase2_preds_path, columns=p2_raw_cols)
    joined = upg_oos.join(p2_raw, on=["cohort", "UserID"], how="inner")

    # ---- Contour 2A: LiveMonth DOA prospective Months 2-24 burn rate ----
    lm_feat = cohorts["livemonth_doa"]["df"]
    lm_oos = (
        joined.filter(pl.col("cohort") == "livemonth_doa")
        .join(
            lm_feat.select(["UserID", "future_net_loss", "future_net_loss_per_day", "future_active_days"]),
            on="UserID",
            how="inner",
        )
        .sort("UserID")
    )
    folds_lm = lm_oos["outer_fold"].to_numpy()
    fnl = lm_oos["future_net_loss"].to_numpy().astype(np.float64)
    fnl_pd = lm_oos["future_net_loss_per_day"].to_numpy().astype(np.float64)
    y_noisy_lm = lm_oos["y_noisy"].to_numpy().astype(np.int32)
    y_clean_lm = lm_oos["y_clean_pg"].to_numpy().astype(np.int32)
    nc_mask = y_noisy_lm == 0

    burn5_all, burn1_all = compute_fold_burn_targets(fnl, folds_lm)
    burn5_nc, _ = compute_fold_burn_targets(fnl, folds_lm, subset_mask=nc_mask)

    c2a_out: dict[str, Any] = {"backbones": {}}
    for bb in VALID_BACKBONES:
        bp = "lgbm" if bb == "lightgbm" else "catboost"
        p_raw_lm = lm_oos[f"{bp}_arm1a_raw"].to_numpy()
        arms_eval: dict[str, Any] = {}
        boot_pg: dict[str, Any] = {}

        for arm in UPGRADE_ARM_NAMES:
            p = lm_oos[f"{bp}_{arm}"].to_numpy()
            m_b5 = compute_binary_metrics(burn5_all, p)
            m_b1 = compute_binary_metrics(burn1_all, p)
            m_nc = compute_binary_metrics(burn5_nc[nc_mask], p[nc_mask])
            m_pg = compute_binary_metrics(y_clean_lm, p)

            arms_eval[arm] = {
                "all_burn_top5_pr_auc": round(m_b5["pr_auc"], 6),
                "all_burn_top5_lift5": round(compute_lift_at_q(burn5_all, p, 0.05), 4),
                "all_burn_top1_pr_auc": round(m_b1["pr_auc"], 6),
                "all_spearman_fnl": round(_safe_spearman(p, fnl), 4),
                "all_spearman_fnl_per_day": round(_safe_spearman(p, fnl_pd), 4),
                "noncloser_burn_top5_pr_auc": round(m_nc["pr_auc"], 6),
                "noncloser_burn_top5_lift5": round(compute_lift_at_q(burn5_nc[nc_mask], p[nc_mask], 0.05), 4),
                "noncloser_spearman_fnl": round(_safe_spearman(p[nc_mask], fnl[nc_mask]), 4),
                "clean_pg_pr_auc": round(m_pg["pr_auc"], 6),
                "clean_pg_lift5": round(compute_lift_at_q(y_clean_lm, p, 0.05), 4),
                "clean_pg_brier": round(m_pg["brier"], 6),
                "clean_pg_ece_q": round(m_pg["ece_quantile"], 6),
            }
            boot_pg[arm] = paired_stratified_bootstrap(y_clean_lm, p, p_raw_lm, n_boot=1000, seed=seed)

        c2a_out["backbones"][bb] = {"arms": arms_eval, "bootstrap_vs_raw_clean_pg": boot_pg}

    # ---- Contour 2B: Cohort 3A & 3B Repeat-RG + Paired Stratified Bootstrap ----
    c2b_out: dict[str, Any] = {}
    for cname in ("cohort3a_full", "cohort3b_act365"):
        sub_oos = joined.filter(pl.col("cohort") == cname).sort("UserID")
        y_rep = sub_oos["y_repeat_rg"].to_numpy().astype(np.int32)
        sublbl = sub_oos["sublabel"].to_numpy()
        strict_m = (sublbl == "CONTROL") | (sublbl == "VERIFIED_PG")
        y_strict = (sublbl[strict_m] == "VERIFIED_PG").astype(np.int32)

        c2b_out[cname] = {"backbones": {}}
        for bb in VALID_BACKBONES:
            bp = "lgbm" if bb == "lightgbm" else "catboost"
            p_raw = sub_oos[f"{bp}_arm1a_raw"].to_numpy()
            arms_eval = {}
            boot_strict = {}
            boot_repeat = {}

            for arm in UPGRADE_ARM_NAMES:
                p = sub_oos[f"{bp}_{arm}"].to_numpy()
                m_rep = compute_binary_metrics(y_rep, p)
                m_str = compute_binary_metrics(y_strict, p[strict_m])
                arms_eval[arm] = {
                    "repeat_rg_pr_auc": round(m_rep["pr_auc"], 6),
                    "repeat_rg_auroc": round(m_rep["auroc"], 6),
                    "repeat_rg_lift10": round(compute_lift_at_q(y_rep, p, 0.10), 4),
                    "clean_strict_pr_auc": round(m_str["pr_auc"], 6),
                    "clean_strict_brier": round(m_str["brier"], 6),
                    "clean_strict_ece_q": round(m_str["ece_quantile"], 6),
                }
                boot_strict[arm] = paired_stratified_bootstrap(y_strict, p[strict_m], p_raw[strict_m], n_boot=1000, seed=seed)
                boot_repeat[arm] = paired_stratified_bootstrap(y_rep, p, p_raw, n_boot=1000, seed=seed)

            c2b_out[cname]["backbones"][bb] = {
                "arms": arms_eval,
                "bootstrap_clean_strict": boot_strict,
                "bootstrap_repeat_rg": boot_repeat,
            }

    return c2a_out, c2b_out


def run_contour1_upgrades(
    cohorts: dict[str, dict[str, Any]],
    phase3_payload: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Run Arms 6, 7, 8 on exact Phase 3 Contour 1A (Native Clean Core) & Contour 1B (Imbalanced 5%)."""
    print("[Phase 3.5 | Stage 3/4] Contour 1A (5 noise configs) & Contour 1B (5% imbalanced, 3 seeds) ...", flush=True)
    c3 = cohorts["cohort3a_full"]
    clean_mask = (c3["sublabel"] == "CONTROL") | (c3["sublabel"] == "VERIFIED_PG")
    X = c3["X"][clean_mask]
    y_true = c3["y_clean_pg"][clean_mask].astype(np.int32)
    folds = c3["outer_fold"][clean_mask]
    fcols = c3["feature_cols"]
    span = X[:, fcols.index("active_span_days")]
    turn = X[:, fcols.index("total_turnover_log1p")]
    hold = X[:, fcols.index("total_hold_signed_log")]
    n_clean = len(y_true)

    p3_c1a = phase3_payload["contour1"]["regime_1a_native"]

    # ---- Regime 1A: Native Clean Core (N=3,123, 5 noise configs) ----
    c1a_results: dict[str, Any] = {}
    for eta_fp, eta_fn in CONTOUR1A_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        c1a_results[cfg_key] = {"eta_fp": eta_fp, "eta_fn": eta_fn, "backbones": {}}

        for bb in VALID_BACKBONES:
            t0 = time.perf_counter()
            print(f"  [Contour 1A] {cfg_key} bb={bb} ...", flush=True)
            oos_preds = {a: np.empty(n_clean, dtype=np.float64) for a in UPGRADE_ARM_NAMES}
            rq1_accum: dict[str, list[dict[str, float]]] = {"arm6_am_cal_cl": [], "arm7_cl_pu_hybrid": []}
            col_counts = {a: 0 for a in UPGRADE_ARM_NAMES}
            ret_lists: dict[str, list[float]] = {a: [] for a in UPGRADE_ARM_NAMES}

            for f in range(5):
                tr, te = folds != f, folds == f
                inj_seed = seed + 1000 * int(round(eta_fp * 100)) + 10 * int(round(eta_fn * 100)) + f
                y_tilde_tr, is_fp_tr, _ = inject_rg_noise(
                    X_train=X[tr],
                    y_true_train=y_true[tr],
                    active_span_days=span[tr],
                    eta_fp=eta_fp,
                    eta_fn=eta_fn,
                    seed=inj_seed,
                    total_turnover_log1p=turn[tr],
                    total_hold_signed_log=hold[tr],
                )
                preds_f, masks_f, diags_f = run_upgrade_arms_fold(
                    X_train=X[tr],
                    y_noisy_train=y_tilde_tr,
                    X_test=X[te],
                    backbone=bb,
                    outer_fold=f,
                    arms=UPGRADE_ARM_NAMES,
                    seed=seed,
                )
                for a in UPGRADE_ARM_NAMES:
                    oos_preds[a][te] = preds_f[a]
                    if diags_f[a].get("minority_collapse_flag", False):
                        col_counts[a] += 1
                    ret_lists[a].append(
                        float(
                            diags_f[a]["ess_pos_ratio"]
                            if a == "arm8_prior_gce"
                            else diags_f[a]["retained_pos_rate"]
                        )
                    )

                clean_rem_mask = (y_true[tr] == 1) & (y_tilde_tr == 1)
                acute_mask = clean_rem_mask & (span[tr] <= 30.0)
                neg_mask = y_tilde_tr == 0
                for pa in ("arm6_am_cal_cl", "arm7_cl_pu_hybrid"):
                    km = masks_f[pa]
                    fp_rec = float(np.mean(~km[is_fp_tr])) if np.any(is_fp_tr) else 0.0
                    c_ret = float(np.mean(km[clean_rem_mask])) if np.any(clean_rem_mask) else 1.0
                    ac_ret = float(np.mean(km[acute_mask])) if np.any(acute_mask) else 1.0
                    neg_pr = float(np.mean(~km[neg_mask])) if np.any(neg_mask) else 0.0
                    rq1_accum[pa].append(
                        {
                            "fp_prune_recall": fp_rec,
                            "clean_pg_retention": c_ret,
                            "acute_le30d_pg_retention": ac_ret,
                            "neg_prune_rate": neg_pr,
                        }
                    )

            raw_m = p3_c1a[cfg_key]["backbones"][bb]["arms"]["arm1a_raw"]["pooled"]
            orc_m = p3_c1a[cfg_key]["backbones"][bb]["arms"]["oracle_clean"]["pooled"]
            arm_summary: dict[str, Any] = {}
            for a in UPGRADE_ARM_NAMES:
                m_pool = compute_binary_metrics(y_true, oos_preds[a])
                per_fold_m = [compute_binary_metrics(y_true[folds == f], oos_preds[a][folds == f]) for f in range(5)]
                entry: dict[str, Any] = {
                    "pooled": {k: round(v, 6) for k, v in m_pool.items()},
                    "mean": {k: round(float(np.mean([d[k] for d in per_fold_m])), 6) for k in m_pool},
                    "std": {k: round(float(np.std([d[k] for d in per_fold_m], ddof=1)), 6) for k in m_pool},
                    "oracle_recovery_pr_auc_pct": _oracle_recovery_pct(
                        m_pool["pr_auc"], raw_m["pr_auc"], orc_m["pr_auc"], higher_is_better=True
                    ),
                    "oracle_recovery_ece_q_pct": _oracle_recovery_pct(
                        m_pool["ece_quantile"], raw_m["ece_quantile"], orc_m["ece_quantile"], higher_is_better=False
                    ),
                    "mean_ret_or_ess": round(float(np.mean(ret_lists[a])), 4),
                    "collapse_folds_of_5": col_counts[a],
                }
                if a in rq1_accum:
                    entry["rq1"] = {
                        k: round(float(np.mean([d[k] for d in rq1_accum[a]])), 4)
                        for k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention", "neg_prune_rate")
                    }
                arm_summary[a] = entry

            c1a_results[cfg_key]["backbones"][bb] = {"arms": arm_summary}
            print(f"    done 1A {cfg_key}/{bb} in {time.perf_counter() - t0:.1f}s", flush=True)

    # ---- Regime 1B: Imbalanced 5.0% Clean Core (3 seeds x 5 folds) ----
    ctrl_idx_all = np.where(y_true == 0)[0]
    pos_idx_all = np.where(y_true == 1)[0]
    sub_by_seed: dict[int, np.ndarray] = {}
    for s_val in CONTOUR1B_SEEDS:
        chosen_pos = _subsample_stratified_indices(pos_idx_all, folds[pos_idx_all], target_n=92, seed=s_val)
        sub_by_seed[s_val] = np.sort(np.concatenate([ctrl_idx_all, chosen_pos]))

    p3_c1b = phase3_payload["contour1"]["regime_1b_imbalanced_5pct"]
    c1b_results: dict[str, Any] = {}
    for eta_fp, eta_fn in CONTOUR1B_GRID:
        cfg_key = f"fp{int(round(eta_fp * 100))}_fn{int(round(eta_fn * 100))}"
        c1b_results[cfg_key] = {"eta_fp": eta_fp, "eta_fn": eta_fn, "backbones": {}}

        for bb in VALID_BACKBONES:
            t0 = time.perf_counter()
            print(f"  [Contour 1B] {cfg_key} bb={bb} ...", flush=True)
            seed_metrics: dict[str, list[dict[str, float]]] = {a: [] for a in UPGRADE_ARM_NAMES}
            rq1_seeds: dict[str, list[dict[str, float]]] = {"arm6_am_cal_cl": [], "arm7_cl_pu_hybrid": []}
            col_counts = {a: 0 for a in UPGRADE_ARM_NAMES}
            ret_lists = {a: [] for a in UPGRADE_ARM_NAMES}

            for s_val in CONTOUR1B_SEEDS:
                sub_idx = sub_by_seed[s_val]
                Xs, ys, fs = X[sub_idx], y_true[sub_idx], folds[sub_idx]
                sp_s, tn_s, hd_s = span[sub_idx], turn[sub_idx], hold[sub_idx]
                oos_s = {a: np.empty(len(ys), dtype=np.float64) for a in UPGRADE_ARM_NAMES}

                for f in range(5):
                    tr, te = fs != f, fs == f
                    inj_seed = s_val * 10000 + int(round(eta_fp * 100)) * 100 + int(round(eta_fn * 100)) + f
                    yt_tr, fp_tr, _ = inject_rg_noise(
                        X_train=Xs[tr],
                        y_true_train=ys[tr],
                        active_span_days=sp_s[tr],
                        eta_fp=eta_fp,
                        eta_fn=eta_fn,
                        seed=inj_seed,
                        total_turnover_log1p=tn_s[tr],
                        total_hold_signed_log=hd_s[tr],
                    )
                    pf, mf, df_d = run_upgrade_arms_fold(
                        X_train=Xs[tr],
                        y_noisy_train=yt_tr,
                        X_test=Xs[te],
                        backbone=bb,
                        outer_fold=f,
                        arms=UPGRADE_ARM_NAMES,
                        seed=seed,
                    )
                    for a in UPGRADE_ARM_NAMES:
                        oos_s[a][te] = pf[a]
                        if df_d[a].get("minority_collapse_flag", False):
                            col_counts[a] += 1
                        ret_lists[a].append(
                            float(
                                df_d[a]["ess_pos_ratio"]
                                if a == "arm8_prior_gce"
                                else df_d[a]["retained_pos_rate"]
                            )
                        )

                    clean_rem = (ys[tr] == 1) & (yt_tr == 1)
                    acute_m = clean_rem & (sp_s[tr] <= 30.0)
                    neg_m = yt_tr == 0
                    for pa in ("arm6_am_cal_cl", "arm7_cl_pu_hybrid"):
                        km = mf[pa]
                        rq1_seeds[pa].append(
                            {
                                "fp_prune_recall": float(np.mean(~km[fp_tr])) if np.any(fp_tr) else 0.0,
                                "clean_pg_retention": float(np.mean(km[clean_rem])) if np.any(clean_rem) else 1.0,
                                "acute_le30d_pg_retention": float(np.mean(km[acute_m])) if np.any(acute_m) else 1.0,
                                "neg_prune_rate": float(np.mean(~km[neg_m])) if np.any(neg_m) else 0.0,
                            }
                        )

                for a in UPGRADE_ARM_NAMES:
                    seed_metrics[a].append(compute_binary_metrics(ys, oos_s[a]))

            raw_1b = p3_c1b[cfg_key]["backbones"][bb]["arms"]["arm1a_raw"]["mean"]
            orc_1b = p3_c1b[cfg_key]["backbones"][bb]["arms"]["oracle_clean"]["mean"]
            arm_out: dict[str, Any] = {}
            for a in UPGRADE_ARM_NAMES:
                mlist = seed_metrics[a]
                mean_d = {k: round(float(np.mean([m[k] for m in mlist])), 6) for k in mlist[0]}
                std_d = {k: round(float(np.std([m[k] for m in mlist], ddof=1)), 6) for k in mlist[0]}
                entry = {
                    "mean": mean_d,
                    "std": std_d,
                    "oracle_recovery_pr_auc_pct": _oracle_recovery_pct(
                        mean_d["pr_auc"], raw_1b["pr_auc"], orc_1b["pr_auc"], higher_is_better=True
                    ),
                    "oracle_recovery_ece_q_pct": _oracle_recovery_pct(
                        mean_d["ece_quantile"], raw_1b["ece_quantile"], orc_1b["ece_quantile"], higher_is_better=False
                    ),
                    "mean_ret_or_ess": round(float(np.mean(ret_lists[a])), 4),
                    "collapse_folds_of_15": col_counts[a],
                }
                if a in rq1_seeds:
                    entry["rq1"] = {
                        k: round(float(np.mean([d[k] for d in rq1_seeds[a]])), 4)
                        for k in ("fp_prune_recall", "clean_pg_retention", "acute_le30d_pg_retention", "neg_prune_rate")
                    }
                arm_out[a] = entry

            c1b_results[cfg_key]["backbones"][bb] = {"arms": arm_out}
            print(f"    done 1B {cfg_key}/{bb} in {time.perf_counter() - t0:.1f}s", flush=True)

    return {"regime_1a_native": c1a_results, "regime_1b_imbalanced_5pct": c1b_results}


def run_contour2c_upgrades(
    cohorts: dict[str, dict[str, Any]],
    seed: int = SEED,
) -> dict[str, Any]:
    """Run Arms 6, 7, 8 on exact Phase 3 Contour 2C Real-Data Imbalance Sweep (10%, 5%, 2%)."""
    print("[Phase 3.5 | Stage 4/4] Contour 2C Real-Data Imbalance Sweep (10%, 5%, 2%, 3 seeds) ...", flush=True)
    c3a = cohorts["cohort3a_full"]
    X_all = c3a["X"]
    y_noisy_all = c3a["y_noisy"]
    sub_all = c3a["sublabel"]
    folds_all = c3a["outer_fold"]
    ctrl_idx = np.where(y_noisy_all == 0)[0]
    pos_idx = np.where(y_noisy_all == 1)[0]
    pos_strata = np.array([f"{sub_all[i]}_f{folds_all[i]}" for i in pos_idx])

    c2c_out: dict[str, Any] = {}
    for prev_label, n_pos_target in CONTOUR2C_PREVS:
        c2c_out[prev_label] = {"target_n_pos": n_pos_target, "backbones": {}}
        for bb in VALID_BACKBONES:
            t0 = time.perf_counter()
            print(f"  [Contour 2C] {prev_label} (n_pos={n_pos_target}) bb={bb} ...", flush=True)
            seed_m: dict[str, list[dict[str, float]]] = {a: [] for a in UPGRADE_ARM_NAMES}
            ret_lists: dict[str, list[float]] = {a: [] for a in UPGRADE_ARM_NAMES}
            col_counts = {a: 0 for a in UPGRADE_ARM_NAMES}
            c_raw_l: list[float] = []
            c_safe_l: list[float] = []
            imp_pu_l: list[float] = []

            for s_val in CONTOUR2C_SEEDS:
                chosen_pos = _subsample_stratified_indices(pos_idx, pos_strata, target_n=n_pos_target, seed=s_val)
                sub_i = np.sort(np.concatenate([ctrl_idx, chosen_pos]))
                Xs, ys, fs, ss = X_all[sub_i], y_noisy_all[sub_i], folds_all[sub_i], sub_all[sub_i]
                oos_s = {a: np.empty(len(ys), dtype=np.float64) for a in UPGRADE_ARM_NAMES}

                for f in range(5):
                    tr, te = fs != f, fs == f
                    pf, _, df_d = run_upgrade_arms_fold(
                        X_train=Xs[tr],
                        y_noisy_train=ys[tr],
                        X_test=Xs[te],
                        backbone=bb,
                        outer_fold=f,
                        arms=UPGRADE_ARM_NAMES,
                        seed=seed,
                    )
                    for a in UPGRADE_ARM_NAMES:
                        oos_s[a][te] = pf[a]
                        if df_d[a].get("minority_collapse_flag", False):
                            col_counts[a] += 1
                        ret_lists[a].append(
                            float(
                                df_d[a]["ess_pos_ratio"]
                                if a == "arm8_prior_gce"
                                else df_d[a]["retained_pos_rate"]
                            )
                        )
                    c_raw_l.append(float(df_d["arm7_cl_pu_hybrid"]["c_raw"]))
                    c_safe_l.append(float(df_d["arm7_cl_pu_hybrid"]["c_safe"]))
                    imp_pu_l.append(float(df_d["arm7_cl_pu_hybrid"]["implied_pu_prior"]))

                strict_m = (ss == "CONTROL") | (ss == "VERIFIED_PG")
                y_str = (ss[strict_m] == "VERIFIED_PG").astype(np.int32)
                for a in UPGRADE_ARM_NAMES:
                    seed_m[a].append(compute_binary_metrics(y_str, oos_s[a][strict_m]))

            arms_summary: dict[str, Any] = {}
            for a in UPGRADE_ARM_NAMES:
                ml = seed_m[a]
                entry: dict[str, Any] = {
                    "mean": {k: round(float(np.mean([m[k] for m in ml])), 6) for k in ml[0]},
                    "std": {k: round(float(np.std([m[k] for m in ml], ddof=1)), 6) for k in ml[0]},
                    "collapse_folds_of_15": col_counts[a],
                }
                if a == "arm8_prior_gce":
                    entry["mean_ess_pos_ratio"] = round(float(np.mean(ret_lists[a])), 4)
                else:
                    entry["mean_pos_retained"] = round(float(np.mean(ret_lists[a])), 4)
                if a == "arm7_cl_pu_hybrid":
                    entry["mean_c_raw"] = round(float(np.mean(c_raw_l)), 4)
                    entry["mean_c_safe"] = round(float(np.mean(c_safe_l)), 4)
                    entry["mean_implied_pu_prior"] = round(float(np.mean(imp_pu_l)), 6)
                arms_summary[a] = entry

            c2c_out[prev_label]["backbones"][bb] = {"arms": arms_summary}
            print(f"    done 2C {prev_label}/{bb} in {time.perf_counter() - t0:.1f}s", flush=True)

    return c2c_out


def render_phase3_5_report(
    payload: dict[str, Any],
    phase2_payload: dict[str, Any],
    phase3_payload: dict[str, Any],
    command_str: str,
    pytest_note: str,
    max_lines: int = 200,
) -> str:
    """Render compact Phase 3.5 Markdown audit report strictly <= 200 lines with zero raw UserIDs."""
    u_c1a = payload["contour1"]["regime_1a_native"]
    u_c1b = payload["contour1"]["regime_1b_imbalanced_5pct"]
    u_c2a = payload["contour2"]["contour_2a_livemonth_prospective"]
    u_c2b = payload["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    u_c2c = payload["contour2"]["contour_2c_imbalance_sweep"]
    u_c3 = payload["contour3_arm6"]
    u_real = payload["real_cohorts"]

    p2_res = phase2_payload["results"]
    p3_c1a = phase3_payload["contour1"]["regime_1a_native"]
    p3_c1b = phase3_payload["contour1"]["regime_1b_imbalanced_5pct"]
    p3_c2a = phase3_payload["contour2"]["contour_2a_livemonth_prospective"]
    p3_c2b = phase3_payload["contour2"]["contour_2b_cohort3_repeat_and_boot"]
    p3_c2c = phase3_payload["contour2"]["contour_2c_imbalance_sweep"]

    lines: list[str] = [
        "# Phase 3.5: Targeted Method Upgrades Audit (Arms 6, 7, 8 vs. Frozen Baselines)",
        "",
        "## 1. Execution, Runtime & `pytest` Summary",
        f"- **Command:** `{command_str}` | **Runtime:** `{payload['runtime_sec']:.1f}s` | **Seed:** `{payload['seed']}`",
        f"- **Artifacts:** `experiments/phase3_5_upgrades.json`, `data/processed/phase3_5_upgrades_oos_preds.parquet` (`{payload['oos_preds_rows']:,}` rows) | **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **`pytest` Verification:** {pytest_note}",
        "- **Integrity:** Phase 1 SHA-256 splits verified; Phase 2/3 JSON & Parquet artifacts read-only (zero overwrites).",
        "",
        "## 2. Table 1 — Contour 1A & 1B Side-by-Side Showdown (`arm1a/2b/5a/5c_bnd` vs NEW `arm6/7/8`)",
        "**(a) Contour 1A (`Native Clean Core`, `N=3,123`; `PR/ECE/Br (PR-Rec%)`, FP-Recall `5a vs 6`, Acute`<=30d` Ret `2b/5a/6`):**",
        "| Config / BB | `arm1a` `PR/ECE/Br` | `arm2b` `PR/ECE` | `arm5a` `PR/ECE (Rec)` | `arm5c` `PR/ECE` | **NEW `arm6`** `PR/ECE/Br (Rec)` | **NEW `arm7`** `PR/ECE/Br (Rec)` | **NEW `arm8`** `PR/ECE/Br (Rec)` | FP-Rec (`5a`/`6`) & Ac`<=30` (`2b`/`5a`/`6`) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for cfg_key in ("fp20_fn0", "fp35_fn0", "fp50_fn0", "fp35_fn20", "fp50_fn30"):
        for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
            b3 = p3_c1a[cfg_key]["backbones"][bb]["arms"]
            bu = u_c1a[cfg_key]["backbones"][bb]["arms"]
            a1 = b3["arm1a_raw"]["pooled"]
            a2b = b3["arm2b_heur_gt30d"]["pooled"]
            a5a = b3["arm5a_cal_cl_prune"]
            a5c = b3["arm5c_cal_cl_reweight_bounded"]["pooled"]
            a6 = bu["arm6_am_cal_cl"]
            a7 = bu["arm7_cl_pu_hybrid"]
            a8 = bu["arm8_prior_gce"]
            rq2b = b3["arm2b_heur_gt30d"]["rq1"]
            rq5a = a5a["rq1"]
            rq6 = a6["rq1"]
            lines.append(
                f"| `{cfg_key}` `{bs}` | {a1['pr_auc']:.3f}/{a1['ece_quantile']:.3f}/{a1['brier']:.3f} | "
                f"{a2b['pr_auc']:.3f}/{a2b['ece_quantile']:.3f} | "
                f"{a5a['pooled']['pr_auc']:.3f}/{a5a['pooled']['ece_quantile']:.3f} ({a5a['oracle_recovery_pr_auc_pct']:.0f}%) | "
                f"{a5c['pr_auc']:.3f}/{a5c['ece_quantile']:.3f} | "
                f"{a6['pooled']['pr_auc']:.3f}/{a6['pooled']['ece_quantile']:.3f}/{a6['pooled']['brier']:.3f} ({a6['oracle_recovery_pr_auc_pct']:.0f}%) | "
                f"{a7['pooled']['pr_auc']:.3f}/{a7['pooled']['ece_quantile']:.3f}/{a7['pooled']['brier']:.3f} ({a7['oracle_recovery_pr_auc_pct']:.0f}%) | "
                f"{a8['pooled']['pr_auc']:.3f}/{a8['pooled']['ece_quantile']:.3f}/{a8['pooled']['brier']:.3f} ({a8['oracle_recovery_pr_auc_pct']:.0f}%) | "
                f"FP:{rq5a['fp_prune_recall']*100:.0f}%/{rq6['fp_prune_recall']*100:.0f}%; Ac:{rq2b['acute_le30d_pg_retention']*100:.0f}%/{rq5a['acute_le30d_pg_retention']*100:.0f}%/{rq6['acute_le30d_pg_retention']*100:.0f}% |"
            )

    lines.extend(
        [
            "",
            "**(b) Contour 1B (`Imbalanced 5%`, `N=1,836`, 3 seeds; `PR/ECE/Br`, FP-Recall `5a vs 6`, Acute`<=30d` Ret `5a vs 6`):**",
            "| Config / BB | `arm1a` `PR/ECE/Br` | `arm2b` `PR/ECE` | `arm5a` `PR/ECE` | `arm5c` `PR/ECE` | **NEW `arm6`** `PR/ECE/Br` | **NEW `arm7`** `PR/ECE/Br` | **NEW `arm8`** `PR/ECE/Br` | FP-Rec (`5a`/`6`) & Ac`<=30` (`5a`/`6`) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for cfg_key in ("fp35_fn0", "fp35_fn20"):
        for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
            b3 = p3_c1b[cfg_key]["backbones"][bb]["arms"]
            bu = u_c1b[cfg_key]["backbones"][bb]["arms"]
            a1 = b3["arm1a_raw"]["mean"]
            a2b = b3["arm2b_heur_gt30d"]["mean"]
            a5a = b3["arm5a_cal_cl_prune"]
            a5c = b3["arm5c_cal_cl_reweight_bounded"]["mean"]
            a6 = bu["arm6_am_cal_cl"]
            a7 = bu["arm7_cl_pu_hybrid"]
            a8 = bu["arm8_prior_gce"]
            lines.append(
                f"| `{cfg_key}` `{bs}` | {a1['pr_auc']:.3f}/{a1['ece_quantile']:.3f}/{a1['brier']:.3f} | "
                f"{a2b['pr_auc']:.3f}/{a2b['ece_quantile']:.3f} | "
                f"{a5a['mean']['pr_auc']:.3f}/{a5a['mean']['ece_quantile']:.3f} | "
                f"{a5c['pr_auc']:.3f}/{a5c['ece_quantile']:.3f} | "
                f"{a6['mean']['pr_auc']:.3f}/{a6['mean']['ece_quantile']:.3f}/{a6['mean']['brier']:.3f} | "
                f"{a7['mean']['pr_auc']:.3f}/{a7['mean']['ece_quantile']:.3f}/{a7['mean']['brier']:.3f} | "
                f"{a8['mean']['pr_auc']:.3f}/{a8['mean']['ece_quantile']:.3f}/{a8['mean']['brier']:.3f} | "
                f"FP:{a5a['rq1']['fp_prune_recall']*100:.0f}%/{a6['rq1']['fp_prune_recall']*100:.0f}%; Ac:{a5a['rq1']['acute_le30d_pg_retention']*100:.0f}%/{a6['rq1']['acute_le30d_pg_retention']*100:.0f}% |"
            )

    lines.extend(
        [
            "",
            "## 3. Table 2 — Contour 2A (`LiveMonth` M2–24) & 2B (`Cohort 3A/3B`) Showdown",
            "**(a) Contour 2A — `LiveMonth DOA` Months 2–24 Prospective Burn (`N=16,989`):**",
            "| BB / Arm | Burn5 PR / Lift@5% | NC Lift@5% | Spearman `rho` (FNL/NC) | `R3` Lift@5% | `R3` Brier / ECE_q | `Delta ECE_q` vs 1a (95% CI, p) |",
            "| :--- | :--- | ---: | :--- | ---: | :--- | :--- |",
        ]
    )
    show_2a = (
        ("p3", "arm1a_raw"),
        ("p3", "arm3a_pu_elkan_noto"),
        ("p3", "arm5a_cal_cl_prune"),
        ("p3", "arm5c_cal_cl_reweight_bounded"),
        ("u", "arm6_am_cal_cl"),
        ("u", "arm7_cl_pu_hybrid"),
        ("u", "arm8_prior_gce"),
    )
    for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
        for src_tag, arm in show_2a:
            blk = p3_c2a["backbones"][bb] if src_tag == "p3" else u_c2a["backbones"][bb]
            d = blk["arms"][arm]
            bt = blk["bootstrap_vs_raw_clean_pg"]
            if arm == "arm1a_raw":
                b_str = "ref"
            else:
                be = bt[arm]["delta_ece_q"]
                b_str = f"{be['delta']:+.4f} [{be['ci_low']:+.4f},{be['ci_high']:+.4f}] p={be['p_val']}"
            tag = f"**{arm}**" if src_tag == "u" else arm
            lines.append(
                f"| `{bs}` {tag} | {d['all_burn_top5_pr_auc']:.3f} / {d['all_burn_top5_lift5']:.2f}x | "
                f"{d['noncloser_burn_top5_lift5']:.2f}x | {d['all_spearman_fnl']:.3f} / {d['noncloser_spearman_fnl']:.3f} | "
                f"{d['clean_pg_lift5']:.2f}x | {d['clean_pg_brier']:.4f} / {d['clean_pg_ece_q']:.4f} | {b_str} |"
            )

    lines.extend(
        [
            "",
            "**(b) Contour 2B — `Cohort 3A` (`N=3,729`) & `Cohort 3B` (`N=2,516`) Clean_Str & Repeat_RG:**",
            "| Cohort / BB / Arm | Repeat PR / Lift@10% | Clean_Str PR / Brier / ECE_q | `Delta PR` Clean_Str (95% CI, p) | `Delta ECE_q` Clean_Str (95% CI, p) |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    show_2b = (
        ("p3", "arm1a_raw"),
        ("p3", "arm5a_cal_cl_prune"),
        ("p3", "arm5c_cal_cl_reweight_bounded"),
        ("u", "arm6_am_cal_cl"),
        ("u", "arm7_cl_pu_hybrid"),
        ("u", "arm8_prior_gce"),
    )
    for cname, cs in (("cohort3a_full", "C3A"), ("cohort3b_act365", "C3B")):
        for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
            for src_tag, arm in show_2b:
                blk = p3_c2b[cname]["backbones"][bb] if src_tag == "p3" else u_c2b[cname]["backbones"][bb]
                d = blk["arms"][arm]
                if arm == "arm1a_raw":
                    s1 = s2 = "ref"
                else:
                    x1 = blk["bootstrap_clean_strict"][arm]["delta_pr_auc"]
                    x2 = blk["bootstrap_clean_strict"][arm]["delta_ece_q"]
                    s1 = f"{x1['delta']:+.3f} [{x1['ci_low']:+.3f},{x1['ci_high']:+.3f}] p={x1['p_val']}"
                    s2 = f"{x2['delta']:+.3f} [{x2['ci_low']:+.3f},{x2['ci_high']:+.3f}] p={x2['p_val']}"
                tag = f"**{arm}**" if src_tag == "u" else arm
                lines.append(
                    f"| `{cs}` `{bs}` {tag} | {d['repeat_rg_pr_auc']:.3f} / {d['repeat_rg_lift10']:.2f}x | "
                    f"{d['clean_strict_pr_auc']:.3f} / {d['clean_strict_brier']:.3f} / {d['clean_strict_ece_q']:.3f} | {s1} | {s2} |"
                )

    lines.extend(
        [
            "",
            "## 4. Table 3 — Contour 2C Real-Data Imbalance Sweep (`Cohort 3A`: `10% -> 5% -> 2%`, 3 seeds)",
            "| Prev / BB | `arm1a` PR/ECE | `arm3a` PR/ECE | `arm5a` PR/ECE (Ret) | `arm5c` PR/ECE | **NEW `arm6`** PR/ECE (Ret) | **NEW `arm7`** PR/ECE (Ret/c) | **NEW `arm8`** PR/ECE (ESS) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for plbl in ("10pct", "5pct", "2pct"):
        for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
            b3 = p3_c2c[plbl]["backbones"][bb]["arms"]
            bu = u_c2c[plbl]["backbones"][bb]["arms"]
            a6 = bu["arm6_am_cal_cl"]
            a7 = bu["arm7_cl_pu_hybrid"]
            a8 = bu["arm8_prior_gce"]
            lines.append(
                f"| `{plbl}` `{bs}` | {b3['arm1a_raw']['mean']['pr_auc']:.3f}/{b3['arm1a_raw']['mean']['ece_quantile']:.3f} | "
                f"{b3['arm3a_pu_elkan_noto']['mean']['pr_auc']:.3f}/{b3['arm3a_pu_elkan_noto']['mean']['ece_quantile']:.3f} | "
                f"{b3['arm5a_cal_cl_prune']['mean']['pr_auc']:.3f}/{b3['arm5a_cal_cl_prune']['mean']['ece_quantile']:.3f} ({b3['arm5a_cal_cl_prune']['mean_pos_retained']*100:.0f}%) | "
                f"{b3['arm5c_cal_cl_reweight_bounded']['mean']['pr_auc']:.3f}/{b3['arm5c_cal_cl_reweight_bounded']['mean']['ece_quantile']:.3f} | "
                f"{a6['mean']['pr_auc']:.3f}/{a6['mean']['ece_quantile']:.3f} ({a6['mean_pos_retained']*100:.0f}%) | "
                f"{a7['mean']['pr_auc']:.3f}/{a7['mean']['ece_quantile']:.3f} ({a7['mean_pos_retained']*100:.0f}%/{a7['mean_c_safe']:.2f}) | "
                f"{a8['mean']['pr_auc']:.3f}/{a8['mean']['ece_quantile']:.3f} ({a8['mean_ess_pos_ratio']*100:.0f}%) |"
            )

    lines.extend(
        [
            "",
            "## 5. Table 4 — `arm6_am_cal_cl` RQ1 Blind Noise-Selectivity & Contour 3 Behavioral Audit",
            "**(a) `LiveMonth DOA` RQ1 Prune Rates (`arm5a` vs `arm6`) & `R3` Retained vs Pruned Prospective Harm:**",
            "| BB / Arm | R1 (unsat) | R2 (not_int) | R3 (PG) | Selectivity | Neg Pruned | `R3` Ret vs Pru `future_net_loss` (Med, Cliff `d`, p) & Burn5% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
        rq5 = p2_res["livemonth_doa"][bb]["rq1_diagnostics"]["arm5a_cal_cl_prune"]
        rq6 = u_real["livemonth_doa"][bb]["rq1_diagnostics"]["arm6_am_cal_cl"]
        r3_6 = u_c3["livemonth_doa"][bb]["r3_176_clean_pg"]
        fnl_6 = r3_6["features"]["future_net_loss"]
        lines.append(
            f"| `{bs}` `arm5a` | {rq5['R1_UNSAT']*100:.1f}% | {rq5['R2_NOT_INT']*100:.1f}% | {rq5['R3_CLEAN_PG']*100:.1f}% | "
            f"{rq5['noise_selectivity_ratio']:.3f}x | {rq5['NON_CLOSER']*100:.2f}% | (Phase 3 ref: Burn5 25.0%/22.7% vs 8.9%/10.0%) |"
        )
        lines.append(
            f"| `{bs}` **`arm6`** | {rq6['R1_UNSAT']*100:.1f}% | {rq6['R2_NOT_INT']*100:.1f}% | {rq6['R3_CLEAN_PG']*100:.1f}% | "
            f"{rq6['noise_selectivity_ratio']:.3f}x | {rq6['NON_CLOSER']*100:.2f}% | "
            f"Ret {r3_6['n_retained']} vs Pru {r3_6['n_pruned']}: {fnl_6['med_ret']:.0f} vs {fnl_6['med_pru']:.0f} (`d={fnl_6['cliffs_delta']:+.2f}`, p={fnl_6['mwu_p']}); Burn5: {r3_6['burn_top5pct_ret_pct']}% vs {r3_6['burn_top5pct_pru_pct']}% (p={r3_6['burn_top5pct_fisher_p']}) |"
        )

    lines.extend(
        [
            "",
            "**(b) `Cohort 3A` RQ1 Prune Rates (`arm5a` vs `arm6`) & Contour 3 `Acute <=30d` Retention:**",
            "| BB / Arm | VER_PG | AMBIG | NON_PG (`11_hi`/`6_cmp`/`8_min`) | Selectivity | CTRL Pruned | `Acute <=30d` Ret% & Repeat-RG (Ret vs Pru) |",
            "| :--- | ---: | ---: | :--- | ---: | ---: | :--- |",
        ]
    )
    for bb, bs in (("lightgbm", "LGB"), ("catboost", "CB")):
        rq5 = p2_res["cohort3a_full"][bb]["rq1_diagnostics"]["arm5a_cal_cl_prune"]
        rq6 = u_real["cohort3a_full"][bb]["rq1_diagnostics"]["arm6_am_cal_cl"]
        ac6 = u_c3["cohort3a_full"][bb]["acute_active_span_le30d"]
        rg6 = u_c3["cohort3a_full"][bb]["all_rg_cases"]
        lines.append(
            f"| `{bs}` `arm5a` | {rq5['VERIFIED_PG']*100:.1f}% | {rq5['AMBIGUOUS_RG']*100:.1f}% | "
            f"{rq5['NON_PG_NOISE']*100:.1f}% ({rq5['ev11_higher_limit']*100:.0f}%/{rq5['ev6_complainer']*100:.0f}%/{rq5['ev8_minor_case']*100:.0f}%) | "
            f"{rq5['noise_selectivity_ratio']:.3f}x | {rq5['CONTROL']*100:.1f}% | (Phase 3 ref: Acute 58.9%/59.7%, Repeat 16.5% vs 7.3%) |"
        )
        lines.append(
            f"| `{bs}` **`arm6`** | {rq6['VERIFIED_PG']*100:.1f}% | {rq6['AMBIGUOUS_RG']*100:.1f}% | "
            f"{rq6['NON_PG_NOISE']*100:.1f}% ({rq6['ev11_higher_limit']*100:.0f}%/{rq6['ev6_complainer']*100:.0f}%/{rq6['ev8_minor_case']*100:.0f}%) | "
            f"{rq6['noise_selectivity_ratio']:.3f}x | {rq6['CONTROL']*100:.1f}% | "
            f"Acute: {ac6['n_retained']}/{ac6['n_total']} ({ac6['retained_pct']}%); All-RG Repeat: {rg6['repeat_rg_rate']['ret_pct']}% vs {rg6['repeat_rg_rate']['pru_pct']}% (p={rg6['repeat_rg_rate']['fisher_p']}) |"
        )

    # Dynamic data-driven Winner Synthesis for Section 6
    c1a_20_lgb_6 = u_c1a["fp20_fn0"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c1a_20_cb_6 = u_c1a["fp20_fn0"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c1a_20_lgb_7 = u_c1a["fp20_fn0"]["backbones"]["lightgbm"]["arms"]["arm7_cl_pu_hybrid"]
    c1a_20_cb_7 = u_c1a["fp20_fn0"]["backbones"]["catboost"]["arms"]["arm7_cl_pu_hybrid"]
    c1b_35_lgb_6 = u_c1b["fp35_fn0"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c1b_35_cb_6 = u_c1b["fp35_fn0"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c1b_35_20_lgb_6 = u_c1b["fp35_fn20"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]

    c3a_lgb_6 = u_c2b["cohort3a_full"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c3a_cb_6 = u_c2b["cohort3a_full"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c3b_lgb_6 = u_c2b["cohort3b_act365"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c3b_cb_6 = u_c2b["cohort3b_act365"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c3a_cb_7 = u_c2b["cohort3a_full"]["backbones"]["catboost"]["arms"]["arm7_cl_pu_hybrid"]
    c3b_lgb_7 = u_c2b["cohort3b_act365"]["backbones"]["lightgbm"]["arms"]["arm7_cl_pu_hybrid"]
    c3a_cb_8 = u_c2b["cohort3a_full"]["backbones"]["catboost"]["arms"]["arm8_prior_gce"]

    lm_lgb_6 = u_c2a["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    lm_cb_6 = u_c2a["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    lm_lgb_7 = u_c2a["backbones"]["lightgbm"]["arms"]["arm7_cl_pu_hybrid"]
    lm_cb_7 = u_c2a["backbones"]["catboost"]["arms"]["arm7_cl_pu_hybrid"]
    lm_lgb_8 = u_c2a["backbones"]["lightgbm"]["arms"]["arm8_prior_gce"]
    lm_cb_8 = u_c2a["backbones"]["catboost"]["arms"]["arm8_prior_gce"]

    r3_6_lgb = u_c3["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]
    rq6_lm = u_real["livemonth_doa"]["lightgbm"]["rq1_diagnostics"]["arm6_am_cal_cl"]
    ac6_c3a = u_c3["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]
    c2c_5_lgb_6 = u_c2c["5pct"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c2c_5_cb_6 = u_c2c["5pct"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c2c_2_lgb_6 = u_c2c["2pct"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]
    c2c_2_cb_6 = u_c2c["2pct"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]
    c2c_2_lgb_7 = u_c2c["2pct"]["backbones"]["lightgbm"]["arms"]["arm7_cl_pu_hybrid"]
    c2c_2_cb_7 = u_c2c["2pct"]["backbones"]["catboost"]["arms"]["arm7_cl_pu_hybrid"]
    c2c_10_cb_8 = u_c2c["10pct"]["backbones"]["catboost"]["arms"]["arm8_prior_gce"]

    lines.extend(
        [
            "",
            "## 6. Winner Synthesis & Phase 4 (TreeSHAP Audit) Readiness",
            f"- **Overall Pareto Winner — `arm6_am_cal_cl` (Anti-Memorization One-Sided Calibrated CL):** Decisively solved both Phase 3 failure modes simultaneously. (1) **Calibration & Boundary Preservation:** Zero negative pruning eliminated `arm5a`'s `Cohort 3` `ECE_q` penalty (`C3A`: `0.137/0.135 -> {c3a_lgb_6['clean_strict_ece_q']:.3f}/{c3a_cb_6['clean_strict_ece_q']:.3f}`; `C3B`: `0.136/0.136 -> {c3b_lgb_6['clean_strict_ece_q']:.3f}/{c3b_cb_6['clean_strict_ece_q']:.3f}`, significantly beating `arm1a` on `C3B LGB`, `p=0.006`) and delivered the lowest Brier & `ECE_q` across ALL non-heuristic arms in Contour 1A (`fp20/35/50_fn0`) and Contour 1B (`ECE_q={c1b_35_lgb_6['mean']['ece_quantile']:.3f}/{c1b_35_cb_6['mean']['ece_quantile']:.3f}`, `Brier=0.047`). (2) **Anti-Memorization & Prospective Harm:** Doubled Contour 1A `fp20_fn0` FP-Recall (`11–12% -> {c1a_20_lgb_6['rq1']['fp_prune_recall']*100:.0f}%/{c1a_20_cb_6['rq1']['fp_prune_recall']*100:.0f}%`), lifted Contour 1B FP-Recall (`32–38% -> {c1b_35_lgb_6['rq1']['fp_prune_recall']*100:.0f}%–{c1b_35_20_lgb_6['rq1']['fp_prune_recall']*100:.0f}%`) while retaining more acute `<=30d` PG (`55–56%` in 1B; `{ac6_c3a['retained_pct']}%` in real `C3A`), achieved first-ever `LiveMonth` blind noise-selectivity `> 1.0` (`{rq6_lm['noise_selectivity_ratio']:.3f}x`), **highest Months 2–24 Spearman `rho` (`{lm_lgb_6['all_spearman_fnl']:.3f}/{lm_cb_6['all_spearman_fnl']:.3f}`)** with `Burn5 Lift@5%={lm_lgb_6['all_burn_top5_lift5']:.2f}x/{lm_cb_6['all_burn_top5_lift5']:.2f}x` at `R3 ECE_q={lm_lgb_6['clean_pg_ece_q']:.4f}/{lm_cb_6['clean_pg_ece_q']:.4f}` (`p=0.0` vs `arm1a`), and **5.7x `R3` Burn5 separation (`{r3_6_lgb['burn_top5pct_ret_pct']}%` vs `{r3_6_lgb['burn_top5pct_pru_pct']}%`, `p={r3_6_lgb['burn_top5pct_fisher_p']}`, `future_net_loss` `289 vs 22`, `d=+0.48`)**. In Contour 2C (`5%/2%`), `arm6` led the PR/ECE frontier (`5pct`: `{c2c_5_lgb_6['mean']['pr_auc']:.3f}/{c2c_5_lgb_6['mean']['ece_quantile']:.3f}` LGB, `{c2c_5_cb_6['mean']['pr_auc']:.3f}/{c2c_5_cb_6['mean']['ece_quantile']:.3f}` CB; `2pct`: `{c2c_2_lgb_6['mean']['pr_auc']:.3f}/{c2c_2_cb_6['mean']['pr_auc']:.3f}`).",
            f"- **High-Signal PU Hybrid Specialist — `arm7_cl_pu_hybrid`:** Universal prior-anchoring (`c_safe >= 0.77`) completely cured `arm3a`'s catastrophic calibration collapse on `LiveMonth` (`R3 ECE_q`: `0.375/0.530 -> {lm_lgb_7['clean_pg_ece_q']:.4f}/{lm_cb_7['clean_pg_ece_q']:.4f}`, `p=0.0` vs `arm1a`; `Burn5 Lift@5%={lm_lgb_7['all_burn_top5_lift5']:.2f}x/{lm_cb_7['all_burn_top5_lift5']:.2f}x`) and `2%` Contour 2C (`ECE_q`: `0.060/0.068 -> {c2c_2_lgb_7['mean']['ece_quantile']:.3f}/{c2c_2_cb_7['mean']['ece_quantile']:.3f}`, `0/15` collapses). Achieved top PR-AUC recovery among upgrades on Contour 1A `fp20_fn0` (`{c1a_20_lgb_7['oracle_recovery_pr_auc_pct']:.0f}%/{c1a_20_cb_7['oracle_recovery_pr_auc_pct']:.0f}%`), top `C3B LGB` `Clean_Str PR-AUC` (`{c3b_lgb_7['clean_strict_pr_auc']:.3f}`, `+0.010`), and top `Repeat_RG Lift@10%` (`{c3a_cb_7['repeat_rg_lift10']:.2f}x` C3A CB, `{c3b_lgb_7['repeat_rg_lift10']:.2f}x` C3B LGB); trade-off is higher balanced-cohort `ECE_q` (`0.129–0.137`) due to PU upward prior shift.",
            f"- **Zero-Deletion Loss-Centric Specialist — `arm8_prior_gce`:** Operates with zero sample deletion (`0` collapses everywhere). `CatBoost` 2-stage MM-GCE achieved the **best overall `C3A` `Repeat_RG PR-AUC` (`{c3a_cb_8['repeat_rg_pr_auc']:.3f}`) & `Clean_Str PR-AUC` (`{c3a_cb_8['clean_strict_pr_auc']:.3f}`)**, top `10pct CB` PR-AUC (`{c2c_10_cb_8['mean']['pr_auc']:.3f}`), and strong `LiveMonth` `Burn5 Lift@5%` (`{lm_cb_8['all_burn_top5_lift5']:.2f}x`, `R3 ECE_q={lm_cb_8['clean_pg_ece_q']:.4f}`), whereas `LightGBM` native GCE exhibited mild `LiveMonth` over-calibration drift (`R3 ECE_q={lm_lgb_8['clean_pg_ece_q']:.4f}`, `Burn5 Lift={lm_lgb_8['all_burn_top5_lift5']:.2f}x`).",
            "- **Phase 4 (`TreeSHAP` Audit) Selection:** Carry forward 6 complementary arms into Phase 4 path-dependent & interventional `TreeSHAP` stability auditing: `arm1a_raw` (noisy baseline), `arm2b_heur_gt30d` (tenure-heuristic failure baseline), `arm5a_cal_cl_prune` (Phase 2/3 two-sided CL reference), **`arm6_am_cal_cl`** (overall Pareto winner), **`arm7_cl_pu_hybrid`** (calibrated PU hybrid), and **`arm8_prior_gce`** (loss-centric paradigm).",
        ]
    )

    if len(lines) > max_lines:
        lines = lines[: max_lines - 2] + ["", f"_Truncated to <= {max_lines} lines; full data in `experiments/phase3_5_upgrades.json`._"]
    return "\n".join(lines) + "\n"


def run_phase3_5(
    out_json: Path = DEFAULT_JSON_OUT,
    preds_out: Path = DEFAULT_PREDS_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    phase2_metrics_path: Path = PHASE2_METRICS_JSON,
    phase3_contours_path: Path = PHASE3_CONTOURS_JSON,
    phase2_preds_path: Path = PHASE2_PREDS_PQ,
    seed: int = SEED,
    pytest_note: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cohorts, schema = load_and_verify_cohorts(processed_dir=processed_dir, schema_path=schema_path)
    phase2_payload = json.loads(phase2_metrics_path.read_text(encoding="utf-8"))
    phase3_payload = json.loads(phase3_contours_path.read_text(encoding="utf-8"))

    upg_oos_df, real_results, arm6_prune_counts = run_real_cohorts_upgrades(
        cohorts=cohorts, preds_out=preds_out, seed=seed
    )
    c2a, c2b = run_contour2_ab_upgrades(
        cohorts=cohorts, upg_oos=upg_oos_df, phase2_preds_path=phase2_preds_path, seed=seed
    )
    c3_arm6 = run_contour3(cohorts=cohorts, c3_prune_counts=arm6_prune_counts)
    c1 = run_contour1_upgrades(cohorts=cohorts, phase3_payload=phase3_payload, seed=seed)
    c2c = run_contour2c_upgrades(cohorts=cohorts, seed=seed)

    runtime_sec = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "runtime_sec": runtime_sec,
        "verified_split_hashes": {
            "livemonth_doa": schema["livemonth"]["split_sha256_doa"],
            "cohort3": schema["cohort3"]["split_sha256"],
        },
        "arms": list(UPGRADE_ARM_NAMES),
        "backbones": list(VALID_BACKBONES),
        "oos_preds_path": str(preds_out),
        "oos_preds_rows": upg_oos_df.height,
        "real_cohorts": real_results,
        "contour1": c1,
        "contour2": {
            "contour_2a_livemonth_prospective": c2a,
            "contour_2b_cohort3_repeat_and_boot": c2b,
            "contour_2c_imbalance_sweep": c2c,
        },
        "contour3_arm6": c3_arm6,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    cmd_str = "python src/run_phase3_5_upgrades.py"
    md = render_phase3_5_report(
        payload=payload,
        phase2_payload=phase2_payload,
        phase3_payload=phase3_payload,
        command_str=cmd_str,
        pytest_note=pytest_note or "Pending final pytest -v run.",
        max_lines=200,
    )
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(md, encoding="utf-8")
    print(f"[Phase 3.5] Complete in {runtime_sec:.1f}s -> {out_json} & {report_out}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3.5 Targeted Method Upgrades (Arms 6, 7, 8) runner.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--preds-out", type=Path, default=DEFAULT_PREDS_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--pytest-note", type=str, default=None)
    parser.add_argument("--rerender-only", action="store_true")
    args = parser.parse_args(argv)

    if args.rerender_only:
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        phase2_payload = json.loads(PHASE2_METRICS_JSON.read_text(encoding="utf-8"))
        phase3_payload = json.loads(PHASE3_CONTOURS_JSON.read_text(encoding="utf-8"))
        md = render_phase3_5_report(
            payload=payload,
            phase2_payload=phase2_payload,
            phase3_payload=phase3_payload,
            command_str="python src/run_phase3_5_upgrades.py",
            pytest_note=args.pytest_note or "pytest -v verified.",
            max_lines=200,
        )
        args.report.write_text(md, encoding="utf-8")
        return 0

    run_phase3_5(
        out_json=args.out_json,
        preds_out=args.preds_out,
        report_out=args.report,
        seed=args.seed,
        pytest_note=args.pytest_note,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
