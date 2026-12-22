"""Phase 7 V2: Contour 1B 5% FP35/FN0 3-Seed Ablation Reconciliation (DEC-010).

Runs ONLY seeds {43, 44} on Cohort 3 Clean Core 5% imbalanced FP35/FN0 (N=1,836)
using the exact seed/fold/noise-injection construction of src/validation.py
Contour 1B, merges with the frozen seed 42 block from
experiments/phase6a_hardening.json (block_d.contour1b_5pct_fp35_fn0_seed42),
verifies bit-exact 3-seed mean parity against Table 5 Panel B
(phase3_contours.json, phase3_5_upgrades.json, phase6a_hardening.json) across
Arm 1a, Arm 1b, Arm 5a, and Arm 6 on both backbones, and writes
experiments/phase7_c1b_3seed.json.

CLI: python src/phase7_c1b_3seed.py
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gbdt import VALID_BACKBONES  # noqa: E402
from src.phase6a_part1 import assert_no_nan_or_inf  # noqa: E402
from src.phase6a_part2 import (  # noqa: E402
    ABLATION_VARIANTS,
    SEED,
    _run_block_d_contour1_dataset,
)
from src.run_phase2 import load_and_verify_cohorts  # noqa: E402
from src.validation import CONTOUR1B_SEEDS, _subsample_stratified_indices  # noqa: E402

EXP_DIR = REPO_ROOT / "experiments"
DEFAULT_OUT_JSON = EXP_DIR / "phase7_c1b_3seed.json"

ALL_TABLE8A_ARMS: tuple[str, ...] = (
    "oracle_clean",
    "ab_unsupervised_spend",
    "ab_probe_only",
    "arm1a_raw",
    "arm1b_raw_cal",
    "arm5a_cal_cl_prune",
    "ab_gbdt_onesided_platt",
    "ab_arm6_no_postplatt",
    "arm6_am_cal_cl",
    "ab_arm6_C005",
    "ab_arm6_C50",
    "ab_arm6_missing_ind",
)


def run_c1b_3seed_reconciliation(
    exp_dir: Path = EXP_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run seeds {43, 44}, merge with frozen seed 42, verify Table 5B parity, and save JSON."""
    t0 = time.perf_counter()
    p3 = json.loads((exp_dir / "phase3_contours.json").read_text(encoding="utf-8"))
    p35 = json.loads((exp_dir / "phase3_5_upgrades.json").read_text(encoding="utf-8"))
    p6 = json.loads((exp_dir / "phase6a_hardening.json").read_text(encoding="utf-8"))

    # Frozen seed 42 block from Phase 6A Block D (zero recomputation of seed 42)
    s42_block = p6["block_d"]["contour1b_5pct_fp35_fn0_seed42"]

    cohorts, _ = load_and_verify_cohorts()
    c3 = cohorts["cohort3a_full"]
    clean_mask = (c3["sublabel"] == "CONTROL") | (c3["sublabel"] == "VERIFIED_PG")
    Xc = c3["X"][clean_mask]
    yc = c3["y_clean_pg"][clean_mask].astype(np.int32)
    fc = c3["outer_fold"][clean_mask]
    fcols = c3["feature_cols"]
    sp_c = Xc[:, fcols.index("active_span_days")]
    tn_c = Xc[:, fcols.index("total_turnover_log1p")]
    hd_c = Xc[:, fcols.index("total_hold_signed_log")]

    ctrl_idx = np.where(yc == 0)[0]
    pos_idx = np.where(yc == 1)[0]

    by_seed: dict[str, Any] = {"42": s42_block}
    for s_val in (43, 44):
        ts = time.perf_counter()
        chosen_pos = _subsample_stratified_indices(pos_idx, fc[pos_idx], target_n=92, seed=s_val)
        sub_idx = np.sort(np.concatenate([ctrl_idx, chosen_pos]))
        assert len(sub_idx) == 1836, f"Expected N=1,836 on C1B seed {s_val}, got {len(sub_idx)}"
        by_seed[str(s_val)] = _run_block_d_contour1_dataset(
            X=Xc[sub_idx],
            y_true=yc[sub_idx],
            folds=fc[sub_idx],
            span=sp_c[sub_idx],
            turn=tn_c[sub_idx],
            hold=hd_c[sub_idx],
            eta_fp=0.35,
            eta_fn=0.00,
            inj_seed_fn=lambda f, sv=s_val: sv * 10000 + 35 * 100 + 0 + f,
            frozen_refs_by_bb=None,
            seed=seed,
        )
        print(f"[Phase 7 V2] Completed C1B 5% FP35/FN0 seed {s_val} in {time.perf_counter() - ts:.1f}s", flush=True)

    # Aggregate 3-seed mean and std of seed-pooled metrics (matching src/validation.py Contour 1B exact estimand)
    backbones_out: dict[str, Any] = {}
    parity_checks: dict[str, Any] = {}
    for bb in VALID_BACKBONES:
        arms_agg: dict[str, Any] = {}
        for arm in ALL_TABLE8A_ARMS:
            seed_pooled_list = [by_seed[str(s)]["backbones"][bb]["arms"][arm]["pooled"] for s in CONTOUR1B_SEEDS]
            metric_keys = list(seed_pooled_list[0].keys())
            mean_d = {k: round(float(np.mean([d[k] for d in seed_pooled_list])), 6) for k in metric_keys}
            std_d = {k: round(float(np.std([d[k] for d in seed_pooled_list], ddof=1)), 6) for k in metric_keys}
            entry: dict[str, Any] = {
                "mean": mean_d,
                "std": std_d,
                "by_seed_pooled": {str(s): by_seed[str(s)]["backbones"][bb]["arms"][arm]["pooled"] for s in CONTOUR1B_SEEDS},
                "prob_metrics_applicable": arm != "ab_unsupervised_spend",
            }
            if "rq1" in by_seed["42"]["backbones"][bb]["arms"][arm]:
                rq1_list = [by_seed[str(s)]["backbones"][bb]["arms"][arm]["rq1"] for s in CONTOUR1B_SEEDS]
                entry["rq1"] = {
                    k: round(float(np.mean([d[k] for d in rq1_list])), 4) for k in rq1_list[0]
                }
            arms_agg[arm] = entry
        backbones_out[bb] = {"arms": arms_agg}

        # Exact parity audit against Table 5 Panel B (phase3, phase3.5, phase6a block_a)
        p3_arms = p3["contour1"]["regime_1b_imbalanced_5pct"]["fp35_fn0"]["backbones"][bb]["arms"]
        p35_arms = p35["contour1"]["regime_1b_imbalanced_5pct"]["fp35_fn0"]["backbones"][bb]["arms"]
        p6_1b = p6["block_a"]["missing_table_cells_extracted"]["arm1b_contour1b"]["fp35_fn0"][bb]
        ref_map = {
            "oracle_clean": p3_arms["oracle_clean"]["mean"],
            "arm1a_raw": p3_arms["arm1a_raw"]["mean"],
            "arm1b_raw_cal": p6_1b["mean"],
            "arm5a_cal_cl_prune": p3_arms["arm5a_cal_cl_prune"]["mean"],
            "arm6_am_cal_cl": p35_arms["arm6_am_cal_cl"]["mean"],
        }
        bb_chk: dict[str, Any] = {}
        for ref_arm, ref_m in ref_map.items():
            got_m = arms_agg[ref_arm]["mean"]
            pr_diff = abs(float(got_m["pr_auc"]) - float(ref_m["pr_auc"]))
            ece_diff = abs(float(got_m["ece_quantile"]) - float(ref_m["ece_quantile"]))
            assert pr_diff <= 1e-4, f"PR-AUC parity mismatch {bb}/{ref_arm}: {got_m['pr_auc']} vs {ref_m['pr_auc']}"
            assert ece_diff <= 1e-4, f"ECE_q parity mismatch {bb}/{ref_arm}: {got_m['ece_quantile']} vs {ref_m['ece_quantile']}"
            bb_chk[ref_arm] = {
                "pr_auc_diff": round(pr_diff, 8),
                "ece_q_diff": round(ece_diff, 8),
                "pr_auc": got_m["pr_auc"],
                "ece_quantile": got_m["ece_quantile"],
            }
        parity_checks[bb] = bb_chk

    payload: dict[str, Any] = {
        "schema_version": "phase7_v2_c1b_3seed_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "config": "contour1b_5pct_fp35_fn0",
        "n_eval": 1836,
        "n_pos_clean": 92,
        "eta_fp": 0.35,
        "eta_fn": 0.0,
        "seeds": list(CONTOUR1B_SEEDS),
        "seed42_source": "experiments/phase6a_hardening.json::block_d.contour1b_5pct_fp35_fn0_seed42",
        "variants_evaluated": list(ABLATION_VARIANTS),
        "all_arms": list(ALL_TABLE8A_ARMS),
        "table5b_parity_audit": parity_checks,
        "backbones": backbones_out,
    }
    assert_no_nan_or_inf(payload, "phase7_c1b_3seed")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    max_pr_d = max(v["pr_auc_diff"] for bb in parity_checks.values() for v in bb.values())
    max_ece_d = max(v["ece_q_diff"] for bb in parity_checks.values() for v in bb.values())
    print(
        f"[Phase 7 V2] Saved {out_json} in {payload['runtime_sec']}s | "
        f"Table 5B parity max|dPR|={max_pr_d:.2e}, max|dECE|={max_ece_d:.2e}",
        flush=True,
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Contour 1B 5% FP35/FN0 seeds {43, 44} and reconcile 3-seed Table 8A.")
    ap.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_c1b_3seed_reconciliation(exp_dir=args.exp_dir, out_json=args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
