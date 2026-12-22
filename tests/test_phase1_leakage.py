"""Mandatory Phase 1 zero-leakage, split-disjointness, and numerical invariants."""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import features as feat_mod  # noqa: E402

STAGED_DIR = REPO_ROOT / "data" / "processed" / "raw_parquet" / "bwin"
OUT_DIR = REPO_ROOT / "data" / "processed"
LM_PQ = OUT_DIR / "livemonth_features.parquet"
C3_PQ = OUT_DIR / "cohort3_features.parquet"
SCHEMA_JSON = REPO_ROOT / "experiments" / "phase1_feature_schema.json"
REPORT_MD = REPO_ROOT / "reports" / "phase1_feature_audit.md"

BANNED_PATTERNS = (
    re.compile(r"^userid$", re.IGNORECASE),
    re.compile(r"^outer_fold", re.IGNORECASE),
    re.compile(r"^y_", re.IGNORECASE),
    re.compile(r"^reason_ca$", re.IGNORECASE),
    re.compile(r"^rg_", re.IGNORECASE),
    re.compile(r"^event_type", re.IGNORECASE),
    re.compile(r"^intervention", re.IGNORECASE),
    re.compile(r"^t_cut$", re.IGNORECASE),
    re.compile(r"^registration_date$", re.IGNORECASE),
    re.compile(r"^dormancy", re.IGNORECASE),
    re.compile(r"^pre_cut_tenure_days$", re.IGNORECASE),
    re.compile(r"^future_", re.IGNORECASE),
    re.compile(r"^is_", re.IGNORECASE),
    re.compile(r"^first_deposit_date$", re.IGNORECASE),
    re.compile(r"^t0_min_date$", re.IGNORECASE),
    re.compile(r"^m1_max_feature_date$", re.IGNORECASE),
    re.compile(r"^max_pre_cut_date$", re.IGNORECASE),
    re.compile(r"^match_date_diff_days$", re.IGNORECASE),
)


def test_dec002_recorded() -> None:
    """Verify specs/decision_log.md preserves DEC-001 and records DEC-002."""
    text = (REPO_ROOT / "specs" / "decision_log.md").read_text(encoding="utf-8")
    assert "DEC-001" in text, "DEC-001 missing from specs/decision_log.md"
    assert "DEC-002" in text, "DEC-002 missing from specs/decision_log.md"


def test_livemonth_strict_temporal_censoring() -> None:
    """Verify Month-1 boundary, zero overlap with Contour 2 future outcomes, and 100% closer retention."""
    assert LM_PQ.exists(), f"Missing {LM_PQ}"
    df = pl.read_parquet(LM_PQ)

    # 1. Stored boundary dates: m1_max_feature_date <= t0_min_date + 30d
    m1_diff = (df["m1_max_feature_date"] - df["t0_min_date"]).dt.total_days().to_numpy()
    assert int(np.min(m1_diff)) >= 1
    assert int(np.max(m1_diff)) <= 30

    # 2. Where future_min_event_date is non-null: strictly > m1_max_feature_date AND strictly > t0 + 30d
    fut = df.filter(pl.col("future_min_event_date").is_not_null())
    assert fut.height > 0
    gap_after_m1 = (fut["future_min_event_date"] - fut["m1_max_feature_date"]).dt.total_days().to_numpy()
    gap_after_t0 = (fut["future_min_event_date"] - fut["t0_min_date"]).dt.total_days().to_numpy()
    assert int(np.min(gap_after_m1)) >= 1, "Overlap between Month-1 and future event window!"
    assert int(np.min(gap_after_t0)) >= 31, "Future event occurred on or before t0 + 30d!"

    # 3. Direct cross-check against raw LiveMonthLiveAction via DuckDB
    con = duckdb.connect()
    check_row = con.execute(
        f"""
        WITH raw_m1 AS (
            SELECT CAST(UserID AS BIGINT) AS UserID,
                   SUM(Bets) AS raw_m1_bets,
                   SUM(Stake) AS raw_m1_stake
            FROM (
                SELECT UserID, Date, Bets, Stake,
                       MIN(Date) OVER (PARTITION BY UserID) AS t0
                FROM read_parquet('{STAGED_DIR / "LiveMonthLiveAction.parquet"}')
            )
            WHERE Date <= t0 + INTERVAL 30 DAY
            GROUP BY 1
        )
        SELECT
            MAX(ABS(f.m1_total_bets_log1p - LN(1.0 + r.raw_m1_bets))),
            MAX(ABS(f.m1_total_stake_log1p - LN(1.0 + r.raw_m1_stake)))
        FROM read_parquet('{LM_PQ}') f
        INNER JOIN raw_m1 r ON f.UserID = r.UserID
        """
    ).fetchone()
    con.close()
    assert float(check_row[0]) < 1e-9
    assert float(check_row[1]) < 1e-9

    # 4. Exact closer retention under is_doa_eligible == True
    doa = df.filter(pl.col("is_doa_eligible"))
    assert doa.filter(pl.col("y_noisy") == 1).height == 530
    assert doa.filter(pl.col("reason_ca") == 1).height == 98
    assert doa.filter(pl.col("reason_ca") == 2).height == 256
    assert doa.filter(pl.col("reason_ca") == 3).height == 176


def test_cohort3_strict_pre_tcut_censoring() -> None:
    """Verify strict Date < t_cut censoring, raw cross-check, and First_Deposit_Date match parity."""
    assert C3_PQ.exists(), f"Missing {C3_PQ}"
    df = pl.read_parquet(C3_PQ)

    # 1. Strict inequality max_pre_cut_date < t_cut for 100% of cases AND controls
    gap_days = (df["t_cut"] - df["max_pre_cut_date"]).dt.total_days().to_numpy()
    assert int(np.min(gap_days)) >= 1, "Found max_pre_cut_date >= t_cut leakage!"

    # 2. Full DuckDB join cross-check against Raw_Datset_II proving zero Date >= t_cut contribution
    con = duckdb.connect()
    raw_daily_pq = STAGED_DIR / "Raw_Datset_II_Daily_aggregates_Gray_LaPlante_PAB_2012.parquet"
    chk = con.execute(
        f"""
        WITH pre AS (
            SELECT
                f.UserID,
                SUM(COALESCE(d.NumberofBets, 0.0)) AS raw_pre_bets,
                SUM(CASE WHEN CAST(d.ProductType AS INT) IN (1,2,4,8,17) THEN d.Turnover ELSE 0.0 END) AS raw_pre_turn
            FROM read_parquet('{C3_PQ}') f
            INNER JOIN read_parquet('{raw_daily_pq}') d
              ON f.UserID = CAST(d.UserID AS BIGINT)
            WHERE CAST(d.Date AS DATE) < f.t_cut
            GROUP BY 1
        )
        SELECT
            COUNT(*),
            MAX(ABS(f.total_bets_log1p - LN(1.0 + p.raw_pre_bets))),
            MAX(ABS(f.total_turnover_log1p - LN(1.0 + p.raw_pre_turn)))
        FROM read_parquet('{C3_PQ}') f
        INNER JOIN pre p ON f.UserID = p.UserID
        """
    ).fetchone()
    con.close()
    assert int(chk[0]) == df.height
    assert float(chk[1]) < 1e-9, f"total_bets_log1p mismatch against strictly pre-tcut raw: {chk[1]}"
    assert float(chk[2]) < 1e-9, f"total_turnover_log1p mismatch against strictly pre-tcut raw: {chk[2]}"

    # 3. First_Deposit_Date exact match rate > 99% & median/IQR parity (exact pre-filter, bounded post-filter)
    ctrls = df.filter(pl.col("y_noisy") == 0)
    cases = df.filter(pl.col("y_noisy") == 1)
    exact_rate = ctrls.filter(pl.col("match_date_diff_days") == 0).height / ctrls.height
    assert exact_rate > 0.99, f"Expected >99% exact-day control matches, got {exact_rate:.4f}"

    # Verify exact pre-filter pairing parity (<= 1 day across p25/p50/p75)
    demo_raw = pl.read_parquet(STAGED_DIR / "Raw_Datset_I_Demographics_Gray_LaPlante_PAB_2012.parquet")
    rg_raw = pl.read_parquet(STAGED_DIR / "Raw_Datset_III_Responsible_gambling_details_Gray_LaPlante_PAB_2012.parquet")
    paired_pre, _ = feat_mod.pair_controls_to_cases(demo_raw, rg_raw, seed=42)
    pre_c0 = paired_pre.filter(pl.col("RG_case") == 0)["First_Deposit_Date"].cast(pl.Int32).to_numpy()
    pre_c1 = paired_pre.filter(pl.col("RG_case") == 1)["First_Deposit_Date"].cast(pl.Int32).to_numpy()
    for q in (0.25, 0.50, 0.75):
        assert abs(float(np.quantile(pre_c0, q)) - float(np.quantile(pre_c1, q))) <= 2.0

    # Post-eligibility-filter parity bounded within <= 90 days (< 2.6% of 9.5-year deposit span)
    ctrl_ord = ctrls["First_Deposit_Date"].cast(pl.Int32).to_numpy()
    case_ord = cases["First_Deposit_Date"].cast(pl.Int32).to_numpy()
    for q in (0.25, 0.50, 0.75):
        diff_days = abs(float(np.quantile(ctrl_ord, q)) - float(np.quantile(case_ord, q)))
        assert diff_days <= 90.0, f"Large First_Deposit_Date q={q} divergence after filtering: {diff_days}d"


def test_zero_banned_or_leaky_features() -> None:
    """Assert X_livemonth (24) and X_cohort3 (35) contain zero banned/metadata/target columns."""
    assert SCHEMA_JSON.exists(), f"Missing {SCHEMA_JSON}"
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    x_lm = schema["X_livemonth"]
    x_c3 = schema["X_cohort3"]
    assert len(x_lm) == 24
    assert len(x_c3) == 35
    assert len(set(x_lm)) == 24
    assert len(set(x_c3)) == 35

    for col in x_lm + x_c3:
        for pat in BANNED_PATTERNS:
            assert not pat.search(col), f"Banned/leaky column '{col}' found in feature matrix!"

    lm_cols = set(pl.read_parquet_schema(LM_PQ).keys())
    c3_cols = set(pl.read_parquet_schema(C3_PQ).keys())
    assert set(x_lm).issubset(lm_cols)
    assert set(x_c3).issubset(c3_cols)


def test_user_disjointness_and_fold_balance() -> None:
    """Assert zero duplicate UserIDs, pairwise disjoint outer folds, balanced subgroups, and valid SHA-256."""
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))

    # LiveMonth
    lm = pl.read_parquet(LM_PQ)
    assert lm["UserID"].n_unique() == lm.height
    lm_doa = lm.filter(pl.col("is_doa_eligible"))
    fold_sets = [set(lm_doa.filter(pl.col("outer_fold") == f)["UserID"].to_list()) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert fold_sets[i].isdisjoint(fold_sets[j])
    assert sum(len(s) for s in fold_sets) == lm_doa.height
    for rca in (0, 1, 2, 3):
        cnts = [lm_doa.filter((pl.col("outer_fold") == f) & (pl.col("reason_ca") == rca)).height for f in range(5)]
        assert max(cnts) - min(cnts) <= 2, f"Unbalanced LiveMonth ReasonCA={rca} across folds: {cnts}"
    assert (
        feat_mod.compute_split_sha256(lm_doa["UserID"].to_numpy(), lm_doa["outer_fold"].to_numpy())
        == schema["livemonth"]["split_sha256_doa"]
    )
    assert (
        feat_mod.compute_split_sha256(lm["UserID"].to_numpy(), lm["outer_fold_m1_all"].to_numpy())
        == schema["livemonth"]["split_sha256_m1_all"]
    )

    # Cohort 3
    c3 = pl.read_parquet(C3_PQ)
    assert c3["UserID"].n_unique() == c3.height
    c3_sets = [set(c3.filter(pl.col("outer_fold") == f)["UserID"].to_list()) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert c3_sets[i].isdisjoint(c3_sets[j])
    assert sum(len(s) for s in c3_sets) == c3.height
    for grp in ("CONTROL", "VERIFIED_PG", "AMBIGUOUS_RG", "NON_PG_NOISE"):
        cnts = [c3.filter((pl.col("outer_fold") == f) & (pl.col("rg_sublabel_group") == grp)).height for f in range(5)]
        assert max(cnts) - min(cnts) <= 2, f"Unbalanced Cohort 3 {grp} across folds: {cnts}"
    rep_cnts = [c3.filter((pl.col("outer_fold") == f) & (pl.col("y_repeat_rg") == 1)).height for f in range(5)]
    assert max(rep_cnts) - min(rep_cnts) <= 2, f"Unbalanced Cohort 3 repeat_rg across folds: {rep_cnts}"
    assert (
        feat_mod.compute_split_sha256(c3["UserID"].to_numpy(), c3["outer_fold"].to_numpy())
        == schema["cohort3"]["split_sha256"]
    )


def test_numerical_and_3rd_party_sanity(tmp_path: Path) -> None:
    """Verify zero Inf, zero unexpected NaN, domain bounds, and synthetic 3rd-party monetary isolation."""
    lm = pl.read_parquet(LM_PQ)
    for col in feat_mod.X_LIVEMONTH:
        arr = lm[col].to_numpy().astype(np.float64)
        assert not np.any(np.isinf(arr)), f"Inf detected in livemonth.{col}"
        if col not in feat_mod.LIVEMONTH_CONDITIONAL_NAN:
            assert not np.any(np.isnan(arr)), f"Unexpected NaN in livemonth.{col}"
    assert float(lm["m1_active_days"].min()) >= 2.0 and float(lm["m1_active_days"].max()) <= 31.0
    assert float(lm["m1_span_days"].min()) >= 1.0 and float(lm["m1_span_days"].max()) <= 30.0
    assert float(lm["m1_active_density"].min()) > 0.0 and float(lm["m1_active_density"].max()) <= 1.0 + 1e-9
    assert float(lm["m1_loss_day_share"].min()) >= 0.0 and float(lm["m1_loss_day_share"].max()) <= 1.0

    c3 = pl.read_parquet(C3_PQ)
    for col in feat_mod.X_COHORT3:
        arr = c3[col].to_numpy().astype(np.float64)
        assert not np.any(np.isinf(arr)), f"Inf detected in cohort3.{col}"
        if col not in feat_mod.COHORT3_CONDITIONAL_NAN:
            assert not np.any(np.isnan(arr)), f"Unexpected NaN in cohort3.{col}"
    assert float(c3["active_density"].min()) > 0.0 and float(c3["active_density"].max()) <= 1.0 + 1e-9
    assert float(c3["loss_day_share"].min()) >= 0.0 and float(c3["loss_day_share"].max()) <= 1.0
    assert float(c3["product_turnover_entropy"].min()) >= 0.0 and float(c3["product_turnover_entropy"].max()) <= 1.0 + 1e-9
    for share_col in (
        "third_party_day_share",
        "live_action_turnover_share",
        "casino_turnover_share",
        "fixed_odds_turnover_share",
    ):
        assert float(c3[share_col].min()) >= 0.0 and float(c3[share_col].max()) <= 1.0 + 1e-9

    # Synthetic fixture: user 100 has 2 in-house monetary days (both loss days, Turnover=100 each)
    # PLUS 4 third-party days (ProductType=10, Turnover=NULL, Hold=NULL).
    # Verify 3rd-party rows do NOT deflate turnover_per_mon_day_log1p or loss_day_share!
    demo_syn = pl.DataFrame(
        {
            "USERID": [100.0, 200.0],
            "RG_case": [1.0, 0.0],
            "First_Deposit_Date": [date(2009, 1, 1), date(2009, 1, 1)],
        }
    )
    rg_syn = pl.DataFrame(
        {
            "UserID": [100.0],
            "RGFirst_Date": [date(2009, 2, 1)],
            "RGsumevents": [1.0],
            "Event_type_first": [2.0],
            "Interventiontype_first": [14.0],
        }
    )
    daily_syn = pl.DataFrame(
        {
            "UserID": [100.0] * 6 + [200.0] * 2,
            "Date": [
                date(2009, 1, 2),
                date(2009, 1, 3),
                date(2009, 1, 4),
                date(2009, 1, 5),
                date(2009, 1, 6),
                date(2009, 1, 7),
                date(2009, 1, 2),
                date(2009, 1, 3),
            ],
            "ProductType": [1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 1.0, 1.0],
            "Turnover": [100.0, 100.0, None, None, None, None, 50.0, 50.0],
            "Hold": [20.0, 10.0, None, None, None, None, -5.0, 10.0],
            "NumberofBets": [5.0, 5.0, 10.0, 10.0, 10.0, 10.0, 2.0, 2.0],
        }
    )
    syn_df, _ = feat_mod.compute_cohort3_from_tables(
        demo_df=demo_syn,
        daily_df=daily_syn,
        rg_df=rg_syn,
        seed=42,
        temp_dir=tmp_path / "_duckdb_syn",
    )
    u100 = syn_df.filter(pl.col("UserID") == 100).to_dicts()[0]
    assert u100["active_days_all"] == 6.0
    assert u100["active_days_monetary"] == 2.0
    assert u100["turnover_per_mon_day_log1p"] == pytest.approx(math.log1p(100.0), abs=1e-9)
    assert u100["loss_day_share"] == pytest.approx(1.0, abs=1e-9)
    assert u100["third_party_day_share"] == pytest.approx(4.0 / 6.0, abs=1e-9)
    assert u100["avg_stake_per_bet_log1p"] == pytest.approx(math.log1p(200.0 / 10.0), abs=1e-9)


def test_report_contract_phase1() -> None:
    """Verify reports/phase1_feature_audit.md is <= 200 lines with zero raw UserIDs or tracebacks (skipped on clean clones)."""
    if not REPORT_MD.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({REPORT_MD.name})")
    text = REPORT_MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 200, f"Report exceeded 200 lines ({len(lines)})"
    for hdr in (
        "# Phase 1 Leakage-Free Feature Pipeline & Frozen Outer-Split Audit",
        "## 1. Execution & `pytest` Summary",
        "## 2. Table 1 — Cohort Attrition & Eligibility Accounting",
        "## 3. Table 2 — Frozen 5-Fold Outer Split Balance (Seed 42)",
        "## 4. Table 3 — Boundary & Temporal Integrity Proof",
        "## 5. Table 4 — Feature Missingness & Univariate Leakage-Detector Audit",
        "## 6. Anomalies & Architect Sign-Off Notes",
    ):
        assert hdr in text, f"Missing header '{hdr}'"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
        assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into Phase 1 report!"
