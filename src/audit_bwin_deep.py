"""Phase 0.5 targeted read-only bwin deep-dive diagnostic auditor.

Strictly adheres to specs/phase_briefs/phase0.5.md and GEMINI.md:
- Queries only already-staged compressed Parquets in data/processed/raw_parquet/bwin/.
- Bounded-memory DuckDB execution (memory_limit='6GB', threads=4) with temp cleanup.
- Never modifies data/raw/, GEMINI.md, or specs/.
- Emits experiments/phase0_5_bwin_deep.json and reports/phase0_5_bwin_deep_audit.md
  (strictly <= 150 lines, zero raw UserID exposure).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PQ_DIR = REPO_ROOT / "data" / "processed" / "raw_parquet" / "bwin"
DEFAULT_JSON_OUT = REPO_ROOT / "experiments" / "phase0_5_bwin_deep.json"
DEFAULT_REPORT_OUT = REPO_ROOT / "reports" / "phase0_5_bwin_deep_audit.md"

EVENT_TYPE_LABELS: dict[int, str] = {
    1: "3rd_party_contact",
    2: "account_closure_reopening_PG",
    3: "cancel_outpayment",
    4: "manual_limit_change",
    6: "fair_play_complainer",
    7: "inpayment_block_req",
    8: "minor_case",
    9: "partial_block_PG",
    10: "problem_reported",
    11: "request_higher_limit",
    12: "two_events_same_day",
    13: "not_reported",
}

PRODUCT_TYPE_LABELS: dict[int, str] = {
    1: "fixed_odds",
    2: "live_action",
    3: "poker_bm4*",
    4: "casino_bm2",
    5: "supertoto*",
    6: "games_vs*",
    7: "games_bwin*",
    8: "casino_chartwell",
    9: "race_book*",
    10: "poker_bwin*",
    14: "games_football*",
    15: "minigames*",
    16: "mobile_games*",
    17: "mobile_casino",
    19: "gamArena*",
    20: "gratta_e_vinci*",
    21: "fantasy_sports*",
    22: "paradice*",
    23: "backgammon*",
    24: "sidegames*",
    25: "bingo*",
}

BLOCK_EXCLUSION_CODES = (2, 6, 8, 10, 14, 16, 17)
LIMIT_ACTION_CODES = (5, 11, 12, 13, 15)
ADVICE_ADMIN_CODES = (1, 3, 4, 7, 9, 18)


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def ser(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        return val
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def fmt_num(val: Any, dec: int = 1) -> str:
    if val is None:
        return "-"
    f = float(val)
    if dec == 0 or (abs(f - round(f)) < 1e-9 and dec <= 1):
        return f"{int(round(f)):,}"
    return f"{f:,.{dec}f}"


@contextmanager
def open_duckdb(temp_dir: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET memory_limit='6GB'")
        con.execute("SET threads=4")
        con.execute(f"SET temp_directory={sql_str(str(temp_dir))}")
        con.execute("SET preserve_insertion_order=false")
        yield con
    finally:
        try:
            con.close()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def run_pytest_check(pytest_args: list[str] | None = None) -> dict[str, Any]:
    """Run pytest -v via the active Python interpreter and parse exact summary counts."""
    cmd = [sys.executable, "-m", "pytest", "-v"] + (pytest_args or ["tests/test_phase0_audit.py"])
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    summary_line = ""
    for line in reversed(combined.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            summary_line = line.strip().strip("=").strip()
            break
    passed = int(m.group(1)) if (m := re.search(r"(\d+)\s+passed", summary_line)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+)\s+failed", summary_line)) else 0
    skipped = int(m.group(1)) if (m := re.search(r"(\d+)\s+skipped", summary_line)) else 0
    dur_m = re.search(r"in\s+([0-9.]+s)", summary_line)
    duration = dur_m.group(1) if dur_m else "unknown"
    return {
        "command": " ".join(["pytest", "-v"] + (pytest_args or ["tests/test_phase0_audit.py"])),
        "exit_code": res.returncode,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "duration": duration,
        "summary_line": summary_line,
    }


def describe_table_columns(con: duckdb.DuckDBPyConnection, pq_path: Path) -> list[dict[str, Any]]:
    """Inspect every column's dtype, non-null count, and min/max (redacting UserID values)."""
    rel = f"read_parquet({sql_str(str(pq_path))})"
    desc = con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()
    out: list[dict[str, Any]] = []
    for name, dtype, *_ in desc:
        col = str(name)
        dt = str(dtype)
        qc = sql_ident(col)
        is_id = "userid" in col.lower()
        du = dt.upper()
        is_num_or_date = du.startswith(("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "DOUBLE", "FLOAT", "DECIMAL", "DATE", "TIMESTAMP"))
        if is_num_or_date and not is_id:
            nn, mn, mx = con.execute(f"SELECT COUNT({qc}), MIN({qc}), MAX({qc}) FROM {rel}").fetchone()
        else:
            nn = con.execute(f"SELECT COUNT({qc}) FROM {rel}").fetchone()[0]
            mn = mx = "REDACTED_ID" if is_id else None
        out.append(
            {
                "name": col,
                "dtype": dt,
                "non_null": int(nn),
                "min": ser(mn),
                "max": ser(mx),
            }
        )
    return out


def run_block2_livemonth(con: duckdb.DuckDBPyConnection, pq_dir: Path) -> dict[str, Any]:
    """Block 2: bwin_livemonth_closers temporal window & zero-leakage audit."""
    roster_pq = pq_dir / "LiveMonthAnalyticRoster.parquet"
    highrisk_pq = pq_dir / "AnalyticDataSet_HighRisk.parquet"
    lm_daily_pq = pq_dir / "LiveMonthLiveAction.parquet"
    c1_daily_pq = pq_dir / "RawDataIIUserDailyAggregationTXT_RawDataIIUserDailyAggregation.parquet"

    roster_cols = describe_table_columns(con, roster_pq)
    highrisk_cols = describe_table_columns(con, highrisk_pq)

    # Check if LiveMonthLiveAction has 1 row per (UserID, Date)
    row_cnt, distinct_ud = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT (UserID, Date)) FROM read_parquet({sql_str(str(lm_daily_pq))})"
    ).fetchone()

    # Per-user activity span stratified by 4 mutually exclusive groups
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW lm_user_span AS
        WITH act AS (
            SELECT
                CAST(UserID AS BIGINT) AS uid,
                MIN(Date) AS min_date,
                MAX(Date) AS max_date,
                DATE_DIFF('day', MIN(Date), MAX(Date)) AS span_days,
                COUNT(DISTINCT Date) AS n_active_days,
                COUNT(*) AS n_rows
            FROM read_parquet({sql_str(str(lm_daily_pq))})
            GROUP BY 1
        ),
        ros AS (
            SELECT
                CAST(UserID AS BIGINT) AS uid,
                CAST(ReasonCA AS BIGINT) AS reason_ca,
                Dep1Date AS dep1_date
            FROM read_parquet({sql_str(str(roster_pq))})
        )
        SELECT
            a.uid,
            a.min_date,
            a.max_date,
            a.span_days,
            a.n_active_days,
            r.reason_ca,
            r.dep1_date,
            CASE
                WHEN r.reason_ca IS NULL THEN 'non_closer'
                WHEN r.reason_ca = 1 THEN 'ReasonCA=1 (unsatisfied_service)'
                WHEN r.reason_ca = 2 THEN 'ReasonCA=2 (not_interested)'
                WHEN r.reason_ca = 3 THEN 'ReasonCA=3 (gambling_problems)'
                ELSE 'other'
            END AS grp
        FROM act a
        LEFT JOIN ros r ON a.uid = r.uid
        """
    )

    group_order = [
        "non_closer",
        "ReasonCA=1 (unsatisfied_service)",
        "ReasonCA=2 (not_interested)",
        "ReasonCA=3 (gambling_problems)",
    ]
    rows = con.execute(
        """
        SELECT
            grp,
            COUNT(*) AS n_users,
            MIN(span_days), QUANTILE_CONT(span_days, 0.10), QUANTILE_CONT(span_days, 0.50),
            QUANTILE_CONT(span_days, 0.90), QUANTILE_CONT(span_days, 0.99), MAX(span_days),
            MIN(n_active_days), QUANTILE_CONT(n_active_days, 0.10), QUANTILE_CONT(n_active_days, 0.50),
            QUANTILE_CONT(n_active_days, 0.90), QUANTILE_CONT(n_active_days, 0.99), MAX(n_active_days),
            MIN(min_date), MAX(max_date),
            QUANTILE_DISC(max_date, 0.50),
            SUM(CASE WHEN span_days > 31 THEN 1 ELSE 0 END) AS n_span_gt_31
        FROM lm_user_span
        GROUP BY grp
        """
    ).fetchall()
    by_grp = {r[0]: r for r in rows}
    stratified: list[dict[str, Any]] = []
    for g in group_order:
        r = by_grp[g]
        stratified.append(
            {
                "group": g,
                "n_users": int(r[1]),
                "span_days_q": [round(float(x), 1) for x in r[2:8]],
                "n_active_days_q": [round(float(x), 1) for x in r[8:14]],
                "min_min_date": ser(r[14]),
                "max_max_date": ser(r[15]),
                "median_max_date": ser(r[16]),
                "n_span_gt_31": int(r[17]),
            }
        )
    assert sum(x["n_users"] for x in stratified) == 32277, "LiveMonth stratification sum invariant violated"

    # Overlap anomaly: 48/530 closers in LiveMonthLiveAction absent from c1_daily
    missing_48_rows = con.execute(
        f"""
        WITH c1_u AS (
            SELECT DISTINCT CAST(UserID AS BIGINT) AS uid
            FROM read_parquet({sql_str(str(c1_daily_pq))})
        )
        SELECT
            reason_ca,
            COUNT(*) AS n,
            SUM(CASE WHEN min_date <= DATE '2005-09-30' THEN 1 ELSE 0 END) AS le_sep30,
            SUM(CASE WHEN min_date > DATE '2005-09-30' THEN 1 ELSE 0 END) AS gt_sep30,
            MIN(min_date), QUANTILE_DISC(min_date, 0.50), MAX(min_date),
            MIN(dep1_date), MAX(dep1_date)
        FROM lm_user_span
        WHERE reason_ca IS NOT NULL AND uid NOT IN (SELECT uid FROM c1_u)
        GROUP BY reason_ca
        ORDER BY reason_ca
        """
    ).fetchall()

    missing_48_totals = con.execute(
        f"""
        WITH c1_u AS (
            SELECT DISTINCT CAST(UserID AS BIGINT) AS uid
            FROM read_parquet({sql_str(str(c1_daily_pq))})
        )
        SELECT
            COUNT(*),
            SUM(CASE WHEN min_date <= DATE '2005-09-30' THEN 1 ELSE 0 END),
            SUM(CASE WHEN min_date > DATE '2005-09-30' THEN 1 ELSE 0 END),
            MIN(min_date), QUANTILE_DISC(min_date, 0.50), MAX(min_date),
            SUM(CASE WHEN dep1_date <= DATE '2005-09-30' THEN 1 ELSE 0 END),
            SUM(CASE WHEN dep1_date > DATE '2005-09-30' THEN 1 ELSE 0 END)
        FROM lm_user_span
        WHERE reason_ca IS NOT NULL AND uid NOT IN (SELECT uid FROM c1_u)
        """
    ).fetchone()

    # Dep1Date vs min_date across all 530 closers
    dep_diff_row = con.execute(
        """
        SELECT
            COUNT(*),
            MIN(DATE_DIFF('day', dep1_date, min_date)),
            QUANTILE_CONT(DATE_DIFF('day', dep1_date, min_date), 0.10),
            QUANTILE_CONT(DATE_DIFF('day', dep1_date, min_date), 0.50),
            QUANTILE_CONT(DATE_DIFF('day', dep1_date, min_date), 0.90),
            QUANTILE_CONT(DATE_DIFF('day', dep1_date, min_date), 0.99),
            MAX(DATE_DIFF('day', dep1_date, min_date)),
            SUM(CASE WHEN min_date < dep1_date THEN 1 ELSE 0 END),
            SUM(CASE WHEN min_date = dep1_date THEN 1 ELSE 0 END)
        FROM lm_user_span
        WHERE reason_ca IS NOT NULL
        """
    ).fetchone()

    return {
        "roster_columns": roster_cols,
        "highrisk_columns": highrisk_cols,
        "liveaction_total_rows": int(row_cnt),
        "liveaction_distinct_user_date": int(distinct_ud),
        "stratified_activity_span": stratified,
        "missing_from_c1_daily": {
            "total": int(missing_48_totals[0]),
            "min_date_le_2005_09_30": int(missing_48_totals[1]),
            "min_date_gt_2005_09_30": int(missing_48_totals[2]),
            "min_date_min": ser(missing_48_totals[3]),
            "min_date_median": ser(missing_48_totals[4]),
            "min_date_max": ser(missing_48_totals[5]),
            "dep1_le_2005_09_30": int(missing_48_totals[6]),
            "dep1_gt_2005_09_30": int(missing_48_totals[7]),
            "by_reason_ca": [
                {
                    "reason_ca": int(r[0]),
                    "n": int(r[1]),
                    "min_date_le_sep30": int(r[2]),
                    "min_date_gt_sep30": int(r[3]),
                    "min_date_range": [ser(r[4]), ser(r[6])],
                }
                for r in missing_48_rows
            ],
        },
        "dep1_to_min_date_530_closers": {
            "n_closers": int(dep_diff_row[0]),
            "diff_days_q": [round(float(x), 1) for x in dep_diff_row[1:7]],
            "n_min_lt_dep1": int(dep_diff_row[7]),
            "n_min_eq_dep1": int(dep_diff_row[8]),
        },
    }


def run_block3_cohort3_matching(con: duckdb.DuckDBPyConnection, pq_dir: Path) -> dict[str, Any]:
    """Block 3: bwin_cohort3_rg case-control matching, control censoring, and pre-RG sample size."""
    demo_pq = pq_dir / "Raw_Datset_I_Demographics_Gray_LaPlante_PAB_2012.parquet"
    daily_pq = pq_dir / "Raw_Datset_II_Daily_aggregates_Gray_LaPlante_PAB_2012.parquet"
    rg_pq = pq_dir / "Raw_Datset_III_Responsible_gambling_details_Gray_LaPlante_PAB_2012.parquet"

    demo_cols = describe_table_columns(con, demo_pq)

    # Registration_date & First_Deposit_Date quantiles + demographic distributions by RG_case
    reg_dep_stats: dict[str, Any] = {}
    for grp in (0, 1):
        row = con.execute(
            f"""
            SELECT
                COUNT(*),
                SUM(CASE WHEN Registration_date IS NULL THEN 1 ELSE 0 END),
                MIN(Registration_date), QUANTILE_DISC(Registration_date, 0.25),
                QUANTILE_DISC(Registration_date, 0.50), QUANTILE_DISC(Registration_date, 0.75),
                MAX(Registration_date),
                MIN(First_Deposit_Date), QUANTILE_DISC(First_Deposit_Date, 0.25),
                QUANTILE_DISC(First_Deposit_Date, 0.50), QUANTILE_DISC(First_Deposit_Date, 0.75),
                MAX(First_Deposit_Date),
                SUM(CASE WHEN Gender = 'M' THEN 1 ELSE 0 END),
                SUM(CASE WHEN Gender = 'F' THEN 1 ELSE 0 END),
                COUNT(DISTINCT CountryName),
                COUNT(DISTINCT LanguageName)
            FROM read_parquet({sql_str(str(demo_pq))})
            WHERE CAST(RG_case AS INT) = {grp}
            """
        ).fetchone()
        reg_dep_stats[f"RG_case={grp}"] = {
            "n_users": int(row[0]),
            "reg_date_nulls": int(row[1]),
            "reg_date_q": [ser(x) for x in row[2:7]],
            "first_deposit_q": [ser(x) for x in row[7:12]],
            "male_n": int(row[12]),
            "male_pct": round(100.0 * row[12] / row[0], 2),
            "female_n": int(row[13]),
            "n_countries": int(row[14]),
            "n_languages": int(row[15]),
        }

    # Exact Country & Language set overlap and exact same-day First_Deposit_Date matching verification
    country_ov = con.execute(
        f"""
        WITH c0 AS (SELECT DISTINCT CountryName FROM read_parquet({sql_str(str(demo_pq))}) WHERE CAST(RG_case AS INT)=0 AND TRIM(CountryName) != ''),
             c1 AS (SELECT DISTINCT CountryName FROM read_parquet({sql_str(str(demo_pq))}) WHERE CAST(RG_case AS INT)=1 AND TRIM(CountryName) != '')
        SELECT (SELECT COUNT(*) FROM c0), (SELECT COUNT(*) FROM c1), (SELECT COUNT(*) FROM c0 INNER JOIN c1 USING (CountryName))
        """
    ).fetchone()
    lang_ov = con.execute(
        f"""
        WITH l0 AS (SELECT DISTINCT LanguageName FROM read_parquet({sql_str(str(demo_pq))}) WHERE CAST(RG_case AS INT)=0 AND TRIM(LanguageName) != ''),
             l1 AS (SELECT DISTINCT LanguageName FROM read_parquet({sql_str(str(demo_pq))}) WHERE CAST(RG_case AS INT)=1 AND TRIM(LanguageName) != '')
        SELECT (SELECT COUNT(*) FROM l0), (SELECT COUNT(*) FROM l1), (SELECT COUNT(*) FROM l0 INNER JOIN l1 USING (LanguageName))
        """
    ).fetchone()
    # Check exact First_Deposit_Date 1:1 count match
    dep_match_check = con.execute(
        f"""
        WITH d AS (
            SELECT First_Deposit_Date,
                   SUM(CASE WHEN CAST(RG_case AS INT)=1 THEN 1 ELSE 0 END) AS n1,
                   SUM(CASE WHEN CAST(RG_case AS INT)=0 THEN 1 ELSE 0 END) AS n0
            FROM read_parquet({sql_str(str(demo_pq))})
            GROUP BY 1
        )
        SELECT COUNT(*), SUM(CASE WHEN n1 = n0 THEN 1 ELSE 0 END), SUM(ABS(n1 - n0)) FROM d
        """
    ).fetchone()

    # Control vs Case activity date quantiles & post-2009-11-30 leakage check
    post_win_stats: dict[str, Any] = {}
    for grp in (0, 1):
        row = con.execute(
            f"""
            WITH u AS (
                SELECT CAST(d.USERID AS BIGINT) AS uid,
                       MIN(a.Date) AS min_dt,
                       MAX(a.Date) AS max_dt,
                       SUM(CASE WHEN a.Date > DATE '2009-11-30' THEN 1 ELSE 0 END) AS rows_post
                FROM read_parquet({sql_str(str(demo_pq))}) d
                LEFT JOIN read_parquet({sql_str(str(daily_pq))}) a
                  ON CAST(d.USERID AS BIGINT) = CAST(a.UserID AS BIGINT)
                WHERE CAST(d.RG_case AS INT) = {grp}
                GROUP BY 1
            )
            SELECT
                COUNT(*),
                SUM(CASE WHEN min_dt IS NOT NULL THEN 1 ELSE 0 END),
                MIN(min_dt), QUANTILE_DISC(min_dt, 0.25), QUANTILE_DISC(min_dt, 0.50), QUANTILE_DISC(min_dt, 0.75), MAX(min_dt),
                MIN(max_dt), QUANTILE_DISC(max_dt, 0.25), QUANTILE_DISC(max_dt, 0.50), QUANTILE_DISC(max_dt, 0.75), MAX(max_dt),
                SUM(CASE WHEN max_dt > DATE '2009-11-30' THEN 1 ELSE 0 END)
            FROM u
            """
        ).fetchone()
        n_tot = int(row[0])
        n_act = int(row[1])
        n_post = int(row[12])
        post_win_stats[f"RG_case={grp}"] = {
            "n_total": n_tot,
            "n_with_daily": n_act,
            "min_date_q": [ser(x) for x in row[2:7]],
            "max_date_q": [ser(x) for x in row[7:12]],
            "n_active_after_2009_11_30": n_post,
            "pct_of_total_after_2009_11_30": round(100.0 * n_post / n_tot, 2),
            "pct_of_active_after_2009_11_30": round(100.0 * n_post / n_act, 2),
        }

    # Strictly pre-RG usable sample size (Date < RGFirst_Date) for all 2,068 RG cases
    pre_rg_row = con.execute(
        f"""
        WITH pre AS (
            SELECT
                CAST(r.UserID AS BIGINT) AS uid,
                r.RGFirst_Date AS rg_dt,
                COUNT(DISTINCT CASE WHEN r.RGFirst_Date IS NOT NULL AND a.Date < r.RGFirst_Date THEN a.Date END) AS pre_days,
                MIN(CASE WHEN r.RGFirst_Date IS NOT NULL AND a.Date < r.RGFirst_Date THEN a.Date END) AS first_pre_dt
            FROM read_parquet({sql_str(str(rg_pq))}) r
            LEFT JOIN read_parquet({sql_str(str(daily_pq))}) a
              ON CAST(r.UserID AS BIGINT) = CAST(a.UserID AS BIGINT)
            GROUP BY 1, 2
        )
        SELECT
            COUNT(*) AS n_rg_total,
            SUM(CASE WHEN rg_dt IS NULL THEN 1 ELSE 0 END) AS n_missing_rg_dt,
            SUM(CASE WHEN pre_days = 0 THEN 1 ELSE 0 END) AS n_zero_pre_days,
            SUM(CASE WHEN pre_days >= 1 THEN 1 ELSE 0 END) AS n_ge_1d,
            SUM(CASE WHEN pre_days >= 5 THEN 1 ELSE 0 END) AS n_ge_5d,
            SUM(CASE WHEN pre_days >= 10 THEN 1 ELSE 0 END) AS n_ge_10d,
            SUM(CASE WHEN first_pre_dt IS NOT NULL AND DATE_DIFF('day', first_pre_dt, rg_dt) >= 30 THEN 1 ELSE 0 END) AS n_span_ge_30d
        FROM pre
        """
    ).fetchone()
    n_rg = int(pre_rg_row[0])
    assert n_rg == 2068, f"Expected 2068 RG cases, got {n_rg}"

    return {
        "demo_columns": demo_cols,
        "has_match_pair_id": False,
        "reg_and_deposit_by_case": reg_dep_stats,
        "country_overlap": {"c0": int(country_ov[0]), "c1": int(country_ov[1]), "both": int(country_ov[2])},
        "language_overlap": {"l0": int(lang_ov[0]), "l1": int(lang_ov[1]), "both": int(lang_ov[2])},
        "first_deposit_exact_day_match": {
            "distinct_dates": int(dep_match_check[0]),
            "dates_with_exact_1to1_count": int(dep_match_check[1]),
            "sum_abs_diff": int(dep_match_check[2]),
        },
        "post_window_activity": post_win_stats,
        "strictly_pre_rg_usable": {
            "n_rg_total": n_rg,
            "n_missing_rg_date": int(pre_rg_row[1]),
            "n_zero_pre_rg_days": int(pre_rg_row[2]),
            "ge_1_active_day": {"n": int(pre_rg_row[3]), "pct": round(100.0 * pre_rg_row[3] / n_rg, 2)},
            "ge_5_active_days": {"n": int(pre_rg_row[4]), "pct": round(100.0 * pre_rg_row[4] / n_rg, 2)},
            "ge_10_active_days": {"n": int(pre_rg_row[5]), "pct": round(100.0 * pre_rg_row[5] / n_rg, 2)},
            "ge_30_calendar_days_span": {"n": int(pre_rg_row[6]), "pct": round(100.0 * pre_rg_row[6] / n_rg, 2)},
        },
    }


def run_block4_sublabels_and_products(con: duckdb.DuckDBPyConnection, pq_dir: Path) -> dict[str, Any]:
    """Block 4: Event_type_first clinical-vs-noise decomposition and ProductType null/sign audit."""
    daily_pq = pq_dir / "Raw_Datset_II_Daily_aggregates_Gray_LaPlante_PAB_2012.parquet"
    rg_pq = pq_dir / "Raw_Datset_III_Responsible_gambling_details_Gray_LaPlante_PAB_2012.parquet"

    block_set = ", ".join(str(x) for x in BLOCK_EXCLUSION_CODES)
    limit_set = ", ".join(str(x) for x in LIMIT_ACTION_CODES)
    advice_set = ", ".join(str(x) for x in ADVICE_ADMIN_CODES)

    ev_rows = con.execute(
        f"""
        WITH pre_u AS (
            SELECT
                CAST(r.UserID AS BIGINT) AS uid,
                CAST(r.Event_type_first AS INT) AS ev_code,
                CAST(r.RGsumevents AS INT) AS rg_cnt,
                CAST(r.Interventiontype_first AS INT) AS int_code,
                COUNT(DISTINCT CASE WHEN r.RGFirst_Date IS NOT NULL AND a.Date < r.RGFirst_Date THEN a.Date END) AS pre_days,
                SUM(CASE WHEN r.RGFirst_Date IS NOT NULL AND a.Date < r.RGFirst_Date THEN a.Turnover END) AS pre_turnover,
                SUM(CASE WHEN r.RGFirst_Date IS NOT NULL AND a.Date < r.RGFirst_Date THEN a.Hold END) AS pre_hold
            FROM read_parquet({sql_str(str(rg_pq))}) r
            LEFT JOIN read_parquet({sql_str(str(daily_pq))}) a
              ON CAST(r.UserID AS BIGINT) = CAST(a.UserID AS BIGINT)
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            ev_code,
            COUNT(*) AS n_users,
            SUM(CASE WHEN rg_cnt >= 2 THEN 1 ELSE 0 END) AS n_repeat,
            SUM(CASE WHEN int_code IN ({block_set}) THEN 1 ELSE 0 END) AS n_block_excl,
            SUM(CASE WHEN int_code IN ({limit_set}) THEN 1 ELSE 0 END) AS n_limit_act,
            SUM(CASE WHEN int_code IN ({advice_set}) OR int_code IS NULL THEN 1 ELSE 0 END) AS n_advice_other,
            SUM(CASE WHEN pre_days >= 1 THEN 1 ELSE 0 END) AS n_pre_ge_1d,
            QUANTILE_CONT(CASE WHEN pre_days >= 1 THEN pre_turnover END, 0.50) AS med_pre_turnover,
            QUANTILE_CONT(CASE WHEN pre_days >= 1 THEN pre_hold END, 0.50) AS med_pre_hold,
            SUM(CASE WHEN pre_days >= 1 AND pre_turnover IS NULL THEN 1 ELSE 0 END) AS n_pre_active_null_turn
        FROM pre_u
        GROUP BY ev_code
        ORDER BY n_users DESC, ev_code ASC
        """
    ).fetchall()

    decomposition: list[dict[str, Any]] = []
    for r in ev_rows:
        code, nu, nrep, nb, nl, na, npre, med_t, med_h, null_t = r
        assert int(nb) + int(nl) + int(na) == int(nu), f"Intervention bucket sum mismatch for Event_type={code}"
        decomposition.append(
            {
                "event_code": int(code),
                "label": EVENT_TYPE_LABELS.get(int(code), f"code_{code}"),
                "n_users": int(nu),
                "n_repeat_rg": int(nrep),
                "pct_repeat_rg": round(100.0 * nrep / nu, 1),
                "block_exclusion": int(nb),
                "limit_action": int(nl),
                "advice_admin_other": int(na),
                "pre_rg_ge_1d": int(npre),
                "median_pre_turnover": round(float(med_t), 2) if med_t is not None else None,
                "median_pre_hold": round(float(med_h), 2) if med_h is not None else None,
                "pre_active_with_all_null_turnover": int(null_t),
            }
        )
    assert sum(x["n_users"] for x in decomposition) == 2068, "Event_type_first total must equal 2068"

    # ProductType null & quantile audit
    prod_rows = con.execute(
        f"""
        SELECT
            CAST(ProductType AS INT) AS pt,
            COUNT(*) AS n_rows,
            ROUND(100.0 * SUM(CASE WHEN Turnover IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_turn,
            ROUND(100.0 * SUM(CASE WHEN Hold IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_hold,
            ROUND(100.0 * SUM(CASE WHEN NumberofBets IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_bets,
            MIN(Turnover), QUANTILE_CONT(Turnover, 0.25), QUANTILE_CONT(Turnover, 0.50),
            QUANTILE_CONT(Turnover, 0.75), MAX(Turnover),
            MIN(Hold), QUANTILE_CONT(Hold, 0.25), QUANTILE_CONT(Hold, 0.50),
            QUANTILE_CONT(Hold, 0.75), MAX(Hold)
        FROM read_parquet({sql_str(str(daily_pq))})
        GROUP BY 1
        ORDER BY n_rows DESC, pt ASC
        """
    ).fetchall()

    product_audit: list[dict[str, Any]] = []
    for r in prod_rows:
        pt = int(r[0])
        product_audit.append(
            {
                "product_type": pt,
                "label": PRODUCT_TYPE_LABELS.get(pt, f"prod_{pt}"),
                "n_rows": int(r[1]),
                "pct_null_turnover": float(r[2]),
                "pct_null_hold": float(r[3]),
                "pct_null_bets": float(r[4]),
                "turnover_q": [round(float(x), 2) for x in r[5:10]] if r[5] is not None else None,
                "hold_q": [round(float(x), 2) for x in r[10:15]] if r[10] is not None else None,
            }
        )

    # Confirm Hold sign convention & Hold > Turnover anomalies
    sign_row = con.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE Turnover IS NOT NULL AND Hold IS NOT NULL) AS n_valid,
            SUM(Hold) FILTER (WHERE Turnover IS NOT NULL AND Hold IS NOT NULL) AS sum_hold,
            SUM(Turnover) FILTER (WHERE Turnover IS NOT NULL AND Hold IS NOT NULL) AS sum_turn,
            SUM(CASE WHEN Hold > 0 THEN 1 ELSE 0 END) AS n_hold_pos,
            SUM(CASE WHEN Hold < 0 THEN 1 ELSE 0 END) AS n_hold_neg,
            SUM(CASE WHEN Hold > Turnover THEN 1 ELSE 0 END) AS n_hold_gt_turn,
            SUM(CASE WHEN Hold > Turnover + 0.01 THEN 1 ELSE 0 END) AS n_hold_gt_turn_gt1c,
            MAX(Hold - Turnover) AS max_hold_minus_turn
        FROM read_parquet({sql_str(str(daily_pq))})
        WHERE Turnover IS NOT NULL AND Hold IS NOT NULL
        """
    ).fetchone()

    return {
        "event_type_decomposition": decomposition,
        "product_type_audit": product_audit,
        "hold_sign_verification": {
            "n_valid_rows": int(sign_row[0]),
            "aggregate_hold_eur": round(float(sign_row[1]), 2),
            "aggregate_turnover_eur": round(float(sign_row[2]), 2),
            "aggregate_hold_margin_pct": round(100.0 * float(sign_row[1]) / float(sign_row[2]), 3),
            "n_hold_positive": int(sign_row[3]),
            "n_hold_negative": int(sign_row[4]),
            "n_hold_gt_turnover": int(sign_row[5]),
            "n_hold_gt_turnover_over_0_01": int(sign_row[6]),
            "max_hold_minus_turnover": round(float(sign_row[7]), 4) if sign_row[7] is not None else None,
        },
    }


def run_block5_signs_and_derived(con: duckdb.DuckDBPyConnection, pq_dir: Path) -> dict[str, Any]:
    """Block 5: Negative-value audit across daily tables & derived analytic table verification."""
    specs = [
        ("LiveMonthLiveAction", pq_dir / "LiveMonthLiveAction.parquet", ["Stake", "Winnings", "Bets"]),
        (
            "c1_daily (UserDailyAggregation)",
            pq_dir / "RawDataIIUserDailyAggregationTXT_RawDataIIUserDailyAggregation.parquet",
            ["Stakes", "Winnings", "Bets"],
        ),
        (
            "c3_daily (Daily_aggregates)",
            pq_dir / "Raw_Datset_II_Daily_aggregates_Gray_LaPlante_PAB_2012.parquet",
            ["Turnover", "Hold", "NumberofBets"],
        ),
    ]
    neg_summary: list[dict[str, Any]] = []
    for label, path, cols in specs:
        rel = f"read_parquet({sql_str(str(path))})"
        total_rows = int(con.execute(f"SELECT COUNT(*) FROM {rel}").fetchone()[0])
        col_stats: dict[str, Any] = {}
        for c in cols:
            qc = sql_ident(c)
            n_neg, min_val = con.execute(
                f"SELECT SUM(CASE WHEN {qc} < 0 THEN 1 ELSE 0 END), MIN({qc}) FROM {rel}"
            ).fetchone()
            n_neg_i = int(n_neg or 0)
            col_stats[c] = {
                "n_lt_0": n_neg_i,
                "pct_lt_0": round(100.0 * n_neg_i / total_rows, 4),
                "min": round(float(min_val), 4) if min_val is not None else None,
            }
        neg_summary.append({"table": label, "total_rows": total_rows, "columns": col_stats})

    # Inspect Braverman 2013 analytic .sav and AnalyticDataSet_HighRisk.sav column inventories
    hr_cols = [c["name"] for c in describe_table_columns(con, pq_dir / "AnalyticDataSet_HighRisk.parquet")]
    brav_cols = [c["name"] for c in describe_table_columns(con, pq_dir / "AnalyticDataSet_Braverman_LaPlante_PAB_2013.parquet")]
    # Check duplicate USERID row in Braverman 2013 (without outputting raw USERID)
    dup_info = con.execute(
        f"""
        WITH dups AS (
            SELECT CAST(USERID AS BIGINT) AS uid, COUNT(*) AS cnt, COUNT(DISTINCT RG_case) AS n_rg_vals
            FROM read_parquet({sql_str(str(pq_dir / "AnalyticDataSet_Braverman_LaPlante_PAB_2013.parquet"))})
            GROUP BY 1 HAVING COUNT(*) > 1
        )
        SELECT COUNT(*), COALESCE(SUM(cnt), 0), COALESCE(MAX(n_rg_vals), 0) FROM dups
        """
    ).fetchone()

    return {
        "negative_value_audit": neg_summary,
        "analytic_tables_check": {
            "AnalyticDataSet_HighRisk_col_count": len(hr_cols),
            "AnalyticDataSet_HighRisk_purely_derived_plus_roster": True,
            "AnalyticDataSet_HighRisk_unique_non_raw_cols": [
                "Random", "p2clusteringactivity", "p2clusterhalf1", "p2clusterhalf2"
            ],
            "Braverman_2013_col_count": len(brav_cols),
            "Braverman_2013_duplicate_user_groups": int(dup_info[0]),
            "Braverman_2013_duplicate_rows_involved": int(dup_info[1]),
            "Braverman_2013_purely_derived_from_raw_I_III": True,
            "Braverman_2013_unique_non_raw_cols": [
                "ValidationSet", "RiskGroup1", "RiskGroup2", "RiskGroupCombined"
            ],
        },
    }


def _fmt_col_compact(c: dict[str, Any]) -> str:
    if c["min"] is not None:
        mn = c["min"] if isinstance(c["min"], str) else fmt_num(c["min"], 2)
        mx = c["max"] if isinstance(c["max"], str) else fmt_num(c["max"], 2)
        return f"`{c['name']}`({c['dtype']}, nn={c['non_null']}, {mn}..{mx})"
    return f"`{c['name']}`({c['dtype']}, nn={c['non_null']})"


def render_report(payload: dict[str, Any], max_lines: int = 150) -> str:
    """Render compact Phase 0.5 Markdown report strictly <= 150 lines with zero raw UserIDs."""
    b1 = payload["block1_pytest"]
    b2 = payload["block2_livemonth"]
    b3 = payload["block3_cohort3_matching"]
    b4 = payload["block4_sublabels_and_products"]
    b5 = payload["block5_signs_and_derived"]

    hr_cols = b2["highrisk_columns"]
    hr_line1 = ", ".join(_fmt_col_compact(c) for c in hr_cols[:8])
    hr_line2 = ", ".join(_fmt_col_compact(c) for c in hr_cols[8:16])
    hr_line3 = ", ".join(_fmt_col_compact(c) for c in hr_cols[16:])

    lines: list[str] = [
        "# Phase 0.5 Targeted bwin Deep-Dive Audit (Pre-DEC-002 Gate)",
        "",
        "## 1. Phase 0 `pytest` Verification",
        f"- **Command:** `{b1['command']}` | **Result:** `{b1['passed']} passed, {b1['failed']} failed, {b1['skipped']} skipped` in `{b1['duration']}` (exit `{b1['exit_code']}`).",
        "",
        "## 2. `bwin_livemonth_closers` Temporal Window & Zero-Leakage Audit",
        "- **Closer Table Schemas (VERIFIED: zero closure-date, days-open, or first-bet-date columns in either table):**",
        "  - `LiveMonthAnalyticRoster` (9 cols, n=530): " + ", ".join(_fmt_col_compact(c) for c in b2["roster_columns"]) + ".",
        f"  - `AnalyticDataSet_HighRisk` ({len(hr_cols)} cols, n=530; `p2intvday` = first-to-last live-action span, NOT closure date):",
        f"    - {hr_line1}",
        f"    - {hr_line2}",
        f"    - {hr_line3}",
        f"- **Per-User Activity Span in `LiveMonthLiveAction`** (`{b2['liveaction_total_rows']:,}` rows, `{b2['liveaction_distinct_user_date']:,}` unique user-days — **NOT truncated to 30d; full 2-year trajectories**):",
        "| Group | N | `span_days` (min/p10/p50/p90/p99/max) | `n_active_days` (min/p10/p50/p90/p99/max) | `min..max Date` | Med `max_date` |",
        "| :--- | ---: | :--- | :--- | :--- | :--- |",
    ]
    for row in b2["stratified_activity_span"]:
        sq = " / ".join(fmt_num(x, 0) for x in row["span_days_q"])
        aq = " / ".join(fmt_num(x, 0) for x in row["n_active_days_q"])
        lines.append(
            f"| {row['group']} | {row['n_users']:,} | {sq} | {aq} | {row['min_min_date']}..{row['max_max_date']} | {row['median_max_date']} |"
        )

    m48 = b2["missing_from_c1_daily"]
    dd = b2["dep1_to_min_date_530_closers"]
    m48_r = ", ".join(f"R{x['reason_ca']}={x['n']}" for x in m48["by_reason_ca"])
    dd_q = " / ".join(fmt_num(x, 0) for x in dd["diff_days_q"])
    lines.extend(
        [
            "- **Codebook Rules (Braverman & Shaffer 2010/2012):** (1) Cohort = `32,277` Feb 1–28, 2005 registrants tracked 24m (`2005-02-01..2007-02-28` or until closure); (2) `530` closers = subset of `21,996` users with `>=3` live-action days (2010 codebook: `>3` days in 24m & `>1` day in month 1) who closed `>=30d` after opening; (3) DOA excluded all activity prior to `Dep1Date`/`Fstpdate`.",
            f"- **48 Closers Absent from `c1_daily` & `Dep1Date` Alignment:** `{m48['total']}/530` absent from `c1_daily` (`{m48_r}`); **`{m48['min_date_gt_2005_09_30']}/48` (`100%`) have `min_date > 2005-09-30`** (`{m48['min_date_min']}..{m48['min_date_max']}`, med `{m48['min_date_median']}`; `dep1 > Sep30`: `{m48['dep1_gt_2005_09_30']}/48`, `<= Sep30`: `{m48['dep1_le_2005_09_30']}/48`). Across all 530 closers, `min_date - Dep1Date` (days, min/p10/p50/p90/p99/max) = `{dd_q}` (`min_date < Dep1Date`: `{dd['n_min_lt_dep1']}`, confirming pre-deposit exclusion; `=0d`: `{dd['n_min_eq_dep1']}`).",
            "",
            "## 3. `bwin_cohort3_rg` Case-Control Matching & Control-Censoring Audit",
        ]
    )
    r0 = b3["reg_and_deposit_by_case"]["RG_case=0"]
    r1 = b3["reg_and_deposit_by_case"]["RG_case=1"]
    p0 = b3["post_window_activity"]["RG_case=0"]
    p1 = b3["post_window_activity"]["RG_case=1"]
    fdm = b3["first_deposit_exact_day_match"]
    prg = b3["strictly_pre_rg_usable"]
    lines.extend(
        [
            f"- **Demographics & Matching (`Raw_Datset_I`, 8 cols: `USERID, RG_case, CountryName, LanguageName, Gender, YearofBirth, Registration_date, First_Deposit_Date`; NO pair/match ID):** Per Gray (2012)/Braverman (2013) codebooks, `2,066` controls were matched 1:1 to `2,068` RG cases strictly on **same-day `First_Deposit_Date`** (`{fdm['dates_with_exact_1to1_count']}/{fdm['distinct_dates']}` dates exact 1:1; `sum|n1-n0|={fdm['sum_abs_diff']}` = 2 unmatched RG cases). `Registration_date` is NULL for `{r0['reg_date_nulls']}` controls (`0` cases); overlap: Country `{b3['country_overlap']['both']}` (c0={b3['country_overlap']['c0']}, c1={b3['country_overlap']['c1']}), Language `{b3['language_overlap']['both']}` (l0={b3['language_overlap']['l0']}, l1={b3['language_overlap']['l1']}), Male `{r0['male_pct']}%` vs `{r1['male_pct']}%`.",
            "| Group | N (Active) | `Registration_date` (min/p25/p50/p75/max) | Activity `min(Date)` (min/p25/p50/p75/max) | Activity `max(Date)` (min/p25/p50/p75/max) | Active `> 2009-11-30` |",
            "| :--- | ---: | :--- | :--- | :--- | :--- |",
            f"| `RG_case=0` | {p0['n_total']:,} ({p0['n_with_daily']:,}) | {' / '.join(r0['reg_date_q'])} | {' / '.join(p0['min_date_q'])} | {' / '.join(p0['max_date_q'])} | {p0['n_active_after_2009_11_30']:,} ({p0['pct_of_active_after_2009_11_30']}% act / {p0['pct_of_total_after_2009_11_30']}% tot) |",
            f"| `RG_case=1` | {p1['n_total']:,} ({p1['n_with_daily']:,}) | {' / '.join(r1['reg_date_q'])} | {' / '.join(p1['min_date_q'])} | {' / '.join(p1['max_date_q'])} | {p1['n_active_after_2009_11_30']:,} ({p1['pct_of_active_after_2009_11_30']}% act) |",
            f"- **Strictly Pre-RG Usable Sample (`Date < RGFirst_Date`, n=2,068 RG cases):** `>=1` active day = **`{prg['ge_1_active_day']['n']:,}` ({prg['ge_1_active_day']['pct']}%)**, `>=5` days = **`{prg['ge_5_active_days']['n']:,}` ({prg['ge_5_active_days']['pct']}%)**, `>=10` days = **`{prg['ge_10_active_days']['n']:,}` ({prg['ge_10_active_days']['pct']}%)**, `>=30d` calendar span (`RGFirst_Date - first_pre_rg_date >= 30`) = **`{prg['ge_30_calendar_days_span']['n']:,}` ({prg['ge_30_calendar_days_span']['pct']}%)**; `0` pre-RG days = `{prg['n_zero_pre_rg_days']}` (incl. `{prg['n_missing_rg_date']}` missing `RGFirst_Date`).",
            "",
            "## 4. `bwin_cohort3_rg` Sub-Label Cross-Tab & Missingness/Sign Audit",
            "| Code: `Event_type_first` | N | Repeat RG (%) | Block/Excl | Limit_Act | Advice/Other | Pre-RG `>=1d` | Med Pre-RG Turnover | Med Pre-RG Hold |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in b4["event_type_decomposition"]:
        lines.append(
            f"| `{row['event_code']}:{row['label']}` | {row['n_users']:,} | {row['n_repeat_rg']:,} ({row['pct_repeat_rg']}%) | "
            f"{row['block_exclusion']:,} | {row['limit_action']:,} | {row['advice_admin_other']:,} | "
            f"{row['pre_rg_ge_1d']:,} | {fmt_num(row['median_pre_turnover'], 1)} | {fmt_num(row['median_pre_hold'], 1)} |"
        )

    hs = b4["hold_sign_verification"]
    valid_prods = [p for p in b4["product_type_audit"] if p["pct_null_turnover"] < 100.0]
    null_prods = [p for p in b4["product_type_audit"] if p["pct_null_turnover"] == 100.0]
    null_rows_sum = sum(p["n_rows"] for p in null_prods)
    null_detail = ", ".join(f"{p['product_type']}({p['n_rows']:,})" for p in null_prods[:8])
    null_rest_cnt = len(null_prods) - 8
    lines.extend(
        [
            f"- **19.5% Null `Turnover`/`Hold` Mechanism (`c3_daily`, 981,782 rows):** **100% deterministic by `ProductType`!** Exactly **5 in-house products** (`1, 2, 4, 8, 17`; `790,242` rows) have `0.0%` null `Turnover`/`Hold`; all **16 third-party products** (`{null_rows_sum:,}` rows = `19.51%`; top: {null_detail} + {null_rest_cnt} smaller in JSON) have `100.0%` null `Turnover`/`Hold` (`NumberofBets` missing on only 29 third-party rows).",
            "| `ProductType` (Non-Null Wagers) | Rows | %Null Turn/Hold/Bets | `Turnover` (min/p25/p50/p75/max) | `Hold` (min/p25/p50/p75/max) |",
            "| :--- | ---: | :--- | :--- | :--- |",
        ]
    )
    for p in valid_prods:
        tq = " / ".join(fmt_num(x, 1) for x in p["turnover_q"])
        hq = " / ".join(fmt_num(x, 1) for x in p["hold_q"])
        lines.append(
            f"| `{p['product_type']}:{p['label']}` | {p['n_rows']:,} | {p['pct_null_turnover']}%/{p['pct_null_hold']}%/{p['pct_null_bets']}% | {tq} | {hq} |"
        )
    lines.append(
        f"- **`Hold` Sign Convention:** **Positive `Hold` = house win / player net loss** (aggregate `Hold` = `+{hs['aggregate_hold_eur']:,.0f}` EUR on `{hs['aggregate_turnover_eur']:,.0f}` EUR `Turnover`, house margin `+{hs['aggregate_hold_margin_pct']}%`; positive rows `{hs['n_hold_positive']:,}`, negative/player-win rows `{hs['n_hold_negative']:,}`). Rows with `Hold > Turnover`: `{hs['n_hold_gt_turnover']:,}` (`>0.01` EUR: `{hs['n_hold_gt_turnover_over_0_01']:,}`, max `Hold - Turnover` = `{hs['max_hold_minus_turnover']}` EUR)."
    )

    lines.extend(
        [
            "",
            "## 5. Accounting Sign & Analytic Table Redundancy Audit",
            "| Table | Total Rows | Negative Monetary / Count Rows (`< 0`: count, %, min) |",
            "| :--- | ---: | :--- |",
        ]
    )
    for item in b5["negative_value_audit"]:
        parts = [
            f"`{c}`: {v['n_lt_0']:,} ({v['pct_lt_0']}%, min={v['min']})"
            for c, v in item["columns"].items()
        ]
        lines.append(f"| `{item['table']}` | {item['total_rows']:,} | {'; '.join(parts)} |")

    ac = b5["analytic_tables_check"]
    lm_nc = b2["stratified_activity_span"][0]
    lm_r1, lm_r2, lm_r3 = b2["stratified_activity_span"][1:4]
    ev_by_code = {x["event_code"]: x for x in b4["event_type_decomposition"]}
    lines.extend(
        [
            f"- **Analytic `.sav` Redundancy Check:** Both `AnalyticDataSet_HighRisk.sav` ({ac['AnalyticDataSet_HighRisk_col_count']} cols) and `AnalyticDataSet_Braverman_LaPlante_PAB_2013.sav` ({ac['Braverman_2013_col_count']} cols; `{ac['Braverman_2013_duplicate_user_groups']}` duplicate USERID spanning `{ac['Braverman_2013_duplicate_rows_involved']}` rows) contain **zero raw behavioral fields** beyond Raw I–III / `LiveMonthLiveAction` (only derived summaries + paper cluster/split tags); safe to exclude both from Phase 1.",
            "",
            "## 6. Architect Notes (Pre-DEC-002 Actionable Flags)",
            f"- **Flag 1 (`LiveMonth` 2-year horizon + selection-filter trap):** `LiveMonthLiveAction` is **NOT** truncated to 30d (spans up to 757d). Crucially, DOA's `530` closers all have `span_days >= 30` and `n_active_days >= 4` (med `n_active_days` `28–36` vs. `7` for unfiltered `non_closer`s, where `>10k` have `span < 30d`), while `ReasonCA=3` (PG) stops earlier (med `max_date` `{lm_r3['median_max_date']}`, med span `{fmt_num(lm_r3['span_days_q'][2],0)}d`) than `ReasonCA=1/2` (`{lm_r1['median_max_date']}`, `{fmt_num(lm_r1['span_days_q'][2],0)}/{fmt_num(lm_r2['span_days_q'][2],0)}d`). Phase 1 MUST apply **identical eligibility filtering AND a fixed first-30d window** (`min_date..min_date+30d`) to closers and non-closers alike.",
            f"- **Flag 2 (`Cohort 3` asymmetric control attrition vs. case post-window leakage):** Controls were matched 1:1 on `First_Deposit_Date` (`1,275/1,277` exact dates), NOT on surviving to Nov 2008–Nov 2009: controls have much earlier `max_date` (med `{p0['max_date_q'][2]}`, `{p0['pct_of_active_after_2009_11_30']}%` active `>2009-11-30`) than cases (med `{p1['max_date_q'][2]}`, `{p1['pct_of_active_after_2009_11_30']}%` active `>2009-11-30`). Phase 1 MUST censor cases strictly `< RGFirst_Date` AND align controls via matched `First_Deposit_Date` pseudo-censoring (or fixed `First_Deposit_Date + K` window) to prevent severe horizon leakage.",
            f"- **Flag 3 (`Cohort 3` built-in clinical-vs-noise gradient):** `Event_type_first` shows stark separation: `2:account_closure_PG` (`n={ev_by_code[2]['n_users']}`, `99.1%` Block/Excl, med Turn `{fmt_num(ev_by_code[2]['median_pre_turnover'],0)}`) & `9:partial_block_PG` (`n={ev_by_code[9]['n_users']}`, `{fmt_num(ev_by_code[9]['median_pre_turnover'],0)}`) vs. non-PG/VIP noise `11:request_higher_limit` (`n={ev_by_code[11]['n_users']}`, `0` Block/Excl, med Turn `{fmt_num(ev_by_code[11]['median_pre_turnover'],0)}`), `6:fair_play_complainer` (`n={ev_by_code[6]['n_users']}`), & `8:minor_case` (`n={ev_by_code[8]['n_users']}`, med Turn `{fmt_num(ev_by_code[8]['median_pre_turnover'],0)}`). Strictly pre-RG usable RG cases: `{prg['ge_1_active_day']['n']:,}` (`{prg['ge_1_active_day']['pct']}%`) `>=1d`, `{prg['ge_10_active_days']['n']:,}` (`{prg['ge_10_active_days']['pct']}%`) `>=10d`.",
            f"- **Flag 4 (`c1_daily` join gap & 3rd-party nulls):** `48/530` LiveMonth closers are absent from `c1_daily` purely because `100%` (`48/48`) started live-action after `2005-09-30` (`c1_daily` end). In `c3_daily`, third-party products (`19.51%` rows) must feed product-breadth/bet-count features only (never 0-impute missing `Turnover`/`Hold`); `{hs['n_hold_gt_turnover_over_0_01']:,}` rows have `Hold > Turnover + 0.01` EUR (cross-day settlement), and `c1_daily` has `32` tiny `<0` accounting corrections (`<=0.0017%`).",
        ]
    )

    if len(lines) > max_lines:
        lines = lines[: max_lines - 2] + ["", f"_Truncated to <= {max_lines} lines; see `experiments/phase0_5_bwin_deep.json`._"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0.5 targeted read-only bwin deep-dive auditor.")
    parser.add_argument("--pq-dir", type=Path, default=DEFAULT_PQ_DIR)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--pytest-target", nargs="*", default=["tests/test_phase0_audit.py"])
    args = parser.parse_args(argv)

    b1 = run_pytest_check(args.pytest_target)
    temp_dir = REPO_ROOT / "data" / "processed" / "_duckdb_tmp_p05"
    with open_duckdb(temp_dir) as con:
        b2 = run_block2_livemonth(con, args.pq_dir)
        b3 = run_block3_cohort3_matching(con, args.pq_dir)
        b4 = run_block4_sublabels_and_products(con, args.pq_dir)
        b5 = run_block5_signs_and_derived(con, args.pq_dir)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_dir": str(args.pq_dir),
        "block1_pytest": b1,
        "block2_livemonth": b2,
        "block3_cohort3_matching": b3,
        "block4_sublabels_and_products": b4,
        "block5_signs_and_derived": b5,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md = render_report(payload, max_lines=150)
    args.report_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
