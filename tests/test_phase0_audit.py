"""Mandatory Phase 0 pytest invariants for repository integrity and src/audit.py."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import audit  # noqa: E402

REQUIRED_REPORT_HEADERS: tuple[str, ...] = (
    "# Phase 0 Schema & Target-Integrity Audit",
    "## 1. Execution Summary",
    "## 2. Table 1 — Raw File & Dataset Inventory",
    "## 3. Table 2 — Schema, Entity Overlap & Date Range Summary",
    "## 4. Table 3 — VSE Prevalence, Repeat-VSE & Post-VSE Leakage Surface",
    "## 5. Table 4 — VSE Tenure Distribution (Dual Definitions)",
    "## 6. Table 5 — Physical Computability Matrix",
    "## 7. STOP-ON-CONFLICT & Architect Sign-Off Items",
)


def test_protected_specs_untouched() -> None:
    """Assert mandatory specs/decision_log.md exists with DEC-001; validate gitignored local specs when present."""
    decision_log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert decision_log_path.exists(), f"Missing mandatory decision log: {decision_log_path}"
    decision_log = decision_log_path.read_text(encoding="utf-8")
    assert len(decision_log.strip()) > 0, f"Protected file is empty: {decision_log_path}"
    assert "DEC-001" in decision_log, "DEC-001 missing from specs/decision_log.md"

    local_only_specs = [
        REPO_ROOT / "GEMINI.md",
        REPO_ROOT / "specs" / "research_spec_v2.md",
    ]
    for path in local_only_specs:
        if path.exists():
            text = path.read_text(encoding="utf-8")
            assert len(text.strip()) > 0, f"Local specification file is empty: {path}"


def test_gitignore_enforces_data_exclusion() -> None:
    """Assert git check-ignore excludes raw/processed data, internal reports, and LaTeX aux while keeping code, JSON logs, and decision log."""
    must_ignore = [
        "data/raw/entain/bets.csv",
        "data/raw/bwin/raw.zip",
        "data/processed/entain.parquet",
        "reports/phase0_schema_audit.md",
        "reports/phase8a_quartile_audit.md",
        "submission_eswa/title_page_eswa.aux",
        "submission_eswa/supplement_eswa.log",
    ]
    must_not_ignore = [
        "src/audit.py",
        "experiments/phase0_schema_full.json",
        "specs/decision_log.md",
        "reports/.gitkeep",
    ]

    for rel in must_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Expected '{rel}' to be gitignored, got exit={res.returncode}"

    for rel in must_not_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 1, f"Expected '{rel}' NOT to be gitignored, got exit={res.returncode}"


def test_audit_empty_raw_dirs(tmp_path: Path) -> None:
    """Running src/audit.py on empty raw dirs must exit 0 and emit NO_DATA_FOUND for all datasets."""
    raw_dir = tmp_path / "data" / "raw"
    for ds in ("entain", "draftkings", "bwin"):
        (raw_dir / ds).mkdir(parents=True, exist_ok=True)
        (raw_dir / ds / ".gitkeep").write_text("", encoding="utf-8")

    staging_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "experiments"
    report_path = tmp_path / "reports" / "phase0_schema_audit.md"

    exit_code = audit.main(
        [
            "--mode",
            "discover",
            "--raw-dir",
            str(raw_dir),
            "--staging-dir",
            str(staging_dir),
            "--out-dir",
            str(out_dir),
            "--report",
            str(report_path),
            "--no-convert",
        ]
    )
    assert exit_code == 0

    json_path = out_dir / "phase0_schema_full.json"
    assert json_path.exists()
    assert report_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for ds in ("entain", "draftkings", "bwin"):
        assert payload["datasets"][ds]["status"] == "NO_DATA_FOUND"

    md = report_path.read_text(encoding="utf-8")
    assert md.count("NO_DATA_FOUND") >= 3
    assert not (staging_dir / "_duckdb_tmp").exists()


def _build_synthetic_dataset(base_dir: Path) -> tuple[Path, Path, Path, Path, list[str]]:
    """Build a multi-format fixture (CSV + zipped CSV + Parquet) covering all 6 tenure buckets."""
    raw_dir = base_dir / "data" / "raw"
    for ds in ("entain", "draftkings", "bwin"):
        (raw_dir / ds).mkdir(parents=True, exist_ok=True)

    entain_dir = raw_dir / "entain"
    secret_uids = [f"SYNTH_SECRET_UID_{i:02d}" for i in range(1, 11)] + ["SYNTH_SECRET_UID_ACTONLY"]

    # 1. Accounts CSV (10 rows, 10 unique users; 1 literal 'NA' missing registration_ts)
    accounts_csv = entain_dir / "accounts.csv"
    accounts_csv.write_text(
        "\n".join(
            [
                "user_id,registration_ts,country",
                "SYNTH_SECRET_UID_01,2024-01-01 00:00:00,UK",
                "SYNTH_SECRET_UID_02,2024-01-01 00:00:00,UK",
                "SYNTH_SECRET_UID_03,2024-01-01 00:00:00,DE",
                "SYNTH_SECRET_UID_04,2024-01-01 00:00:00,UK",
                "SYNTH_SECRET_UID_05,2024-01-01 00:00:00,DE",
                "SYNTH_SECRET_UID_06,2024-01-01 00:00:00,UK",
                "SYNTH_SECRET_UID_07,NA,UK",
                "SYNTH_SECRET_UID_08,2024-01-01 00:00:00,DE",
                "SYNTH_SECRET_UID_09,2024-01-02 00:00:00,UK",
                "SYNTH_SECRET_UID_10,2024-01-03 00:00:00,UK",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Activity zipped CSV (12 rows, 9 unique users: 8 matched + 1 activity-only)
    bets_csv_content = "\n".join(
        [
            "user_id,bet_ts,stake,payout,sport,deposit_amt",
            "SYNTH_SECRET_UID_02,2024-01-02 10:00:00,25.0,0.0,football,50.0",
            "SYNTH_SECRET_UID_03,2024-01-01 12:00:00,10.0,20.0,tennis,20.0",
            "SYNTH_SECRET_UID_04,2024-01-02 00:00:00,30.0,0.0,football,100.0",
            "SYNTH_SECRET_UID_04,2024-01-06 12:00:00,40.0,0.0,basketball,50.0",
            "SYNTH_SECRET_UID_05,2024-01-02 00:00:00,15.0,0.0,football,40.0",
            "SYNTH_SECRET_UID_05,2024-01-10 23:15:00,20.0,50.0,tennis,30.0",
            "SYNTH_SECRET_UID_06,2024-01-02 00:00:00,50.0,0.0,football,200.0",
            "SYNTH_SECRET_UID_06,2024-03-15 00:00:00,60.0,0.0,football,100.0",
            "SYNTH_SECRET_UID_07,2024-01-05 12:00:00,12.0,0.0,tennis,25.0",
            "SYNTH_SECRET_UID_08,2024-01-03 15:00:00,5.0,10.0,football,10.0",
            "SYNTH_SECRET_UID_09,2024-01-04 23:30:00,8.0,0.0,basketball,15.0",
            "SYNTH_SECRET_UID_ACTONLY,2024-01-05 08:00:00,10.0,0.0,football,20.0",
        ]
    ) + "\n"
    bets_zip = entain_dir / "bets_archive.zip"
    with zipfile.ZipFile(bets_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bets.csv", bets_csv_content)
        zf.writestr("README.txt", "Synthetic codebook documentation describing bet variables.\n")

    # 3. VSE events Parquet (9 rows, 7 unique VSE users, 2 repeat VSE users)
    vse_table = pa.table(
        {
            "user_id": [
                "SYNTH_SECRET_UID_01",
                "SYNTH_SECRET_UID_02",
                "SYNTH_SECRET_UID_03",
                "SYNTH_SECRET_UID_04",
                "SYNTH_SECRET_UID_04",
                "SYNTH_SECRET_UID_05",
                "SYNTH_SECRET_UID_05",
                "SYNTH_SECRET_UID_06",
                "SYNTH_SECRET_UID_07",
            ],
            "vse_ts": [
                "2024-01-01 00:00:00",
                "2024-01-02 09:00:00",
                "2024-01-01 18:00:00",
                "2024-01-05 00:00:00",
                "2024-02-01 00:00:00",
                "2024-01-20 00:00:00",
                "2024-03-01 00:00:00",
                "2024-03-15 00:00:00",
                None,
            ],
            "vse_reason": [
                "gambling_problems",
                "gambling_problems",
                "financial",
                "gambling_problems",
                "gambling_problems",
                "financial",
                "gambling_problems",
                "financial",
                None,
            ],
        }
    )
    pq.write_table(vse_table, entain_dir / "vse_events.parquet", compression="zstd")

    mapping_path = base_dir / "experiments" / "phase0_column_map.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_payload = {
        "entain": {
            "account_table": {
                "table": "accounts",
                "user_id_col": "user_id",
                "registration_ts_col": "registration_ts",
            },
            "activity_table": {
                "table": "bets_archive_bets",
                "user_id_col": "user_id",
                "event_ts_col": "bet_ts",
            },
            "vse_table": {
                "table": "vse_events",
                "user_id_col": "user_id",
                "vse_ts_col": "vse_ts",
                "vse_reason_col": "vse_reason",
            },
            "timestamp_granularity": "auto",
            "activity_granularity": "bet_level",
            "feature_columns": {
                "stake_col": "stake",
                "payout_col": "payout",
                "sport_col": "sport",
                "deposit_col": "deposit_amt",
            },
        }
    }
    mapping_path.write_text(json.dumps(mapping_payload, indent=2), encoding="utf-8")
    return raw_dir, base_dir / "data" / "processed", base_dir / "experiments", mapping_path, secret_uids


def test_audit_synthetic_fixture_invariants(tmp_path: Path) -> None:
    """Verify exact counts, null rates, dual tenure buckets, repeat VSE, leakage, and zero ID exposure."""
    raw_dir, staging_dir, out_dir, mapping_path, secret_uids = _build_synthetic_dataset(tmp_path)
    report_path = tmp_path / "reports" / "phase0_schema_audit.md"

    exit_code = audit.main(
        [
            "--mode",
            "full",
            "--mapping",
            str(mapping_path),
            "--raw-dir",
            str(raw_dir),
            "--staging-dir",
            str(staging_dir),
            "--out-dir",
            str(out_dir),
            "--report",
            str(report_path),
        ]
    )
    assert exit_code == 0

    payload = json.loads((out_dir / "phase0_schema_full.json").read_text(encoding="utf-8"))
    ent = payload["datasets"]["entain"]
    assert ent["status"] == "DISCOVERED"
    assert payload["datasets"]["draftkings"]["status"] == "NO_DATA_FOUND"
    assert payload["datasets"]["bwin"]["status"] == "NO_DATA_FOUND"

    # Non-destructive zip + codebook recorded + DuckDB spill cleaned up
    assert (raw_dir / "entain" / "bets_archive.zip").exists()
    assert any("README.txt" in doc["file"] for doc in ent["non_tabular_files"])
    assert not (staging_dir / "_duckdb_tmp").exists()

    # Exact row counts & null rates
    acc_meta = ent["tables"]["accounts"]
    bets_meta = ent["tables"]["bets_archive_bets"]
    vse_meta = ent["tables"]["vse_events"]
    assert acc_meta["row_count"] == 10
    assert bets_meta["row_count"] == 12
    assert vse_meta["row_count"] == 9

    reg_col = next(c for c in acc_meta["columns"] if c["name"] == "registration_ts")
    assert reg_col["null_count"] == 1
    assert reg_col["null_pct"] == pytest.approx(10.0, abs=1e-4)
    assert reg_col["literal_missing_counts"]["NA"] == 1

    # Entity overlap ground truth
    full = ent["full_audit"]
    assert full["timestamp_granularity"] == "datetime"
    ov = full["entity_overlap"]
    assert ov["account_unique_users"] == 10
    assert ov["activity_unique_users"] == 9
    assert ov["users_in_both"] == 8
    assert ov["account_only_users"] == 2
    assert ov["activity_only_users"] == 1
    assert ov["union_unique_users"] == 11

    # VSE prevalence & repeat VSE ground truth
    vse = full["vse"]
    assert vse["n_vse_users"] == 7
    assert vse["n_vse_events"] == 9
    assert vse["n_repeat_vse_users"] == 2
    assert vse["vse_rate"] == pytest.approx(0.7, abs=1e-6)
    assert vse["reason_breakdown"]["gambling_problems"] == 5
    assert vse["reason_breakdown"]["financial"] == 3
    assert vse["reason_breakdown"]["<MISSING>"] == 1

    # Dual tenure buckets exact match & sum == n_vse_users
    act_tb = full["tenure_buckets"]["activity_tenure"]
    reg_tb = full["tenure_buckets"]["registration_tenure"]
    assert sum(act_tb["counts"].values()) == vse["n_vse_users"] == 7
    assert sum(reg_tb["counts"].values()) == vse["n_vse_users"] == 7
    assert act_tb["counts"] == {
        "missing_or_unparseable": 2,
        "<= 0s": 1,
        "(0, 24h]": 1,
        "(24h, 7d]": 1,
        "(7d, 30d]": 1,
        "> 30d": 1,
    }
    assert reg_tb["counts"] == {
        "missing_or_unparseable": 1,
        "<= 0s": 1,
        "(0, 24h]": 1,
        "(24h, 7d]": 2,
        "(7d, 30d]": 1,
        "> 30d": 1,
    }

    # Post-VSE contamination ground truth (UID_02, UID_04, UID_06)
    post = full["post_vse_contamination"]
    assert post["n_vse_users_with_post_vse_activity"] == 3
    assert post["n_post_vse_activity_rows"] == 3
    assert post["n_vse_users_strictly_after_vse"] == 2

    # Privacy invariant: zero raw UserID strings anywhere in Markdown report or JSON top_values
    md_text = report_path.read_text(encoding="utf-8")
    for uid in secret_uids:
        assert uid not in md_text, f"Raw UserID leaked into Markdown report: {uid}"
    for tmeta in ent["tables"].values():
        uid_col = next(c for c in tmeta["columns"] if c["name"] == "user_id")
        assert uid_col["top_values"] is None


def test_audit_date_only_granularity(tmp_path: Path) -> None:
    """Verify date-only datasets use day-granularity buckets and mark night-play NOT_COMPUTABLE."""
    raw_dir = tmp_path / "data" / "raw"
    bwin_dir = raw_dir / "bwin"
    bwin_dir.mkdir(parents=True, exist_ok=True)

    (bwin_dir / "daily.csv").write_text(
        "\n".join(
            [
                "player_id,play_date,reg_date,vse_flag,vse_date,stake",
                "BWIN_01,2005-02-05,2005-02-01,1,2005-02-04,10.0",
                "BWIN_02,2005-02-05,2005-02-01,1,2005-02-05,20.0",
                "BWIN_03,2005-02-01,2005-02-01,1,2005-02-06,30.0",
                "BWIN_04,2005-02-01,2005-02-01,1,2005-02-20,40.0",
                "BWIN_05,2005-02-01,2005-02-01,1,2005-04-01,50.0",
                "BWIN_06,2005-02-01,2005-02-01,0,,15.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mapping_path = tmp_path / "map.json"
    mapping_path.write_text(
        json.dumps(
            {
                "bwin": {
                    "table": "daily",
                    "user_id_col": "player_id",
                    "event_ts_col": "play_date",
                    "registration_ts_col": "reg_date",
                    "vse_flag_col": "vse_flag",
                    "vse_ts_col": "vse_date",
                    "timestamp_granularity": "auto",
                    "activity_granularity": "daily",
                    "feature_columns": {"stake_col": "stake"},
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "experiments"
    report_path = tmp_path / "reports" / "phase0_schema_audit.md"
    exit_code = audit.main(
        [
            "--mode",
            "full",
            "--mapping",
            str(mapping_path),
            "--raw-dir",
            str(raw_dir),
            "--staging-dir",
            str(tmp_path / "processed"),
            "--out-dir",
            str(out_dir),
            "--report",
            str(report_path),
            "--datasets",
            "bwin",
            "--no-convert",
        ]
    )
    assert exit_code == 0
    payload = json.loads((out_dir / "phase0_schema_full.json").read_text(encoding="utf-8"))
    full = payload["datasets"]["bwin"]["full_audit"]
    assert full["timestamp_granularity"] == "date_only"
    assert full["tenure_buckets"]["activity_tenure"]["counts"] == {
        "missing_or_unparseable": 0,
        "< 0d": 1,
        "0d [same day]": 1,
        "1-7d": 1,
        "8-30d": 1,
        "> 30d": 1,
    }
    assert full["feature_computability"]["Night-play / time-of-day ratio"]["status"] == "NOT_COMPUTABLE"
    assert full["feature_computability"]["Inter-bet interval / speed of play"]["status"] == "NOT_COMPUTABLE"


def test_report_contract_limits(tmp_path: Path) -> None:
    """Verify generated Phase 0 Markdown report is <= 200 lines, has required headers, and zero tracebacks."""
    raw_dir, staging_dir, out_dir, mapping_path, _ = _build_synthetic_dataset(tmp_path)
    syn_report = tmp_path / "reports" / "phase0_schema_audit.md"
    audit.main(
        [
            "--mode",
            "full",
            "--mapping",
            str(mapping_path),
            "--raw-dir",
            str(raw_dir),
            "--staging-dir",
            str(staging_dir),
            "--out-dir",
            str(out_dir),
            "--report",
            str(syn_report),
            "--no-convert",
        ]
    )

    reports_to_check = [syn_report]
    workspace_report = REPO_ROOT / "reports" / "phase0_schema_audit.md"
    if workspace_report.exists():
        reports_to_check.append(workspace_report)

    for rep in reports_to_check:
        text = rep.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        assert line_count <= 200, f"{rep} exceeded 200 lines ({line_count})"
        for header in REQUIRED_REPORT_HEADERS:
            assert header in text, f"Missing required header '{header}' in {rep}"
        assert "Traceback (most recent call last):" not in text
        assert "Exception:" not in text
