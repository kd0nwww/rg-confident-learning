"""Deterministic invariants for Phase 0.5 bwin deep-dive audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_OUT = REPO_ROOT / "experiments" / "phase0_5_bwin_deep.json"
REPORT_OUT = REPO_ROOT / "reports" / "phase0_5_bwin_deep_audit.md"

REQUIRED_HEADERS = (
    "# Phase 0.5 Targeted bwin Deep-Dive Audit (Pre-DEC-002 Gate)",
    "## 1. Phase 0 `pytest` Verification",
    "## 2. `bwin_livemonth_closers` Temporal Window & Zero-Leakage Audit",
    "## 3. `bwin_cohort3_rg` Case-Control Matching & Control-Censoring Audit",
    "## 4. `bwin_cohort3_rg` Sub-Label Cross-Tab & Missingness/Sign Audit",
    "## 5. Accounting Sign & Analytic Table Redundancy Audit",
    "## 6. Architect Notes (Pre-DEC-002 Actionable Flags)",
)


def test_phase0_5_report_contract_and_no_raw_userids() -> None:
    """Verify report <= 150 lines, required headers, zero tracebacks, and zero raw UserIDs (skipped on clean clones without gitignored reports/)."""
    if not REPORT_OUT.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({REPORT_OUT.name})")
    text = REPORT_OUT.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 150, f"Report exceeded 150 lines ({len(lines)})"
    for h in REQUIRED_HEADERS:
        assert h in text, f"Missing section header: {h}"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    # Boundary UserIDs from bwin codebooks must never appear in the Markdown report
    for forbidden_uid in ("1324354", "1324368", "1405181", "1405189", "31965", "9859152", "9858876"):
        assert forbidden_uid not in text, f"Raw UserID '{forbidden_uid}' leaked into report"


def test_phase0_5_json_sum_invariants() -> None:
    """Verify exact mutually-exclusive partition sums across Blocks 2, 3, and 4."""
    assert JSON_OUT.exists(), f"Missing JSON output: {JSON_OUT}"
    data = json.loads(JSON_OUT.read_text(encoding="utf-8"))

    # Block 1: Phase 0 pytest passed 100%
    b1 = data["block1_pytest"]
    assert b1["exit_code"] == 0
    assert b1["failed"] == 0
    assert b1["passed"] >= 6

    # Block 2: LiveMonth stratification & 48-closer gap sum invariants
    b2 = data["block2_livemonth"]
    assert sum(g["n_users"] for g in b2["stratified_activity_span"]) == 32277
    m48 = b2["missing_from_c1_daily"]
    assert m48["total"] == 48
    assert m48["min_date_le_2005_09_30"] + m48["min_date_gt_2005_09_30"] == 48
    assert sum(r["n"] for r in m48["by_reason_ca"]) == 48

    # Block 3: Cohort 3 RG cases total & pre-RG partition
    b3 = data["block3_cohort3_matching"]
    prg = b3["strictly_pre_rg_usable"]
    assert prg["n_rg_total"] == 2068
    assert prg["n_zero_pre_rg_days"] + prg["ge_1_active_day"]["n"] == 2068

    # Block 4: Event_type_first & ProductType exact partition invariants
    b4 = data["block4_sublabels_and_products"]
    ev = b4["event_type_decomposition"]
    assert len(ev) == 12
    assert sum(r["n_users"] for r in ev) == 2068
    for r in ev:
        assert r["block_exclusion"] + r["limit_action"] + r["advice_admin_other"] == r["n_users"]
    assert sum(p["n_rows"] for p in b4["product_type_audit"]) == 981782

    # Temp spill dir cleaned up
    assert not (REPO_ROOT / "data" / "processed" / "_duckdb_tmp_p05").exists()
