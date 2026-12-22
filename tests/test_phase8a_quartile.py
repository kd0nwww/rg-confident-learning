"""Mandatory Phase 8A pytest invariants (DEC-011 & specs/phase_briefs/phase8A.md Section 3)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.phase8_stake_quartile_audit import (
    ARM_KEYS_ORDERED,
    cochran_armitage_trend,
    cochran_mantel_haenszel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
REPORTS_DIR = REPO_ROOT / "reports"

AUDIT_JSON = EXP_DIR / "phase8a_quartile_audit.json"
PHASE6A_JSON = EXP_DIR / "phase6a_hardening.json"
ESWA_BIB = MANUSCRIPT_DIR / "eswa_additions.bib"
REPORT_MD = REPORTS_DIR / "phase8a_quartile_audit.md"


def _walk_check_finite_and_pvals(obj: Any, path: str = "root") -> int:
    """Recursively verify zero NaN/Inf floats and valid p-values in [0, 1]."""
    p_checked = 0
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float ({obj}) at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if (k == "p_val" or k.endswith("_p") or k.startswith("fisher_p") or k.startswith("mwu_p")) and isinstance(
                v, (int, float)
            ):
                pv = float(v)
                assert math.isfinite(pv) and 0.0 <= pv <= 1.0, f"Invalid p-value {pv} at {path}.{k}"
                p_checked += 1
            p_checked += _walk_check_finite_and_pvals(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p_checked += _walk_check_finite_and_pvals(v, f"{path}[{i}]")
    return p_checked


def test_dec011_recorded() -> None:
    """1. Confirm DEC-001 through DEC-011 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 10):
        assert f"DEC-00{idx}" in text, f"DEC-00{idx} missing from specs/decision_log.md"
    assert "DEC-010" in text, "DEC-010 missing from specs/decision_log.md"
    assert "DEC-011" in text, "DEC-011 missing from specs/decision_log.md"


def test_quartile_audit_exact_totals_and_parity() -> None:
    """2. Verify exact quartile totals (176, 354, 1,379), <=0.1 pp Table 2 parity, zero NaNs, and valid p in [0,1]."""
    assert AUDIT_JSON.exists(), f"Missing {AUDIT_JSON}"
    raw_text = AUDIT_JSON.read_text(encoding="utf-8")
    assert re.search(r"\b(?:NaN|Infinity|-Infinity)\b", raw_text) is None, "Non-JSON NaN/Infinity literal found"
    data = json.loads(raw_text)
    p6 = json.loads(PHASE6A_JSON.read_text(encoding="utf-8"))

    # Zero NaN/Inf & valid p-values throughout payload
    p_count = _walk_check_finite_and_pvals(data, "phase8a_quartile_audit")
    assert p_count >= 50, f"Expected >= 50 checked p-values, found {p_count}"

    lm = data["livemonth_stake_quartile_audit"]
    c3 = data["cohort3a_turnover_quartile_audit"]

    # Exact totals: LiveMonth R3 = 176, LiveMonth R1+R2 = 354, Cohort 3A VERIFIED_PG = 1,379
    assert int(lm["r3_n"]) == 176
    assert int(lm["r12_n"]) == 354
    assert int(c3["verified_pg_n"]) == 1379

    assert sum(int(q["r3_n"]) for q in lm["quartile_definitions"]) == 176
    assert [int(q["r3_n"]) for q in lm["quartile_definitions"]] == [44, 44, 44, 44]
    assert sum(int(q["r12_n"]) for q in lm["quartile_definitions"]) == 354
    assert sum(int(q["n"]) for q in c3["quartile_definitions"]) == 1379

    # Weighted quartile fold-mean prune rates match Phase 6A Table 2 within 0.1 pp (0.001 rate)
    b_lm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]
    b_c3 = p6["block_b"]["cohort3a_1985_rg"]["fold_mean_rate"]["arms"]

    for arm in ARM_KEYS_ORDERED:
        # LiveMonth R3
        r3_arm = lm["r3_arms"][arm]
        assert sum(int(q["n"]) for q in r3_arm["quartiles"]) == 176
        w_r3_pct = sum(int(q["n"]) * float(q["fold_mean_prune_rate"]) for q in r3_arm["quartiles"]) / 176.0 * 100.0
        ref_r3_pct = float(b_lm[arm]["r3_prune_rate"]) * 100.0
        assert abs(w_r3_pct - ref_r3_pct) <= 0.1, (
            f"LM R3 parity failed for {arm}: weighted={w_r3_pct:.3f}% vs ref={ref_r3_pct:.3f}%"
        )

        # LiveMonth R1+R2
        r12_arm = lm["r12_arms"][arm]
        assert sum(int(q["n"]) for q in r12_arm["quartiles"]) == 354
        w_r12_pct = sum(int(q["n"]) * float(q["fold_mean_prune_rate"]) for q in r12_arm["quartiles"]) / 354.0 * 100.0
        ref_r12_pct = float(b_lm[arm]["noise_prune_rate"]) * 100.0
        assert abs(w_r12_pct - ref_r12_pct) <= 0.1, (
            f"LM R1+R2 parity failed for {arm}: weighted={w_r12_pct:.3f}% vs ref={ref_r12_pct:.3f}%"
        )

        # Cohort 3A VERIFIED_PG
        c3_arm = c3["arms"][arm]
        assert sum(int(q["n"]) for q in c3_arm["quartiles"]) == 1379
        w_c3_pct = sum(int(q["n"]) * float(q["fold_mean_prune_rate"]) for q in c3_arm["quartiles"]) / 1379.0 * 100.0
        ref_c3_pct = float(b_c3[arm]["clean_prune_rate"]) * 100.0
        assert abs(w_c3_pct - ref_c3_pct) <= 0.1, (
            f"C3A VERIFIED_PG parity failed for {arm}: weighted={w_c3_pct:.3f}% vs ref={ref_c3_pct:.3f}%"
        )

    # Analytical sanity check for Cochran-Armitage & CMH helpers
    ca_zero = cochran_armitage_trend(np.array([10, 10, 10, 10]), np.array([20, 20, 20, 20]))
    assert ca_zero["z_stat"] == pytest.approx(0.0, abs=1e-9)
    assert ca_zero["p_val"] == pytest.approx(1.0, abs=1e-9)

    ca_mono = cochran_armitage_trend(np.array([40, 30, 10, 0]), np.array([44, 44, 44, 44]))
    assert ca_mono["z_stat"] < -8.0 and 0.0 <= ca_mono["p_val"] < 1e-12

    cmh_null = cochran_mantel_haenszel(
        np.array([10, 20, 30, 40]),
        np.array([10, 20, 30, 40]),
        np.array([5, 10, 15, 20]),
        np.array([5, 10, 15, 20]),
    )
    assert cmh_null["common_odds_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert cmh_null["p_val"] == pytest.approx(1.0, abs=1e-6)


def test_eswa_bib_http200_verified() -> None:
    """3. Verify all 3 Crossref HTTP-200 ESWA entries are present (staged or merged in references.bib) with zero duplicates."""
    bib_target = ESWA_BIB if ESWA_BIB.exists() else (MANUSCRIPT_DIR / "references.bib")
    assert bib_target.exists(), f"Missing {bib_target}"
    assert AUDIT_JSON.exists(), f"Missing {AUDIT_JSON}"

    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    eswa = data["eswa_crossref_additions"]
    entries = eswa["entries"]
    assert len(entries) == 3, f"Expected 3 queried ESWA DOIs, found {len(entries)}"

    verified = [e for e in entries if e.get("status") == "VERIFIED_INCLUDE"]
    assert len(verified) == int(eswa["n_verified_http200"]) == 3

    bib_text = bib_target.read_text(encoding="utf-8")
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib_text)
    assert len(bib_keys) == len(set(bib_keys)), f"Duplicate BibTeX keys in {bib_target.name}"
    assert {e["bib_key"] for e in verified}.issubset(set(bib_keys)), (
        f"Missing verified ESWA keys in {bib_target.name}"
    )

    for e in verified:
        assert int(e["http_status"]) == 200, f"Non-200 status for {e['doi']}: {e['http_status']}"
        assert "crossref" in str(e["source_api"]).lower()
        assert str(e["exact_title"]).strip(), f"Empty title for {e['doi']}"
        assert len(e["exact_authors"]) >= 1, f"Empty authors for {e['doi']}"
        assert isinstance(e["year"], int) and 2000 <= e["year"] <= 2030
        assert e["venue"] == "Expert Systems with Applications", f"Unexpected journal: {e['venue']}"
        assert e["doi"] in bib_text, f"DOI {e['doi']} missing from {bib_target}"


def test_phase8a_report_contract() -> None:
    """4. Verify reports/phase8a_quartile_audit.md is <= 100 lines with zero raw UserIDs or tracebacks (skipped on clean clones)."""
    if not REPORT_MD.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({REPORT_MD.name})")
    text = REPORT_MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 20 <= len(lines) <= 100, f"Report line count {len(lines)} violates strictly <= 100 line contract"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    assert "TODO" not in text
    assert re.search(r"(?:\|\s*nan\s*\||[:=±]\s*nan\b)", text, flags=re.IGNORECASE) is None
    assert re.search(r"\bUSERID\s*[:=]\s*\d{5,}\b", text, flags=re.IGNORECASE) is None
