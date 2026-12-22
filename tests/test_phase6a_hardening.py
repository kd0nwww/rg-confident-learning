"""Mandatory Phase 6A pytest invariants (DEC-008 & specs/phase_briefs/phase6A.md Section 4)."""

from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from src.phase6a_part1 import COHORT3_SPLIT_GROUPS, LIVEMONTH_SPLIT_GROUPS
from src.phase6a_part2 import (
    ABLATION_VARIANTS,
    OOT_CUTOFF,
    REPEATED_CV_ARMS,
    REPEATED_CV_SEEDS,
    holm_bonferroni_and_bh,
    nadeau_bengio_paired_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
PROC_DIR = REPO_ROOT / "data" / "processed"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
REPORTS_DIR = REPO_ROOT / "reports"

HARDENING_JSON = EXP_DIR / "phase6a_hardening.json"
BIB_MANIFEST_JSON = EXP_DIR / "verified_bib_manifest.json"
BIB_VERIFIED_FILE = MANUSCRIPT_DIR / "references_verified.bib"
REPORT_MD = REPORTS_DIR / "phase6a_hardening_audit.md"


def _walk_check_finite_and_cis(obj: Any, path: str = "root") -> int:
    """Recursively verify zero NaN/Inf floats and valid CI ordering (ci_low <= est <= ci_high)."""
    ci_checked = 0
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float ({obj}) at {path}"
    elif isinstance(obj, dict):
        if "ci_low" in obj and "ci_high" in obj:
            est_key = "est" if "est" in obj else ("delta" if "delta" in obj else None)
            if est_key is not None and obj["ci_low"] is not None and obj["ci_high"] is not None:
                lo = float(obj["ci_low"])
                est = float(obj[est_key])
                hi = float(obj["ci_high"])
                assert lo <= est + 1e-9 and est <= hi + 1e-9, (
                    f"Invalid 95% CI ordering at {path}: ci_low={lo}, {est_key}={est}, ci_high={hi}"
                )
                ci_checked += 1
        for k, v in obj.items():
            ci_checked += _walk_check_finite_and_cis(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            ci_checked += _walk_check_finite_and_cis(v, f"{path}[{i}]")
    return ci_checked


def test_dec008_recorded() -> None:
    """1. Confirm DEC-001 through DEC-008 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 9):
        tag = f"DEC-00{idx}"
        assert tag in text, f"{tag} missing from specs/decision_log.md"


def test_bib_100pct_api_verified() -> None:
    """2. Assert EVERY included bibliography entry has HTTP 200 from Crossref/PubMed/arXiv and zero prohibited records."""
    assert BIB_MANIFEST_JSON.exists(), f"Missing {BIB_MANIFEST_JSON}"
    assert BIB_VERIFIED_FILE.exists(), f"Missing {BIB_VERIFIED_FILE}"

    manifest = json.loads(BIB_MANIFEST_JSON.read_text(encoding="utf-8"))
    bib_text = BIB_VERIFIED_FILE.read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = manifest["entries"]

    included = [e for e in entries if e["status"] == "VERIFIED_INCLUDE"]
    excluded = [e for e in entries if e["status"] != "VERIFIED_INCLUDE"]
    assert len(included) == int(manifest["counts"]["verified_included"]) >= 35
    assert len(excluded) == int(manifest["counts"]["unverified_or_excluded"])

    allowed_api_tokens = ("crossref", "pubmed", "arxiv")
    for e in included:
        assert int(e["http_status"]) == 200, f"Non-200 HTTP status for {e['bib_key']}: {e['http_status']}"
        src = str(e["source_api"]).lower()
        assert any(tok in src for tok in allowed_api_tokens), f"Unverified API source for {e['bib_key']}: {src}"
        assert str(e["exact_title"]).strip(), f"Empty title for {e['bib_key']}"
        assert len(e["exact_authors"]) >= 1, f"Empty authors for {e['bib_key']}"

    # Exact 1-to-1 match between references_verified.bib and VERIFIED_INCLUDE manifest entries
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib_text)
    assert len(bib_keys) == len(set(bib_keys)), "Duplicate BibTeX keys in references_verified.bib"
    assert set(bib_keys) == {e["bib_key"] for e in included}, "Mismatch between references_verified.bib and manifest"

    # Explicitly banned / merged entries absent from references_verified.bib
    lower_keys = {k.lower() for k in bib_keys}
    assert "legrand2025" not in lower_keys and "le grand" not in bib_text.lower()
    assert "braverman2010" not in lower_keys
    assert "braverman2012" in lower_keys
    assert "trerotola2026" not in lower_keys
    for e in excluded:
        assert e["bib_key"] not in bib_keys, f"Excluded record {e['bib_key']} leaked into references_verified.bib"


def test_phase6a_json_complete_and_clean() -> None:
    """3. Assert phase6a_hardening.json has all 9 blocks A-I, 0 NaNs, valid CIs, valid p_holm>=raw_p, and all 5 seeds."""
    assert HARDENING_JSON.exists(), f"Missing {HARDENING_JSON}"
    raw_text = HARDENING_JSON.read_text(encoding="utf-8")
    assert re.search(r"\b(?:NaN|Infinity|-Infinity)\b", raw_text) is None, "Non-JSON NaN/Infinity literal found"
    data = json.loads(raw_text)

    expected_blocks = [f"block_{c}" for c in ("a", "b", "c", "d", "e", "f", "g", "h", "i")]
    for bk in expected_blocks:
        assert bk in data and isinstance(data[bk], dict), f"Missing {bk} in phase6a_hardening.json"
    assert data["blocks_included"] == ["A", "B", "C", "D", "E", "F", "G", "H", "I"]

    ci_count = _walk_check_finite_and_cis(data, "phase6a_hardening")
    assert ci_count >= 100, f"Expected >=100 verified 95% CIs, checked only {ci_count}"

    # Verify Block D has all 7 ablation variants on LiveMonth DOA, Cohort 3A, Contour 1A (3 cfgs), Contour 1B seed 42
    bd = data["block_d"]
    assert set(bd["variants_evaluated"]) == set(ABLATION_VARIANTS)
    for cname in ("livemonth_doa", "cohort3a_full"):
        for bb in ("lightgbm", "catboost"):
            arms_d = bd[cname]["backbones"][bb]["arms"]
            for v in ABLATION_VARIANTS:
                assert v in arms_d, f"Missing ablation {v} in block_d.{cname}.{bb}"
    for cfg in ("fp20_fn0", "fp35_fn0", "fp35_fn20"):
        for bb in ("lightgbm", "catboost"):
            for v in ABLATION_VARIANTS:
                assert v in bd["contour1a"][cfg]["backbones"][bb]["arms"]
    for bb in ("lightgbm", "catboost"):
        for v in ABLATION_VARIANTS:
            assert v in bd["contour1b_5pct_fp35_fn0_seed42"]["backbones"][bb]["arms"]

    # Verify Block E LiveMonth m1_all exact N=23,147
    be = data["block_e"]
    assert int(be["cohort_summary"]["n_total"]) == 23147
    assert int(be["cohort_summary"]["n_closers"]) == 530
    assert int(be["cohort_summary"]["n_r3_clean_pg"]) == 176

    # Verify Block H all 5 seeds {42, 101, 202, 303, 404} and valid Holm-Bonferroni & BH-FDR monotonicity
    bh = data["block_h"]
    assert bh["seeds"] == list(REPEATED_CV_SEEDS)
    expected_seed_strs = {str(s) for s in REPEATED_CV_SEEDS}
    for cname in ("livemonth_doa", "cohort3a_full"):
        assert bh["cohorts"][cname]["seeds"] == list(REPEATED_CV_SEEDS)
        for bb in ("lightgbm", "catboost"):
            for arm in REPEATED_CV_ARMS:
                by_s = bh["cohorts"][cname]["backbones"][bb]["arms"][arm]["by_seed_pooled"]
                assert set(by_s.keys()) == expected_seed_strs, f"Missing seeds in {cname}/{bb}/{arm}"

    mt = bh["multiple_testing"]
    assert int(mt["m_total_primary_tests"]) == len(mt["tests"]) >= 50
    for item in mt["tests"]:
        rp = float(item["raw_p"])
        ph = float(item["p_holm"])
        qb = float(item["q_bh"])
        ph_f = float(item["p_holm_family"])
        assert 0.0 <= rp <= 1.0
        assert rp <= ph + 1e-12 and ph <= 1.0, f"Invalid Holm p for {item['id']}: raw={rp}, holm={ph}"
        assert rp <= qb + 1e-12 and qb <= 1.0, f"Invalid BH q for {item['id']}: raw={rp}, bh={qb}"
        assert rp <= ph_f + 1e-12 and ph_f <= 1.0, f"Invalid family Holm p for {item['id']}: raw={rp}, fam={ph_f}"


def test_oot_zero_temporal_or_user_leakage() -> None:
    """4. Assert OOT train max(t_cut) <= 2009-05-15 < min(t_cut) of OOT test and 0 overlapping UserIDs."""
    assert HARDENING_JSON.exists(), f"Missing {HARDENING_JSON}"
    meta = json.loads(HARDENING_JSON.read_text(encoding="utf-8"))["block_g"]["split_metadata"]

    assert meta["cutoff_date"] == "2009-05-15"
    assert int(meta["overlap_user_ids"]) == 0
    assert int(meta["n_train"]) + int(meta["n_test"]) == int(meta["n_total"]) == 3729
    assert date.fromisoformat(meta["t_cut_train_max"]) <= OOT_CUTOFF
    assert date.fromisoformat(meta["t_cut_test_min"]) > OOT_CUTOFF

    # Independently recompute directly on Phase 1 Cohort 3 Parquet if present locally
    c3_pq = PROC_DIR / "cohort3_features.parquet"
    if c3_pq.exists():
        df = pl.read_parquet(c3_pq, columns=["UserID", "t_cut"])
        tr = df.filter(pl.col("t_cut") <= OOT_CUTOFF)
        te = df.filter(pl.col("t_cut") > OOT_CUTOFF)
        assert tr.height == int(meta["n_train"])
        assert te.height == int(meta["n_test"])
        assert tr["t_cut"].max() <= OOT_CUTOFF < te["t_cut"].min()
        assert len(set(tr["UserID"].to_list()).intersection(set(te["UserID"].to_list()))) == 0


def test_xai_split_taxonomy_sums_to_unity() -> None:
    """5. Assert 5-group (LiveMonth) & 6-group (Cohort 3) shares sum strictly to 1.0 +/- 1e-5 across Path & IPW-Interv."""
    assert HARDENING_JSON.exists(), f"Missing {HARDENING_JSON}"
    bi = json.loads(HARDENING_JSON.read_text(encoding="utf-8"))["block_i"]

    # Orthogonal partition check
    lm_feats = [f for cols in LIVEMONTH_SPLIT_GROUPS.values() for f in cols]
    c3_feats = [f for cols in COHORT3_SPLIT_GROUPS.values() for f in cols]
    assert len(LIVEMONTH_SPLIT_GROUPS) == 5 and len(lm_feats) == len(set(lm_feats)) == 24
    assert len(COHORT3_SPLIT_GROUPS) == 6 and len(c3_feats) == len(set(c3_feats)) == 35
    assert "TENURE_LONGEVITY" in LIVEMONTH_SPLIT_GROUPS and "WAGERING_VOLUME" in LIVEMONTH_SPLIT_GROUPS
    assert "TENURE_LONGEVITY" in COHORT3_SPLIT_GROUPS and "WAGERING_VOLUME" in COHORT3_SPLIT_GROUPS

    for cname, cdata in bi["cohorts"].items():
        expected_groups = set(LIVEMONTH_SPLIT_GROUPS if cname == "livemonth_doa" else COHORT3_SPLIT_GROUPS)
        modes = (
            ("tree_path_dependent", "interventional_unweighted", "interventional_ipw")
            if cname == "livemonth_doa"
            else ("tree_path_dependent", "interventional_unweighted")
        )
        for bb in ("lightgbm", "catboost"):
            for mode in modes:
                m_res = cdata["backbones"][bb][mode]
                if mode == "interventional_ipw":
                    assert abs(float(m_res["weight_sum"]) - 16989.0) < 1e-3
                for model_name, ginfo in m_res["global_shares"].items():
                    gshares = ginfo["group_shares"]
                    assert set(gshares.keys()) == expected_groups, f"Group mismatch on {cname}/{bb}/{mode}/{model_name}"
                    total_est = sum(float(gshares[g]["est"]) for g in expected_groups)
                    assert abs(total_est - 1.0) <= 1e-5, (
                        f"Group shares sum={total_est:.6f} != 1.0 on {cname}/{bb}/{mode}/{model_name}"
                    )
                    assert abs(float(ginfo["sum_group_shares"]) - 1.0) <= 1e-5


def test_report_contract_phase6a() -> None:
    """6. Assert reports/phase6a_hardening_audit.md is <= 200 lines with 0 tracebacks/NaNs/UserIDs (skipped on clean clones)."""
    if not REPORT_MD.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({REPORT_MD.name})")
    text = REPORT_MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 40 <= len(lines) <= 200, f"Report line count {len(lines)} violates strictly <= 200 line contract"
    for required_hdr in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert required_hdr in text, f"Missing required Section 5 header {required_hdr} in report"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    assert "TODO" not in text
    assert re.search(r"(?:\|\s*nan\s*\||[:=±]\s*nan\b)", text, flags=re.IGNORECASE) is None
    assert re.search(r"\bUSERID\s*[:=]\s*\d{5,}\b", text, flags=re.IGNORECASE) is None


def test_nadeau_bengio_and_holm_math() -> None:
    """7. Analytical sanity check for Nadeau-Bengio paired t-test and Holm-Bonferroni / BH-FDR formulas."""
    # Exact manual check: 25 diffs with known mean and variance
    a = np.linspace(0.51, 0.75, 25)
    b = np.linspace(0.50, 0.70, 25)
    res = nadeau_bengio_paired_test(a, b, test_train_ratio=0.25, lower_is_better=False)
    d = a - b
    expected_se = math.sqrt((1.0 / 25.0 + 0.25) * float(np.var(d, ddof=1)))
    assert abs(res["est"] - float(np.mean(d))) < 1e-5
    assert abs(res["se_nb"] - expected_se) < 1e-5
    assert res["df"] == 24
    assert res["ci_low"] <= res["est"] <= res["ci_high"]

    # Holm & BH check on known raw p-values
    raw = [
        {"id": "t1", "raw_p": 0.001},
        {"id": "t2", "raw_p": 0.02},
        {"id": "t3", "raw_p": 0.03},
        {"id": "t4", "raw_p": 0.20},
    ]
    adj = holm_bonferroni_and_bh(raw)
    assert adj[0]["p_holm"] == pytest.approx(0.004, rel=1e-5)
    assert adj[1]["p_holm"] == pytest.approx(0.06, rel=1e-5)
    assert adj[2]["p_holm"] == pytest.approx(0.06, rel=1e-5)
    assert adj[3]["p_holm"] == pytest.approx(0.20, rel=1e-5)
    for row in adj:
        assert row["raw_p"] <= row["p_holm"] <= 1.0
        assert row["raw_p"] <= row["q_bh"] <= 1.0
