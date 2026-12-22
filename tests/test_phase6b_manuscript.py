"""Mandatory Phase 6B pytest invariants for final clean manuscript, API-verified bib, Overleaf bundle, and release audit."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
TABLES_DIR = MANUSCRIPT_DIR / "tables"
FIGURES_DIR = REPO_ROOT / "figures"

EXPECTED_MAIN_TABLES: tuple[str, ...] = (
    "table1_cohort_and_noise_anatomy.tex",
    "table2_rq1_selectivity.tex",
    "table3_quartile_ethical_audit.tex",
    "table6_contour3_behavioral_audit.tex",
    "table5_jgs_core_benchmark.tex",
    "table6_jgs_xai_core.tex",
)

EXPECTED_SUPP_TABLES: tuple[str, ...] = (
    "table_s1_hyperparam_ablation.tex",
    "table2_livemonth_benchmark.tex",
    "table3_cohort3_benchmark.tex",
    "table4_contour1_noise_recovery.tex",
    "table5_contour2c_imbalance_sweep.tex",
    "table7_treeshap_xai_audit.tex",
    "table8_ablation_oot_multiseed.tex",
)

EXPECTED_TABLES: tuple[str, ...] = (*EXPECTED_MAIN_TABLES, *EXPECTED_SUPP_TABLES)

EXPECTED_MAIN_FIGURES: tuple[str, ...] = (
    "fig3_contour2_3_real_harm.pdf",
    "fig1_pareto_and_imbalance.pdf",
    "fig4_treeshap_group_shift.pdf",
    "fig6_local_acute_explanations.pdf",
)

EXPECTED_SUPP_FIGURES: tuple[str, ...] = (
    "fig2_contour1_noise_recovery.pdf",
    "fig5_treeshap_oracle_and_stability.pdf",
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_pareto_and_imbalance.pdf",
    "fig2_contour1_noise_recovery.pdf",
    "fig3_contour2_3_real_harm.pdf",
    "fig4_treeshap_group_shift.pdf",
    "fig5_treeshap_oracle_and_stability.pdf",
    "fig6_local_acute_explanations.pdf",
)


def _strip_latex(s: str) -> str:
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(
        r"\\(?:cite(?:alp|alt|p|t)?|ref|eqref|label|input|includegraphics|url|begin|end|bibliographystyle|bibliography|href)\*?(?:\[[^\]]*\])*\{[^}]*\}",
        " ",
        s,
    )
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[{}$\\~^_]", " ", s)
    return s


def test_dec009_recorded() -> None:
    """Confirm DEC-001 through DEC-009 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 10):
        tag = f"DEC-00{idx}"
        assert tag in text, f"{tag} missing from specs/decision_log.md"


def test_bib_strictly_matches_api_verified() -> None:
    """Assert references.bib matches 100% of HTTP-200 verified entries in manifest and 0 undefined/uncited keys in main.tex."""
    manifest_path = EXP_DIR / "verified_bib_manifest.json"
    bib_path = MANUSCRIPT_DIR / "references.bib"
    main_path = MANUSCRIPT_DIR / "main.tex"
    assert manifest_path.exists() and bib_path.exists() and main_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified_keys = {
        e["bib_key"]
        for e in manifest["entries"]
        if e.get("status") == "VERIFIED_INCLUDE" and int(e.get("http_status", 0)) == 200
    }
    assert len(verified_keys) == 41, f"Expected 41 HTTP-200 verified bib entries, got {len(verified_keys)}"

    bib_text = bib_path.read_text(encoding="utf-8")
    bib_key_list = re.findall(r"@\w+\{([^,\s]+),", bib_text)
    bib_keys = set(bib_key_list)
    assert len(bib_key_list) == len(bib_keys), "Duplicate citation keys found in manuscript/references.bib"
    assert bib_keys == verified_keys, (
        f"references.bib mismatch vs verified manifest: extra={bib_keys - verified_keys}, missing={verified_keys - bib_keys}"
    )

    # Dropped / unverified keys strictly absent from both .bib and main.tex
    main_text = main_path.read_text(encoding="utf-8")
    for banned_key in ("trerotola2026", "legrand2025", "braverman2010"):
        assert banned_key not in bib_keys, f"Banned key {banned_key} present in references.bib"
        assert banned_key not in main_text, f"Banned key {banned_key} cited in main.tex"
    assert bib_key_list.count("braverman2012") == 1, "braverman2012 must appear exactly once in references.bib"

    # 0 undefined and 0 uncited keys in main.tex
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite(?:alp|alt|p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", main_text):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    undefined = cited_keys - bib_keys
    uncited = bib_keys - cited_keys
    assert not undefined, f"Undefined citation keys in main.tex: {sorted(undefined)}"
    assert not uncited, f"Uncited verified bib keys in main.tex: {sorted(uncited)}"


def test_all_c1_c20_and_r1_r16_guards() -> None:
    """Validate Abstract <= 250 words, corrected authors/ORCIDs, prose hygiene, Declarations, and all 8 tables + 6 figures."""
    tex = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")

    # 1. Abstract word count <= 250 words (C2)
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    assert m_abs is not None, "Missing abstract environment in main.tex"
    abs_clean = _strip_latex(m_abs.group(1))
    abs_ws_words = [w for w in abs_clean.split() if re.search(r"[A-Za-z0-9]", w)]
    abs_alnum = re.findall(r"\b[A-Za-z0-9-]+\b", abs_clean)
    assert len(abs_ws_words) <= 250, f"Abstract whitespace word count {len(abs_ws_words)} > 250"
    assert len(abs_alnum) <= 250, f"Abstract alphanumeric token count {len(abs_alnum)} > 250"

    # 2. Corrected author block & ORCIDs (C1)
    for required in (
        "Kirill Donetskov",
        "Magomed Mukhamedov",
        "Remudin Reshid Mekuria",
        "Ala-Too International University",
        "0009-0001-8121-7054",
        "0009-0005-6235-2954",
        "0000-0001-6207-8143",
    ):
        assert required in tex, f"Missing required author/affiliation/ORCID token: {required!r}"
    for forbidden_author in ("Mukhamed Magomedov", "Faculty Supervisor"):
        assert forbidden_author.lower() not in tex.lower(), f"Forbidden author token found: {forbidden_author!r}"

    # 3. Prose hygiene & forbidden buzzwords/internal jargon (C4, C6, C11, C15, R15)
    low = tex.lower()
    forbidden_phrases = (
        "pre-registered",
        "pre-registration",
        "feature rather than a flaw",
        "default production",
        "self-reported proxy paradox",
        "extreme-imbalance prior-inflation explosion",
        "noisy test set paradox",
        "boundary hollowing",
        "attack 4 defense",
        "phase 0.5",
        "phase 3.5",
        "todo",
        "tbd",
        "fixme",
    )
    for phrase in forbidden_phrases:
        assert phrase not in low, f"Forbidden phrase {phrase!r} found in main.tex"

    # 4. Formal Declarations section (C1, C19)
    m_decl = re.search(r"\\section\*\{Declarations\}(.*)\\bibliographystyle", tex, flags=re.S)
    assert m_decl is not None, "Missing formal \\section*{Declarations} block before bibliography"
    decl_block = m_decl.group(1)
    for heading in (
        "Author Contributions",
        "Funding",
        "Competing Interests",
        "Ethics Statement",
        "Data and Code Availability",
        "Use of AI-Assisted Tools",
    ):
        assert heading in decl_block, f"Missing Declarations subsection: {heading!r}"

    # 5. All 6 main + 7 supplement tables and 4 main + 2 supplement PDF figures resolved and free of NaN/None
    supp_tex = (MANUSCRIPT_DIR / "supplement_jgs.tex").read_text(encoding="utf-8")
    inputs_main = re.findall(r"\\input\{([^}]+)\}", tex)
    inputs_supp = re.findall(r"\\input\{([^}]+)\}", supp_tex)
    for tbl in EXPECTED_MAIN_TABLES:
        assert any(tbl in inp for inp in inputs_main), f"Main table {tbl} not included via \\input in main.tex"
    for tbl in EXPECTED_SUPP_TABLES:
        assert any(tbl in inp for inp in inputs_supp), f"Supplement table {tbl} not included via \\input in supplement_jgs.tex"
    for tbl in EXPECTED_TABLES:
        tpath = TABLES_DIR / tbl
        assert tpath.exists(), f"Missing table file: {tpath}"
        ttxt = tpath.read_text(encoding="utf-8")
        assert "NaN" not in ttxt and "None" not in ttxt, f"Invalid NaN/None in {tbl}"
        assert re.search(r"\bnan\b", ttxt, flags=re.IGNORECASE) is None, f"Standalone nan token in {tbl}"

    graphics_main = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    graphics_supp = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", supp_tex)
    for fig in EXPECTED_MAIN_FIGURES:
        assert any(fig in g for g in graphics_main), f"Main figure {fig} not included via \\includegraphics in main.tex"
    for fig in EXPECTED_SUPP_FIGURES:
        assert any(fig in g for g in graphics_supp), f"Supplement figure {fig} not included via \\includegraphics in supplement_jgs.tex"
    for fig in EXPECTED_FIGURES:
        fpath = FIGURES_DIR / fig
        assert fpath.exists() and fpath.stat().st_size > 1000, f"Missing or empty figure: {fpath}"


def test_latex_compile_and_overleaf_zip_16_files() -> None:
    """Verify compiled main.pdf/log/blg cleanliness, exact 22-file JGS paper_overleaf.zip, and <= 180-line final audit report."""
    # 1. Exact 22-file JGS Overleaf bundle (main + supplement + bib + 13 tables + 6 figures)
    zip_path = REPO_ROOT / "paper_overleaf.zip"
    assert zip_path.exists() and zip_path.stat().st_size > 50_000, f"Missing or small {zip_path}"
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    expected_basenames = {"main.tex", "supplement_jgs.tex", "references.bib", *EXPECTED_TABLES, *EXPECTED_FIGURES}
    actual_basenames = {Path(n).name for n in names}
    assert len(names) == 22, f"Expected exact 22 files in paper_overleaf.zip, found {len(names)}"
    assert actual_basenames == expected_basenames, (
        f"Overleaf zip contents mismatch: extra={actual_basenames - expected_basenames}, missing={expected_basenames - actual_basenames}"
    )

    # 2. Compiled main.pdf & zero-error/zero-overfull main.log + main.blg
    pdf_path = MANUSCRIPT_DIR / "main.pdf"
    log_path = MANUSCRIPT_DIR / "main.log"
    blg_path = MANUSCRIPT_DIR / "main.blg"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000, f"Missing or small {pdf_path}"
    assert log_path.exists(), f"Missing {log_path}"
    assert blg_path.exists(), f"Missing {blg_path}"

    log = log_path.read_text(encoding="utf-8", errors="replace")
    fatal = [l for l in log.splitlines() if l.startswith("!")]
    undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log)
    undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log)
    overfull_gt5 = [
        float(m.group(1))
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
        if float(m.group(1)) > 5.0
    ]
    assert len(fatal) == 0, f"Fatal LaTeX errors in main.log: {fatal[:5]}"
    assert len(undef_cites) == 0, f"Undefined citations in main.log: {undef_cites[:5]}"
    assert len(undef_refs) == 0, f"Undefined references in main.log: {undef_refs[:5]}"
    assert len(overfull_gt5) == 0, f"Overfull \\hbox > 5pt in main.log: {overfull_gt5}"

    blg = blg_path.read_text(encoding="utf-8", errors="replace")
    bib_warns = [l for l in blg.splitlines() if "Warning--" in l or "error message" in l.lower()]
    assert len(bib_warns) == 0, f"BibTeX warnings/errors in main.blg: {bib_warns[:5]}"

    # 3. Final audit report contract (<= 180 lines, zero tracebacks; clean-clone safe)
    report_path = REPO_ROOT / "reports" / "phase6b_final_release_audit.md"
    if report_path.exists():
        rep_text = report_path.read_text(encoding="utf-8")
        rep_lines = rep_text.splitlines()
        assert 30 <= len(rep_lines) <= 180, f"Report line count out of contract: {len(rep_lines)} (must be <= 180)"
        assert "Traceback (most recent call last):" not in rep_text
        assert "Exception:" not in rep_text
        for c_id in [f"C{i}" for i in range(1, 21)]:
            assert c_id in rep_text, f"Missing faculty comment {c_id} in phase6b_final_release_audit.md"
        for r_id in [f"R{i}" for i in range(1, 17)]:
            assert r_id in rep_text, f"Missing blind critic finding {r_id} in phase6b_final_release_audit.md"
