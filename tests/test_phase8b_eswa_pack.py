"""Mandatory Phase 8B pytest invariants for ESWA double-blind submission package, named Overleaf sync, and repo hygiene."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
TABLES_DIR = MANUSCRIPT_DIR / "tables"
ESWA_DIR = REPO_ROOT / "submission_eswa"
REPORTS_DIR = REPO_ROOT / "reports"

BLIND_LEAK_TOKENS: tuple[str, ...] = (
    "Donetskov",
    "Mukhamedov",
    "Mekuria",
    "Ala-Too",
    "Bishkek",
    "Kyrgyzstan",
    "alatoo.edu.kg",
    "0009-0001-8121-7054",
    "0009-0005-6235-2954",
    "0000-0001-6207-8143",
)

EXPECTED_MAIN_TABLES: tuple[str, ...] = (
    "table1_cohort_and_noise_anatomy.tex",
    "table2_rq1_selectivity_and_quartiles.tex",
    "table2_livemonth_benchmark.tex",
    "table3_cohort3_benchmark.tex",
    "table4_contour1_noise_recovery.tex",
    "table5_contour2c_imbalance_sweep.tex",
    "table6_contour3_behavioral_audit.tex",
    "table7_treeshap_xai_audit.tex",
    "table8_ablation_oot_multiseed.tex",
)

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_pareto_and_imbalance.pdf",
    "fig2_contour1_noise_recovery.pdf",
    "fig3_contour2_3_real_harm.pdf",
    "fig4_treeshap_group_shift.pdf",
    "fig5_treeshap_oracle_and_stability.pdf",
    "fig6_local_acute_explanations.pdf",
)

EXPECTED_OVERLEAF_BASENAMES: set[str] = {
    "main.tex",
    "supplement_jgs.tex",
    "references.bib",
    "table1_cohort_and_noise_anatomy.tex",
    "table2_rq1_selectivity.tex",
    "table3_quartile_ethical_audit.tex",
    "table6_contour3_behavioral_audit.tex",
    "table5_jgs_core_benchmark.tex",
    "table6_jgs_xai_core.tex",
    "table_s1_hyperparam_ablation.tex",
    "table2_livemonth_benchmark.tex",
    "table3_cohort3_benchmark.tex",
    "table4_contour1_noise_recovery.tex",
    "table5_contour2c_imbalance_sweep.tex",
    "table7_treeshap_xai_audit.tex",
    "table8_ablation_oot_multiseed.tex",
    *EXPECTED_FIGURES,
}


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


def _assert_clean_latex_logs(log_path: Path, blg_path: Path) -> None:
    assert log_path.exists(), f"Missing LaTeX log: {log_path}"
    assert blg_path.exists(), f"Missing BibTeX log: {blg_path}"
    log = log_path.read_text(encoding="utf-8", errors="replace")
    blg = blg_path.read_text(encoding="utf-8", errors="replace")

    fatal = [ln for ln in log.splitlines() if ln.startswith("!")]
    undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log)
    undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log)
    overfull_gt5 = [
        float(m.group(1))
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
        if float(m.group(1)) > 5.0
    ]
    bib_warns = [
        ln
        for ln in blg.splitlines()
        if "Warning--" in ln or "error message" in ln.lower() or "I couldn't open" in ln
    ]

    assert not fatal, f"Fatal LaTeX errors in {log_path.name}: {fatal[:5]}"
    assert not undef_cites, f"Undefined citations in {log_path.name}: {undef_cites[:5]}"
    assert not undef_refs, f"Undefined references in {log_path.name}: {undef_refs[:5]}"
    assert not overfull_gt5, f"Overfull \\hbox > 5pt in {log_path.name}: {overfull_gt5}"
    assert not bib_warns, f"BibTeX warnings/errors in {blg_path.name}: {bib_warns[:5]}"


def test_dec012_and_repo_hygiene() -> None:
    """1. Verify DEC-012 is logged and .gitignore hides reports/** while keeping reports/.gitkeep."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists()
    text = log_path.read_text(encoding="utf-8")
    assert "DEC-012" in text, "DEC-012 missing from specs/decision_log.md"

    gi_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reports/**" in gi_text, ".gitignore must exclude reports/**"
    assert "!reports/.gitkeep" in gi_text, ".gitignore must preserve !reports/.gitkeep"
    assert (REPORTS_DIR / ".gitkeep").exists(), "Missing reports/.gitkeep"


def test_double_blind_zero_author_institution_leaks() -> None:
    """2. Verify ZERO author, institution, email, or ORCID leaks across all anonymized ESWA review files."""
    if not ESWA_DIR.exists():
        pytest.skip("Clean-clone skip: gitignored submission_eswa/ backup not present")
    blind_files = (
        ESWA_DIR / "manuscript_eswa_blind.tex",
        ESWA_DIR / "supplement_eswa.tex",
        ESWA_DIR / "decision_log_blind.md",
    )
    for path in blind_files:
        assert path.exists(), f"Missing anonymized ESWA file: {path}"
        low = path.read_text(encoding="utf-8").lower()
        leaks = [tok for tok in BLIND_LEAK_TOKENS if tok.lower() in low]
        assert not leaks, f"Double-blind leak(s) {leaks} detected in {path.name}"


def test_eswa_highlights_strictly_le_85_chars() -> None:
    """3. Verify submission_eswa/highlights_eswa.txt has exact 5 bullets, each strictly <= 85 characters including spaces."""
    if not ESWA_DIR.exists():
        pytest.skip("Clean-clone skip: gitignored submission_eswa/ backup not present")
    hl_path = ESWA_DIR / "highlights_eswa.txt"
    assert hl_path.exists(), f"Missing {hl_path}"
    lines = [ln.rstrip("\r\n") for ln in hl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5, f"Expected exact 5 highlights bullets, found {len(lines)}"
    for idx, line in enumerate(lines, start=1):
        assert len(line) <= 85, f"Highlight bullet {idx} exceeds 85 chars ({len(line)} chars): {line!r}"


def test_eswa_blind_manuscript_contracts_and_41_citations() -> None:
    """4. Validate elsarticle class, <=15w title, <=250w Abstract, 6 keywords, tightened body, 41/41 cites, and C14-C41."""
    if not ESWA_DIR.exists():
        pytest.skip("Clean-clone skip: gitignored submission_eswa/ backup not present")
    tex_path = ESWA_DIR / "manuscript_eswa_blind.tex"
    bib_path = MANUSCRIPT_DIR / "references.bib"
    manifest_path = EXP_DIR / "verified_bib_manifest.json"
    assert tex_path.exists() and bib_path.exists() and manifest_path.exists()

    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # elsarticle class & elsarticle-harv bibliography style
    assert r"\documentclass[preprint,12pt,authoryear]{elsarticle}" in tex
    assert r"\bibliographystyle{elsarticle-harv}" in tex

    # Title <= 15 words
    m_title = re.search(r"\\title\{([^}]+)\}", tex)
    assert m_title is not None, "Missing \\title{...} in manuscript_eswa_blind.tex"
    title_words = re.findall(r"[A-Za-z0-9]+", m_title.group(1))
    assert len(title_words) <= 15, f"Title exceeds 15 words ({len(title_words)}): {m_title.group(1)!r}"

    # Abstract <= 250 words (whitespace & alphanumeric) centering high-intensity stake truncation
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    assert m_abs is not None, "Missing abstract in manuscript_eswa_blind.tex"
    abs_raw = m_abs.group(1)
    abs_clean = _strip_latex(abs_raw)
    abs_ws = [w for w in abs_clean.split() if re.search(r"[A-Za-z0-9]", w)]
    abs_alnum = re.findall(r"\b[A-Za-z0-9-]+\b", abs_clean)
    assert len(abs_ws) <= 250, f"ESWA blind Abstract whitespace word count {len(abs_ws)} > 250"
    assert len(abs_alnum) <= 250, f"ESWA blind Abstract alphanumeric token count {len(abs_alnum)} > 250"
    for required_stat in ("93.2", "14.2", "6.56", "0.988", "44.1", "10.1", "64.1", "0.719"):
        assert required_stat in abs_raw, f"Missing headline Abstract metric {required_stat!r}"

    # Exact 6 keywords
    m_kw = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", tex, flags=re.S)
    assert m_kw is not None, "Missing keyword environment in manuscript_eswa_blind.tex"
    kws = [k.strip() for k in m_kw.group(1).split(r"\sep") if k.strip()]
    assert len(kws) == 6, f"Expected exact 6 keywords, found {len(kws)}: {kws}"

    # Tightened body word count (~8,500-9,500 prose words)
    body_raw = tex.split(r"\begin{document}")[1].split(r"\bibliographystyle")[0]
    body_clean = _strip_latex(body_raw)
    body_ws = [w for w in body_clean.split() if re.search(r"[A-Za-z0-9]", w)]
    assert 7500 <= len(body_ws) <= 10000, f"Tightened body word count {len(body_ws)} outside [7500, 10000]"

    # 41/41 verified citations resolved (incl. nikpour2026, abusitta2024, abellan2018)
    verified_keys = {
        e["bib_key"]
        for e in manifest["entries"]
        if e.get("status") == "VERIFIED_INCLUDE" and int(e.get("http_status", 0)) == 200
    }
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    assert len(verified_keys) == 41 and bib_keys == verified_keys
    cited_keys = {
        k.strip()
        for m in re.finditer(r"\\cite(?:alp|alt|p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", tex)
        for k in m.group(1).split(",")
    }
    assert cited_keys == bib_keys, (
        f"Citation mismatch in manuscript_eswa_blind.tex: undef={sorted(cited_keys - bib_keys)}, "
        f"uncited={sorted(bib_keys - cited_keys)}"
    )
    for eswa_key in ("nikpour2026", "abusitta2024", "abellan2018"):
        assert eswa_key in cited_keys, f"Missing required ESWA citation {eswa_key}"

    # All 9 main tables & 6 figures included and resolved
    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    for tbl in EXPECTED_MAIN_TABLES:
        assert any(tbl in inp for inp in inputs), f"Table {tbl} missing from manuscript_eswa_blind.tex"
    for rel in inputs:
        assert (ESWA_DIR / rel).resolve().exists(), f"Unresolved \\input in blind tex: {rel}"

    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for fig in EXPECTED_FIGURES:
        assert any(fig in g for g in graphics), f"Figure {fig} missing from manuscript_eswa_blind.tex"
    for rel in graphics:
        assert (ESWA_DIR / rel).resolve().exists(), f"Unresolved \\includegraphics in blind tex: {rel}"

    # Key C14/C16/C39/C40/C41 markers and zero placeholders
    assert "of the predicted order of magnitude" in tex, "Missing C16 phrasing"
    assert "Google Gemini" in tex and "Antigravity IDE" in tex, "Missing C41 explicit AI disclosure"
    assert "zenodo.XXXXXXX" in tex, "Missing C40 Zenodo archival slot"
    for tok in ("TODO", "TBD", "FIXME", "XXX"):
        assert re.search(rf"\b{tok}\b", tex) is None, f"Placeholder {tok} found in manuscript_eswa_blind.tex"


def test_both_manuscript_builds_eswa_pack_and_overleaf_zip() -> None:
    """5. Verify clean logs for ESWA backup (when present) and manuscript/main, plus 22-file JGS Overleaf zip."""
    if ESWA_DIR.exists():
        for fname in (
            "manuscript_eswa_blind.pdf",
            "title_page_eswa.tex",
            "title_page_eswa.pdf",
            "supplement_eswa.tex",
            "supplement_eswa.pdf",
            "highlights_eswa.txt",
            "cover_letter_eswa.txt",
            "decision_log_blind.md",
        ):
            p = ESWA_DIR / fname
            assert p.exists() and p.stat().st_size > 200, f"Missing or empty ESWA artifact: {p}"
        for fig in EXPECTED_FIGURES:
            fp = ESWA_DIR / "figures" / fig
            assert fp.exists() and fp.stat().st_size > 1000, f"Missing ESWA figure copy: {fp}"
        _assert_clean_latex_logs(ESWA_DIR / "manuscript_eswa_blind.log", ESWA_DIR / "manuscript_eswa_blind.blg")

    _assert_clean_latex_logs(MANUSCRIPT_DIR / "main.log", MANUSCRIPT_DIR / "main.blg")

    # Verified 22-file JGS Overleaf bundle
    zip_path = REPO_ROOT / "paper_overleaf.zip"
    assert zip_path.exists() and zip_path.stat().st_size > 50_000
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    assert len(names) == 22, f"Expected exact 22 files in paper_overleaf.zip, got {len(names)}"
    assert {Path(n).name for n in names} == EXPECTED_OVERLEAF_BASENAMES


def test_phase8b_report_contract() -> None:
    """6. Verify reports/phase8b_eswa_release_audit.md is <= 140 lines with zero tracebacks (skipped on clean clones)."""
    rep_path = REPORTS_DIR / "phase8b_eswa_release_audit.md"
    if not rep_path.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({rep_path.name})")
    text = rep_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 20 <= len(lines) <= 140, f"Report line count {len(lines)} violates <= 140 line contract"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    assert re.search(r"\bUSERID\s*[:=]\s*\d{5,}\b", text, flags=re.IGNORECASE) is None
