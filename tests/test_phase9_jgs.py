"""Mandatory Phase 9 pytest invariants for compact JGS submission package & Round-3 faculty polish (DEC-013)."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"
TABLES_DIR = MANUSCRIPT_DIR / "tables"
REPORTS_DIR = REPO_ROOT / "reports"

JGS_MAIN_TABLES: tuple[str, ...] = (
    "table1_cohort_and_noise_anatomy.tex",
    "table2_rq1_selectivity.tex",
    "table3_quartile_ethical_audit.tex",
    "table6_contour3_behavioral_audit.tex",
    "table5_jgs_core_benchmark.tex",
    "table6_jgs_xai_core.tex",
)

JGS_SUPP_TABLES: tuple[str, ...] = (
    "table_s1_hyperparam_ablation.tex",
    "table2_livemonth_benchmark.tex",
    "table3_cohort3_benchmark.tex",
    "table4_contour1_noise_recovery.tex",
    "table5_contour2c_imbalance_sweep.tex",
    "table7_treeshap_xai_audit.tex",
    "table8_ablation_oot_multiseed.tex",
)

JGS_MAIN_FIGURES: tuple[str, ...] = (
    "fig3_contour2_3_real_harm.pdf",
    "fig1_pareto_and_imbalance.pdf",
    "fig4_treeshap_group_shift.pdf",
    "fig6_local_acute_explanations.pdf",
)

JGS_SUPP_FIGURES: tuple[str, ...] = (
    "fig2_contour1_noise_recovery.pdf",
    "fig5_treeshap_oracle_and_stability.pdf",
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


def _parse_first_float(cell: str) -> float:
    cleaned = cell.replace("\\textbf{", "").replace("}", "")
    m = re.search(r"([+-]?\d+\.\d+)", cleaned)
    assert m is not None, f"Could not parse float from LaTeX cell: {cell!r}"
    return float(m.group(1))


def test_dec013_recorded() -> None:
    """1. Confirm DEC-001 through DEC-013 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 14):
        tag = f"DEC-{idx:03d}"
        assert tag in text, f"{tag} missing from specs/decision_log.md"


def test_gitignore_clean_for_zenodo() -> None:
    """2. Assert .gitignore ignores local/raw/backup artifacts while keeping Zenodo release files trackable."""
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("git executable or .git directory unavailable")

    must_ignore = (
        "conversation.md",
        "submission_eswa/manuscript_eswa_blind.pdf",
        "reports/phase0_schema_audit.md",
        "data/raw/bwin/x.csv",
    )
    must_not_ignore = (
        "specs/decision_log.md",
        "manuscript/main.tex",
        "manuscript/supplement_jgs.tex",
        "experiments/phase8a_quartile_audit.json",
    )

    for rel in must_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Expected .gitignore to ignore {rel!r} (exit={res.returncode})"

    for rel in must_not_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0, f"Expected .gitignore NOT to ignore {rel!r}"


def test_jgs_length_and_round3_edits() -> None:
    """3. Validate JGS compact length, exact 6 tables & 4 figures, Round-3 edits (C1,C3,C6,C13,C14,C20,C23), and 41/41 cites."""
    main_tex = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")
    supp_tex = (MANUSCRIPT_DIR / "supplement_jgs.tex").read_text(encoding="utf-8")
    bib_text = (MANUSCRIPT_DIR / "references.bib").read_text(encoding="utf-8")
    manifest = json.loads((EXP_DIR / "verified_bib_manifest.json").read_text(encoding="utf-8"))

    # C1: Finding-led title
    assert "Truncates Low-Stake Problem Gamblers" in main_tex, "Missing C1 finding-led title in main.tex"

    # C3: Abstract <= 250 words with Control Latent FN clause (248 / 14.2% / +0.82 / +0.63 / 2.9e-95)
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.S)
    assert m_abs is not None, "Missing abstract in main.tex"
    abs_raw = m_abs.group(1)
    abs_clean = _strip_latex(abs_raw)
    abs_ws = [w for w in abs_clean.split() if re.search(r"[A-Za-z0-9]", w)]
    abs_al = re.findall(r"\b[A-Za-z0-9-]+\b", abs_clean)
    assert len(abs_ws) <= 250, f"Abstract whitespace words {len(abs_ws)} > 250"
    assert len(abs_al) <= 250, f"Abstract alphanumeric tokens {len(abs_al)} > 250"
    for tok in ("248", "14.2", "0.82", "0.63", "10^{-95}"):
        assert tok in abs_raw, f"Missing C3 Control Latent FN statistic {tok!r} in Abstract"

    # Compact JGS body prose length: strictly 5,000 <= words <= 7,200 (target 5,200-6,800)
    body_raw = main_tex.split(r"\begin{document}")[1].split(r"\bibliographystyle")[0]
    body_clean = _strip_latex(body_raw)
    body_ws = [w for w in body_clean.split() if re.search(r"[A-Za-z0-9]", w)]
    assert 5000 <= len(body_ws) <= 7200, f"Main body word count {len(body_ws)} outside [5000, 7200]"
    assert 5200 <= len(body_ws) <= 6800, f"Main body word count {len(body_ws)} outside JGS exit gate [5200, 6800]"

    # Exact 6 main tables and exact 4 main figures in main.tex
    inputs = re.findall(r"\\input\{([^}]+)\}", main_tex)
    assert len(inputs) == 6, f"Expected exact 6 main \\input tables in main.tex, found {len(inputs)}: {inputs}"
    assert [Path(p).name for p in inputs] == list(JGS_MAIN_TABLES)

    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    assert len(graphics) == 4, f"Expected exact 4 main \\includegraphics figures in main.tex, found {len(graphics)}: {graphics}"
    assert [Path(p).name for p in graphics] == list(JGS_MAIN_FIGURES)

    # C14: exact +13.5--17.4 pp (zero +14--17 pp)
    assert "13.5" in main_tex and "17.4" in main_tex, "Missing C14 exact 13.5--17.4 pp in main.tex"
    assert re.search(r"14\s*(?:--|-|–)\s*17\s*(?:~|\s)*pp", main_tex) is None, "Legacy '14--17 pp' still in main.tex"

    # C13: Split RQ1 selectivity & quartile audit tables, explicit Stake--FNL vs Prune rho labels
    t3_tex = (TABLES_DIR / "table3_quartile_ethical_audit.tex").read_text(encoding="utf-8")
    assert "Stake--FNL" in t3_tex or "Stake-FNL" in t3_tex, "Missing C13 explicit Stake--FNL label in Table 3"
    assert "Prune $\\rho=-0.744$" in t3_tex, "Missing C13 explicit Prune rho=-0.744 in Table 3"
    assert "Overall / Gradient" not in t3_tex, "Legacy ambiguous 'Overall / Gradient' row still in Table 3"

    # Table 5 Panel C exact 25-fold fold-local parity (16 rows, max err <= 0.0015, zero sign inversions)
    t5_tex = (TABLES_DIR / "table5_jgs_core_benchmark.tex").read_text(encoding="utf-8")
    m_pc = re.search(
        r"Panel C:.*?\\midrule\s*\nCohort / BB / Metric.*?\\midrule\s*\n(.*?)\\bottomrule",
        t5_tex,
        flags=re.S,
    )
    assert m_pc is not None, "Missing Panel C in table5_jgs_core_benchmark.tex"
    pc_rows = [ln.strip() for ln in m_pc.group(1).splitlines() if ln.strip() and "&" in ln]
    assert len(pc_rows) == 16, f"Expected 16 rows in Table 5 Panel C, found {len(pc_rows)}"
    for row in pc_rows:
        cols = [c.strip() for c in row.rstrip("\\").split("&")]
        m_1a, m_1b, m_6 = _parse_first_float(cols[1]), _parse_first_float(cols[2]), _parse_first_float(cols[4])
        nb_1a, nb_1b = _parse_first_float(cols[5]), _parse_first_float(cols[6])
        assert abs((m_6 - m_1a) - nb_1a) <= 0.0015, f"Table 5C parity error (6-1a) on {cols[0]}"
        assert abs((m_6 - m_1b) - nb_1b) <= 0.0015, f"Table 5C parity error (6-1b) on {cols[0]}"

    # C6: Class-specific dispersion note in Proposition 1
    assert r"\sigma_0" in main_tex and r"\sigma_1" in main_tex, "Missing C6 class-specific dispersion note in main.tex"

    # C20: Upstream shap issue-report sentence in BOTH main.tex and supplement_jgs.tex
    c20_phrase = "upstream issue report is being filed with the"
    assert c20_phrase in main_tex and "test\\_phase4\\_xai.py" in main_tex, "Missing C20 shap bug-report sentence in main.tex"
    assert c20_phrase in supp_tex and "test\\_phase4\\_xai.py" in supp_tex, "Missing C20 shap bug-report sentence in supplement_jgs.tex"

    # C23: Live Zenodo Concept DOI appears strictly once in Data and Code Availability (no placeholder left)
    assert "zenodo.XXXXXXX" not in main_tex, "Legacy zenodo.XXXXXXX placeholder still in main.tex"
    assert main_tex.count("10.5281/zenodo.25540629") == 1, "Expected live Zenodo Concept DOI strictly once in main.tex"

    # 41/41 verified bib keys resolved with 0 undefined and 0 uncited in main.tex
    verified_keys = {
        e["bib_key"]
        for e in manifest["entries"]
        if e.get("status") == "VERIFIED_INCLUDE" and int(e.get("http_status", 0)) == 200
    }
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    assert len(verified_keys) == 41 and bib_keys == verified_keys
    cited_main = {
        k.strip()
        for m in re.finditer(r"\\cite(?:alp|alt|p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", main_tex)
        for k in m.group(1).split(",")
    }
    assert cited_main == bib_keys, (
        f"Citation mismatch in main.tex: undef={sorted(cited_main - bib_keys)}, uncited={sorted(bib_keys - cited_main)}"
    )


def test_jgs_builds_and_overleaf_zip() -> None:
    """4. Verify main.pdf (<=22 pp, clean), supplement_jgs.pdf (clean, 95 Holm rows), cover letter, and isolated zip build."""
    # Main manuscript PDF & logs
    main_pdf = MANUSCRIPT_DIR / "main.pdf"
    main_log = (MANUSCRIPT_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
    main_blg = (MANUSCRIPT_DIR / "main.blg").read_text(encoding="utf-8", errors="replace")
    assert main_pdf.exists() and main_pdf.stat().st_size > 100_000

    m_pg = re.search(r"Output written on main\.pdf \((\d+) pages", main_log)
    assert m_pg is not None, "Could not parse page count from manuscript/main.log"
    main_pages = int(m_pg.group(1))
    assert main_pages <= 22, f"main.pdf has {main_pages} pages > 22 JGS limit"

    assert not [l for l in main_log.splitlines() if l.startswith("!")]
    assert not re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", main_log)
    assert not re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", main_log)
    ov_main = [
        float(m.group(1))
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", main_log)
        if float(m.group(1)) > 5.0
    ]
    assert not ov_main, f"Overfull \\hbox > 5pt in main.log: {ov_main}"
    assert not [l for l in main_blg.splitlines() if "Warning--" in l or "error message" in l.lower()]

    # Online Supplementary Information PDF, logs, and exact 95 Holm ledger rows
    supp_pdf = MANUSCRIPT_DIR / "supplement_jgs.pdf"
    supp_log = (MANUSCRIPT_DIR / "supplement_jgs.log").read_text(encoding="utf-8", errors="replace")
    supp_tex = (MANUSCRIPT_DIR / "supplement_jgs.tex").read_text(encoding="utf-8")
    assert supp_pdf.exists() and supp_pdf.stat().st_size > 100_000
    assert not [l for l in supp_log.splitlines() if l.startswith("!")]
    assert not re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", supp_log)
    ov_supp = [
        float(m.group(1))
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", supp_log)
        if float(m.group(1)) > 5.0
    ]
    assert not ov_supp, f"Overfull \\hbox > 5pt in supplement_jgs.log: {ov_supp}"

    with (EXP_DIR / "phase7_holm95_ledger.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_ids = {r["id"] for r in csv.DictReader(fh)}
    assert len(csv_ids) == 95
    for tid in csv_ids:
        assert tid.replace("_", "\\_") in supp_tex, f"Missing Holm-95 test ID {tid} in supplement_jgs.tex"

    # Cover letter
    cover = MANUSCRIPT_DIR / "cover_letter_jgs.txt"
    assert cover.exists() and cover.stat().st_size > 1000
    cover_txt = cover.read_text(encoding="utf-8")
    assert "Journal of Gambling Studies" in cover_txt
    assert "Ghaharian et al. (2026)" in cover_txt
    assert "subscription" in cover_txt.lower() and "Zenodo" in cover_txt

    # Isolated temp-directory compile of paper_overleaf.zip (main.tex [0,0,0,0] & supplement_jgs.tex [0,0])
    zip_path = REPO_ROOT / "paper_overleaf.zip"
    assert zip_path.exists() and zip_path.stat().st_size > 100_000
    expected_bundle = {
        "main.tex",
        "supplement_jgs.tex",
        "references.bib",
        *JGS_MAIN_TABLES,
        *JGS_SUPP_TABLES,
        *JGS_MAIN_FIGURES,
        *JGS_SUPP_FIGURES,
    }
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 22, f"Expected exact 22 files in paper_overleaf.zip, got {len(names)}"
        assert {Path(n).name for n in names} == expected_bundle
        if shutil.which("pdflatex") and shutil.which("bibtex"):
            with tempfile.TemporaryDirectory() as tmpd:
                zf.extractall(tmpd)
                mdir = Path(tmpd) / "manuscript"
                main_rcs = [
                    subprocess.run(c, cwd=mdir, capture_output=True, text=True, check=False).returncode
                    for c in (
                        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                        ["bibtex", "main"],
                        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                    )
                ]
                supp_rcs = [
                    subprocess.run(c, cwd=mdir, capture_output=True, text=True, check=False).returncode
                    for c in (
                        ["pdflatex", "-interaction=nonstopmode", "supplement_jgs.tex"],
                        ["pdflatex", "-interaction=nonstopmode", "supplement_jgs.tex"],
                    )
                ]
                assert main_rcs == [0, 0, 0, 0], f"Isolated main.tex compile failed: {main_rcs}"
                assert supp_rcs == [0, 0], f"Isolated supplement_jgs.tex compile failed: {supp_rcs}"


def test_phase9_report_contract() -> None:
    """5. Verify reports/phase9_jgs_release_audit.md is <= 130 lines with zero tracebacks (skipped on clean clones)."""
    rep_path = REPORTS_DIR / "phase9_jgs_release_audit.md"
    if not rep_path.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({rep_path.name})")
    text = rep_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 20 <= len(lines) <= 130, f"Report line count {len(lines)} violates strictly <= 130 line contract"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    for cid in ("C1", "C3", "C6", "C13", "C14", "C20", "C23"):
        assert cid in text, f"Missing Round-3 item {cid} in phase9_jgs_release_audit.md"
