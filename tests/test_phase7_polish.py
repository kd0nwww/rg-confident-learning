"""Mandatory Phase 7 pytest invariants for pre-submission polish (DEC-010: V1-V4, V6-V11)."""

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
    "fig1_pareto_and_imbalance.pdf",
    "fig2_contour1_noise_recovery.pdf",
    "fig3_contour2_3_real_harm.pdf",
    "fig4_treeshap_group_shift.pdf",
    "fig5_treeshap_oracle_and_stability.pdf",
    "fig6_local_acute_explanations.pdf",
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


def _parse_first_float(cell: str) -> float:
    cleaned = cell.replace("\\textbf{", "").replace("}", "")
    m = re.search(r"([+-]?\d+\.\d+)", cleaned)
    assert m is not None, f"Could not parse float from LaTeX cell: {cell!r}"
    return float(m.group(1))


def test_dec010_recorded() -> None:
    """1. Confirm DEC-001 through DEC-010 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 10):
        assert f"DEC-00{idx}" in text, f"DEC-00{idx} missing from specs/decision_log.md"
    assert "DEC-010" in text, "DEC-010 missing from specs/decision_log.md"


def test_v1_table8c_fold_local_exact_parity() -> None:
    """2. Verify every row of Table 8 Panel C satisfies exact 25-fold parity (<=0.002) with zero sign inversions."""
    t8_path = TABLES_DIR / "table8_ablation_oot_multiseed.tex"
    assert t8_path.exists(), f"Missing {t8_path}"
    tex = t8_path.read_text(encoding="utf-8")
    assert "25-Fold" in tex or "25-fold" in tex, "Panel C header must specify 25-fold fold-local means +/- SD"

    m_panel = re.search(
        r"Panel C:.*?\\midrule\s*\nCohort / BB / Metric.*?\\midrule\s*\n(.*?)\\bottomrule",
        tex,
        flags=re.S,
    )
    assert m_panel is not None, "Could not locate Panel C data rows in table8_ablation_oot_multiseed.tex"

    rows = [ln.strip() for ln in m_panel.group(1).splitlines() if ln.strip() and "&" in ln]
    assert len(rows) == 16, f"Expected 16 data rows in Panel C, parsed {len(rows)}"

    max_err = 0.0
    for row in rows:
        cols = [c.strip() for c in row.rstrip("\\").split("&")]
        assert len(cols) == 7, f"Expected 7 columns in Panel C row, got {len(cols)}: {row}"
        label = cols[0]
        m_1a = _parse_first_float(cols[1])
        m_1b = _parse_first_float(cols[2])
        m_6 = _parse_first_float(cols[4])
        nb_1a = _parse_first_float(cols[5])
        nb_1b = _parse_first_float(cols[6])

        err_1a = abs((m_6 - m_1a) - nb_1a)
        err_1b = abs((m_6 - m_1b) - nb_1b)
        max_err = max(max_err, err_1a, err_1b)

        assert err_1a <= 0.002, f"V1 parity fail (6-1a) on {label}: ({m_6} - {m_1a}) vs {nb_1a} (err={err_1a:.5f})"
        assert err_1b <= 0.002, f"V1 parity fail (6-1b) on {label}: ({m_6} - {m_1b}) vs {nb_1b} (err={err_1b:.5f})"

        # Zero sign inversions whenever contrast is non-zero
        if abs(nb_1a) > 1e-4 and abs(m_6 - m_1a) > 1e-4:
            assert (m_6 - m_1a) * nb_1a > 0, f"V1 sign inversion (6-1a) on {label}: {m_6 - m_1a} vs {nb_1a}"
        if abs(nb_1b) > 1e-4 and abs(m_6 - m_1b) > 1e-4:
            assert (m_6 - m_1b) * nb_1b > 0, f"V1 sign inversion (6-1b) on {label}: {m_6 - m_1b} vs {nb_1b}"

    assert max_err <= 0.0015, f"V1 max rounding error {max_err:.5f} exceeds 0.0015 target"


def test_v2_c1b_3seed_exact_parity() -> None:
    """3. Verify Table 8A C1B 5% FP35/0 matches Table 5 Panel B identically (atol=0.001) across Arm 1a/1b/5a/6 LGB & CB."""
    c1b_json = EXP_DIR / "phase7_c1b_3seed.json"
    assert c1b_json.exists(), f"Missing {c1b_json}"
    p7 = json.loads(c1b_json.read_text(encoding="utf-8"))
    assert p7["seeds"] == [42, 43, 44], f"Expected seeds [42, 43, 44], got {p7['seeds']}"

    t4_tex = (TABLES_DIR / "table4_contour1_noise_recovery.tex").read_text(encoding="utf-8")
    t8_tex = (TABLES_DIR / "table8_ablation_oot_multiseed.tex").read_text(encoding="utf-8")
    assert "C1B 5\\% FP35/0 PR ($\\text{ECE}_q$)" in t8_tex, "Table 8A must label C1B 5% FP35/0 PR (ECE_q)"

    # Parse Table 5 Panel B (table4_contour1_noise_recovery.tex) rows for 5% FP35/FN0 LGB & CB
    # Columns: Config, BB, Oracle(2), 1a(3), 1b(4), 2a(5), 2b(6), 5a(7), 5c(8), Arm 6(9), 7(10), 8(11)
    m_pb = re.search(r"Panel B:.*?\\bottomrule", t4_tex, flags=re.S)
    assert m_pb is not None, "Could not locate Panel B in table4_contour1_noise_recovery.tex"
    t5b_vals: dict[tuple[str, str], tuple[float, float]] = {}
    col_idx_map = {"arm1a": 3, "arm1b": 4, "arm5a": 7, "arm6": 9}
    for line in m_pb.group(0).splitlines():
        if line.strip().startswith("5\\% FP35/FN0 &"):
            parts = [p.strip() for p in line.strip().rstrip("\\").split("&")]
            bb = parts[1]
            for arm_k, cidx in col_idx_map.items():
                cell = parts[cidx].replace("\\textbf{", "").replace("}", "")
                pr_s, ece_s = cell.split("/")
                t5b_vals[(arm_k, bb)] = (float(pr_s), float(ece_s))
    assert len(t5b_vals) == 8, f"Expected 8 cells from Table 5B (4 arms x 2 BBs), parsed {len(t5b_vals)}"

    # Parse Table 8 Panel A last column for Arm 1a, Arm 1b, Arm 5a, Arm 6
    arm_prefix_map = {
        "Arm 1a: Raw Proxy": "arm1a",
        "Arm 1b: Raw Cal.": "arm1b",
        "Arm 5a: Cal-CL Prune": "arm5a",
        "\\textbf{Arm 6: AM-Cal-CL}": "arm6",
    }
    m_pa = re.search(r"Panel A:.*?\\midrule\s*\nVariant.*?\\midrule\s*\n(.*?)\\bottomrule", t8_tex, flags=re.S)
    assert m_pa is not None, "Could not locate Panel A in table8_ablation_oot_multiseed.tex"
    found_arms: set[str] = set()
    for line in m_pa.group(1).splitlines():
        if "&" not in line:
            continue
        parts = [p.strip() for p in line.strip().rstrip("\\").split("&")]
        arm_lbl = parts[0]
        if arm_lbl not in arm_prefix_map:
            continue
        arm_k = arm_prefix_map[arm_lbl]
        found_arms.add(arm_k)
        c1b_cell = parts[-1]  # e.g. "0.171/0.193 (0.033/0.026)"
        m = re.match(r"([0-9.]+)/([0-9.]+)\s*\(([0-9.]+)/([0-9.]+)\)", c1b_cell)
        assert m is not None, f"Unexpected C1B cell format in Table 8A for {arm_lbl}: {c1b_cell!r}"
        lgb_pr, cb_pr, lgb_ece, cb_ece = map(float, m.groups())
        assert lgb_pr == pytest.approx(t5b_vals[(arm_k, "LGB")][0], abs=0.001)
        assert lgb_ece == pytest.approx(t5b_vals[(arm_k, "LGB")][1], abs=0.001)
        assert cb_pr == pytest.approx(t5b_vals[(arm_k, "CB")][0], abs=0.001)
        assert cb_ece == pytest.approx(t5b_vals[(arm_k, "CB")][1], abs=0.001)

    assert found_arms == {"arm1a", "arm1b", "arm5a", "arm6"}, f"Missing shared arms in Table 8A: {found_arms}"


def test_v4_v9_bib_and_text_fixes() -> None:
    """4. Verify V4 bib/citation precision and V9 PULSNAR-inspired rename in references.bib & main.tex."""
    bib_text = (MANUSCRIPT_DIR / "references.bib").read_text(encoding="utf-8")
    main_text = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")

    # Griffiths & Auer (2016)
    m_gr = re.search(r"@article\{griffiths2016,(.*?)\n\}", bib_text, flags=re.S)
    assert m_gr is not None, "Missing griffiths2016 entry"
    assert "Mark D. Griffiths and Michael Auer" in m_gr.group(1)
    assert "31--33" in m_gr.group(1)
    assert "10.15406/mojamt.2016.02.00019" in m_gr.group(1)

    # Complete venue/DOI/arXiv fields on the 5 previously bare entries + zero ', 2026, 2026.'
    assert ", 2026, 2026." not in bib_text, "Duplicate ', 2026, 2026.' still in references.bib"
    bbl_path = MANUSCRIPT_DIR / "main.bbl"
    if bbl_path.exists():
        assert ", 2026, 2026." not in bbl_path.read_text(encoding="utf-8"), "Duplicate ', 2026, 2026.' in main.bbl"

    for key, required_tokens in (
        ("chibane2025", ("10.1007/978-3-032-34896-8_5", "Big Data Analytics and Knowledge Discovery")),
        ("idrees2026", ("Research Square Preprint", "10.21203/rs.3.rs-11432555/v1")),
        ("jiao2024", ("arXiv preprint arXiv:2403.15962", "10.48550/arXiv.2403.15962")),
        ("zhang2018", ("Advances in Neural Information Processing Systems", "8778--8788")),
        ("su2026", ("Garc{\\'\\i}a-Gil", "10.24963/ijcai.2026/540", "4849--4857")),
    ):
        m_ent = re.search(rf"@\w+\{{{key},(.*?)\n\}}", bib_text, flags=re.S)
        assert m_ent is not None, f"Missing {key} in references.bib"
        for tok in required_tokens:
            assert tok in m_ent.group(1), f"Missing required token {tok!r} in {key} entry"

    # Zero Challet-Bouju in Section 2.3 TreeSHAP paragraph
    m_s23 = re.search(r"\\label\{sec:rel_xai\}(.*?)\\section\{Data", main_text, flags=re.S)
    assert m_s23 is not None, "Could not locate Section 2.3 (sec:rel_xai)"
    assert "challetbouju" not in m_s23.group(1).lower(), "challetbouju2020 must be removed from Section 2.3"
    assert "andersson2025" in m_s23.group(1), "andersson2025 must appear in Section 2.3 TreeSHAP paragraph"

    # Arm 3b PULSNAR-inspired rename
    assert "PULSNAR-inspired" in main_text, "Missing 'PULSNAR-inspired' rename for Arm 3b in main.tex"
    assert "SNAR Sub-Cluster PU" in main_text, "Missing 'SNAR Sub-Cluster PU' label in main.tex"

    # V3 m1_all CatBoost comparator fix
    assert "5.29" in main_text and "5.00" in main_text, "Missing V3 CatBoost m1_all 5.00x vs 5.29x comparator"


def test_v10_holm95_ledger_and_clean_build() -> None:
    """5. Verify 95-row Holm ledger, Abstract <= 250w, clean main.log, isolated 16-file zip build [0,0,0,0], and <=160-line audit report."""
    # 1. Exact 95 data rows in experiments/phase7_holm95_ledger.csv + supplement_holm95.tex
    ledger_csv = EXP_DIR / "phase7_holm95_ledger.csv"
    assert ledger_csv.exists(), f"Missing {ledger_csv}"
    with ledger_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 95, f"Expected exact 95 rows in phase7_holm95_ledger.csv, got {len(rows)}"
    assert (MANUSCRIPT_DIR / "supplement_holm95.tex").exists(), "Missing manuscript/supplement_holm95.tex"

    # 2. Abstract <= 250 words
    tex = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    assert m_abs is not None
    abs_clean = _strip_latex(m_abs.group(1))
    assert len([w for w in abs_clean.split() if re.search(r"[A-Za-z0-9]", w)]) <= 250
    assert len(re.findall(r"\b[A-Za-z0-9-]+\b", abs_clean)) <= 250

    # 3. Clean manuscript/main.log & main.blg
    log = (MANUSCRIPT_DIR / "main.log").read_text(encoding="utf-8", errors="replace")
    blg = (MANUSCRIPT_DIR / "main.blg").read_text(encoding="utf-8", errors="replace")
    assert not [l for l in log.splitlines() if l.startswith("!")]
    assert not re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log)
    assert not re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log)
    overfull_gt5 = [
        float(m.group(1))
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
        if float(m.group(1)) > 5.0
    ]
    assert len(overfull_gt5) == 0, f"Overfull \\hbox > 5pt in main.log: {overfull_gt5}"
    assert not [l for l in blg.splitlines() if "Warning--" in l or "error message" in l.lower()]

    # 4. Exact 22-file JGS paper_overleaf.zip passing isolated temp compile [0,0,0,0]
    zip_path = REPO_ROOT / "paper_overleaf.zip"
    assert zip_path.exists() and zip_path.stat().st_size > 50_000
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 22, f"Expected exact 22 files in paper_overleaf.zip, found {len(names)}"
        assert {Path(n).name for n in names} == EXPECTED_OVERLEAF_BASENAMES
        if shutil.which("pdflatex") and shutil.which("bibtex"):
            with tempfile.TemporaryDirectory() as tmpd:
                zf.extractall(tmpd)
                main_candidates = list(Path(tmpd).rglob("main.tex"))
                assert len(main_candidates) == 1, f"Expected single main.tex in zip, found {main_candidates}"
                compile_dir = main_candidates[0].parent
                cmds = [
                    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                    ["bibtex", "main"],
                    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ]
                rcs = [
                    subprocess.run(c, cwd=compile_dir, capture_output=True, text=True, check=False).returncode
                    for c in cmds
                ]
                assert rcs == [0, 0, 0, 0], f"Isolated paper_overleaf.zip compile failed: {rcs}"

    # 5. Report contract (<= 160 lines; clean-clone safe)
    rep_path = REPORTS_DIR / "phase7_polish_audit.md"
    if rep_path.exists():
        rep_text = rep_path.read_text(encoding="utf-8")
        rep_lines = rep_text.splitlines()
        assert 20 <= len(rep_lines) <= 160, f"Report line count {len(rep_lines)} violates <= 160 lines"
        for vid in ("V1", "V2", "V3", "V4", "V6", "V7", "V8", "V9", "V10", "V11"):
            assert vid in rep_text, f"Missing {vid} mapping in phase7_polish_audit.md"
