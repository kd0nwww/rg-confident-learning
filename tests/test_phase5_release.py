"""Mandatory Phase 5 pytest invariants for manuscript, tables, notebook, README, and release reproduction."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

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

EXPECTED_TABLES: tuple[str, ...] = (
    *EXPECTED_MAIN_TABLES,
    *EXPECTED_SUPP_TABLES,
    "table2_rq1_selectivity_and_quartiles.tex",
)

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


def test_dec007_recorded() -> None:
    """Verify DEC-001 through DEC-007 exist in specs/decision_log.md."""
    log_path = REPO_ROOT / "specs" / "decision_log.md"
    assert log_path.exists(), f"Missing {log_path}"
    text = log_path.read_text(encoding="utf-8")
    for idx in range(1, 8):
        tag = f"DEC-00{idx}"
        assert tag in text, f"{tag} missing from specs/decision_log.md"


def test_all_latex_tables_valid_and_synced() -> None:
    """Verify all 7 booktabs LaTeX tables exist, contain zero NaN/None/TODO, and match frozen JSON metrics."""
    p35 = json.loads((EXP_DIR / "phase3_5_upgrades.json").read_text(encoding="utf-8"))
    p4 = json.loads((EXP_DIR / "phase4_xai_audit.json").read_text(encoding="utf-8"))
    p6 = json.loads((EXP_DIR / "phase6a_hardening.json").read_text(encoding="utf-8"))

    table_texts: dict[str, str] = {}
    for fname in EXPECTED_TABLES:
        path = TABLES_DIR / fname
        assert path.exists(), f"Missing generated LaTeX table: {path}"
        txt = path.read_text(encoding="utf-8")
        assert len(txt.strip()) > 200, f"LaTeX table unexpectedly short: {fname}"
        assert "\\toprule" in txt and "\\bottomrule" in txt, f"Missing booktabs rules in {fname}"
        assert "NaN" not in txt and "None" not in txt and "TODO" not in txt, f"Invalid token in {fname}"
        assert re.search(r"\bnan\b", txt, flags=re.IGNORECASE) is None, f"Standalone nan token in {fname}"
        table_texts[fname] = txt

    # Spot-check exact numerical synchronization against frozen Phase 3.5 & Phase 4 JSONs
    lm_lgb_rho = p35["contour2"]["contour_2a_livemonth_prospective"]["backbones"]["lightgbm"]["arms"]["arm6_am_cal_cl"]["all_spearman_fnl"]
    lm_cb_rho = p35["contour2"]["contour_2a_livemonth_prospective"]["backbones"]["catboost"]["arms"]["arm6_am_cal_cl"]["all_spearman_fnl"]
    assert f"{lm_lgb_rho:.3f}" in table_texts["table2_livemonth_benchmark.tex"]
    assert f"{lm_cb_rho:.3f}" in table_texts["table2_livemonth_benchmark.tex"]
    assert f"{lm_lgb_rho:.3f}" in table_texts["table5_jgs_core_benchmark.tex"]
    assert f"{lm_cb_rho:.3f}" in table_texts["table5_jgs_core_benchmark.tex"]

    r3_burn = p35["contour3_arm6"]["livemonth_doa"]["lightgbm"]["r3_176_clean_pg"]["burn_top5pct_ret_pct"]
    sel_lm = p6["block_b"]["livemonth_doa_530_closers"]["fold_mean_rate"]["arms"]["arm6_am_cal_cl"]["selectivity_vs_1"]["est"]
    ac_ret = p35["contour3_arm6"]["cohort3a_full"]["lightgbm"]["acute_active_span_le30d"]["retained_pct"]
    assert f"{r3_burn:.1f}\\%" in table_texts["table6_contour3_behavioral_audit.tex"]
    assert f"{sel_lm:.3f}" in table_texts["table2_rq1_selectivity.tex"]
    assert f"{sel_lm:.3f}" in table_texts["table2_rq1_selectivity_and_quartiles.tex"]
    assert f"{sel_lm:.3f}" in table_texts["table6_contour3_behavioral_audit.tex"]
    assert f"{ac_ret:.1f}\\%" in table_texts["table6_contour3_behavioral_audit.tex"]

    stab_lgb = p4["cohorts"]["livemonth_doa"]["backbones"]["lightgbm"]["tree_path_dependent"]["cross_fold_stability"]["arm6_am_cal_cl"]["spearman_rho_mean"]
    stab_cb = p4["cohorts"]["livemonth_doa"]["backbones"]["catboost"]["tree_path_dependent"]["cross_fold_stability"]["arm6_am_cal_cl"]["spearman_rho_mean"]
    assert f"{stab_lgb:.3f}" in table_texts["table7_treeshap_xai_audit.tex"]
    assert f"{stab_cb:.3f}" in table_texts["table7_treeshap_xai_audit.tex"]
    assert f"{stab_lgb:.3f}" in table_texts["table6_jgs_xai_core.tex"]
    assert f"{stab_cb:.3f}" in table_texts["table6_jgs_xai_core.tex"]


def test_manuscript_citations_and_references_resolved() -> None:
    """Validate main.tex syntax hygiene, 100% resolved cites/refs/inputs/figures, and >= 5,500 body words."""
    main_path = MANUSCRIPT_DIR / "main.tex"
    bib_path = MANUSCRIPT_DIR / "references.bib"
    assert main_path.exists(), f"Missing {main_path}"
    assert bib_path.exists(), f"Missing {bib_path}"

    tex = main_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # 1. Zero placeholders
    for tok in ("TODO", "TBD", "FIXME", "XXX"):
        assert re.search(rf"\b{tok}\b", tex) is None, f"Placeholder {tok} found in main.tex"

    # 2. Every \cite / \citep / \citet key exists in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    assert len(bib_keys) >= 25, f"Expected >=25 verified bib entries, found {len(bib_keys)}"
    cite_keys: set[str] = set()
    for m in re.finditer(r"\\cite(?:alp|alt|p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cite_keys.add(k.strip())
    assert len(cite_keys) >= 25, f"Expected >=25 cited keys, found {len(cite_keys)}"
    missing_cites = cite_keys - bib_keys
    assert not missing_cites, f"Undefined citation keys in main.tex: {missing_cites}"

    # 3. Every \input{} and \includegraphics{} resolves on disk across main.tex + supplement_jgs.tex
    supp_path = MANUSCRIPT_DIR / "supplement_jgs.tex"
    assert supp_path.exists(), f"Missing {supp_path}"
    supp_tex = supp_path.read_text(encoding="utf-8")

    inputs_main = re.findall(r"\\input\{([^}]+)\}", tex)
    inputs_supp = re.findall(r"\\input\{([^}]+)\}", supp_tex)
    for rel in (*inputs_main, *inputs_supp):
        target = (MANUSCRIPT_DIR / rel).resolve()
        assert target.exists(), f"Unresolved \\input target: {rel} -> {target}"
    for tbl in EXPECTED_MAIN_TABLES:
        assert any(tbl in inp for inp in inputs_main), f"Main table {tbl} not included via \\input in main.tex"
    for tbl in EXPECTED_SUPP_TABLES:
        assert any(tbl in inp for inp in inputs_supp), f"Supplement table {tbl} not included via \\input in supplement_jgs.tex"

    graphics_main = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    graphics_supp = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", supp_tex)
    for rel in (*graphics_main, *graphics_supp):
        target = (MANUSCRIPT_DIR / rel).resolve()
        assert target.exists(), f"Unresolved \\includegraphics target: {rel} -> {target}"
    for fig in EXPECTED_MAIN_FIGURES:
        assert any(fig in g for g in graphics_main), f"Main figure {fig} not included via \\includegraphics in main.tex"
    for fig in EXPECTED_SUPP_FIGURES:
        assert any(fig in g for g in graphics_supp), f"Supplement figure {fig} not included via \\includegraphics in supplement_jgs.tex"

    # 4. Every \ref{} / \eqref{} resolves to an existing \label{} across main.tex + main tables
    combined_tex = tex + "\n" + "\n".join(
        (TABLES_DIR / t).read_text(encoding="utf-8") for t in EXPECTED_MAIN_TABLES
    )
    labels = set(re.findall(r"\\label\{([^}]+)\}", combined_tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    assert len(refs) >= 10, f"Expected >=10 cross-references (6 main tables + 4 main figures), found {len(refs)}"
    unresolved_refs = refs - labels
    assert not unresolved_refs, f"Unresolved LaTeX \\ref/\\eqref labels: {unresolved_refs}"

    # 5. Full manuscript depth: body word count excluding commands >= 5,500
    body = tex.split(r"\begin{document}")[1].split(r"\bibliographystyle")[0]
    clean = re.sub(r"(?<!\\)%.*", "", body)
    clean = re.sub(
        r"\\(?:cite[pt]?|ref|eqref|label|input|includegraphics|url|begin|end|bibliographystyle|bibliography)\*?(?:\[[^\]]*\])*\{[^}]*\}",
        " ",
        clean,
    )
    clean = re.sub(r"\\[a-zA-Z]+\*?", " ", clean)
    clean = re.sub(r"[{}$\\~^_]", " ", clean)
    words = re.findall(r"\b[A-Za-z0-9-]+\b", clean)
    assert len(words) >= 5500, f"Manuscript body word count too short: {len(words)} < 5500"


def test_notebook_and_readme_valid() -> None:
    """Verify executed walkthrough notebook (nbformat >= 4, zero error tracebacks) and clean public README.md."""
    nb_path = REPO_ROOT / "notebooks" / "01_results_and_figures_tour.ipynb"
    assert nb_path.exists(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert int(nb.get("nbformat", 0)) >= 4, f"Expected nbformat >= 4, got {nb.get('nbformat')}"
    cells = nb.get("cells", [])
    assert len(cells) >= 8, f"Expected >= 8 cells, got {len(cells)}"

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5, f"Expected >= 5 code cells, got {len(code_cells)}"
    png_count = 0
    for idx, cell in enumerate(code_cells, start=1):
        assert cell.get("execution_count") is not None, f"Code cell {idx} was not executed"
        outputs = cell.get("outputs", [])
        assert len(outputs) > 0, f"Code cell {idx} has empty outputs"
        for out in outputs:
            assert out.get("output_type") != "error", f"Error output in code cell {idx}: {out}"
            blob = json.dumps(out)
            assert "Traceback (most recent call last):" not in blob, f"Traceback in code cell {idx}"
            if "image/png" in out.get("data", {}):
                png_count += 1
    assert png_count >= 6, f"Expected >= 6 embedded PNG figure outputs, found {png_count}"

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists(), f"Missing {readme_path}"
    readme = readme_path.read_text(encoding="utf-8")
    assert len(readme.strip()) > 1000, "README.md unexpectedly short"
    for forbidden in ("antigravity", "gemini", "claude", "cursor", "architect"):
        assert forbidden not in readme.lower(), f"Internal agent reference {forbidden!r} leaked into README.md"


def test_reproduce_artifacts_fast_run(tmp_path: Path) -> None:
    """Verify src/reproduce_artifacts.py runs cleanly (exit 0) regenerating all 7 tables and 6 figures."""
    tables_out = tmp_path / "tables"
    figs_out = tmp_path / "figures"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "reproduce_artifacts.py"),
            "--exp-dir",
            str(EXP_DIR),
            "--tables-dir",
            str(tables_out),
            "--fig-dir",
            str(figs_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"reproduce_artifacts.py failed (exit {res.returncode}):\n{res.stderr}\n{res.stdout}"
    for fname in EXPECTED_TABLES:
        p = tables_out / fname
        assert p.exists() and p.stat().st_size > 200, f"Table not regenerated: {fname}"
    for fname in EXPECTED_FIGURES:
        pdf_p = figs_out / fname
        png_p = figs_out / fname.replace(".pdf", ".png")
        assert pdf_p.exists() and pdf_p.stat().st_size > 1000, f"PDF figure not regenerated: {fname}"
        assert png_p.exists() and png_p.stat().st_size > 5000, f"PNG figure not regenerated: {png_p.name}"


def test_phase5_report_contract() -> None:
    """Verify reports/phase5_release_audit.md is <= 200 lines with zero tracebacks/UserIDs (skipped on clean clones)."""
    report_path = REPO_ROOT / "reports" / "phase5_release_audit.md"
    if not report_path.exists():
        pytest.skip(f"Clean-clone skip: gitignored internal report not present ({report_path.name})")
    text = report_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 20 <= len(lines) <= 200, f"Report line count out of contract: {len(lines)} (must be <= 200)"
    assert "Traceback (most recent call last):" not in text
    assert "Exception:" not in text
    assert "SYNTH_SECRET_UID_" not in text
    assert re.search(r"\bUSERID\s*[:=]\s*\d{5,}\b", text) is None
