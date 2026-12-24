[![DOI](https://zenodo.org/badge/github/1507602397.svg)](https://doi.org/10.5281/zenodo.25540629)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Proxy Label Cleaning in Responsible Gambling Truncates Low-Stake Problem Gamblers

**A Calibrated Confident Learning and TreeSHAP Audit**

**Authors:** Kirill Donetskov ([ORCID: 0009-0001-8121-7054](https://orcid.org/0009-0001-8121-7054)), Magomed Mukhamedov ([ORCID: 0009-0005-6235-2954](https://orcid.org/0009-0005-6235-2954)), and Remudin Reshid Mekuria ([ORCID: 0000-0001-6207-8143](https://orcid.org/0000-0001-6207-8143)) — *Faculty of Engineering and Informatics, Ala-Too International University, Bishkek, Kyrgyzstan*.

This repository contains the complete, deterministic codebase, frozen experimental logs, programmatic LaTeX table exporter (6 compact *Journal of Gambling Studies* main tables + 8 full/supplementary tables), vector publication figure generator (6 figures: 4 main + 2 supplementary), executed walkthrough notebook, main LaTeX manuscript (`manuscript/main.tex`), and Online Supplementary Information (`manuscript/supplement_jgs.tex`) accompanying our empirical study of administrative proxy label noise in Responsible Gambling (RG) machine learning.

---

## Key Empirical Findings

1. **Real-World Proxy Noise Anatomy, Stake-Quartile Truncation Proof, Latent FNs, and Acute Retention (RQ1):**
   - On naturally imbalanced `bwin LiveMonth` (`DOA` primary N = 16,989, 3.12% closers, 1.04% stated gambling-problem closers; unfiltered `m1_all` N = 23,147), **66.8% of post-30-day account closers** cite non-gambling motives (`ReasonCA=1/2`), proving manual `>30d` tenure heuristics leave post-30-day contamination untouched.
   - On `bwin Cohort 3A` (N = 3,729, 303 repeat-RG cases; 74.9% raw post-RG activity leakage removed) and survivorship-controlled `Cohort 3B` (N = 2,516), algorithmic Confident Learning targets low-intensity administrative noise (`ev8_minor_case`: 45%–63% pruned) while exposing an identifiability boundary for tail-mimicking VIP requests (`ev11_higher_limit`: 2.7%–3.7% pruned).
   - **Pre-Cutoff Stake/Turnover-Quartile Ethical Audit:** On `LiveMonth R3` (n = 176), Anti-Memorization One-Sided Calibrated CL (`Arm 6`) prunes **93.2% of lowest-stake `Q1` (≤ 45.72 EUR) vs. 14.2% of `Q4` (6.56×, Prune ρ = −0.744, p = 3.1 × 10⁻³²)**, while Month-1 stake correlates positively with prospective net loss (Stake–FNL ρ = +0.579, p = 4.0 × 10⁻¹⁷). Holding Month-1 stake quartile constant collapses raw blind selectivity from 1.063× (p = 0.408) to **0.988×** (CMH p = 0.425), proving empirically that weak-signal `LiveMonth` cleaning operates as **high-intensity stake truncation rather than semantic noise detection**. On `Cohort 3A VERIFIED_PG` (n = 1,379), **89.8% of `Arm 6` pruning concentrates in lowest-turnover `Q1` (44.1% pruned vs. 0.0% in `Q4`)**, where **10.1% (35/345) still experience documented Repeat-RG events** — mandating tiered, affordability-aware RG governance paired with unpruned universal low-friction safeguards.
   - **Control Latent False Negatives & Acute ≤ 30d Preservation:** Directly corroborating the false-negative side of the noise model, **248/1,744 (14.2%)** flagged `Cohort 3A` controls exhibit sharply elevated turnover (δ = +0.82, p = 2.9 × 10⁻⁹⁵) and net loss (δ = +0.63). Simultaneously, `Arm 6` retains **64.1% (148/231)** of genuine acute (≤ 30d) RG cases vs. **0.0%** for manual `>30d` cutoffs (`Arm 2b`), and raises Contour 1B acute retention over `Arm 5a` by **+13.5–17.4 pp** (55.0%–56.3% vs. 38.9%–41.5%). Retained `LiveMonth R3` accounts exhibit 5.7× higher Top-5% future burn (28.0% vs. 4.95%, p = 2.5 × 10⁻⁵) and sharply higher exposure-normalized loss rates (9.3 vs. 1.6 EUR/day, p = 1.6 × 10⁻⁶; 40.5 vs. 3.3 EUR/open-month, p = 4.7 × 10⁻⁹) at comparable open spans (329d vs. 311d, p = 0.080).

2. **Weak-Signal Prior Over-Estimation, Calibrated Trade-Offs, and Hardening Validation (RQ2):**
   - Under weak-signal low prevalence, unconstrained confident-joint reweighting (`Arm 4b/5b`) and PU learning (`Arm 3a/3b`) over-estimate latent positive prevalence toward the analytical `1 / (2 * pi_1)` limit (10×–14×; `ECE_q` = 0.159–0.530), resolved by a two-sided prior guardrail (`Arm 5c`: `ECE_q` = 0.014–0.018, restoring global Kish ESS from 15.9% to 99.9%).
   - **`Arm 6` (AM-Cal-CL)** delivers Global Holm-significant reductions in `LiveMonth` clean-proxy calibration error (`ECE_q` = 0.0096–0.0108 vs. 0.0134–0.0215 for `Arm 1a/1b`, `p_Holm` ≤ 0.006) and elevated prospective Months 2–24 financial-loss correlation (ρ = 0.336–0.342 vs. 0.172–0.225, `p_Holm` ≤ 0.017) across 25-fold Nadeau–Bengio testing (M = 95 hypotheses), generalizes to unfiltered `LiveMonth m1_all` (N = 23,147) and chronological `Cohort 3A` out-of-time splits, eliminates two-sided CL calibration drift on `Cohort 3A/3B` (`ECE_q` = 0.056–0.060), and maintains 0/15 minority-collapse folds across 10% → 5% → 2% sweeps.

3. **Orthogonal Triple-Estimator TreeSHAP Stability Audit (RQ3):**
   - Auditing path-dependent TreeSHAP, an exact `float64` `tree_shap_indep` interventional TreeSHAP engine (remediating the pinned `shap v0.51.0` `tree_shap.h:771` `float32` split-threshold cast tracked upstream in `shap#5116` and resolved on `shap` `main` via `PR #5365`, reducing max additivity error from 0.21 log-odds to ≤ 7.79 × 10⁻¹³ without disabling additivity checks; IPW-weighted on `LiveMonth`; `BG=200 vs. 1,000` ρ ∈ [0.988, 0.999]; regression tests in `tests/test_phase4_xai.py`), and 20-repeat Grouped Permutation Importance confirms high Path-vs-Interventional invariance (ρ ∈ [0.925, 0.997]).
   - Under an orthogonal split separating `TENURE_LONGEVITY` from `WAGERING_VOLUME`, `Arm 6` reduces longevity attribution across cohorts and backbones while elevating wagering volume and betting intensity (`bets_per_active_day`), and achieves peak cross-fold stability on `LiveMonth` (ρ = 0.719 / 0.717 vs. 0.507 for two-sided CL).

---

## Repository Structure

```text
rg-confident-learning/
├── LICENSE                           # MIT License
├── README.md
├── requirements.txt
├── src/
│   ├── audit.py                      # Raw schema, tenure & post-RG leakage audit
│   ├── audit_bwin_deep.py            # Dual-bwin deep-dive & accounting checks
│   ├── features.py                   # DuckDB/Polars pre-cutoff features & frozen splits
│   ├── run_phase2.py                 # Baseline, heuristic, PU, and CL arms (LightGBM & CatBoost)
│   ├── validation.py                 # Three-Contour validation & Arm 5c prior guardrail
│   ├── run_phase3_5_upgrades.py      # Arms 6 (AM-Cal-CL), 7 (CL-PU), 8 (Prior-GCE)
│   ├── xai_audit.py                  # Path, exact float64 Interventional TreeSHAP & GPI
│   ├── fetch_verified_bib.py         # HTTP-200 API bibliographic verification (Crossref/PubMed/arXiv)
│   ├── phase6_hardening.py           # Ablations, m1_all, strict OOT, 5-seed Holm & split-taxonomy XAI
│   ├── phase7_c1b_3seed.py           # 3-seed C1B ablation parity verification
│   ├── phase8_stake_quartile_audit.py # Pre-cutoff stake/turnover-quartile ethical audit & Crossref
│   ├── export_holm95_ledger.py       # 95-test Global Holm/BH CSV & LaTeX supplement generator
│   ├── plotting.py                   # Publication vector figure suite (Figs 1–6)
│   ├── export_latex_tables.py        # Programmatic zero-typo LaTeX exporter (6 JGS main + 8 full/supp.)
│   ├── reproduce_artifacts.py        # One-command artifact & full-pipeline runner
│   └── models/                       # Modular implementations (gbdt, heuristics, pu, cleanlab, upgrades)
├── experiments/                      # Frozen aggregate JSON logs, 95-test CSV ledger & verified bib manifest
├── figures/                          # Publication-grade vector PDF & 300 DPI PNG figures (fig1..fig6)
├── manuscript/
│   ├── main.tex                      # Compact Journal of Gambling Studies manuscript (6 tables, 4 figures)
│   ├── supplement_jgs.tex            # Companion Online Supplementary Information (Sections S1–S4)
│   ├── cover_letter_jgs.txt          # Cover letter to Editor-in-Chief (Journal of Gambling Studies)
│   ├── references.bib                # 41 HTTP-200 API-verified BibTeX records
│   └── tables/                       # Auto-generated booktabs LaTeX tables (6 JGS main + 8 full/supp.)
├── notebooks/
│   └── 01_results_and_figures_tour.ipynb  # Executed walkthrough of frozen results & figures
├── specs/
│   └── decision_log.md               # Chronological methodological decision log (DEC-001..DEC-013)
└── tests/                            # Automated pytest anti-leakage, modeling, XAI, quartile & JGS suites
```

*(Note: Internal working audit reports in `reports/` and raw/staged player files in `data/` are excluded via `.gitignore` for clean public repository hygiene; `specs/decision_log.md` and `experiments/*.json` are preserved for full reproducibility and Zenodo deposit.)*

---

## Quick Start & Artifact Reproduction

### 1. Environment Setup (Python 3.11+)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Fast One-Command Artifact Reproduction (≈5–15 seconds, No Raw Data Required)

Regenerates all **14 `booktabs` LaTeX tables** (`manuscript/tables/`) and publication **vector figures** (`figures/fig1..fig6.pdf/.png`) directly from the frozen `experiments/*.json` artifacts:

```bash
python src/reproduce_artifacts.py
```

*(Note: Figure 3 Panel A1 renders the 176-account individual distribution from staged `data/processed/livemonth_features.parquet`; on a raw-data-free clone, `reproduce_artifacts.py` regenerates Figures 1, 2, 4, 5, 6 and all LaTeX tables while preserving pre-rendered Figure 3.)*

### 3. Run the Full Verification Suite (`pytest`)

```bash
pytest -v
```

All anti-leakage, split-disjointness, out-of-fold isolation, modeling, TreeSHAP additivity, hardening, stake-quartile equity, and manuscript verification tests pass deterministically on clean clones.

### 4. Interactive Results Walkthrough Notebook

Open [`notebooks/01_results_and_figures_tour.ipynb`](notebooks/01_results_and_figures_tour.ipynb) in JupyterLab or VS Code to inspect formatted pandas summary tables and all 6 publication figures inline without re-running multi-hour training loops.

---

## Full End-to-End Pipeline Reproduction (From Raw Data)

In accordance with data-stewardship terms, raw player records are excluded from this repository (`data/raw/` and `data/processed/` are gitignored). To reproduce all experiments from raw logs:

1. Download the public **bwin** archives from [*The Transparency Project*](https://www.thetransparencyproject.org/) (Division on Addiction, Harvard Medical School):
   - **LiveMonth Cohort** (*Braverman & Shaffer, 2012*): `LiveMonthLiveAction`, `LiveMonthAnalyticRoster`
   - **Cohort 3 RG Cohort** (*Gray et al., 2012; Braverman et al., 2013*): `Raw_Datset_I` (Demographics), `Raw_Datset_II` (Daily Aggregates), `Raw_Datset_III` (Responsible Gambling Details)
2. Place the downloaded raw files inside `data/raw/bwin/`.
3. Run the complete end-to-end pipeline (CPU-only, ≈12–16 GB RAM):

```bash
python src/reproduce_artifacts.py --full-pipeline
```

---

## Compiling the LaTeX Manuscript & Online Supplementary Information

### Main Manuscript (`manuscript/main.tex`)

```bash
cd manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

### Online Supplementary Information (`manuscript/supplement_jgs.tex`)

```bash
cd manuscript
pdflatex supplement_jgs.tex
pdflatex supplement_jgs.tex
```

For Overleaf, upload `paper_overleaf.zip` (exact 22-file bundle: `manuscript/main.tex`, `manuscript/supplement_jgs.tex`, `manuscript/references.bib`, 6 main + 7 supplementary tables in `manuscript/tables/`, and 6 vector PDFs in `figures/`).

---

## Archival Release, Citation & License

- **Zenodo Concept DOI (always resolves to latest release):** [https://doi.org/10.5281/zenodo.25540629](https://doi.org/10.5281/zenodo.25540629)
- **Version `v1.0.0` DOI:** [https://doi.org/10.5281/zenodo.25540630](https://doi.org/10.5281/zenodo.25540630)

If you use this codebase, validation protocol, or benchmark tables in your research, please cite:

```bibtex
@misc{donetskov2026rgproxy,
  title   = {Proxy Label Cleaning in Responsible Gambling Truncates Low-Stake Problem Gamblers:
             A Calibrated Confident Learning and TreeSHAP Audit},
  author  = {Donetskov, Kirill and Mukhamedov, Magomed and Mekuria, Remudin Reshid},
  year    = {2026},
  doi     = {10.5281/zenodo.25540629},
  url     = {https://doi.org/10.5281/zenodo.25540629},
  note    = {Manuscript under review; reproducible code and preprint archive}
}
```

Code in `src/`, `tests/`, and `notebooks/` is released under the [MIT License](LICENSE). Raw bwin datasets remain subject to the original terms of *The Transparency Project*.
