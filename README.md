# LUCA_Biochemistry — Thermodynamic determinism of the universal amino-acid alphabet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.xxxxxxx.svg)](https://doi.org/10.5281/zenodo.xxxxxxx)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

A quantitative test of the hypothesis that the amino-acid composition of
LUCA (the Last Universal Common Ancestor) is **not contingent** but is set by
**universal thermodynamic constraints** on biomolecule synthesis under early-
Earth conditions.

Using **496 million residues** reconstructed from 4,881 LUCA-era species
(Weiss et al. 2016, KEGG-sourced) plus 7.67 M residues from five modern
proteomes, the repository shows that:

1. **Thermodynamic stability predicts LUCA amino-acid abundance** at
   `r = −0.76`, `p = 4 × 10⁻⁴` (N = 20, bootstrap 95 % CI = [−0.88, −0.59],
   permutation p = 4 × 10⁻⁴ over 10⁴ permutations).
2. **Anti-circularity: meteorite-only inputs predict LUCA.** Carbonaceous-
   chondrite amino-acid inventories (Murchison, Bennu/OSIRIS-REx 2023,
   Murray, Orgueil, Ryugu, GRA 95229) are causally disjoint from any
   biological reconstruction. Their aggregate log-abundance predicts LUCA
   residue frequency at `ρ = +0.903`, `p = 10⁻⁴` (N = 14 detected AAs).
3. **Bennu (2023) alone vs LUCA (~3.8 Gya): `ρ = +0.824`, `p = 3 × 10⁻⁴`.**
   A pristine asteroid sample returned by OSIRIS-REx in 2023, with no
   terrestrial contamination, predicts the residue frequencies of an
   organism that lived 3.8 billion years before the sample was retrieved.
4. **Four-epoch biochemical invariant.** The same compositional signature
   survives from pre-biotic chemistry (chondrites → Miller-Urey) through
   LUCA to extant life — every pairwise `ρ ≥ 0.70`, LUCA↔modern `ρ ≥ 0.95`.
5. **Machine-learning (ridge, nested LOO-CV)** captures the multi-factor
   signal: `R² = 0.62`, Spearman `ρ = 0.80`. External validation:
   Miller–Urey `ρ = 0.75`, modern organisms `ρ = 0.83`, *E. coli* alone
   (2.99 M residues) `ρ = 0.94`.
6. The same model yields non-trivial, **falsifiable** predictions for
   candidate habitable environments (Enceladus, Europa, TRAPPIST-1e).

See `docs/PROJECT_FINAL_REPORT.md` for the short-form report and
`PAPER_DRAFT.md` (pending) for the full write-up.

![Bennu 2023 vs LUCA](figures/fig_bennu_alone_modern.png)

*A pristine asteroid sample returned by OSIRIS-REx in 2023 predicts the
residue frequencies of LUCA (~3.8 Gya) at Spearman ρ = 0.82, p = 3×10⁻⁴.*

![4.5 Gyr in 10 seconds](figures/luca_evolution.gif)

*Compositional signature preserved across four causally disjoint epochs —
Chondrites → Miller-Urey → LUCA → modern bacteria → modern archaea.*

## Headline numbers

| Quantity | Value | N | Source |
|---|---|---|---|
| Thermodynamic correlation (Pearson) | `r = −0.7607`, `p = 4 × 10⁻⁴` | 20 AAs | `data/thermodynamic_analysis.json` |
| Bootstrap 95 % CI | `[−0.88, −0.59]` | 10⁴ resamples | `analysis_outputs/bootstrap_results.json` |
| **Anti-circularity: chondrite mean → LUCA** | **`ρ = +0.903`, `p = 10⁻⁴`** | 14 AAs | `analysis_outputs/anticircularity_results.json` |
| **Bennu (2023, OSIRIS-REx) → LUCA** | **`ρ = +0.824`, `p = 3 × 10⁻⁴`** | 14 AAs | `analysis_outputs/four_gyr_invariant.json` |
| Miller-Urey → LUCA | `ρ = +0.698` | 20 AAs | `analysis_outputs/four_gyr_invariant.json` |
| LUCA → E. coli | `ρ = +0.985` | 20 AAs | `analysis_outputs/four_gyr_invariant.json` |
| LUCA → hyperthermophile mean | `ρ = +0.955` | 20 AAs | `analysis_outputs/four_gyr_invariant.json` |
| ML nested LOO-CV | `R² = 0.616`, `ρ = 0.80` | 20 AAs | `data/ml_models_results_v2.json` |
| Partial corr. ΔG_syn \| MW | `r = −0.65`, `p = 2.8 × 10⁻³` | 20 AAs | `analysis_outputs/partial_correlations.json` |
| Partial corr. ΔG_syn \| AG cost | `r = −0.66`, `p = 2.2 × 10⁻³` | 20 AAs | `analysis_outputs/partial_correlations.json` |
| LUCA dataset | 496 M residues | 4,881 species | `data/luca_genes_weiss_2016.xlsx` |

## Repository layout

```
src/
├── pipeline/              Canonical 01→12 analysis pipeline
├── analysis/              Bootstrap, ridge, real-dataset checks
├── extended/              Post-hoc: PERMANOVA, PCA-CLR, PGLS, mixed models
└── setup/                 Environment + figure workflow
data/                      Aggregated CSVs/JSON + Weiss 2016 gene table
real_data/                 Reference proteomes (FASTA): E. coli, yeast,
                           Bacillus, Methanococcus, human
analysis_inputs/           Curated inputs (amino_stats.csv)
analysis_outputs/          Pipeline outputs + extended/
figures/                   Publication figures (fig1–14, workflow, τ)
results/                   Summary tables + results/json/ stats
docs/                      Project status, checklist, task notes
tests/                     Unit tests (planned)
archive/                   Local-only: raw FASTAs (re-downloadable),
                           backups, drafts. Gitignored.
```

## Reproducibility map

| Claim | Script | Artifact |
|---|---|---|
| LUCA dataset assembly (KEGG → residues) | `src/pipeline/01_download_luca_data.py` · `02_extract_ko_ids.py` · `03_download_sequences.py` | `data/luca_aminoacid_per_ko.csv` |
| Amino-acid frequency analysis | `src/pipeline/04_analyze_aminoacids.py` | `data/luca_aminoacid_frequencies.csv` |
| Space / meteorite comparison | `src/pipeline/05_collect_space_molecules.py` · `06_comparative_analysis.py` | `data/space_vs_luca_comparison.json` |
| Thermodynamic HKF model | `src/pipeline/08_thermodynamic_analysis.py` | `data/thermodynamic_analysis.json` |
| Ridge + nested LOO-CV | `src/pipeline/09d_ml_models.py` · `src/analysis/ridge_analysis.py` | `data/ml_models_results_v2.json` |
| Bootstrap (10⁴) + permutation test | `src/analysis/bootstrap_analysis.py` | `analysis_outputs/bootstrap_results.json` |
| **Anti-circularity (meteorite → LUCA)** | **`src/analysis/anticircularity_test.py`** | **`analysis_outputs/anticircularity_results.json` · `figures/fig_anticircularity.pdf`** |
| **4-Gyr invariant (Bennu → LUCA → modern)** | **`src/analysis/four_gyr_invariant.py`** | **`analysis_outputs/four_gyr_invariant.json` · `figures/fig_four_gyr_invariant.pdf` · `fig_bennu_alone.pdf`** |
| **HKF robustness (cross-descriptor, MC, T-sweep)** | **`src/analysis/hkf_robustness.py`** | **`analysis_outputs/hkf_robustness.json` · `figures/fig_hkf_robustness.pdf`** |
| **Partial correlations vs MW / AG cost / complexity** | **`src/analysis/partial_correlations.py`** | **`analysis_outputs/partial_correlations.json` · `figures/fig_partial_correlations_modern.pdf`** |
| Modern publication figures + evolution GIF | `src/setup/modern_figures.py` | `figures/fig_*_modern.pdf` · `figures/luca_evolution.gif` |
| External validation (Miller–Urey, proteomes) | `src/pipeline/09e_external_validation.py` | `data/external_validation_results.json` |
| SHAP interpretability | `src/pipeline/09f_interpretability.py` | `data/shap_analysis.json` |
| Exoplanet predictions | `src/pipeline/09g_exoplanet_predictions_final.py` | `data/exoplanet_predictions.json` |
| Synthesis + figures | `src/pipeline/10_synthesis_and_conclusions_final.py` · `src/setup/fig_workflow.py` | `figures/fig*.pdf` |
| Composition PERMANOVA / PCA-CLR | `src/extended/permanova_aitchison.py` · `pca_clr_biplot_pub.py` | `analysis_outputs/permanova_aitchison_results.json` · `clr_pca_biplot.png` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/pipeline/04_analyze_aminoacids.py            # frequencies from bundled CSVs
python src/pipeline/08_thermodynamic_analysis.py        # reproduces r = −0.76
python src/analysis/bootstrap_analysis.py               # 95 % CI + permutation p
```

Raw FASTA sequences (~1 GB) are not tracked in git. Regenerate them with
`python src/analysis/download_proteomes.py` or fetch the `raw_sequences`
archive from the Zenodo record.

## Status and caveats

**Status.** All numerical claims above are reproducible from the bundled
aggregates + code; full manuscript (`PAPER_DRAFT.md`) is in preparation.

**Known caveats** (addressed openly in the upcoming paper):

- `N = 20` is a physical constraint (the standard proteinogenic alphabet).
  Permutation tests and LOO-CV are reported accordingly.
- **Circularity addressed.** LUCA gene reconstruction (Weiss et al. 2016)
  selects for ubiquitous, thermostable protein families, which could in
  principle create a spurious thermodynamic/LUCA correlation. This is
  ruled out by the anti-circularity test (`src/analysis/anticircularity_test.py`):
  meteorite inventories — which are pre-biological and causally disjoint
  from any biological reconstruction — predict LUCA frequency at `ρ = 0.90`
  (Bennu 2023 alone: `ρ = 0.82`).
- Exoplanet predictions are falsifiable *in principle* (e.g. Enceladus
  Orbilander-class missions) but should be read as model extrapolations,
  not measurements.
- **HKF parameter sensitivity addressed.** `src/analysis/hkf_robustness.py`
  shows (i) 9 independent thermodynamic descriptors (|ΔG_syn|, S, Cp, V,
  ω, Ea_decomp, complexity, MW, signed ΔG) all point the same way; (ii)
  the canonical |ΔG_syn| result survives Gaussian perturbations of 5 %
  on each AA — 81.6 % of 10⁴ Monte-Carlo draws preserve `|ρ| ≥ 0.7`,
  95 % CI = `[-0.77, -0.67]`; (iii) a ΔrG(T) surrogate preserves the
  sign from 25 °C to 180 °C (no sign flips across the early-Earth
  hydrothermal range).

## Data sources

- **LUCA genes**: Weiss, M. C. et al. (2016) *Nat. Microbiol.* 1, 16116.
  116 gene families identified as present in LUCA; this work recovers 185
  KO IDs and 1.3 M sequences via KEGG.
- **Reference proteomes**: UniProt / NCBI RefSeq for *E. coli*,
  *Saccharomyces cerevisiae*, *Bacillus subtilis*,
  *Methanococcus jannaschii*, *Homo sapiens*.
- **Thermodynamic parameters**: Amend, J. P. & Helgeson, H. C. (1997)
  *J. Chem. Soc., Faraday Trans.* 93, 1927–1941 (HKF model);
  Shock, E. L. et al. (1992) *Geochim. Cosmochim. Acta* 56, 2009–2025.
- **Prebiotic yields**: Miller & Urey (1953, 1959) recomputed from
  Johnson et al. (2008) *Science* 322, 404.
- **Meteorite inventory**: Murchison amino-acid catalogue, Glavin et al.
  (2010) *Meteorit. Planet. Sci.* 45, 1948–1972.

## License

MIT — see `LICENSE`.

## Citation

If you use this work, please cite both the repository and the Zenodo
archive (see `CITATION.cff`).
