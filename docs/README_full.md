Full description of this repository. Paths are relative to the repository root.

# PCFC: pattern-constrained functional connectivity

Plotting code, definitions and data for the manuscript

> *Pattern-constrained functional connectivity and collective activity reveal atypical coordination between cortical assemblies in autism* (submitted to PNAS).

PCFC summarizes a participant's resting-state functional connectivity (FC) along a regional weight pattern **v**. The PCFC value

q = vᵀ FC v = Var[ Σᵢ vᵢ xᵢ(t) ]

is the variance of one collective signal. The signs of **v** split the cortex into two assemblies, A (vᵢ > 0) and B (vᵢ < 0), so that q = Q_A + Q_B − 2K_AB. The same weights give the exact contribution of every connection to a group difference in q, C_ij = 2 vᵢ vⱼ ΔFC_ij. Two patterns, v_max and v_min, are learned from the ASD–TD contrast in ABIDE I and II (n = 1,392; 100 cortical ROIs of the Schaefer atlas) by nodal co-fluctuation direction analysis (NCDA), the name the paper gives to the pattern-learning procedure; the measure, the models and all names in the code are PCFC.

## Repository layout

| Folder | Contents |
|---|---|
| `pcfc/` | `core.py`: the definitions of the PCFC quantities (q, the assembly terms Q_A, Q_B, K_AB and r_AB, the connection contributions C_ij, the Haufe map); `interface.py`: the steps of the fitting code (pattern learning, nested cross-validation, classifiers) with their inputs and outputs (see Code availability); `plotting/`: drawing code of Figs. 1 to 3; `config.py`: settings of the figure scripts |
| `figures/` | One script per main and SI figure (`make_<figure>.py`, `make_all.py`), with the data it reads in `figures/data/` (listed with source and licence in `figures/data/MANIFEST.csv`); `figures/published_edited/`: the submitted versions of Figs. 1, 3 and 4, which were finished by hand after drawing, and the submitted PNG of Fig. 5 (see Status) |
| `figures/_lib/gene/`, `figures/data/gene/` | Drawing code and region-level data of SI Fig. S12 (gene expression; see Status) |
| `si/` | Table S1 and Dataset S1 of the SI (`si/tables/`), and the numerical values behind the SI figures (`si/results/`, with their source data in `si/data/`) |
| `data_access/` | How to obtain ABIDE data, the preprocessing used and the inclusion rules |
| `tests/` | Tests of the definitions (synthetic data), of the interface, of the SI tables, of figure regeneration, of privacy and of the repository contents |
| `docs/` | `glossary.md` (internal names -> names used here) |
| `vendor/`, `atlas/` | The plotting toolkit used for the figures (with its third-party notes) and the Schaefer-100 region table |

## Quick start

```bash
conda env create -f environment.yml
conda activate pcfc
python figures/make_all.py        # redraws every figure from the data in this repository (about 3 min)
python figures/make_fig3.py       # or one figure
python -m pytest tests            # definitions, interface, SI tables, privacy and repository checks
```

`make_all.py` runs each figure script in a clean Python process, writes the outputs to `figures/out/` and compares every PNG with its check value (`figures/expected_png_md5.csv`, column `md5`); the summary is `figures/out/make_all_report.csv`. Byte-identical PNGs need the pinned environment and the Arial font (tested on Windows 11); on other systems small anti-aliasing differences are expected. The environment includes PyMuPDF (module `fitz`, pinned in `environment.yml` and `requirements.txt`), with which the script of Fig. 2 renders its PNG from its PDF; another MuPDF version may rasterize Fig. 2 differently. `PCFC_TEST_FIGURES=1 python -m pytest tests/test_figures.py` runs the same comparison as tests.

All main and SI figures are redrawn from the data in this repository. Fig. 5C to E shows one point per autistic participant; these points are in `figures/data/clinical/fig5_scatter_points.csv` (no identifiers).

## Code availability

The paper states: "Analysis code and the region-level results needed to reproduce the figures and tables are available at https://github.com/Yang-Siqi/PCFC_public_release." This repository holds the code that redraws every figure of the paper and rebuilds its tables from the region-level results, the region-level results themselves (`figures/data/`, `si/`), the definitions of the PCFC quantities (`pcfc/core.py`) and the calling interface of the pattern-learning code (`pcfc/interface.py`). The patterns are learned by nodal co-fluctuation direction analysis (NCDA; Materials and Methods of the paper and SI Appendix, Section 1.3). `pcfc/interface.py` describes this code and the rest of the fitting code (nested cross-validation, classifiers) step by step: each function states its inputs, its outputs and where its output for the paper's data is in this repository (region-level and model-level outputs such as the patterns and the selected settings of the 15 cross-validation models; participant-level outputs are not distributed), and raises an error when called. The implementation used in the paper is available from the corresponding author on request (Changsong Zhou, cszhou@hkbu.edu.hk). The same applies to the scripts of the second-level analyses (cross-release comparisons, spatial correspondence with reference maps, gene expression, clinical associations, the reanalyses with ComBat harmonization and with global signal regression), whose region-level results are in `figures/data/` and `si/`.

## Data

Imaging and phenotypic data come from the Autism Brain Imaging Data Exchange (ABIDE I and II, http://fcon_1000.projects.nitrc.org/indi/abide/). `data_access/` describes how to obtain them, the preprocessing used and the inclusion rules.

Included, under CC BY-NC-SA 4.0 in line with the ABIDE data-use terms (`LICENSE-DATA`):

- the region-level and group-level results needed to reproduce every figure and table of the paper (`figures/data/`, listed with source and licence in `figures/data/MANIFEST.csv`, and `si/`). Among them: the patterns v_max and v_min of the 15 internal cross-validation models (`figures/data/patterns/internal_cv_model_patterns.csv`) and their average patterns (`figures/data/patterns/average_loading.csv`), the selected settings of these models (`figures/data/discrimination/internal_cv_selected_settings.csv`), the group-balanced mean FC of the whole cohort with its eigenvalues (`figures/data/discrimination/audit/`), the performance of every model and the group differences;
- the points of Fig. 5C to E, one per autistic participant, without identifiers (`figures/data/clinical/fig5_scatter_points.csv`).

Not included: participant-level derived data (FC matrices, the participant table, the cross-validation folds, the participant targets and the per-model training files), imaging data and regional time series, clinical scores apart from the plotted values of Fig. 5C to E, and the predictions of any validation scheme (internal cross-validation, leave-one-site-out and cross-release). No file of this repository carries a participant identifier. The participant-level derived data can be regenerated from ABIDE with the pattern-learning code, which is available from the corresponding author on request (see Code availability). Third-party resources (Schaefer atlas, Neurosynth, the neurotransmitter maps, the principal gradient, Allen Human Brain Atlas expression, the gene sets, PANTHER GO-slim and BrainSpan) are used under their own terms and are credited in `figures/data/MANIFEST.csv` and `data_access/external_resources.md`.

## Licence

Code: MIT (`LICENSE`). Data (region-level and group-level results, and the points of Fig. 5C to E): CC BY-NC-SA 4.0 (`LICENSE-DATA`); users must also follow the ABIDE data-use terms.

## Citation

Yang S\*, Chang Z\*, Chen S, Wu K, Zhou C. *Pattern-constrained functional connectivity and collective activity reveal atypical coordination between cortical assemblies in autism.* Submitted to PNAS (2026); volume, pages and DOI to be added on publication. \*Equal contribution. See `CITATION.cff`.

## Status

All 19 figures of the submitted paper (Figs. 1 to 5 and SI Figs. S1 to S14), their data, Table S1 and Dataset S1 of the SI, the result tables behind the SI figures (`si/results/`), the definitions and the interface of the fitting code are in place.

| Figure | Script | Data folders read (`figures/data/`) | Regenerates exactly |
|---|---|---|---|
| Fig. 1 | `figures/make_fig1.py` | `discrimination`, `patterns`, `previous_drawn` | script output: yes; the submitted figure was finished by hand (see below) |
| Fig. 2 | `figures/make_fig2.py` | `edgewise/agreement`, `patterns`, `reproducibility` | yes |
| Fig. 3 | `figures/make_fig3.py` | `assemblies/offset`, `assemblies/sign_audit`, `assemblies/terms`, `assemblies/two_patterns`, `edgewise/contributions`, `patterns` | script output: yes; the submitted figure was finished by hand (see below) |
| Fig. 4 | `figures/make_fig4.py` | `assemblies/two_patterns`, `spatial/maps`, `spatial/neurosynth` | script output: yes; the submitted figure was finished by hand (see below) |
| Fig. 5 | `figures/make_fig5.py` | `assemblies/two_patterns`, `clinical`, `previous_drawn` | script output: yes (all panels; C to E from `clinical/fig5_scatter_points.csv`); the submitted PNG was exported from the script's SVG (see below) |
| Fig. S1 | `figures/make_figS1.py` | `cohort` | yes |
| Fig. S2 | `figures/make_figS2.py` | `discrimination/audit`, `schematic` | yes |
| Fig. S3 | `figures/make_figS3.py` | `discrimination`, `previous_drawn` | yes |
| Fig. S4 | `figures/make_figS4.py` | `assemblies/two_patterns`, `discrimination/audit`, `previous_drawn`, `reproducibility`, `schaefer200` | yes |
| Fig. S5 | `figures/make_figS5.py` | `assemblies/group_effects`, `combat` | yes |
| Fig. S6 | `figures/make_figS6.py` | `discrimination`, `discrimination/framework`, `gsr`, `reproducibility` | yes |
| Fig. S7 | `figures/make_figS7.py` | `edgewise/agreement`, `edgewise/by_release`, `edgewise/contributions`, `edgewise/sets` | yes |
| Fig. S8 | `figures/make_figS8.py` | `assemblies/group_effects`, `previous_drawn` | yes |
| Fig. S9 | `figures/make_figS9.py` | `discrimination/audit`, `patterns` | yes |
| Fig. S10 | `figures/make_figS10.py` | `assemblies/hub` | yes |
| Fig. S11 | `figures/make_figS11.py` | `clinical` | yes |
| Fig. S12 | `figures/make_figS12.py` | `gene` | yes |
| Fig. S13 | `figures/make_figS13.py` | `assemblies/two_patterns`, `previous_drawn`, `spatial/maps`, `spatial/neurosynth` | yes |
| Fig. S14 | `figures/make_figS14.py` | `spatial/maps` | yes |

"Yes" means the PNG drawn in the pinned environment is byte-identical (md5) to the image submitted with the paper (data folders as read by each script in a read trace; `previous_drawn` holds the cross-check tables). For four figures the submitted file is not the script's PNG; for them the check value is the md5 of the PNG exactly as it leaves the plotting code, the md5 of the submitted PNG is in the column `published_png_md5` and the difference is described in the column `note` of `figures/expected_png_md5.csv`:

- Figs. 1, 3 and 4 were finished by hand in Inkscape after drawing; no data were changed. Fig. 1: page 178 x 119.5 mm, panels re-spaced, two panel-A labels capitalized, the colour bars of D turned vertical and its brain images about 3% wider. Fig. 3: page 175 x 170 mm, panels compacted, the keys of C moved into its title row, the glass brains of D and the chord diagrams rescaled, and the text changes of the earlier published version. Fig. 4 (layout only, no text change): the key of C moved into the panel, B and D moved by about 1 to 1.6 mm, page trimmed to 176.4 x 124.7 mm. The submitted versions are in `figures/published_edited/`: `FigureN.svg` with its 900-dpi PNG export `FigureN.png` (N = 1, 3, 4).
- Fig. 5: the submitted PNG is the script's SVG opened in Inkscape and exported at 900 dpi without any edit, so it differs from the script's PNG only by the rasterizer. Only this PNG is included (`figures/published_edited/Figure5.png`): the SVG and PDF would carry the coordinates of the per-participant points of panels C to E, which are published only as `figures/data/clinical/fig5_scatter_points.csv`.

SI Fig. S12 (gene expression and autism risk genes along the patterns; SI Appendix, Sections 1.10 and 2.10) is drawn by `figures/_lib/gene/g13_figure_gene_si.py` from the ten region-level tables in `figures/data/gene/`. The analysis follows Buch et al. 2023 with the Allen Human Brain Atlas expression of six adult donors. Shipped are the reductions that the figure draws: the 40-bin ROI summary of the expression of the ranked genes, the ROI scores of the first PLS component, the Z values in rank order without gene names, the tissue samples per donor, statistics per gene set (no gene lists), the 12 GO-slim terms shown with their statistics, and for BrainSpan only counts and the sign of the enrichment. The expression matrix, the gene names and the gene-set member lists are not part of this repository. Sources and terms: `data_access/external_resources.md`.

The drawing code of each figure is in `figures/_lib/` (named in the docstring of its `make_` script); `figures/data/previous_drawn/` holds drawn-value tables of earlier versions of some figures that the scripts cross-check against. Table S1, Dataset S1 and the result tables of the SI: `si/README.md`.
