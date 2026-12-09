# Glossary: names in this repository

The code was written under an internal working name of the method (the acronym of "nodal co-fluctuation direction
analysis"), written `<OLD>` / `<old>` below.  The submitted paper uses this acronym only as the name of the procedure
that learns the patterns ("nodal co-fluctuation direction analysis (NCDA)"; Materials and Methods and SI Appendix,
Section 1.3); the measure, the models and all names in the code and data are PCFC.  In this repository the acronym
appears only where the paper uses it: as the name of the pattern-learning procedure in drawn labels (SI Fig. S2 prints
"NCDA learns this pattern") and in documentation.  Identifiers, file names, data labels and keys use the paper's
names (PCFC / pcfc).  The renaming was done by one reviewed token map, applied by script to code and data together (file and folder names, identifiers, labels in result tables, column names, npz and json keys,
environment variables, the conda environment).  Every figure regenerates byte for byte after the renaming.

## Token map (applied in this order)

Regular expressions; `(?<![A-Za-z])` and `(?![A-Za-z])` mean "not preceded / followed by a letter".

| internal name (pattern) | name here | note |
|---|---|---|
| `<OLD>TA` | `NC_DATA` | neuro-context data folder constant (NC + DATA), not the acronym |
| `<OLD>-2-L2` | `PCFC-L2` | method label in result tables |
| `<OLD>2_L2` | `PCFC_L2` | model label / identifier stem |
| `<OLD>2_L1` | `PCFC_L1` | model label |
| `<OLD>2_Corr_L2` | `PCFC_Corr_L2` | model label |
| `<OLD>-V2` | `PCFC` | earlier name of the procedure |
| `<OLD>_V2` | `PCFC` | earlier name of the procedure |
| `<OLD>-2` | `PCFC` | earlier name of the procedure |
| `<OLD>2` | `PCFC` | model key stem (pred_/coef_/combos_ keys, selection labels) |
| `<old>2` | `pcfc` |  |
| `<old>_core` | `pcfc` | package name |
| `<OLD>` | `PCFC` | acronym |
| `<Old>` | `Pcfc` | CamelCase identifiers |
| `<old>` | `pcfc` | identifiers, file names |
| `CONSENSUS` | `AVERAGE` | the 15-fit average pattern |
| `Consensus` | `Average` |  |
| `consensus` | `average` |  |
| `(?<![A-Za-z])TDC(?![A-Za-z])` | `TD` | typically developing group label |
| `(?<![A-Za-z])tdc(?![A-Za-z])` | `td` |  |
| `G_readout` | `G_weights` | object label of the weight matrix G in result tables |

Consequences worth knowing:
- method label in result tables: `<OLD>-2-L2` -> `PCFC-L2`; model label `<OLD>2_L2` -> `PCFC_L2`
- package `<old>_core` -> `pcfc`; environment variables `<OLD>_RELEASE_ROOT` -> `PCFC_RELEASE_ROOT` and
  `<OLD>_FIG4_PRIVATE_CSV` -> `PCFC_FIG4_PRIVATE_CSV`; conda environment `pcfc`
- npz / json keys written by the engine: `pred_<OLD>2` -> `pred_PCFC`, `coef_<OLD>2` -> `coef_PCFC`, ...
- `consensus_loading.csv` -> `average_loading.csv` (the average of the 15 cross-validation patterns and Haufe maps)
- group label `TDC` -> `TD` (typically developing), e.g. `n_TDC` -> `n_TD`
- object label `G_readout` -> `G_weights` (the weight matrix G of the PCFC model in the similarity tables)

Other words in the code that the paper does not use: "loading" (the Haufe map a = FC̄ v; e.g. `node_loading`,
`loading_max`), "readout" (the classifier stage that combines q_max and q_min with age, sex, mean FD and site),
"mask" (boolean selections).  They are internal and were left unchanged.

## Pipeline table folders

The fitting code (not distributed; see `pcfc/interface.py`) wrote its group-level tables into topic folders; the
figure code reads them from figures/data.

| former sub-folder of `results/<run>/tables` | folder now |
|---|---|
| `fig1` | `discrimination` |
| `fig2` | `patterns` |
| `cross_release` | `reproducibility` |
| `fig3_v12` | `assemblies/terms` |
| `fig3_v16` | `assemblies/offset` |

## Data folders of the authors' working tree -> figures/data

| folder in the authors' working tree | folder here |
|---|---|
| `core_code/results/abide1392/tables/fig1` | `figures/data/discrimination` |
| `core_code/results/abide1392/tables/fig2` | `figures/data/patterns` |
| `core_code/results/abide1392/tables/cross_release` | `figures/data/reproducibility` |
| `core_code/results/abide1392/tables/fig3_v12` | `figures/data/assemblies/terms` |
| `core_code/results/abide1392/tables/fig3_v16` | `figures/data/assemblies/offset` |
| `fig1_information_audit/data` | `figures/data/discrimination/audit` |
| `fig1_framework_readout/data` | `figures/data/discrimination/framework` |
| `core_code/results/abide1392/tables/s2_auc.csv` | `figures/data/discrimination/s2_auc.csv` |
| `fig2_two_directions/data` | `figures/data/assemblies/two_patterns` |
| `fig2_edges_to_patterns/data` | `figures/data/edgewise/sets` |
| `fig2_edges_to_patterns/cross_cohort/data` | `figures/data/edgewise/by_release` |
| `fig2_edges_to_patterns/cross_cohort_<old>/data` | `figures/data/reproducibility/release_fits` |
| `fig2_edges_to_patterns/v4/data` | `figures/data/edgewise/agreement` |
| `fig2_edges_to_patterns/v5/data` | `figures/data/edgewise/contributions` |
| `fig3_edge_bridge/data` | `figures/data/assemblies/hub` |
| `fig3_group_effect_clinical/data` | `figures/data/assemblies/group_effects` |
| `fig4_clinical/figure4_iq_ados/data` | `figures/data/clinical` |
| `fig5_biology_context/data` | `figures/data/spatial/maps` |
| `fig5_biology_context/data/si_setA` | `figures/data/spatial/maps/si_setA` |
| `fig_neuro_context/data` | `figures/data/spatial/neurosynth` |
| `fig_neuro_context/tests` | `figures/data/spatial/checks` |
| `fig_neuro_context/_cache/render` | `figures/data/spatial/render_cache` |
| `fig_si_schematic/data` | `figures/data/schematic` |
| `interpretation/sign_audit_data` | `figures/data/assemblies/sign_audit` |
| `si_cohort_audit/data` | `figures/data/cohort` |
| `si_combat/data` | `figures/data/combat` |
| `si_gsr/data` | `figures/data/gsr` |
| `validation_schaefer200/results` | `figures/data/schaefer200` |

## Figure code

| folder in the authors' working tree | folder here |
|---|---|
| `common` | `figures/_lib/common` |
| `core_code/scripts` | `figures/_lib/core` |
| `fig1_information_audit/code` | `figures/_lib/discrimination` |
| `fig2_edges_to_patterns/v5/code` | `figures/_lib/edgewise` |
| `fig3_edge_bridge/code` | `figures/_lib/hub` |
| `fig3_group_effect_clinical/code` | `figures/_lib/group_effects` |
| `fig4_clinical/figure4_iq_ados/code` | `figures/_lib/clinical` |
| `fig5_biology_context/code` | `figures/_lib/spatial_maps` |
| `fig_neuro_context/code` | `figures/_lib/spatial` |
| `fig_si_schematic/code` | `figures/_lib/schematic` |
| `polish_2026-11-22/FigureS5/code` | `figures/_lib/schaefer200` |
| `si_gsr/code` | `figures/_lib/gsr` |
| `si_cohort_audit/code` | `figures/_lib/cohort` |
| `validation_schaefer200/code` | `figures/_lib/schaefer200` |

Folder names of the authors' working tree (left columns above, for example fig2_two_directions, fig_neuro_context,
validation_schaefer200) still appear in some docstrings and build logs of the figure code.
