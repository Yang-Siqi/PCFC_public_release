# Supporting Information: table, dataset and result tables

| Folder | Content |
|---|---|
| `tables/` | Table S1 of the SI and Dataset S1, as CSV with a short Markdown legend each; rebuilt by `tables/build_tables.py` |
| `results/` | The numerical values behind the SI figures and SI Results that are not printed in a table, as CSV with source references; rebuilt by `results/build_result_tables.py` (see `results/README.md`) |
| `data/` | Group-level source data used only by the SI result tables |

The source data of the figures are in `figures/data/` (listed in `figures/data/MANIFEST.csv`).

## Table S1 and Dataset S1

| Item | Files | Content | Source data in this repository | Analysis script (not distributed) |
|---|---|---|---|---|
| Table S1 | `tables/TableS1.csv`, `tables/TableS1.md` | Neurosynth terms that correspond to the Haufe maps a_max and a_min (A: the nine terms of a_max with P_FDR < 0.05; B: the terms of a_min with P_FDR < 0.05 and positive r, and the two other attention terms) | `figures/data/spatial/neurosynth/neurosynth_tests_v2.csv` | `analysis/spatial/n04_tests_v2.py` (+ `n00`-`n02_v2`, `n19`, `n20`) |
| Dataset S1 | `tables/DatasetS1.csv`, `tables/DatasetS1_legend.md` | All 123 Neurosynth terms x 4 maps (v_max, v_min, a_max, a_min): r, P_Moran, P_FDR and r and P_Moran with the principal gradient G1 partialled out (492 rows) | `figures/data/spatial/neurosynth/neurosynth_tests_v2.csv` | `analysis/spatial/n04_tests_v2.py` |

`tables/build_tables.py` builds both files from `neurosynth_tests_v2.csv`; it selects, orders, renames and formats
the source values and computes no statistic. Dataset S1 holds the four families of 123 terms in the order of the
source file, with the rank of r within each family and the attention-term flag (term name contains "attention").
Table S1 follows the rule of its legend: A, the terms of a_max with P_FDR < 0.05; B, the terms of a_min with
P_FDR < 0.05 and positive r, then the row "other attention terms" and the attention terms of a_min with
P_FDR >= 0.05; rows in descending order of r. Numbers are rounded as printed in the SI (r to two decimals; P_Moran
below 0.0001 as "<0.0001"); the bold type of the SI (P_FDR < 0.05) is not carried in the CSV. The fixed layout
choices (row labels, number formats) are constants documented at the top of the script. The shipped
`DatasetS1.csv` is the file submitted with the paper.

## Result tables (`results/`)

| File | SI item | Source data |
|---|---|---|
| `combat_auc.csv`, `combat_group_differences.csv`, `combat_pattern_similarity.csv` | Fig. S5; SI Results 2.3 (ComBat) | `figures/data/combat/` |
| `gsr_auc.csv`, `gsr_group_differences.csv`, `gsr_pattern_similarity.csv` | Fig. S6; SI Results 2.4 (global signal regression) | `figures/data/gsr/`, `si/data/gsr_*.csv`, and the main-analysis references in `figures/data/discrimination/`, `figures/data/reproducibility/`, `figures/data/patterns/` (including the patterns of the 15 internal cross-validation models, `internal_cv_model_patterns.csv`) |
| `assembly_block_delta_fc.csv` | main Fig. 3 (assemblies, connection contributions) | `figures/data/assemblies/sign_audit/` |
| `cross_release_similarity.csv` | main Fig. 2; Fig. S4 (200 ROIs); SI Results 2.2 | `figures/data/reproducibility/`, `figures/data/patterns/`, `figures/data/edgewise/agreement/`, `figures/data/schaefer200/` |
| `neurosynth_calibration.csv` | Table S1; SI Methods, Section 1.6; SI Results 2.11 | `si/data/calibration_focus.csv`, `si/data/calibration_profile_summary.csv` |
| `neurotransmitter_pattern_tests.csv` | Figs. S13C and S14; SI Results 2.12 | `figures/data/spatial/maps/neurotransmitter_patterns_detail.csv` |

Every row of a result table names its source file and the selected rows and columns.

## Rebuilding and checking

From the repository root:

```
python si/tables/build_tables.py                   # rewrites tables/DatasetS1.csv and tables/TableS1.csv
python si/tables/build_tables.py --check           # rebuilds in memory; exit status 1 if a file differs
python si/results/build_result_tables.py           # rewrites every CSV of results/
python si/results/build_result_tables.py --check   # rebuilds in memory; exit status 1 if a CSV differs
python -m pytest tests/test_si_tables.py -q        # runs both checks and compares the tables with their sources
```

Both scripts read only files of this repository and reproduce the shipped files byte for byte.

## Source data (`data/`)

| File | Content | Analysis script (not distributed) |
|---|---|---|
| `calibration_focus.csv`, `calibration_per_term.csv`, `calibration_profile_summary.csv` | Calibration of the Neurosynth correlations of the Haufe map a_max (and of related maps) against random patterns passed through the same mean FC: per focus term, per term of the 123, and over the whole profile | `analysis/spatial/d01_calibrate.py` |
| `gsr_auc_by_variant.csv`, `gsr_auc_paired_vs_main.csv`, `gsr_auc_within_variant_contrasts.csv` | Global signal regression, internal cross-validation: AUC per model without and with GSR, paired differences GSR minus no GSR, and differences between models within each analysis | GSR re-analysis (`si_gsr/code`: `s1_run_fits.py`, `s2_summary.py`) |
| `gsr_loso_auc_paired_vs_main.csv` | Global signal regression, leave-one-site-out validation: paired AUC differences GSR minus no GSR, and PCFC minus Edgewise FC within each analysis | GSR re-analysis (`si_gsr/code`: `g4_loso_paired.py`) |
| `gsr_threeterm_delta_vs_main.csv` | Global signal regression: paired differences of the held-out group differences (q, Q_A, Q_B, K_AB, r_AB) | GSR re-analysis (`si_gsr/code`: `s2_summary.py`) |
| `gsr_set_membership_vs_main.csv` | Global signal regression: ROIs of the average patterns in the same assembly as in the main analysis | GSR re-analysis (`si_gsr/code`: `s2_summary.py`) |

The ComBat source tables are in `figures/data/combat/` (they are drawn in Fig. S5).

The analysis scripts named above are not part of this repository; they are available from the corresponding author
on request. Names follow the paper (`docs/glossary.md`).
