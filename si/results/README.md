# Result tables of the Supporting Information

The numerical values behind the sensitivity analyses, the reproducibility comparisons and the map correspondences of
the SI, as CSV files in long ("tidy") form: one row per value or per estimate with its interval, full precision.
Names follow the paper (`docs/glossary.md`).

Every row has two provenance columns:
- `source_file`: the file of this repository the values were read from (path relative to the repository root;
  two paths separated by `; ` when a row combines two files);
- `source_selector`: the rows and columns of that file (for example `variant=gsr, model=PCFC_L2,
  score=covariate_plus; columns AUC, ci_low, ci_high`). Codes in the selectors are those of the source file:
  `main_repro` = main analysis, `PCFC_L2` / `PCFC-L2` = PCFC, `fullFC` / `Full FC` / `M2` = Edgewise FC,
  `covariates` / `B` = Covariates only, `max` / `min` = v_max / v_min, `node_loading` / `loading` = Haufe map a,
  `cross_foldmean` = average of the cross-validation models of each release, `cross_folds` = pairs of
  cross-validation models.

## Rebuilding and checking

```
python si/results/build_result_tables.py           # rewrites every CSV of si/results/
python si/results/build_result_tables.py --check   # rebuilds in memory; exit status 1 if a CSV differs
```

The script only reads files of this repository and selects values; no model is estimated. Output is deterministic
(UTF-8, `\n` line ends, floats written with full precision). `tests/test_si_tables.py` runs the check.

### Values computed by this script

All other values are copied from their source cells. These few are simple functions of source values; the
`statistic` column marks each of them with "(computed)":
- `cross_release_similarity.csv`: for the top-200 connection lists, the number of shared connections that corresponds
  to a Jaccard index J of two lists of k connections, 2kJ / (1 + J) (k = 200, read from the source). Used for the
  reference percentiles and, at 200 ROIs, for the observed lists; the observed counts at 100 ROIs are read directly. A computed value within 1e-9 of an
  integer is written as that integer; otherwise the full-precision value is kept.
- `gsr_pattern_similarity.csv`, assembly membership: the number of ROIs in the same assembly (same sign of v) for the
  ABIDE I and ABIDE II average patterns, after the global sign of one pattern is aligned to the other; and the mean
  over the 15 main-analysis cross-validation models of the number of ROIs that share the sign of the average pattern
  (each model sign-aligned to the average pattern first; patterns read from
  `figures/data/patterns/internal_cv_model_patterns.csv`).

## Files

### combat_auc.csv (Fig. S5A; SI Results 2.3)
Diagnostic discrimination with site harmonization by ComBat in place of the site indicators, against the main
analysis. Internal cross-validation; the AUC of the held-out probabilities of the covariates + brain model.
Columns: `analysis`, `model` (Covariates only, PCFC, Edgewise FC), `validation`, `n`, `n_ASD`, `AUC`, `ci_low`,
`ci_high` (95% percentile interval, bootstrap resamples stratified by site and diagnosis).
Source: `figures/data/combat/auc_by_variant.csv`.

### combat_group_differences.csv (Fig. S5B; SI Results 2.3)
Held-out ASD − TD differences in pooled within-group SD of q and of its assembly terms Q_A, Q_B, K_AB and r_AB, for
v_max and v_min, main analysis and ComBat. Columns: `analysis`, `pattern`, `quantity`, `n_ASD`, `n_TD`,
`n_undefined` (participants for whom the quantity is undefined), `difference_pooled_sd`, `ci_low`, `ci_high`.
Source: `figures/data/combat/threeterm_summary.csv`.

### combat_pattern_similarity.csv (Fig. S5C; SI Results 2.3)
Similarity (|r| over the 100 ROIs) of the patterns learned with ComBat and in the main analysis: per pair of models
(15 same-split pairs; 105 pairs of main-analysis models from different splits) and summaries (median, quartiles,
range), and |r| between the average patterns. Columns: `pattern`, `comparison`, `statistic`, `model_1`, `model_2`,
`n_pairs`, `value`. Sources: `figures/data/combat/pattern_similarity_by_model.csv`,
`figures/data/combat/pattern_similarity_summary.csv`.

### gsr_auc.csv (Fig. S6A; SI Results 2.4)
AUC with and without global signal regression (GSR), covariates + brain models, in internal cross-validation
(Covariates only, PCFC, Edgewise FC, v_max only, v_min only) and in leave-one-site-out validation (Covariates only,
Mean FC, ROI mean FC, Relative ROI variance, Edgewise FC, PCFC); the paired differences GSR minus no GSR, and PCFC
minus Edgewise FC within each analysis (same bootstrap resamples). Columns: `validation`, `analysis`, `model`,
`statistic` (AUC or AUC difference), `n`, `estimate`, `ci_low`, `ci_high`.
Sources: `si/data/gsr_auc_by_variant.csv`, `si/data/gsr_auc_paired_vs_main.csv`,
`si/data/gsr_auc_within_variant_contrasts.csv`, `figures/data/discrimination/s2_auc.csv` (leave-one-site-out without
GSR, as in Fig. 1), `figures/data/gsr/loso_auc_gsr.csv`, `si/data/gsr_loso_auc_paired_vs_main.csv`.

### gsr_group_differences.csv (Fig. S6B; SI Results 2.4)
Held-out ASD − TD differences (pooled SD) of q, Q_A, Q_B, K_AB and r_AB for v_max and v_min, without and with GSR,
and the paired difference GSR minus no GSR. Columns: `analysis`, `pattern`, `quantity`, `n_ASD`, `n_TD`,
`n_undefined`, `estimate`, `ci_low`, `ci_high`. Sources: `figures/data/gsr/threeterm_summary.csv`,
`si/data/gsr_threeterm_delta_vs_main.csv`.

### gsr_pattern_similarity.csv (Figs. S6C and S6D; SI Results 2.4)
Similarity of the patterns v and the Haufe maps a learned with and without GSR: per same-split pair of models,
summaries, and the average patterns; with the references of the main analysis (pairs of main-analysis models from
different splits; ABIDE I vs. ABIDE II, with the 95th percentiles of the label-shuffle and random references), the
number of GSR models that selected the same settings as the main model of their split, and assembly membership
(ROIs in the same assembly and share of squared weight; see "Values computed by this script"). The share of squared
weight is in percent for the GSR comparison (weights of the main-analysis average pattern) and a fraction for the
ABIDE I vs. ABIDE II comparison (mean of the two releases' shares), as in the source files. Columns: `map`,
`comparison`, `statistic`, `model`, `n`, `value`, `reference`. Sources: `figures/data/gsr/direction_similarity_by_fold.csv`,
`figures/data/gsr/direction_similarity_summary.csv`, `figures/data/combat/pattern_similarity_summary.csv` (quartiles
of the same 105 main-analysis pairs), `figures/data/reproducibility/fair_comparison_summary.csv`,
`figures/data/reproducibility/similarity_summary.csv`, `figures/data/reproducibility/direction_vectors.csv`,
`si/data/gsr_set_membership_vs_main.csv`, `figures/data/patterns/average_loading.csv`,
`figures/data/patterns/internal_cv_model_patterns.csv`.

### assembly_block_delta_fc.csv (main Fig. 3, assemblies and connection contributions)
Pattern-weighted mean FC difference (ASD − TD) within and between the assemblies A and B of v_max and v_min, for all
participants and separately for ABIDE I and ABIDE II. ΔFC of a connection is the ASD − TD coefficient adjusted for
age, sex, mean FD and site, in Pearson r units; block means are weighted by |W̄_ij| (mean over the cross-validation
models of the unit-length outer products v vᵀ). Columns: `participants`, `pattern`, `block`, `assemblies` (networks
of the two assemblies), `n_connections`, `mean_FC_TD_weighted`, `mean_FC_ASD_weighted` (adjusted group means),
`delta_FC_weighted`, `delta_FC_unweighted` (plain mean), `share_connections_lower_in_ASD`.
Source: `figures/data/assemblies/sign_audit/setlevel_hyperhypo_by_cohort.csv`.

### cross_release_similarity.csv (main Fig. 2; Fig. S4 for 200 ROIs; SI Results 2.2)
Similarity between the ABIDE I and ABIDE II results at two levels: the averages of each release's cross-validation
models, and the pairs of cross-validation models (one per release). Representations: the ΔFC t map, the Edgewise FC
weight vector and its top-200 connections, the node map s̃ of the Edgewise FC weights, v_max, v_min, a_max, a_min
and the PCFC connection weights G; Schaefer-100 (n = 1,392) and Schaefer-200 (n = 1,348). Measures: |r| for v and a,
r otherwise, the Jaccard index J for top-200 lists (and shared connections). References (95th percentile): label
shuffle with the settings fixed or with the full protocol, random patterns, random connection sets.
Columns: `atlas`, `level`, `representation`, `measure`, `statistic` (observed, median, q25, q75, reference_q95),
`reference`, `n` (pairs), `value`. Sources: `figures/data/reproducibility/fair_comparison_summary.csv`,
`figures/data/reproducibility/tmap_summary.csv`, `figures/data/patterns/itahashi_node_maps_signed_summary.csv`,
`figures/data/edgewise/agreement/itahashi_between_cohort_agreement_k200.csv`,
`figures/data/schaefer200/p3_similarity_summary.csv`, `figures/data/schaefer200/p6_shuffle_cv_fixed_200.csv`.

### neurosynth_calibration.csv (Table S1; SI Methods, Section 1.6; SI Results 2.11)
Calibration of the Neurosynth correlations of the Haufe map a_max against random patterns passed through the same
mean FC (isotropic and mode-matched references): per focus term, r and the percentile of |r| (and of signed r) among
the random patterns; over the whole profile of 123 terms, the number of terms at or above the 95th percentile, the
rank of communication, S_top10 (mean of the ten largest |r|) and the share of random patterns with S_top10 at or
above the observed value (a fraction), and the median percentile. Columns: `map`, `reference`, `term`, `statistic`,
`value`. Sources: `si/data/calibration_focus.csv`, `si/data/calibration_profile_summary.csv`.

### neurotransmitter_pattern_tests.csv (Figs. S13C and S14; SI Results 2.12)
Pearson r over the 100 ROIs between the average patterns v_max, v_min (and, for comparison, the Haufe maps a_max,
a_min) and the 19 PET neurotransmitter maps and the principal gradient G1; two-sided P_Moran from Moran spectral
randomization of the tested map, P_FDR (Benjamini–Hochberg within the 20 tests of each tested map), the number of
randomizations with |r| at least the observed |r|, and the 2.5th and 97.5th percentiles of the randomized r.
Columns: `tested_map`, `tested_map_type`, `neurotransmitter_map`, `r`, `P_Moran`, `P_FDR`, `family`,
`null_n_abs_r_ge_observed`, `null_r_q025`, `null_r_q975`.
Source: `figures/data/spatial/maps/neurotransmitter_patterns_detail.csv`.

The other values of the 200-ROI analysis (Fig. S4; SI Results 2.2) are in `figures/data/schaefer200/`, the
held-out group differences in cross-release transfer (Fig. S8; SI Results 2.6) in
`figures/data/assemblies/group_effects/fig3a_group_effects.csv`, and the values of the gene-expression analysis
(Fig. S12; SI Methods, Section 1.10; SI Results 2.10) in `figures/data/gene/`: the ROI-by-gene expression heat map
and the donor samples (`expression_heatmap_40bins.csv`, `ahba_donor_samples.csv`), the gene ranking by PLS weight
for v_min (`ranked_z_v_min.csv`), the ROI scores of the first PLS component (`roi_v_min_pls1_score.csv`), the
risk-gene sets per fifth of the ranking (`risk_sets_by_fifth.csv`), the enrichment of the 25 gene sets for the five
maps (`enrichment_25_sets.csv`), the GO-slim terms (`top_go_terms.csv`), the reanalyses (`robustness_grid.csv`),
the PLS model tests (`pls_model_tests.csv`) and the counts of genes, gene sets and donors (`counts.csv`). The analysis scripts that produced the
source files are not part of this repository (see `si/README.md`).
