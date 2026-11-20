# PCFC: pattern-constrained functional connectivity

Code and group-level data for the manuscript

> *Pattern-constrained functional connectivity and collective activity reveal atypical coordination between cortical assemblies in autism* (submitted to PNAS).

PCFC summarizes a participant's resting-state functional connectivity (FC) along a regional weight pattern **v**. The PCFC value

q = vᵀ FC v = Var[ Σᵢ vᵢ xᵢ(t) ]

is the variance of one collective signal. The signs of **v** split the cortex into two assemblies, A (vᵢ > 0) and B (vᵢ < 0), so that q = Q_A + Q_B − 2K_AB. The same weights give the exact contribution of every connection to a group difference in q, C_ij = 2 vᵢ vⱼ ΔFC_ij. Two patterns, v_max and v_min, are learned from the ASD–TD contrast in ABIDE I and II (n = 1,392; Schaefer-100 cortical parcellation).

## Repository layout

| Folder | Contents |
|---|---|
| `pcfc/` | The method: pattern learning (regularized generalized eigenvalue problem with shrinkage and nested cross-validation), PCFC values, the assembly decomposition (Q_A, Q_B, K_AB, r_AB) and connection contributions C_ij, classifiers and Haufe maps |
| `analysis/` | Analysis scripts for each Results section (discrimination, cross-release reproducibility, assemblies and connection contributions, spatial correspondence with receptor, gradient and meta-analytic maps, clinical associations) |
| `figures/` | One script per main and SI figure, with the group-level data it reads in `figures/data/` |
| `si/` | SI tables and Dataset S1 |
| `data_access/` | How to obtain ABIDE data and the preprocessing used |
| `tests/` | Tests of the method and of figure regeneration |

## Quick start

```bash
conda env create -f environment.yml
conda activate pcfc
python figures/make_all.py        # redraws every figure from the shipped group-level data
```

Figures 1 to 4 and SI Figures S1 to S11 are redrawn from the group-level data in this repository and match the published versions. Fig. 5C to E shows one point per autistic participant; those points are participant-level and are not distributed. The repository ships the summary values (Spearman ρ, intervals, P) and the code that derives the points from ABIDE data.

## Data

Imaging and phenotypic data come from the Autism Brain Imaging Data Exchange (ABIDE I and II, http://fcon_1000.projects.nitrc.org/indi/abide/). Under the ABIDE data-use terms, participant-level data are not redistributed here. `data_access/` describes how to obtain the data and reproduce the preprocessing. Third-party maps (Schaefer atlas, Neurosynth, PET receptor maps, the principal gradient) are used under their own licences and are credited in `figures/data/MANIFEST.csv`.

## Licence

Code: MIT (`LICENSE`). Group-level data: CC BY-NC-SA 4.0 (`LICENSE-DATA`), consistent with the ABIDE terms.

## Citation

[Citation to be added on publication.]

## Status

This repository is being assembled. Contents will be added folder by folder; this README will list the figure-to-script table when the figures are in place.
