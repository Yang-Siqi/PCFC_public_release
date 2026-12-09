# Data access

This repository contains the region-level and group-level results behind the figures and tables (`figures/data/`,
`si/`) and the points of Fig. 5C-E without identifiers. These are shared under CC BY-NC-SA 4.0 (`LICENSE-DATA`);
users must also follow the ABIDE data-use terms below. Participant-level derived data (FC matrices, the participant
table, the outputs of the internal cross-validation for each participant), imaging data, regional time series and
clinical scores (apart from the plotted values of Fig. 5C-E) are not included; obtain the data from ABIDE.

## ABIDE I and II

The data come from the Autism Brain Imaging Data Exchange (ABIDE I and ABIDE II), shared by the International
Neuroimaging Data-sharing Initiative (INDI):

- ABIDE I: https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html
- ABIDE II: https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html

Access requires a free NITRC account and agreement to the ABIDE data-use terms (non-commercial research use,
no attempt to re-identify participants, citation of ABIDE and acknowledgement of its funding sources as stated on
the pages above). Cite:

- Di Martino A, et al. (2014) The autism brain imaging data exchange: towards a large-scale evaluation of the
  intrinsic brain architecture in autism. *Mol Psychiatry* 19:659-667.
- Di Martino A, et al. (2017) Enhancing studies of the connectome in autism using the autism brain imaging data
  exchange II. *Sci Data* 4:170010.

## What the analyses use

- Resting-state fMRI and T1-weighted images of ABIDE I and II.
- From the composite phenotypic files: `SUB_ID`, `SITE_ID`, `DX_GROUP` (ASD / TD), `AGE_AT_SCAN`, `SEX`, and for
  the clinical analyses `FIQ`, `VIQ`, `PIQ` and the ADOS scores (ABIDE I `ADOS_TOTAL`, `ADOS_COMM`, `ADOS_SOCIAL`,
  `ADOS_STEREO_BEHAV`, `ADOS_GOTHAM_SOCAFFECT`, `ADOS_GOTHAM_RRB`, `ADOS_GOTHAM_TOTAL`, `ADOS_GOTHAM_SEVERITY`;
  ABIDE II the corresponding `ADOS_G_*` and `ADOS_2_*` columns, e.g. `ADOS_G_COMM` and `ADOS_2_SEVERITY_TOTAL`).
- Cohort of the paper: 1,392 participants (602 ASD, 790 TD) at 35 sites; ABIDE I 754 (340 ASD, 414 TD; 21 sites),
  ABIDE II 638 (262 ASD, 376 TD; 14 sites); ages 5.2-25.0 years; 75 autistic and 194 TD participants female.
  The cohort is described in SI Appendix, Fig. S1, and its aggregate tables are in `figures/data/cohort/`; the list
  of included participants is not part of this repository (inclusion rules: `preprocessing.md`).

## Preprocessing and inclusion

See `preprocessing.md` for the pipeline (fMRI_Processing v2.2.0) and the inclusion criteria, as described in the
Materials and Methods and SI Methods of the paper.

## From time series to the results

1. Cleaned regional time series (Schaefer-100, 7 networks) give one FC matrix per participant
   (`preprocessing.md`). The FC matrices are not part of this repository; the group-balanced mean FC of the
   1,392 participants and its eigenvalues are in `figures/data/discrimination/audit/`.
2. The fitting code learns v_max and v_min and fits the PCFC model and the comparison models with nested
   cross-validation. It is not part of this repository: `pcfc/interface.py` describes each step with its inputs and
   outputs, and the implementation is available from the corresponding author on request. Of the outputs of the
   internal cross-validation, the model-level and region-level ones are included: the selected settings
   (`figures/data/discrimination/internal_cv_selected_settings.csv`) and the patterns v_max and v_min of the 15
   models (`figures/data/patterns/internal_cv_model_patterns.csv`). The participant-level ones (folds, participant
   targets, per-model training files, held-out predictions and held-out PCFC values) are not distributed; they can
   be regenerated from ABIDE with that code.
3. The group-level results behind the figures, Table S1 and Dataset S1 of the SI are in `figures/data/` and `si/`.

## Fig. 5 C-E (participant-level points)

Panels C-E of Fig. 5 show one point per autistic participant (ADOS communication, n = 347; ADOS calibrated
severity score, n = 367; verbal IQ, n = 503). The points are in `figures/data/clinical/fig5_scatter_points.csv`
(no identifiers), and `figures/make_fig5.py` draws all panels. Apart from the plotted values of these points,
clinical scores are not included; obtain them from the ABIDE phenotypic files.

## Third-party maps

The spatial analyses (Fig. 4, SI Figs. S13 and S14, Table S1 and Dataset S1) use public brain maps. See
`external_resources.md`.
