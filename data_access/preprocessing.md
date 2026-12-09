# Preprocessing and inclusion (summary of the paper's Methods)

All data were preprocessed with the same in-house pipeline, fMRI_Processing v2.2.0 (one container image, built on
AFNI, FSL, FreeSurfer and ANTs), in two batches (625 and 767 participants), in MNI152NLin6Asym space at 2 mm and
without spatial smoothing. The pipeline itself is not part of this repository; its steps are:

1. removal of the initial volumes (four by default) and despiking;
2. head-motion estimation with MCFLIRT (FSL 6.0.7.18); slice-timing correction where eligible;
3. boundary-based registration to the T1-weighted image (FreeSurfer 7.4.1); SyN normalization (ANTs 2.6.2.dev1);
   a single resampling;
4. framewise displacement (FD) after Power et al. (50-mm head radius);
5. frames with FD > 0.5 mm interpolated before one AFNI 25.3.00 `3dTproject` projection (second-order polynomial
   trends; nuisance regression with 24 motion parameters and white-matter and cerebrospinal-fluid signals;
   band-pass 0.01-0.1 Hz) and removed afterwards; no global signal regression;
6. regional time series as voxel means within the 100 cortical ROIs of the Schaefer atlas with Yeo seven-network
   labels (Schaefer et al. 2018), using voxels with finite, non-constant signal (200 ROIs for the Schaefer-200
   analysis of SI Appendix, Fig. S4).

## Inclusion

Participants were retained if

- mean FD over all frames was at most 0.5 mm and maximum FD at most 5 mm;
- at least 4 min of data remained after censoring (in the second batch, also at least 100 frames);
- the residual degrees of freedom were at least 15;
- every parcel had valid signal in at least half of its voxels;
- the run passed the automated quality control of the pipeline (flags include more than 50% censored frames, a
  grey-matter temporal signal-to-noise ratio below 20, and a Dice overlap below 0.80 for coregistration or below
  0.88 for normalization).

Mean FD (all frames, before censoring) is the motion measure entered in every model, with age, sex and site. The Schaefer-200 analysis used the
1,348 participants with usable signal in every Schaefer-200 parcel (ABIDE I, 724; ABIDE II, 624).

## Functional connectivity

For each participant, every regional series is centred and scaled to unit sample variance over the retained frames;
FC is the Pearson correlation matrix of these standardized signals (100 x 100). The numerical rank of FC is the
number of its eigenvalues larger than 10^-4.625 times the largest (used by the subspace selection of the pattern
learning).

The FC matrices of the 1,392 included participants are not part of this repository; their group-balanced mean and
its eigenvalues are in `figures/data/discrimination/audit/`.

## Included participants

The list of the 1,392 included participants is not part of this repository; the aggregate cohort tables are in
`figures/data/cohort/`. Imaging data and regional time series are not part of this repository either.
