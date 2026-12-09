"""Interface of the PCFC fitting code (pattern learning, nested cross-validation, classifiers).

The fitting code used in the paper is not part of this repository. This module documents its workflow: one
function per step, with the inputs, the outputs and, under "Data of the paper", where the output of that step for
the 1,392 participants of the paper is in this repository. Every function raises :class:`CodeAvailableOnRequest`.
The implementation used in the paper is available from the corresponding author on request
(cszhou@hkbu.edu.hk).

What is public: the definitions of the PCFC quantities (``pcfc/core.py``: q = vᵀ FC v, the assembly terms Q_A,
Q_B, K_AB, r_AB, the connection contributions C_ij and the Haufe map), the region-level and model-level outputs of
the steps below and the group-level results built from them (``figures/data/``, ``si/``), and the figure code:

- selected settings of the 15 models: ``figures/data/discrimination/internal_cv_selected_settings.csv``;
- patterns v_max and v_min of the 15 models: ``figures/data/patterns/internal_cv_model_patterns.csv``; their
  average patterns: ``figures/data/patterns/average_loading.csv``;
- the group-balanced mean FC of the whole cohort, its eigenvalues and its first nine eigenmodes:
  ``figures/data/discrimination/audit/``;
- performance of every model (AUC): ``figures/data/discrimination/auc_three_blocks.csv``; held-out group
  differences of q, Q_A, Q_B, K_AB and r_AB: ``figures/data/assemblies/two_patterns/v2_threeterm_summary.csv``.

Participant-level outputs are not distributed: the FC matrices, the folds, the participant targets z_p, the
per-model training files, the held-out predictions and the held-out PCFC values. They can be regenerated from ABIDE
(``data_access/README.md``) with the pattern-learning code, which is available from the corresponding author on
request.

Workflow of the internal cross-validation (5 outer folds x 3 repeats, 4 inner folds in each training set)::

    folds, inner = make_folds(sub_id, site, diagnosis)                       # participant-level, not distributed
    for each repeat and outer fold (training set T, held-out set H):
        R, rho, alpha = select_settings(FC[T], ..., inner_folds)             # internal_cv_selected_settings.csv
        template, mu, U = template_eigenmodes(FC[T], diagnosis[T])
        z = diagnosis_target(diagnosis[T], age[T], sex[T], mean_fd[T], site[T])
        v_max, v_min, lam = learn_patterns(FC[T], z, U, R, rho)              # internal_cv_model_patterns.csv
        q = pcfc.core.pcfc_value(FC, v)  for v in (v_max, v_min)             # public
        model = fit_classifier(q[T], diagnosis[T], age[T], ..., alpha)
        p = predict(model, q[H], age[H], ...)                                # AUC: auc_three_blocks.csv

Notation: n participants, p = 100 regions (Schaefer-100), FC a p x p correlation matrix. ``diagnosis`` is an array
of the strings ``"ASD"`` and ``"TD"``; ``age``, ``sex``, ``mean_fd`` and ``site`` are age at scan, sex, mean
framewise displacement and acquisition site of each participant (ABIDE phenotypic files and preprocessing,
``data_access/README.md``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

CONTACT = "cszhou@hkbu.edu.hk"

__all__ = [
    "CodeAvailableOnRequest",
    "make_folds",
    "template_eigenmodes",
    "diagnosis_target",
    "learn_patterns",
    "comparison_features",
    "fit_classifier",
    "predict",
    "select_settings",
    "run_internal_cv",
]


class CodeAvailableOnRequest(NotImplementedError):
    """Raised by every function of :mod:`pcfc.interface`: the fitting code is not distributed."""


def _unavailable(name: str):
    raise CodeAvailableOnRequest(
        f"pcfc.interface.{name}: the implementation used in the paper is available from the corresponding author "
        f"on request; contact {CONTACT}. Its region-level and model-level outputs for the paper's data are in "
        f"figures/data/ (see the docstring of pcfc.interface).")


def make_folds(sub_id: np.ndarray, site: np.ndarray, diagnosis: np.ndarray, n_repeats: int = 3, n_outer: int = 5,
               n_inner: int = 4, seed: int | None = None):
    """Site- and diagnosis-stratified outer and inner folds of the internal cross-validation.

    Parameters
    ----------
    sub_id : (n,) int
        ABIDE participant identifiers (``SUB_ID``).
    site : (n,) str
        Acquisition site.
    diagnosis : (n,) str
        ``"ASD"`` or ``"TD"``.
    n_repeats, n_outer, n_inner : int
        Repeats of the outer split, outer folds per repeat and inner folds within each outer training set
        (paper: 3, 5 and 4).
    seed : int, optional
        Base seed of the random assignment.

    Returns
    -------
    folds : pandas.DataFrame
        One row per participant and repeat, columns ``SUB_ID``, ``rep`` (1 to n_repeats) and ``outer_fold``
        (0 to n_outer - 1). Every participant is held out exactly once per repeat; the strata are the site x
        diagnosis cells.
    inner : dict
        ``(rep, outer_fold) -> (n_train,) int``: inner-fold label (0 to n_inner - 1) of each training participant,
        in the order of the training ``SUB_ID``.

    Data of the paper
    -----------------
    Participant-level (one row per participant), not distributed. The folds can be regenerated from ABIDE with the
    pattern-learning code, which is available from the corresponding author on request.
    """
    _unavailable("make_folds")


def template_eigenmodes(fc: np.ndarray, diagnosis: np.ndarray):
    """Template FC of a training set and its eigendecomposition.

    The template FC̄ is the equal-weight mean of the ASD mean FC and the TD mean FC of the training participants, so
    that both groups contribute equally whatever their sizes.

    Parameters
    ----------
    fc : (n_train, p, p) float
        FC matrices of the training participants.
    diagnosis : (n_train,) str
        ``"ASD"`` or ``"TD"``.

    Returns
    -------
    template : (p, p) float
        FC̄.
    eigenvalues : (p,) float
        Eigenvalues of FC̄ in descending order.
    eigenmodes : (p, p) float
        Eigenvectors of FC̄ (columns, same order), each signed so that its largest-magnitude entry is positive.

    Data of the paper
    -----------------
    The same step applied to the whole cohort (1,392 participants): the group-balanced mean FC
    ``figures/data/discrimination/audit/template_FC_wholecohort_1392.csv``, its eigenvalues
    ``figures/data/discrimination/audit/template_eigenvalues_wholecohort_1392.csv`` and its first nine eigenmodes
    ``figures/data/discrimination/audit/template_eigenmodes_1_9_wholecohort_1392.csv`` (SI Appendix, Fig. S2).
    The templates of the 15 training sets are stored in the per-model training files, which also list the training
    participants; they are not distributed and can be regenerated from ABIDE with the pattern-learning code, which is
    available from the corresponding author on request.
    """
    _unavailable("template_eigenmodes")


def diagnosis_target(diagnosis: np.ndarray, age: np.ndarray, sex: np.ndarray, mean_fd: np.ndarray,
                     site: np.ndarray) -> np.ndarray:
    """Participant targets z_p of a training set.

    Diagnosis coded +1 (ASD) and -1 (TD), with age, sex, mean FD and site regressed out within the training set and
    scaled to unit standard deviation.

    Parameters
    ----------
    diagnosis : (n_train,) str
        ``"ASD"`` or ``"TD"``.
    age, sex, mean_fd : (n_train,) float
        Age at scan (years), sex and mean framewise displacement (mm) of the training participants.
    site : (n_train,) str
        Acquisition site.

    Returns
    -------
    z : (n_train,) float
        z_p of every training participant (mean 0, standard deviation 1).

    Data of the paper
    -----------------
    Participant-level (one value per training participant), not distributed. z_p can be regenerated from ABIDE with
    the pattern-learning code, which is available from the corresponding author on request.
    """
    _unavailable("diagnosis_target")


def learn_patterns(fc: np.ndarray, z: np.ndarray, eigenmodes: np.ndarray, R: int, rho: float):
    """Learn the two regional weight patterns v_max and v_min from a training set.

    The patterns solve the regularized generalized eigenvalue problem of Methods (S_z k = λ S_ρ k, with shrinkage ρ
    and k' S̄ k = 1) in the space of the first R template eigenmodes U_R. v_max and v_min are the solutions with the
    largest and the smallest generalized eigenvalue, mapped back to region space (v = U_R k). Along v_max PCFC is
    higher in ASD, along v_min it is lower.

    Parameters
    ----------
    fc : (n_train, p, p) float
        FC matrices of the training participants.
    z : (n_train,) float
        Participant targets from :func:`diagnosis_target`.
    eigenmodes : (p, p) float
        Template eigenmodes from :func:`template_eigenmodes` (columns, eigenvalues descending).
    R : int
        Subspace size (number of leading eigenmodes used), 1 <= R <= p.
    rho : float
        Shrinkage, 0 <= rho <= 1.

    Returns
    -------
    v_max, v_min : (p,) float
        The two patterns in region space.
    eigenvalues : (R,) float
        Generalized eigenvalues λ in ascending order (v_max belongs to the last, v_min to the first).

    Data of the paper
    -----------------
    v_max and v_min of each of the 15 models: ``figures/data/patterns/internal_cv_model_patterns.csv`` (one row per
    ROI, one column per model and pattern), learned at the selected R and ρ of
    ``figures/data/discrimination/internal_cv_selected_settings.csv``; their average patterns (the mean of the 15
    unit-length, sign-aligned models): ``figures/data/patterns/average_loading.csv``. The generalized eigenvalues λ
    are not distributed.
    """
    _unavailable("learn_patterns")


def comparison_features(fc: np.ndarray, kind: str, roi_variance: np.ndarray | None = None) -> np.ndarray:
    """Brain features of the comparison models of Fig. 1 and SI Appendix, Fig. S3.

    Parameters
    ----------
    fc : (n, p, p) float
        FC matrices.
    kind : {"meanFC", "ROI_meanFC", "ROI_variance", "fullFC"}
        Mean FC over all connections (1 feature), mean FC of each region (p), relative regional variance (p) or all
        connections of the upper triangle (p (p - 1) / 2 = 4,950).
    roi_variance : (n, p) float, optional
        Relative regional variance of the time series; needed only for ``kind="ROI_variance"`` (time series are not
        distributed).

    Returns
    -------
    features : (n, n_features) float

    Data of the paper
    -----------------
    Performance (AUC) of these models: ``figures/data/discrimination/auc_three_blocks.csv``. The features and the
    held-out predictions are participant-level and not distributed; they can be regenerated from ABIDE with the
    pattern-learning code, which is available from the corresponding author on request.
    """
    _unavailable("comparison_features")


def fit_classifier(features: np.ndarray, diagnosis: np.ndarray, age: np.ndarray, sex: np.ndarray,
                   mean_fd: np.ndarray, site: np.ndarray, alpha: float) -> dict:
    """L2-penalized logistic regression of diagnosis on brain features together with age, sex, mean FD and site.

    For the PCFC model the brain features are q_max and q_min (``pcfc.core.pcfc_value`` along v_max and v_min); for
    the single-pattern models one of them; for the comparison models those of :func:`comparison_features`; for the
    model with age, sex, mean FD and site only, none. The penalty ``alpha`` applies to the brain features; age, sex,
    mean FD and site (training-site indicators) enter every model.

    Parameters
    ----------
    features : (n_train, n_features) float
        Brain features of the training participants (n_features may be 0).
    diagnosis : (n_train,) str
        ``"ASD"`` or ``"TD"``.
    age, sex, mean_fd : (n_train,) float
    site : (n_train,) str
    alpha : float
        L2 penalty strength.

    Returns
    -------
    model : dict
        Fitted coefficients and the training-set constants that :func:`predict` needs.

    Data of the paper
    -----------------
    The selected penalty of each of the 15 models: ``figures/data/discrimination/internal_cv_selected_settings.csv``
    (column ``alpha``).
    """
    _unavailable("fit_classifier")


def predict(model: dict, features: np.ndarray, age: np.ndarray, sex: np.ndarray, mean_fd: np.ndarray,
            site: np.ndarray) -> np.ndarray:
    """Predicted probability of ASD for held-out participants from a model of :func:`fit_classifier`.

    Parameters
    ----------
    model : dict
        Output of :func:`fit_classifier`.
    features : (n_heldout, n_features) float
        Brain features of the held-out participants, computed with the training patterns (no refitting).
    age, sex, mean_fd : (n_heldout,) float
    site : (n_heldout,) str

    Returns
    -------
    probability : (n_heldout,) float
        Predicted probability of ASD.

    Data of the paper
    -----------------
    Performance (AUC) of every model of Fig. 1 and SI Appendix, Fig. S3:
    ``figures/data/discrimination/auc_three_blocks.csv``. The held-out predictions themselves (three per participant,
    one per repeat) are participant-level and not distributed; they can be regenerated from ABIDE with the
    pattern-learning code, which is available from the corresponding author on request.
    """
    _unavailable("predict")


def select_settings(fc: np.ndarray, diagnosis: np.ndarray, age: np.ndarray, sex: np.ndarray, mean_fd: np.ndarray,
                    site: np.ndarray, inner_folds: np.ndarray, R_grid: Sequence[int] | None = None,
                    rho_grid: Sequence[float] = (0.05, 0.2, 0.5),
                    alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0)) -> dict:
    """Select the subspace size R, the shrinkage ρ and the penalty α within one outer training set.

    Every setting is fitted on the training part of each inner fold (template, z_p, patterns and classifier all
    recomputed) and scored on its held-out part; the setting with the smallest Brier loss, pooled over the inner
    folds, is selected (ties go to the smaller R, the larger ρ and the larger α).

    Parameters
    ----------
    fc : (n_train, p, p) float
        FC matrices of the outer training set.
    diagnosis : (n_train,) str
    age, sex, mean_fd : (n_train,) float
    site : (n_train,) str
    inner_folds : (n_train,) int
        Inner-fold label of each training participant (from :func:`make_folds`).
    R_grid : sequence of int, optional
        Candidate subspace sizes; None = the grid of the paper (Methods).
    rho_grid, alpha_grid : sequence of float
        Candidate shrinkage and penalty values.

    Returns
    -------
    settings : dict
        ``R``, ``rho``, ``alpha`` (the selected setting) and ``inner_loss`` (pooled Brier loss of every setting).

    Data of the paper
    -----------------
    ``figures/data/discrimination/internal_cv_selected_settings.csv`` (selected R, ρ and α of each of the 15 models).
    """
    _unavailable("select_settings")


def run_internal_cv(fc: np.ndarray, participants, folds=None, out_dir: str = "data/internal_cv") -> None:
    """The whole internal cross-validation of the paper (5 outer folds x 3 repeats, 4 inner folds).

    For each outer fold: :func:`select_settings`, then on the full outer training set :func:`template_eigenmodes`,
    :func:`diagnosis_target`, :func:`learn_patterns` and :func:`fit_classifier`, and :func:`predict` on the held-out
    participants. The comparison models (age, sex, mean FD and site only; mean FC; ROI mean FC; relative ROI
    variance; full FC) and the models on frozen patterns (v_max only, v_min only, both with the penalty re-selected)
    are fitted on the same folds. Held-out q, Q_A, Q_B, K_AB and r_AB follow from the training patterns with
    ``pcfc.core.assembly_terms``.

    Parameters
    ----------
    fc : (n, p, p) float
        FC matrices of all participants (computed from ABIDE as in ``data_access/preprocessing.md``; not
        distributed).
    participants : pandas.DataFrame
        One row per participant, in the order of ``fc``: SUB_ID, release, site, diagnosis, age, sex, mean_FD (from
        the ABIDE phenotypic files and the preprocessing; not distributed).
    folds : pandas.DataFrame, optional
        Outer folds (output of :func:`make_folds`); None = :func:`make_folds`.
    out_dir : str
        Output folder.

    Returns
    -------
    None. Writes, in ``out_dir``: ``folds.csv``, ``settings.csv``, ``fits/fit_r{rep}_f{fold}.npz`` (rep 1 to 3,
    fold 0 to 4), ``heldout_predictions.csv`` and ``heldout_pcfc_values.csv``.

    Data of the paper
    -----------------
    Model-level and region-level outputs: the selected settings
    ``figures/data/discrimination/internal_cv_selected_settings.csv`` and the patterns of the 15 models
    ``figures/data/patterns/internal_cv_model_patterns.csv``. Group-level results computed from the participant-level
    outputs: the AUC of every model ``figures/data/discrimination/auc_three_blocks.csv`` and the held-out group
    differences of q, Q_A, Q_B, K_AB and r_AB ``figures/data/assemblies/two_patterns/v2_threeterm_summary.csv``. The
    folds, the per-model training files, the held-out predictions and the held-out PCFC values are participant-level
    and not distributed; they can be regenerated from ABIDE with the pattern-learning code, which is available from
    the corresponding author on request.
    """
    _unavailable("run_internal_cv")
