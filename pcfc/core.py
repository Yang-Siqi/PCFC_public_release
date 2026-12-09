"""The PCFC quantities of the paper, written out in a few lines each.

These functions state the definitions used throughout the paper.  The fitting code (pattern learning, nested
cross-validation, classifiers) is not part of this repository; pcfc/interface.py describes its steps, and the
implementation is available from the corresponding author on request.  tests/test_core.py checks the identities
below on synthetic data.

Notation: FC is a p x p functional-connectivity (correlation) matrix, v a regional weight pattern (length p).

    collective signal   y(t) = Σᵢ vᵢ xᵢ(t)                      (xᵢ: z-scored regional signal)
    PCFC value          q = vᵀ FC v = Var[y]
    assemblies          A = {i : vᵢ > 0},  B = {i : vᵢ < 0}
    assembly terms      Q_A = v_Aᵀ FC v_A,  Q_B = v_Bᵀ FC v_B,  K_AB = v_Aᵀ FC v_B   (v_A, v_B ≥ 0: the positive
                        and the absolute negative parts of v), so that q = Q_A + Q_B − 2 K_AB, and
                        r_AB = K_AB / √(Q_A Q_B) is the correlation of the two assembly signals
    contributions       C_ij = 2 vᵢ vⱼ ΔFC_ij (i < j), with ΔFC = FC̄_ASD − FC̄_TD; Σ_{i<j} C_ij = Δq when the
                        diagonal of FC is 1 (correlation matrices)
    Haufe map           a = FC̄ v (the covariance of each regional signal with the collective signal)
    pattern learning    the generalized eigenvalue problem S_z k = λ S_ρ k with S_ρ = (1 − ρ) S̄ + ρ tr(S̄)/R I and
                        k' S̄ k = 1, in the space of the first R eigenvectors U_R of the training-mean FC;
                        v = U_R k (pcfc/interface.py: learn_patterns)
"""
from __future__ import annotations

import numpy as np


def collective_signal(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """y(t) = Σᵢ vᵢ zᵢ(t) for regional signals x of shape (T, p); each column is z-scored (ddof = 1) first."""
    x = np.asarray(x, float)
    z = (x - x.mean(0)) / x.std(0, ddof=1)
    return z @ np.asarray(v, float)


def pcfc_value(fc: np.ndarray, v: np.ndarray) -> np.ndarray:
    """q = vᵀ FC v for one matrix (p, p) or a stack (n, p, p)."""
    v = np.asarray(v, float)
    return np.einsum("i,...ij,j->...", v, np.asarray(fc, float), v)


def assemblies(v: np.ndarray):
    """Boolean masks of assembly A (vᵢ > 0) and assembly B (vᵢ < 0)."""
    v = np.asarray(v, float)
    return v > 0, v < 0


def assembly_terms(fc: np.ndarray, v: np.ndarray) -> dict:
    """Q_A, Q_B, K_AB, r_AB and q (q = Q_A + Q_B − 2 K_AB) for one matrix or a stack."""
    v = np.asarray(v, float)
    va, vb = np.clip(v, 0, None), np.clip(-v, 0, None)
    fc = np.asarray(fc, float)
    qa, qb = pcfc_value(fc, va), pcfc_value(fc, vb)
    kab = np.einsum("i,...ij,j->...", va, fc, vb)
    return dict(Q_A=qa, Q_B=qb, K_AB=kab, r_AB=kab / np.sqrt(qa * qb), q=qa + qb - 2 * kab)


def connection_contributions(delta_fc: np.ndarray, v: np.ndarray):
    """(C, delta_q): C_ij = 2 vᵢ vⱼ ΔFC_ij on the upper triangle (i < j, zeros elsewhere) and Σ C_ij."""
    v = np.asarray(v, float)
    d = np.asarray(delta_fc, float)
    c = np.triu(2.0 * np.outer(v, v) * d, 1)
    return c, float(c.sum())


def haufe_map(mean_fc: np.ndarray, v: np.ndarray) -> np.ndarray:
    """a = FC̄ v."""
    return np.asarray(mean_fc, float) @ np.asarray(v, float)
