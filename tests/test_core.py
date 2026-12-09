"""The PCFC definitions of pcfc/core.py on synthetic data (no participant data, no fitting code).

    python -m pytest tests/test_core.py

1. q = vᵀ FC v equals the variance of the weighted (collective) signal.
2. Q_A + Q_B − 2 K_AB = q, and r_AB is the correlation of the two assembly signals.
3. Σ_{i<j} C_ij = Δq (difference of the group-mean q) for correlation matrices.
4. The Haufe map FC v is the covariance of each regional signal with the collective signal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcfc import core  # noqa: E402

P, T = 20, 400


def _signals(seed, shift=0.0):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(P, P)) / np.sqrt(P)
    mix[: P // 2, : P // 2] += shift                       # a block of stronger coupling
    return rng.normal(size=(T, P)) @ mix.T + 0.5 * rng.normal(size=(T, P))


def _fc(x):
    return np.corrcoef(x, rowvar=False)


def test_q_is_variance_of_collective_signal():
    x = _signals(1)
    v = np.random.default_rng(2).normal(size=P)
    y = core.collective_signal(x, v)
    assert np.isclose(np.var(y, ddof=1), core.pcfc_value(_fc(x), v), rtol=1e-10, atol=1e-12)


def test_assembly_terms_add_up_to_q():
    rng = np.random.default_rng(3)
    for seed in range(5):
        fc = _fc(_signals(seed))
        v = rng.normal(size=P)
        t = core.assembly_terms(fc, v)
        q = core.pcfc_value(fc, v)
        assert np.isclose(t["Q_A"] + t["Q_B"] - 2 * t["K_AB"], q, rtol=1e-12, atol=1e-12)
        assert np.isclose(t["q"], q)
        assert -1 - 1e-12 <= t["r_AB"] <= 1 + 1e-12
        a, b = core.assemblies(v)
        x = _signals(seed)
        z = (x - x.mean(0)) / x.std(0, ddof=1)
        sa, sb = z[:, a] @ v[a], z[:, b] @ -v[b]                 # the two assembly signals
        assert np.isclose(np.corrcoef(sa, sb)[0, 1], t["r_AB"], rtol=1e-9, atol=1e-12)


def test_assembly_terms_on_a_stack():
    fcs = np.stack([_fc(_signals(s)) for s in range(4)])
    v = np.random.default_rng(4).normal(size=P)
    t = core.assembly_terms(fcs, v)
    assert t["q"].shape == (4,)
    assert np.allclose(t["Q_A"] + t["Q_B"] - 2 * t["K_AB"], core.pcfc_value(fcs, v))


def test_contributions_sum_to_delta_q():
    asd = np.stack([_fc(_signals(s, shift=0.15)) for s in range(10, 25)])
    td = np.stack([_fc(_signals(s)) for s in range(30, 45)])
    v = np.random.default_rng(5).normal(size=P)
    dfc = asd.mean(0) - td.mean(0)
    c, dq = core.connection_contributions(dfc, v)
    dq_groups = core.pcfc_value(asd, v).mean() - core.pcfc_value(td, v).mean()
    assert np.isclose(dq, dq_groups, rtol=1e-10, atol=1e-12)
    assert np.isclose(c.sum(), core.pcfc_value(dfc, v), rtol=1e-10, atol=1e-12)
    assert np.all(np.tril(c) == 0)


def test_haufe_map_is_covariance_with_collective_signal():
    x = _signals(6)
    v = np.random.default_rng(7).normal(size=P)
    z = (x - x.mean(0)) / x.std(0, ddof=1)
    y = z @ v
    cov = np.array([np.cov(z[:, i], y, ddof=1)[0, 1] for i in range(P)])
    assert np.allclose(cov, core.haufe_map(_fc(x), v), rtol=1e-9, atol=1e-12)


def test_core_has_no_fitting_code():
    """core.py holds definitions only: it imports nothing beyond numpy and defines the six public functions."""
    import ast
    tree = ast.parse((ROOT / "pcfc" / "core.py").read_text(encoding="utf-8"))
    imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imports <= {"numpy", "__future__"}, imports
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert defs == {"collective_signal", "pcfc_value", "assemblies", "assembly_terms", "connection_contributions",
                    "haufe_map"}, defs
