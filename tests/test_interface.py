"""pcfc/interface.py: every step of the fitting workflow is documented (with where its output for the paper's data is
in this repository, every named path existing) and raises CodeAvailableOnRequest.

    python -m pytest tests/test_interface.py
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcfc import interface as I  # noqa: E402

STEPS = ["make_folds", "template_eigenmodes", "diagnosis_target", "learn_patterns", "comparison_features",
         "fit_classifier", "predict", "select_settings", "run_internal_cv"]

N, P = 6, 4
FC = np.stack([np.eye(P)] * N)
DX = np.array(["ASD", "TD"] * (N // 2))
COV = np.zeros(N)
SITE = np.array(["A"] * N)
ARGS = {
    "make_folds": (np.arange(N), SITE, DX),
    "template_eigenmodes": (FC, DX),
    "diagnosis_target": (DX, COV, COV, COV, SITE),
    "learn_patterns": (FC, COV, np.eye(P), 2, 0.2),
    "comparison_features": (FC, "meanFC"),
    "fit_classifier": (np.zeros((N, 2)), DX, COV, COV, COV, SITE, 1.0),
    "predict": ({}, np.zeros((N, 2)), COV, COV, COV, SITE),
    "select_settings": (FC, DX, COV, COV, COV, SITE, np.arange(N) % 2),
    "run_internal_cv": (FC, None),
}


def test_exception_is_a_not_implemented_error():
    assert issubclass(I.CodeAvailableOnRequest, NotImplementedError)


def test_all_lists_the_steps():
    assert set(STEPS) <= set(I.__all__)
    assert "CodeAvailableOnRequest" in I.__all__


@pytest.mark.parametrize("name", STEPS)
def test_step_is_documented(name):
    fn = getattr(I, name)
    assert callable(fn)
    sig = inspect.signature(fn)
    assert len(sig.parameters) >= 2, name
    doc = inspect.getdoc(fn)
    assert doc and "Parameters" in doc and "Returns" in doc, name
    assert "Data of the paper" in doc, name           # says where the output of this step is for the paper's data


PATH_PREFIXES = ("figures/", "si/", "pcfc/", "atlas/", "data_access/", "docs/", "tests/", "data/")


def _named_paths():
    """Every ``...`` literal of the module docstring and the step docstrings that names a repository path."""
    import re
    docs = [inspect.getdoc(I)] + [inspect.getdoc(getattr(I, n)) for n in STEPS]
    lits = {m for d in docs for m in re.findall(r"``([^`\s]+)``", d)}
    return sorted(p for p in lits if p.startswith(PATH_PREFIXES))


def test_every_named_path_exists():
    """The paths the interface names for the paper's data exist in the repository (region-level and model-level
    outputs; participant-level outputs are described as not distributed, without a path), and none points into a
    top-level data/ folder (participant-level derived data are not distributed)."""
    paths = _named_paths()
    assert "figures/data/discrimination/internal_cv_selected_settings.csv" in paths
    assert "figures/data/patterns/internal_cv_model_patterns.csv" in paths
    for p in paths:
        assert not p.startswith("data/"), p
        assert (ROOT / p).exists(), p
    msg = ""
    try:
        I.make_folds(*ARGS["make_folds"])
    except I.CodeAvailableOnRequest as e:
        msg = str(e)
    assert "figures/data/" in msg and "data/internal_cv" not in msg


@pytest.mark.parametrize("name", STEPS)
def test_step_raises_code_available_on_request(name):
    with pytest.raises(I.CodeAvailableOnRequest) as err:
        getattr(I, name)(*ARGS[name])
    msg = str(err.value)
    assert "available from the corresponding author on request" in msg
    assert "cszhou@hkbu.edu.hk" in msg


def test_interface_has_no_implementation():
    """Each step's body is only the call that raises (no fitting code hidden in the stubs)."""
    import ast
    tree = ast.parse((ROOT / "pcfc" / "interface.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in STEPS:
            body = [b for b in node.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
            assert len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call), node.name
            assert body[0].value.func.id == "_unavailable", node.name
