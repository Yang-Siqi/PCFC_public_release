"""scifig - publication statistical figures in the SNM manuscript style.

Sub-modules: style (design tokens + mm layout + layout check), core (standalone
canvas, legends), data (tables), stats (the numbers the charts print), and one
module per chart family: dist, corr, rank, part, evol, flow, sci, sig.
`python scripts/scifig.py --help` is the CLI; `r/scifig.R` is the R twin.
"""

from . import style, core, data, stats, qa  # noqa: F401

FAMILIES = ("dist", "corr", "rank", "part", "evol", "flow", "sci", "sig")
__version__ = "1.0.0"


def charts() -> dict:
    """{chart name: spec} collected from every family module."""
    import importlib
    out = {}
    for fam in FAMILIES:
        mod = importlib.import_module(f"{__name__}.{fam}")
        for name, spec in getattr(mod, "CHARTS", {}).items():
            out[name] = {**spec, "family": fam}
    return out
