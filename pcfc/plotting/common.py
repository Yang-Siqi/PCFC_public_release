"""Shim used by every plotting script.

    from pcfc.plotting.common import S, atlas, matrix, glass, surface, regions, PALETTE, NULL_BAND

Puts the vendored toolkit (PKG/vendor/sci-figures/scripts) and PKG/vendor on sys.path, imports the vendored
`scifig.style` (as S) and `brainfig` modules, and asserts the original toolkit is not silently used instead.
"""
from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = PKG_ROOT / "vendor" / "core"
SURFACE_RESOURCES = VENDOR_ROOT / "surface_resources"   # midthickness meshes for the cartoon
_SCRIPTS = VENDOR_ROOT / "sci-figures" / "scripts"

for _p in (_SCRIPTS, VENDOR_ROOT):                       # idempotent
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import scifig  # noqa: E402
from scifig import style as S  # noqa: E402
from brainfig import atlas, matrix, glass, surface, regions  # noqa: E402,F401
from palette import PALETTE, NULL_BAND  # noqa: E402

_scifig_file = Path(scifig.__file__).resolve()
assert PKG_ROOT in _scifig_file.parents, (
    f"scifig was imported from {_scifig_file}, not from the vendored copy under {PKG_ROOT}; "
    "restart Python without the original toolkit on sys.path / PYTHONPATH.")

__all__ = ["S", "atlas", "matrix", "glass", "surface", "regions", "PALETTE", "NULL_BAND",
           "VENDOR_ROOT", "SURFACE_RESOURCES", "set_render_cache", "check_fonts"]


def set_render_cache(directory) -> Path:
    """Point brainfig.surface at a cache folder for rendered surface maps (created if missing)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    surface.RENDERS = d
    return d


def check_fonts() -> bool:
    """True if Arial is available to matplotlib; otherwise print an ASCII warning naming the fallback."""
    from matplotlib import font_manager
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
        return bool(path)
    except Exception:
        fallback = font_manager.findfont("sans-serif")
        print("WARNING: Arial not found; figures fall back to "
              f"{font_manager.FontProperties(fname=fallback).get_name()} ({fallback}). "
              "Text widths differ from the published layout.")
        return False
