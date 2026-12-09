"""Project colour palette - one source of truth for every figure in this repo.

Usage
-----
    from common.palette import PALETTE, METHOD_COLORS, method_color

``PALETTE`` is the ordered categorical palette: use it for any series that has no
entry in ``METHOD_COLORS`` (cycle it with ``PALETTE[i % len(PALETTE)]``).
``METHOD_COLORS`` fixes the colour of each read-out method so the same method is
the same colour in every figure.  ``HIGHLIGHT`` marks significance / the panel a
figure is about; ``NULL_BAND`` (light grey) is reserved for null distributions
and permutation bands - never use grey for a real series.
"""
from __future__ import annotations

PALETTE = ["#BD4DA3", "#8182BA", "#B58581", "#88C6E2", "#FBF065", "#C5E4E7"]

METHOD_COLORS = {
    "MODEVAR_RIDGE": "#B58581",
    "PCFC_L1 (modal)": "#88C6E2",
    "PCFC_L2 (modal)": "#8182BA",
    "PCFC_L2 (ROI116)": "#BD4DA3",
    "PCFC_L2 (NET8)": "#C5E4E7",
}

HIGHLIGHT = "#FBF065"          # significance / emphasis
NULL_BAND = "#D9D9D9"          # light grey: null bands ONLY
GRID = "#B0B0B0"

# a few aliases that appear as method labels in the result tables
_ALIASES = {
    "MODEVAR_RIDGE116": "MODEVAR_RIDGE",
    "PCFC_L1": "PCFC_L1 (modal)",
    "PCFC_L2": "PCFC_L2 (modal)",
}


def method_color(name: str, fallback_index: int = 0) -> str:
    """Colour for a method label; falls back to the categorical palette."""
    key = _ALIASES.get(name, name)
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    return PALETTE[fallback_index % len(PALETTE)]
