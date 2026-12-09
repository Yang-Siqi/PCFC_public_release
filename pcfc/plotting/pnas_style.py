"""PNAS figure style for the v9 main figures (2026-11-09).

PNAS two-column width is 17.8 cm; figure text must be at least 6 pt at final size (PNAS digital-art guidance:
at least 6-8 pt) and one font family is used across all figures. Figures are laid out directly at final size,
so the sizes below are final sizes.

    from pcfc.plotting.pnas_style import PAGE_W_MM, MAX_H_MM, PT_MIN, PT_TICK, PT_BODY, PT_TITLE, PT_LETTER
"""
from __future__ import annotations

PAGE_W_MM = 178.0      # PNAS two-column width
MAX_H_MM = 225.0       # PNAS maximum figure height
FONT = "Arial"

PT_MIN = 6.0           # nothing smaller anywhere
PT_TICK = 6.5          # tick labels, dense labels
PT_BODY = 7.5          # axis labels, row labels, keys, value text
PT_TITLE = 8.0         # panel titles
PT_LETTER = 9.0        # panel letters: bold, UPPERCASE (A, B, C)

LW_DATA_MIN = 0.5      # data lines (pt)


def letter_text(i: int) -> str:
    """Panel letter for panel index i (0 -> 'A')."""
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]
