#!/usr/bin/env python3
"""Colour-safety proof sheet: original / greyscale / deuteranopia / protanopia.

Vienot, Brettel & Mollon (1999) projections in the RGB->LMS basis they were
defined for (mixing bases tints neutral greys).  Use it on any finished PNG to
check that ramps stay ordered and the sign pair stays separable.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

RGB2LMS = np.array([[17.8824, 43.5161, 4.11935],
                    [3.45565, 27.1554, 3.86714],
                    [0.0299566, 0.184309, 1.46709]])
LMS2RGB = np.linalg.inv(RGB2LMS)
SIMS = {"deuteranopia": np.array([[1.0, 0.0, 0.0], [0.49421, 0.0, 1.24827], [0.0, 0.0, 1.0]]),
        "protanopia": np.array([[0.0, 2.02344, -2.52581], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}


def _lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def simulate(rgb, kind):
    return _srgb((_lin(rgb) @ RGB2LMS.T) @ SIMS[kind].T @ LMS2RGB.T)


def greyscale(rgb):
    y = _lin(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    return _srgb(np.repeat(y[..., None], 3, axis=-1))


def proof_sheet(png: str | Path, out: str | Path | None = None) -> str:
    png = Path(png)
    dest = Path(out) if out else png.with_name(png.stem + "_qa_colour.png")
    src = Image.open(png).convert("RGB")
    src.thumbnail((1400, 1400), Image.LANCZOS)
    rgb = np.asarray(src, dtype=float) / 255.0
    views = [("original", rgb), ("greyscale", greyscale(rgb)),
             ("deuteranopia", simulate(rgb, "deuteranopia")),
             ("protanopia", simulate(rgb, "protanopia"))]
    h, w = rgb.shape[:2]
    fig, axes = plt.subplots(2, 2, figsize=(2 * w / 160, 2 * h / 160), dpi=160)
    for ax, (name, img) in zip(axes.ravel(), views):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(pad=0.6)
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)
    return str(dest)
