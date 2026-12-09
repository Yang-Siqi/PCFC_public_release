#!/usr/bin/env python3
r"""Region x region and network x network matrices.

Parcel matrix (Figure 4a language): the square holds one cell per pair, rows and
columns in hemisphere-then-network order; Yeo-coloured network bars sit OUTSIDE
the square on the left and on top; thin white separators mark the network
boundaries, a slightly heavier ink one the hemisphere boundary; the colour bar
hangs to the right; the network names are a swatch legend (the blocks are too
thin for in-line labels at 45 mm).  Zero cells print white so a sparse matrix
reads as "these pairs only".

Network matrix: the parcel matrix aggregated to blocks (mean / sum / count),
labelled on both axes, optionally annotated with the values in each cell.

Colour limits are data-true (symmetric about 0 for diverging ramps); only the
labelled tick positions are rounded to nice numbers.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from . import style as S
from .atlas import aggregate, order_indices


def _limits(values: np.ndarray, cmap_name: str, vmin, vmax):
    finite = values[np.isfinite(values)]
    if S.is_diverging(cmap_name):
        m = float(np.abs(finite).max()) if finite.size else 1.0
        if vmax is not None and vmin is None:
            return -vmax, vmax
        return (-m if vmin is None else vmin), (m if vmax is None else vmax)
    lo = float(finite.min()) if vmin is None else vmin
    hi = float(finite.max()) if vmax is None else vmax
    if lo == hi:
        hi = lo + 1.0
    return lo, hi


def draw_parcel_matrix(fig, box, M, blocks, atlas, *, cmap_name: str = "signed", lo: float, hi: float,
                       bars: bool = True, bar_mm: float = 1.6, separators: bool = True,
                       hemi_labels: bool = True, zero_white: bool = True, frame: bool = True):
    """Draw an already-ordered parcel matrix `M` (with its `blocks`) into the mm
    box (x, y, w, h).  Returns (im, ax)."""
    n = M.shape[0]
    cmap = S.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    x, y, w, h = box
    ax = S.ax_mm(fig, x, y, w, h)
    data = np.ma.masked_where(M == 0, M) if zero_white else np.ma.masked_invalid(M)
    im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi, extent=[-0.5, n - 0.5, n - 0.5, -0.5],
                   origin="upper", aspect="equal", interpolation="nearest", zorder=1)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    S.frame_axes(ax, on=frame)
    cells_per_mm = n / w
    if bars:
        t = bar_mm * cells_per_mm
        g = 0.45 * cells_per_mm
        for b in blocks:
            col = atlas.color_of(b["network"])
            ax.add_patch(Rectangle((-g - t, b["start"] - 0.5), t, b["stop"] - b["start"],
                                   facecolor=col, edgecolor="none", clip_on=False, zorder=3))
            ax.add_patch(Rectangle((b["start"] - 0.5, -g - t), b["stop"] - b["start"], t,
                                   facecolor=col, edgecolor="none", clip_on=False, zorder=3))
    if separators:
        for prev, b in zip(blocks, blocks[1:]):
            k = b["start"]
            heavy = prev["hemisphere"] != b["hemisphere"]
            colour = S.INK if heavy else "white"
            lw = 0.5 if heavy else 0.45
            ax.axhline(k - 0.5, color=colour, lw=lw, zorder=4)
            ax.axvline(k - 0.5, color=colour, lw=lw, zorder=4)
    if hemi_labels and bars:
        hs = list(dict.fromkeys(b["hemisphere"] for b in blocks))
        if len(hs) == 2:
            for hh in hs:
                bl = [b for b in blocks if b["hemisphere"] == hh]
                c0, c1 = min(b["start"] for b in bl), max(b["stop"] for b in bl)
                S.text_mm(fig, x + (c0 + c1) / 2.0 / cells_per_mm, y - bar_mm - 0.45 - 0.8, hh,
                          ha="center", va="baseline")
    return im, ax


def parcel_matrix_figure(matrix, atlas, *, size_mm: float = 45.0, cmap_name: str = "signed",
                         vmin=None, vmax=None, order: str = "hemi-network", bars: bool = True,
                         legend: bool = True, colorbar: bool = True, cbar_label: str | None = None,
                         title: str | None = None, ticks=None, zero_white: bool = True,
                         frame: bool = True, hemi_labels: bool = True):
    """Standalone parcel matrix figure. Returns (fig, report)."""
    perm, blocks = order_indices(atlas, order)
    M = matrix[np.ix_(perm, perm)]
    lo, hi = _limits(M, cmap_name, vmin, vmax)
    ticks = ticks or S.nice_ticks(lo, hi)
    bar_mm = 1.6 if bars else 0.0
    left = 1.5 + (bar_mm + 0.45 if bars else 0.0)
    top = 1.5 + (bar_mm + 0.45 if bars else 0.0) + (2.8 if (hemi_labels and bars) else 0.0) \
        + (3.4 if title else 0.0)
    cb_w, cb_gap = 1.8, 2.2
    cb_room = (cb_gap + cb_w + S.colorbar_extent_mm(ticks, cbar_label) + 1.0) if colorbar else 1.5
    leg_w = 0.0
    if legend:
        labels = [atlas.label_of(n, "short") for n in atlas.network_order]
        leg_w = 2.0 + 1.0 + max(S.text_width_mm(l, S.PT_DENSE) for l in labels) + 2.0
    W = left + size_mm + cb_room + leg_w
    H = top + size_mm + 1.5
    fig = S.new_figure(W, H)
    if title:
        S.text_mm(fig, left, 1.5 + 2.4, title, fontweight="bold")
    im, ax = draw_parcel_matrix(fig, (left, top, size_mm, size_mm), M, blocks, atlas,
                                cmap_name=cmap_name, lo=lo, hi=hi, bars=bars, bar_mm=bar_mm,
                                zero_white=zero_white, frame=frame, hemi_labels=hemi_labels)
    x_next = left + size_mm
    if colorbar:
        S.vcolorbar(fig, x_next + cb_gap, top, cb_w, size_mm, S.get_cmap(cmap_name), lo, hi,
                    ticks=ticks, label=cbar_label, outline=S.INK)
        x_next += cb_room
    if legend:
        entries = [(atlas.color_of(n), atlas.label_of(n, "short")) for n in atlas.network_order]
        y_leg = top + size_mm / 2.0 - len(entries) * 2.8 / 2.0
        S.swatch_legend(fig, x_next + 0.5, y_leg, entries, row_mm=2.8, swatch_mm=2.0)
    info = {"order": order, "vmin": lo, "vmax": hi, "ticks": ticks, "n": M.shape[0],
            "nonzero_pairs": int(np.count_nonzero(np.triu(M, 1))),
            "blocks": [{"network": b["network"], "hemisphere": b["hemisphere"],
                        "n": b["stop"] - b["start"]} for b in blocks]}
    report = {"kind": "parcel_matrix", "size_mm": [W, H], "matrix": info,
              "cmap": cmap_name, "layout": S.layout_check(fig)}
    return fig, report


def network_matrix_figure(matrix, atlas, *, by: str = "network", stat: str = "mean",
                          size_mm: float = 40.0, cmap_name: str = "signed", vmin=None, vmax=None,
                          annotate: bool = True, fmt: str = "{:.2f}", label_kind: str = "abbrev",
                          colorbar: bool = True, cbar_label: str | None = None, title: str | None = None,
                          ticks=None, lower_only: bool = False, frame: bool = True,
                          M=None, labels=None):
    """Network x network block matrix (aggregated here unless M/labels are given)."""
    if M is None:
        M, labels, nets = aggregate(matrix, atlas, by=by, stat=stat)
        if label_kind == "short":
            labels = [(l.split(" ")[0] + " " if " " in l else "") + atlas.label_of(n, "short")
                      for l, n in zip(labels, nets)]
    G = M.shape[0]
    lo, hi = _limits(M, cmap_name, vmin, vmax)
    ticks = ticks or S.nice_ticks(lo, hi)
    cmap = S.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    label_mm = max(S.text_width_mm(l, S.PT_BODY) for l in labels) + 1.5
    left = 1.5 + label_mm
    top = 1.5 + (3.4 if title else 0.0)
    cb_w, cb_gap = 1.8, 2.2
    cb_room = (cb_gap + cb_w + S.colorbar_extent_mm(ticks, cbar_label) + 1.0) if colorbar else 1.5
    W = left + size_mm + cb_room
    H = top + size_mm + label_mm + 1.0
    fig = S.new_figure(W, H)
    if title:
        S.text_mm(fig, left, 1.5 + 2.4, title, fontweight="bold")
    ax = S.ax_mm(fig, left, top, size_mm, size_mm)
    data = np.ma.masked_invalid(M.astype(float))
    if lower_only:
        data = np.ma.masked_where(np.triu(np.ones_like(M, bool), 1), data)
    ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi, extent=[-0.5, G - 0.5, G - 0.5, -0.5],
              origin="upper", aspect="equal", interpolation="nearest", zorder=1)
    for k in range(1, G):
        ax.axhline(k - 0.5, color="white", lw=0.6, zorder=3)
        ax.axvline(k - 0.5, color="white", lw=0.6, zorder=3)
    ax.set_xlim(-0.5, G - 0.5)
    ax.set_ylim(G - 0.5, -0.5)
    ax.set_xticks(range(G))
    ax.set_yticks(range(G))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.tick_params(length=0, pad=1.5)
    S.frame_axes(ax, on=frame)
    if annotate:
        for a in range(G):
            for b in range(G):
                if np.ma.is_masked(data[a, b]):
                    continue
                v = M[a, b]
                rgba = cmap((v - lo) / (hi - lo) if hi > lo else 0.5)
                txt = S.INK if S.cie_lightness(rgba[:3]) > 55 else "white"
                ax.text(b, a, fmt.format(v).replace("-", "−"), ha="center", va="center",
                        fontsize=S.PT_DENSE, color=txt, zorder=4)
    if colorbar:
        S.vcolorbar(fig, left + size_mm + cb_gap, top, cb_w, size_mm, cmap, lo, hi,
                    ticks=ticks, label=cbar_label, outline=S.INK)
    report = {"kind": "network_matrix", "by": by, "stat": stat, "labels": labels,
              "vmin": lo, "vmax": hi, "ticks": ticks, "size_mm": [W, H],
              "layout": S.layout_check(fig)}
    return fig, report
