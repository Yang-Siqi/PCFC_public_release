#!/usr/bin/env python3
r"""Scaffold every chart shares: the standalone canvas, legends beside the data
box, titles, and the report skeleton.

A chart is a function ``draw_<name>(fig, box, df, ...) -> info`` that draws into
the millimetre box ``(x, y, w, h)`` (y from the TOP) of an existing canvas and
returns ``{"ax": ..., "report": {...}}``.  That is the form a multi-panel figure
needs.  ``standalone`` wraps it for the CLI: it makes a canvas with slack round
the box, calls the chart, adds the title and runs the layout check; the tight
save then crops the slack, so the DATA BOX keeps its exact size in millimetres
and the page grows round whatever labels and legends the data needs.
"""

from __future__ import annotations

import numpy as np

from . import style as S

MARGIN = 55.0   # mm of blank canvas round the data box; cropped by the tight save
LEGEND_GAP = 2.5


def canvas(w: float, h: float):
    fig = S.new_figure(w + 2 * MARGIN, h + 2 * MARGIN)
    return fig, (MARGIN, MARGIN, float(w), float(h))


def content_bounds_mm(fig) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) of everything drawn, mm from the canvas' left / top."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    _, H = S.size_mm(fig)
    return bb.x0 / S.MM, H - bb.y1 / S.MM, bb.x1 / S.MM, H - bb.y0 / S.MM


def add_title(fig, box, title: str | None) -> None:
    """Bold 7 pt title, left-aligned with the data box, above everything drawn."""
    if not title:
        return
    _, top, _, _ = content_bounds_mm(fig)
    S.text_mm(fig, box[0], top - 1.6, title, fontsize=S.PT_BODY, fontweight="bold")


def standalone(draw, *, w: float, h: float, title: str | None = None, **kw):
    """Run `draw` on a fresh canvas; returns (fig, report)."""
    fig, box = canvas(w, h)
    info = draw(fig, box, **kw) or {}
    add_title(fig, box, title)
    report = dict(info.get("report", {}))
    report["panel_mm"] = [float(v) for v in info.get("panel_mm", (w, h))]
    report["size_mm"] = list(S.tight_size_mm(fig))
    report["layout"] = S.layout_check(fig, tight=True)
    return fig, report


def legend_right(fig, box, entries, kind: str = "swatch", title: str | None = None,
                 top: float = 0.0, gap: float = LEGEND_GAP, x: float | None = None) -> float:
    """Legend to the right of the data box, top-aligned with it.

    `entries` = [(colour, label), ...]; `kind` is 'swatch' (filled marks),
    'line' (lines) or 'marker' (points).  Returns the bottom edge in mm so
    another legend can be stacked below."""
    if not entries:
        return box[1] + top
    x0 = box[0] + box[2] + gap if x is None else x
    y0 = box[1] + top
    if title:
        S.text_mm(fig, x0, y0 + 2.0, title, fontsize=S.PT_DENSE)
        y0 += 3.2
    if kind == "line":
        return S.line_legend(fig, x0, y0, [(c, S.LW_CURVE, l) for c, l in entries])
    if kind == "marker":
        return S.marker_legend(fig, x0, y0, entries)
    return S.swatch_legend(fig, x0, y0, entries)


def colorbar_right(fig, box, cmap, vmin: float, vmax: float, label: str | None = None,
                   ticks=None, gap: float = 2.2, x: float | None = None,
                   height: float | None = None, width: float = 1.8):
    """Vertical colour bar to the right of the data box (at most 30 mm tall, top-aligned)."""
    h = min(box[3], 30.0) if height is None else height
    x0 = box[0] + box[2] + gap if x is None else x
    return S.vcolorbar(fig, x0, box[1], width, h, cmap, vmin, vmax,
                       ticks=ticks, label=label, outline=S.INK)


def corner_text(ax, lines, x=None, y=None, loc: str | None = None, fontsize: float | None = None,
                color: str | None = None):
    """Small annotation in a corner of the data box.  With `x`, `y` (data
    coordinates of the points) and no `loc`, the emptiest corner is used."""
    if isinstance(lines, str):
        lines = [lines]
    if loc is None:
        loc = emptiest_corner(ax, x, y) if x is not None else "upper left"
    ha = "left" if "left" in loc else "right"
    va = "top" if "upper" in loc else "bottom"
    fx = 0.04 if ha == "left" else 0.96
    fy = 0.955 if va == "top" else 0.045
    return ax.text(fx, fy, "\n".join(lines), transform=ax.transAxes, ha=ha, va=va,
                   fontsize=S.PT_DENSE if fontsize is None else fontsize,
                   color=S.INK if color is None else color, linespacing=1.25, zorder=20)


def emptiest_corner(ax, x, y, frac: float = 0.38) -> str:
    """Corner of the axes holding the fewest points (in a frac x frac/2 window)."""
    pts = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([x, y])))
    px, py = pts[:, 0], pts[:, 1]
    counts = {
        "upper left": np.sum((px < frac) & (py > 1 - frac / 2)),
        "upper right": np.sum((px > 1 - frac) & (py > 1 - frac / 2)),
        "lower right": np.sum((px > 1 - frac) & (py < frac / 2)),
        "lower left": np.sum((px < frac) & (py < frac / 2)),
    }
    return min(counts, key=counts.get)


def mm_to_data_y(ax, box, mm: float) -> float:
    """Height of `mm` millimetres in y data units (linear axis)."""
    lo, hi = ax.get_ylim()
    return (hi - lo) * mm / box[3]


def mm_to_data_x(ax, box, mm: float) -> float:
    lo, hi = ax.get_xlim()
    return (hi - lo) * mm / box[2]


_LABEL_OFFSETS = [(1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1.3), (0, -1.3), (1.5, 0), (-1.5, 0)]


def label_points(fig, ax, xs, ys, texts, fontsize: float | None = None, avoid=()) -> None:
    """Name some points without letting the names sit on each other.

    Greedy: labels are placed in the order given (most important first); each
    tries eight directions at four distances and takes the first spot that is
    inside the axes and free of earlier labels, of the labelled points and of
    the text artists in `avoid` (e.g. the r / p / n note).  A label that had to
    move away gets a hairline leader."""
    fontsize = S.PT_DENSE if fontsize is None else fontsize
    if len(texts) == 0:
        return
    px = fig.dpi / 72.0                                    # pixels per point
    pts = ax.transData.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
    box = ax.get_window_extent()
    h = fontsize * 1.0 * px
    taken = [(p[0] - 2 * px, p[1] - 2 * px, p[0] + 2 * px, p[1] + 2 * px) for p in pts]
    if avoid:
        fig.canvas.draw()
        for t in avoid:
            bb = t.get_window_extent(fig.canvas.get_renderer())
            taken.append((bb.x0 - px, bb.y0 - px, bb.x1 + px, bb.y1 + px))

    def free(b):
        if b[0] < box.x0 or b[2] > box.x1 or b[1] < box.y0 or b[3] > box.y1:
            return False
        return all(b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3] for t in taken)

    for (cx, cy), x, y, text in zip(pts, xs, ys, texts):
        w = S.text_width_mm(str(text), fontsize) / 25.4 * fig.dpi
        choice = None
        for dist in (2.4, 6.0, 10.0, 15.0):
            for ux, uy in _LABEL_OFFSETS:
                dx, dy = ux * dist * px, uy * dist * px
                x0 = cx + dx if ux > 0 else cx + dx - w if ux < 0 else cx - w / 2
                y0 = cy + dy if uy > 0 else cy + dy - h if uy < 0 else cy - h / 2
                b = (x0, y0, x0 + w, y0 + h)
                if free(b):
                    choice = (ux, uy, dist, b)
                    break
            if choice:
                break
        if choice is None:
            ux, uy, dist = 1, 1, 2.4
            b = (cx + dist * px, cy + dist * px, cx + dist * px + w, cy + dist * px + h)
        else:
            ux, uy, dist, b = choice
        taken.append(b)
        ax.annotate(str(text), (x, y), xytext=(ux * dist, uy * dist), textcoords="offset points",
                    ha="left" if ux > 0 else "right" if ux < 0 else "center",
                    va="bottom" if uy > 0 else "top" if uy < 0 else "center",
                    fontsize=fontsize, zorder=9, path_effects=halo(),
                    arrowprops=dict(arrowstyle="-", lw=0.3, color=S.MUTED, shrinkA=0.5, shrinkB=1.5)
                    if dist > 4 else None)


def text_color_on(rgba) -> str:
    """Ink or white, whichever reads on this fill."""
    return "white" if S.cie_lightness(rgba[:3]) < 55 else S.INK


def halo():
    """White outline for text that sits on marks."""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=1.4, foreground="white")]


def caption_draft(report: dict) -> str:
    """A caption entry assembled from the report: the claim, what the marks
    encode, n, the test and adjustment, any display choice.  It is a DRAFT -
    the facts are right because they come from the run; the wording is yours.
    Having it is what makes it safe to keep explanations out of the panel."""
    parts = []
    claim = (report.get("claim") or "").strip()
    if claim:
        parts.append(claim.rstrip(".") + ".")
    enc = report.get("encoding")
    if isinstance(enc, dict):
        enc = "; ".join(f"{k.replace('_', ' ')} = {v}" for k, v in enc.items() if v not in (None, "none"))
    if enc:
        parts.append(enc[0].upper() + enc[1:].rstrip(".") + ".")
    groups = report.get("groups")
    if groups and all("n" in g for g in groups) and not report.get("hue"):
        named = [g for g in groups if g.get("level") is not None]
        parts.append("n = " + ", ".join(f"{g['n']} ({g['level']})" for g in named) + "." if named
                     else f"n = {groups[0]['n']}.")
    elif "n_complete" in report:
        parts.append(f"n = {report['n_complete']} with complete data.")
    elif isinstance(report.get("n"), int):
        parts.append(f"n = {report['n']}.")
    comps = report.get("comparisons") or []
    tests = sorted({c["test"] for c in comps if c.get("test")})
    if tests:
        adj = report.get("p_adjustment", "")
        parts.append(f"{' and '.join(tests)}, two-sided"
                     + (f"; P values {adj}-adjusted." if adj and not adj.startswith("none") else "."))
    corr = report.get("correlation")
    if isinstance(corr, dict) and corr.get("method"):
        parts.append(f"{corr['method'].capitalize()} correlation.")
    if "observed" in report:
        parts.append(f"Permutation P ({report['observed']['tail']}-tailed) = (k + 1) / (n + 1) from "
                     f"{report['observed']['n_null']} null values.")
    if report.get("interval"):
        parts.append(f"Interval: {report['interval']}.")
    if report.get("overrides"):
        why = f" ({report['reason']})" if report.get("reason") else ""
        parts.append("Display choices: " + ", ".join(f"{k} = {v}" for k, v in report["overrides"].items()) + why + ".")
    return " ".join(parts)


def facet(spec, df, by: str, kw: dict, *, chart: str, w: float, h: float, ncol: int | None = None,
          share: str = "both", order=None, title: str | None = None):
    """Small multiples: the same chart once per level of `by`, in a grid.  With
    `share`, the panels get common limits, and inner axis labels are dropped -
    the comparison across panels is then read off one scale (rule 4.1)."""
    import inspect
    from . import data as D
    D.need(df, by)
    levels = D.levels(df[by], D.as_list(order))
    n = len(levels)
    if n < 2:
        raise SystemExit(f"column {by!r} has a single level; nothing to facet")
    ncol = int(ncol or min(n, 4))
    nrow = -(-n // ncol)
    share_x, share_y = share in ("both", "x"), share in ("both", "y")
    hgap = 5.0 if share_y else 13.0
    vgap = 8.0 if share_x else 15.0
    fig = S.new_figure(2 * MARGIN + ncol * w + (ncol - 1) * hgap, 2 * MARGIN + nrow * h + (nrow - 1) * vgap)
    params = inspect.signature(spec["func"]).parameters
    panels = []
    for i, lv in enumerate(levels):
        r, c = divmod(i, ncol)
        box = (MARGIN + c * (w + hgap), MARGIN + r * (h + vgap), float(w), float(h))
        kk = dict(kw)
        if "legend" in params:
            kk["legend"] = (i == min(ncol, n) - 1)             # one key, beside the top-right panel
        before = set(fig.axes)
        info = spec["func"](fig, box, df=df[df[by].astype(str) == lv], **kk) or {}
        if len(set(fig.axes) - before) != 1 or "ax" not in info:
            raise SystemExit(f"`{chart}` draws several axes per panel (marginals, colour bar, composite) and cannot "
                             "be faceted by this command; compose it with the Python API instead")
        S.text_mm(fig, box[0] + w / 2.0, box[1] - 1.5, lv, ha="center", fontsize=S.PT_BODY)
        panels.append((lv, r, c, info))
    axes = [p[3]["ax"] for p in panels]

    def union(getter):
        ends = [getter(a) for a in axes]
        lo, hi = min(min(e) for e in ends), max(max(e) for e in ends)
        return (hi, lo) if ends[0][0] > ends[0][1] else (lo, hi)      # keep an inverted axis inverted

    limits = {}
    if share_x:
        limits["x"] = union(lambda a: a.get_xlim())
    if share_y:
        limits["y"] = union(lambda a: a.get_ylim())
    for i, (lv, r, c, info) in enumerate(panels):
        ax = info["ax"]
        if share_x:
            ax.set_xlim(*limits["x"])
            if i + ncol < n:
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
        if share_y:
            ax.set_ylim(*limits["y"])
            if c > 0:
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelleft=False)
    add_title(fig, (MARGIN, MARGIN - 4.5, w, h), title)
    report = {"chart": "facet", "of": chart, "by": by, "levels": levels, "grid": [nrow, ncol], "share": share,
              "shared_limits": {k: [float(v[0]), float(v[1])] for k, v in limits.items()},
              "encoding": f"one panel per level of {by}; " + ("panels share their " + " and ".join(limits) + " limits"
                                                              if limits else "each panel has its own limits")
                          + "; inside each panel: " + str(panels[0][3].get("report", {}).get("encoding", "")),
              "panels": {lv: info.get("report", {}) for lv, _, _, info in panels},
              "panel_mm": [float(w), float(h)]}
    report["size_mm"] = list(S.tight_size_mm(fig))
    report["layout"] = S.layout_check(fig, tight=True)
    return fig, report
