"""Figure 2, v9 (2026-11-09): the PNAS revision of the published v8 figure.

Starts from the v8 port of fig2_edges_to_patterns/v5/code/plot_figure2_v8.py (archived unchanged in
<authors archive>): the same inputs (cfg.tables_dir/fig2 written by s5,
cfg.tables_dir/cross_release written by s3), the same drawn-value tables, the same data checks (warnings recorded in the
build log) and hard layout assertions.  v9 changes (the author's annotations of 2026-11-09, design brief V9_DESIGN.md):
  page  178 x <= 225 mm (PNAS two-column width); text sizes from plotting/pnas_style.py: nothing below 6 pt, 6.5 pt
        ticks and dense labels, 7.5 pt axis / row labels, keys and values, 8 pt panel titles, 9 pt bold UPPERCASE panel
        letters; data lines >= 0.5 pt;
  A     glass brains: thicker opaque sign-coloured edges and uniform small nodes (node size carries no meaning); key
        "Positive weight" / "Negative weight" only; the node-map block keeps only its icon, beside the surface maps;
        under the maps only "r = <r>"; comparison: group "FC group difference (t-test)", "PCFC" (was PCFC), rows
        "Weights v_max / v_min (|r|)" (was Direction); the median (IQR) column moved to the SI table
        tables/fig2/TableS_fig2A_comparison.{csv,md} (si_table_a);
  B     no "All participants (n = ...)" label; "Assembly A / B" (was Set A / B); one key row (assemblies, |v|, Yeo-7);
        cartoons (cartoon.py): only the six named regions of an assembly are painted, the rest is glass, region labels
        without percentages, titles "v_max assembly A: right DMN";
  C     per pattern one row: four-cell table + the two glass brains, bars under the table; no "Top 40 edges" header, no
        "Sum = |dq|" line, no source -> target strip; "Within assembly" / "Between assemblies"; one legend row.
Every printed number is taken from the tables and recorded in the build log ("printed").
Imports only the vendored toolkit through pcfc.plotting.common.
"""
from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib._mathtext as _mt  # noqa: E402
_mt.SHRINK_FACTOR = 0.92        # subscripts at 0.92 x: a 7-pt label keeps a 6.4-pt subscript
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from pcfc.plotting.common import (S, atlas as BA, glass as G, surface as BS, PALETTE, NULL_BAND,  # noqa: E402
                                       set_render_cache)
from pcfc.plotting import pnas_style as P  # noqa: E402
from pcfc.plotting import cartoon as FC  # noqa: E402
from pcfc.plotting.cartoon import RG  # noqa: E402

logging.getLogger("nibabel").setLevel(logging.ERROR)
VERSION = "v9 (2026-11-09)"
PCFC = PALETTE[0]               # PCFC model (PCFC-L2, ROI space): magenta #BD4DA3
FULLFC = "#000000"              # full-FC model (black)
POS, NEG = S.SIGN_POS, S.SIGN_NEG
NULL_EDGE = S.BRAIN_OUTLINE     # null medians (grey tick on the grey band)
W_PAGE = P.PAGE_W_MM            # 178 mm
H_MAX = P.MAX_H_MM              # 225 mm
PT_TICK, PT_LAB, PT_TITLE, PT_LETTER, PT_MIN = P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_LETTER, P.PT_MIN
LW_DATA = P.LW_DATA_MIN         # 0.5 pt
RES = 0.25
POOLED = "pooled_1392"          # identifier of the pooled source in the s5 tables (a name, not a count)
LOG: dict = {}
CHECKS: dict = {}
COHORTS: tuple = ("ABIDE_I", "ABIDE_II")
CNAME: dict = {"ABIDE_I": "ABIDE I", "ABIDE_II": "ABIDE II"}
SHORT: dict = {"ABIDE_I": "I", "ABIDE_II": "II"}
N_REL: dict = {}
N_ALL = 0
DIRS = ("max", "min")


def check(name, ok, **info):
    """A data-dependent assertion of the original, kept as a warning (recorded in the build log)."""
    CHECKS[name] = dict(ok=bool(ok), **{k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
                                        for k, v in info.items()})
    if not ok:
        warnings.warn(f"Figure 2 check failed: {name} {info}".encode("ascii", "replace").decode("ascii"),
                      stacklevel=2)


def pair_text(a, b):
    """'ABIDE I vs II' when the two display names share a leading word, else 'A vs B'."""
    pa, pb = CNAME[a].split(" "), CNAME[b].split(" ")
    if len(pa) > 1 and len(pb) > 1 and pa[:-1] == pb[:-1]:
        return f"{CNAME[a]} vs {pb[-1]}"
    return f"{CNAME[a]} vs {CNAME[b]}"


def sub(name, d):
    return rf"${name}_{{\rm {d}}}$"


def tw(fig, s, fontsize=None, weight="normal"):
    t = S.text_mm(fig, 0.0, 0.0, s, fontsize=fontsize or PT_LAB, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


def key_marker(fig, x, y, **kw):
    W, H = S.size_mm(fig)
    fig.add_artist(Line2D([x / W], [1 - y / H], transform=fig.transFigure, ls="none", **kw))


def fig_rect(fig, x, y, w, h, **kw):
    W, H = S.size_mm(fig)
    fig.patches.append(Rectangle((x / W, 1 - (y + h) / H), w / W, h / H, transform=fig.transFigure, **kw))


def fig_line(fig, xs, ys, **kw):
    W, H = S.size_mm(fig)
    fig.add_artist(Line2D([x / W for x in xs], [1 - y / H for y in ys], transform=fig.transFigure, **kw))


def letter(fig, x, y, k):
    """PNAS panel letter: bold, UPPERCASE, 9 pt, top at y mm."""
    S.text_mm(fig, x, y, P.letter_text(k), fontsize=PT_LETTER, fontweight="bold", va="top")


def atlas_project(roi_csv):
    at = BA.load_atlas()
    roi = pd.read_csv(roi_csv, encoding="utf-8-sig")
    assert np.array_equal(at.nodes.network.to_numpy(str), roi.network.to_numpy(str))
    nodes = at.nodes.copy()
    nodes[["R", "A", "S"]] = roi[["R", "A", "S"]].to_numpy(float)
    nodes["label"] = roi.roi.to_numpy(str)
    at.nodes = nodes
    return at, roi


def surf_2x2(fig, imgs, x, y, rh, gap=0.5):
    """L lateral, R lateral above L medial, R medial; returns right edge and bottom."""
    e1 = BS.place_row(fig, [imgs["L_lateral"], imgs["R_lateral"]], x, y, rh, gap=gap)
    e2 = BS.place_row(fig, [imgs["L_medial"], imgs["R_medial"]], x, y + rh + 0.6, rh, gap=gap)
    return max(e1, e2), y + 2 * rh + 0.6


def surf_width(imgs, rh, gap=0.5):
    return max(BS.row_width([imgs["L_lateral"], imgs["R_lateral"]], rh, gap),
               BS.row_width([imgs["L_medial"], imgs["R_medial"]], rh, gap))


def clean_axis(ax, keep=("bottom",)):
    for sd in ("top", "right", "left", "bottom"):
        ax.spines[sd].set_visible(sd in keep)
        ax.spines[sd].set_linewidth(S.LW_TICK)
    ax.tick_params(labelsize=PT_TICK, length=1.3, width=S.LW_TICK, pad=0.8)


def colourbar(fig, x, y, h, cmap, lim, label):
    """Vertical signed colour bar (toolkit vcolorbar) with PNAS tick labels and the label above it."""
    tl = [fmt_s(-lim, 2), "0", fmt_s(lim, 2)]
    cb = S.vcolorbar(fig, x, y, 1.2, h, cmap, -lim, lim, ticks=[-lim, 0.0, lim], ticklabels=tl)
    cb.ax.tick_params(labelsize=PT_TICK)
    S.text_mm(fig, x - 0.2, y - 1.0, label, fontsize=PT_LAB)
    return tl, x + 1.2 + 1.6 + max(tw(fig, s_, PT_TICK) for s_ in tl)


def fmt_s(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "−")


class KeyRow:
    """One row of key items (glyph + label), measured first, then drawn from any x.  y = the glyphs' centre line."""
    GLYPH = {"marker": 2.2, "line": 3.2, "rect": 1.7, "size": 2.6, "text": 0.0, "pair": 5.8}

    def __init__(self, fig, fontsize=PT_LAB):
        self.fig, self.fs, self.items = fig, fontsize, []

    def add(self, kind, label="", gap=3.0, **kw):
        self.items.append((kind, label, gap, kw))
        return self

    def _w(self, kind, label, kw):
        g = kw.get("w", self.GLYPH[kind])
        return g + (0.8 if (g and label) else 0.0) + (tw(self.fig, label, self.fs) if label else 0.0)

    def width(self):
        return sum(self._w(k, lab, kw) + (gap if n < len(self.items) - 1 else 0.0)
                   for n, (k, lab, gap, kw) in enumerate(self.items))

    def draw(self, x, y):
        fig, out = self.fig, []
        for kind, label, gap, kw in self.items:
            g = kw.get("w", self.GLYPH[kind])
            if kind == "marker":
                key_marker(fig, x + g / 2, y, **kw["style"])
            elif kind == "line":
                fig_line(fig, [x, x + g], [y, y], solid_capstyle="round", **kw["style"])
            elif kind == "rect":
                h = kw.get("h", g)
                fig_rect(fig, x, y - h / 2, g, h, **kw["style"])
            elif kind == "pair":                 # dot + tint swatch (assembly key of B)
                key_marker(fig, x + 1.0, y, **kw["style"])
                fig_rect(fig, x + 2.4, y - 0.9, g - 2.4, 1.8, facecolor=kw["tint"], edgecolor="none")
            elif kind == "size":
                kk = S.ax_mm(fig, x + g / 2 - 1.3, y - 1.3, 2.6, 2.6)
                kk.set_xlim(0, 1); kk.set_ylim(0, 1); kk.set_axis_off()
                kk.scatter([0.5], [0.5], s=kw["area"], facecolors="white", edgecolors=S.INK, linewidths=0.35,
                           clip_on=False)
            if label:
                tx = x + g + (0.8 if g else 0.0)
                S.text_mm(fig, tx, y + 0.9 * self.fs / 7.5, label, fontsize=self.fs)
                out.append(label)
            x += self._w(kind, label, kw) + gap
        return x - gap, out


# ====================================================================================== A, left: edges and node maps
A_X0 = 3.0                      # left block: icon | surface maps release 1 | surface maps release 2 | colour bar
ICON_W, ICON_H = 9.0, 10.5
MAP_X0 = 13.2                   # left edge of the first surface slot
MAP_W = 26.4                    # slot of one 2 x 2 surface block (the block is centred in it)
MAP_GAP = 2.2
GLASS_PAD = 1.4                 # a glass brain is MAP_W + GLASS_PAD wide, centred on its slot
RH_V4 = 6.6                     # surface row height used to measure the image aspect
A_HDR = 4.4                     # baseline of the column titles and of the comparison title
A_GLASS = 5.5                   # glass brains top
A_EDGE_LW = (0.5, 1.2)          # pt: |mean weight| 0 .. the largest of both releases
A_EDGE_ALPHA = 0.9
A_NODE_PT2 = 1.6                # uniform node area: node size carries no meaning here
A_KEY = ("Positive weight", "Negative weight")


def node_schematic(fig, x, y, w, h):
    """Icon of the node map: region i with five of its selected edges (two positive, three negative)."""
    ax = S.ax_mm(fig, x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_axis_off()
    ci = (w * 0.40, h * 0.50)
    nb = [((w * 0.06, h * 0.12), POS, 0.9), ((w * 0.70, h * 0.08), NEG, 0.6), ((w * 0.86, h * 0.62), NEG, 0.35),
          ((w * 0.46, h * 0.95), POS, 0.45), ((w * 0.04, h * 0.80), NEG, 0.75)]
    for (px, py), col, m in nb:
        ax.plot([ci[0], px], [ci[1], py], color=col, lw=0.6 + 0.6 * m, solid_capstyle="round", zorder=2)
        ax.plot([px], [py], "o", ms=2.4, mfc=S.NODE_SLATE, mec="white", mew=0.3, zorder=3)
    ax.plot([ci[0]], [ci[1]], "o", ms=5.0, mfc=S.NODE_SLATE, mec="white", mew=0.4, zorder=4)
    S.text_mm(fig, x + ci[0] + 2.0, y + ci[1] + 3.1, "i", fontsize=PT_TICK, fontstyle="italic")
    return ax


def glass_edges(fig, at, x, y, w, sel_w, ij, w_scale):
    """Dorsal glass brain with the selected edges: sign colour, width by |mean weight|, opaque; uniform nodes."""
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    xy = G.project(at.xyz, "dorsal")
    lo, hi = A_EDGE_LW
    lws = lo + (hi - lo) * np.minimum(np.abs(sel_w) / w_scale, 1.0)
    for k in np.argsort(np.abs(sel_w), kind="stable"):          # weakest first, the strongest print on top
        i, j = ij[k]
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=POS if sel_w[k] > 0 else NEG, lw=float(lws[k]),
                alpha=A_EDGE_ALPHA, solid_capstyle="round", zorder=4, clip_on=False)
    ax.scatter(xy[:, 0], xy[:, 1], s=A_NODE_PT2, c=S.NODE_SLATE, edgecolors="white", linewidths=0.2, zorder=6,
               clip_on=False)
    G.frame_view(ax, "dorsal", (w, h))
    info = dict(n_edges_drawn=int(len(sel_w)), n_positive=int((sel_w > 0).sum()), n_negative=int((sel_w < 0).sum()),
                w_abs_max=float(w_scale), lw_range_pt=[float(lws.min()), float(lws.max())], alpha=A_EDGE_ALPHA,
                node_area_pt2=A_NODE_PT2, node_size_encodes="nothing (uniform)")
    return h, info


# ====================================================================================== A, right: comparison
CMP_LAB = 122.4                 # row labels end here
CMP_X0 = 124.0                  # axis
CMP_W = W_PAGE - 1.6 - CMP_X0
CMP_ROW = 4.7
GROUP_GAP = 3.6
XMIN, XMAX = -0.12, 1.0
SIGNED_OBJ = "node_map_signed_net"     # object name of the signed node-map row
TT_GROUP = "FC group difference (t-test)"
PCFC_GROUP = "PCFC"
CMP_ROWS = [
    (TT_GROUP, "ΔFC t map (r)", "FC t-test", "tmap_r", "", "null_label_shuffle_within_site", None),
    ("Full FC", "Weight vector (r)", "Full FC", "full_fc_weight_vector", "", "null_label_shuffle_full_protocol", None),
    ("Full FC", "Top-{k} edges (Jaccard)", "Full FC", "top200_edges_jaccard", "", "null_label_shuffle_full_protocol",
     "null_random_edge_sets"),
    ("Full FC", r"Node map $\tilde{s}$ (r)", "Full FC", SIGNED_OBJ, "", "null_label_shuffle_full_protocol", None),
    (PCFC_GROUP, "Weights " + sub("v", "max") + " (|r|)", "PCFC-L2", "v", "max", "null_label_shuffle_fixed_setting",
     "null_random_isotropic"),
    (PCFC_GROUP, "Haufe " + sub("a", "max") + " (|r|)", "PCFC-L2", "node_loading", "max",
     "null_label_shuffle_fixed_setting", "null_random_isotropic"),
    (PCFC_GROUP, "Weights " + sub("v", "min") + " (|r|)", "PCFC-L2", "v", "min", "null_label_shuffle_fixed_setting",
     "null_random_isotropic"),
    (PCFC_GROUP, "Haufe " + sub("a", "min") + " (|r|)", "PCFC-L2", "node_loading", "min",
     "null_label_shuffle_fixed_setting", "null_random_isotropic"),
    (PCFC_GROUP, r"Edge weights $G$ (r)", "PCFC-L2", "G_weights", "", "null_label_shuffle_fixed_setting", None),
]
V8_ROW_LABEL = {"Weights": "Direction"}         # v8 row labels (drawn tables of v8): "Direction v_max (|r|)"
TTEST_DOT = S.NODE_SLATE        # dots of the t-test row (no method colour: no classifier)


def cmp_rows(k_ita):
    return [(g, lab.replace("{k}", str(k_ita)),) + tuple(rest) for g, lab, *rest in CMP_ROWS]


def comparison_height(rows):
    return GROUP_GAP * len(dict.fromkeys(r[0] for r in rows)) + CMP_ROW * len(rows)


def comparison_panel(fig, y0, rows, pairs, summ, n_pairs_expected, seed=20261028):
    rng = np.random.default_rng(seed)
    rng_added = np.random.default_rng(seed + 1)
    pairs = pairs.copy(); summ = summ.copy()
    pairs["direction"] = pairs["direction"].fillna(""); summ["direction"] = summ["direction"].fillna("")
    ys, y, prev = [], y0, None
    for spec in rows:
        if spec[0] != prev:
            y += GROUP_GAP
            prev = spec[0]
        ys.append(y)
        y += CMP_ROW
    y_end = y
    ax = S.ax_mm(fig, CMP_X0, y0, CMP_W, y_end - y0)
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(y_end - y0, 0)
    ax.axvline(0, color=S.FRAME, lw=S.LW_ZERO, zorder=1)
    tab, printed = [], []
    prev = None
    for (grp, lab, meth, obj, d, nul_up, nul_lo), yy in zip(rows, ys):
        yc = yy - y0 + CMP_ROW / 2.0
        if grp != prev:
            S.text_mm(fig, CMP_LAB, yy - 0.9, grp, ha="right", fontsize=PT_LAB, fontweight="bold")
            printed.append(grp)
            prev = grp
        sel = (pairs.method == meth) & (pairs.object == obj) & (pairs.direction == d) & (pairs.source == "observed")
        vf = pairs[sel & (pairs.level == "cross_folds")].value.to_numpy(float)
        vw = pairs[sel & (pairs.level == "cross_whole")].value.to_numpy(float)
        assert len(vf) > 0 and len(vw) == 1, (obj, d, len(vf), len(vw))
        check(f"a_row_{obj}_{d}_n_pairs", len(vf) == n_pairs_expected, n=len(vf), expected=n_pairs_expected)
        ss = summ[(summ.method == meth) & (summ.object == obj) & (summ.direction == d) & (summ.level == "cross_folds")]
        rec = dict(row=lab, method=meth, object=obj, direction=d, n_pairs=len(vf), median=float(np.median(vf)),
                   q25=float(np.quantile(vf, .25)), q75=float(np.quantile(vf, .75)), whole=float(vw[0]))
        for nul, (b0, b1) in ((nul_up, (-0.44, -0.04)), (nul_lo, (0.04, 0.44))):
            if nul is None:
                continue
            n = ss[ss.null == nul].iloc[0]
            lo, hi = max(float(n.null_q05), XMIN), float(n.null_q95)
            ax.add_patch(Rectangle((lo, yc + b0 * CMP_ROW), hi - lo, (b1 - b0) * CMP_ROW, facecolor=NULL_BAND,
                                   edgecolor="none", zorder=1.5))
            ax.plot([n.null_median] * 2, [yc + b0 * CMP_ROW, yc + b1 * CMP_ROW], color=NULL_EDGE, lw=LW_DATA,
                    zorder=1.6, solid_capstyle="butt")
            rec.update({f"{'upper' if b0 < 0 else 'lower'}_null": nul,
                        f"{'upper' if b0 < 0 else 'lower'}_null_q05": float(n.null_q05),
                        f"{'upper' if b0 < 0 else 'lower'}_null_median": float(n.null_median),
                        f"{'upper' if b0 < 0 else 'lower'}_null_q95": float(n.null_q95)})
        col = FULLFC if meth == "Full FC" else (TTEST_DOT if meth == "FC t-test" else PCFC)
        jit = (rng_added if obj == "tmap_r" else rng).uniform(-0.30, 0.30, vf.size) * CMP_ROW
        ax.scatter(vf, yc + jit, s=1.3, c=col, alpha=0.45, linewidths=0, zorder=3, clip_on=False)
        ax.plot([rec["q25"], rec["q75"]], [yc, yc], color=S.INK, lw=0.9, zorder=4, solid_capstyle="butt")
        ax.plot([rec["median"]] * 2, [yc - 0.36 * CMP_ROW, yc + 0.36 * CMP_ROW], color=S.INK, lw=0.9, zorder=4,
                solid_capstyle="butt")
        ax.plot(vw, [yc], marker="D", ms=3.2, mfc="white", mec=S.INK, mew=0.6, ls="none", zorder=5, clip_on=False)
        S.text_mm(fig, CMP_LAB, yy + CMP_ROW / 2.0 + 0.95, lab, ha="right", fontsize=PT_LAB)
        printed.append(lab)
        tab.append(rec)
    ax.set_yticks([])
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    clean_axis(ax)
    xl = f"Similarity of an {CNAME[COHORTS[0]]} fit and an {CNAME[COHORTS[1]]} fit"
    ax.set_xlabel(xl, fontsize=PT_LAB, labelpad=1.2)
    LOG.setdefault("printed", {})["a_comparison_text"] = printed + ["0", "0.25", "0.5", "0.75", "1", xl]
    return y_end, pd.DataFrame(tab)


def comparison_key(fig, x, y, n_pairs):
    """Two key rows under the comparison axis; returns the bottom (mm) and the printed labels."""
    k1 = KeyRow(fig)
    k1.add("marker", f"pair of CV fits ({n_pairs})", gap=3.2, w=1.6,
           style=dict(marker="o", ms=1.7, mfc=S.NODE_SLATE, mec=S.NODE_SLATE, mew=0.2, alpha=0.7))
    k1.items.append(("cross", "median, IQR", 3.2, dict(w=2.6)))
    k1.add("marker", "whole releases", w=1.8, style=dict(marker="D", ms=3.2, mfc="white", mec=S.INK, mew=0.6))
    xx, out = x, []
    for kind, label, gap, kw in k1.items:                    # KeyRow plus the median-IQR cross glyph
        g = kw.get("w", KeyRow.GLYPH.get(kind, 0.0))
        if kind == "cross":
            fig_line(fig, [xx, xx + g], [y, y], color=S.INK, lw=0.9, solid_capstyle="butt")
            fig_line(fig, [xx + g / 2, xx + g / 2], [y - 0.9, y + 0.9], color=S.INK, lw=0.9, solid_capstyle="butt")
        else:
            key_marker(fig, xx + g / 2, y, **kw["style"])
        S.text_mm(fig, xx + g + 0.8, y + 0.9, label, fontsize=PT_LAB)
        out.append(label)
        xx += g + 0.8 + tw(fig, label) + gap
    right1 = xx
    y2 = y + 3.4
    lead = "Null 5–95% (tick, median):"
    S.text_mm(fig, x, y2 + 0.9, lead, fontsize=PT_LAB)
    out.append(lead)
    xx = x + tw(fig, lead) + 1.8
    for lab, half in (("label shuffle", -1), ("random", 1)):
        fig_rect(fig, xx, y2 - 1.0 if half < 0 else y2 + 0.1, 3.4, 0.9, facecolor=NULL_BAND, edgecolor="none")
        fig_line(fig, [xx + 1.7, xx + 1.7], [y2 - 1.0, y2 - 0.1] if half < 0 else [y2 + 0.1, y2 + 1.0],
                 color=NULL_EDGE, lw=LW_DATA, solid_capstyle="butt")
        S.text_mm(fig, xx + 4.2, y2 + 0.9, lab, fontsize=PT_LAB)
        out.append(lab)
        xx += 4.2 + tw(fig, lab) + 3.0
    return y2 + 1.6, max(right1, xx - 3.0), out


# ====================================================================================== B
B_SETS = {"max": "right DMN vs left DMN + somatomotor", "min": "salience / control vs somatomotor"}
B_DOT_W = 17.0
B_TITLE_DY = 3.3                # title baseline below the panel top
B_DOTS_DY = 5.0                 # dot brain top below the panel top
B_MAP_X = 20.4                  # release maps start this far right of the column
B_MAP_GAP = 1.2
B_MAP_DY = 2.6                  # maps top below the dot-brain top
B_R_DY = 2.7                    # r text baseline below the maps
B_KEY_DY = 2.6                  # key centre line below the lower of the dot brain / r text
B_CART_DY = 3.3                 # cartoons top below the key centre line
B_CB_ROOM = 9.6                 # colour bar + tick labels right of the maps


def b_dot_area(v_abs, vmax_all):
    return 0.5 + 11.0 * np.asarray(v_abs, float) / vmax_all


# ====================================================================================== C
HEADLINE = {"max": "between-assembly hypo-connectivity in ASD", "min": "within-assembly hypo-connectivity in ASD"}
REL_NAME = {"within": "Within assembly", "between": "Between assemblies"}
REL_LINES = {"within": "Within\nassembly", "between": "Between\nassemblies"}
K_SHOW = 40                     # reset by draw() from top40_summary (k)
C_HEAD_DY = 3.3                 # heading baseline below the panel top
C_TOP_DY = 4.6                  # table / brain-header block top below the panel top
C_LAB_W = 12.6                  # table row labels end here (from the column's left edge)
CELL_W, CELL_H = 9.6, 6.0
CELL_FULL = 0.6
C_GAP = 2.0                     # table -> first brain
C_BRAIN_W = 25.0
C_BRAIN_GAP = 1.2
C_BRAIN_DY = 3.4                # brains top below the block top (header above)
C_BARS_DY = 2.8                 # bars top below the table
BAR_PITCH = 2.1
BAR_SPAN = 0.4
BAR_COL = S.NODE_SLATE
LW_E0, LW_E1 = LW_DATA, 1.6
NODE_STYLE = "ink"
NODE_EW = 0.7
C_LEG_DY = 3.4                  # legend centre line below the lowest element of the two columns


def node_paint(st):
    """(face, edge, edge width) of an assembly-A / assembly-B node in panel C."""
    if NODE_STYLE == "ink":
        return (S.INK, "white", 0.3) if st == "A" else ("white", S.INK, 0.5)
    return FC.SET_COLOUR[st], "white", 0.3


def c_node_area(v_abs, vmax_all):
    return (C_BRAIN_W / B_DOT_W) ** 2 * b_dot_area(v_abs, vmax_all)


def c_edge_lw(c, cscale):
    return LW_E0 + (LW_E1 - LW_E0) * min(abs(float(c)) / cscale, 1.0)


def c_table(fig, x0, y, cells, dq, rec, s_d, printed):
    gx = x0 + C_LAB_W + 0.6
    S.text_mm(fig, gx + CELL_W, y + 2.3, "FC in ASD", ha="center", fontsize=PT_TICK)
    for c_, ds in enumerate(("higher", "lower")):
        S.text_mm(fig, gx + (c_ + 0.5) * CELL_W, y + 4.7, ds, ha="center", fontsize=PT_TICK)
    gy = y + 5.6
    for r_, rel in enumerate(("within", "between")):
        yy = gy + r_ * CELL_H
        S.text_mm(fig, x0 + C_LAB_W, yy + CELL_H / 2, REL_LINES[rel], ha="right", va="center", fontsize=PT_TICK,
                  linespacing=1.0)
        for c_, ds in enumerate(("higher", "lower")):
            val = s_d * cells[(rel, ds)]
            col = POS if ds == "higher" else NEG
            t = float(np.clip(abs(val) / CELL_FULL, 0, 1))
            fill = S.mix("#FFFFFF", col, t)
            fig_rect(fig, gx + c_ * CELL_W, yy, CELL_W, CELL_H, facecolor=fill, edgecolor="white", lw=0.6)
            ink = "white" if S.cie_lightness(fill) < 62 else S.INK
            S.text_mm(fig, gx + (c_ + 0.5) * CELL_W, yy + CELL_H / 2 + 0.95, fmt_s(val), ha="center",
                      fontsize=PT_LAB, color=ink)
            printed["cells"].append(fmt_s(val))
            rec[f"cell_{rel}_{ds}"] = val
            rec[f"cell_{rel}_{ds}_fill"] = fill
            rec[f"cell_{rel}_{ds}_text_colour"] = ink
    assert abs(sum(s_d * v_ for v_ in cells.values()) - abs(dq)) < 1e-12
    rec["delta_q"] = dq
    rec["sign_s"] = s_d
    rec["abs_delta_q"] = abs(dq)
    return gy + 2 * CELL_H


def c_bars(fig, x0, y, dn, bars, rec, s_d, printed):
    b = bars[bars.direction == dn]
    hp = b[b.partition == "hemisphere_pair"].set_index("category").loc[["LL", "LR", "RR"]].reset_index()
    bl = b[b.partition == "network_block"].sort_values("rank_abs_block")
    rows = pd.concat([hp, bl], ignore_index=True)
    yy = np.r_[0, 1, 2, 3.6 + np.arange(len(bl))]
    ax_x = x0 + C_LAB_W + 0.6
    ax_w = 2 * CELL_W
    h = (yy[-1] + 1.2) * BAR_PITCH
    ax = S.ax_mm(fig, ax_x, y, ax_w, h)
    for y_, r in zip(yy, rows.itertuples()):
        val, w0, w1 = s_d * r.sum_C_foldmean, s_d * r.sum_C_min, s_d * r.sum_C_max
        check(f"c_bar_{dn}_{r.label}_inside_0_{BAR_SPAN}", val > 0 and min(w0, w1) >= 0 and max(w0, w1) <= BAR_SPAN,
              val=float(val), w0=float(w0), w1=float(w1))
        ax.barh(y_, val, height=0.66, color=BAR_COL, edgecolor="none", zorder=2)
        ax.plot([min(w0, w1), max(w0, w1)], [y_, y_], color=S.INK, lw=LW_DATA, zorder=3, solid_capstyle="butt")
        rec[f"bar_{r.label}"] = float(val)
        rec[f"bar_{r.label}_whisker"] = f"{min(w0, w1):.5f}..{max(w0, w1):.5f}"
    ax.axvline(0, color=S.INK, lw=S.LW_TICK, zorder=4)
    ax.set_ylim(yy[-1] + 0.6, -0.6)
    ax.set_yticks([])
    for y_, r in zip(yy, rows.itertuples()):
        S.text_mm(fig, x0 + C_LAB_W, y + (y_ + 0.6) * BAR_PITCH + 0.8, r.label, ha="right", fontsize=PT_TICK)
        printed["bars"].append(r.label)
    ax.set_xlim(0, BAR_SPAN); ticks = [0, 0.2, 0.4]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    clean_axis(ax)
    ax.set_xlabel("Contribution (s·C)", fontsize=PT_LAB, labelpad=1.0)
    printed["bars"] += [f"{t:g}" for t in ticks] + ["Contribution (s·C)"]
    rec["bars"] = rows[["label", "n_edges", "sum_C_foldmean", "sum_C_min", "sum_C_max",
                        "share_of_delta_q"]].round(5).to_dict(orient="records")
    bb = ax.get_tightbbox(fig.canvas.get_renderer())
    return S.size_mm(fig)[1] - bb.y0 / fig.dpi * 25.4             # bottom of the x label (mm from the top)


def c_brain(fig, xy, x, y, rows, v, vmax_all, cscale, nets, lr=False):
    w = C_BRAIN_W
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy())]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=POS if r.delta_fc_pooled > 0 else NEG,
                lw=c_edge_lw(r.C_pooled, cscale), alpha=0.9, solid_capstyle="round", zorder=4, clip_on=False)
    active = np.zeros(100, bool)
    active[rows.i.to_numpy(int)] = True
    active[rows.j.to_numpy(int)] = True
    area = c_node_area(np.abs(v), vmax_all)
    idle = np.nonzero(~active)[0]
    ax.scatter(xy[idle, 0], xy[idle, 1], s=area[idle] * 0.45, c=G.NODE_IDLE, edgecolors="none", alpha=0.55,
               zorder=5, clip_on=False)
    act = np.nonzero(active)[0]
    act = act[np.argsort(np.abs(v[act]))]
    paint = [node_paint("A" if v[k] > 0 else "B") for k in act]
    ax.scatter(xy[act, 0], xy[act, 1], s=area[act], c=[p_[0] for p_ in paint],
               edgecolors=[FC.NET_COLOUR[nets[k]] for k in act], linewidths=NODE_EW, zorder=6, clip_on=False)
    if lr:
        S.text_mm(fig, x + 1.0, y + 3.0, "L", fontsize=PT_TICK)
        S.text_mm(fig, x + w - 1.0, y + 3.0, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(active.sum()), n_lower=int((rows.delta_fc_pooled < 0).sum()),
                       n_higher=int((rows.delta_fc_pooled > 0).sum()),
                       node_outline_networks={str(nets[k]): int((nets[act] == nets[k]).sum()) for k in act})


def c_legend(fig, y, vmax_all):
    """The one legend row of C (assembly node fill, |v| node size, edge colour), centred on the page."""
    k = KeyRow(fig)
    for st in ("A", "B"):
        fc_, ec_, _ = node_paint(st)
        k.add("marker", f"Assembly {st}", gap=2.8, w=2.4,
              style=dict(marker="o", ms=3.0, mfc=fc_, mec=S.INK, mew=0.5))
    k.items[-1] = k.items[-1][:2] + (4.6,) + k.items[-1][3:]
    k.add("text", "|v|", gap=1.0)
    for val in (0.05, 0.10, 0.20):
        k.add("size", f"{val:.2f}", gap=2.0 if val < 0.2 else 4.6, area=float(c_node_area(val, vmax_all)))
    k.add("line", "FC higher in ASD", gap=3.2, style=dict(color=POS, lw=1.2))
    k.add("line", "FC lower in ASD", gap=0.0, style=dict(color=NEG, lw=1.2))
    wk = k.width()
    x0 = (W_PAGE - wk) / 2.0
    right, out = k.draw(x0, y)
    return y + 1.8, dict(left=round(x0, 2), right=round(right, 2), width=round(wk, 2), labels=out)


def panel_c(fig, y0, at, T, out_tables, col_x):
    tab = {k: T[k] for k in ("fourcell", "top40_edges", "top40_summary", "hemisphere_block_bars")}
    sm = T["v2_set_membership_nodes"]
    xy = G.project(at.xyz, "dorsal")
    vmax_all = float(np.abs(sm[["v_max", "v_min"]].to_numpy()).max())
    top = tab["top40_edges"]
    nets = at.networks
    for e_ in ("i", "j"):
        assert all(lab.split("_")[2] == nets[k] for k, lab in zip(top[e_], top[f"label_{e_}"])), e_
    cscale = float(top.C_pooled.abs().max())
    fc = tab["fourcell"]
    fc = fc[fc.drawn & (fc.delta_fc_source == POOLED)]
    letter(fig, 1.0, y0, 2)
    rec_all, ends, geo = {}, [], {}
    y1 = y0 + C_TOP_DY
    pc = LOG.setdefault("printed", {}).setdefault("c", {})
    ts = tab["top40_summary"].set_index(["direction", "part"])
    for dn in DIRS:
        x0 = col_x[dn]
        rec = {}
        printed = pc.setdefault(dn, dict(cells=[], bars=[]))
        head = sub("v", dn) + " · " + HEADLINE[dn]
        S.text_mm(fig, x0 + (3.0 if dn == "max" else 0.0), y0 + C_HEAD_DY, head, fontsize=PT_TITLE)
        printed["heading"] = f"v_{dn} · {HEADLINE[dn]}"
        f_ = fc[fc.direction == dn]
        cells = {(r.set_relation, r.delta_fc_sign): float(r.sum_C_foldmean) for r in f_.itertuples()}
        dq = float(f_.delta_q.iloc[0])
        assert abs(sum(cells.values()) - dq) < 1e-12
        s_d = float(np.sign(dq))
        check(f"c_sign_s_{dn}", s_d == {"max": 1.0, "min": -1.0}[dn], s_d=s_d)
        y_t = c_table(fig, x0, y1, cells, dq, rec, s_d, printed)
        y_b = c_bars(fig, x0, y_t + C_BARS_DY, dn, tab["hemisphere_block_bars"], rec, s_d, printed)
        xb = x0 + C_LAB_W + 0.6 + 2 * CELL_W + C_GAP
        v = sm[f"v_{dn}"].to_numpy(float)
        tt = top[top.direction == dn]
        yb_end = None
        for m, part in enumerate(("between", "within")):
            bx = xb + m * (C_BRAIN_W + C_BRAIN_GAP)
            rows = tt[tt.set_relation == part]
            txt = f"{REL_NAME[part]} ({len(rows)})"
            S.text_mm(fig, bx + C_BRAIN_W / 2, y1 + 2.3, txt, ha="center", fontsize=PT_TICK)
            printed[f"brain_{part}"] = txt
            yb_end, info = c_brain(fig, xy, bx, y1 + C_BRAIN_DY, rows, v, vmax_all, cscale, nets, lr=(m == 0))
            assert info["n_edges"] == int(ts.loc[(dn, part), "n_edges"])
            rec[f"brain_{part}_n_edges"] = int(len(rows))
            rec[f"brain_{part}"] = dict(info, share_abs_C=float(ts.loc[(dn, part), "share_abs_C"]),
                                        sum_C=float(ts.loc[(dn, part), "sum_C"]))
        sa = ts.loc[(dn, "all")]
        rec["top_k"] = dict(k=K_SHOW, share_abs_C=float(sa.share_abs_C), share_signed_delta_q=float(sa.share_signed_delta_q))
        right = xb + 2 * C_BRAIN_W + C_BRAIN_GAP
        assert right <= W_PAGE - 0.8, (dn, right)
        geo[dn] = dict(x0=round(x0, 2), table_right=round(x0 + C_LAB_W + 0.6 + 2 * CELL_W, 2), brains_left=round(xb, 2),
                       right=round(right, 2), table_bottom=round(y_t, 2), bars_bottom=round(y_b, 2),
                       brains_bottom=round(yb_end, 2))
        ends.append(max(y_b, yb_end))
        rec_all[dn] = rec
    y_leg = max(ends) + C_LEG_DY
    y_end, leg = c_legend(fig, y_leg, vmax_all)
    LOG.setdefault("printed", {})["c_legend"] = leg["labels"]
    LOG["c"] = dict(values=rec_all, legend_mm=leg, geometry_mm=geo,
                    edge_width_pt=f"{LW_E0} + {LW_E1 - LW_E0} |C| / {cscale:.6f}",
                    node_area_pt2=f"(C_BRAIN_W / {B_DOT_W:g})^2 x (0.5 + 11 |v| / {vmax_all:.5f})",
                    cell_shade=f"white -> column colour at |cell| / {CELL_FULL}; value text white when the fill's CIE "
                               "lightness < 62", bar_span=BAR_SPAN, k=K_SHOW,
                    sign_flip="table and bars drawn as s_d C, s_d = sign(Delta q_d): +1 v_max, -1 v_min (2026-10-29)",
                    removed_v9=["Top-k header", "Sum = |Delta q| line", "source -> target transfer strip",
                                "|C| width key", "cell colour key", "transfer keys"])
    rows_out = []
    for dn, rec in rec_all.items():
        for k_, v_ in rec.items():
            if isinstance(v_, (int, float, str)):
                rows_out.append(dict(direction=dn, item=k_, value=v_))
    out_tables["panel_c_drawn.csv"] = pd.DataFrame(rows_out)
    return y_end


# ====================================================================================== inputs
def read_inputs(cfg):
    f2 = cfg.tables_dir / "patterns"
    cr = cfg.tables_dir / "reproducibility"
    names = ["itahashi_edges_k200", "itahashi_node_maps_k200", "itahashi_node_maps_signed_k200",
             "itahashi_node_maps_signed_summary", "itahashi_node_maps_signed_null_pairs", "v2_set_membership_nodes",
             "cartoon_groups", "average_loading", "direction_vectors_aligned", "fourcell", "top40_edges",
             "top40_summary", "hemisphere_block_bars"]
    paths = {n: f2 / f"{n}.csv" for n in names}
    for n in ("fair_comparison_pairs", "tmap_pairs", "fair_comparison_summary", "tmap_summary"):
        paths[n] = cr / f"{n}.csv"
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Figure 2 inputs missing (run s3 and s5 first): " + "; ".join(missing))
    T = {n: pd.read_csv(p) for n, p in paths.items()}
    T["_paths"] = {n: str(p) for n, p in paths.items()}
    return T


def release_info(cfg):
    meta = pd.read_csv(cfg.metadata_csv)
    rel = meta[cfg.release_column].astype(str)
    labels = list(cfg.release_labels) if cfg.release_labels else sorted(rel.value_counts().index[:2].tolist())
    s = [str(c).split("_")[-1] for c in labels]
    short = dict(zip(labels, s)) if len(set(s)) == len(s) else {c: str(c) for c in labels}
    return labels, {c: int((rel == c).sum()) for c in labels}, short, len(meta)


# ====================================================================================== main
def draw(cfg, out_stem="Figure2", log=print):
    global COHORTS, CNAME, SHORT, N_REL, N_ALL, K_SHOW
    LOG.clear(); CHECKS.clear()
    t0 = time.time()
    set_render_cache(cfg.results_dir / "_cache" / "render")
    labels, n_rel, short, n_all = release_info(cfg)
    COHORTS = tuple(labels)
    CNAME = {c: c.replace("_", " ") for c in labels}
    SHORT, N_REL, N_ALL = short, n_rel, n_all
    T = read_inputs(cfg)
    K_SHOW = int(T["top40_summary"].k.iloc[0])
    out_tables = {}
    at, roi = atlas_project(cfg.roi_order_csv)
    edges = T["itahashi_edges_k200"]
    nodes = T["itahashi_node_maps_k200"]
    pairs = pd.concat([T["fair_comparison_pairs"], T["tmap_pairs"]], ignore_index=True)
    summ = pd.concat([T["fair_comparison_summary"], T["tmap_summary"]], ignore_index=True)
    sm = T["v2_set_membership_nodes"]
    snp = T["itahashi_node_maps_signed_null_pairs"]
    add_p = snp[snp.source == "observed"].rename(columns={"r_net": "value"})[["level", "source", "fit1", "fit2",
                                                                              "perm1", "perm2", "value"]].copy()
    add_p["method"], add_p["object"], add_p["direction"] = "Full FC", SIGNED_OBJ, ""
    pairs = pd.concat([pairs, add_p], ignore_index=True)
    srows = []
    for nul in ("null_label_shuffle_full_protocol", "null_label_shuffle_fixed_setting"):
        x = snp[(snp.level == "cross_folds") & (snp.source == nul)].r_net.to_numpy(float)
        x = x[np.isfinite(x)]
        srows.append(dict(method="Full FC", object=SIGNED_OBJ, direction="", level="cross_folds", null=nul, n_null=len(x),
                          null_median=float(np.median(x)), null_q05=float(np.quantile(x, .05)),
                          null_q95=float(np.quantile(x, .95))))
    summ = pd.concat([summ, pd.DataFrame(srows)], ignore_index=True)
    LOG["a_node_map_row_null"] = srows
    ref_rows = pairs[(pairs.method == "Full FC") & (pairs.object == "full_fc_weight_vector") &
                     (pairs.level == "cross_folds") & (pairs.source == "observed")]
    n_fold = {labels[0]: int(ref_rows.fit1.nunique()), labels[1]: int(ref_rows.fit2.nunique())}
    n_pairs = n_fold[labels[0]] * n_fold[labels[1]]
    K_ITA = int(edges.groupby("cohort").size().iloc[0])
    rows_a = cmp_rows(K_ITA)
    printed_all = LOG.setdefault("printed", {})

    # ---- cartoon first (sets the height of B and the columns of B and C)
    plans, ctab_callouts, sm_c = FC.build_groups(RES, sm, T["cartoon_groups"], T["average_loading"])
    W_CART = W_PAGE - 6.0
    CL_ = FC.make_blocks(plans, W_CART, res=RES)
    LOG["cartoon_gw"], LOG["cartoon_col_gap"] = CL_["gw"], CL_["col_gap"]
    col_x = {"max": 3.0, "min": 3.0 + CL_["gw"] + CL_["col_gap"]}
    log(f"  cartoon plans: {round(time.time() - t0, 1)} s")

    # ---- A: surface maps of the signed node map (fold-mean weights), checks against the s5 tables
    nf = nodes[nodes.weights == "foldmean"]
    net = {c: (nf[nf.cohort == c].sort_values("node").strength_hyper.to_numpy(float)
               - nf[nf.cohort == c].sort_values("node").strength_hypo.to_numpy(float)) for c in COHORTS}
    cmap_n = S.get_cmap("signed")
    lim_n = float(np.ceil(max(np.abs(net[c]).max() for c in COHORTS) * 20) / 20)
    imgs_n = {c: BS.render_rgba(BS.colours_for(net[c], cmap_n, -lim_n, lim_n), renderer="mpl") for c in COHORTS}
    sg = T["itahashi_node_maps_signed_k200"]
    sg_sum = T["itahashi_node_maps_signed_summary"].iloc[0]
    for c in COHORTS:
        g = sg[(sg.cohort == c) & (sg.weights == "foldmean")].sort_values("node")
        assert np.allclose(g.net.to_numpy(float), net[c], atol=1e-15, rtol=0)
        assert np.allclose(g.net_recomputed.to_numpy(float), net[c], atol=1e-12, rtol=0)
    r_net_csv = float(np.corrcoef(net[COHORTS[0]], net[COHORTS[1]])[0, 1])
    assert abs(r_net_csv - sg_sum.r_foldmean) < 1e-6, (r_net_csv, sg_sum.r_foldmean)
    assert abs(lim_n - sg_sum.colour_limit_foldmean) < 1e-12
    LOG["a_node_map_signed"] = dict(quantity="net = strength_hyper - strength_hypo (foldmean)", cmap="signed",
                                    lim=lim_n, max_abs=float(max(np.abs(net[c]).max() for c in COHORTS)),
                                    r_foldmean=r_net_csv, r_whole=float(sg_sum.r_whole),
                                    median_225_pairs=float(sg_sum.median_225_pairs),
                                    null_q95_foldmean_full_protocol=float(sg_sum.null_q95_foldmean_full_protocol),
                                    null_q95_fixed_setting=float(sg_sum.null_q95_fixed_setting),
                                    n_perm=int(sg_sum.n_perm),
                                    values={c: [float(t) for t in net[c]] for c in COHORTS})
    w_v4 = max(surf_width(imgs_n[c], RH_V4) for c in COHORTS)
    RH_A = float(np.floor(RH_V4 * (MAP_W - 0.4) / w_v4 * 10) / 10)
    assert max(surf_width(imgs_n[c], RH_A) for c in COHORTS) <= MAP_W - 0.4 + 1e-9
    MX = {COHORTS[0]: MAP_X0, COHORTS[1]: MAP_X0 + MAP_W + MAP_GAP}
    GW_A = MAP_W + GLASS_PAD
    GH_A = GW_A * G.view_aspect("dorsal")

    # ---- B: per-release maps (row height from the width available in a column)
    dv = T["direction_vectors_aligned"]
    vr_all = {dn: {c: dv[f"v_{dn}_{c}_whole"].to_numpy(float) for c in COHORTS} for dn in DIRS}
    lim_b = {dn: float(np.ceil(max(np.abs(vr_all[dn][c]).max() for c in COHORTS) * 20) / 20) for dn in DIRS}
    cmap_v = S.get_cmap("signed")
    imgs_b = {dn: {c: BS.render_rgba(BS.colours_for(vr_all[dn][c], cmap_v, -lim_b[dn], lim_b[dn]), renderer="mpl")
                   for c in COHORTS} for dn in DIRS}
    avail = CL_["gw"] - B_MAP_X - B_CB_ROOM - B_MAP_GAP
    w_b4 = max(surf_width(imgs_b[dn][c], RH_V4) for dn in DIRS for c in COHORTS)
    RH_B = float(min(RH_A, np.floor(RH_V4 * (avail / 2.0) / w_b4 * 10) / 10))

    # ---- vertical layout (mm from the top), fixed before the canvas exists
    L = {}
    L["a_glass_end"] = A_GLASS + GH_A
    L["a_key"] = L["a_glass_end"] + 2.3
    L["a_maps_hdr"] = L["a_key"] + 4.5
    L["a_maps"] = L["a_maps_hdr"] + 0.9
    L["a_maps_end"] = L["a_maps"] + 2 * RH_A + 0.6
    L["a_r_line"] = L["a_maps_end"] + 1.4
    L["a_r_text"] = L["a_r_line"] + 3.2
    y_cmp0 = A_HDR + 1.3
    L["cmp_end"] = y_cmp0 + comparison_height(rows_a)
    L["cmp_key"] = L["cmp_end"] + 9.3
    L["a_bottom"] = max(L["a_r_text"] + 0.8, L["cmp_key"] + 3.4 + 1.6)
    L["b"] = L["a_bottom"] + 2.4
    bh2 = B_DOT_W * G.view_aspect("dorsal")
    L["b_dots"] = L["b"] + B_DOTS_DY
    L["b_maps"] = L["b_dots"] + B_MAP_DY
    L["b_r_text"] = L["b_maps"] + 2 * RH_B + 0.6 + B_R_DY
    L["b_key"] = max(L["b_dots"] + bh2, L["b_r_text"] + 0.8) + B_KEY_DY
    L["cart"] = L["b_key"] + B_CART_DY
    L["b_bottom"] = L["cart"] + CL_["h"]
    L["c"] = L["b_bottom"] + 3.0
    # C height: measured on a scratch figure (bars' tick labels and x label decide the bottom)
    H_PAGE = float(np.ceil(L["c"] + c_height_estimate() + 1.0))
    fig = S.new_figure(W_PAGE, H_PAGE)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.default": "it"})
    RG.math_rc()

    # ================================================================ A, left: edges per release, node maps
    letter(fig, 1.0, 1.0, 0)
    sel = {c: edges[edges.cohort == c].sort_values("rank") for c in COHORTS}
    w_scale = max(float(sel[c].w_mean.abs().max()) for c in COHORTS)
    for c in COHORTS:
        e = sel[c]
        gx = MX[c] + MAP_W / 2 - GW_A / 2
        hdr = f"{CNAME[c]} (n = {N_REL[c]:,})"
        S.text_mm(fig, gx + GW_A / 2, A_HDR, hdr, ha="center", fontsize=PT_LAB)
        printed_all.setdefault("a_headers", []).append(hdr)
        h, info = glass_edges(fig, at, gx, A_GLASS, GW_A, e.w_mean.to_numpy(float), e[["i", "j"]].to_numpy(int), w_scale)
        LOG[f"a_glass_{c}"] = dict(info, x_mm=round(gx, 2), width_mm=round(GW_A, 2))
    ka = KeyRow(fig)
    ka.add("line", A_KEY[0], gap=4.0, style=dict(color=POS, lw=1.2))
    ka.add("line", A_KEY[1], gap=0.0, style=dict(color=NEG, lw=1.2))
    xk = (MX[COHORTS[0]] + MX[COHORTS[1]] + MAP_W) / 2 - ka.width() / 2
    ka_right, ka_out = ka.draw(xk, L["a_key"])
    LOG["a_key"] = dict(labels=ka_out, left_mm=round(xk, 2), right_mm=round(ka_right, 2))
    printed_all["a_key"] = ka_out
    # node-map icon beside the surface maps (no text; the legend explains it)
    node_schematic(fig, A_X0, L["a_maps"] + (2 * RH_A + 0.6 - ICON_H) / 2, ICON_W, ICON_H)
    assert A_X0 + ICON_W <= MX[COHORTS[0]] + (MAP_W - surf_width(imgs_n[COHORTS[0]], RH_A)) / 2 + 0.2
    x_rule = []
    for c in COHORTS:
        wv = surf_width(imgs_n[c], RH_A)
        x_map = MX[c] + (MAP_W - wv) / 2
        S.text_mm(fig, MX[c] + MAP_W / 2, L["a_maps_hdr"], CNAME[c], ha="center", fontsize=PT_TICK)
        printed_all.setdefault("a_map_titles", []).append(CNAME[c])
        surf_2x2(fig, imgs_n[c], x_map, L["a_maps"], RH_A)
        x_rule.append((x_map, x_map + wv))
    xcb = MX[COHORTS[1]] + MAP_W + 0.6
    tl_n, cb_right = colourbar(fig, xcb, L["a_maps"] + 0.6, 2 * RH_A - 0.6, cmap_n, lim_n, r"$\tilde{s}$")
    LOG["a_node_map_signed"]["ticklabels"] = tl_n
    LOG["a_node_map_signed"]["colourbar_right_mm"] = round(cb_right, 2)
    printed_all["a_colourbar_ticks"] = tl_n
    r_fm = r_net_csv
    x_l, x_r = x_rule[0][0] + 2.0, x_rule[1][1] - 2.0
    fig_line(fig, [x_l, x_r], [L["a_r_line"]] * 2, color=S.INK, lw=S.LW_AUX)
    r_line = f"r = {r_fm:.2f}"
    S.text_mm(fig, (x_l + x_r) / 2, L["a_r_text"], r_line, ha="center", fontsize=PT_LAB)
    LOG["a_node_map_signed"]["r_line"] = r_line
    printed_all["a_r_line"] = r_line
    LOG["a_surface_row_height_mm"] = RH_A

    # ================================================================ A, right: comparison
    lab_w = max([tw(fig, r[1]) for r in rows_a] + [tw(fig, r[0], weight="bold") for r in rows_a])
    x_left = CMP_LAB - lab_w
    assert x_left > cb_right + 2.0, (x_left, cb_right)
    a_title = f"Between releases ({CNAME[COHORTS[0]]} × {CNAME[COHORTS[1]]})"
    S.text_mm(fig, x_left, A_HDR, a_title, fontsize=PT_TITLE)
    printed_all["a_title"] = a_title
    y_cmp_end, cmp_tab = comparison_panel(fig, y_cmp0, rows_a, pairs, summ, n_pairs)
    assert abs(y_cmp_end - L["cmp_end"]) < 1e-9
    ky, k_right, k_out = comparison_key(fig, x_left, L["cmp_key"], n_pairs)
    assert k_right <= W_PAGE - 0.5, k_right
    assert ky <= L["a_bottom"] + 1e-9, (ky, L["a_bottom"])
    printed_all["a_comparison_key"] = k_out
    out_tables["panel_a_comparison_drawn.csv"] = cmp_tab
    LOG["a_node_map_row"] = cmp_tab[cmp_tab.object == SIGNED_OBJ].iloc[0].to_dict()
    LOG["a_n_pairs"] = n_pairs
    LOG["a_comparison_mm"] = dict(labels_left=round(x_left, 2), axis=[CMP_X0, round(CMP_W, 2)], key_right=round(k_right, 2))

    # ================================================================ B
    letter(fig, 1.0, L["b"], 1)
    vmax_all = float(np.abs(sm[["v_max", "v_min"]].to_numpy()).max())
    xy = G.project(at.xyz, "dorsal")
    assert np.array_equal(dv.node.to_numpy(int), np.arange(1, 101))
    assert np.array_equal(dv.label.to_numpy(str), roi.roi.to_numpy(str))
    assert np.array_equal(dv.label.to_numpy(str), sm.label.to_numpy(str))
    LOG["b_titles"] = {}
    LOG["b_release_maps"] = {"source": T["_paths"]["direction_vectors_aligned"], "renderer": "mpl",
                             "row_height_mm": RH_B, "cmap": "signed"}
    W_HALF = CL_["gw"]
    for dn, ttl in B_SETS.items():
        x0 = col_x[dn]
        x = x0 + 1.0
        S.text_mm(fig, x0 + (3.0 if dn == "max" else 0.0), L["b"] + B_TITLE_DY, sub("v", dn) + ": " + ttl,
                  fontsize=PT_TITLE)
        LOG["b_titles"][dn] = f"v_{dn}: {ttl}"
        ax = S.ax_mm(fig, x, L["b_dots"], B_DOT_W, bh2)
        G.draw_outline(ax, "dorsal", scale=B_DOT_W / 40.0)
        v = sm[f"v_{dn}"].to_numpy(float)
        assert np.allclose(v, dv[f"v_{dn}_{POOLED}_fold_average"].to_numpy(float), atol=1e-12)
        cols = np.where(v > 0, POS, NEG)
        area = b_dot_area(np.abs(v), vmax_all)
        order = np.argsort(np.abs(v))
        ax.scatter(xy[order, 0], xy[order, 1], s=area[order], c=list(cols[order]), edgecolors="white",
                   linewidths=0.25, zorder=6, clip_on=False)
        G.frame_view(ax, "dorsal", (B_DOT_W, bh2))
        vr = vr_all[dn]
        lim = lim_b[dn]
        mx = x0 + B_MAP_X
        my = L["b_maps"]
        rec = dict(lim=lim, ticks=[-lim, 0.0, lim])
        for c in COHORTS:
            wv = surf_width(imgs_b[dn][c], RH_B)
            ttl_c = f"{CNAME[c]} (n = {N_REL[c]:,})"
            S.text_mm(fig, mx + wv / 2, my - 0.8, ttl_c, ha="center", fontsize=PT_TICK)
            x_end, y_end = surf_2x2(fig, imgs_b[dn][c], mx, my, RH_B)
            rec[c] = dict(column=f"v_{dn}_{c}_whole", title=ttl_c, x_mm=round(mx, 2), width_mm=round(wv, 2),
                          norm=float(np.linalg.norm(vr[c])), max_abs=float(np.abs(vr[c]).max()),
                          values=[float(t) for t in vr[c]])
            printed_all.setdefault("b_map_titles", {}).setdefault(dn, []).append(ttl_c)
            mx = mx + wv + B_MAP_GAP
        xcb = mx - B_MAP_GAP + 0.8
        tl, cb_right = colourbar(fig, xcb, my + 0.6, 2 * RH_B - 0.6, cmap_v, lim, r"$v$")
        assert cb_right <= x0 + W_HALF + 0.5, (dn, cb_right, x0 + W_HALF)
        r_rel = float(np.corrcoef(vr[COHORTS[0]], vr[COHORTS[1]])[0, 1])
        dia = pairs[(pairs.object == "v") & (pairs.direction == dn) & (pairs.level == "cross_whole") &
                    (pairs.source == "observed")]
        assert len(dia) == 1
        check(f"b_r_{dn}_equals_whole_diamond", abs(abs(float(dia.value.iloc[0])) - r_rel) < 1e-3,
              r=r_rel, diamond=float(dia.value.iloc[0]))
        check(f"b_r_{dn}_positive", r_rel > 0, r=r_rel)
        r_str = f"{pair_text(COHORTS[0], COHORTS[1])}: r = {r_rel:.2f}"
        x_mid = (x0 + B_MAP_X + (mx - B_MAP_GAP)) / 2
        S.text_mm(fig, x_mid, L["b_r_text"], r_str, ha="center", fontsize=PT_LAB)
        printed_all.setdefault("b_r", {})[dn] = r_str
        printed_all.setdefault("b_colourbar_ticks", {})[dn] = tl
        rec.update(r_release=r_rel, r_release_diamond=float(dia.value.iloc[0]), r_string=r_str,
                   r_text_y_mm=round(L["b_r_text"], 2))
        rec.update(ticklabels=tl, colorbar_x_mm=round(xcb, 2), colorbar_right_mm=round(cb_right, 2),
                   maps_bottom_mm=round(y_end, 2))
        LOG["b_release_maps"][dn] = rec
    # key row of B: assemblies (dot of the dot maps + tint of the cartoon blocks), |v|, Yeo-7 networks
    kb = KeyRow(fig)
    for st in ("A", "B"):
        kb.add("pair", f"Assembly {st}", gap=3.0 if st == "A" else 5.0, tint=FC.background(st),
               style=dict(marker="o", ms=2.6, mfc=FC.SET_COLOUR[st], mec="white", mew=0.25))
    kb.add("text", "|v|", gap=1.0)
    for val in (0.05, 0.10, 0.20):
        kb.add("size", f"{val:.2f}", gap=2.0 if val < 0.2 else 5.0, w=2.2, area=float(b_dot_area(val, vmax_all)))
    kb.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FC.NET_LABEL.items():
        kb.add("rect", ab, gap=2.2 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FC.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    kb_w = kb.width()
    assert kb_w <= W_PAGE - 4.0, kb_w
    kb_x = col_x["max"] + 1.0
    kb_right, kb_out = kb.draw(kb_x, L["b_key"])
    LOG["b_key_mm"] = dict(y=round(L["b_key"], 2), left=round(kb_x, 2), right=round(kb_right, 2), labels=kb_out)
    printed_all["b_key"] = kb_out
    drawn_b = dv[["node", "label"]].copy()
    for dn in DIRS:
        drawn_b[f"v_{dn}_pooled_dotmap"] = sm[f"v_{dn}"].to_numpy(float)
        for c in COHORTS:
            drawn_b[f"v_{dn}_{c}_whole_drawn"] = LOG["b_release_maps"][dn][c]["values"]
        drawn_b[f"lim_{dn}"] = LOG["b_release_maps"][dn]["lim"]
    out_tables["panel_b_release_maps_drawn.csv"] = drawn_b
    b_bottom, cart_log = FC.draw_blocks(fig, 3.0, L["cart"], CL_, plans)
    assert abs(b_bottom - L["b_bottom"]) < 1e-6, (b_bottom, L["b_bottom"])
    LOG["cartoon"] = cart_log
    callouts = FC.final_table(ctab_callouts, plans)
    out_tables["cartoon_callouts.csv"] = callouts
    out_tables["cartoon_parcels_drawn.csv"] = FC.drawn_table(plans, sm_c)
    printed_all["cartoon_callouts"] = callouts.callout_text.astype(str).tolist()
    printed_all["cartoon_titles"] = [FC.group_title(dn, st) for (dn, st), _ in plans]

    # ================================================================ C
    c_end = panel_c(fig, L["c"], at, T, out_tables, col_x)
    L["c_bottom"] = c_end
    LOG["layout_mm"] = {k: round(v, 2) for k, v in L.items()}
    need = float(np.ceil(c_end + 1.0))
    LOG["page_mm"] = [W_PAGE, H_PAGE]
    LOG["page_height_needed_mm"] = need
    check("page_height_estimate_covers_content", need <= H_PAGE, need=need, H_PAGE=H_PAGE)
    check("page_width_eq_178", abs(W_PAGE - 178.0) < 1e-9, W_PAGE=W_PAGE)
    check("page_height_le_225", H_PAGE <= H_MAX, H_PAGE=H_PAGE)
    lay = S.layout_check(fig)
    lay["below_pnas_floor_6pt"] = sorted({t.get_text().strip()[:40] for t in fig.findobj(matplotlib.text.Text)
                                          if t.get_visible() and t.get_text().strip() and t.get_fontsize() < PT_MIN - 1e-6})
    check("min_font_ge_6pt", lay["min_font_pt"] is not None and lay["min_font_pt"] >= PT_MIN - 1e-9,
          min_font_pt=lay["min_font_pt"])
    LOG["layout"] = lay
    LOG["fonts_pt"] = dict(tick_dense=PT_TICK, labels_keys_values=PT_LAB, titles=PT_TITLE, letters=PT_LETTER,
                           floor=PT_MIN, min_used=lay["min_font_pt"], subscript_factor=_mt.SHRINK_FACTOR)
    out_base = cfg.figures_dir / out_stem
    paths = S.save(fig, out_base)
    plt.close(fig)
    LOG["seconds"] = round(time.time() - t0, 1)
    LOG["version"] = VERSION
    LOG["node_style_c"] = NODE_STYLE
    LOG["releases"] = dict(labels=list(COHORTS), names=CNAME, short=SHORT, n=N_REL, n_all=N_ALL)
    LOG["checks"] = CHECKS
    LOG["outputs"] = [str(p) for p in paths]
    LOG["inputs"] = T["_paths"]
    return dict(log=LOG, tables=out_tables, paths=paths, layout=lay, T=T)


def c_height_estimate():
    """Height of C (mm, from its top to the legend's bottom) as laid out by panel_c: the bars column decides it."""
    n_blocks = 3
    table = C_TOP_DY + 5.6 + 2 * CELL_H
    bars = table + C_BARS_DY + (3.6 + n_blocks - 1 + 1.2) * BAR_PITCH + 5.7      # + tick labels and the x label
    brains = C_TOP_DY + C_BRAIN_DY + C_BRAIN_W * G.view_aspect("dorsal")
    return max(bars, brains) + C_LEG_DY + 1.8


# ====================================================================================== SI table (A comparison values)
SI_GROUP = {"FC t-test": TT_GROUP, "Full FC": "Full FC", "PCFC-L2": "PCFC"}
NULL_NAME = {
    "null_label_shuffle_within_site": "label shuffle within site (t maps of the full-protocol permutation fits)",
    "null_label_shuffle_full_protocol": "label shuffle within site, full protocol (settings re-selected)",
    "null_label_shuffle_fixed_setting": "label shuffle within site, fixed setting (each fit's selected setting kept)",
    "null_random_edge_sets": "random edge sets of the same size (exact hypergeometric)",
    "null_random_isotropic": "random isotropic directions (1,000 draws)",
}


def plain_label(s):
    """Row label of the figure as plain text (mathtext removed)."""
    return (s.replace(r"$\tilde{s}$", "s~").replace(r"$v_{\rm max}$", "v_max").replace(r"$v_{\rm min}$", "v_min")
            .replace(r"$a_{\rm max}$", "a_max").replace(r"$a_{\rm min}$", "a_min").replace("$G$", "G"))


def si_table_a(cmp_tab):
    """SI table of the Figure 2A comparison (replaces the v8 'median (IQR)' column): one row per comparison row with
    the values the figure draws (cross = median and IQR over the CV-fit pairs, diamond = whole-release fits, grey bands
    = null 5-95 % with the median tick).  Returns (csv DataFrame, markdown text)."""
    t = cmp_tab.copy()
    for c in ("lower_null", "lower_null_q05", "lower_null_median", "lower_null_q95"):
        if c not in t.columns:
            t[c] = np.nan
    out = pd.DataFrame(dict(
        group=[SI_GROUP[m] for m in t.method], quantity=[plain_label(s) for s in t.row], figure_row_label=t.row,
        method=t.method, object=t.object, pattern=t.direction.fillna(""), n_pairs=t.n_pairs.astype(int),
        median=t["median"], q25=t.q25, q75=t.q75, whole_release=t.whole,
        label_shuffle_null=t.upper_null, label_shuffle_null_description=[NULL_NAME[n] for n in t.upper_null],
        label_shuffle_q05=t.upper_null_q05, label_shuffle_median=t.upper_null_median, label_shuffle_q95=t.upper_null_q95,
        random_null=t.lower_null.fillna(""),
        random_null_description=[NULL_NAME.get(n, "") if isinstance(n, str) else "" for n in t.lower_null],
        random_q05=t.lower_null_q05, random_median=t.lower_null_median, random_q95=t.lower_null_q95))

    def f3(x):
        return "" if not np.isfinite(x) else f"{x:.3f}".replace("-", "−")
    n = int(out.n_pairs.iloc[0])
    md = ["# Table S (Figure 2A): similarity of an ABIDE I fit and an ABIDE II fit",
          "",
          f"Values drawn in Fig. 2A (right). Median and interquartile range (Q25-Q75) over the {n} pairs of "
          "cross-validation fits (one fit from each release; the cross in the figure); whole-release value = the two "
          "fits to the whole releases (diamond); null ranges = 5th and 95th percentiles and median of the label-shuffle "
          "null (upper grey band) and of the random null (lower grey band, where drawn). |r| for the regional weights v "
          "and the Haufe maps a; r otherwise; Jaccard index for the top edges. Generated by scripts/p2_figure2.py from "
          "tables/fig2/panel_a_comparison_drawn.csv.",
          "",
          "| Group | Quantity | n pairs | Median | Q25 | Q75 | Whole releases | Label-shuffle null | Shuffle Q05 "
          "| Shuffle median | Shuffle Q95 | Random null | Random Q05 | Random median | Random Q95 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    short_null = {"null_label_shuffle_within_site": "within site (t maps)",
                  "null_label_shuffle_full_protocol": "full protocol",
                  "null_label_shuffle_fixed_setting": "fixed setting",
                  "null_random_edge_sets": "random edge sets", "null_random_isotropic": "isotropic directions"}
    for r in out.itertuples():
        q = r.quantity.replace("|", "\\|").replace("s~", "s̃")
        md.append(f"| {r.group} | {q} | {r.n_pairs} | {f3(r.median)} | {f3(r.q25)} | {f3(r.q75)} | "
                  f"{f3(r.whole_release)} | {short_null[r.label_shuffle_null]} | {f3(r.label_shuffle_q05)} | "
                  f"{f3(r.label_shuffle_median)} | {f3(r.label_shuffle_q95)} | "
                  f"{short_null.get(r.random_null, '-') if r.random_null else '-'} | {f3(r.random_q05)} | "
                  f"{f3(r.random_median)} | {f3(r.random_q95)} |")
    md += ["", "Null families: " + "; ".join(f"{short_null[k]} = {v}" for k, v in NULL_NAME.items()) + ".", ""]
    return out, "\n".join(md)


# ====================================================================================== legend (v9)
LEGEND_TEMPLATE = (
    "# Figure 2 legend (v9, generated by scripts/p2_figure2.py; numbers from this run)\n\n"
    "**Fig. 2. From edges to patterns.** (A) Reproducibility across releases. Left, the {k_ita} edges with the largest "
    "|mean weight| of the full-FC model ({n_fold} cross-validation fits; red, positive; blue, negative), selected "
    "separately in {nI} (n = {n_I}) and {nII} (n = {n_II}) as adapted from Itahashi et al.; below, the node map s̃, "
    "each region's summed signed weight over its selected edges (icon), r = {r_fm} between releases. Right, "
    "similarity of an {nI} fit and an {nII} fit for the FC group difference "
    "(t-test), the full-FC model and the PCFC model (regional weights v_max and v_min, Haufe maps a_max and a_min, "
    "edge-weight matrix G). Dots, the {n_pairs} pairs of cross-validation fits; cross, median and interquartile range; "
    "diamond, whole-release fits; grey bands, 5–95% of the label-shuffle (upper) and random (lower) nulls, tick at the "
    "median (values in SI Appendix, Table S{si_table}). (B) The two patterns. Dots, average regional weights v over "
    "the {n_fits} cross-validation models of the pooled sample (n = {n_all}; area scales with |v_i|; assembly A, "
    "v_i > 0; assembly B, v_i < 0); surfaces, the pattern fitted to each release alone (r = {r_b_max} for v_max, "
    "{r_b_min} for v_min). Cartoons, the six regions of each assembly with the largest share of v², in Yeo-7 network "
    "colors. (C) Contributions of connections to the PCFC difference: Δq = Σ_{{i<j}} C_ij, C_ij = 2v_iv_jΔFC_ij for "
    "unit-norm v, averaged over the {n_fits} models (ΔFC, covariate-adjusted autism − TD difference). Table, sums of "
    "s·C (s = sign of Δq) over connections within and between assemblies with FC higher or lower in autism (summing "
    "to |Δq|); bars, sums by hemisphere pair and for the three largest network blocks (whiskers, range over models); "
    "brains, the {k_top} connections with the largest |C| (width ∝ |C|; node outline, Yeo-7 network).\n")


def legend(res, cfg, si_table="X"):
    """The v9 legend with every number taken from this run; returns (text, substitutions)."""
    lg = res["log"]
    a, b = COHORTS
    n_fits = int(T_N_FITS(res))
    sub_ = dict(nI=CNAME[a], nII=CNAME[b], n_I=f"{N_REL[a]:,}", n_II=f"{N_REL[b]:,}",
                k_ita=str(int(res["T"]["itahashi_edges_k200"].groupby("cohort").size().iloc[0])),
                r_fm=f"{lg['a_node_map_signed']['r_foldmean']:.2f}", n_fold=str(n_fits), n_pairs=str(lg["a_n_pairs"]),
                n_fits=str(n_fits), n_all=f"{N_ALL:,}", r_b_max=f"{lg['b_release_maps']['max']['r_release']:.2f}",
                r_b_min=f"{lg['b_release_maps']['min']['r_release']:.2f}", k_top=str(K_SHOW), si_table=si_table)
    text = LEGEND_TEMPLATE.format(**sub_)
    published = {"nI": "ABIDE I", "nII": "ABIDE II", "n_I": "754", "n_II": "638", "k_ita": "200", "r_fm": "0.18",
                 "n_fold": "15", "n_pairs": "225", "n_fits": "15", "n_all": "1,392", "r_b_max": "0.71", "r_b_min": "0.31",
                 "k_top": "40", "si_table": "X"}
    rule = {"nI": "display name of release 1", "nII": "display name of release 2", "n_I": "participants in release 1",
            "n_II": "participants in release 2", "k_ita": "edges selected per release (panel A)",
            "r_fm": "r of the fold-mean signed node maps (the r printed under the maps)",
            "n_fold": "CV fits averaged per release", "n_pairs": "pairs of CV fits per comparison row",
            "n_fits": "pooled CV fits", "n_all": "all participants", "r_b_max": "r of the per-release v_max maps",
            "r_b_min": "r of the per-release v_min maps", "k_top": "connections shown in C",
            "si_table": "SI table number (placeholder until the SI is numbered)"}
    rows = [dict(placeholder=k, rule=rule[k], published=published[k], this_run=v, changed=(v != published[k]))
            for k, v in sub_.items()]
    words = len(text.split("\n", 2)[2].split())
    lines = ["", f"(legend: {words} words)", "",
             "## Substitutions (number or name in the v9 legend -> this run)", "",
             "| placeholder | rule | v9 (abide1392) | this run |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['placeholder']} | {r['rule']} | {r['published']} | {r['this_run']} |")
    return text + "\n".join(lines) + "\n", rows


def T_N_FITS(res):
    """Number of pooled CV fits (= the n_models column of deltaq_summary written by s5)."""
    p = Path(res["T"]["_paths"]["fourcell"]).with_name("deltaq_summary.csv")
    return int(pd.read_csv(p).n_models.iloc[0])
