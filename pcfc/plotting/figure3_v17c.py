"""Figure 3, v17c (2026-11-18): v17b combined with the v16b panel A and panel D, after the author's feedback.

Story, top to bottom:
  A  Two assemblies per pattern: the v16b assembly cartoons, drawn by the v16b code path (cartoon.build_groups: the
     six representative regions of each assembly filled in their Yeo-7 colour on the glass brain, three views per box
     - L lateral, dorsal, R lateral; pale pink box for assembly A, pale blue for B; bordered v16b titles), without
     region labels, leader lines and anchor dots; the brains are larger (BRAIN_H).  Left of each pattern's column the
     v17b sorted weight bar (v_i > 0 red at the top, v_i < 0 blue at the bottom) with two horizontal arrows of equal
     length, "v_i > 0" into box A and "v_i < 0" into box B, each at the vertical centre of its box.  v16b legend row
     without the dot glyphs (assembly tints, Yeo-7 keys) and q = Q_A + Q_B - 2K_AB.
     Tint variant (full figure TINTA_STEM, the author's main version, and panel A alone TINT_STEM): every region of
     the assembly (v_i > 0 in box A, v_i < 0 in box B) in a uniform light tint of the box colour, under the Yeo-7
     representative regions.
  B  Assembly-level differences: as v17b, but each pattern has its own x range (v_min -0.5 to +0.3).
  C  Pattern as a signed mask, one row per pattern: Delta FC (.) mask W = v v^T -> constrained Delta FC -> the v16b
     connection-level bars.  W and the constrained Delta FC matrix use v_i v_j averaged over the 15 fits
     (mean_C_edges.csv, the quantity of the panel-D selection); constrained Delta FC (header renamed from "Masked
     Delta FC" at the author's request) is drawn as 2|W_ij| Delta FC_ij (hue = sign of Delta FC,
     depth ~ |C_ij|, C_ij = 2 W_ij Delta FC_ij), one symmetric limit for both rows (99th percentile of the pooled
     |C_ij|, rounded up to two significant digits); the 40 largest |C_ij| are marked (upper triangle) and are checked
     to be the 40 connections of D.  Bars: unchanged v16b / v17b values (each fit's own assemblies, mean over the 15
     fits, whiskers = range).
  D  Connections selected by the mask, v16b layout: per pattern a circular layout (assembly A top half, B bottom half,
     L hemisphere left, R right; four equal quadrants with equal small gaps; Yeo-7 network arcs; red / blue outer
     arcs; thin hemisphere divider) and dorsal glass brains (between / within assemblies); edges orange / purple by the
     sign of Delta FC, width ~ |C_ij| (v16b scale); nodes red (A) / blue (B), size ~ |v_i| (v16b size key).
Colours: assembly A #B24745, assembly B #4E79A7 (assemblies only); Delta FC sign: orange #E66101 = FC higher in ASD,
purple #5E3C99 = FC lower in ASD (matrices: ColorBrewer PuOr-5); Yeo-7 house colours for networks only.

Data: figure3_v17_drafts.collect (which runs the figure3_v16b data checks) plus the v16b input tables, read-only;
group-level tables only, no participant-level file.  Read-only use of figure3_v17b, figure3_v17_drafts, figure3_v16b,
cartoon and figure2; draw() writes only the files it is asked for.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Wedge  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from pcfc.plotting import figure3_v17b as V17B  # noqa: E402  strip, arrow, panel-B data, matrix helpers
from pcfc.plotting import figure3_v17_drafts as V17  # noqa: E402  collect, helpers
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402
from pcfc.plotting import pnas_style as P  # noqa: E402

V16, F2, FCART, RG = V17.V16, V17.F2, V17.FCART, V17.RG
it, rm, vdir, fmt_s, tw, check = V17.it, V17.rm, V17.vdir, V17.fmt_s, V17.tw, V17.check

VERSION = "v17c (2026-11-18): v17b + v16b panel A cartoons and panel D layout; Delta FC orange / purple (PuOr)"
W_PAGE = P.PAGE_W_MM                # 178 mm
H_LIMIT = 215.0                     # asked for this figure (v17b: 204 mm; PNAS maximum 225 mm)
PT_TICK, PT_LAB, PT_TITLE, PT_LETTER = P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_LETTER
PT_REG_MIN = 6.5                    # smallest regular text
PT_MATH = V17.PT_MATH               # 7 pt: text carrying sub- / superscripts (scripts print at 0.92 x 7 = 6.44 pt)
SCRIPT_SHRINK = V17.SCRIPT_SHRINK   # 0.92 (house rule)
DPI = 600
INK = S.INK
DIRS = ("max", "min")
X_L = 1.0                           # panel letters
HEAD = V17.HEAD                     # title baseline below the letter top (+ 0.2)
GAP = 2.2                           # content of one panel -> next panel letter

COL = {"A": "#B24745", "B": "#4E79A7"}                 # assemblies only (= sign of v, paper-wide)
FC_HI, FC_LO = "#E66101", "#5E3C99"                   # sign of Delta FC only: higher / lower in ASD
PUOR5 = ["#5E3C99", "#B2ABD2", "#F7F7F7", "#FDB863", "#E66101"]   # ColorBrewer PuOr-5, negative (lower) = purple
PUOR = LinearSegmentedColormap.from_list("PuOr5_v17c", PUOR5)
GREY_W = V17B.GREY_W                                  # mask between blocks: white -> this grey (v17b)
W_GAMMA, W_FLOOR = V17.W_GAMMA, V17.W_FLOOR           # mask colour depth as in v17b: floor + (1 - floor) (|W| / max)^0.5
assert (COL["A"], COL["B"]) == (S.SIGN_POS, S.SIGN_NEG) == (FCART.SET_COLOUR["A"], FCART.SET_COLOUR["B"])
assert (V17B.COL["A"], V17B.COL["B"]) == (COL["A"], COL["B"])

# ---- A (mm)
A_HALF = 88.0                       # one pattern column
A_STRIP_X, A_STRIP_W = 0.6, 5.0     # sorted weight bar, from the column's left edge
A_ARROW_X0 = 0.5                    # strip right edge -> arrow start
A_BOX_X = 15.4                      # column left edge -> box (pale background) left edge
A_COL_GAP = 1.0                     # box right edge -> next column
BRAIN_H = 17.0                      # glass views (v16b: 16.5)
VIEW_GAP = 1.2                      # between the three views (v16b)
TITLE_GAP = 0.6                     # title line -> brain row (v16b: 1.0, with label lanes)
BOX_PAD = FCART.BG_PAD              # (0.9, 0.7): pale background round a block (v16b)
ROW_GAP_A = 1.6                     # box A -> box B (v16b)
A_KEY_DY = 6.2                      # legend row: glyph centre line below the letter top
A_BOX_DY = 8.2                      # first box top below the letter top
TINT_STEM = "Figure3_v17c_panelA_tint"
TINTA_STEM = "Figure3_v17c_tintA"   # full figure with the panel-A tint
TINT_AMOUNT, TINT_ALPHA = 0.62, 0.75    # tint variant: box colour mixed 62 % toward white, opacity 0.75
DEPTH_BEHIND = 1.0e4                # tint layers are composited behind every representative region

# ---- B (v17b geometry; own x range per pattern)
B_ROW = V17B.B_ROW
B_LAB_W = V17B.B_LAB_W
B_ROWS = V17B.B_ROWS
B_SPEC = {"max": dict(xlim=(-0.7, 0.95), spine=(-0.6, 0.7), ticks=(-0.5, 0.0, 0.5)),       # v17b
          "min": dict(xlim=None, spine=(-0.5, 0.3), ticks=(-0.4, -0.2, 0.0, 0.2))}         # xlim from the width

# ---- C (mm)
C_M = 19.6                          # matrix side
C_MX1 = 12.8                        # first matrix, left edge
C_OP = 6.0                          # matrix 1 -> matrix 2 (the element-wise product sign in between)
C_AR = 7.4                          # matrix 2 -> matrix 3 and matrix 3 -> bars block (arrows)
C_HDR = 7.6                         # column-header baseline below the letter top
C_TOP = 9.8                         # row-1 matrix top below the letter top
C_ROW_GAP = 4.4                     # row-1 matrix bottom -> row-2 matrix top
C_CB_DY = 2.2                       # matrix bottom -> colour bar top (clear of "lowers q" when labelled on the right)
C_CB_H = 1.1
C_CAT_DY = 2.9                      # bars bottom -> category-label baseline (bottom row)
N_TOP = 40
MARK_MS, MARK_MEW = 1.5, 0.35       # top-40 marks in the constrained Delta FC matrix (pt; open circles)
CELL_POS = V17B.CELL_POS

# ---- D (v16b geometry, mm)
D_X = {"max": 1.5, "min": 90.0}
D_CH_BOX = 36.0                     # circular layout box (v16b CH_BOX)
D_GAP, D_BRAIN_W, D_BRAIN_GAP = 1.5, 24.0, 1.6
D_HDR_DY = 7.6                      # brain headers / pattern label baseline below the letter top
D_BRAIN_DY = 8.8                    # brains top below the letter top; the ring is centred on the brains
CH_R_IN, CH_R_RING, CH_R_B0, CH_R_B1 = 11.0, 12.25, 12.6, 13.5    # chords end / network arc / assembly arc (mm)
CH_LAB_GAP = 0.9                    # assembly arc -> A / B / L / R labels
D_KEY_DY = 3.8                      # lowest footnote / ring label -> legend row centre line
D_CAP_INSET = 0.8                   # footnote right end inside the second brain's box (page margin >= 1 mm)
MARGIN_MIN = 1.0                    # smallest left / right page margin of any text (mm)
CH_GAP = 3.0                        # deg, the same gap at each of the four quadrant boundaries
CH_PULL = V16.CH_PULL               # chord control point pulled toward the centre (v16b)
QUAD = {("A", "LH"): (90.0, +1.0), ("A", "RH"): (90.0, -1.0),        # (angle at the vertical midline, direction)
        ("B", "LH"): (270.0, -1.0), ("B", "RH"): (270.0, +1.0)}
LW_E0, LW_E1, EDGE_ALPHA = V16.LW_E0, V16.LW_E1, V16.EDGE_ALPHA     # v16b edge widths 0.5 .. 1.2 pt ~ |C_ij|
NODE_SCALE = V16.NODE_SCALE
NODE_EW = 0.3                       # thin white node outline


# ====================================================================================== data
def collect(tables_dir) -> dict:
    """V17.collect (v16b numbers and checks) + the v16b tables + the matrices of panel C, with checks."""
    X = V17.collect(tables_dir)
    T = V16.read_inputs(Path(tables_dir))           # the same CSVs, read-only (cartoon tables, edge table)
    X["T"] = T
    D = X["D"]
    mce = T["mean_C_edges"]
    i_, j_ = mce.i.to_numpy(int), mce.j.to_numpy(int)
    dfc = mce.delta_fc.to_numpy(float)
    check("v17c_edge_table_eq_collect", np.array_equal(dfc, X["dfc_edges"]) and len(dfc) == D["n_edges"] == 4950)
    n = 100
    C_abs = []
    for dn in DIRS:
        W = mce[f"W_unit_mean_{dn}"].to_numpy(float)              # v_i v_j averaged over the 15 fits
        C = 2.0 * W * dfc
        check(f"v17c_{dn}_C_eq_v16b_edge_C", np.allclose(C, D[f"C_{dn}"], atol=1e-15, rtol=0))
        Wm = np.full((n, n), np.nan)
        Wm[i_, j_] = W
        Wm[j_, i_] = W
        Cm = np.full((n, n), np.nan)
        Cm[i_, j_] = C
        Cm[j_, i_] = C
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        st = D[f"set_{dn}"]
        # the 40 largest |C_ij| of the masked matrix (display order, upper triangle) = the 40 connections of D
        pos = np.empty(n, int)
        pos[order] = np.arange(n)
        sel = np.argsort(-np.abs(C), kind="stable")[:N_TOP]
        cells = sorted(zip(np.minimum(pos[i_[sel]], pos[j_[sel]]).tolist(), np.maximum(pos[i_[sel]], pos[j_[sel]]).tolist()))
        tt = D[f"top_{dn}"]
        ti, tj = tt.i.to_numpy(int), tt.j.to_numpy(int)
        cells_d = sorted(zip(np.minimum(pos[ti], pos[tj]).tolist(), np.maximum(pos[ti], pos[tj]).tolist()))
        check(f"v17c_{dn}_masked_top{N_TOP}_eq_D", cells == cells_d and len(set(cells)) == N_TOP, n=len(set(cells)))
        check(f"v17c_{dn}_masked_top{N_TOP}_upper_triangle", all(r < c for r, c in cells))
        rel_top = np.where(st[ti] == st[tj], "within", "between")
        cnt = {r_: int((rel_top == r_).sum()) for r_ in ("between", "within")}
        check(f"v17c_{dn}_top_counts_unchanged", cnt == {"max": {"between": 35, "within": 5},
                                                         "min": {"between": 9, "within": 31}}[dn], counts=str(cnt))
        # block sums of the masked matrix (average assemblies, i < j) split by the sign of Delta FC, vs the bars
        rel = np.where(st[i_] == st[j_], "within", "between")
        sgn = np.where(dfc > 0, "higher", "lower")
        bs = {}
        for r_ in ("within", "between"):
            for s_ in ("higher", "lower"):
                m = (rel == r_) & (sgn == s_)
                bs[(r_, s_)] = float(C[m].sum())
                check(f"v17c_{dn}_block_{r_}_{s_}_eq_average_cell",
                      abs(bs[(r_, s_)] - D[f"cells_all_{dn}"][("average", r_, s_)][0]) < 1e-12)
        bs["net"] = float(C.sum())
        check(f"v17c_{dn}_masked_sum_eq_dq", abs(bs["net"] - D[f"dq_{dn}"][0]) < 1e-9, sum=bs["net"])
        blk = np.where(st[i_] == st[j_], 1.0, -1.0)
        X[f"W_{dn}"], X[f"Cm_{dn}"], X[f"top_cells_{dn}"], X[f"block_sums_{dn}"] = Wm, Cm, cells, bs
        X[f"W_sign_vs_block_{dn}"] = dict(n_disagree=int((np.sign(W) != blk).sum()),
                                          max_abs_W_disagree=float(np.abs(W[np.sign(W) != blk]).max()),
                                          max_abs_W=float(np.abs(W).max()))
        X[f"top_counts_{dn}"] = cnt
        X[f"top_min_abs_C_{dn}"] = float(np.abs(C[sel]).min())
        C_abs.append(np.abs(C))
    pooled = np.concatenate(C_abs)
    p99 = float(np.percentile(pooled, 99.0))
    step = 10.0 ** (np.floor(np.log10(p99)) - 1)
    lim = float(np.ceil(p99 / step - 1e-9) * step)
    X["C_p99"], X["C_lim"] = p99, round(lim, 10)
    X["C_frac_beyond"] = float((pooled > X["C_lim"]).mean())
    X["C_max"] = float(pooled.max())
    X["W_ref"] = float(max(np.nanmax(np.abs(X[f"W_{dn}"])) for dn in DIRS))
    return X


# ====================================================================================== A: v16b cartoons, no labels
class RegionBlock(FCART.GroupBlock):
    """The v16b GroupBlock without callouts: bordered title on the first line, the three glass views below it.
    Geometry and drawing are GroupBlock's (cartoon.py), minus the label lanes, leaders and anchor dots."""

    LEAD_GAP = TITLE_GAP

    def __init__(self, gp, width, brain_h, gap, res, mathtitle):
        self.gp, self.w, self.bh, self.gap, self.res, self.mathtitle = gp, width, brain_h, gap, res, mathtitle
        self.place = {}
        ext = {vw: FCART.glass_view(vw, res)["extent"] for vw in gp.views}
        tot = sum(brain_h * (e[1] - e[0]) / (e[3] - e[2]) for e in ext.values()) + gap * (len(gp.views) - 1)
        self.views_w = tot
        x = (width - tot) / 2.0
        tw_, th_ = RG.measure(mathtitle, self.TITLE_PT, "bold")
        self.title_wh = (tw_, th_)
        _, bth = RG.measure("Ag", self.TEXT_PT)
        self.box_h = bth + 2 * self.PADY
        self.line_h = max(th_ + 0.64, self.box_h)
        self.top_y = self.line_h + self.LEAD_GAP                     # brain row top
        for vw in gp.views:
            e = ext[vw]
            wv = brain_h * (e[1] - e[0]) / (e[3] - e[2])
            self.place[vw] = (x, self.top_y, wv, brain_h, brain_h / (e[3] - e[2]))
            x += wv + gap
        self.h = self.top_y + brain_h
        self.title_w = 0.9 + tw_ + 2 * RG.BOX_PAD[0]
        self.crossings, self.cost = 0, 0.0

    def draw(self, fig, X, Y, view_letters=False):
        gp = self.gp
        LOOK = FCART.LOOK
        named = {c.node - 1 for c in gp.callouts}
        for vw in gp.views:
            x0, y0, wv, hv, k = self.place[vw]
            gv = FCART.glass_view(vw, self.res)
            e = gv["extent"]
            ax = S.ax_mm(fig, X + x0, Y + y0, wv, hv)
            ax.imshow(gp.images[vw], extent=e, origin="upper", interpolation="bilinear", zorder=1)
            for cc in gv["contours"]:
                ax.plot(cc[:, 0], cc[:, 1], color=S.BRAIN_OUTLINE, lw=RG.LW_SILHOUETTE, zorder=2,
                        solid_joinstyle="round")
            rows = gp.nodes[vw]
            for k_, p in enumerate(rows):
                vis = gp.vis[vw][k_]
                if vis.sum() < 4:
                    continue
                fc = gp.fills[vw][k_]
                if p in named:
                    lc, lw = S.shade(fc, LOOK["named_line_shade"]), LOOK["lw_named"]
                elif gp.pct[p] < LOOK["outline_min_pct"]:
                    continue
                else:
                    lc, lw = S.shade(fc, 0.2), LOOK["lw_parcel"]
                for cc in RG._contours(vis, gv, smooth=2, min_len=10):
                    ax.plot(cc[:, 0], cc[:, 1], color=lc, lw=lw, zorder=3 if p not in named else 3.5,
                            solid_joinstyle="round")
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_aspect("auto"); ax.axis("off")
        ov = S.ax_mm(fig, X, Y, self.w, self.h)
        ov.set_xlim(0, self.w); ov.set_ylim(self.h, 0); ov.axis("off"); ov.patch.set_alpha(0.0); ov.set_zorder(10)
        tw_, th_ = self.title_wh
        ov.text(0.9 + RG.BOX_PAD[0], self.line_h / 2.0, self.mathtitle, fontsize=self.TITLE_PT, fontweight="bold",
                ha="left", va="center", color=S.INK, zorder=6)
        ov.add_patch(FancyBboxPatch((0.9, self.line_h / 2.0 - th_ / 2.0 - 0.32), tw_ + 2 * RG.BOX_PAD[0], th_ + 0.64,
                                    boxstyle="round,pad=0,rounding_size=0.7", fc="white", ec=gp.colour,
                                    lw=RG.LW_TITLE_BOX, zorder=5, clip_on=False))
        return ov


def block_width():
    return A_HALF - A_BOX_X - 2 * BOX_PAD[0] - A_COL_GAP


def build_plans(X):
    """The v16b plans (cartoon.build_groups, unchanged), checked against the v10 / v16b tables."""
    T = X["T"]
    plans, ctab, sm_c = FCART.build_groups(F2.RES, T["v2_set_membership_nodes"], T["cartoon_groups"],
                                           T["average_loading"])
    drawn = FCART.drawn_table(plans, sm_c)
    refp = T["cartoon_parcels_drawn"]
    colp = ["direction", "set", "node", "named", "fill", "opacity"]
    check("v17c_A_parcels_eq_v16b", drawn[colp].astype(str).reset_index(drop=True)
          .equals(refp[colp].astype(str).reset_index(drop=True)))
    ref = T["cartoon_callouts"]
    for (dn, st), gp in plans:
        mine = sorted(c.node for c in gp.callouts)
        theirs = sorted(ref[(ref.direction == dn) & (ref.set == st)].node.astype(int).tolist())
        check(f"v17c_A_{dn}_{st}_six_regions_eq_v16b", mine == theirs and len(mine) == FCART.N_NAMED, regions=mine)
        check(f"v17c_A_{dn}_{st}_none_hidden", not any(c.hidden for c in gp.callouts))
        check(f"v17c_A_{dn}_{st}_title_eq_v16b", gp.title == FCART.titles()[(dn, st)], title=gp.title)
    return plans, sm_c


def tint_plans(plans, sm):
    """Tint variant: per box, every other region of the assembly in a uniform light tint of the box colour,
    composited behind the representative regions (which are the plan's main layers, unchanged)."""
    out = []
    LOOK = FCART.LOOK
    for (dn, st), gp in plans:
        g2 = copy.copy(gp)
        g2.images, g2.vis, g2.full = {}, {}, {}
        members = np.nonzero(sm[f"set_{dn}"].to_numpy(str) == st)[0]
        v = sm[f"v_{dn}"].to_numpy(float)
        check(f"v17c_tint_{dn}_{st}_members_are_sign", bool(((v[members] > 0) if st == "A" else (v[members] < 0)).all()))
        named = {c.node - 1 for c in gp.callouts}
        fill = S.tint(COL[st], TINT_AMOUNT)
        n_tint = 0
        for vw in gp.views:
            gv = FCART.glass_view(vw, F2.RES)
            layers, fills, alphas = [], [], []
            for p, fc in zip(gp.nodes[vw], gp.fills[vw]):
                layers.append(FCART.full_layer(FCART.parcel_layer(int(p), vw, F2.RES), gv))
                fills.append(fc)
                alphas.append(LOOK["alpha_hi"])
            n_main = len(layers)
            for p in members:
                if int(p) in named:
                    continue
                lay = FCART.parcel_layer(int(p), vw, F2.RES)
                if lay is None:
                    continue
                Dp, Cp, Lp = FCART.full_layer(lay, gv)
                layers.append((Dp + DEPTH_BEHIND, Cp, Lp))
                fills.append(fill)
                alphas.append(TINT_ALPHA)
                n_tint += 1
            img, vis, full = FCART.compose(gv, layers, fills, alphas, n_main=n_main)
            for a_, b_ in zip(vis, gp.vis[vw]):
                check(f"v17c_tint_{dn}_{st}_{vw}_outlines_unchanged", np.array_equal(a_, b_))
            g2.images[vw], g2.vis[vw], g2.full[vw] = img, vis, full
        g2.log = dict(gp.log, tint_layers=n_tint, tint_fill=fill, tint_alpha=TINT_ALPHA,
                      members=int(len(members)), representative=len(named))
        out.append(((dn, st), g2))
    return out


def make_blocks(plans):
    bw = block_width()
    blocks = {}
    for (dn, st), gp in plans:
        b = RegionBlock(gp, bw, BRAIN_H, VIEW_GAP, F2.RES, FCART.sub("v", dn) + f" assembly {st}: {gp.title}")
        check(f"v17c_A_{dn}_{st}_views_fit", b.views_w <= bw and b.title_w <= bw, views=round(b.views_w, 2),
              title=round(b.title_w, 2), width=round(bw, 2))
        blocks[(dn, st)] = b
    return blocks


def a_height(blocks):
    fh = max(b.h for b in blocks.values()) + 2 * BOX_PAD[1]
    return A_BOX_DY + 2 * fh + ROW_GAP_A


def a_key(fig):
    """v16b legend row without the dot glyphs: assembly tints (the box colours), Yeo-7 networks."""
    kb = F2.KeyRow(fig)
    for st in ("A", "B"):
        kb.add("rect", f"Assembly {st}", gap=3.0 if st == "A" else 5.0, w=3.4, h=1.8,
               style=dict(facecolor=FCART.background(st), edgecolor="none"))
    kb.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FCART.NET_LABEL.items():
        kb.add("rect", ab, gap=2.2 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FCART.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    return kb


def panel_a(fig, ov, y0, X, blocks, rep):
    V17.letter(fig, X_L, y0, 0, "Two assemblies per pattern")
    kb = a_key(fig)
    y_key = y0 + A_KEY_DY
    kx = 6.0
    k_right, k_out = kb.draw(kx, y_key)
    ftx = S.text_mm(fig, W_PAGE - 1.5, y_key + 0.9, V17.MATH["eq"], ha="right", fontsize=PT_LAB)
    f_left = W_PAGE - 1.5 - tw(fig, V17.MATH["eq"], PT_LAB)
    check("v17c_A_formula_right_of_key", f_left > k_right + 3.0, formula_left=round(f_left, 2), key_right=round(k_right, 2))
    rep["A"] = dict(key=k_out, key_right=round(k_right, 2), formula_left=round(f_left, 2), boxes={})
    W_, H_ = S.size_mm(fig)
    bw = block_width()
    lab_pos, lab_neg = V17.MATH["vi_pos"].split(":")[0], V17.MATH["vi_neg"].split(":")[0]
    bottoms = []
    for n, dn in enumerate(DIRS):
        x0 = 1.0 + n * A_HALF
        bx = x0 + A_BOX_X + BOX_PAD[0]                  # block left (box left = bx - pad)
        fy = y0 + A_BOX_DY
        ys = {}
        for st in ("A", "B"):
            b = blocks[(dn, st)]
            fh = b.h + 2 * BOX_PAD[1]
            fig.patches.append(FancyBboxPatch(((bx - BOX_PAD[0]) / W_, 1 - (fy + fh) / H_), (bw + 2 * BOX_PAD[0]) / W_,
                                              fh / H_, boxstyle="round,pad=0,rounding_size=0.006",
                                              transform=fig.transFigure, facecolor=FCART.background(st),
                                              edgecolor="none", zorder=-5))
            b.draw(fig, bx, fy + BOX_PAD[1])
            ys[st] = (fy, fy + fh)
            rep["A"]["boxes"][f"{dn}_{st}"] = dict(box_mm=[round(bx - BOX_PAD[0], 2), round(fy, 2),
                                                           round(bw + 2 * BOX_PAD[0], 2), round(fh, 2)],
                                                   title=f"v_{dn} assembly {st}: {b.gp.title}",
                                                   views_mm=round(b.views_w, 2), brain_h_mm=BRAIN_H)
            fy = fy + fh + ROW_GAP_A
        bA = blocks[(dn, "A")]
        # pattern label on the title line of box A; the sorted weight bar from box A's brain row to box B's bottom
        S.text_mm(fig, x0 + A_STRIP_X, ys["A"][0] + BOX_PAD[1] + bA.line_h / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        top = ys["A"][0] + BOX_PAD[1] + bA.top_y
        bot = ys["B"][1]
        n_pos = V17B.strip(fig, x0 + A_STRIP_X, top, A_STRIP_W, bot - top, X["D"][f"v_{dn}"])
        y_split = top + (bot - top) * n_pos / 100.0         # red (v_i > 0) above, blue below
        sx1 = x0 + A_STRIP_X + A_STRIP_W + A_ARROW_X0
        ax1 = bx - BOX_PAD[0] - 0.3
        arrows = {}
        for st, lab in (("A", lab_pos), ("B", lab_neg)):
            yc = (ys[st][0] + ys[st][1]) / 2.0
            V17B.arrow(ov, sx1, yc, ax1, yc)
            S.text_mm(fig, (sx1 + ax1) / 2.0, yc - 1.0, lab, fontsize=PT_MATH, ha="center", color=COL[st])
            ok = (top < yc < y_split) if st == "A" else (y_split < yc < bot)
            check(f"v17c_A_{dn}_arrow_{st}_starts_on_its_sign", ok, yc=round(yc, 2), split=round(y_split, 2))
            arrows[st] = dict(x0=round(sx1 - x0, 3), x1=round(ax1 - x0, 3), y=round(yc, 3),
                              y_rel_box=round(yc - ys[st][0], 3))
        check(f"v17c_A_{dn}_arrows_equal", arrows["A"]["x0"] == arrows["B"]["x0"] and arrows["A"]["x1"] == arrows["B"]["x1"]
              and abs(arrows["A"]["y_rel_box"] - arrows["B"]["y_rel_box"]) < 1e-6)
        rep["A"][f"{dn}_strip"] = dict(n_positive=n_pos, top=round(top, 2), bottom=round(bot, 2),
                                       split=round(y_split, 2), arrows=arrows)
        bottoms.append(ys["B"][1])
    a0, a1 = rep["A"]["max_strip"]["arrows"], rep["A"]["min_strip"]["arrows"]
    check("v17c_A_arrow_geometry_same_in_both_columns", all(a0[s][k] == a1[s][k] for s in "AB" for k in ("x0", "x1"))
          and all(abs(a0[s]["y_rel_box"] - a1[s]["y_rel_box"]) < 1e-6 for s in "AB"))
    return max(bottoms)


# ====================================================================================== B: v17b, own x range
def panel_b(fig, y0, X, B, rep):
    V17.letter(fig, X_L, y0, 1, "Assembly-level differences")
    yt = y0 + 4.4
    ax_w = (W_PAGE - 1.5 - (B_LAB_W + 3.0) - 6.0) / 2.0          # v17b
    ys = [yt + 5.6 + k * B_ROW for k in range(len(B_ROWS))]
    for k, (q_, words, sym, col, _) in enumerate(B_ROWS):
        S.text_mm(fig, B_LAB_W + 1.0, ys[k] + 1.0, f"{words} ({sym})", fontsize=PT_MATH, ha="right")
    rep["B"] = {}
    # v_max as v17b; v_min: the same left pad (mm) and the same gap from the axis end to the value column
    sp = B_SPEC["max"]
    k_max = ax_w / (sp["xlim"][1] - sp["xlim"][0])
    pad_l = (sp["spine"][0] - sp["xlim"][0]) * k_max
    val_w = {dn: max(tw(fig, fmt_s(B[(dn, q_)][0]), PT_TICK) for q_, *_ in B_ROWS) for dn in DIRS}
    gap_v = (sp["xlim"][1] - sp["spine"][1]) * k_max - val_w["max"]
    for n, dn in enumerate(DIRS):
        sp = B_SPEC[dn]
        if sp["xlim"] is None:
            k_ = (ax_w - pad_l - gap_v - val_w[dn]) / (sp["spine"][1] - sp["spine"][0])
            xlim = (sp["spine"][0] - pad_l / k_, sp["spine"][1] + (gap_v + val_w[dn]) / k_)
        else:
            xlim = sp["xlim"]
            k_ = ax_w / (xlim[1] - xlim[0])
        ax_x = B_LAB_W + 3.0 + n * (ax_w + 6.0)
        x_zero = ax_x + ax_w * (0 - xlim[0]) / (xlim[1] - xlim[0])
        S.text_mm(fig, x_zero, yt + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
        ax_y = yt + 3.6
        ax_h = (ys[-1] - ys[0]) + 4.0
        ax = S.ax_mm(fig, ax_x, ax_y, ax_w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(ax_y + ax_h, ax_y)                  # data y = page mm
        ax.axvline(0.0, color=S.MUTED, lw=0.5, zorder=1)
        printed = []
        for k, (q_, words, sym, col, ms) in enumerate(B_ROWS):
            d, lo, hi = B[(dn, q_)]
            check(f"v17c_B_{dn}_{q_}_inside_axis", sp["spine"][0] <= lo and hi <= sp["spine"][1], lo=lo, hi=hi)
            yy = ys[k]
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.9 if q_ != "q" else 1.2, solid_capstyle="butt", zorder=3)
            ax.scatter([d], [yy], s=ms, color=col, edgecolors="white", linewidths=0.4, zorder=4)
            s_ = fmt_s(d)
            ax.text(xlim[1], yy, s_, ha="right", va="center", fontsize=PT_TICK, color=INK)
            printed.append(s_)
        ax.set_yticks([])
        ax.set_xticks(list(sp["ticks"]))
        ax.set_xticklabels([fmt_s(t, 1) if t else "0" for t in sp["ticks"]])
        F2.clean_axis(ax, keep=("bottom",))
        ax.spines["bottom"].set_bounds(*sp["spine"])
        S.text_mm(fig, x_zero, ax_y + ax_h + 6.0, "ASD − TD (SD units)", fontsize=PT_LAB, ha="center")
        rep["B"][dn] = dict(printed=printed, xlim=[round(xlim[0], 4), round(xlim[1], 4)], spine=list(sp["spine"]),
                            ticks=list(sp["ticks"]), mm_per_unit=round(k_, 2),
                            value_gap_mm=round((xlim[1] - sp["spine"][1]) * k_ - val_w[dn], 2))
    return yt + 3.6 + (ys[-1] - ys[0]) + 4.0 + 6.8


# ====================================================================================== C: two rows
def w_image(Wo, nA, wref):
    """Mask W in display order: within-A red, within-B blue, between grey; depth as v17b (floor + (|W| / max)^0.5)."""
    n = len(Wo)
    inA = np.arange(n) < nA
    base = np.empty((n, n, 3))
    base[np.ix_(inA, inA)] = to_rgb(COL["A"])
    base[np.ix_(~inA, ~inA)] = to_rgb(COL["B"])
    base[np.ix_(inA, ~inA)] = to_rgb(GREY_W)
    base[np.ix_(~inA, inA)] = to_rgb(GREY_W)
    t = W_FLOOR + (1.0 - W_FLOOR) * (np.abs(np.nan_to_num(Wo)) / wref) ** W_GAMMA
    img = 1.0 + (base - 1.0) * t[..., None]
    img[np.isnan(Wo)] = 1.0                             # diagonal: not a connection
    return np.clip(img, 0.0, 1.0)


def bars_row(fig, ax_x, ax_y, ax_w, h, X, dn, ylim, cats):
    D = X["D"]
    ax = S.ax_mm(fig, ax_x, ax_y, ax_w, h)
    ax.set_xlim(-0.6, 5.6); ax.set_ylim(*ylim)
    ax.axhline(0.0, color=INK, lw=S.LW_TICK, zorder=4)
    off = 0.7 / (h / (ylim[1] - ylim[0]))
    items = [(k_, D[f"cells_{dn}"][k_]) for k_ in (("within", "higher"), ("within", "lower"), ("between", "higher"),
                                                   ("between", "lower"))]
    items.append(("net", D[f"dq_{dn}"] + (np.nan,)))
    printed = {}
    for k_, (m_, lo_, hi_, _) in items:
        xp = CELL_POS[k_]
        if k_ == "net":
            ax.bar(xp, m_, width=0.62, color="white", edgecolor=INK, lw=0.7, zorder=2)
        else:
            ax.bar(xp, m_, width=0.62, color=FC_HI if k_[1] == "higher" else FC_LO, edgecolor="none", zorder=2)
        ax.plot([xp, xp], [lo_, hi_], color=INK, lw=0.5, zorder=3, solid_capstyle="butt")
        s_ = fmt_s(m_)
        if m_ >= 0:
            ax.text(xp, max(m_, hi_) + off, s_, ha="center", va="bottom", fontsize=PT_TICK, color=INK)
        else:
            ax.text(xp, min(m_, lo_) - off, s_, ha="center", va="top", fontsize=PT_TICK, color=INK)
        printed["_".join(k_) if k_ != "net" else "net"] = (s_, m_, lo_, hi_)
    ticks = [t for t in (-0.5, 0.0, 0.5) if ylim[0] <= t <= ylim[1]]
    ax.set_yticks(ticks); ax.set_yticklabels([fmt_s(t, 1) if t else "0" for t in ticks]); ax.set_xticks([])
    F2.clean_axis(ax, keep=("left",))
    # sign of a contribution = bar direction: grey notes left of the value axis, at its two ends
    S.text_mm(fig, ax_x - 5.2, ax_y + 2.1, rf"raises ${it('q')}$", fontsize=PT_MATH, color=S.MUTED, ha="right")
    S.text_mm(fig, ax_x - 5.2, ax_y + h - 0.1, rf"lowers ${it('q')}$", fontsize=PT_MATH, color=S.MUTED, ha="right")
    if cats:
        def xmm(p_):
            return ax_x + (p_ + 0.6) / 6.2 * ax_w
        y1 = ax_y + h + C_CAT_DY
        for g_, a_, r_ in (("Within", "assembly", "within"), ("Between", "assemblies", "between")):
            xc = (xmm(CELL_POS[(r_, "higher")]) + xmm(CELL_POS[(r_, "lower")])) / 2.0
            S.text_mm(fig, xc, y1, g_, fontsize=PT_TICK, ha="center")
            S.text_mm(fig, xc, y1 + 2.6, a_, fontsize=PT_TICK, ha="center")
        S.text_mm(fig, xmm(CELL_POS["net"]), y1, "Net", fontsize=PT_TICK, ha="center")
        S.text_mm(fig, xmm(CELL_POS["net"]), y1 + 2.9, V17.MATH["dq"], fontsize=PT_MATH, ha="center")
        return y1 + 3.6, printed
    return ax_y + h, printed


def c_geometry():
    mx1 = C_MX1
    mx2 = mx1 + C_M + C_OP
    mx3 = mx2 + C_M + C_AR
    bx0 = mx3 + C_M + C_AR - 1.0
    return mx1, mx2, mx3, bx0


def c_height():
    """Row-2 bottom + the lower of: category labels (two lines) | colour bars and their tick labels."""
    return C_TOP + 2 * C_M + C_ROW_GAP + max(C_CAT_DY + 2.9 + 0.8, C_CB_DY + C_CB_H + 3.0)


def panel_c(fig, ov, y0, X, rep):
    V17.letter(fig, X_L, y0, 2, "Pattern as a signed mask")
    title_end = X_L + 4.4 + F2.tw(fig, "Pattern as a signed mask", PT_TITLE, "bold")
    eq = (rf"$\Delta {it('q')} = \Sigma_{{{it('i')}<{it('j')}}}\, 2\,{it('W')}_{{{it('ij')}}}\,"
          rf"\Delta{rm('FC')}_{{{it('ij')}}}$")
    S.text_mm(fig, title_end + 6.0, y0 + HEAD - 0.2, eq, fontsize=PT_LAB)
    # title-line keys, right-aligned: top-40 marks of the masked matrix | FC higher / lower in ASD
    k = F2.KeyRow(fig, fontsize=PT_LAB)
    k.add("rect", "FC higher in ASD", gap=3.0, w=2.2, h=1.8, style=dict(facecolor=FC_HI, edgecolor="none"))
    k.add("rect", "FC lower in ASD", gap=0.0, w=2.2, h=1.8, style=dict(facecolor=FC_LO, edgecolor="none"))
    k_left = W_PAGE - 1.0 - k.width()
    k_right, k_out = k.draw(k_left, y0 + HEAD - 1.0)
    km = F2.KeyRow(fig, fontsize=PT_MATH)
    km.add("marker", rf"{N_TOP} largest $|{it('C')}_{{{it('ij')}}}|$, drawn in D", gap=0.0, w=1.6,
           style=dict(marker="o", ms=MARK_MS + 0.5, mfc="none", mec="black", mew=MARK_MEW))
    km_left = k_left - 6.0 - km.width()
    km_right, km_out = km.draw(km_left, y0 + HEAD - 1.0)
    eq_right = title_end + 6.0 + tw(fig, eq, PT_LAB)
    check("v17c_C_title_line_fits", eq_right + 4.0 <= km_left, eq_right=round(eq_right, 2), key_left=round(km_left, 2))
    mx1, mx2, mx3, bx0 = c_geometry()
    n = 100
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    kk = C_M / n
    # bars block: grey notes + tick labels, then the axes
    lab_w = max(tw(fig, rf"raises ${it('q')}$", PT_MATH), tw(fig, rf"lowers ${it('q')}$", PT_MATH))
    bars_x = bx0 + lab_w + 5.2 + 0.4
    bars_w = W_PAGE - 1.0 - bars_x
    vals = []
    for d_ in DIRS:
        for (m_, lo_, hi_, _) in X["D"][f"cells_{d_}"].values():
            vals += [m_, lo_, hi_]
        vals += list(X["D"][f"dq_{d_}"])
    pad = 0.2
    ylim = (float(np.floor((min(vals) - pad) / 0.05) * 0.05), float(np.ceil((max(vals) + pad) / 0.05) * 0.05))
    # column headers, once
    yh = y0 + C_HDR
    S.text_mm(fig, mx1 + C_M / 2.0, yh, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx2 + C_M / 2.0, yh, "Mask " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx3 + C_M / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
    S.text_mm(fig, bars_x + bars_w / 2.0, yh, V17.MATH["contrib"], fontsize=PT_MATH, ha="center")
    rep["C"] = dict(ylim=list(ylim), dfc_lim=lim, masked_lim=lim_c, masked_p99=X["C_p99"],
                    masked_frac_beyond_lim=X["C_frac_beyond"], key=k_out, rows={})
    ends = []
    for r, dn in enumerate(DIRS):
        my = y0 + C_TOP + r * (C_M + C_ROW_GAP)
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        S.text_mm(fig, X_L + 0.2, my + C_M / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        # Delta FC
        V17B.matrix_axes(fig, mx1, my, C_M, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=PUOR, lim=lim)
        V17B.margins(fig, mx1, my, C_M, nA, n)
        ox, oy = mx1 + C_M + C_OP / 2.0, my + C_M / 2.0
        ov.add_patch(Circle((ox, oy), 1.25, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
        ov.add_patch(Circle((ox, oy), 0.3, facecolor=INK, edgecolor="none", zorder=6))
        # mask W
        Wo = X[f"W_{dn}"][np.ix_(order, order)]
        V17B.matrix_axes(fig, mx2, my, C_M, w_image(Wo, nA, X["W_ref"]), n, nA)
        V17B.margins(fig, mx2, my, C_M, nA, n, letters=False)
        for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                          ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
            S.text_mm(fig, mx2 + (c0 + c1) / 2.0 * kk, my + (r0 + r1) / 2.0 * kk + 1.5, mark, fontsize=10.0,
                      fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
        a0 = mx2 + C_M + 0.9
        V17B.arrow(ov, a0, my + C_M / 2.0, mx3 - 1.4 - 0.5, my + C_M / 2.0)
        # constrained Delta FC: 2 |W_ij| Delta FC_ij (hue = sign of Delta FC, depth ~ |C_ij|)
        Co = X[f"Cm_{dn}"][np.ix_(order, order)]
        disp = np.abs(Co) * np.sign(X["dfc_matrix"][np.ix_(order, order)])
        axm = V17B.matrix_axes(fig, mx3, my, C_M, disp, n, nA, cmap=PUOR, lim=lim_c)
        V17B.margins(fig, mx3, my, C_M, nA, n, letters=False)
        cells = X[f"top_cells_{dn}"]
        axm.plot([c + 0.5 for _, c in cells], [r_ + 0.5 for r_, _ in cells], ls="none", marker="o", ms=MARK_MS,
                 mfc="none", mec="black", mew=MARK_MEW, zorder=5, clip_on=False)
        check(f"v17c_C_{dn}_markers_{N_TOP}", len(cells) == N_TOP)
        inset = 3.4                                      # block-corner glyphs (cells from the block's far corner)
        for (r1, c1), mark in (((nA, nA), "+"), ((n, n), "+"), ((nA, n), "−"), ((n, nA), "−")):
            S.text_mm(fig, mx3 + (c1 - inset) * kk - 0.55, my + (r1 - inset) * kk + 0.2, mark, fontsize=7.0,
                      fontweight="bold", ha="center", color="#3C3C3C", path_effects=halo_s, gid="W_sign_mark")
        a1 = mx3 + C_M + 0.9
        V17B.arrow(ov, a1, my + C_M / 2.0, bx0 + 0.2, my + C_M / 2.0)
        # bars
        yb, printed = bars_row(fig, bars_x, my, bars_w, C_M, X, dn, ylim, cats=(r == len(DIRS) - 1))
        ends.append(yb)
        bsum = {("_".join(k_) if isinstance(k_, tuple) else k_): v_ for k_, v_ in X[f"block_sums_{dn}"].items()}
        rep["C"]["rows"][dn] = dict(matrix_top=round(my, 2), bars=printed, block_sums_masked=bsum,
                                    n_markers=len(cells))
    # keys under row 2: Delta FC colour bar (col 1); constrained Delta FC colour bar (col 3), labelled on its right
    my2 = y0 + C_TOP + C_M + C_ROW_GAP
    ycb = my2 + C_M + C_CB_DY
    cbw = C_M - 4.0
    cb = S.hcolorbar(fig, mx1 + 2.0, ycb, cbw, C_CB_H, PUOR, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)])
    cb.ax.tick_params(labelsize=PT_TICK)
    tl_c = [fmt_s(-lim_c, 4), "0", fmt_s(lim_c, 4)]
    cb2 = S.hcolorbar(fig, mx3 + 2.0, ycb, cbw, C_CB_H, PUOR, -lim_c, lim_c, ticks=[-lim_c, 0.0, lim_c],
                      ticklabels=tl_c)
    cb2.ax.tick_params(labelsize=PT_TICK)
    lab_c = rf"$2|{it('W')}_{{{it('ij')}}}|\,\Delta{rm('FC')}_{{{it('ij')}}}$"
    x_lab = mx3 + 2.0 + cbw + tw(fig, tl_c[2], PT_TICK) / 2.0 + 0.8      # right of the bar, past its last tick label
    S.text_mm(fig, x_lab, ycb + C_CB_H / 2.0, lab_c, fontsize=PT_MATH, ha="left", va="center")
    rep["C"]["masked_cbar_label_mm"] = [round(x_lab, 2), round(x_lab + tw(fig, lab_c, PT_MATH), 2)]
    rep["C"]["marker_key"] = km_out
    rep["C"]["masked_cbar_label"] = "2|W_ij| Delta FC_ij"
    rep["C"]["masked_cbar_ticks"] = tl_c
    return max(max(ends), ycb + C_CB_H + 3.0)


# ====================================================================================== D: v16b layout
def ring_layout(sm, dn):
    """Angles (deg) of the 100 regions: assembly A in the top half, B in the bottom half; L hemisphere left, R right;
    four quadrants of equal angle (90 deg minus CH_GAP), Yeo-7 networks in canonical order from the vertical midline
    outward, equal angle per region within a quadrant, no gap between networks."""
    st = sm[f"set_{dn}"].to_numpy(str)
    hemi = sm.hemi.to_numpy(str)
    net = sm.network.to_numpy(str)
    ang = np.full(len(st), np.nan)
    groups, quads = [], {}
    for (half, h), (a_mid, sgn) in QUAD.items():
        seq = [(nt, [k for k in range(len(st)) if st[k] == half and hemi[k] == h and net[k] == nt]) for nt in FCART.NETS]
        seq = [(nt, idx) for nt, idx in seq if idx]
        n_q = sum(len(idx) for _, idx in seq)
        check(f"v17c_D_{dn}_{half}_{h}_not_empty", n_q > 0)
        slot = (90.0 - CH_GAP) / n_q
        t = CH_GAP / 2.0
        for nt, idx in seq:
            t0 = t
            for k in idx:
                ang[k] = a_mid + sgn * (t + slot / 2.0)
                t += slot
            groups.append(dict(half=half, hemi=h, net=nt, n=len(idx), a0=a_mid + sgn * t0, a1=a_mid + sgn * t))
        quads[f"{half}_{h}"] = dict(n=n_q, deg_per_region=round(slot, 3))
    check(f"v17c_D_{dn}_ring_all_placed", bool(np.isfinite(ang).all()))
    return ang, groups, quads


def ring(fig, cx, cy, ang, groups, tt, cscale, dn):
    S_ = D_CH_BOX / 2.0
    ax = S.ax_mm(fig, cx - S_, cy - S_, 2 * S_, 2 * S_)
    ax.set_xlim(-S_, S_); ax.set_ylim(-S_, S_); ax.axis("off"); ax.patch.set_alpha(0.0)
    # pale half-discs (the panel-A box tints): A top, B bottom
    for half, (t1, t2) in (("A", (0.0, 180.0)), ("B", (180.0, 360.0))):
        ax.add_patch(Wedge((0, 0), CH_R_IN, t1, t2, facecolor=FCART.background(half), edgecolor="none", zorder=0))
    # hemisphere divider: thin vertical line through the quadrant gaps
    ax.plot([0.0, 0.0], [-CH_R_B1 - 0.25, CH_R_B1 + 0.25], color=S.BRAIN_OUTLINE, lw=0.45, zorder=1,
            solid_capstyle="butt")
    for g in groups:
        a0, a1 = sorted((g["a0"], g["a1"]))
        ax.add_patch(Wedge((0, 0), CH_R_RING, a0, a1, width=CH_R_RING - CH_R_IN, facecolor=FCART.NET_COLOUR[g["net"]],
                           edgecolor="none", zorder=2))
    for (half, h), (a_mid, sgn) in QUAD.items():          # assembly arcs, one per quadrant, the same gaps
        a0, a1 = sorted((a_mid + sgn * CH_GAP / 2.0, a_mid + sgn * (90.0 - CH_GAP / 2.0)))
        ax.add_patch(Wedge((0, 0), CH_R_B1, a0, a1, width=CH_R_B1 - CH_R_B0, facecolor=COL[half], edgecolor="none",
                           zorder=2))
    rows = tt.iloc[np.argsort(tt.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        ai, aj = np.deg2rad(ang[int(r.i)]), np.deg2rad(ang[int(r.j)])
        pi_ = np.array([CH_R_IN * np.cos(ai), CH_R_IN * np.sin(ai)])
        pj_ = np.array([CH_R_IN * np.cos(aj), CH_R_IN * np.sin(aj)])
        ctrl = (pi_ + pj_) / 2.0 * CH_PULL
        lw = LW_E0 + (LW_E1 - LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        ax.add_patch(PathPatch(MPath([pi_, ctrl, pj_], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]), facecolor="none",
                               edgecolor=FC_HI if float(r.delta_fc_pooled) > 0 else FC_LO, lw=lw, alpha=EDGE_ALPHA,
                               zorder=4, capstyle="round"))
    r_lab = CH_R_B1 + CH_LAB_GAP
    ax.text(0.0, r_lab, "A", ha="center", va="bottom", fontsize=PT_LAB, fontweight="bold", color=COL["A"], zorder=6)
    ax.text(0.0, -r_lab, "B", ha="center", va="top", fontsize=PT_LAB, fontweight="bold", color=COL["B"], zorder=6)
    ax.text(-r_lab, 0.0, "L", ha="right", va="center", fontsize=PT_LAB, color=INK, zorder=6)
    ax.text(r_lab, 0.0, "R", ha="left", va="center", fontsize=PT_LAB, color=INK, zorder=6)
    top = np.sin(np.deg2rad(ang)) > 0
    left = np.cos(np.deg2rad(ang)) < 0
    ii, jj = tt.i.to_numpy(int), tt.j.to_numpy(int)
    return dict(n_chords=int(len(tt)), n_top_bottom=int((top[ii] != top[jj]).sum()),
                n_left_right=int((left[ii] != left[jj]).sum()),
                n_fc_higher=int((tt.delta_fc_pooled > 0).sum()), n_fc_lower=int((tt.delta_fc_pooled < 0).sum()))


def brain(fig, xy, x, y, rows, v, vmax_all, cscale, lr=False):
    w = D_BRAIN_W
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = LW_E0 + (LW_E1 - LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HI if float(r.delta_fc_pooled) > 0 else FC_LO,
                lw=lw, alpha=EDGE_ALPHA, solid_capstyle="round", zorder=4, clip_on=False)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    act = act[np.argsort(np.abs(v[act]), kind="stable")]
    area = node_area(np.abs(v[act]), vmax_all)
    ax.scatter(xy[act, 0], xy[act, 1], s=area, c=[COL["A"] if v[k] > 0 else COL["B"] for k in act],
               edgecolors="white", linewidths=NODE_EW, zorder=6, clip_on=False)
    if lr:
        S.text_mm(fig, x + 0.6, y + 3.0, "L", fontsize=PT_TICK)
        S.text_mm(fig, x + w - 0.6, y + 3.0, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(len(act)), n_fc_lower=int((rows.delta_fc_pooled < 0).sum()),
                       n_fc_higher=int((rows.delta_fc_pooled > 0).sum()))


def node_area(v_abs, vmax_all):
    """v16b node area (pt^2): (brain width / B_DOT_W)^2 x b_dot_area(|v|) x NODE_SCALE."""
    return (D_BRAIN_W / F2.B_DOT_W) ** 2 * F2.b_dot_area(v_abs, vmax_all) * NODE_SCALE


def ring_centre_dy():
    """Ring centre below the letter top: the vertical centre of the brains."""
    return D_BRAIN_DY + D_BRAIN_W * G.view_aspect("dorsal") / 2.0


def ring_extent():
    """Half height of the ring with its A / B labels (mm)."""
    return CH_R_B1 + CH_LAB_GAP + 2.7


def d_height():
    hb = D_BRAIN_DY + D_BRAIN_W * G.view_aspect("dorsal") + 3.0
    hc = ring_centre_dy() + ring_extent()
    return max(hb, hc) + D_KEY_DY + 1.8


def panel_d(fig, y0, X, rep):
    V17.letter(fig, X_L, y0, 3, "Connections selected by the mask")
    D = X["D"]
    sm = X["sm"]
    xy = G.project(X["at"].xyz, "dorsal")
    vmax_all = float(max(np.abs(D["v_max"]).max(), np.abs(D["v_min"]).max()))
    cscale = X["cscale"]
    K = D["K"]
    ends = []
    rep["D"] = {}
    for dn in DIRS:
        x0 = D_X[dn]
        tt = D[f"top_{dn}"]
        S.text_mm(fig, x0 + 0.4, y0 + D_HDR_DY, vdir(dn), fontsize=PT_TITLE)
        ang, groups, quads = ring_layout(sm, dn)
        ccx, ccy = x0 + D_CH_BOX / 2.0, y0 + ring_centre_dy()
        info = ring(fig, ccx, ccy, ang, groups, tt, cscale, dn)
        cnt = D[f"counts_{dn}"]
        check(f"v17c_D_{dn}_ring_between_eq_count", info["n_top_bottom"] == cnt["between"]["n"],
              ring=info["n_top_bottom"], table=cnt["between"]["n"])
        check(f"v17c_D_{dn}_ring_cross_midline_eq_table", info["n_left_right"] == X[f"D_{dn}"]["n_cross_midline"])
        bx0 = x0 + D_CH_BOX + D_GAP
        binfo = {}
        yb_end = None
        for m, part in enumerate(("between", "within")):
            bx = bx0 + m * (D_BRAIN_W + D_BRAIN_GAP)
            rows = tt[tt.set_relation == part]
            hdr = f"{V16.REL_NAME[part]} ({len(rows)})"
            S.text_mm(fig, bx + D_BRAIN_W / 2.0, y0 + D_HDR_DY, hdr, ha="center", fontsize=PT_TICK)
            yb_end, bi = brain(fig, xy, bx, y0 + D_BRAIN_DY, rows, D[f"v_{dn}"], vmax_all, cscale, lr=(m == 0))
            check(f"v17c_D_{dn}_{part}_drawn_eq_count", bi["n_edges"] == cnt[part]["n"] == X[f"top_counts_{dn}"][part],
                  drawn=bi["n_edges"], count=cnt[part]["n"])
            bi["header"] = hdr
            binfo[part] = bi
        cap = (rf"{K} of {D['n_edges']:,} connections; {V16.pct(D[f'share_abs_{dn}'], 0)} of the summed "
               rf"$|{it('C')}_{{{it('ij')}}}|$")
        yc_ = yb_end + 3.0
        S.text_mm(fig, bx0 + 2 * D_BRAIN_W + D_BRAIN_GAP - D_CAP_INSET, yc_, cap, ha="right", fontsize=PT_MATH,
                  color=S.MUTED)
        ends += [ccy + ring_extent(), yc_]
        rep["D"][dn] = dict(ring=dict(info, quadrants=quads, gap_deg=CH_GAP), brains=binfo,
                            caption=f"{K} of {D['n_edges']:,} connections; {V16.pct(D[f'share_abs_{dn}'], 0)} of the "
                                    f"summed |C_ij|")
    k = F2.KeyRow(fig)
    for st in ("A", "B"):
        k.add("marker", f"Assembly {st}", gap=2.6 if st == "A" else 4.4, w=2.4,
              style=dict(marker="o", ms=3.0, mfc=COL[st], mec="white", mew=NODE_EW))
    k.add("text", rf"$|{it('v')}|$", gap=1.0)
    for val in (0.05, 0.10, 0.20):
        k.add("size", f"{val:.2f}", gap=2.0 if val < 0.2 else 4.4, area=float(node_area(val, vmax_all)))
    k.add("line", "FC higher in ASD", gap=3.0, style=dict(color=FC_HI, lw=1.0))
    k.add("line", "FC lower in ASD", gap=0.0, style=dict(color=FC_LO, lw=1.0))
    wk = k.width()
    y_key = max(ends) + D_KEY_DY
    right, out = k.draw((W_PAGE - wk) / 2.0, y_key)
    rep["D"]["key"] = out
    return y_key + 1.8


# ====================================================================================== page
def setup_math():
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
    _mathtext.SHRINK_FACTOR = SCRIPT_SHRINK
    _mathtext.GROW_FACTOR = 1.0 / SCRIPT_SHRINK
    V17.SC0.arial_math_metrics()


def text_report(fig):
    """Layout check plus the smallest regular text and the smallest printed sub- / superscript (pt)."""
    lay = S.layout_check(fig)
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    eff = [t.get_fontsize() * (SCRIPT_SHRINK if V17.has_script(t.get_text()) else 1.0) for t in texts]
    lay["min_font_pt"] = float(min(t.get_fontsize() for t in texts))
    scripted = [t.get_fontsize() for t in texts if V17.has_script(t.get_text())]
    lay["min_script_label_pt"] = float(min(scripted)) if scripted else None
    lay["min_script_pt"] = float(min(scripted) * SCRIPT_SHRINK) if scripted else None
    lay["below_6pt"] = sorted({t.get_text().strip()[:40] for t, e in zip(texts, eff) if e < 6.0 - 1e-6})
    lay["regular_below_6p5"] = sorted({t.get_text().strip()[:40] for t in texts if t.get_fontsize() < PT_REG_MIN - 1e-6})
    lay["script_labels_below_7"] = sorted({t.get_text().strip()[:40] for t in texts
                                           if V17.has_script(t.get_text()) and t.get_fontsize() < PT_MATH - 1e-6})
    lay["text_over_images"] = V17.text_over_images(fig)
    rr = fig.canvas.get_renderer()
    W_ = S.size_mm(fig)[0]
    ext = [(t.get_text().strip()[:40], matplotlib.text.Text.get_window_extent(t, rr)) for t in texts]
    left = min(ext, key=lambda e: e[1].x0)
    right = max(ext, key=lambda e: e[1].x1)
    lay["min_left_margin_mm"] = (round(float(left[1].x0 / fig.dpi * 25.4), 2), left[0])
    lay["min_right_margin_mm"] = (round(float(W_ - right[1].x1 / fig.dpi * 25.4), 2), right[0])
    return lay


def draw(tables_dir, figures_dir, cache_dir, stem="Figure3_v17c", tint_stem=TINT_STEM, tint_full_stem=TINTA_STEM,
         log=print, formats=("png", "pdf")):
    """Main figure (stem), the full figure with the panel-A tint (tint_full_stem) and panel A alone with the tint
    (tint_stem); a stem of None skips that output."""
    t0 = time.time()
    X = collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    log(f"  data: {len(V17.CHECKS)} checks + {X['n_v16b_checks']} v16b checks ({round(time.time() - t0, 1)} s)")
    plans, sm_c = build_plans(X)
    blocks = make_blocks(plans)
    log(f"  glass blocks: {round(time.time() - t0, 1)} s")
    rep = draw_page(X, B, blocks, figures_dir, stem, formats, log, t0)
    tp = tblocks = None
    if tint_stem or tint_full_stem:
        tp = tint_plans(plans, X["sm"])
        tblocks = make_blocks(tp)
    tint_full = {}
    if tint_full_stem:
        tint_full = draw_page(X, B, tblocks, figures_dir, tint_full_stem, formats, log, t0)
        check("v17c_tintA_same_page_as_main", tint_full["page_mm"] == rep["page_mm"] and
              tint_full["layout_y"] == rep["layout_y"], tint=str(tint_full["page_mm"]), main=str(rep["page_mm"]))
    tint_paths, tint_rep = [], {}
    if tint_stem:
        Ht = float(np.ceil(1.0 + a_height(tblocks) + 1.0))
        figt = S.new_figure(W_PAGE, Ht)
        setup_math()
        ovt = V16.page_overlay(figt, 0.0, 0.0, W_PAGE, Ht)
        ovt.set_zorder(20)
        yt_ = panel_a(figt, ovt, 1.0, X, tblocks, tint_rep)
        check("v17c_tint_content_inside_page", yt_ <= Ht - 0.5, bottom=round(yt_, 2), H=Ht)
        layt = text_report(figt)
        check("v17c_tint_no_text_overlap_offcanvas", not layt["overlaps"] and not layt["offcanvas"],
              overlaps=layt["overlaps"][:6])
        tint_paths = S.save(figt, Path(figures_dir) / tint_stem, formats=("png",), dpi=DPI)
        plt.close(figt)
        tint_rep.update(page_mm=[W_PAGE, Ht], layout=layt)
        log(f"  {tint_stem}: {W_PAGE} x {Ht} mm ({round(time.time() - t0, 1)} s)")
    if tp is not None:
        tint_rep.update(tint=dict(fill={st: S.tint(COL[st], TINT_AMOUNT) for st in "AB"}, amount=TINT_AMOUNT,
                                  alpha=TINT_ALPHA),
                        layers={f"{dn}_{st}": gp.log.get("tint_layers") for (dn, st), gp in tp},
                        members={f"{dn}_{st}": gp.log.get("members") for (dn, st), gp in tp})
    rep.update(paths=rep["paths"] + tint_full.get("paths", []) + tint_paths, seconds=round(time.time() - t0, 1),
               B_n=B["n"], B_values={f"{k[0]}_{k[1]}": v for k, v in B.items() if k != "n"}, B_source=b_src,
               tint=tint_rep, tint_full=dict(stem=tint_full_stem, layout=tint_full.get("layout"),
                                             page_mm=tint_full.get("page_mm")))
    return dict(X=X, report=rep, rows_B=rows_B, checks=dict(V17.CHECKS))


def draw_page(X, B, blocks, figures_dir, stem, formats, log, t0):
    """One full page (panels A-D) with the given panel-A blocks; saves it and returns its report."""
    a_h = a_height(blocks)
    b_h = 4.4 + 3.6 + 3 * B_ROW + 4.0 + 6.8
    c_h = c_height()
    d_h = d_height()
    Ly = {"A": 1.0}
    Ly["B"] = Ly["A"] + a_h + GAP
    Ly["C"] = Ly["B"] + b_h + GAP
    Ly["D"] = Ly["C"] + c_h + GAP
    H = float(np.ceil(Ly["D"] + d_h + 1.0))
    check("v17c_page_height_le_limit", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly), heights=dict(A=a_h, B=b_h, C=c_h, D=d_h),
               colours=dict(assembly_A=COL["A"], assembly_B=COL["B"], fc_higher=FC_HI, fc_lower=FC_LO,
                            matrices="ColorBrewer PuOr-5 " + ", ".join(PUOR5), mask_between=GREY_W,
                            box_tints={st: FCART.background(st) for st in "AB"}))
    ya = panel_a(fig, ov, Ly["A"], X, blocks, rep)
    check("v17c_A_fits", ya <= Ly["B"] - 0.6, a_end=round(ya, 2), b=round(Ly["B"], 2))
    yb = panel_b(fig, Ly["B"], X, B, rep)
    check("v17c_B_fits", yb <= Ly["C"] - 0.6, b_end=round(yb, 2), c=round(Ly["C"], 2))
    yc = panel_c(fig, ov, Ly["C"], X, rep)
    check("v17c_C_fits", yc <= Ly["D"] - 0.6, c_end=round(yc, 2), d=round(Ly["D"], 2))
    yd = panel_d(fig, Ly["D"], X, rep)
    check("v17c_content_inside_page", yd <= H - 0.5, bottom=round(yd, 2), H=H)
    rep["ends"] = dict(A=round(ya, 2), B=round(yb, 2), C=round(yc, 2), D=round(yd, 2))
    lay = text_report(fig)
    check("v17c_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v17c_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v17c_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v17c_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check(f"v17c_{stem}_text_margins_ge_{MARGIN_MIN:g}mm",
          lay["min_left_margin_mm"][0] >= MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=DPI)
    plt.close(fig)
    log(f"  {stem}: {W_PAGE} x {H} mm, min font {lay['min_font_pt']} pt (scripts {lay['min_script_pt']:.2f} pt), "
        f"right margin {lay['min_right_margin_mm'][0]} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], content_bottom_mm=round(yd, 2), layout=lay, paths=paths)
    return rep
