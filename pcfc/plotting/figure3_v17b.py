"""Figure 3, v17b (2026-11-18): the author's sketch and colours, one draft.

Story, top to bottom:
  A  Two assemblies per pattern: per pattern a slim vertical bar of the sorted weights (v_i > 0 red, v_i < 0 blue) with
     arrows to two framed boxes of three glass-brain views (L lateral, dorsal, R lateral; the v16b cartoon renderer):
     every region of the assembly painted (A red, B blue; colour depth and opacity ~ |v_i|), the other regions light
     grey; two to three of the strongest regions labelled with plain anatomical names (PLAIN, checked against the
     Schaefer labels and the parcels' vertex extents on the fs_LR midthickness surface).
  B  Assembly-level differences: held-out, covariate-adjusted ASD - TD differences in pooled-SD units with 95%
     bootstrap intervals (fig2_two_directions/data/v2_threeterm_summary.csv): Q_A (red), Q_B (blue), r_AB (black),
     q (black, larger); one dot-and-whisker plot per pattern.
  C  Pattern as a signed mask: the covariate-adjusted ASD - TD Delta FC (v16b, tables/fig2/mean_C_edges.csv; PRGn,
     green = higher in ASD) in the assembly order of v_max (A by v descending, then B by |v| descending) (.) the mask
     W = v v^T (within-A red, within-B blue, depth ~ |v_i v_j|, '+'; between grey, '-') -> the v16b panel-C bars
     (within / between x FC higher (green) / lower (purple), net outlined, whiskers = range over the 15 fits) for
     both patterns.
  D  Connections selected by the mask: the v16b top-40 connections (largest |2 v_i v_j Delta FC_ij|, model-averaged
     v_i v_j) on dorsal glass brains, between / within assemblies per pattern; edges green / purple by the sign of
     Delta FC, width ~ |Delta q_ij|; nodes red (A) / blue (B), constant size.
Colours (author): assembly A #B24745, assembly B #4E79A7 (the paper's colours for the sign of v); Delta FC: ColorBrewer
PRGn (FC higher #1B7837, FC lower #762A83); q and r_AB in black.

Data: figure3_v17_drafts.collect (which runs figure3_v16b.build_data and its checks) plus the three-term summary
table; group-level tables only, no participant-level file.  Read-only use of figure3_v16b, cartoon, figure2 and
figure3_v17_drafts; writes only the files draw() is asked for.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import to_rgb, LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from pcfc.plotting import figure3_v17_drafts as V17  # noqa: E402  data (collect), helpers
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402
from pcfc.plotting import pnas_style as P  # noqa: E402

V16, F2, FCART, RG = V17.V16, V17.F2, V17.FCART, V17.RG
it, rm, vdir, fmt_s, tw, check = V17.it, V17.rm, V17.vdir, V17.fmt_s, V17.tw, V17.check
fig_line, fig_rect = V17.fig_line, V17.fig_rect

VERSION = "v17b (2026-11-18): author's sketch; A red / B blue; Delta FC in PRGn"
W_PAGE = P.PAGE_W_MM
H_MAX = P.MAX_H_MM                  # 225 mm
PT_MIN, PT_TICK, PT_LAB, PT_TITLE, PT_LETTER = P.PT_MIN, P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_LETTER
PT_MATH = V17.PT_MATH               # 7 pt for text with sub- / superscripts (scripts 6.44 pt)
DPI = 600
INK = S.INK
COL = {"A": "#B24745", "B": "#4E79A7"}               # sign of v (paper-wide)
FC_HI, FC_LO = "#1B7837", "#762A83"                   # PRGn ends: FC higher / lower in ASD
PRGN = matplotlib.colormaps["PRGn"]                   # purple (low) -> white -> green (high)
GREY_W = "#7A7E83"                                    # mask between blocks: white -> this grey
OTHER_FILL, OTHER_ALPHA = "#C9CDD1", 0.30             # regions outside the assembly in A
DIRS = V17.DIRS
assert (COL["A"], COL["B"]) == (S.SIGN_POS, S.SIGN_NEG)

# plain anatomical names (Schaefer-100 label -> name), checked against the label and the parcel's vertex extent on
# the midthickness surface (10-90 % of vertices, MNI mm; see the design note)
PLAIN = {
    "7Networks_RH_Default_PCC_2": "R posterior cingulate",          # x 4..13, y -63..-40, z 20..40
    "7Networks_RH_Default_PFCm_2": "R medial prefrontal",           # x 6..20, y 21..61, z 21..60
    "7Networks_RH_DorsAttn_Post_1": "R occipitotemporal",           # x 42..57, y -74..-53, z 2..29
    "7Networks_RH_SomMot_1": "R superior temporal",                 # x 38..66, y -32..-4, z -3..20 (superior temporal plane)
    "7Networks_LH_Default_PFC_1": "L lateral orbitofrontal",        # x -40..-27, y 15..29, z -18..-1
    "7Networks_LH_Default_PCC_1": "L posterior cingulate",          # x -19..-5, y -63..-46, z 3..21
    "7Networks_RH_SalVentAttn_Med_2": "R medial frontal",           # x 5..13, y -7..13, z 37..68 (SMA / mid-cingulate)
    "7Networks_LH_SalVentAttn_PFCl_1": "L lateral prefrontal",      # x -36..-22, y 31..51, z 19..37
    "7Networks_LH_SalVentAttn_FrOper_2": "L frontal operculum",      # x -45..-30, y -2..25, z 1..14
    "7Networks_RH_SomMot_7": "R postcentral",                       # x 22..36, y -43..-34, z 52..69
    "7Networks_RH_SomMot_8": "R paracentral",                       # x 5..21, y -40..-14, z 51..74
    "7Networks_LH_SomMot_1": "L superior temporal",                 # x -64..-40, y -39..-9, z 0..18
    # ranks 4-6 of each assembly (used when a stronger region is hidden in all three views)
    "7Networks_RH_Default_Temp_2": "R anterior temporal",           # x 43..58, y -9..16, z -25..-8
    "7Networks_RH_Default_Temp_3": "R middle temporal",             # x 46..64, y -38..-16, z -9..5
    "7Networks_RH_SalVentAttn_TempOccPar_1": "R temporoparietal",   # x 46..64, y -48..-37, z 8..22
    "7Networks_LH_Default_Temp_4": "L angular",                     # x -53..-39, y -75..-52, z 21..47
    "7Networks_LH_Cont_pCun_1": "L precuneus",                      # x -16..-5, y -75..-65, z 27..48
    "7Networks_RH_SalVentAttn_TempOccPar_2": "R supramarginal",     # x 49..64, y -34..-20, z 21..40
    "7Networks_RH_Cont_Par_1": "R inferior parietal",               # x 47..61, y -46..-36, z 30..48
    "7Networks_LH_Vis_1": "L parahippocampal",                      # x -34..-16, y -44..-24, z -23..-7
    "7Networks_RH_SomMot_4": "R ventral precentral",                # x 45..64, y -13..-1, z 21..39
    "7Networks_LH_SomMot_6": "L paracentral",                       # x -21..-4, y -40..-14, z 47..74
    "7Networks_LH_SomMot_4": "L ventral precentral",                # x -62..-42, y -17..-2, z 20..43
}
N_LAB, N_POOL = 3, 6                # labelled regions per box: the 3 strongest (by |v_i|) not hidden in all views

# ---- geometry (mm)
X_L = 1.0
HEAD = 3.4
GAP = 2.6                           # between panels
A_STRIP_W = 5.0
A_ARROW = 10.2                      # strip right edge -> box left edge (room for the v_i > 0 / v_i < 0 labels)
A_HALF = (W_PAGE - 2.0) / 2.0       # 88 mm per pattern
BRAIN_H = 16.2
BOX_PAD = (0.9, 0.7)
BOX_GAP = 2.6
B_ROW = 4.3
B_LAB_W = 33.0
C_MAT = 27.0
D_BRAIN_W = 33.0
LW_E_MAX = 1.7
NODE_PT2 = 8.0


# ====================================================================================== data
def read_threeterm(X):
    """Panel B: ASD - TD differences in pooled-SD units with 95% intervals, checked against the brief's values."""
    p = V16.REL_ROOT / "figures" / "data" / "assemblies" / "two_patterns" / "v2_threeterm_summary.csv"
    t = pd.read_csv(p)
    expect = {("max", "q"): 0.557, ("max", "Q_A"): -0.074, ("max", "Q_B"): -0.020, ("max", "r_AB"): -0.405,
              ("min", "q"): -0.348, ("min", "Q_A"): -0.096, ("min", "Q_B"): -0.111, ("min", "r_AB"): 0.156}
    out, rows = {}, []
    adj = X["D"]
    for (dn, q_), e in expect.items():
        r = t[(t.direction == dn) & (t.quantity == q_)]
        check(f"B17b_{dn}_{q_}_one_row", len(r) == 1)
        r = r.iloc[0]
        d, lo, hi = float(r.ASD_minus_TD_pooled_sd), float(r.ci95_low_pooled_sd), float(r.ci95_high_pooled_sd)
        check(f"B17b_{dn}_{q_}_eq_brief", round(d, 3) == e, value=d, expected=e)
        check(f"B17b_{dn}_{q_}_ci_brackets", lo <= d <= hi, lo=lo, hi=hi)
        check(f"B17b_{dn}_{q_}_n_eq_v16b", int(r.n_ASD) + int(r.n_TD) == adj["n_all"], n=int(r.n_ASD + r.n_TD))
        out[(dn, q_)] = (d, lo, hi)
        out["n"] = (int(r.n_ASD), int(r.n_TD))
        rows.append(dict(pattern=f"v_{dn}", panel="B (v17b)", framing="", quantity=f"{q_}_ASD_minus_TD_pooled_sd",
                         value=d, range_lo=lo, range_hi=hi, n_edges=np.nan, weighting="",
                         source=V16.rel(str(p)), note="held-out, covariate-adjusted; 95% participant bootstrap "
                                                      "interval (B = 2000), conditional on the 15 fitted models"))
    return out, rows, V16.rel(str(p))


def label_items(X, dn, st, n=N_POOL):
    """The n strongest regions of an assembly (by |v_i|), with plain names."""
    D, sm = X["D"], X["sm"]
    v = D[f"v_{dn}"]
    idx = np.nonzero(D[f"set_{dn}"] == st)[0]
    idx = idx[np.argsort(-np.abs(v[idx]), kind="stable")][:n]
    items = []
    for k in idx:
        lab = str(sm.label.iloc[k])
        check(f"A17b_name_for_{lab}", lab in PLAIN, label=lab)
        items.append(dict(node=int(k), label=lab, text=PLAIN[lab], v=float(v[k]),
                          mni=[float(sm.R.iloc[k]), float(sm.A.iloc[k]), float(sm.S.iloc[k])]))
    return items


# ====================================================================================== A: glass boxes
def depth(base, s):
    """Colour of an assembly region with relative weight s = |v_i| / max |v| (light tint -> full hue)."""
    return S.mix(S.tint(base, 0.78), base, float(np.clip(s, 0, 1)) ** 0.8)


class PlainBlock(FCART.GroupBlock):
    """v16b GroupBlock (three glass views, callouts in two lanes) with plain-text labels: no Yeo-7 swatch, no box."""
    TEXT_PT = PT_TICK
    TITLE_PT = PT_LAB
    SW = 0.0
    PADX = 0.3

    def draw_plain(self, fig, X, Y, colour, title):
        gp = self.gp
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
            for k_, p in enumerate(gp.nodes[vw]):
                vis = gp.vis[vw][k_]
                if vis.sum() < 4:
                    continue
                fc = gp.fills[vw][k_]
                if p in named:
                    lc, lw = S.shade(fc, 0.35), 0.7
                elif gp.pct[p] < FCART.LOOK["outline_min_pct"]:
                    continue
                else:
                    lc, lw = S.shade(fc, 0.2), FCART.LOOK["lw_parcel"]
                for cc in RG._contours(vis, gv, smooth=2, min_len=10):
                    ax.plot(cc[:, 0], cc[:, 1], color=lc, lw=lw, zorder=3.5 if p in named else 3,
                            solid_joinstyle="round")
            ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_aspect("auto"); ax.axis("off")
        S.text_mm(fig, X + 0.9, Y + self.line_h / 2.0 + 1.0, title, fontsize=self.TITLE_PT, fontweight="bold",
                  color=S.shade(colour, 0.15))
        for c in gp.callouts:
            S.text_mm(fig, X + c.x + self.PADX, Y + c.y + c.h / 2.0 + 0.8, c.text, fontsize=self.TEXT_PT, color=INK)
            (lx, ly), (axx, ayy) = c.lead
            fig_line(fig, [X + lx, X + axx], [Y + ly, Y + ayy], color=INK, lw=0.4, solid_capstyle="butt")
            F2.key_marker(fig, X + axx, Y + ayy, marker="o", ms=1.6, mfc=INK, mec="white", mew=0.3)


def build_blocks(X, width):
    """plan_group per (pattern, assembly): every region of the assembly painted, the rest light grey."""
    D, sm = X["D"], X["sm"]
    vref = X["v_ref"]
    blocks = {}
    for dn in DIRS:
        v = D[f"v_{dn}"]
        st = D[f"set_{dn}"]
        pct = sm[f"energy_pct_{dn}"].to_numpy(float)
        for stn in ("A", "B"):
            inset = [int(p) for p in np.nonzero(st == stn)[0]]
            others = [int(p) for p in np.nonzero(st != stn)[0]]
            items = label_items(X, dn, stn)
            named = [i_["node"] for i_ in items]
            short = {i_["node"]: i_["text"] for i_ in items}

            def fill(p, v=v, stn=stn):
                s = abs(v[p]) / vref
                return depth(COL[stn], s), 0.55 + 0.45 * s

            gp = FCART.plan_group(f"{stn}: {V17.WORDS[(dn, stn)]}", COL[stn], fill, inset, pct, named,
                                  FCART.GROUP_VIEWS, F2.RES, FCART.VMAX_PCT, ["#000000"] * 100, short,
                                  brain_h=BRAIN_H, hidden_mm2=FCART.HIDDEN_MM2, others=others, other_fill=OTHER_FILL,
                                  other_alpha=OTHER_ALPHA)
            # keep the N_LAB strongest regions that can be seen in at least one view (callouts follow `named`)
            hidden = [c.node - 1 for c in gp.callouts if c.hidden]
            gp.callouts = [c for c in gp.callouts if not c.hidden][:N_LAB]
            check(f"A17b_{dn}_{stn}_{N_LAB}_visible_labels", len(gp.callouts) == N_LAB, n=len(gp.callouts))
            kept = [c.node - 1 for c in gp.callouts]
            items = [i_ for i_ in items if i_["node"] in kept]
            for i_ in items:
                i_["skipped_hidden"] = [str(X["sm"].label.iloc[h]) for h in hidden]
            check(f"A17b_{dn}_{stn}_names_distinct", len({i_["text"] for i_ in items}) == len(items))
            b = PlainBlock(gp, width, BRAIN_H, 1.0, F2.RES, f"{stn}: {V17.WORDS[(dn, stn)]}")
            check(f"A17b_{dn}_{stn}_no_crossing_leaders", b.crossings == 0, n=b.crossings)
            blocks[(dn, stn)] = (b, items)
    return blocks


def strip(fig, x, y, w, h, v):
    """Slim vertical bar of the weights sorted from most positive (top) to most negative (bottom)."""
    vs = np.sort(v)[::-1]
    ax = S.ax_mm(fig, x, y, w, h)
    ax.barh(np.arange(len(vs)), vs, height=1.0, color=[COL["A"] if t > 0 else COL["B"] for t in vs], linewidth=0)
    lim = float(np.abs(vs).max()) * 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(len(vs) - 0.5, -0.5)
    ax.axvline(0.0, color=INK, lw=0.4)
    ax.axis("off")
    n_pos = int((vs > 0).sum())
    return n_pos


def arrow(ov, x0, y0, x1, y1):
    ov.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, shrinkA=0, shrinkB=0, mutation_scale=5.5))


def panel_a(fig, ov, y0, X, blocks, rep):
    V17.letter(fig, X_L, y0, 0, "Two assemblies per pattern")
    # |v_i| key (A red, B blue ramps), top right
    key_right = W_PAGE - 1.2
    ramp_w, ramp_h, ramp_gap = 14.0, 1.6, 0.5
    for n, stn in enumerate(("A", "B")):
        yy = y0 + 0.8 + n * (ramp_h + ramp_gap)
        ts = np.linspace(0, 1, 256)
        row = np.array([to_rgb(depth(COL[stn], t)) for t in ts])[None, :, :]
        ax = S.ax_mm(fig, key_right - ramp_w, yy, ramp_w, ramp_h)
        ax.imshow(row, aspect="auto", extent=(0, X["v_ref"], 0, 1), interpolation="bilinear")
        ax.set_xlim(0, X["v_ref"]); ax.set_yticks([])
        for sd in ax.spines.values():
            sd.set_visible(False)
        if n == 0:
            ax.set_xticks([])
        else:
            ax.set_xticks([0.0, 0.1, 0.2]); ax.set_xticklabels(["0", "0.1", "0.2"])
            ax.tick_params(axis="x", labelsize=PT_TICK, length=1.0, width=S.LW_TICK, pad=0.6)
            ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_linewidth(S.LW_TICK)
        S.text_mm(fig, key_right - ramp_w - 0.7, yy + ramp_h / 2.0 + 0.8, stn, fontsize=PT_TICK, ha="right",
                  color=S.MUTED)
    ymid = y0 + 0.8 + ramp_h + ramp_gap / 2.0
    x_abs = key_right - ramp_w - 0.7 - tw(fig, "A", PT_TICK) - 1.2
    S.text_mm(fig, x_abs, ymid + 1.0, V17.MATH["absv"], fontsize=PT_MATH, ha="right")
    x_oth = x_abs - tw(fig, V17.MATH["absv"], PT_MATH) - 4.0 - tw(fig, "other regions", PT_TICK) - 3.0
    fig_rect(fig, x_oth, ymid - 0.9, 2.4, 1.8, facecolor=OTHER_FILL, edgecolor="none")
    S.text_mm(fig, x_oth + 3.0, ymid + 0.8, "other regions", fontsize=PT_TICK, color=S.MUTED)
    yt = y0 + 4.6                                      # pattern titles
    bottoms = []
    rep["A"] = {}
    for n, dn in enumerate(DIRS):
        x0 = 1.0 + n * A_HALF
        S.text_mm(fig, x0 + 0.6, yt + 2.9, vdir(dn), fontsize=PT_TITLE)
        bx = x0 + A_STRIP_W + A_ARROW + 1.0
        by = yt + 4.4
        ys = {}
        for stn in ("A", "B"):
            b, items = blocks[(dn, stn)]
            fx, fy, fw, fh = bx - BOX_PAD[0], by - BOX_PAD[1], b.w + 2 * BOX_PAD[0], b.h + 2 * BOX_PAD[1]
            W_, H_ = S.size_mm(fig)
            fig.patches.append(FancyBboxPatch((fx / W_, 1 - (fy + fh) / H_), fw / W_, fh / H_,
                                              boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure,
                                              facecolor=S.tint(COL[stn], 0.95), edgecolor=COL[stn], lw=0.7, zorder=-5))
            b.draw_plain(fig, bx, by, COL[stn], f"{stn}: {V17.WORDS[(dn, stn)]}")
            ys[stn] = (fy, fy + fh)
            rep["A"][f"{dn}_{stn}"] = dict(box_mm=[round(fx, 2), round(fy, 2), round(fw, 2), round(fh, 2)],
                                           labels=[dict(text=c.text, node=c.node, view=c.view, lane=c.lane)
                                                   for c in b.gp.callouts])
            by = fy + fh + BOX_GAP + BOX_PAD[1]
        top, bot = ys["A"][0], ys["B"][1]
        n_pos = strip(fig, x0 + 0.6, top, A_STRIP_W, bot - top, X["D"][f"v_{dn}"])
        y_pos = top + (bot - top) * n_pos / 200.0
        y_neg = top + (bot - top) * (n_pos + 100) / 200.0
        sx1 = x0 + 0.6 + A_STRIP_W + 0.5
        for stn, ysrc, lab in (("A", y_pos, V17.MATH["vi_pos"].split(":")[0]),
                               ("B", y_neg, V17.MATH["vi_neg"].split(":")[0])):
            yb = (ys[stn][0] + ys[stn][1]) / 2.0
            ax1 = bx - BOX_PAD[0] - 0.3
            arrow(ov, sx1, ysrc, ax1, yb)
            S.text_mm(fig, (sx1 + ax1) / 2.0, min(ysrc, yb) - 1.0, lab, fontsize=PT_MATH, ha="center",
                      color=COL[stn])
        bottoms.append(ys["B"][1])
        rep["A"][f"{dn}_strip"] = dict(n_positive=n_pos, top=round(top, 2), bottom=round(bot, 2))
    return max(bottoms)


# ====================================================================================== B: dot-and-whisker
B_ROWS = (("Q_A", "A fluctuation", rf"${it('Q')}_{{{rm('A')}}}$", COL["A"], 16.0),
          ("Q_B", "B fluctuation", rf"${it('Q')}_{{{rm('B')}}}$", COL["B"], 16.0),
          ("r_AB", "A–B coordination", rf"${it('r')}_{{{rm('AB')}}}$", INK, 16.0),
          ("q", "PCFC", rf"${it('q')}$", INK, 30.0))


def panel_b(fig, y0, X, B, rep):
    V17.letter(fig, X_L, y0, 1, "Assembly-level differences")
    yt = y0 + 4.4
    xlim = (-0.7, 0.95)
    ax_w = (W_PAGE - 1.5 - (B_LAB_W + 3.0) - 6.0) / 2.0
    ys = [yt + 5.6 + k * B_ROW for k in range(len(B_ROWS))]
    for k, (q_, words, sym, col, _) in enumerate(B_ROWS):
        S.text_mm(fig, B_LAB_W + 1.0, ys[k] + 1.0, f"{words} ({sym})", fontsize=PT_MATH, ha="right")
    rep["B"] = {}
    for n, dn in enumerate(DIRS):
        ax_x = B_LAB_W + 3.0 + n * (ax_w + 6.0)
        S.text_mm(fig, ax_x + ax_w * (0 - xlim[0]) / (xlim[1] - xlim[0]), yt + 2.9, vdir(dn), fontsize=PT_TITLE,
                  ha="center")
        ax_y = yt + 3.6
        ax_h = (ys[-1] - ys[0]) + 4.0
        ax = S.ax_mm(fig, ax_x, ax_y, ax_w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(ax_y + ax_h, ax_y)                  # data y = page mm
        ax.axvline(0.0, color=S.MUTED, lw=0.5, zorder=1)
        printed = []
        for k, (q_, words, sym, col, ms) in enumerate(B_ROWS):
            d, lo, hi = B[(dn, q_)]
            yy = ys[k]
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.9 if q_ != "q" else 1.2, solid_capstyle="butt", zorder=3)
            ax.scatter([d], [yy], s=ms, color=col, edgecolors="white", linewidths=0.4, zorder=4)
            s_ = fmt_s(d)
            ax.text(xlim[1], yy, s_, ha="right", va="center", fontsize=PT_TICK, color=INK)
            printed.append(s_)
        ax.set_yticks([])
        ax.set_xticks([-0.5, 0.0, 0.5]); ax.set_xticklabels([fmt_s(-0.5, 1), "0", fmt_s(0.5, 1)])
        F2.clean_axis(ax, keep=("bottom",))
        ax.spines["bottom"].set_bounds(-0.6, 0.7)
        S.text_mm(fig, ax_x + ax_w * (0 - xlim[0]) / (xlim[1] - xlim[0]), ax_y + ax_h + 6.0, "ASD − TD (SD units)",
                  fontsize=PT_LAB, ha="center")
        rep["B"][dn] = printed
    return yt + 3.6 + (ys[-1] - ys[0]) + 4.0 + 6.8


# ====================================================================================== C: signed mask
def mask_image(v, nA):
    n = len(v)
    W = np.outer(v, v)
    wmax = float(np.abs(W).max())
    img = np.ones((n, n, 3))
    for a in range(n):
        for b in range(n):
            ia, ib = a < nA, b < nA
            base = COL["A"] if (ia and ib) else (COL["B"] if (not ia and not ib) else GREY_W)
            t = 0.10 + 0.90 * (abs(W[a, b]) / wmax) ** 0.5
            img[a, b] = to_rgb(S.mix("#FFFFFF", base, t))
    return img


def margins(fig, mx, my, size, nA, n, letters=True):
    k = size / n
    band = 1.1
    for stn, (a0, a1) in (("A", (0, nA)), ("B", (nA, n))):
        fig_rect(fig, mx + a0 * k, my - band - 0.3, (a1 - a0) * k, band, facecolor=COL[stn], edgecolor="none")
        fig_rect(fig, mx - band - 0.3, my + a0 * k, band, (a1 - a0) * k, facecolor=COL[stn], edgecolor="none")
        if letters:
            S.text_mm(fig, mx - band - 0.8, my + (a0 + a1) / 2.0 * k + 0.9, stn, fontsize=PT_TICK, ha="right",
                      fontweight="bold", color=COL[stn])


def matrix_axes(fig, mx, my, size, img_or_M, n, nA, cmap=None, lim=None):
    ax = S.ax_mm(fig, mx, my, size, size)
    if cmap is None:
        ax.imshow(img_or_M, interpolation="nearest", extent=(0, n, n, 0))
    else:
        cm = cmap.copy(); cm.set_bad("#FFFFFF")
        ax.imshow(np.ma.masked_invalid(img_or_M), cmap=cm, vmin=-lim, vmax=lim, interpolation="nearest",
                  extent=(0, n, n, 0))
    ax.axhline(nA, color=INK, lw=0.45); ax.axvline(nA, color=INK, lw=0.45)
    ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_edgecolor(INK)
    return ax


CELL_POS = {("within", "higher"): 0.0, ("within", "lower"): 1.0, ("between", "higher"): 2.5,
            ("between", "lower"): 3.5, "net": 5.0}


def cell_bars(fig, x, y, w, h, X, dn, ylim, ylabel):
    D = X["D"]
    S.text_mm(fig, x + 9.0 + (w - 9.0) / 2.0, y + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
    ax_x, ax_y, ax_w = x + 9.0, y + 4.4, w - 9.0
    ax = S.ax_mm(fig, ax_x, ax_y, ax_w, h)
    ax.set_xlim(-0.6, 5.6); ax.set_ylim(*ylim)
    ax.axhline(0.0, color=INK, lw=S.LW_TICK, zorder=4)
    off = 0.7 / (h / (ylim[1] - ylim[0]))
    items = [(k_, D[f"cells_{dn}"][k_]) for k_ in (("within", "higher"), ("within", "lower"), ("between", "higher"),
                                                   ("between", "lower"))]
    dq, dq_lo, dq_hi = D[f"dq_{dn}"]
    items.append(("net", (dq, dq_lo, dq_hi, np.nan)))
    printed = []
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
        printed.append(s_)
    ticks = [t for t in (-0.5, 0.0, 0.5) if ylim[0] <= t <= ylim[1]]
    ax.set_yticks(ticks); ax.set_yticklabels([fmt_s(t, 1) if t else "0" for t in ticks]); ax.set_xticks([])
    F2.clean_axis(ax, keep=("left",))
    if ylabel:
        S.rot_text_mm(fig, x + 1.6, ax_y + h / 2.0, V17.MATH["contrib"], fontsize=PT_MATH)

    def xmm(p_):
        return ax_x + (p_ + 0.6) / 6.2 * ax_w
    y1 = ax_y + h + 2.8
    # sign of a contribution = bar direction: small grey notes just outside the two ends of the value axis
    S.text_mm(fig, ax_x + 1.6, ax_y - 0.7, rf"raises ${it('q')}$", fontsize=PT_MATH, color=S.MUTED, ha="right")
    S.text_mm(fig, ax_x + 1.6, y1, rf"lowers ${it('q')}$", fontsize=PT_MATH, color=S.MUTED, ha="right")
    for g_, a_, b_ in (("Within", "assembly", ("within",)), ("Between", "assemblies", ("between",))):
        xc = (xmm(CELL_POS[(b_[0], "higher")]) + xmm(CELL_POS[(b_[0], "lower")])) / 2.0
        S.text_mm(fig, xc, y1, g_, fontsize=PT_TICK, ha="center")
        S.text_mm(fig, xc, y1 + 2.6, a_, fontsize=PT_TICK, ha="center")
    S.text_mm(fig, xmm(CELL_POS["net"]), y1, "Net", fontsize=PT_TICK, ha="center")
    S.text_mm(fig, xmm(CELL_POS["net"]), y1 + 2.9, V17.MATH["dq"], fontsize=PT_MATH, ha="center")
    return y1 + 3.6, printed


def panel_c(fig, ov, y0, X, rep):
    V17.letter(fig, X_L, y0, 2, "Pattern as a signed mask")
    eq = (rf"$\Delta {it('q')} = \Sigma_{{{it('i')}<{it('j')}}}\, 2\,{it('W')}_{{{it('ij')}}}\,"
          rf"\Delta{rm('FC')}_{{{it('ij')}}}$")
    S.text_mm(fig, 50.0, y0 + HEAD - 0.2, eq, fontsize=PT_LAB)
    # key (bars, matrix sign, D edges): FC higher / lower in ASD
    k = F2.KeyRow(fig, fontsize=PT_LAB)
    k.add("rect", "FC higher in ASD", gap=3.0, w=2.2, h=1.8, style=dict(facecolor=FC_HI, edgecolor="none"))
    k.add("rect", "FC lower in ASD", gap=0.0, w=2.2, h=1.8, style=dict(facecolor=FC_LO, edgecolor="none"))
    k_right, k_out = k.draw(W_PAGE - 1.0 - k.width(), y0 + HEAD - 1.0)
    yt = y0 + 4.4
    dn = "max"
    order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
    n = len(order)
    lim = X["dfc_lim"]
    mx1, my = 6.4, yt + 5.6
    S.text_mm(fig, mx1 + C_MAT / 2.0, yt + 2.9, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    matrix_axes(fig, mx1, my, C_MAT, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=PRGN, lim=lim)
    margins(fig, mx1, my, C_MAT, nA, n)
    cb = S.hcolorbar(fig, mx1 + 2.0, my + C_MAT + 1.6, C_MAT - 4.0, 1.1, PRGN, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)])
    cb.ax.tick_params(labelsize=PT_TICK)
    from matplotlib.patches import Circle                       # element-wise product sign, drawn (not a glyph)
    ox, oy = mx1 + C_MAT + 3.0, my + C_MAT / 2.0
    ov.add_patch(Circle((ox, oy), 1.25, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
    ov.add_patch(Circle((ox, oy), 0.3, facecolor=INK, edgecolor="none", zorder=6))
    mx2 = mx1 + C_MAT + 6.0
    v_o = X["D"][f"v_{dn}"][order]
    S.text_mm(fig, mx2 + C_MAT / 2.0, yt + 2.9, "Mask " + V17.MATH["W"] + ", " + vdir(dn), fontsize=PT_MATH,
              ha="center")
    matrix_axes(fig, mx2, my, C_MAT, mask_image(v_o, nA), n, nA)
    margins(fig, mx2, my, C_MAT, nA, n, letters=False)
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    kk = C_MAT / n
    for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                      ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
        S.text_mm(fig, mx2 + (c0 + c1) / 2.0 * kk, my + (r0 + r1) / 2.0 * kk + 1.5, mark, fontsize=10.0,
                  fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
    ax_ = mx2 + C_MAT + 1.4
    arrow(ov, ax_, my + C_MAT / 2.0, ax_ + 5.0, my + C_MAT / 2.0)
    # bars of both patterns
    vals = []
    for d_ in DIRS:
        for (m_, lo_, hi_, _) in X["D"][f"cells_{d_}"].values():
            vals += [m_, lo_, hi_]
        vals += list(X["D"][f"dq_{d_}"])
    pad = 0.2
    ylim = (float(np.floor((min(vals) - pad) / 0.05) * 0.05), float(np.ceil((max(vals) + pad) / 0.05) * 0.05))
    bx0 = ax_ + 6.6
    bw = (W_PAGE - 1.0 - bx0 - 2.0) / 2.0
    h_bars = 24.0
    ends = []
    rep["C"] = dict(ylim=list(ylim), lim=lim, key=k_out)
    for n_, d_ in enumerate(DIRS):
        yb, rep["C"][d_] = cell_bars(fig, bx0 + n_ * (bw + 2.0), yt, bw, h_bars, X, d_, ylim, ylabel=(n_ == 0))
        ends.append(yb)
    return max(max(ends), my + C_MAT + 1.6 + 1.1 + 3.6)


# ====================================================================================== D: selected connections
def brain(fig, x, y, w, X, dn, rel, xy, cscale):
    D = X["D"]
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    tt = D[f"top_{dn}"]
    rows = tt[tt.set_relation == rel]
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HI if r.delta_fc_pooled > 0 else FC_LO,
                lw=LW_E_MAX * abs(float(r.C_pooled)) / cscale, alpha=0.9, solid_capstyle="round", zorder=4,
                clip_on=False)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    st = D[f"set_{dn}"]
    if len(act):
        ax.scatter(xy[act, 0], xy[act, 1], s=NODE_PT2 * (w / 33.0) ** 2, c=[COL[st[k]] for k in act],
                   edgecolors="white", linewidths=0.4, zorder=6, clip_on=False)
    S.text_mm(fig, x + 0.4, y + 3.0, "L", fontsize=PT_TICK, color=S.MUTED)
    S.text_mm(fig, x + w - 0.4, y + 3.0, "R", fontsize=PT_TICK, color=S.MUTED, ha="right")
    return y + h, len(rows)


def panel_d(fig, y0, X, rep):
    V17.letter(fig, X_L, y0, 3, "Connections selected by the mask")
    xy = G.project(X["at"].xyz, "dorsal")
    cscale = X["cscale"]
    yt = y0 + 4.4
    gap_in, gap_mid = 2.0, 8.0
    total = 4 * D_BRAIN_W + 2 * gap_in + gap_mid
    x0 = (W_PAGE - total) / 2.0
    ends, rep["D"] = [], {}
    for n, dn in enumerate(DIRS):
        gx = x0 + n * (2 * D_BRAIN_W + gap_in + gap_mid)
        S.text_mm(fig, gx + D_BRAIN_W + gap_in / 2.0, yt + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
        for m, rel in enumerate(("between", "within")):
            bx = gx + m * (D_BRAIN_W + gap_in)
            cnt = X["D"][f"counts_{dn}"][rel]["n"]
            hdr = f"{'Between assemblies' if rel == 'between' else 'Within assembly'} ({cnt})"
            S.text_mm(fig, bx + D_BRAIN_W / 2.0, yt + 6.2, hdr, fontsize=PT_TICK, ha="center")
            yb, n_drawn = brain(fig, bx, yt + 7.2, D_BRAIN_W, X, dn, rel, xy, cscale)
            check(f"D17b_{dn}_{rel}_drawn_eq_count", n_drawn == cnt, drawn=n_drawn, count=cnt)
            rep["D"][f"{dn}_{rel}"] = hdr
            ends.append(yb)
    return max(ends)


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem="Figure3_v17b", log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = read_threeterm(X)
    log(f"  data: {len(V17.CHECKS)} checks + {X['n_v16b_checks']} v16b checks ({round(time.time() - t0, 1)} s)")
    blocks = build_blocks(X, A_HALF - A_STRIP_W - A_ARROW - 1.0 - 2 * BOX_PAD[0] - 1.0)
    log(f"  glass blocks: {round(time.time() - t0, 1)} s")
    # heights: A = title + pattern titles + two boxes; others fixed
    bh = max(b.h for b, _ in blocks.values())
    a_h = 4.6 + 4.4 + 2 * (bh + 2 * BOX_PAD[1]) + BOX_GAP
    b_h = 4.4 + 3.6 + 3 * B_ROW + 4.0 + 6.8
    c_h = max(4.4 + 4.4 + 24.0 + 2.8 + 3.6, 4.4 + 5.6 + C_MAT + 1.6 + 1.1 + 3.6) + 0.5   # bars | matrix + colour bar
    d_h = 4.4 + 7.2 + D_BRAIN_W * G.view_aspect("dorsal")
    Ly = {"A": 1.0}
    Ly["B"] = Ly["A"] + a_h + GAP
    Ly["C"] = Ly["B"] + b_h + GAP
    Ly["D"] = Ly["C"] + c_h + GAP + 1.0
    H = float(np.ceil(Ly["D"] + d_h + 1.5))
    check("v17b_page_height_le_225", H <= H_MAX, H=H)
    fig = S.new_figure(W_PAGE, H)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
    _mathtext.SHRINK_FACTOR = V17.SCRIPT_SHRINK
    _mathtext.GROW_FACTOR = 1.0 / V17.SCRIPT_SHRINK
    V17.SC0.arial_math_metrics()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, colours=dict(assembly_A=COL["A"], assembly_B=COL["B"], fc_higher=FC_HI, fc_lower=FC_LO,
                                             matrices="ColorBrewer PRGn (matplotlib 'PRGn')", mask_between=GREY_W,
                                             other_regions=f"{OTHER_FILL} at opacity {OTHER_ALPHA}"),
               layout_y=Ly)
    ya = panel_a(fig, ov, Ly["A"], X, blocks, rep)
    check("v17b_A_fits", ya <= Ly["B"] - 0.6, a_end=round(ya, 2), b=round(Ly["B"], 2))
    yb = panel_b(fig, Ly["B"], X, B, rep)
    check("v17b_B_fits", yb <= Ly["C"] - 0.6, b_end=round(yb, 2), c=round(Ly["C"], 2))
    yc = panel_c(fig, ov, Ly["C"], X, rep)
    check("v17b_C_fits", yc <= Ly["D"] - 0.6, c_end=round(yc, 2), d=round(Ly["D"], 2))
    yd = panel_d(fig, Ly["D"], X, rep)
    check("v17b_content_inside_page", yd <= H - 0.5, bottom=round(yd, 2), H=H)
    lay = S.layout_check(fig)
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    eff = [t.get_fontsize() * (V17.SCRIPT_SHRINK if V17.has_script(t.get_text()) else 1.0) for t in texts]
    lay["min_font_pt"] = float(min(t.get_fontsize() for t in texts))
    lay["min_script_pt"] = float(min(eff))
    lay["below_6pt"] = sorted({t.get_text().strip()[:40] for t, e in zip(texts, eff) if e < PT_MIN - 1e-6})
    lay["text_over_images"] = V17.text_over_images(fig)
    check("v17b_no_text_below_6pt", not lay["below_6pt"], below=lay["below_6pt"][:5])
    check("v17b_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=DPI)
    plt.close(fig)
    rep.update(page_mm=[W_PAGE, H], content_bottom_mm=round(yd, 2), layout=lay, paths=paths,
               seconds=round(time.time() - t0, 1), B_n=B["n"],
               B_values={f"{k[0]}_{k[1]}": v for k, v in B.items() if k != "n"},
               B_source=b_src, labels={f"{dn}_{st}": items for (dn, st), (_, items) in blocks.items()})
    log(f"  {stem}: {W_PAGE} x {H} mm, min font {lay['min_font_pt']} pt (scripts {lay['min_script_pt']:.2f} pt), "
        f"{rep['seconds']} s")
    return dict(X=X, report=rep, rows_B=rows_B, checks=dict(V17.CHECKS))
