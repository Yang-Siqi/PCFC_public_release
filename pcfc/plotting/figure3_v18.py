"""Figure 3, v18 (2026-11-18): two columns, "dynamics" on the left (A, B, C) and "FC" on the right (D, E, F).

Left column (dynamics: regional activity weighted and summed into collective signals)
  A  Schematic, regional activity -> collective signal.  One lateral glass view of v_max, every region shaded red
     (v_i > 0) / blue (v_i < 0) with colour depth and opacity ~ |v_i| (the v17b renderer: cartoon.plan_group with
     figure3_v17b.depth); the sorted weights as a horizontal bar (largest positive, red, at the left; most negative,
     blue, at the right; bars up for v_i > 0, down for v_i < 0); a red trace y_A(t) above the red end and a blue trace
     y_B(t) above the blue end; below, the black trace y(t) = y_A(t) - y_B(t).  The traces are synthetic and
     deterministic (a shared slow component plus small independent parts, fixed seed), drawn on one vertical scale,
     so the black trace is visibly smaller; no data values.  Text: y_A, y_B, y and q = Var[y(t)] = Q_A + Q_B - 2K_AB.
  B  Assembly-level differences: the v17c forest plot (held-out ASD - TD in pooled-SD units with 95% intervals;
     Q_A red, Q_B blue, r_AB and q black; one x range per pattern; value column), v_max above v_min.
  C  Two assemblies per pattern: the v17c panel A, tinted version (the author's main), v_max above v_min; the
     assembly-tint swatches on the title line and the Yeo-7 key under it, once.
Right column (FC: the same pattern seen as a weighting of connections)
  D  Schematic: the same lateral v_max view, a node-link diagram (assembly A red, B blue; within-assembly edges solid,
     between-assembly edges dashed), q = sum_ij v_i v_j FC_ij and the sign rule.
  E  Pattern-weighted FC changes: the v17c panel C without the contribution bars (Delta FC (.) W = v v^T ->
     constrained Delta FC; 40 largest |C_ij| circled; colour bars; FC higher / lower key).
  F  Hyper FC vs hypo FC: the 40 circled connections of E (= the v17c panel D selection) split by the sign of Delta FC
     on dorsal glass brains (column 1 Delta FC > 0, orange; column 2 Delta FC < 0, purple), rows v_max / v_min; a
     brain that mixes within- and between-assembly connections draws the between ones dashed.  Counts and the
     effect on q under each brain are computed from the top-40 table (C_ij sign), not assumed.
Dropped from v17c: circular layouts, contribution bars.  No segregation / integration index.

Variant v18b (draw(variant="v18b"), the author's review of v18): C uses the untinted (glass) assemblies of
Figure3_v17c.png; F selects, per pattern and per sign of Delta FC, the N_PER_SIGN connections with the largest |C_ij|
(the same C_ij) and makes no within / between split anywhere (no dashes, no within / between words); under each
brain how many of its connections raise / lower q and their summed C_ij; the row footnote is recomputed for those 40;
E circles exactly the connections drawn in F, key "connections shown in F".

Variant v18c (draw(variant="v18c"), the author, 11-18): v18b with three changes in F only: nodes filled with their
Yeo-7 house colour (cartoon.NET_COLOUR, the colours of the C key; size ~ |v_i| and thin white outline as before; no
assembly colour in F); title "Hyper and hypo FC act together" (six words, allowed for this title only); legend: a
compact Yeo-7 key replaces "Assembly A / B" (fallback text "node color, Yeo-7 network (as in C)" if it does not fit).

Colours: assembly A #B24745 / B #4E79A7 (assemblies only); orange #E66101 / purple #5E3C99 (sign of Delta FC only);
Yeo-7 house colours (networks only).  Text: Arial, regular >= 6.5 pt, labels with scripts >= 7 pt, printed scripts
>= 6 pt (labels with second-level scripts are set at 7.5 pt: 7.5 x 0.92^2 = 6.35 pt).

Data: figure3_v17c.collect (which runs the v17 / v16b data checks) and figure3_v17b.read_threeterm, read-only;
group-level tables only.  Read-only use of figure3_v17c / v17b / v17_drafts / v16b / cartoon / figure2.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from pcfc.plotting import figure3_v17c as V17C  # noqa: E402  collect, blocks, matrices, text report
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402
from pcfc.plotting import pnas_style as P  # noqa: E402

V17B, V17 = V17C.V17B, V17C.V17
V16, F2, FCART, RG = V17C.V16, V17C.F2, V17C.FCART, V17C.RG
it, rm, vdir, fmt_s, tw, check = V17.it, V17.rm, V17.vdir, V17.fmt_s, V17.tw, V17.check

VERSION = "v18 (2026-11-18): two columns, dynamics (A-C) and FC (D-F)"
W_PAGE = P.PAGE_W_MM                # 178 mm
H_LIMIT = 220.0                     # asked for this figure (aim about 210 mm; PNAS maximum 225 mm)
PT_TICK, PT_LAB, PT_TITLE, PT_LETTER = P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_LETTER
PT_REG_MIN = 6.5                    # smallest regular text
PT_MATH = V17.PT_MATH               # 7 pt: labels with one level of scripts (scripts print at 6.44 pt)
PT_MATH2 = 7.5                      # labels with a script inside a script (printed 7.5 x 0.92^2 = 6.35 pt)
SCRIPT_SHRINK = V17.SCRIPT_SHRINK   # 0.92 (house rule)
PT_SCRIPT_MIN = 6.0                 # smallest printed sub- / superscript
DPI = 600
INK = S.INK
DIRS = ("max", "min")
COL = V17C.COL                      # assemblies only
FC_HI, FC_LO = V17C.FC_HI, V17C.FC_LO
PUOR = V17C.PUOR
HEAD = V17.HEAD                     # title baseline 3.2 mm below the letter top
GAP = 2.4                           # content of one panel -> next panel letter (same column)
N_TOP = V17C.N_TOP                  # 40

LX, RX = 1.0, 90.0                  # panel letters: left / right column
L_RIGHT = 88.0                      # left column: content right edge
R_RIGHT = W_PAGE - 1.0              # right column: content right edge (page margin 1 mm)
MARGIN_MIN = 1.0

# ---- A / D schematics (mm, below the letter top)
SCH_VIEW = "L_lateral"
SCH_BRAIN_H = 18.5
SCH_LAB_DY = 7.0                    # "v_max" above the brain (baseline)
SCH_BRAIN_DY = 8.7                  # brain top
A_BRAIN_X = 1.6
A_BAR_X0, A_BAR_X1 = 29.4, 87.5     # sorted weight bar
A_BAR_DY, A_BAR_H = 16.6, 6.0
A_TR_W, A_TR_H = 23.0, 6.0          # every trace box (one time axis, one vertical scale)
A_TR_DY = 9.6                       # red / blue traces top
A_Y_DY = 24.0                       # black trace top
A_Y_XC = 54.0                       # black trace centre
A_Q_DY = 33.6                       # q formula baseline
TR_SEED = 20261118
D_NET_GAP, D_NET_W = 2.4, 27.0      # brain -> node-link diagram, its width
D_KEY_GAP = 2.6                     # diagram -> legend block
EDGE_GREY = "#6E6E6E"               # schematic edges (no data colour)

# ---- B (forest plot, stacked)
B_LAB_X = 28.6                      # row labels end here
B_AX_X0, B_AX_X1 = 30.6, 87.6       # axes (value column inside, right-aligned at the axis right end)
B_PAD_L, B_GAP_V = 1.5, 3.0         # left pad before the spine; spine end -> value column
B_TOP = 4.4                         # first block top below the letter top
B_ROW = 3.6
B_BLK = 26.4                        # one pattern block (title, four rows, axis, x label)
B_SPEC = {"max": dict(spine=(-0.6, 0.7), ticks=(-0.5, 0.0, 0.5)),
          "min": dict(spine=(-0.5, 0.3), ticks=(-0.4, -0.2, 0.0, 0.2))}
B_ROWS = V17B.B_ROWS

# ---- C (assemblies, stacked; v17c geometry)
C_BRAIN_H = 18.0                    # v17c: 17.0
C_KEY_DY = 7.0                      # Yeo-7 key glyph centre below the letter top
C_BOX_DY = 9.2                      # first box top below the letter top
C_PAT_GAP = 3.2                     # v_max box B -> v_min box A
BOX_PAD = V17C.BOX_PAD
ROW_GAP_A = V17C.ROW_GAP_A

# ---- E (matrices, v17c panel C without the bars)
E_M = 21.0                          # matrix side
E_MX1 = 100.8                       # first matrix left edge
E_OP, E_AR = 5.6, 6.6               # matrix 1 -> 2 (product sign), matrix 2 -> 3 (arrow)
E_KEY_DY = 6.9                      # key glyph centre line
E_HDR = 11.2                        # column headers baseline
E_TOP = 13.8                        # row-1 matrix top
E_ROW_GAP = 4.2
E_CB_DY, E_CB_H = 2.2, 1.1
MARK_MS, MARK_MEW = V17C.MARK_MS, V17C.MARK_MEW

# ---- F (hyper / hypo brains)
F_LBL_W = 12.5                      # row-label column (pattern, footnote), at least
F_GAP = 3.2                         # between the two brains
F_HDR_DY = 7.4                      # column headers baseline
F_BRAIN_DY = 8.8                    # first brain top
F_LAB_DY0 = 3.2                     # brain bottom -> first label baseline
F_LAB_LN = 3.0                      # label line pitch
F_LAB_DESC = 0.9
F_ROW_GAP = 2.0
F_KEY_DY = 3.8                      # last label baseline -> legend line 1 centre
F_KEY_LN = 3.3
F_KEY_DESC = 1.4
F_GLYPH = 4.0                       # line glyph before a label
DASH_ON, DASH_OFF = 2.6, 1.5        # pt, between-assembly edges in a mixed brain
LW_E0, LW_E1, EDGE_ALPHA = V17C.LW_E0, V17C.LW_E1, V17C.EDGE_ALPHA
NODE_EW = V17C.NODE_EW
EXPECTED_F = {"max": {"hyper": {"within": 5}, "hypo": {"between": 35}},
              "min": {"hyper": {"between": 7}, "hypo": {"within": 31, "between": 2}}}

# ---- variants: v18 (tinted C; F = the v17c top 40 split by sign and within / between) and v18b (author, 11-18:
#      untinted C; F = per sign of Delta FC the N_PER_SIGN largest |C_ij|, no within / between anywhere; E circles =
#      exactly the F connections); v18c (author, 11-18): v18b with F nodes in their Yeo-7 house colour (no assembly
#      colour in F), F title "Hyper and hypo FC act together", Yeo-7 key in F's legend instead of Assembly A / B
VARIANTS = {"v18": dict(stem="Figure3_v18", tint=True, f_select="top40"),
            "v18b": dict(stem="Figure3_v18b", tint=False, f_select="per_sign"),
            "v18c": dict(stem="Figure3_v18c", tint=False, f_select="per_sign", f_nodes="yeo7",
                         f_title="Hyper and hypo FC act together")}
N_PER_SIGN = 20
F_TITLE_MAX_WORDS = 6               # v18c: the author's F title has six words (house rule 2-5 elsewhere)
F_NODE_TEXT = "node color, Yeo-7 network (as in C)"   # v18c legend fallback when the Yeo-7 key does not fit

ARROW = {True: "↑", False: "↓"}      # up / down
RARR = "→"


def _v(i="i"):
    return rf"{it('v')}_{{{it(i)}}}"


MATH = {
    "yA": (rf"${it('y')}_{{{rm('A')}}}({it('t')}) = \Sigma_{{{_v()}>0}}\,{_v()}\,{it('x')}_{{{it('i')}}}"
           rf"({it('t')})$"),
    "yB": (rf"${it('y')}_{{{rm('B')}}}({it('t')}) = \Sigma_{{{_v()}<0}}\,|{_v()}|\,{it('x')}_{{{it('i')}}}"
           rf"({it('t')})$"),
    "y": rf"${it('y')}({it('t')}) = {it('y')}_{{{rm('A')}}} - {it('y')}_{{{rm('B')}}}$",
    "q": (rf"${it('q')} = \mathrm{{Var}}[{it('y')}({it('t')})] = {it('Q')}_{{{rm('A')}}} + {it('Q')}_{{{rm('B')}}}"
          rf" - 2{it('K')}_{{{rm('AB')}}}$"),
    "qFC": rf"${it('q')} = \Sigma_{{{it('ij')}}}\,{_v('i')}{_v('j')}\,{rm('FC')}_{{{it('ij')}}}$",
    "within": rf"within: ${_v('i')}{_v('j')} > 0$",
    "between": rf"between: ${_v('i')}{_v('j')} < 0$",
    "dq": (rf"$\Delta {it('q')} = \Sigma_{{{it('i')}<{it('j')}}}\, 2\,{it('W')}_{{{it('ij')}}}\,"
           rf"\Delta{rm('FC')}_{{{it('ij')}}}$"),
    "Cij": rf"$|{it('C')}_{{{it('ij')}}}|$",
}


def rule(fc_up: bool, q_up: bool) -> str:
    return f"FC {ARROW[fc_up]} {RARR} ${it('q')}$ {ARROW[q_up]}"


# ====================================================================================== text checks
def _scan(s, i, lvl, out):
    n = len(s)
    while i < n:
        c = s[i]
        if c == "}":
            return i + 1
        if c in "_^":
            out[0] = max(out[0], lvl + 1)
            i += 1
            if i < n and s[i] == "{":
                i = _scan(s, i + 1, lvl + 1, out)
            elif i < n and s[i] == "\\":
                j = i + 1
                while j < n and s[j].isalpha():
                    j += 1
                i = j
            else:
                i += 1
            continue
        if c == "{":
            i = _scan(s, i + 1, lvl, out)
            continue
        i += 1
    return i


def script_depth(s: str) -> int:
    """Deepest sub- / superscript level of the mathtext parts of s (0 = none)."""
    out = [0]
    for seg in s.split("$")[1::2]:
        _scan(seg, 0, 0, out)
    return out[0]


def text_report(fig):
    """v17c report (overlaps, off the page, over images, margins) + printed size of the deepest scripts."""
    lay = V17C.text_report(fig)
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    eff = []
    for t in texts:
        d = script_depth(t.get_text())
        if d:
            eff.append((t.get_fontsize() * SCRIPT_SHRINK ** d, d, t.get_text().strip()[:40]))
    lay["max_script_depth"] = max((d for _, d, _ in eff), default=0)
    lay["min_printed_script_pt"] = round(min((e for e, _, _ in eff), default=np.nan), 3)
    lay["min_printed_script_text"] = min(eff)[2] if eff else ""
    lay["scripts_below_6pt"] = sorted({s for e, _, s in eff if e < PT_SCRIPT_MIN - 1e-6})
    return lay


# ====================================================================================== A / D: schematic brain
def schematic_plan(X, dn="max", view=SCH_VIEW):
    """All 100 regions of the pattern painted (v17b colours: red v_i > 0, blue v_i < 0, depth / opacity ~ |v_i|)."""
    D, sm = X["D"], X["sm"]
    v = D[f"v_{dn}"]
    vref = X["v_ref"]
    pct = sm[f"energy_pct_{dn}"].to_numpy(float)
    check(f"v18_sch_{dn}_set_is_sign", bool(np.all((D[f"set_{dn}"] == "A") == (v > 0))))

    def fill(p):
        s = abs(v[p]) / vref
        return V17B.depth(COL["A"] if v[p] > 0 else COL["B"], s), 0.55 + 0.45 * s

    gp = FCART.plan_group(f"v_{dn}", INK, fill, list(range(len(v))), pct, [], (view,), F2.RES, FCART.VMAX_PCT,
                          ["#000000"] * len(v), {}, brain_h=SCH_BRAIN_H)
    hemi = "L" if view.startswith("L") else "R"
    idx = np.arange(50) if hemi == "L" else np.arange(50, 100)
    gp.log["n_regions_in_view"] = len(gp.nodes[view])
    gp.log["n_pos_in_hemisphere"] = int((v[idx] > 0).sum())
    gp.log["n_neg_in_hemisphere"] = int((v[idx] < 0).sum())
    check(f"v18_sch_{dn}_{view}_50_regions", len(gp.nodes[view]) == 50, n=len(gp.nodes[view]))
    return gp


def draw_glass(fig, gp, view, x, y, h):
    """One glass view of the plan (image, silhouette, outlines of the parcels with >= 0.5 % of v^2); returns width."""
    gv = FCART.glass_view(view, F2.RES)
    e = gv["extent"]
    w = h * (e[1] - e[0]) / (e[3] - e[2])
    ax = S.ax_mm(fig, x, y, w, h)
    ax.imshow(gp.images[view], extent=e, origin="upper", interpolation="bilinear", zorder=1)
    for cc in gv["contours"]:
        ax.plot(cc[:, 0], cc[:, 1], color=S.BRAIN_OUTLINE, lw=RG.LW_SILHOUETTE, zorder=2, solid_joinstyle="round")
    for k_, p in enumerate(gp.nodes[view]):
        vis = gp.vis[view][k_]
        if vis.sum() < 4 or gp.pct[p] < FCART.LOOK["outline_min_pct"]:
            continue
        lc = S.shade(gp.fills[view][k_], 0.2)
        for cc in RG._contours(vis, gv, smooth=2, min_len=10):
            ax.plot(cc[:, 0], cc[:, 1], color=lc, lw=FCART.LOOK["lw_parcel"], zorder=3, solid_joinstyle="round")
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_aspect("auto"); ax.axis("off")
    return w


def hstrip(fig, x, y, w, h, v):
    """Horizontal bar of the weights sorted from most positive (left, red, up) to most negative (right, blue, down)."""
    vs = np.sort(v)[::-1]
    ax = S.ax_mm(fig, x, y, w, h)
    ax.bar(np.arange(len(vs)), vs, width=1.0, color=[COL["A"] if t > 0 else COL["B"] for t in vs], linewidth=0)
    lim = float(np.abs(vs).max()) * 1.05
    ax.set_ylim(-lim, lim); ax.set_xlim(-0.5, len(vs) - 0.5)
    ax.axhline(0.0, color=INK, lw=0.4)
    ax.axis("off")
    return int((vs > 0).sum())


def traces(n=420):
    """Deterministic synthetic traces: y_A and y_B share a slow component plus small independent parts."""
    t = np.linspace(0.0, 1.0, n)
    slow = np.sin(2 * np.pi * 2.5 * t + 0.5) + 0.45 * np.sin(2 * np.pi * 4.6 * t + 2.0)
    rng = np.random.default_rng(TR_SEED)

    def part(sig):
        e = gaussian_filter1d(rng.standard_normal(n), sig)
        return e / e.std()

    eA = 0.24 * part(7.0) + 0.07 * part(2.0)        # independent parts: smooth + a little fast jitter
    eB = 0.24 * part(7.0) + 0.07 * part(2.0)
    yA = slow + eA
    yB = 0.92 * slow + eB
    y = yA - yB
    QA, QB, KAB = float(np.var(yA)), float(np.var(yB)), float(np.cov(yA, yB, bias=True)[0, 1])
    check("v18_A_var_identity", abs(np.var(y) - (QA + QB - 2 * KAB)) < 1e-9)
    stats = dict(sd_yA=float(yA.std()), sd_yB=float(yB.std()), sd_y=float(y.std()),
                 r_AB=float(np.corrcoef(yA, yB)[0, 1]), seed=TR_SEED)
    check("v18_A_black_trace_smaller", stats["sd_y"] < 0.6 * min(stats["sd_yA"], stats["sd_yB"]), **stats)
    return t, yA, yB, y, stats


def trace(fig, x, y, w, h, t, s, lim, colour, lw):
    ax = S.ax_mm(fig, x, y, w, h)
    ax.axhline(0.0, color="#D4D4D4", lw=0.3, zorder=1)
    ax.plot(t, s, color=colour, lw=lw, solid_joinstyle="round", solid_capstyle="round", zorder=2, clip_on=False)
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(-lim, lim); ax.axis("off")
    return ax


def panel_a(fig, y0, X, gp, rep):
    V17.letter(fig, LX, y0, 0, "Regional activity to collective signal")
    v = X["D"]["v_max"]
    S.text_mm(fig, A_BRAIN_X, y0 + SCH_LAB_DY, vdir("max"), fontsize=PT_TITLE)
    bw = draw_glass(fig, gp, SCH_VIEW, A_BRAIN_X, y0 + SCH_BRAIN_DY, SCH_BRAIN_H)
    check("v18_A_brain_left_of_bar", A_BRAIN_X + bw + 1.5 <= A_BAR_X0, brain_right=round(A_BRAIN_X + bw, 2))
    bar_w = A_BAR_X1 - A_BAR_X0
    n_pos = hstrip(fig, A_BAR_X0, y0 + A_BAR_DY, bar_w, A_BAR_H, v)
    x_split = A_BAR_X0 + bar_w * n_pos / len(v)
    t, yA, yB, y, stats = traces()
    lim = 1.08 * float(max(np.abs(yA).max(), np.abs(yB).max(), np.abs(y).max()))
    xa = (A_BAR_X0 + x_split) / 2.0 - A_TR_W / 2.0
    xb = (x_split + A_BAR_X1) / 2.0 - A_TR_W / 2.0
    check("v18_A_red_trace_over_red_end", A_BAR_X0 - 0.01 <= xa and xa + A_TR_W <= x_split + 0.01,
          x=round(xa, 2), split=round(x_split, 2))
    check("v18_A_blue_trace_over_blue_end", x_split - 0.01 <= xb and xb + A_TR_W <= A_BAR_X1 + 0.01,
          x=round(xb, 2), split=round(x_split, 2))
    ty = y0 + A_TR_DY
    trace(fig, xa, ty, A_TR_W, A_TR_H, t, yA, lim, COL["A"], 0.9)
    trace(fig, xb, ty, A_TR_W, A_TR_H, t, yB, lim, COL["B"], 0.9)
    S.text_mm(fig, xa + A_TR_W / 2.0, ty - 0.9, MATH["yA"], fontsize=PT_MATH2, ha="center", color=COL["A"])
    S.text_mm(fig, xb + A_TR_W / 2.0, ty - 0.9, MATH["yB"], fontsize=PT_MATH2, ha="center", color=COL["B"])
    xk = A_Y_XC - A_TR_W / 2.0
    trace(fig, xk, y0 + A_Y_DY, A_TR_W, A_TR_H, t, y, lim, INK, 0.8)
    S.text_mm(fig, xk + A_TR_W + 1.6, y0 + A_Y_DY + A_TR_H / 2.0 + 1.0, MATH["y"], fontsize=PT_MATH)
    y_right = xk + A_TR_W + 1.6 + tw(fig, MATH["y"], PT_MATH)
    check("v18_A_y_label_in_column", y_right <= L_RIGHT, right=round(y_right, 2))
    S.text_mm(fig, A_Y_XC, y0 + A_Q_DY, MATH["q"], fontsize=PT_MATH, ha="center")
    rep["A"] = dict(view=SCH_VIEW, brain_mm=dict(x=A_BRAIN_X, w=round(bw, 2), h=SCH_BRAIN_H),
                    n_positive=n_pos, x_split=round(x_split, 2), traces=stats, trace_lim=round(lim, 3),
                    hemisphere=gp.log)
    return y0 + A_Q_DY + 1.0


def node_link(fig, x, y, w, h):
    """Schematic: assembly A (red) and B (blue) nodes; within-assembly edges solid, between-assembly edges dashed."""
    ax = S.ax_mm(fig, x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off"); ax.patch.set_alpha(0.0)
    red = [(3.0, 5.0), (9.4, 2.4), (4.4, 11.6), (11.0, 9.2)]
    blue = [(w - 11.2, 7.4), (w - 4.6, 3.0), (w - 10.0, 13.6), (w - 3.2, 10.6)]
    within = [(0, 1), (0, 2), (1, 3), (2, 3)]
    between = [(1, 0), (3, 0), (3, 2)]
    for pts in (red, blue):
        for a, b in within:
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=EDGE_GREY, lw=0.8, zorder=2,
                    solid_capstyle="round")
    for a, b in between:
        ax.plot([red[a][0], blue[b][0]], [red[a][1], blue[b][1]], color=EDGE_GREY, lw=0.8, zorder=2,
                dashes=(2.6, 1.6), dash_capstyle="butt")
    for pts, st in ((red, "A"), (blue, "B")):
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=17.0, color=COL[st], edgecolors="white",
                   linewidths=0.5, zorder=4, clip_on=False)
    S.text_mm(fig, x + 8.2, y + h - 0.1, "A", fontsize=PT_LAB, fontweight="bold", color=COL["A"], ha="center")
    S.text_mm(fig, x + w - 6.0, y + h - 0.1, "B", fontsize=PT_LAB, fontweight="bold", color=COL["B"],
              ha="center")
    return dict(red=red, blue=blue, within=len(within) * 2, between=len(between))


def panel_d(fig, y0, X, gp, rep):
    title = "Same pattern as connections"
    V17.letter(fig, RX, y0, 3, title)
    title_end = RX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, MATH["qFC"], fontsize=PT_LAB)
    eq_right = x_eq + tw(fig, MATH["qFC"], PT_LAB)
    check("v18_D_equation_fits", eq_right <= R_RIGHT, right=round(eq_right, 2))
    bx = RX + 0.6
    S.text_mm(fig, bx, y0 + SCH_LAB_DY, vdir("max"), fontsize=PT_TITLE)
    bw = draw_glass(fig, gp, SCH_VIEW, bx, y0 + SCH_BRAIN_DY, SCH_BRAIN_H)
    nx = bx + bw + D_NET_GAP
    net = node_link(fig, nx, y0 + SCH_BRAIN_DY, D_NET_W, SCH_BRAIN_H)
    # legend block: line style, sign of v_i v_j, and the sign rule
    kx = nx + D_NET_W + D_KEY_GAP
    tx = kx + F_GLYPH + 0.8
    yl = y0 + SCH_BRAIN_DY + 2.9
    lines = [("within", True, True), ("between", False, True)]      # (relation, FC up, q up)
    rights = []
    for m, (rel, fc_up, q_up) in enumerate(lines):
        yy = yl + m * 7.0
        kw = dict(dashes=(2.6, 1.6), dash_capstyle="butt") if rel == "between" else dict(solid_capstyle="butt")
        F2.fig_line(fig, [kx, kx + F_GLYPH], [yy - 0.9, yy - 0.9], color=EDGE_GREY, lw=0.8, **kw)
        S.text_mm(fig, tx, yy, MATH[rel], fontsize=PT_MATH)
        S.text_mm(fig, tx, yy + 3.1, rule(fc_up, q_up), fontsize=PT_MATH)
        rights += [tx + tw(fig, MATH[rel], PT_MATH), tx + tw(fig, rule(fc_up, q_up), PT_MATH)]
    check("v18_D_legend_fits", max(rights) <= R_RIGHT, right=round(max(rights), 2))
    rep["D"] = dict(brain_w=round(bw, 2), net_x=round(nx, 2), key_x=round(kx, 2), key_right=round(max(rights), 2),
                    equation_right=round(eq_right, 2), net=dict(within_edges=net["within"],
                                                                between_edges=net["between"]))
    return y0 + SCH_BRAIN_DY + SCH_BRAIN_H + 0.6


# ====================================================================================== B: forest plot, stacked
def panel_b(fig, y0, B, rep):
    V17.letter(fig, LX, y0, 1, "Assembly-level differences")
    ax_w = B_AX_X1 - B_AX_X0
    val_w = {dn: max(tw(fig, fmt_s(B[(dn, q_)][0]), PT_TICK) for q_, *_ in B_ROWS) for dn in DIRS}
    rep["B"] = {}
    end = y0
    for n, dn in enumerate(DIRS):
        sp = B_SPEC[dn]
        yb = y0 + B_TOP + n * B_BLK
        k_ = (ax_w - B_PAD_L - B_GAP_V - val_w[dn]) / (sp["spine"][1] - sp["spine"][0])
        xlim = (sp["spine"][0] - B_PAD_L / k_, sp["spine"][1] + (B_GAP_V + val_w[dn]) / k_)
        x_zero = B_AX_X0 + (0.0 - xlim[0]) * k_
        S.text_mm(fig, x_zero, yb + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
        ys = [yb + 5.6 + r * B_ROW for r in range(len(B_ROWS))]
        for r, (q_, words, sym, col, _) in enumerate(B_ROWS):
            S.text_mm(fig, B_LAB_X, ys[r] + 1.0, f"{words} ({sym})", fontsize=PT_MATH, ha="right")
        ax_y = yb + 3.6
        ax_h = (ys[-1] - ys[0]) + 4.0
        ax = S.ax_mm(fig, B_AX_X0, ax_y, ax_w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(ax_y + ax_h, ax_y)
        ax.plot([0.0, 0.0], [ys[0] - 2.0, ax_y + ax_h], color=S.MUTED, lw=0.5, zorder=1, solid_capstyle="butt")
        printed = []
        for r, (q_, words, sym, col, ms) in enumerate(B_ROWS):
            d, lo, hi = B[(dn, q_)]
            check(f"v18_B_{dn}_{q_}_inside_axis", sp["spine"][0] <= lo and hi <= sp["spine"][1], lo=lo, hi=hi)
            yy = ys[r]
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
        end = ax_y + ax_h + 6.8
        rep["B"][dn] = dict(printed=printed, xlim=[round(xlim[0], 4), round(xlim[1], 4)], spine=list(sp["spine"]),
                            ticks=list(sp["ticks"]), mm_per_unit=round(k_, 2))
    return end


def b_height():
    return B_TOP + (len(DIRS) - 1) * B_BLK + 3.6 + (len(B_ROWS) - 1) * B_ROW + 4.0 + 6.8


# ====================================================================================== C: assemblies, stacked
def make_blocks(plans):
    bw = V17C.block_width()
    blocks = {}
    for (dn, st), gp in plans:
        b = V17C.RegionBlock(gp, bw, C_BRAIN_H, V17C.VIEW_GAP, F2.RES, FCART.sub("v", dn) + f" assembly {st}: {gp.title}")
        check(f"v18_C_{dn}_{st}_views_fit", b.views_w <= bw and b.title_w <= bw, views=round(b.views_w, 2),
              title=round(b.title_w, 2), width=round(bw, 2))
        blocks[(dn, st)] = b
    return blocks


def c_height(blocks):
    fh = max(b.h for b in blocks.values()) + 2 * BOX_PAD[1]
    return C_BOX_DY + len(DIRS) * (2 * fh + ROW_GAP_A) + (len(DIRS) - 1) * C_PAT_GAP


def panel_c(fig, ov, y0, X, blocks, rep):
    title = "Two assemblies per pattern"
    V17.letter(fig, LX, y0, 2, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    ka = F2.KeyRow(fig, fontsize=PT_MATH)
    for st in ("A", "B"):
        ka.add("rect", f"Assembly {st}", gap=3.0 if st == "A" else 0.0, w=3.4, h=1.8,
               style=dict(facecolor=FCART.background(st), edgecolor="none"))
    ka_left = L_RIGHT - ka.width()
    check("v18_C_assembly_key_right_of_title", ka_left >= title_end + 3.0, key_left=round(ka_left, 2),
          title_end=round(title_end, 2))
    ka.draw(ka_left, y0 + HEAD - 1.0)
    ky = F2.KeyRow(fig, fontsize=PT_MATH)
    ky.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FCART.NET_LABEL.items():
        ky.add("rect", ab, gap=2.0 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FCART.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    kx = LX + 4.4
    check("v18_C_yeo_key_fits", kx + ky.width() <= L_RIGHT, right=round(kx + ky.width(), 2))
    ky.draw(kx, y0 + C_KEY_DY)
    W_, H_ = S.size_mm(fig)
    bw = V17C.block_width()
    x0 = LX
    bx = x0 + V17C.A_BOX_X + BOX_PAD[0]
    lab_pos, lab_neg = V17.MATH["vi_pos"].split(":")[0], V17.MATH["vi_neg"].split(":")[0]
    fy = y0 + C_BOX_DY
    rep["C"] = dict(boxes={}, key_assembly_left=round(ka_left, 2), key_yeo_right=round(kx + ky.width(), 2))
    bottom = fy
    for n, dn in enumerate(DIRS):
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
            rep["C"]["boxes"][f"{dn}_{st}"] = dict(box_mm=[round(bx - BOX_PAD[0], 2), round(fy, 2),
                                                           round(bw + 2 * BOX_PAD[0], 2), round(fh, 2)],
                                                   title=f"v_{dn} assembly {st}: {b.gp.title}",
                                                   views_mm=round(b.views_w, 2))
            fy = fy + fh + ROW_GAP_A
        fy += C_PAT_GAP - ROW_GAP_A
        bA = blocks[(dn, "A")]
        S.text_mm(fig, x0 + V17C.A_STRIP_X, ys["A"][0] + BOX_PAD[1] + bA.line_h / 2.0 + 1.1, vdir(dn),
                  fontsize=PT_TITLE)
        top = ys["A"][0] + BOX_PAD[1] + bA.top_y
        bot = ys["B"][1]
        n_pos = V17B.strip(fig, x0 + V17C.A_STRIP_X, top, V17C.A_STRIP_W, bot - top, X["D"][f"v_{dn}"])
        y_split = top + (bot - top) * n_pos / 100.0
        sx1 = x0 + V17C.A_STRIP_X + V17C.A_STRIP_W + V17C.A_ARROW_X0
        ax1 = bx - BOX_PAD[0] - 0.3
        for st, lab in (("A", lab_pos), ("B", lab_neg)):
            yc = (ys[st][0] + ys[st][1]) / 2.0
            V17B.arrow(ov, sx1, yc, ax1, yc)
            S.text_mm(fig, (sx1 + ax1) / 2.0, yc - 1.0, lab, fontsize=PT_MATH, ha="center", color=COL[st])
            ok = (top < yc < y_split) if st == "A" else (y_split < yc < bot)
            check(f"v18_C_{dn}_arrow_{st}_starts_on_its_sign", ok, yc=round(yc, 2), split=round(y_split, 2))
        rep["C"][f"{dn}_strip"] = dict(n_positive=n_pos, top=round(top, 2), bottom=round(bot, 2))
        bottom = ys["B"][1]
    return bottom


# ====================================================================================== E: matrices
def e_geometry():
    mx1 = E_MX1
    mx2 = mx1 + E_M + E_OP
    mx3 = mx2 + E_M + E_AR
    return mx1, mx2, mx3


def e_height():
    return E_TOP + 2 * E_M + E_ROW_GAP + E_CB_DY + E_CB_H + 3.2


def panel_e(fig, ov, y0, X, rep, cells_by_dn=None, mark_cands=None):
    """cells_by_dn: circled cells per pattern (display order, upper triangle); default the v17c top 40.
    mark_cands: key texts for the circles, the first that fits is used."""
    if cells_by_dn is None:
        cells_by_dn = {dn: X[f"top_cells_{dn}"] for dn in DIRS}
    if mark_cands is None:
        mark_cands = (rf"{N_TOP} largest {MATH['Cij']}, shown in F", rf"{N_TOP} largest {MATH['Cij']} (F)",
                      rf"{N_TOP} largest {MATH['Cij']}")
    title = "Pattern-weighted FC changes"
    V17.letter(fig, RX, y0, 4, title)
    title_end = RX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, MATH["dq"], fontsize=PT_LAB)
    eq_right = x_eq + tw(fig, MATH["dq"], PT_LAB)
    check("v18_E_equation_fits", eq_right <= R_RIGHT, right=round(eq_right, 2))
    # key line: FC higher / lower in ASD, top-40 marks
    mark_txt = None
    for cand in mark_cands:
        k = F2.KeyRow(fig, fontsize=PT_MATH)
        k.add("rect", "FC higher in ASD", gap=2.6, w=2.2, h=1.8, style=dict(facecolor=FC_HI, edgecolor="none"))
        k.add("rect", "FC lower in ASD", gap=3.6, w=2.2, h=1.8, style=dict(facecolor=FC_LO, edgecolor="none"))
        k.add("marker", cand, gap=0.0, w=1.6,
              style=dict(marker="o", ms=MARK_MS + 0.5, mfc="none", mec="black", mew=MARK_MEW))
        if RX + 0.4 + k.width() <= R_RIGHT:
            mark_txt = cand
            break
    check("v18_E_key_fits", mark_txt is not None)
    k_x = RX + 0.4 + (R_RIGHT - RX - 0.4 - k.width()) / 2.0
    k_right, k_out = k.draw(k_x, y0 + E_KEY_DY)
    mx1, mx2, mx3 = e_geometry()
    check("v18_E_matrices_fit", mx3 + E_M <= R_RIGHT, right=round(mx3 + E_M, 2))
    n = 100
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    kk = E_M / n
    yh = y0 + E_HDR
    S.text_mm(fig, mx1 + E_M / 2.0, yh, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx2 + E_M / 2.0, yh, "Mask " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx3 + E_M / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
    rep["E"] = dict(dfc_lim=lim, constrained_lim=lim_c, key=k_out, mark_key=mark_txt, rows={})
    for r, dn in enumerate(DIRS):
        my = y0 + E_TOP + r * (E_M + E_ROW_GAP)
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        S.text_mm(fig, RX + 0.2, my + E_M / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        V17B.matrix_axes(fig, mx1, my, E_M, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=PUOR, lim=lim)
        V17B.margins(fig, mx1, my, E_M, nA, n)
        ox, oy = mx1 + E_M + E_OP / 2.0 - 0.7, my + E_M / 2.0
        ov.add_patch(Circle((ox, oy), 1.2, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
        ov.add_patch(Circle((ox, oy), 0.3, facecolor=INK, edgecolor="none", zorder=6))
        Wo = X[f"W_{dn}"][np.ix_(order, order)]
        V17B.matrix_axes(fig, mx2, my, E_M, V17C.w_image(Wo, nA, X["W_ref"]), n, nA)
        V17B.margins(fig, mx2, my, E_M, nA, n, letters=False)
        for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                          ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
            S.text_mm(fig, mx2 + (c0 + c1) / 2.0 * kk, my + (r0 + r1) / 2.0 * kk + 1.5, mark, fontsize=10.0,
                      fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
        V17B.arrow(ov, mx2 + E_M + 0.9, my + E_M / 2.0, mx3 - 1.4 - 0.6, my + E_M / 2.0)
        Co = X[f"Cm_{dn}"][np.ix_(order, order)]
        disp = np.abs(Co) * np.sign(X["dfc_matrix"][np.ix_(order, order)])
        axm = V17B.matrix_axes(fig, mx3, my, E_M, disp, n, nA, cmap=PUOR, lim=lim_c)
        V17B.margins(fig, mx3, my, E_M, nA, n, letters=False)
        cells = cells_by_dn[dn]
        axm.plot([c + 0.5 for _, c in cells], [r_ + 0.5 for r_, _ in cells], ls="none", marker="o", ms=MARK_MS,
                 mfc="none", mec="black", mew=MARK_MEW, zorder=5, clip_on=False)
        check(f"v18_E_{dn}_markers_{N_TOP}", len(cells) == N_TOP)
        inset = 3.4
        for (r1, c1), mark in (((nA, nA), "+"), ((n, n), "+"), ((nA, n), "−"), ((n, nA), "−")):
            S.text_mm(fig, mx3 + (c1 - inset) * kk - 0.55, my + (r1 - inset) * kk + 0.2, mark, fontsize=7.0,
                      fontweight="bold", ha="center", color="#3C3C3C", path_effects=halo_s, gid="W_sign_mark")
        rep["E"]["rows"][dn] = dict(matrix_top=round(my, 2), n_markers=len(cells))
    my2 = y0 + E_TOP + E_M + E_ROW_GAP
    ycb = my2 + E_M + E_CB_DY
    cbw = E_M - 4.0
    cb = S.hcolorbar(fig, mx1 + 2.0, ycb, cbw, E_CB_H, PUOR, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)])
    cb.ax.tick_params(labelsize=PT_TICK)
    tl_c = [fmt_s(-lim_c, 4), "0", fmt_s(lim_c, 4)]
    cb2_x, cb2_w = mx3 + 3.0, E_M - 7.0
    cb2 = S.hcolorbar(fig, cb2_x, ycb, cb2_w, E_CB_H, PUOR, -lim_c, lim_c, ticks=[-lim_c, 0.0, lim_c],
                      ticklabels=tl_c)
    cb2.ax.tick_params(labelsize=PT_TICK)
    cb2_right = cb2_x + cb2_w + tw(fig, tl_c[2], PT_TICK) / 2.0
    check("v18_E_cbar_ticks_inside_page", cb2_right <= R_RIGHT, right=round(cb2_right, 2))
    lab_c = rf"$2|{it('W')}_{{{it('ij')}}}|\,\Delta{rm('FC')}_{{{it('ij')}}}$"
    x_lab = cb2_x - tw(fig, tl_c[0], PT_TICK) / 2.0 - 1.0
    S.text_mm(fig, x_lab, ycb + E_CB_H / 2.0, lab_c, fontsize=PT_MATH, ha="right", va="center")
    rep["E"]["constrained_cbar_label_mm"] = [round(x_lab - tw(fig, lab_c, PT_MATH), 2), round(x_lab, 2)]
    rep["E"]["constrained_cbar_ticks"] = tl_c
    return ycb + E_CB_H + 3.2


# ====================================================================================== F: hyper / hypo brains
def f_groups(X, dn):
    """The 40 connections of E split by the sign of Delta FC, then by within / between; counts and the sign of
    C_ij (effect on q) from the top-40 table, checked against the brief's numbers."""
    D = X["D"]
    tt = D[f"top_{dn}"]
    st = D[f"set_{dn}"]
    check(f"v18_F_{dn}_top_is_{N_TOP}", len(tt) == N_TOP)
    check(f"v18_F_{dn}_no_zero_dfc", bool((tt.delta_fc_pooled != 0).all()))
    out = {}
    counts = {}
    for col, sgn in (("hyper", 1.0), ("hypo", -1.0)):
        rows = tt[np.sign(tt.delta_fc_pooled.to_numpy(float)) == sgn]
        items = []
        for rel in ("within", "between"):
            r_ = rows[rows.set_relation == rel]
            if not len(r_):
                continue
            i_, j_ = r_.i.to_numpy(int), r_.j.to_numpy(int)
            same = st[i_] == st[j_]
            check(f"v18_F_{dn}_{col}_{rel}_relation_eq_sets", bool(same.all() if rel == "within" else (~same).all()))
            C = r_.C_pooled.to_numpy(float)
            check(f"v18_F_{dn}_{col}_{rel}_C_one_sign", bool((C > 0).all() or (C < 0).all()),
                  n_pos=int((C > 0).sum()), n_neg=int((C < 0).sum()))
            Wm = r_.W_unit_mean.to_numpy(float)
            check(f"v18_F_{dn}_{col}_{rel}_W_sign_eq_block", bool(((Wm > 0) == (rel == "within")).all()))
            blks = sorted(set(st[i_].tolist())) if rel == "within" else ["AB"]
            if rel == "within":
                txt = f"within {blks[0]}" if len(blks) == 1 else "within"
                by_set = {b_: int((st[i_] == b_).sum()) for b_ in blks}
            else:
                txt, by_set = "between", {}
            q_up = bool(C[0] > 0)
            items.append(dict(rel=rel, n=int(len(r_)), text=txt, fc_up=sgn > 0, q_up=q_up, by_set=by_set,
                              label=f"{len(r_)} {txt}: " + rule(sgn > 0, q_up),
                              sum_C=float(C.sum())))
            counts.setdefault(col, {})[rel] = int(len(r_))
        out[col] = dict(rows=rows, items=items, mixed=len(items) > 1)
    check(f"v18_F_{dn}_counts_eq_brief", counts == EXPECTED_F[dn], counts=str(counts), expected=str(EXPECTED_F[dn]))
    check(f"v18_F_{dn}_split_covers_{N_TOP}", sum(sum(c.values()) for c in counts.values()) == N_TOP)
    return out


def f_select_per_sign(X, dn, n_sel=N_PER_SIGN):
    """v18b: per sign of Delta FC, the n_sel connections with the largest |C_ij| (C_ij = 2 W_ij Delta FC_ij, W_ij =
    v_i v_j averaged over the 15 fits: the C of E).  Labels: how many raise / lower q, and their summed C_ij.
    Returns (groups, share of the summed |C_ij| over all 4,950 connections, selected edge indices)."""
    D = X["D"]
    mce = X["T"]["mean_C_edges"]
    i_, j_ = mce.i.to_numpy(int), mce.j.to_numpy(int)
    dfc = X["dfc_edges"]
    C = D[f"C_{dn}"]
    st = D[f"set_{dn}"]
    check(f"v18b_F_{dn}_C_is_2_W_dfc", np.allclose(C, 2.0 * mce[f"W_unit_mean_{dn}"].to_numpy(float) * dfc,
                                                   atol=1e-15, rtol=0))
    check(f"v18b_F_{dn}_no_zero_dfc", bool((dfc != 0).all()))
    out, sel = {}, []
    for col, sgn in (("hyper", 1.0), ("hypo", -1.0)):
        idx = np.nonzero(np.sign(dfc) == sgn)[0]
        o = idx[np.argsort(-np.abs(C[idx]), kind="stable")]
        check(f"v18b_F_{dn}_{col}_no_tie_at_{n_sel}", abs(C[o[n_sel - 1]]) > abs(C[o[n_sel]]),
              last=float(abs(C[o[n_sel - 1]])), next=float(abs(C[o[n_sel]])))
        top = o[:n_sel]
        c = C[top]
        rows = pd.DataFrame(dict(i=i_[top], j=j_[top], C_pooled=c, delta_fc_pooled=dfc[top],
                                 set_relation=np.where(st[i_[top]] == st[j_[top]], "within", "between")))
        n_up, n_dn = int((c > 0).sum()), int((c < 0).sum())
        parts = ([f"{n_up} raise ${it('q')}$"] if n_up else []) + ([f"{n_dn} lower ${it('q')}$"] if n_dn else [])
        items = [dict(label=", ".join(parts), fc_up=sgn > 0, rel="all", glyph=True),
                 dict(label=rf"$\Sigma {it('C')}_{{{it('ij')}}}$ = {fmt_s(float(c.sum()), 3)}", fc_up=sgn > 0,
                      rel="all", glyph=False)]
        out[col] = dict(rows=rows, items=items, mixed=False, n_edges=int(len(top)), n_raise=n_up, n_lower=n_dn,
                        sum_C=float(c.sum()), sum_abs_C=float(np.abs(c).sum()), min_abs_C=float(np.abs(c).min()),
                        max_abs_C=float(np.abs(c).max()), n_sign_total=int(len(idx)),
                        n_within=int((rows.set_relation == "within").sum()))
        sel += top.tolist()
    sel = np.array(sel)
    check(f"v18b_F_{dn}_{2 * n_sel}_distinct", len(set(sel.tolist())) == 2 * n_sel)
    share = float(np.abs(C[sel]).sum() / np.abs(C).sum())
    return out, share, sel


def circle_cells(X, dn, ii, jj):
    """Cells (display order, upper triangle) of connections (ii, jj) in the matrices of E."""
    order = X[f"order_{dn}"]
    pos = np.empty(len(order), int)
    pos[order] = np.arange(len(order))
    pi, pj = pos[np.asarray(ii, int)], pos[np.asarray(jj, int)]
    return sorted(zip(np.minimum(pi, pj).tolist(), np.maximum(pi, pj).tolist()))


def node_area(v_abs, vmax_all, w):
    """v17c node area (v16b size scale) at brain width w: (w / B_DOT_W)^2 x b_dot_area(|v|) x NODE_SCALE."""
    return (w / F2.B_DOT_W) ** 2 * F2.b_dot_area(v_abs, vmax_all) * V17C.NODE_SCALE


def fbrain(fig, xy, x, y, w, rows, v, vmax_all, cscale, dashed=(), lr=False, node_colour=None):
    """node_colour: one colour per region (v18c, Yeo-7); None = assembly red / blue (v18, v18b)."""
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    n_dashed = 0
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = LW_E0 + (LW_E1 - LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        kw = dict(solid_capstyle="round")
        if dashed and r.set_relation in dashed:
            kw = dict(dashes=(DASH_ON / lw, DASH_OFF / lw), dash_capstyle="butt")
            n_dashed += 1
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HI if float(r.delta_fc_pooled) > 0 else FC_LO,
                lw=lw, alpha=EDGE_ALPHA, zorder=4, clip_on=False, **kw)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    act = act[np.argsort(np.abs(v[act]), kind="stable")]
    if node_colour is None:
        fc = [COL["A"] if v[k] > 0 else COL["B"] for k in act]
    else:
        fc = [node_colour[k] for k in act]
    ax.scatter(xy[act, 0], xy[act, 1], s=node_area(np.abs(v[act]), vmax_all, w),
               c=fc, edgecolors="white", linewidths=NODE_EW, zorder=6,
               clip_on=False)
    if lr:
        S.text_mm(fig, x + 0.6, y + 3.0, "L", fontsize=PT_TICK)
        S.text_mm(fig, x + w - 0.6, y + 3.0, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(len(act)), n_dashed=n_dashed,
                       n_fc_higher=int((rows.delta_fc_pooled > 0).sum()), n_fc_lower=int((rows.delta_fc_pooled < 0).sum()))


def f_fixed(nl):
    """Height of F without the two brain rows."""
    return (F_BRAIN_DY + sum(F_LAB_DY0 + (nl[dn] - 1) * F_LAB_LN + F_LAB_DESC for dn in DIRS)
            + F_ROW_GAP * (len(DIRS) - 1) + F_KEY_DY + F_KEY_LN + F_KEY_DESC)


def letter_words(fig, x, y, k, title, max_words):
    """V17.letter (same letter, title, positions and sizes) with a larger word cap (v18c F title, asked by the author)."""
    S.text_mm(fig, x, y, P.letter_text(k), fontsize=V17.PT_LETTER, fontweight="bold", va="top")
    S.text_mm(fig, x + 4.4, y + V17.HEAD - 0.2, title, fontsize=V17.PT_TITLE, fontweight="bold")
    n_words = len(title.split())
    check(f"title_{P.letter_text(k)}_2_to_{max_words}_words", 2 <= n_words <= max_words, title=title, words=n_words)


def f_node_colours(X):
    """v18c: Yeo-7 house colour of every region (cartoon.NET_COLOUR, the colours of the C key), checked against the
    network column the C assemblies are drawn from."""
    nets = np.asarray(X["at"].networks).astype(str)
    check("v18c_F_networks_eq_C", np.array_equal(nets, X["sm"].network.to_numpy(str)))
    check("v18c_F_networks_known", set(nets.tolist()) <= set(FCART.NET_LABEL), nets=sorted(set(nets.tolist())))
    return nets, [FCART.NET_COLOUR[n] for n in nets]


def panel_f(fig, y0, X, Gf, nl, h_brain, rep, shares=None, cscale=None, note=None, title=None, nodes="assembly"):
    """shares: summed-|C_ij| share per pattern for the footnote (default the v17c top 40); cscale: |C_ij| of the
    widest edge (default the v17c scale); note: short text on the title line (v18b); title: F title (v18c);
    nodes: "assembly" (red / blue, v18 / v18b) or "yeo7" (Yeo-7 house colours, v18c; legend: Yeo-7 key)."""
    if title is None:
        title = "Hyper FC vs hypo FC"
        V17.letter(fig, RX, y0, 5, title)
    else:
        letter_words(fig, RX, y0, 5, title, F_TITLE_MAX_WORDS)
    node_colour, nets = None, None
    if nodes == "yeo7":
        nets, node_colour = f_node_colours(X)
    D = X["D"]
    xy = G.project(X["at"].xyz, "dorsal")
    vmax_all = float(max(np.abs(D["v_max"]).max(), np.abs(D["v_min"]).max()))
    cscale = X["cscale"] if cscale is None else cscale
    if shares is None:
        shares = {dn: float(D[f"share_abs_{dn}"]) for dn in DIRS}
    if note:
        x_note = RX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold") + 4.0
        S.text_mm(fig, x_note, y0 + HEAD - 0.2, note, fontsize=PT_MATH, color=S.MUTED)
        check("v18_F_note_fits", x_note + tw(fig, note, PT_MATH) <= R_RIGHT)
    asp = G.view_aspect("dorsal")
    w = h_brain / asp
    xb0 = R_RIGHT - 0.4 - (2 * w + F_GAP)
    lbl_w = xb0 - 1.2 - (RX + 0.2)
    check("v18_F_label_column_ge_min", lbl_w >= F_LBL_W - 1e-6, label_col=round(lbl_w, 2))
    heads = ("Hyper FC (ΔFC > 0)", "Hypo FC (ΔFC < 0)")
    for c in range(2):
        S.text_mm(fig, xb0 + c * (w + F_GAP) + w / 2.0, y0 + F_HDR_DY, heads[c], fontsize=PT_LAB, ha="center")
    yb = y0 + F_BRAIN_DY
    rep["F"] = dict(brain_w=round(w, 2), brain_h=round(h_brain, 2), x0=round(xb0, 2), label_col=round(lbl_w, 2),
                    rows={})
    y_last = yb
    for r, dn in enumerate(DIRS):
        rr = {}
        ybe = yb
        lab_extent = []
        for c, col in enumerate(("hyper", "hypo")):
            g = Gf[dn][col]
            bx = xb0 + c * (w + F_GAP)
            dashed = ("between",) if g["mixed"] else ()
            if node_colour is None:
                ybe, bi = fbrain(fig, xy, bx, yb, w, g["rows"], D[f"v_{dn}"], vmax_all, cscale, dashed, lr=(c == 0))
            else:
                ybe, bi = fbrain(fig, xy, bx, yb, w, g["rows"], D[f"v_{dn}"], vmax_all, cscale, dashed, lr=(c == 0),
                                 node_colour=node_colour)
                act = np.unique(np.r_[g["rows"].i.to_numpy(int), g["rows"].j.to_numpy(int)])
                bi["nodes_by_network"] = {FCART.NET_LABEL[n_]: int((nets[act] == n_).sum())
                                          for n_ in FCART.NETS if (nets[act] == n_).any()}
            n_expect = g["n_edges"] if "n_edges" in g else sum(i_["n"] for i_ in g["items"])
            check(f"v18_F_{dn}_{col}_drawn_eq_count", bi["n_edges"] == n_expect, drawn=bi["n_edges"], expected=n_expect)
            widths = [F_GLYPH + 0.8 + tw(fig, i_["label"], PT_MATH) for i_ in g["items"]]
            lx = bx + w / 2.0 - max(widths) / 2.0
            for m, i_ in enumerate(g["items"]):
                yl = ybe + F_LAB_DY0 + m * F_LAB_LN
                kw = (dict(dashes=(DASH_ON, DASH_OFF), dash_capstyle="butt") if i_["rel"] in dashed
                      else dict(solid_capstyle="butt"))
                if i_.get("glyph", True):
                    F2.fig_line(fig, [lx, lx + F_GLYPH], [yl - 0.9, yl - 0.9], color=FC_HI if i_["fc_up"] else FC_LO,
                                lw=1.0, **kw)
                S.text_mm(fig, lx + F_GLYPH + 0.8, yl, i_["label"], fontsize=PT_MATH)
            lab_extent.append((lx, lx + max(widths)))
            rr[col] = dict(brain=bi, mixed=g["mixed"],
                           items=[{k: v for k, v in i_.items() if k != "label"} | dict(label=i_["label"].replace(
                               "$" + it("q") + "$", "q")) for i_ in g["items"]])
        check(f"v18_F_{dn}_labels_apart", lab_extent[0][1] + 1.0 <= lab_extent[1][0],
              left=[round(e, 2) for e in lab_extent[0]], right=[round(e, 2) for e in lab_extent[1]])
        check(f"v18_F_{dn}_labels_inside_page", lab_extent[1][1] <= R_RIGHT, right=round(lab_extent[1][1], 2))
        # row label column: pattern, then the footnote
        n_shown = sum(int(Gf[dn][c]["rows"].shape[0]) for c in ("hyper", "hypo"))
        fl = [f"{n_shown} of {D['n_edges']:,}", "connections;", f"{V16.pct(shares[dn], 0)} of the",
              "summed " + MATH["Cij"]]
        fw = max(tw(fig, s_, PT_MATH) for s_ in fl)
        check(f"v18_F_{dn}_footnote_fits", fw <= lbl_w, width=round(fw, 2), column=round(lbl_w, 2))
        blk_h = 3.0 + 1.2 + len(fl) * 3.0
        ty = yb + h_brain / 2.0 - blk_h / 2.0 + 2.6
        S.text_mm(fig, RX + 0.2, ty, vdir(dn), fontsize=PT_TITLE)
        for m, s_ in enumerate(fl):
            S.text_mm(fig, RX + 0.2, ty + 4.2 + m * 3.0, s_, fontsize=PT_MATH, color=S.MUTED)
        rr["footnote"] = [s_.replace(MATH["Cij"], "|C_ij|") for s_ in fl]
        rr["share_abs"] = float(shares[dn])
        rr["n_shown"] = n_shown
        rep["F"]["rows"][dn] = rr
        y_last = ybe + F_LAB_DY0 + (nl[dn] - 1) * F_LAB_LN
        yb = y_last + F_LAB_DESC + F_ROW_GAP
    # shared legend: nodes and |v| sizes; FC higher / lower in ASD
    span = R_RIGHT - RX
    if node_colour is None:
        k1 = F2.KeyRow(fig, fontsize=PT_MATH)
        for st in ("A", "B"):
            k1.add("marker", f"Assembly {st}", gap=2.4 if st == "A" else 4.0, w=2.4,
                   style=dict(marker="o", ms=3.0, mfc=COL[st], mec="white", mew=NODE_EW))
        k1.add("text", rf"$|{it('v')}|$", gap=1.0)
        for val in (0.05, 0.10, 0.20):
            k1.add("size", f"{val:.2f}", gap=1.8 if val < 0.2 else 0.0, area=float(node_area(val, vmax_all, w)))
        k2 = F2.KeyRow(fig, fontsize=PT_MATH)
        k2.add("line", "FC higher in ASD", gap=4.0, style=dict(color=FC_HI, lw=1.0))
        k2.add("line", "FC lower in ASD", gap=0.0, style=dict(color=FC_LO, lw=1.0))
    else:
        k1, k2 = f_key_yeo7(fig, vmax_all, w, span)
    yk1 = y_last + F_KEY_DY
    for k_, yk in ((k1, yk1), (k2, yk1 + F_KEY_LN)):
        check("v18_F_key_fits", k_.width() <= span, width=round(k_.width(), 2))
        k_.draw(RX + (span - k_.width()) / 2.0, yk)
    rep["F"]["key_widths"] = [round(k1.width(), 2), round(k2.width(), 2)]
    if node_colour is not None:
        rep["F"]["nodes"] = "Yeo-7 house colours (cartoon.NET_COLOUR, as the C key)"
        rep["F"]["key_mode"] = k1.mode
    return yk1 + F_KEY_LN + F_KEY_DESC


def f_key_yeo7(fig, vmax_all, w, span):
    """v18c legend, two lines as v18b.  Preferred: line 1 = compact Yeo-7 key (dots in the node colours, the C
    abbreviations), line 2 = |v| sizes + FC higher / lower in ASD.  If either line is wider than the column:
    line 1 = "node color, Yeo-7 network (as in C)" + |v| sizes, line 2 = FC higher / lower (the v18b line 2)."""
    def sizes(k):
        k.add("text", rf"$|{it('v')}|$", gap=1.0)
        for val in (0.05, 0.10, 0.20):
            k.add("size", f"{val:.2f}", gap=1.8 if val < 0.2 else 4.0, area=float(node_area(val, vmax_all, w)))

    def fc_lines(k):
        k.add("line", "FC higher in ASD", gap=4.0, style=dict(color=FC_HI, lw=1.0))
        k.add("line", "FC lower in ASD", gap=0.0, style=dict(color=FC_LO, lw=1.0))

    k1 = F2.KeyRow(fig, fontsize=PT_MATH)
    k1.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FCART.NET_LABEL.items():
        k1.add("marker", ab, gap=2.0 if net_ != "Default" else 0.0, w=1.8,
               style=dict(marker="o", ms=3.0, mfc=FCART.NET_COLOUR[net_], mec=S.FRAME, mew=0.25))
    k2 = F2.KeyRow(fig, fontsize=PT_MATH)
    sizes(k2)
    fc_lines(k2)
    if k1.width() <= span and k2.width() <= span:
        k1.mode = "compact Yeo-7 key"
        return k1, k2
    k1 = F2.KeyRow(fig, fontsize=PT_MATH)
    k1.add("text", F_NODE_TEXT, gap=4.0)
    sizes(k1)                                           # the last gap of a row is not drawn (KeyRow.width / draw)
    k2 = F2.KeyRow(fig, fontsize=PT_MATH)
    fc_lines(k2)
    k1.mode = "text"
    return k1, k2


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem=None, log=print, formats=("png", "pdf"), variant="v18"):
    t0 = time.time()
    VAR = VARIANTS[variant]
    stem = stem or VAR["stem"]
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    log(f"  data: {len(V17.CHECKS)} checks + {X['n_v16b_checks']} v16b checks ({round(time.time() - t0, 1)} s)")
    plans, _ = V17C.build_plans(X)
    if VAR["tint"]:
        blocks = make_blocks(V17C.tint_plans(plans, X["sm"]))
    else:
        blocks = make_blocks(plans)                      # untinted (glass) assemblies, as Figure3_v17c.png
    gp = schematic_plan(X)
    log(f"  glass: {round(time.time() - t0, 1)} s")
    e_kw, f_kw, f_sel = {}, {}, None
    if VAR["f_select"] == "top40":
        Gf = {dn: f_groups(X, dn) for dn in DIRS}
    else:
        f_sel = {dn: f_select_per_sign(X, dn) for dn in DIRS}
        Gf = {dn: f_sel[dn][0] for dn in DIRS}
        cells = {}
        mce = X["T"]["mean_C_edges"]
        for dn in DIRS:
            sel = f_sel[dn][2]
            cells[dn] = circle_cells(X, dn, mce.i.to_numpy(int)[sel], mce.j.to_numpy(int)[sel])
            rows_f = pd.concat([Gf[dn][c]["rows"] for c in ("hyper", "hypo")])
            cells_f = circle_cells(X, dn, rows_f.i.to_numpy(int), rows_f.j.to_numpy(int))
            check(f"v18b_E_{dn}_circles_eq_F_edges", cells[dn] == cells_f and len(set(cells[dn])) == 2 * N_PER_SIGN,
                  n=len(set(cells[dn])))
            check(f"v18b_E_{dn}_circles_upper_triangle", all(r_ < c_ for r_, c_ in cells[dn]))
        cscale = float(max(np.abs(Gf[dn][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
        e_kw = dict(cells_by_dn=cells, mark_cands=("connections shown in F",))
        f_kw = dict(shares={dn: f_sel[dn][1] for dn in DIRS}, cscale=cscale,
                    note=rf"{N_PER_SIGN} largest {MATH['Cij']} per brain")
        if "f_nodes" in VAR:                             # v18c: Yeo-7 nodes, new title (v18b call unchanged)
            f_kw.update(nodes=VAR["f_nodes"], title=VAR["f_title"])
    nl = {dn: max(len(Gf[dn][c]["items"]) for c in ("hyper", "hypo")) for dn in DIRS}
    heights = dict(A=A_Q_DY + 1.0, B=b_height(), C=c_height(blocks), D=SCH_BRAIN_DY + SCH_BRAIN_H + 0.6,
                   E=e_height())
    Ly = {"A": 1.0, "D": 1.0}
    Ly["B"] = Ly["A"] + heights["A"] + GAP
    Ly["C"] = Ly["B"] + heights["B"] + GAP
    Ly["E"] = Ly["D"] + heights["D"] + GAP
    Ly["F"] = Ly["E"] + heights["E"] + GAP
    left_end = Ly["C"] + heights["C"]
    H = float(np.ceil(left_end + 1.0))
    check("v18_page_height_le_limit", H <= H_LIMIT, H=H)
    fixed = f_fixed(nl)
    h_brain = (H - 1.0 - Ly["F"] - fixed) / 2.0
    w_max = (R_RIGHT - 0.4 - (RX + 0.2 + F_LBL_W + 1.2) - F_GAP) / 2.0
    w_brain = min(h_brain / G.view_aspect("dorsal"), w_max)
    h_brain = w_brain * G.view_aspect("dorsal")
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly), heights=heights,
               colours=dict(assembly_A=COL["A"], assembly_B=COL["B"], fc_higher=FC_HI, fc_lower=FC_LO,
                            matrices="ColorBrewer PuOr-5 " + ", ".join(V17C.PUOR5), schematic_edges=EDGE_GREY,
                            box_tints={st: FCART.background(st) for st in "AB"},
                            region_tints={st: S.tint(COL[st], V17C.TINT_AMOUNT) for st in "AB"}))
    ends = {}
    ends["A"] = panel_a(fig, Ly["A"], X, gp, rep)
    check("v18_A_fits", ends["A"] <= Ly["B"] - 0.6, end=round(ends["A"], 2), next=round(Ly["B"], 2))
    ends["B"] = panel_b(fig, Ly["B"], B, rep)
    check("v18_B_fits", ends["B"] <= Ly["C"] - 0.6, end=round(ends["B"], 2), next=round(Ly["C"], 2))
    ends["C"] = panel_c(fig, ov, Ly["C"], X, blocks, rep)
    check("v18_C_inside_page", ends["C"] <= H - 0.5, end=round(ends["C"], 2), H=H)
    ends["D"] = panel_d(fig, Ly["D"], X, gp, rep)
    check("v18_D_fits", ends["D"] <= Ly["E"] - 0.6, end=round(ends["D"], 2), next=round(Ly["E"], 2))
    ends["E"] = panel_e(fig, ov, Ly["E"], X, rep, **e_kw)
    check("v18_E_fits", ends["E"] <= Ly["F"] - 0.6, end=round(ends["E"], 2), next=round(Ly["F"], 2))
    ends["F"] = panel_f(fig, Ly["F"], X, Gf, nl, h_brain, rep, **f_kw)
    check("v18_F_inside_page", ends["F"] <= H - 0.5, end=round(ends["F"], 2), H=H)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["column_ends"] = dict(left=round(ends["C"], 2), right=round(ends["F"], 2))
    lay = text_report(fig)
    check("v18_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v18_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v18_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v18_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v18_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v18_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=DPI)
    plt.close(fig)
    log(f"  {stem}: {W_PAGE} x {H} mm, min font {lay['min_font_pt']} pt, scripts {lay['min_printed_script_pt']} pt, "
        f"{round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], layout=lay, paths=paths, seconds=round(time.time() - t0, 1), B_n=B["n"],
               B_values={f"{k[0]}_{k[1]}": v for k, v in B.items() if k != "n"}, B_source=b_src, variant=variant,
               stem=stem)
    if f_sel is None:
        rep["f_groups"] = {dn: {c: [dict(rel=i_["rel"], n=i_["n"], text=i_["text"], fc_up=i_["fc_up"],
                                         q_up=i_["q_up"], by_set=i_["by_set"], sum_C=i_["sum_C"])
                                    for i_ in Gf[dn][c]["items"]] for c in ("hyper", "hypo")} for dn in DIRS}
    else:
        keys = ("n_edges", "n_raise", "n_lower", "sum_C", "sum_abs_C", "min_abs_C", "max_abs_C", "n_sign_total",
                "n_within")
        rep["f_select"] = {dn: dict({c: {k: Gf[dn][c][k] for k in keys} for c in ("hyper", "hypo")},
                                    share_abs=f_sel[dn][1], n_old_top40_kept=int(len(set(f_sel[dn][2].tolist())
                                    & set(np.argsort(-np.abs(X["D"][f"C_{dn}"]), kind="stable")[:N_TOP].tolist()))))
                           for dn in DIRS}
        rep["f_cscale"] = f_kw["cscale"]
    return dict(X=X, report=rep, rows_B=rows_B, checks=dict(V17.CHECKS))
