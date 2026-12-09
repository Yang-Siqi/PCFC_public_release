"""Figure 3, v20 (2026-11-19): the author's mock-up of v19 - three rows, three panel letters.

  A  Two assemblies per pattern (v19 panel C re-flowed): v_max half on the left, v_min half on the right, identical
     geometry (sorted weight bar, "v_i > 0" / "v_i < 0" arrows into the pink A box above the blue B box; v19 brains
     and bordered titles).  Yeo-7 key once on a line above the boxes; Assembly A / B swatches on the title line.
  B  Left: v19 panel A unchanged (figure3_v18.panel_a, letter B).  Right (title, no letter): the forest plots of
     v19 panel B side by side (v_max | v_min), row labels once at the left, a value column after each forest, one
     x range and scale (-0.6 .. 0.7) in both; row pitch set so the block ends with the left block.
  C  Left: v19 panel D schematic (letter C), then two dorsal brains side by side (v_max, v_min), each with the same
     40 connections as v18c / v19 (20 higher FC in ASD orange, 20 lower purple), all edges solid, edge width as v19,
     nodes one size in Yeo-7 colours, "v_max" / "v_min" above, L / R.  Right (title, no letter): v19 panel E
     (matrices, colour bars); its FC higher / lower key moved to one line under row C, centred on the page, shared by
     the brains and the matrices.
Data as v19 (figure3_v17c.collect, figure3_v17b.read_threeterm, figure3_v18.f_select_per_sign); group level only.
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

from pcfc.plotting import figure3_v18 as V18  # noqa: E402
from pcfc.plotting import figure3_v19 as V19  # noqa: E402
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V17C, V17B, V17, V16, F2, FCART = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2, V18.FCART
it, rm, vdir, fmt_s, tw, check = V18.it, V18.rm, V18.vdir, V18.fmt_s, V18.tw, V18.check

VERSION = "v20 (2026-11-19): author's mock-up; rows A (assemblies), B (signal + forests), C (connections)"
STEM = "Figure3_v20"
W_PAGE = V18.W_PAGE
DIRS = V18.DIRS
COL, FC_HI, FC_LO, INK = V18.COL, V18.FC_HI, V18.FC_LO, V18.INK
PT_TICK, PT_LAB, PT_TITLE, PT_MATH = V18.PT_TICK, V18.PT_LAB, V18.PT_TITLE, V18.PT_MATH
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
HEAD = V18.HEAD
GAP = 6.0                           # between rows
HALF = RX - LX                      # x offset of the right half (89 mm): identical geometry in row A
C_BRAIN_H = V19.C_BRAIN_H           # 16 mm, as v19
# B forests
B_SPINE, B_TICKS = V19.B_SPINE, V19.B_TICKS
B_PAD_L, B_GAP_V = 1.0, 1.5
B_FOREST_GAP = 2.4
B_ROW_MIN, B_ROW_MAX = 3.6, 5.4
# C brains
CB_LAB_DY = 3.0                     # schematic end -> "v_max" label baseline
CB_TOP_DY = 4.2                     # schematic end -> brain top
CB_OVER = 1.5                       # left block may end this much below E
CB_NODE_AREA = 6.0
E_SHIFT = 3.8                       # E's headers / matrices move up by the height of the key line it no longer has
KEY_DY = 3.4                        # row C end -> shared key centre


def title_only(fig, x, y0, title):
    S.text_mm(fig, x, y0 + HEAD - 0.2, title, fontsize=PT_TITLE, fontweight="bold")
    n = len(title.split())
    check(f"v20_title_{title[:12]}_2_to_5_words", 2 <= n <= 5, title=title)
    return x + F2.tw(fig, title, PT_TITLE, "bold")


def with_letter(k, fn, *a, **kw):
    """Run a v18 panel function with its panel letter replaced by letter index k."""
    orig = V17.letter

    def letter(fig, x, y, _k, title):
        return orig(fig, x, y, k, title)
    V17.letter = letter
    try:
        return fn(*a, **kw)
    finally:
        V17.letter = orig


# ====================================================================================== A: assemblies, two halves
def half_height(blocks, dn):
    fh = [blocks[(dn, st)].h + 2 * V17C.BOX_PAD[1] for st in ("A", "B")]
    return fh[0] + V17C.ROW_GAP_A + fh[1]


def panel_a(fig, ov, y0, X, blocks, rep):
    title = "Two assemblies per pattern"
    V17.letter(fig, LX, y0, 0, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    ka = F2.KeyRow(fig, fontsize=PT_MATH)
    for st in ("A", "B"):
        ka.add("rect", f"Assembly {st}", gap=3.0 if st == "A" else 0.0, w=3.4, h=1.8,
               style=dict(facecolor=FCART.background(st), edgecolor="none"))
    ka_left = R_RIGHT - ka.width()
    check("v20_A_swatches_right_of_title", ka_left >= title_end + 3.0)
    ka.draw(ka_left, y0 + HEAD - 1.0)
    ky = F2.KeyRow(fig, fontsize=PT_MATH)
    ky.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FCART.NET_LABEL.items():
        ky.add("rect", ab, gap=2.0 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FCART.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    ky.draw(LX + 4.4, y0 + V18.C_KEY_DY)
    W_, H_ = S.size_mm(fig)
    bw = V17C.block_width()
    pad = V17C.BOX_PAD
    lab_pos, lab_neg = V17.MATH["vi_pos"].split(":")[0], V17.MATH["vi_neg"].split(":")[0]
    rep["A"] = dict(boxes={})
    bottoms = []
    for n, dn in enumerate(DIRS):
        x0 = LX + n * HALF
        bx = x0 + V17C.A_BOX_X + pad[0]
        fy = y0 + V18.C_BOX_DY
        ys = {}
        for st in ("A", "B"):
            b = blocks[(dn, st)]
            fh = b.h + 2 * pad[1]
            fig.patches.append(FancyBboxPatch(((bx - pad[0]) / W_, 1 - (fy + fh) / H_), (bw + 2 * pad[0]) / W_,
                                              fh / H_, boxstyle="round,pad=0,rounding_size=0.006",
                                              transform=fig.transFigure, facecolor=FCART.background(st),
                                              edgecolor="none", zorder=-5))
            b.draw(fig, bx, fy + pad[1])
            ys[st] = (fy, fy + fh)
            rep["A"]["boxes"][f"{dn}_{st}"] = [round(bx - pad[0], 2), round(fy, 2), round(bw + 2 * pad[0], 2),
                                               round(fh, 2)]
            fy = fy + fh + V17C.ROW_GAP_A
        check(f"v20_A_{dn}_box_inside_page", bx + bw + pad[0] <= R_RIGHT + 0.6, right=round(bx + bw + pad[0], 2))
        bA = blocks[(dn, "A")]
        S.text_mm(fig, x0 + V17C.A_STRIP_X, ys["A"][0] + pad[1] + bA.line_h / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        top = ys["A"][0] + pad[1] + bA.top_y
        bot = ys["B"][1]
        n_pos = V17B.strip(fig, x0 + V17C.A_STRIP_X, top, V17C.A_STRIP_W, bot - top, X["D"][f"v_{dn}"])
        y_split = top + (bot - top) * n_pos / 100.0
        sx1 = x0 + V17C.A_STRIP_X + V17C.A_STRIP_W + V17C.A_ARROW_X0
        ax1 = bx - pad[0] - 0.3
        for st, lab in (("A", lab_pos), ("B", lab_neg)):
            yc = (ys[st][0] + ys[st][1]) / 2.0
            V17B.arrow(ov, sx1, yc, ax1, yc)
            S.text_mm(fig, (sx1 + ax1) / 2.0, yc - 1.0, lab, fontsize=PT_MATH, ha="center", color=COL[st])
            ok = (top < yc < y_split) if st == "A" else (y_split < yc < bot)
            check(f"v20_A_{dn}_arrow_{st}_on_its_sign", ok)
        bottoms.append(ys["B"][1])
    return max(bottoms)


def a_height(blocks):
    return V18.C_BOX_DY + max(half_height(blocks, dn) for dn in DIRS)


# ====================================================================================== B right: forests side by side
def forest_height(row):
    return V18.B_TOP + 3.6 + (len(V18.B_ROWS) - 1) * row + 4.0 + 6.8


def panel_forests(fig, y0, B, rep, row):
    title_only(fig, RX + 0.2, y0, "Assembly-level differences")
    labs = [f"{words} ({sym})" for q_, words, sym, *_ in V18.B_ROWS]
    lab_w = max(tw(fig, s_, PT_MATH) for s_ in labs)
    x_lab = RX + 0.2 + lab_w
    x_ax0 = x_lab + 1.2
    val_w = max(tw(fig, fmt_s(B[(dn, q_)][0]), PT_TICK) for dn in DIRS for q_, *_ in V18.B_ROWS)
    ax_w = (R_RIGHT - x_ax0 - B_FOREST_GAP) / 2.0
    k_ = (ax_w - B_PAD_L - B_GAP_V - val_w) / (B_SPINE[1] - B_SPINE[0])
    xlim = (B_SPINE[0] - B_PAD_L / k_, B_SPINE[1] + (B_GAP_V + val_w) / k_)
    yb = y0 + V18.B_TOP
    ys = [yb + 5.6 + r * row for r in range(len(V18.B_ROWS))]
    for r, s_ in enumerate(labs):
        S.text_mm(fig, x_lab, ys[r] + 1.0, s_, fontsize=PT_MATH, ha="right")
    ax_y = yb + 3.6
    ax_h = (ys[-1] - ys[0]) + 4.0
    rep["B"] = dict(row_pitch=round(row, 3), mm_per_unit=round(k_, 3), axis_w=round(ax_w, 2), spine=list(B_SPINE),
                    label_right=round(x_lab, 2), x_zero={})
    for n, dn in enumerate(DIRS):
        x0 = x_ax0 + n * (ax_w + B_FOREST_GAP)
        x_zero = x0 + (0.0 - xlim[0]) * k_
        S.text_mm(fig, x_zero, yb + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
        ax = S.ax_mm(fig, x0, ax_y, ax_w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(ax_y + ax_h, ax_y)
        ax.plot([0.0, 0.0], [ys[0] - 2.0, ax_y + ax_h], color=S.MUTED, lw=0.5, zorder=1, solid_capstyle="butt")
        printed = []
        for r, (q_, words, sym, col, ms) in enumerate(V18.B_ROWS):
            d, lo, hi = B[(dn, q_)]
            check(f"v20_B_{dn}_{q_}_inside_axis", B_SPINE[0] <= lo and hi <= B_SPINE[1])
            ax.plot([lo, hi], [ys[r], ys[r]], color=col, lw=0.9 if q_ != "q" else 1.2, solid_capstyle="butt", zorder=3)
            ax.scatter([d], [ys[r]], s=ms, color=col, edgecolors="white", linewidths=0.4, zorder=4)
            ax.text(xlim[1], ys[r], fmt_s(d), ha="right", va="center", fontsize=PT_TICK, color=INK)
            printed.append(fmt_s(d))
        ax.set_yticks([])
        ax.set_xticks(list(B_TICKS))
        ax.set_xticklabels([fmt_s(t, 1) if t else "0" for t in B_TICKS])
        F2.clean_axis(ax, keep=("bottom",))
        ax.spines["bottom"].set_bounds(*B_SPINE)
        S.text_mm(fig, x_zero, ax_y + ax_h + 6.0, "ASD − TD (SD units)", fontsize=PT_LAB, ha="center")
        rep["B"]["x_zero"][dn] = round(x_zero - x0, 3)
        rep["B"][dn] = dict(printed=printed, axis_x=[round(x0, 2), round(x0 + ax_w, 2)])
    check("v20_B_zero_same_relative_position", abs(rep["B"]["x_zero"]["max"] - rep["B"]["x_zero"]["min"]) < 1e-9)
    return ax_y + ax_h + 6.8


# ====================================================================================== C left: schematic + brains
def panel_schematic(fig, y0, X, gp, rep):
    """v19 panel D (v18 code) at the left column, letter C."""
    title = "Same pattern as connections"
    V17.letter(fig, LX, y0, 2, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, V18.MATH["qFC"], fontsize=PT_LAB)
    check("v20_C_equation_fits", x_eq + tw(fig, V18.MATH["qFC"], PT_LAB) <= L_RIGHT)
    bx = LX + 0.6
    S.text_mm(fig, bx, y0 + V18.SCH_LAB_DY, vdir("max"), fontsize=PT_TITLE)
    bw = V18.draw_glass(fig, gp, V18.SCH_VIEW, bx, y0 + V18.SCH_BRAIN_DY, V18.SCH_BRAIN_H)
    nx = bx + bw + V18.D_NET_GAP
    V18.node_link(fig, nx, y0 + V18.SCH_BRAIN_DY, V18.D_NET_W, V18.SCH_BRAIN_H)
    kx = nx + V18.D_NET_W + V18.D_KEY_GAP
    tx = kx + V18.F_GLYPH + 0.8
    yl = y0 + V18.SCH_BRAIN_DY + 2.9
    rights = []
    for m, (rel, fc_up, q_up) in enumerate([("within", True, True), ("between", False, True)]):
        yy = yl + m * 7.0
        kw = dict(dashes=(2.6, 1.6), dash_capstyle="butt") if rel == "between" else dict(solid_capstyle="butt")
        F2.fig_line(fig, [kx, kx + V18.F_GLYPH], [yy - 0.9, yy - 0.9], color=V18.EDGE_GREY, lw=0.8, **kw)
        S.text_mm(fig, tx, yy, V18.MATH[rel], fontsize=PT_MATH)
        S.text_mm(fig, tx, yy + 3.1, V18.rule(fc_up, q_up), fontsize=PT_MATH)
        rights += [tx + tw(fig, V18.MATH[rel], PT_MATH), tx + tw(fig, V18.rule(fc_up, q_up), PT_MATH)]
    check("v20_C_schematic_key_fits", max(rights) <= L_RIGHT, right=round(max(rights), 2))
    rep["C_schematic"] = dict(key_right=round(max(rights), 2))
    return y0 + V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6


def brain(fig, xy, x, y, w, rows, node_colour, cscale):
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = V18.LW_E0 + (V18.LW_E1 - V18.LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HI if float(r.delta_fc_pooled) > 0 else FC_LO,
                lw=lw, alpha=V18.EDGE_ALPHA, zorder=4, clip_on=False, solid_capstyle="round")
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    ax.scatter(xy[act, 0], xy[act, 1], s=CB_NODE_AREA, c=[node_colour[k] for k in act], edgecolors="white",
               linewidths=V18.NODE_EW, zorder=6, clip_on=False)
    S.text_mm(fig, x + 0.4, y + 2.4, "L", fontsize=PT_TICK)
    S.text_mm(fig, x + w - 0.4, y + 2.4, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(len(act)),
                       n_higher=int((rows.delta_fc_pooled > 0).sum()), n_lower=int((rows.delta_fc_pooled < 0).sum()))


def panel_brains(fig, y, X, f_sel, rep, h, cscale):
    _, node_colour = V18.f_node_colours(X)
    xy = G.project(X["at"].xyz, "dorsal")
    w = h / G.view_aspect("dorsal")
    span = L_RIGHT - LX
    rep["C_brains"] = dict(w=round(w, 2), h=round(h, 2), top=round(y + CB_TOP_DY - CB_LAB_DY, 2), rows={})
    end = y
    for n, dn in enumerate(DIRS):
        xc = LX + span * (0.25 + 0.5 * n)
        x = xc - w / 2.0
        S.text_mm(fig, xc, y, vdir(dn), fontsize=PT_MATH, ha="center")
        rows = pd.concat([f_sel[dn][0][c]["rows"] for c in ("hyper", "hypo")], ignore_index=True)
        check(f"v20_C_{dn}_40_edges", len(rows) == 2 * V18.N_PER_SIGN and len(set(zip(rows.i, rows.j))) == 40)
        end, bi = brain(fig, xy, x, y + CB_TOP_DY - CB_LAB_DY, w, rows, node_colour, cscale)
        check(f"v20_C_{dn}_20_20", bi["n_higher"] == 20 and bi["n_lower"] == 20)
        rep["C_brains"]["rows"][dn] = dict(x=round(x, 2), **bi)
    check("v20_C_brains_apart", LX + span * 0.25 + w / 2.0 + 2.0 <= LX + span * 0.75 - w / 2.0)
    return end


# ====================================================================================== C right: E without its key
def e_height():
    return V18.e_height() - E_SHIFT


def panel_matrices(fig, ov, y0, X, rep):
    """v19 panel E (title without letter; no key line, so headers and matrices sit E_SHIFT higher)."""
    title_end = title_only(fig, RX + 0.2, y0, "Pattern-weighted FC changes")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, V18.MATH["dq"], fontsize=PT_LAB)
    check("v20_E_equation_fits", x_eq + tw(fig, V18.MATH["dq"], PT_LAB) <= R_RIGHT)
    mx1, mx2, mx3 = V18.e_geometry()
    E_M, E_OP, n = V18.E_M, V18.E_OP, 100
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    kk = E_M / n
    yh = y0 + V18.E_HDR - E_SHIFT
    S.text_mm(fig, mx1 + E_M / 2.0, yh, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx2 + E_M / 2.0, yh, "Pattern " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx3 + E_M / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
    rep["E"] = dict(dfc_lim=lim, constrained_lim=lim_c, rows={})
    for r, dn in enumerate(DIRS):
        my = y0 + V18.E_TOP - E_SHIFT + r * (E_M + V18.E_ROW_GAP)
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        S.text_mm(fig, RX + 0.2, my + E_M / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        V17B.matrix_axes(fig, mx1, my, E_M, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=V18.PUOR, lim=lim)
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
        V17B.matrix_axes(fig, mx3, my, E_M, disp, n, nA, cmap=V18.PUOR, lim=lim_c)
        V17B.margins(fig, mx3, my, E_M, nA, n, letters=False)
        inset = 3.4
        for (r1, c1), mark in (((nA, nA), "+"), ((n, n), "+"), ((nA, n), "−"), ((n, nA), "−")):
            S.text_mm(fig, mx3 + (c1 - inset) * kk - 0.55, my + (r1 - inset) * kk + 0.2, mark, fontsize=7.0,
                      fontweight="bold", ha="center", color="#3C3C3C", path_effects=halo_s, gid="W_sign_mark")
        rep["E"]["rows"][dn] = dict(matrix_top=round(my, 2))
    my2 = y0 + V18.E_TOP - E_SHIFT + E_M + V18.E_ROW_GAP
    ycb = my2 + E_M + V18.E_CB_DY
    cb = S.hcolorbar(fig, mx1 + 2.0, ycb, E_M - 4.0, V18.E_CB_H, V18.PUOR, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)])
    cb.ax.tick_params(labelsize=PT_TICK)
    tl_c = [fmt_s(-lim_c, 4), "0", fmt_s(lim_c, 4)]
    cb2_x, cb2_w = mx3 + 3.0, E_M - 7.0
    cb2 = S.hcolorbar(fig, cb2_x, ycb, cb2_w, V18.E_CB_H, V18.PUOR, -lim_c, lim_c, ticks=[-lim_c, 0.0, lim_c],
                      ticklabels=tl_c)
    cb2.ax.tick_params(labelsize=PT_TICK)
    lab_c = rf"$2|{it('W')}_{{{it('ij')}}}|\,\Delta{rm('FC')}_{{{it('ij')}}}$"
    x_lab = cb2_x - tw(fig, tl_c[0], PT_TICK) / 2.0 - 1.0
    S.text_mm(fig, x_lab, ycb + V18.E_CB_H / 2.0, lab_c, fontsize=PT_MATH, ha="right", va="center")
    return ycb + V18.E_CB_H + 3.2


def shared_key(fig, y):
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("line", "FC higher in ASD", gap=5.0, w=4.0, style=dict(color=FC_HI, lw=1.6))
    k.add("line", "FC lower in ASD", gap=0.0, w=4.0, style=dict(color=FC_LO, lw=1.6))
    x = (W_PAGE - k.width()) / 2.0
    k.draw(x, y)
    return x, x + k.width()


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    blocks = V19.make_blocks(plans, C_BRAIN_H)
    gp = V18.schematic_plan(X)
    log(f"  glass: {round(time.time() - t0, 1)} s")
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    Ly = {"A": 1.0}
    hA = a_height(blocks)
    Ly["B"] = Ly["A"] + hA + GAP
    hB_left = V18.A_Q_DY + 1.0
    b_row = min(max((hB_left - forest_height(0.0)) / (len(V18.B_ROWS) - 1), B_ROW_MIN), B_ROW_MAX)
    hB = max(hB_left, forest_height(b_row))
    Ly["C"] = Ly["B"] + hB + GAP
    hE = e_height()
    h_sch = V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6
    h_brain = hE + CB_OVER - (h_sch + CB_TOP_DY)
    hC = max(hE, h_sch + CB_TOP_DY + h_brain)
    y_key = Ly["C"] + hC + KEY_DY
    H = float(np.ceil(y_key + 1.2 + 1.0))
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly))
    ends = {}
    ends["A"] = panel_a(fig, ov, Ly["A"], X, blocks, rep)
    ends["B_left"] = with_letter(1, V18.panel_a, fig, Ly["B"], X, gp, rep)
    ends["B_right"] = panel_forests(fig, Ly["B"], B, rep, b_row)
    sch_end = panel_schematic(fig, Ly["C"], X, gp, rep)
    ends["C_left"] = panel_brains(fig, sch_end + CB_LAB_DY, X, f_sel, rep, h_brain, cscale)
    ends["C_right"] = panel_matrices(fig, ov, Ly["C"], X, rep)
    kx = shared_key(fig, y_key)
    rep["key"] = dict(y=round(y_key, 2), x=[round(kx[0], 2), round(kx[1], 2)])
    check("v20_row_A_before_B", ends["A"] <= Ly["B"] - GAP + 1e-6)
    check("v20_row_B_before_C", max(ends["B_left"], ends["B_right"]) <= Ly["C"] - GAP + 1e-6)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["rows"] = {"A": dict(top=Ly["A"], bottom_left=round(ends["A"], 2), bottom_right=round(ends["A"], 2)),
                   "B": dict(top=round(Ly["B"], 2), bottom_left=round(ends["B_left"], 2),
                             bottom_right=round(ends["B_right"], 2)),
                   "C": dict(top=round(Ly["C"], 2), bottom_left=round(ends["C_left"], 2),
                             bottom_right=round(ends["C_right"], 2))}
    rep["gaps"] = dict(A_B=round(Ly["B"] - ends["A"], 2),
                       B_C=round(Ly["C"] - max(ends["B_left"], ends["B_right"]), 2))
    lay = V18.text_report(fig)
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    check("v20_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v20_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v20_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v20_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v20_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v20_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B)
