"""Figure 3, v23 (2026-11-19): the author's third mock-up - row C in two sub-rows.

  A, B  as v22.
  C     upper sub-row: left, the schematic "Same pattern as connections" (letter C, q formula on the title line; its
        body centred vertically between the title line and the key line); right, "Pattern-weighted FC changes" (title
        and Delta q formula on the same title line) in the v20 / v22 form - two rows v_max / v_min of Delta FC (.)
        Pattern W -> Constrained Delta FC with horizontal colour bars below - at a smaller matrix size.  The FC higher /
        lower key line sits at the bottom of the left part, above the left end of the lower sub-row.
        lower sub-row: four items across the page - v_max ring + dorsal brain (left half), v_min ring + dorsal brain
        (right half); pattern label at the top-left of each ring; L / R on the brains; nodes 15 pt^2 (v20b).
Data, colours and ring assertions as v21 / v22.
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
from matplotlib.patches import Circle  # noqa: E402

from pcfc.plotting import figure3_v18 as V18  # noqa: E402
from pcfc.plotting import figure3_v19 as V19  # noqa: E402
from pcfc.plotting import figure3_v20 as V20  # noqa: E402
from pcfc.plotting import figure3_v21 as V21  # noqa: E402
from pcfc.plotting import figure3_v22 as V22  # noqa: E402
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V17C, V17B, V17, V16, F2, FCART = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2, V18.FCART
check, tw, it, rm, vdir, fmt_s = V18.check, V18.tw, V18.it, V18.rm, V18.vdir, V18.fmt_s
patched = V22.patched

VERSION = "v23 (2026-11-19): third mock-up; row C = schematic | matrices, then 2 x (ring + brain) across the page"
STEM = "Figure3_v23"
W_PAGE, DIRS, INK = V18.W_PAGE, V18.DIRS, V18.INK
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
PT_TICK, PT_LAB, PT_TITLE, PT_MATH = V18.PT_TICK, V18.PT_LAB, V18.PT_TITLE, V18.PT_MATH
HEAD = V18.HEAD
H_LIMIT = 225.0
H_V20 = V22.H_V20
SCH_C_H = 20.0                      # schematic brain in row C (v20 18.5, v22 15.5)
M_S = 15.0                          # matrix side (v20 / v22 21 mm)
M_ROW_GAP = 3.6                     # matrix row 1 -> row 2 (v20 4.2)
M_LBL_W = 10.8                      # v_max / v_min label column left of the first matrix (as v20)
SUB_GAP = 3.0                       # upper sub-row -> lower sub-row
KEY_ABOVE = 2.6                     # key centre line -> upper sub-row bottom
RING_SCALE = V22.RING_SCALE         # 0.84
RING_BRAIN_GAP = 3.0
BRAIN_W = 32.0
NODE_AREA = V21.NODE_AREA           # 15 pt^2


def schematic_c(fig, y0, X, gp, rep, dy):
    """v20 row-C schematic (letter C, q formula on the title line) with the body moved down by dy."""
    title = "Same pattern as connections"
    V17.letter(fig, LX, y0, 2, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, V18.MATH["qFC"], fontsize=PT_LAB)
    check("v23_C_equation_fits", x_eq + tw(fig, V18.MATH["qFC"], PT_LAB) <= L_RIGHT)
    yb = y0 + dy
    bx = LX + 0.6
    S.text_mm(fig, bx, yb + V18.SCH_LAB_DY, vdir("max"), fontsize=PT_TITLE)
    bw = V18.draw_glass(fig, gp, V18.SCH_VIEW, bx, yb + V18.SCH_BRAIN_DY, V18.SCH_BRAIN_H)
    nx = bx + bw + V18.D_NET_GAP
    V18.node_link(fig, nx, yb + V18.SCH_BRAIN_DY + (V18.SCH_BRAIN_H - 18.5) / 2.0, V18.D_NET_W, 18.5)
    kx = nx + V18.D_NET_W + V18.D_KEY_GAP
    tx = kx + V18.F_GLYPH + 0.8
    yl = yb + V18.SCH_BRAIN_DY + 2.9 + (V18.SCH_BRAIN_H - 18.5) / 2.0
    rights = []
    for m, (rel, fc_up, q_up) in enumerate([("within", True, True), ("between", False, True)]):
        yy = yl + m * 7.0
        kw = dict(dashes=(2.6, 1.6), dash_capstyle="butt") if rel == "between" else dict(solid_capstyle="butt")
        F2.fig_line(fig, [kx, kx + V18.F_GLYPH], [yy - 0.9, yy - 0.9], color=V18.EDGE_GREY, lw=0.8, **kw)
        S.text_mm(fig, tx, yy, V18.MATH[rel], fontsize=PT_MATH)
        S.text_mm(fig, tx, yy + 3.1, V18.rule(fc_up, q_up), fontsize=PT_MATH)
        rights += [tx + tw(fig, V18.MATH[rel], PT_MATH), tx + tw(fig, V18.rule(fc_up, q_up), PT_MATH)]
    check("v23_C_schematic_fits", max(rights) <= L_RIGHT, right=round(max(rights), 2))
    rep["C_schematic"] = dict(brain_h=V18.SCH_BRAIN_H, brain_w=round(bw, 2), body_dy=round(dy, 2),
                              key_right=round(max(rights), 2))
    return yb + V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6


def m_geometry(x_lbl):
    mx1 = x_lbl + M_LBL_W
    mx2 = mx1 + M_S + V18.E_OP
    mx3 = mx2 + M_S + V18.E_AR
    return mx1, mx2, mx3


def m_height():
    return 10.0 + 2 * M_S + M_ROW_GAP + V18.E_CB_DY + V18.E_CB_H + 3.2


def panel_matrices(fig, ov, y0, X, rep):
    """v20 block (title on the title line, no key line) at matrix side M_S, centred in the right column."""
    title = "Pattern-weighted FC changes"
    t_w = F2.tw(fig, title, PT_TITLE, "bold") + 4.0 + tw(fig, V18.MATH["dq"], PT_LAB)
    blk_w = M_LBL_W + 3 * M_S + V18.E_OP + V18.E_AR + 3.0
    x_lbl = RX + 0.2 + max(0.0, (R_RIGHT - RX - 0.2 - blk_w) / 2.0)
    x_t = RX + 0.2
    title_end = V20.title_only(fig, x_t, y0, title)
    S.text_mm(fig, title_end + 4.0, y0 + HEAD - 0.2, V18.MATH["dq"], fontsize=PT_LAB)
    check("v23_E_title_fits", x_t + t_w <= R_RIGHT, right=round(x_t + t_w, 2))
    mx1, mx2, mx3 = m_geometry(x_lbl)
    s, n = M_S, 100
    kk = s / n
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.4, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    yh = y0 + 7.4
    S.text_mm(fig, mx1 + s / 2.0, yh, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx2 + s / 2.0, yh, "Pattern " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx3 + s / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
    rep["E"] = dict(matrix=s, x=[round(mx1, 2), round(mx2, 2), round(mx3, 2)], rows={})
    for r, dn in enumerate(DIRS):
        my = y0 + 10.0 + r * (s + M_ROW_GAP)
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        S.text_mm(fig, x_lbl, my + s / 2.0 + 1.1, vdir(dn), fontsize=PT_TITLE)
        V17B.matrix_axes(fig, mx1, my, s, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=V18.PUOR, lim=lim)
        V17B.margins(fig, mx1, my, s, nA, n)
        ox, oy = mx1 + s + V18.E_OP / 2.0 - 0.7, my + s / 2.0
        ov.add_patch(Circle((ox, oy), 1.1, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
        ov.add_patch(Circle((ox, oy), 0.28, facecolor=INK, edgecolor="none", zorder=6))
        Wo = X[f"W_{dn}"][np.ix_(order, order)]
        V17B.matrix_axes(fig, mx2, my, s, V17C.w_image(Wo, nA, X["W_ref"]), n, nA)
        V17B.margins(fig, mx2, my, s, nA, n, letters=False)
        for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                          ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
            S.text_mm(fig, mx2 + (c0 + c1) / 2.0 * kk, my + (r0 + r1) / 2.0 * kk + 1.2, mark, fontsize=8.5,
                      fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
        V17B.arrow(ov, mx2 + s + 0.9, my + s / 2.0, mx3 - 1.4 - 0.6, my + s / 2.0)
        Co = X[f"Cm_{dn}"][np.ix_(order, order)]
        disp = np.abs(Co) * np.sign(X["dfc_matrix"][np.ix_(order, order)])
        V17B.matrix_axes(fig, mx3, my, s, disp, n, nA, cmap=V18.PUOR, lim=lim_c)
        V17B.margins(fig, mx3, my, s, nA, n, letters=False)
        inset = 4.4
        for (r1, c1), mark in (((nA, nA), "+"), ((n, n), "+"), ((nA, n), "−"), ((n, nA), "−")):
            S.text_mm(fig, mx3 + (c1 - inset) * kk - 0.5, my + (r1 - inset) * kk + 0.2, mark, fontsize=6.5,
                      fontweight="bold", ha="center", color="#3C3C3C", path_effects=halo_s, gid="W_sign_mark")
        rep["E"]["rows"][dn] = dict(matrix_top=round(my, 2))
    ycb = y0 + 10.0 + 2 * s + M_ROW_GAP + V18.E_CB_DY
    cb = S.hcolorbar(fig, mx1 + 1.0, ycb, s - 2.0, V18.E_CB_H, V18.PUOR, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)])
    cb.ax.tick_params(labelsize=PT_TICK)
    tl_c = [fmt_s(-lim_c, 4), "0", fmt_s(lim_c, 4)]
    cb2 = S.hcolorbar(fig, mx3, ycb, s, V18.E_CB_H, V18.PUOR, -lim_c, lim_c, ticks=[-lim_c, 0.0, lim_c],
                      ticklabels=tl_c)
    cb2.ax.tick_params(labelsize=PT_TICK)
    gap_t = s / 2.0 - tw(fig, tl_c[0], PT_TICK) / 2.0 - tw(fig, "0", PT_TICK) / 2.0
    check("v23_E_cbar2_ticks_apart", gap_t >= 0.6, gap=round(gap_t, 2))
    check("v23_E_cbar2_inside_page", mx3 + s + tw(fig, tl_c[2], PT_TICK) / 2.0 <= R_RIGHT)
    lab_c = rf"$2|{it('W')}_{{{it('ij')}}}|\,\Delta{rm('FC')}_{{{it('ij')}}}$"
    x_lab = mx3 - tw(fig, tl_c[0], PT_TICK) / 2.0 - 1.0
    S.text_mm(fig, x_lab, ycb + V18.E_CB_H / 2.0, lab_c, fontsize=PT_MATH, ha="right", va="center")
    check("v23_E_cbar_label_clear", x_lab - tw(fig, lab_c, PT_MATH) >= mx1 + s - 1.0 + tw(fig, fmt_s(lim, 2), PT_TICK) / 2.0 + 0.8)
    return ycb + V18.E_CB_H + 3.2


def key_line(fig, x, y):
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("line", "FC higher in ASD", gap=5.0, w=4.0, style=dict(color=V18.FC_HI, lw=1.6))
    k.add("line", "FC lower in ASD", gap=0.0, w=4.0, style=dict(color=V18.FC_LO, lw=1.6))
    k.draw(x, y)
    return x + k.width()


def pairs_row(fig, y, X, rows_by, rep, cscale):
    sm = X["sm"]
    hemi = sm.hemi.to_numpy(str)
    _, node_colour = V18.f_node_colours(X)
    xy = G.project(X["at"].xyz, "dorsal")
    bw = BRAIN_W
    bh = bw * G.view_aspect("dorsal")
    box = V17C.D_CH_BOX
    total = box + RING_BRAIN_GAP + bw
    V20.CB_NODE_AREA = NODE_AREA
    rep["pairs"] = dict(ring_box=round(box, 2), ring_outer_diam=round(2 * V17C.CH_R_B1, 2),
                        ring_with_labels=round(2 * V17C.ring_extent(), 2), brain_w=round(bw, 2), brain_h=round(bh, 2),
                        rows={})
    end = y
    for n, dn in enumerate(DIRS):
        x0 = LX + n * (RX - LX) + (L_RIGHT - LX - total) / 2.0
        tt = rows_by[dn]
        ang, groups, quads = V17C.ring_layout(sm, dn)
        cx, cy = x0 + box / 2.0, y + bh / 2.0
        info = V17C.ring(fig, cx, cy, ang, groups, tt, cscale, dn)
        ii, jj = tt.i.to_numpy(int), tt.j.to_numpy(int)
        n_between = int((tt.set_relation == "between").sum())
        n_inter = int((hemi[ii] != hemi[jj]).sum())
        check(f"v23_{dn}_ring_40_chords", info["n_chords"] == 40 and info["n_fc_higher"] == 20 and info["n_fc_lower"] == 20)
        check(f"v23_{dn}_ring_AB_crossings_eq_between", info["n_top_bottom"] == n_between)
        check(f"v23_{dn}_ring_LR_crossings_eq_interhemispheric", info["n_left_right"] == n_inter)
        check(f"v23_{dn}_ring_top_is_A", bool(np.all((np.sin(np.deg2rad(ang)) > 0) == (sm[f"set_{dn}"].to_numpy(str) == "A"))))
        check(f"v23_{dn}_ring_left_is_LH", bool(np.all((np.cos(np.deg2rad(ang)) < 0) == (hemi == "LH"))))
        S.text_mm(fig, x0 + 0.2, y + 2.6, vdir(dn), fontsize=PT_MATH)
        bx = x0 + box + RING_BRAIN_GAP
        end, bi = V20.brain(fig, xy, bx, y, bw, tt, node_colour, cscale)
        check(f"v23_{dn}_brain_eq_ring_edges", bi["n_edges"] == info["n_chords"])
        rep["pairs"]["rows"][dn] = dict(x=round(x0, 2), ring=dict(info, n_between=n_between, n_interhemispheric=n_inter),
                                        brain=bi)
    return end


def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    blocks = V19.make_blocks(plans, V20.C_BRAIN_H)
    with patched(V18, **V22.SCH):
        gp_b = V18.schematic_plan(X)
    with patched(V18, SCH_BRAIN_H=SCH_C_H):
        gp_c = V18.schematic_plan(X)
    log(f"  glass: {round(time.time() - t0, 1)} s")
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    rows_by = V21.pair_rows(X, f_sel)
    Ly = {"A": 1.0}
    hA = V20.a_height(blocks)
    Ly["B"] = Ly["A"] + hA + V20.GAP
    with patched(V18, **V22.SCH):
        hB_left = V18.A_Q_DY + 1.0
    b_row = min(max((hB_left - V20.forest_height(0.0)) / (len(V18.B_ROWS) - 1), V20.B_ROW_MIN), V20.B_ROW_MAX)
    hB = max(hB_left, V20.forest_height(b_row))
    Ly["C"] = Ly["B"] + hB + V20.GAP
    hM = m_height()
    y_key = Ly["C"] + hM - KEY_ABOVE
    body_top, body_bot = V18.SCH_LAB_DY - 2.6, V18.SCH_BRAIN_DY + SCH_C_H + 0.6     # body extent at dy = 0
    room_top, room_bot = HEAD + 1.6, hM - KEY_ABOVE - 3.0
    dy = max(0.0, ((room_top + room_bot) - (body_top + body_bot)) / 2.0)
    Ly["C_low"] = Ly["C"] + hM + SUB_GAP
    with patched(V17C, **V22.ring_consts(RING_SCALE)):
        bh = BRAIN_W * G.view_aspect("dorsal")
        need = max(bh, 2 * V17C.ring_extent())
    px = 25.4 / V18.DPI
    H = H_V20 + np.ceil((Ly["C_low"] + need + 1.6 - H_V20) / px) * px
    check("v23_page_le_225", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly), schematic_B=dict(V22.SCH))
    ends = {}
    ends["A"] = V20.panel_a(fig, ov, Ly["A"], X, blocks, rep)
    with patched(V18, **V22.SCH):
        ends["B_left"] = V20.with_letter(1, V18.panel_a, fig, Ly["B"], X, gp_b, rep)
    ends["B_right"] = V20.panel_forests(fig, Ly["B"], B, rep, b_row)
    with patched(V18, SCH_BRAIN_H=SCH_C_H):
        ends["C_schematic"] = schematic_c(fig, Ly["C"], X, gp_c, rep, dy)
    check("v23_schematic_above_key", ends["C_schematic"] <= y_key - 2.4, end=round(ends["C_schematic"], 2),
          key=round(y_key, 2))
    ends["C_matrices"] = panel_matrices(fig, ov, Ly["C"], X, rep)
    kr = key_line(fig, LX + 4.4, y_key)
    rep["key"] = dict(y=round(y_key, 2), x=[LX + 4.4, round(kr, 2)])
    with patched(V17C, **V22.ring_consts(RING_SCALE)):
        ends["C_pairs"] = pairs_row(fig, Ly["C_low"], X, rows_by, rep, cscale)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["rows"] = {"A": dict(top=Ly["A"], bottom_left=round(ends["A"], 2), bottom_right=round(ends["A"], 2)),
                   "B": dict(top=round(Ly["B"], 2), bottom_left=round(ends["B_left"], 2),
                             bottom_right=round(ends["B_right"], 2)),
                   "C upper": dict(top=round(Ly["C"], 2), bottom_left=round(y_key + 1.0, 2),
                                   bottom_right=round(ends["C_matrices"], 2)),
                   "C lower": dict(top=round(Ly["C_low"], 2), bottom_left=round(ends["C_pairs"], 2),
                                   bottom_right=round(ends["C_pairs"], 2))}
    lay = V18.text_report(fig)
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    check("v23_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v23_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v23_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v23_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v23_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v23_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H:.2f} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B)
