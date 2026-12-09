"""Figure 3, v21 (2026-11-19): v20b with circular (chord) diagrams in row C.

Rows A and B: as v20 / v20b (same functions, same positions).
Row C, left: the schematic (letter C, "Same pattern as connections") and, under it, one row per pattern: the v17c
ring (figure3_v17c.ring_layout / ring: assembly A upper half with a red outer arc, B lower half with a blue arc,
left-hemisphere regions left of the divider and right-hemisphere regions right of it, L / R outside, Yeo-7 network
arcs, equal gaps only at the four quadrant boundaries, pale assembly tints inside) with the same 40 connections as the
dorsal brain beside it (orange higher / purple lower FC in ASD; chord width = edge width; no black chords); "v_max" /
"v_min" once per pattern (top-left corner of the ring box).  Dorsal brains as v20b (nodes 15 pt^2), larger.
Row C, right ("Pattern-weighted FC changes", no letter): the v20 matrices re-arranged so the block is as tall as the
left one: columns v_max | v_min, rows Delta FC (ASD - TD), (.) Pattern W = v v^T, -> Constrained Delta FC; larger
matrices; vertical colour bars beside rows 1 and 3.  One FC higher / lower key line under the row (as v20).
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
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V17C, V17B, V17, V16, F2, FCART = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2, V18.FCART
it, rm, vdir, fmt_s, tw, check = V18.it, V18.rm, V18.vdir, V18.fmt_s, V18.tw, V18.check

VERSION = "v21 (2026-11-19): v20b + chord rings in row C; matrices as columns v_max | v_min"
STEM = "Figure3_v21"
W_PAGE, DIRS, INK = V18.W_PAGE, V18.DIRS, V18.INK
PT_TICK, PT_LAB, PT_TITLE, PT_MATH = V18.PT_TICK, V18.PT_LAB, V18.PT_TITLE, V18.PT_MATH
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
H_LIMIT = 225.0
NODE_AREA = 15.0                    # v20b
ROW_C_H = 114.0                     # target height of row C (both blocks), fits the 225-mm page
# left block
PAIR_GAP_TOP = 2.6                  # schematic end -> first pair row
PAIR_GAP = 3.0                      # between the two pair rows
RING_BOX = V17C.D_CH_BOX            # 36 mm (v17c)
RING_BRAIN_GAP = 3.0
# right block
M_COL_LBL = 7.6                     # column labels baseline below the top
M_HDR1 = 11.2                       # row-1 header baseline
M_TOP = 13.8                        # row-1 matrix top
M_GAP = 7.0                         # matrix bottom -> next matrix top (header + operator inside)
M_LET = 4.2                         # matrix left edge - block / previous column (room for the A / B strip letters)
M_COL_GAP = 5.8
CB_W, CB_GAP = 1.2, 1.8


def ring_extent():
    return V17C.ring_extent()        # half height incl. the A / B labels


def pair_rows(X, f_sel):
    out = {}
    for dn in DIRS:
        out[dn] = pd.concat([f_sel[dn][0][c]["rows"] for c in ("hyper", "hypo")], ignore_index=True)
    return out


def panel_pairs(fig, y, X, rows_by, rep, row_h, cscale):
    sm = X["sm"]
    hemi = sm.hemi.to_numpy(str)
    _, node_colour = V18.f_node_colours(X)
    xy = G.project(X["at"].xyz, "dorsal")
    bh = row_h
    bw = bh / G.view_aspect("dorsal")
    total = RING_BOX + RING_BRAIN_GAP + bw
    x0 = LX + (L_RIGHT - LX - total) / 2.0
    check("v21_pairs_fit_column", x0 >= LX - 1e-6, x0=round(x0, 2))
    rep["pairs"] = dict(ring_box=RING_BOX, ring_outer_diam=2 * V17C.CH_R_B1, ring_chord_diam=2 * V17C.CH_R_IN,
                        brain_w=round(bw, 2), brain_h=round(bh, 2), x0=round(x0, 2), rows={})
    V20.CB_NODE_AREA = NODE_AREA
    end = y
    for n, dn in enumerate(DIRS):
        yr = y + n * (row_h + PAIR_GAP)
        tt = rows_by[dn]
        ang, groups, quads = V17C.ring_layout(sm, dn)
        cx, cy = x0 + RING_BOX / 2.0, yr + row_h / 2.0
        info = V17C.ring(fig, cx, cy, ang, groups, tt, cscale, dn)
        ii, jj = tt.i.to_numpy(int), tt.j.to_numpy(int)
        n_between = int((tt.set_relation == "between").sum())
        n_inter = int((hemi[ii] != hemi[jj]).sum())
        check(f"v21_{dn}_ring_40_chords", info["n_chords"] == 40 and info["n_fc_higher"] == 20 and info["n_fc_lower"] == 20)
        check(f"v21_{dn}_ring_AB_crossings_eq_between", info["n_top_bottom"] == n_between,
              ring=info["n_top_bottom"], between=n_between)
        check(f"v21_{dn}_ring_LR_crossings_eq_interhemispheric", info["n_left_right"] == n_inter,
              ring=info["n_left_right"], inter=n_inter)
        check(f"v21_{dn}_ring_top_is_A", bool(np.all((np.sin(np.deg2rad(ang)) > 0) == (sm[f"set_{dn}"].to_numpy(str) == "A"))))
        check(f"v21_{dn}_ring_left_is_LH", bool(np.all((np.cos(np.deg2rad(ang)) < 0) == (hemi == "LH"))))
        check(f"v21_{dn}_ring_inside_row", cy - ring_extent() >= yr - 1.0 and cy + ring_extent() <= yr + row_h + 1.0)
        S.text_mm(fig, x0 + 0.2, yr + 2.6, vdir(dn), fontsize=PT_MATH)
        bx = x0 + RING_BOX + RING_BRAIN_GAP
        end, bi = V20.brain(fig, xy, bx, yr, bw, tt, node_colour, cscale)
        check(f"v21_{dn}_brain_eq_ring_edges", bi["n_edges"] == info["n_chords"])
        rep["pairs"]["rows"][dn] = dict(top=round(yr, 2), ring=dict(info, n_between=n_between, n_interhemispheric=n_inter,
                                                                     quadrants=quads), brain=bi)
    return end


# ====================================================================================== right block: matrices as columns
def vcolorbar(fig, x, y, w, h, cmap, lim, ticklabels, label):
    cax = S.ax_mm(fig, x, y, w, h)
    sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-lim, lim))
    cb = fig.colorbar(sm_, cax=cax, orientation="vertical")
    cb.set_ticks([-lim, 0.0, lim])
    cb.set_ticklabels(ticklabels)
    cb.ax.tick_params(labelsize=PT_TICK, length=1.2, width=0.4, pad=1.0, direction="out")
    cb.outline.set_linewidth(0.4)
    tl_w = max(tw(fig, t, PT_TICK) for t in ticklabels)
    xl = x + w + 1.0 + tl_w + 1.2
    t = S.text_mm(fig, xl, y + h / 2.0, label, fontsize=PT_MATH, rotation=90, ha="center", va="center")
    return xl + 1.6


def m_size(height):
    return (height - M_TOP - 2 * M_GAP - 1.0) / 3.0


def panel_matrices(fig, ov, y0, X, rep, s):
    title_end = V20.title_only(fig, RX + 0.2, y0, "Pattern-weighted FC changes")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + V18.HEAD - 0.2, V18.MATH["dq"], fontsize=PT_LAB)
    check("v21_E_equation_fits", x_eq + tw(fig, V18.MATH["dq"], PT_LAB) <= R_RIGHT)
    n = 100
    kk = s / n
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    mx = {"max": RX + M_LET, "min": RX + M_LET + s + M_COL_GAP}
    xc = (mx["max"] + mx["min"] + s) / 2.0
    tops = [y0 + M_TOP + r * (s + M_GAP) for r in range(3)]
    heads = [V17.MATH["dfc"], "Pattern " + V17.MATH["W"], rf"Constrained $\Delta{rm('FC')}$"]
    S.text_mm(fig, xc, y0 + M_HDR1, heads[0], fontsize=PT_MATH, ha="center")
    for r in (1, 2):
        S.text_mm(fig, xc, tops[r] - M_GAP + 4.4, heads[r], fontsize=PT_MATH, ha="center")
    head_half = max(tw(fig, h_, PT_MATH) for h_ in heads[1:]) / 2.0
    rep["E"] = dict(matrix=round(s, 2), x=dict((k, round(v, 2)) for k, v in mx.items()), tops=[round(t, 2) for t in tops])
    for dn in DIRS:
        x = mx[dn]
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        S.text_mm(fig, x + s / 2.0, y0 + M_COL_LBL, vdir(dn), fontsize=PT_TITLE, ha="center")
        V17B.matrix_axes(fig, x, tops[0], s, X["dfc_matrix"][np.ix_(order, order)], n, nA, cmap=V18.PUOR, lim=lim)
        V17B.margins(fig, x, tops[0], s, nA, n)
        # (.) between rows 1 and 2, arrow between rows 2 and 3, at the column centre
        oy = tops[0] + s + (M_GAP - 1.4) / 2.0 + 0.2
        ox = x + s / 2.0
        check(f"v21_E_{dn}_operator_clear_of_header", abs(ox - xc) - 1.2 >= head_half + 0.8,
              gap=round(abs(ox - xc) - 1.2 - head_half, 2))
        ov.add_patch(Circle((ox, oy), 1.2, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
        ov.add_patch(Circle((ox, oy), 0.3, facecolor=INK, edgecolor="none", zorder=6))
        Wo = X[f"W_{dn}"][np.ix_(order, order)]
        V17B.matrix_axes(fig, x, tops[1], s, V17C.w_image(Wo, nA, X["W_ref"]), n, nA)
        V17B.margins(fig, x, tops[1], s, nA, n, letters=False)
        for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                          ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
            S.text_mm(fig, x + (c0 + c1) / 2.0 * kk, tops[1] + (r0 + r1) / 2.0 * kk + 1.5, mark, fontsize=10.0,
                      fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
        V17B.arrow(ov, ox, tops[1] + s + 0.6, ox, tops[2] - 1.9)
        Co = X[f"Cm_{dn}"][np.ix_(order, order)]
        disp = np.abs(Co) * np.sign(X["dfc_matrix"][np.ix_(order, order)])
        V17B.matrix_axes(fig, x, tops[2], s, disp, n, nA, cmap=V18.PUOR, lim=lim_c)
        V17B.margins(fig, x, tops[2], s, nA, n, letters=False)
        inset = 3.4
        for (r1, c1), mark in (((nA, nA), "+"), ((n, n), "+"), ((nA, n), "−"), ((n, nA), "−")):
            S.text_mm(fig, x + (c1 - inset) * kk - 0.55, tops[2] + (r1 - inset) * kk + 0.2, mark, fontsize=7.0,
                      fontweight="bold", ha="center", color="#3C3C3C", path_effects=halo_s, gid="W_sign_mark")
    cbx = mx["min"] + s + CB_GAP
    r1 = vcolorbar(fig, cbx, tops[0] + 0.15 * s, CB_W, 0.7 * s, V18.PUOR, lim, [fmt_s(-lim, 2), "0", fmt_s(lim, 2)],
                   rf"$\Delta{rm('FC')}$")
    r3 = vcolorbar(fig, cbx, tops[2] + 0.15 * s, CB_W, 0.7 * s, V18.PUOR, lim_c,
                   [fmt_s(-lim_c, 4), "0", fmt_s(lim_c, 4)],
                   rf"$2|{it('W')}_{{{it('ij')}}}|\,\Delta{rm('FC')}_{{{it('ij')}}}$")
    check("v21_E_colourbars_inside_page", max(r1, r3) <= R_RIGHT, right=round(max(r1, r3), 2))
    rep["E"]["colourbar_right"] = round(max(r1, r3), 2)
    return tops[2] + s + 1.0


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    blocks = V19.make_blocks(plans, V20.C_BRAIN_H)
    gp = V18.schematic_plan(X)
    log(f"  glass: {round(time.time() - t0, 1)} s")
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    rows_by = pair_rows(X, f_sel)
    # rows A, B exactly as v20
    Ly = {"A": 1.0}
    hA = V20.a_height(blocks)
    Ly["B"] = Ly["A"] + hA + V20.GAP
    hB_left = V18.A_Q_DY + 1.0
    b_row = min(max((hB_left - V20.forest_height(0.0)) / (len(V18.B_ROWS) - 1), V20.B_ROW_MIN), V20.B_ROW_MAX)
    hB = max(hB_left, V20.forest_height(b_row))
    Ly["C"] = Ly["B"] + hB + V20.GAP
    h_sch = V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6
    row_h = (ROW_C_H - h_sch - PAIR_GAP_TOP - PAIR_GAP) / 2.0
    check("v21_pair_row_holds_ring", row_h >= 2 * ring_extent() - 2.0, row_h=round(row_h, 2))
    s = m_size(ROW_C_H)
    y_key = Ly["C"] + ROW_C_H + V20.KEY_DY
    # page height: v20's height plus a whole number of 600-dpi pixels, so rows A and B land on the same pixel grid
    # as v20b (matplotlib places content from the bottom edge; a fractional pixel offset would resample them)
    hE20 = V20.e_height()
    hC20 = max(hE20, h_sch + V20.CB_TOP_DY + (hE20 + V20.CB_OVER - (h_sch + V20.CB_TOP_DY)))
    H20 = float(np.ceil(Ly["C"] + hC20 + V20.KEY_DY + 1.2 + 1.0))
    px = 25.4 / V18.DPI
    H = H20 + np.ceil((y_key + 2.2 - H20) / px) * px
    check("v21_page_le_225", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly))
    ends = {}
    ends["A"] = V20.panel_a(fig, ov, Ly["A"], X, blocks, rep)
    ends["B_left"] = V20.with_letter(1, V18.panel_a, fig, Ly["B"], X, gp, rep)
    ends["B_right"] = V20.panel_forests(fig, Ly["B"], B, rep, b_row)
    sch_end = V20.panel_schematic(fig, Ly["C"], X, gp, rep)
    ends["C_left"] = panel_pairs(fig, sch_end + PAIR_GAP_TOP, X, rows_by, rep, row_h, cscale)
    ends["C_right"] = panel_matrices(fig, ov, Ly["C"], X, rep, s)
    kx = V20.shared_key(fig, y_key)
    rep["key"] = dict(y=round(y_key, 2), x=[round(kx[0], 2), round(kx[1], 2)])
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["rows"] = {"A": dict(top=Ly["A"], bottom_left=round(ends["A"], 2), bottom_right=round(ends["A"], 2)),
                   "B": dict(top=round(Ly["B"], 2), bottom_left=round(ends["B_left"], 2),
                             bottom_right=round(ends["B_right"], 2)),
                   "C": dict(top=round(Ly["C"], 2), bottom_left=round(ends["C_left"], 2),
                             bottom_right=round(ends["C_right"], 2))}
    lay = V18.text_report(fig)
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    check("v21_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v21_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v21_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v21_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v21_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v21_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B)
