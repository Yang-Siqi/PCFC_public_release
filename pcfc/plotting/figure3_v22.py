"""Figure 3, v22 (2026-11-19): the author's second mock-up - a shorter page.

  A  as v20 / v21 (two assemblies per pattern).
  B  left: "Regional activity to collective signal" (v20 row B left, drawn smaller: brain 15.5 mm instead of 18.5,
     traces / bar / y(t) / q formula moved up); right: the forests side by side (v20), row pitch set by the left block.
  C  left column: the schematic "Same pattern as connections" (same smaller brain) and, directly under it, the
     v20 "Pattern-weighted FC changes" block unchanged in form (two rows v_max / v_min of Delta FC (.) Pattern W ->
     Constrained Delta FC, horizontal colour bars), moved to the left column.  Right column: the FC higher / lower key
     line on the row's title line, then per pattern "ring + dorsal brain" (v21 pairs: v17c ring scaled by RING_SCALE,
     brain beside it), sized so the right column ends with the left one.
Data and checks as v21 (same 40 connections per pattern; ring crossings asserted).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pcfc.plotting import figure3_v18 as V18  # noqa: E402
from pcfc.plotting import figure3_v19 as V19  # noqa: E402
from pcfc.plotting import figure3_v20 as V20  # noqa: E402
from pcfc.plotting import figure3_v21 as V21  # noqa: E402
from pcfc.plotting.common import S, set_render_cache  # noqa: E402

V17C, V17B, V17, V16, F2 = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2
check, tw = V18.check, V18.tw

VERSION = "v22 (2026-11-19): second mock-up; C left = schematic + v20 matrices, C right = ring + brain pairs"
STEM = "Figure3_v22"
W_PAGE, DIRS = V18.W_PAGE, V18.DIRS
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
PT_MATH = V18.PT_MATH
H_LIMIT = 225.0
H_V20 = 175.0                       # v20 / v20b page height (row A is placed on the same 600-dpi pixel grid)
# smaller schematic (rows B and C); v20 values in brackets
SCH = dict(SCH_BRAIN_H=15.5,        # 18.5
           A_TR_H=5.2,              # 6.0
           A_BAR_DY=15.4, A_BAR_H=5.0,   # 16.6, 6.0
           A_Y_DY=21.4,             # 24.0
           A_Q_DY=30.0)             # 33.6
E_GAP = 2.6                         # schematic end -> matrices title
E_DX = LX - RX                      # matrices moved from the right column to the left one
RING_SCALE = 0.84                   # v17c ring radii x this (outer arc 22.7 mm; with labels about 28 mm)
PAIR_TOP = 5.4                      # row-C top -> first pair row (key line on the title line above)
PAIR_GAP = 2.6
NODE_AREA = V21.NODE_AREA           # 15 pt^2, as v20b


@contextmanager
def patched(mod, **kv):
    old = {k: getattr(mod, k) for k in kv}
    for k, v in kv.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def ring_consts(f):
    c = dict(CH_R_IN=11.0, CH_R_RING=12.25, CH_R_B0=12.6, CH_R_B1=13.5, D_CH_BOX=36.0)
    return {k: v * f for k, v in c.items()}


def key_line(fig, y):
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("line", "FC higher in ASD", gap=5.0, w=4.0, style=dict(color=V18.FC_HI, lw=1.6))
    k.add("line", "FC lower in ASD", gap=0.0, w=4.0, style=dict(color=V18.FC_LO, lw=1.6))
    x = RX + (R_RIGHT - RX - k.width()) / 2.0
    k.draw(x, y)
    return x, x + k.width()


def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    blocks = V19.make_blocks(plans, V20.C_BRAIN_H)
    with patched(V18, **SCH), patched(V17C, **ring_consts(RING_SCALE)), \
            patched(V21, RING_BOX=36.0 * RING_SCALE, PAIR_GAP=PAIR_GAP, LX=RX, L_RIGHT=R_RIGHT, NODE_AREA=NODE_AREA):
        gp = V18.schematic_plan(X)
        log(f"  glass: {round(time.time() - t0, 1)} s")
        f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
        cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
        rows_by = V21.pair_rows(X, f_sel)
        Ly = {"A": 1.0}
        hA = V20.a_height(blocks)
        Ly["B"] = Ly["A"] + hA + V20.GAP
        hB_left = V18.A_Q_DY + 1.0
        b_row = min(max((hB_left - V20.forest_height(0.0)) / (len(V18.B_ROWS) - 1), V20.B_ROW_MIN), V20.B_ROW_MAX)
        hB = max(hB_left, V20.forest_height(b_row))
        Ly["C"] = Ly["B"] + hB + V20.GAP
        h_sch = V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6
        Ly["C_E"] = Ly["C"] + h_sch + E_GAP
        hC = h_sch + E_GAP + V20.e_height()
        row_h = (hC - PAIR_TOP - PAIR_GAP) / 2.0
        px = 25.4 / V18.DPI
        H = H_V20 + np.ceil((Ly["C"] + hC + 2.0 - H_V20) / px) * px
        check("v22_page_le_225", H <= H_LIMIT, H=H)
        fig = S.new_figure(W_PAGE, H)
        V17C.setup_math()
        ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
        ov.set_zorder(20)
        rep = dict(version=VERSION, layout_y=dict(Ly), schematic=dict(SCH))
        ends = {}
        ends["A"] = V20.panel_a(fig, ov, Ly["A"], X, blocks, rep)
        ends["B_left"] = V20.with_letter(1, V18.panel_a, fig, Ly["B"], X, gp, rep)
        ends["B_right"] = V20.panel_forests(fig, Ly["B"], B, rep, b_row)
        sch_end = V20.panel_schematic(fig, Ly["C"], X, gp, rep)
        check("v22_schematic_fits", sch_end <= Ly["C_E"] - 1.0)
        with patched(V20, RX=LX, R_RIGHT=L_RIGHT), patched(V18, E_MX1=V18.E_MX1 + E_DX):
            ends["C_left"] = V20.panel_matrices(fig, ov, Ly["C_E"], X, rep)
        kx = key_line(fig, Ly["C"] + V18.HEAD - 1.0)
        ends["C_right"] = V21.panel_pairs(fig, Ly["C"] + PAIR_TOP, X, rows_by, rep, row_h, cscale)
        rep["key"] = dict(y=round(Ly["C"] + V18.HEAD - 1.0, 2), x=[round(kx[0], 2), round(kx[1], 2)])
        rep["E_matrix"] = V18.E_M
        rep["ring"] = dict(scale=RING_SCALE, outer_arc_diam=round(2 * V17C.CH_R_B1, 2),
                           with_labels_mm=round(2 * V17C.ring_extent(), 2), box=round(V17C.D_CH_BOX, 2))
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
    check("v22_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v22_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v22_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v22_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v22_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v22_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H:.2f} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B)
