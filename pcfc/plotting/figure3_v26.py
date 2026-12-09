"""Figure 3, v26 (2026-11-28): v23 with three changes requested by the author (SQ2_CS round).

  1. Old row C split into two panels.
       C  = v23 row C upper sub-row: schematic "Same pattern as connections" (left) | "Pattern-weighted FC changes"
            (right), as v23.  The FC higher / lower key leaves C (it belongs to the connections of D).
       D  = v23 row C lower sub-row with its own letter and title "Largest contributing connections" (the co-author's
            v25 title); the FC higher / lower key sits on the D title line, right-aligned.  The rings are clearly
            larger: v17c ring radii x RING_SCALE = 1.20 (v23 0.84, co-author's v25 1.08), so that the ring with its
            A / B / L / R labels is as tall as the dorsal brain beside it (brain 32 mm wide as v23).
  2. Colours: every v23 colour kept, except the two assembly colours, which take the co-author's brighter red / blue
       (common/palette_set1.py POS / NEG): assembly A #B24745 -> #D7301F, assembly B #4E79A7 -> #2166AC.  Everything
       derived from the assembly colours (box tints, weight bars, traces, W image, matrix bands, ring arcs and tints,
       schematic node discs and region colours, forest markers for Q_A / Q_B) follows, because it is computed from the
       switched constants at draw time.  FC higher / lower orange / purple, the PuOr matrices, Yeo-7 networks: v23.
  3. The schematic brain left of B and the schematic brain top left of C are drawn from one glass plan at one height
       (SCH_H, the largest height at which the B brain still fits left of the weight bar, capped at v23's C value
       20 mm), so both brains have the same size and scale.
Data and ring assertions as v21 / v22 / v23.  The colour switch is done in memory only (no old module is edited).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from pcfc.plotting import figure3_v23 as V23  # noqa: E402  (imports v22 ... v16 with the old colours)
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V22, V21, V20, V19, V18 = V23.V22, V23.V21, V23.V20, V23.V19, V23.V18
V17C, V17B, V17, V16, F2, FCART = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2, V18.FCART
check, tw, vdir = V18.check, V18.tw, V18.vdir
patched = V22.patched

VERSION = "v26 (2026-11-28): v23 + C / D split, larger rings, brighter assembly red / blue, equal schematic brains"
STEM = "Figure3_v26"
W_PAGE, DIRS, INK = V18.W_PAGE, V18.DIRS, V18.INK
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
PT_TITLE, PT_MATH = V18.PT_TITLE, V18.PT_MATH
HEAD = V18.HEAD
H_LIMIT = 225.0
H_V20 = V22.H_V20

OLD_A, OLD_B = "#B24745", "#4E79A7"      # v23 assembly colours
REPO = Path(__file__).resolve().parents[2]              # the repository root


def set1_red_blue():
    """The co-author's brighter red / blue (POS / NEG) read from common/palette_set1.py (only these two values)."""
    src = (REPO / "figures" / "_lib" / "common" / "palette_set1.py").read_text(encoding="utf-8")
    ns: dict = {}
    line = next(s for s in src.splitlines() if s.startswith("POS, NEG ="))
    exec(line, ns)
    return ns["POS"].upper(), ns["NEG"].upper()


NEW_A, NEW_B = set1_red_blue()           # "#D7301F", "#2166AC"

SCH_H_MAX = V23.SCH_C_H                  # 20 mm (v23 row C); v23 row B used 15.5 mm
SUB_GAP_CD = 3.6                         # C content end (incl. colour-bar tick labels) -> D letter
D_TOP = 5.4                              # D letter top -> top of the ring / brain row (v22 PAIR_TOP)
RING_SCALE = 1.20                        # v17c ring radii x this (v23 0.84, v25 1.08); ring + labels ~ brain height
RING_BRAIN_GAP = V23.RING_BRAIN_GAP      # 3.0
BRAIN_W = V23.BRAIN_W                    # 32 mm, as v23
NODE_AREA = V23.NODE_AREA


# ====================================================================================== colours
def apply_colours():
    """Switch the assembly colours of the old modules in memory; return what was switched."""
    sw = {}
    for name, mod in (("figure3_v17b.COL", V17B), ("figure3_v17c.COL (= v18 / v19 / v20 COL)", V17C)):
        old = dict(mod.COL)
        mod.COL["A"], mod.COL["B"] = NEW_A, NEW_B
        sw[name] = dict(old=old, new=dict(mod.COL))
    check("v26_COL_shared", V18.COL is V17C.COL and V19.COL is V17C.COL and V20.COL is V17C.COL)
    old = dict(FCART.SET_COLOUR)
    FCART.SET_COLOUR["A"], FCART.SET_COLOUR["B"] = NEW_A, NEW_B
    for st in FCART.SET_COLOUR:
        FCART.PALE[st] = S.mix(FCART.PALE_BASE, FCART.SET_COLOUR[st], FCART.PALE_CAST)
    sw["cartoon.SET_COLOUR / PALE"] = dict(old=old, new=dict(FCART.SET_COLOUR))
    rows = tuple((q_, words, sym, {"Q_A": NEW_A, "Q_B": NEW_B}.get(q_, col), ms)
                 for q_, words, sym, col, ms in V17B.B_ROWS)
    V17B.B_ROWS = rows
    V18.B_ROWS = rows
    sw["B_ROWS (forest marker colours)"] = dict(new=[r[3] for r in rows])
    check("v26_fc_colours_unchanged", (V18.FC_HI.upper(), V18.FC_LO.upper()) == ("#E66101", "#5E3C99"))
    return sw


def legacy_colours(fig):
    """Vector artists still drawn in the old assembly colours (should be none)."""
    old = {OLD_A.lower(), OLD_B.lower()}
    hits = []
    for a in fig.findobj():
        for getter in ("get_color", "get_facecolor", "get_edgecolor", "get_markerfacecolor"):
            f = getattr(a, getter, None)
            if f is None:
                continue
            try:
                c = f()
            except Exception:
                continue
            arr = np.atleast_2d(np.asarray(c, dtype=object)) if not isinstance(c, str) else np.array([[c]])
            for row in arr:
                try:
                    h = to_hex(row[0] if len(row) == 1 else tuple(float(x) for x in row[:3]))
                except Exception:
                    continue
                if h.lower() in old:
                    hits.append(f"{type(a).__name__}.{getter}={h}")
    return hits


# ====================================================================================== schematic size
def sch_height():
    """Largest height (0.1 mm steps, <= 20 mm) at which the row-B brain still fits left of the weight bar."""
    gv = FCART.glass_view(V18.SCH_VIEW, F2.RES)
    e = gv["extent"]
    ratio = (e[1] - e[0]) / (e[3] - e[2])                # width / height
    h = np.floor((V18.A_BAR_X0 - 1.5 - V18.A_BRAIN_X) / ratio * 10.0 - 1e-6) / 10.0
    return float(min(SCH_H_MAX, h)), ratio


# ====================================================================================== D
def d_key(fig, y):
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("line", "FC higher in ASD", gap=5.0, w=4.0, style=dict(color=V18.FC_HI, lw=1.6))
    k.add("line", "FC lower in ASD", gap=0.0, w=4.0, style=dict(color=V18.FC_LO, lw=1.6))
    x = R_RIGHT - k.width()
    k.draw(x, y)
    return x, R_RIGHT


def d_height():
    bh = BRAIN_W * G.view_aspect("dorsal")
    with patched(V17C, **V22.ring_consts(RING_SCALE)):
        return D_TOP + max(bh, 2 * V17C.ring_extent())


def panel_d(fig, y0, X, rows_by, rep, cscale):
    title = "Largest contributing connections"
    V17.letter(fig, LX, y0, 3, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    kx = d_key(fig, y0 + HEAD - 1.0)
    check("v26_D_key_right_of_title", kx[0] >= title_end + 3.0, key_left=round(kx[0], 2), title_end=round(title_end, 2))
    rep["D"] = dict(title=title, key=[round(kx[0], 2), round(kx[1], 2)], ring_scale=RING_SCALE)
    with patched(V17C, **V22.ring_consts(RING_SCALE)), patched(V23, BRAIN_W=BRAIN_W, RING_BRAIN_GAP=RING_BRAIN_GAP):
        total = V17C.D_CH_BOX + RING_BRAIN_GAP + BRAIN_W
        check("v26_D_pair_fits_half", total <= L_RIGHT - LX, total=round(total, 2))
        orig_check = V23.check
        V23.check = lambda name, ok, **kw: orig_check(name.replace("v23_", "v26_"), ok, **kw)
        try:
            end = V23.pairs_row(fig, y0 + D_TOP, X, rows_by, rep, cscale)
        finally:
            V23.check = orig_check
    return end


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    switched = apply_colours()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    blocks = V19.make_blocks(plans, V20.C_BRAIN_H)
    sch_h, sch_ratio = sch_height()
    sch_b = dict(V22.SCH, SCH_BRAIN_H=sch_h)
    with patched(V18, **sch_b):
        gp = V18.schematic_plan(X)                       # one plan for both schematic brains
    log(f"  glass: {round(time.time() - t0, 1)} s; schematic brains {sch_h} mm tall (w/h {sch_ratio:.3f})")
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    rows_by = V21.pair_rows(X, f_sel)
    Ly = {"A": 1.0}
    hA = V20.a_height(blocks)
    Ly["B"] = Ly["A"] + hA + V20.GAP
    with patched(V18, **sch_b):
        hB_left = V18.A_Q_DY + 1.0
    b_row = min(max((hB_left - V20.forest_height(0.0)) / (len(V18.B_ROWS) - 1), V20.B_ROW_MIN), V20.B_ROW_MAX)
    hB = max(hB_left, V20.forest_height(b_row))
    Ly["C"] = Ly["B"] + hB + V20.GAP
    hM = V23.m_height()
    body_top, body_bot = V18.SCH_LAB_DY - 2.6, V18.SCH_BRAIN_DY + sch_h + 0.6
    room_top, room_bot = HEAD + 1.6, hM - 3.2
    dy = max(0.0, ((room_top + room_bot) - (body_top + body_bot)) / 2.0)
    Ly["D"] = Ly["C"] + hM + SUB_GAP_CD
    hD = d_height()
    px = 25.4 / V18.DPI
    H = H_V20 + np.ceil((Ly["D"] + hD + 1.6 - H_V20) / px) * px
    check("v26_page_le_225", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y=dict(Ly), schematic_B=dict(sch_b), colour_switch=switched,
               schematic_h=sch_h)
    ends = {}
    ends["A"] = V20.panel_a(fig, ov, Ly["A"], X, blocks, rep)
    with patched(V18, **sch_b):
        ends["B_left"] = V20.with_letter(1, V18.panel_a, fig, Ly["B"], X, gp, rep)
    rep["B_schematic"] = dict(rep["A"]["brain_mm"])
    ends["B_right"] = V20.panel_forests(fig, Ly["B"], B, rep, b_row)
    with patched(V18, SCH_BRAIN_H=sch_h):
        ends["C_schematic"] = V23.schematic_c(fig, Ly["C"], X, gp, rep, dy)
    check("v26_schematic_inside_C", ends["C_schematic"] <= Ly["C"] + hM - 2.0, end=round(ends["C_schematic"], 2))
    ends["C_matrices"] = V23.panel_matrices(fig, ov, Ly["C"], X, rep)
    ends["D"] = panel_d(fig, Ly["D"], X, rows_by, rep, cscale)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["rows"] = {"A": dict(top=Ly["A"], bottom_left=round(ends["A"], 2), bottom_right=round(ends["A"], 2)),
                   "B": dict(top=round(Ly["B"], 2), bottom_left=round(ends["B_left"], 2),
                             bottom_right=round(ends["B_right"], 2)),
                   "C": dict(top=round(Ly["C"], 2), bottom_left=round(ends["C_schematic"], 2),
                             bottom_right=round(ends["C_matrices"], 2)),
                   "D": dict(top=round(Ly["D"], 2), bottom_left=round(ends["D"], 2),
                             bottom_right=round(ends["D"], 2))}
    hits = legacy_colours(fig)
    rep["legacy_colour_hits"] = hits
    lay = V18.text_report(fig)
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    check("v26_no_old_assembly_colours", not hits, hits=hits[:6])
    check("v26_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v26_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v26_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    check("v26_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v26_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v26_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H:.2f} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B)
