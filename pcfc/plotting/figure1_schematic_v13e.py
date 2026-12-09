"""Figure 1A for Figure 1 v13d (2026-11-17): the v13 schematic (figure1_schematic_v13.py) with longer flow arrows and
"PCFC" in the middle of the formula column. Author's note on v13c (translated): (panel A: make the
arrows a little longer; put PCFC in the middle).

Changes against v13 / v13c (x in mm from the left page edge; the panel A box is unchanged, 178 x 42 mm):
  arrows   fork stem 1.6 -> 3.2 mm; the two branch arrows (weights -> collective signal, weights -> FC_p) 2.0 -> 5.0 mm;
           collective signal -> q_p = Var_t[y_p(t)] 7.4 -> 13.3 mm; 'sum' arrow -> q_p = v'FC_p v 13.0 -> 14.9 mm.
           The room comes from the regional-signal traces (20.6 -> 16.6 mm) and the collective signal (37 -> 33 mm;
           still wider than its header and than the FC_p (.) W row); the formula column moves from x = 94.0 to 96.5.
           The y_p(t) definition keeps its place after the "Weighted collective signal" header (same 35-mm offset).
  PCFC     the magenta bold label (10 pt, as before) leaves the top of the formula column and takes the place of the
           large bold '=' between the two expressions. It is centred under the q_p of both lines, at the middle of the
           gap between them, and joined to each q_p by a vertical equals sign (two bars, drawn as lines, not text):
               q_p = Var_t[y_p(t)]
                ||
               PCFC
                ||
               q_p = v'FC_p v
           so the two routes (variance of the weighted collective signal, top; weighted sum of FC, bottom) meet at
           PCFC, and both 'q_p =' lines keep the same left edge. The positions are measured from the rendered q_p
           glyphs (build log: A.pcfc_block).
  glosses  both kept. 'fluctuation strength' moves right (from x + 2.0 to x + 6.0 mm of the column, under
           Var_t[...]) to clear the upper bars; 'low-rank weighted summary of FC' keeps its place under the expansion.
Unchanged: toy data (seed), colours, font sizes, the PR #1 math labels (figure1_schematic_v13.MATH: \\mathit variables,
\\mathrm names), the left-block rows, the FC_p / W heat maps (13 mm), the right block (dot strips, same page
coordinates) and the separator. figure1_schematic.py and figure1_schematic_v13.py are imported read-only.
"""
from __future__ import annotations

import numpy as np

from .common import S
from . import figure1_schematic as SC0          # v9b schematic, read-only (toy data, canvas, colours, sizes)
from . import figure1_schematic_v13 as SC13     # v13 math labels, read-only

SEED = SC0.SEED
PCFC_COL, ASD_COL, TD_COL = SC0.PCFC_COL, SC0.ASD_COL, SC0.TD_COL
INK, MUTED = SC0.INK, SC0.MUTED
FS_HEAD, FS_EQ, FS_LAB, FS_NOTE, FS_KEY = SC0.FS_HEAD, SC0.FS_EQ, SC0.FS_LAB, SC0.FS_NOTE, SC0.FS_KEY
LW_TRACE, LW_ARROW_B = SC0.LW_TRACE, SC0.LW_ARROW_B
N_SHOWN, T_LEN, N_REG = SC0.N_SHOWN, SC0.T_LEN, SC0.N_REG
label, it = SC13.label, SC13.it
arial_math_metrics = SC13.arial_math_metrics

# ---- v13d geometry (mm from the panel origin; v13 values in the comments)
TX1 = 27.4                 # right end of the regional-signal traces (31.4)
STEM = 3.2                 # fork stem, from the weight column to the fork bar (1.6)
BRANCH = 5.0               # each branch arrow, tail to tip (2.0)
SIG_W = 33.0               # weighted collective signal (37.0)
YDEF_DX = 35.0             # y_p(t) definition, from the start of the signal (35.0)
BX = 96.5                  # left edge of the formula column (94.0)
PCFC_FS = 10.0             # 'PCFC' label (10.0, bold, PCFC magenta)
GLOSS1_DX = 6.0            # 'fluctuation strength', from BX (2.0)
EQ_GAP = 1.0               # gap between a vertical-equals bar and the glyphs above / below it
EQ_SEP = 0.8               # centre-to-centre distance of the two bars
EQ_LW = 0.75               # bar width (pt), about the stroke of the 8.5-pt '=' of the formulas
SHADE_COL = "#F3F4F6"
SHADE = (0.5, 0.5, 138.2, 42.2)   # x0, y0, x1, y1 (mm from the panel origin)
SHADE_R = 2.0
V13_ARROWS_MM = dict(stem=1.6, branch=2.0, var=7.4, sum=13.0)


def _cap_height_em(family="Arial"):
    """Cap height of the font in em (OS/2 sCapHeight); 0.716 (Arial) if it cannot be read."""
    try:
        from matplotlib import font_manager
        from matplotlib.ft2font import FT2Font
        f = FT2Font(font_manager.findfont(family, fallback_to_default=False))
        return float(f.get_sfnt_table("OS/2")["sCapHeight"]) / float(f.get_sfnt_table("head")["unitsPerEm"])
    except Exception:
        return 0.716


def _extent_mm(cv, t):
    """Extent of a text artist in the canvas' mm units (x right, y down)."""
    r = cv.ax.figure.canvas.get_renderer()
    bb = t.get_window_extent(r)
    (xa, ya), (xb, yb) = cv.ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return dict(x0=float(min(xa, xb)), x1=float(max(xa, xb)), top=float(min(ya, yb)), bottom=float(max(ya, yb)))


def draw_panel_a(fig, box, n_regions, n_edges, seed=SEED):
    """Draw the PCFC schematic into the mm box (x0, y0, w, h) of `fig`. Returns a report dict (simulated values only;
    no participant data)."""
    x0, y0, w, h = box
    cv = SC0._Canvas(fig, box)
    # v13e: pale gray rounded rectangle behind the left (schematic) block; zorder below everything, no outline;
    # right edge 2 mm left of the separator (x = 140.2), so the group plots stay on white
    from matplotlib.patches import FancyBboxPatch
    cv.ax.add_patch(FancyBboxPatch((x0 + SHADE[0], y0 + SHADE[1]), SHADE[2] - SHADE[0], SHADE[3] - SHADE[1],
                                   boxstyle=f"round,pad=0,rounding_size={SHADE_R}", facecolor=SHADE_COL, edgecolor="none",
                                   linewidth=0, zorder=-20, clip_on=False, gid="A_schematic_shade"))
    toy = SC0.simulate(seed)
    grp = SC0.simulate_groups(seed)
    X = lambda dx: x0 + dx  # noqa: E731
    Y = lambda dy: y0 + dy  # noqa: E731
    v, x, yv = toy["v"], toy["x"], toy["y"]
    signed = S.get_cmap("signed")
    vlim = float(np.abs(v).max())

    # ---------------- left block: regional signals x_i(t) and the weight column v_i (traces 4 mm shorter)
    lab_r = X(9.6)
    tx0, tx1 = X(10.8), X(TX1)
    vx0, vw = tx1 + 3.0, 3.8
    rows = [Y(12.2) + 5.4 * k for k in range(N_SHOWN)]
    amp = 2.0
    head_y = Y(6.6)
    cv.text(X(4.6), head_y, "Regional signals", FS_HEAD, gid="A_head_signals")
    cv.text(vx0 + vw / 2.0 + 1.2, head_y, "Weights", FS_HEAD, ha="center", gid="A_head_weights")
    tt = np.linspace(tx0, tx1, T_LEN)
    for k, yc in enumerate(rows):
        sig = np.clip(x[k] / 2.6, -1.0, 1.0) * amp
        cv.line(tt, yc - sig, color=INK, lw=LW_TRACE, solid_capstyle="round", gid=f"A_trace_x{k + 1}")
        cv.text(lab_r, yc + 0.9, label("A_label_x", k + 1), FS_LAB, ha="right", gid=f"A_label_x{k + 1}")
        col = signed(0.5 + 0.5 * v[k] / vlim)
        cv.rect(vx0, yc - 2.3, vw, 4.6, facecolor=col, edgecolor="white", lw=0.6, zorder=2).set_gid(f"A_weight_v{k + 1}")
        cv.text(vx0 + vw + 0.9, yc + 0.9, label("A_label_v", k + 1), FS_LAB, ha="left", gid=f"A_label_v{k + 1}")
    cv.rect(vx0, rows[0] - 2.3, vw, rows[-1] - rows[0] + 4.6, fill=False, edgecolor=INK, lw=0.5, zorder=3)
    cv.dots((tx0 + tx1) / 2.0, rows[-1] + 3.8)
    cv.dots(vx0 + vw / 2.0, rows[-1] + 3.8)

    # ---------------- fork (longer stem and branch arrows)
    stem_x0 = vx0 + vw + 4.6
    fork_x = stem_x0 + STEM
    y_mid = (rows[0] + rows[-1]) / 2.0
    r1_y = Y(15.6)
    mat_y, mat = Y(25.6), 13.0
    r2_y = mat_y + mat / 2.0
    mid_x0 = fork_x + BRANCH + 0.6
    cv.line([stem_x0, fork_x], [y_mid, y_mid], lw=LW_ARROW_B, gid="A_fork_stem")
    cv.line([fork_x, fork_x], [r1_y, r2_y], lw=LW_ARROW_B, gid="A_fork_bar")
    cv.arrow((fork_x, r1_y), (mid_x0 - 0.6, r1_y), lw=LW_ARROW_B, gid="A_fork_to_signal")
    cv.arrow((fork_x, r2_y), (mid_x0 - 0.6, r2_y), lw=LW_ARROW_B, gid="A_fork_to_fc")

    # ---------------- row 1: weighted collective signal
    sx0, sx1 = mid_x0, mid_x0 + SIG_W
    cv.text(sx0, head_y, "Weighted collective signal", FS_HEAD, gid="A_head_collective")
    cv.text(sx0 + YDEF_DX, head_y, label("A_eq_y"), FS_EQ, gid="A_eq_y")
    ys = np.linspace(sx0, sx1, T_LEN)
    ydisp = yv / np.abs(yv).max() * 4.6
    cv.ax.fill_between(ys, r1_y, r1_y - ydisp, color=S.tint(PCFC_COL, 0.55), lw=0, zorder=1).set_gid("A_collective_fill")
    cv.line([sx0, sx1], [r1_y, r1_y], color=PCFC_COL, lw=0.5, gid="A_collective_mean")
    cv.line(ys, r1_y - ydisp, color=PCFC_COL, lw=1.4, solid_capstyle="round", gid="A_collective_signal")

    # ---------------- row 2: FC_p (.) W, summed (heat maps unchanged, 13 mm)
    fcx = mid_x0
    wx = fcx + mat + 5.4
    cv.text(fcx + mat / 2.0, mat_y - 1.4, label("A_label_FC"), FS_LAB, ha="center", gid="A_label_FC")
    cv.heat(toy["fc"], fcx, mat_y, mat, 1.0, gid="A_FC_matrix")
    cv.odot(fcx + mat + 2.7, r2_y, r=1.4, gid="A_elementwise")
    lim_w = float(np.abs(toy["W"]).max())
    cv.text(wx + mat / 2.0, mat_y - 1.4, label("A_label_W"), FS_LAB, ha="center", gid="A_label_W")
    cv.heat(toy["W"], wx, mat_y, mat, lim_w, gid="A_W_matrix")

    # ---------------- the two expressions of q_p, meeting at PCFC
    bx = X(BX)
    var_arrow = (sx1 + 1.2, bx - 1.4)
    sum_arrow = (wx + mat + 1.2, bx - 1.4)
    cv.arrow((var_arrow[0], r1_y), (var_arrow[1], r1_y), lw=LW_ARROW_B, gid="A_arrow_var")
    cv.arrow((sum_arrow[0], r2_y), (sum_arrow[1], r2_y), lw=LW_ARROW_B, gid="A_arrow_sum")
    cv.text((wx + mat + bx) / 2.0, r2_y - 1.3, "sum", FS_NOTE, ha="center", gid="A_label_sum")
    q1_y = r1_y + 1.5
    q2_y = r2_y - 0.4
    cv.text(bx, q1_y, label("A_eq_var"), FS_KEY, gid="A_eq_var")
    cv.text(bx + GLOSS1_DX, q1_y + 3.7, "fluctuation strength", FS_NOTE, color=MUTED, gid="A_gloss_signal_1")
    cv.text(bx, q2_y, label("A_eq_quadratic"), FS_KEY, gid="A_eq_quadratic")
    cv.text(bx + 2.0, q2_y + 4.8, label("A_eq_expanded"), FS_KEY, gid="A_eq_expanded")
    cv.text(bx + 2.0, q2_y + 8.9, "low-rank weighted summary of FC", FS_NOTE, color=MUTED, gid="A_gloss_fc")
    # q_p of both lines, measured on probes of the same string, size and position (removed again)
    probe = rf"${it('q')}_{{{it('p')}}}$"
    ext = []
    for yy in (q1_y, q2_y):
        t = cv.ax.text(bx, yy, probe, fontsize=FS_KEY, ha="left", va="baseline")
        ext.append(_extent_mm(cv, t))
        t.remove()
    axis_x = (ext[0]["x0"] + ext[0]["x1"]) / 2.0               # centre of q_p (same in both lines)
    lo, hi = ext[0]["bottom"], ext[1]["top"]                   # under the upper q_p, over the lower q_p
    cap = _cap_height_em() * PCFC_FS * 25.4 / 72.0
    yc = (lo + hi) / 2.0
    cv.text(axis_x, yc + cap / 2.0, "PCFC", PCFC_FS, color=PCFC_COL, fontweight="bold", ha="center", gid="A_head_PCFC")
    bars = dict(top=(lo + EQ_GAP, yc - cap / 2.0 - EQ_GAP), bottom=(yc + cap / 2.0 + EQ_GAP, hi - EQ_GAP))
    for key, (ya, yb) in bars.items():
        assert yb - ya > 1.2, f"vertical '=' ({key}) too short: {yb - ya:.2f} mm"
        for side, dx in (("L", -EQ_SEP / 2.0), ("R", EQ_SEP / 2.0)):
            cv.line([axis_x + dx, axis_x + dx], [ya, yb], color=INK, lw=EQ_LW, solid_capstyle="butt",
                    gid=f"A_same_bar_{key}_{side}")
    bottom = max(mat_y + mat, q2_y + 9.6)

    # ---------------- right block: dot strips along v_max / v_min (v13, unchanged)
    rx0, rx1 = X(143.0), X(177.0)
    cv.line([X(140.2), X(140.2)], [Y(3.6), bottom], color=S.RULE, lw=0.5, gid="A_separator")
    lab_x = rx0 + 6.0
    s0, s1 = lab_x + 1.6, rx1 - 0.8
    span = 2.4
    to_x = lambda q: s0 + (np.clip(q, -span, span) + span) / (2 * span) * (s1 - s0)  # noqa: E731
    blocks = (("max", head_y, label("A_strip_max_head")), ("min", head_y + 15.2, label("A_strip_min_head")))
    for key, yh, head in blocks:
        g = grp[key]
        cv.text(rx0, yh, head, FS_LAB, gid=f"A_strip_{key}_head")
        for gi, (gname, col, mk) in enumerate((("TD", TD_COL, "s"), ("ASD", ASD_COL, "o"))):
            yr = yh + 4.3 + 4.0 * gi
            cv.text(lab_x, yr + 1.0, gname, FS_NOTE, ha="right", gid=f"A_strip_{key}_{gname}_label")
            vals = g[gname]
            cv.ax.plot(to_x(vals), yr + 0.55 * g["jit_" + gname], ls="none", marker=mk, ms=2.6, mfc=col, mec="white",
                       mew=0.25, alpha=0.95, zorder=3, clip_on=False, gid=f"A_strip_{key}_{gname}_points")
            m = float(np.mean(vals))
            cv.line([to_x(m), to_x(m)], [yr - 1.8, yr + 1.8], color=INK, lw=1.0, zorder=4, gid=f"A_strip_{key}_{gname}_mean")
    ay = head_y + 29.6
    cv.arrow((s0, ay), (s1, ay), lw=LW_ARROW_B, gid="A_strip_axis")
    cv.text(s1, ay + 3.3, "PCFC value", FS_NOTE, ha="right", gid="A_strip_axis_label")
    bottom = max(bottom, ay + 4.0)

    arrows = dict(stem=fork_x - stem_x0, branch=(mid_x0 - 0.6) - fork_x, var=var_arrow[1] - var_arrow[0],
                  sum=sum_arrow[1] - sum_arrow[0])
    report = dict(
        kind="schematic (simulated toy signals; no participant data)",
        version="v13e: v13d schematic + pale shading + PCFC value axis label; v13d: v13 schematic, longer arrows, PCFC between the two expressions of q_p", seed=seed,
        n_toy_regions=N_REG, n_toy_timepoints=T_LEN, traces_drawn=N_SHOWN,
        identity_check=dict(q_signal=toy["q_signal"], q_fc=toy["q_fc"], q_expanded=toy["q_expand"],
                            max_abs_diff=max(abs(toy["q_signal"] - toy["q_fc"]), abs(toy["q_fc"] - toy["q_expand"])),
                            note="Var_t[y] = v'FC v = sum v_i^2 + 2 sum_{i<j} v_i v_j FC_ij on the toy data (not printed)"),
        printed_counts=dict(n_regions=n_regions, n_edges=n_edges),
        arrows_mm=dict(v13d={k: round(float(a), 2) for k, a in arrows.items()}, v13=V13_ARROWS_MM),
        geometry_mm=dict(traces=[round(float(tx0), 2), round(float(tx1), 2)], weight_column_x=round(float(vx0), 2),
                         fork_x=round(float(fork_x), 2), signal=[round(float(sx0), 2), round(float(sx1), 2)],
                         fc_matrix_x=round(float(fcx), 2), w_matrix_x=round(float(wx), 2), formula_column_x=round(float(bx), 2),
                         separator_x=140.2),
        pcfc_block=dict(placement="centred under q_p of both lines, at the middle of the gap between them; a vertical "
                                  "'=' (two bars) joins it to each q_p", axis_x=round(float(axis_x), 3),
                        gap_mm=[round(float(lo), 3), round(float(hi), 3)], pcfc_centre_y=round(float(yc), 3),
                        cap_height_mm=round(float(cap), 3), bars_mm={k: [round(float(a), 3), round(float(b), 3)] for k, (a, b) in bars.items()},
                        bar_sep_mm=EQ_SEP, bar_lw_pt=EQ_LW, q_p_extents=ext),
        math_font=dict(approach="PR #1 (figure1_schematic_v13.MATH): variables \\mathit (Arial italic), names / operators "
                                "\\mathrm (Arial), mathtext defaults untouched"),
        colours=dict(collective_signal=PCFC_COL, ASD=ASD_COL, TD=TD_COL, weights_and_matrices="signed ramp"),
        texts=cv.texts, box_mm=list(box), content_bottom_mm=round(float(bottom), 2))
    return report
