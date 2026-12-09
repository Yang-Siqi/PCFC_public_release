"""Figure 1A for Figure 1 v13 (2026-11-17): the v9b schematic used by v11 / v12, with the math-font approach of
PR #1 (figure1_schematic_polish.py, 2026-11-15) applied to every math label.

Font approach (PR #1): variables are set in math italic explicitly with \\mathit{...} (x, v, y, q, W, t, p, i, j),
names and operators stay upright with \\mathrm{...} (FC, Var, T, max, min), digits and Sigma stay upright. Because
the italic is explicit, the figure-wide mathtext defaults (mathtext.default 'regular', Arial) are not changed, so no
other text of the figure moves. Italic glyphs come from rcParams mathtext.it = 'Arial:italic' (set by the figure's
draw()); the Arial script-placement correction (figure1_schematic.arial_math_metrics) is unchanged.

Everything else is the v9b panel: geometry, sizes (7.0 pt labels, 7.5 pt headers / y_p(t) definition, 8.5 pt key
equations), colours, glosses, the large '=', the expansion line and the dot strips. One typographic addition: in
v_i^2 the exponent gets a thin space (^{\\,2}) because mathtext adds no italic correction, so without it the '2'
touches the slanted v.

Simulated toy signals only (fixed seed): nothing is read from data. The module imports the v9b module read-only
(toy data, canvas, colours, constants); figure1_schematic.py is not modified.
"""
from __future__ import annotations

import numpy as np

from .common import S
from . import figure1_schematic as SC0          # v9b schematic, read-only

SEED = SC0.SEED
PCFC_COL, ASD_COL, TD_COL = SC0.PCFC_COL, SC0.ASD_COL, SC0.TD_COL
INK, MUTED = SC0.INK, SC0.MUTED
FS_HEAD, FS_EQ, FS_LAB, FS_NOTE, FS_KEY = SC0.FS_HEAD, SC0.FS_EQ, SC0.FS_LAB, SC0.FS_NOTE, SC0.FS_KEY
LW_TRACE, LW_ARROW_B = SC0.LW_TRACE, SC0.LW_ARROW_B
N_SHOWN, T_LEN, N_REG = SC0.N_SHOWN, SC0.T_LEN, SC0.N_REG
arial_math_metrics = SC0.arial_math_metrics


def it(s: str) -> str:
    """Math italic for a variable (PR #1: \\mathit, so mathtext defaults stay untouched)."""
    return rf"\mathit{{{s}}}"


def rm(s: str) -> str:
    return rf"\mathrm{{{s}}}"


_T = rf"({it('t')})"                                                       # (t)
# every math label of the panel: gid -> (v12 string, v13 string)
MATH = {
    "A_label_x": (r"$x_{k}(t)$", rf"${it('x')}_{{{{k}}}}{_T}$"),           # template, k filled below
    "A_label_v": (r"$v_{k}$", rf"${it('v')}_{{{{k}}}}$"),
    "A_eq_y": (r"$y_p(t) = \Sigma_i\, v_i\, x_i(t)$",
               rf"${it('y')}_{{{it('p')}}}{_T} = \Sigma_{{{it('i')}}}\, {it('v')}_{{{it('i')}}}\, "
               rf"{it('x')}_{{{it('i')}}}{_T}$"),
    "A_label_FC": (r"$\mathrm{FC}_p$", rf"${rm('FC')}_{{{it('p')}}}$"),
    "A_label_W": (r"$W = vv^{\mathrm{T}}$", rf"${it('W')} = {it('v')}{it('v')}^{{{rm('T')}}}$"),
    "A_eq_var": (r"$q_p = \mathrm{Var}_t\,[\,y_p(t)\,]$",
                 rf"${it('q')}_{{{it('p')}}} = {rm('Var')}_{{{it('t')}}}\,[\,{it('y')}_{{{it('p')}}}{_T}\,]$"),
    "A_eq_quadratic": (r"$q_p = v^{\mathrm{T}}\mathrm{FC}_p\,v$",
                       rf"${it('q')}_{{{it('p')}}} = {it('v')}^{{{rm('T')}}}{rm('FC')}_{{{it('p')}}}\,{it('v')}$"),
    "A_eq_expanded": (r"$=\Sigma_i\, v_i^2 + 2\,\Sigma_{i<j}\, v_i v_j\,\mathrm{FC}_{p,\!ij}$",
                      rf"$=\Sigma_{{{it('i')}}}\, {it('v')}_{{{it('i')}}}^{{\,2}} + 2\,\Sigma_{{{it('i')}<{it('j')}}}\, "
                      rf"{it('v')}_{{{it('i')}}} {it('v')}_{{{it('j')}}}\,{rm('FC')}_{{{it('p')},\!{it('ij')}}}$"),
    "A_strip_max_head": (r"$v_{\mathrm{max}}$ pattern: higher in ASD", rf"${it('v')}_{{{rm('max')}}}$ pattern: higher in ASD"),
    "A_strip_min_head": (r"$v_{\mathrm{min}}$ pattern: lower in ASD", rf"${it('v')}_{{{rm('min')}}}$ pattern: lower in ASD"),
}


def label(gid: str, k: int | None = None) -> str:
    s = MATH[gid][1]
    return s.replace("{k}", str(k)) if k is not None else s


# ------------------------------------------------------------------ panel A (v9b geometry, v13 math labels)
def draw_panel_a(fig, box, n_regions, n_edges, seed=SEED):
    """Draw the PCFC schematic into the mm box (x0, y0, w, h) of `fig` (same geometry as figure1_schematic.
    draw_panel_a). Returns a report dict (simulated values only; no participant data)."""
    x0, y0, w, h = box
    cv = SC0._Canvas(fig, box)
    toy = SC0.simulate(seed)
    grp = SC0.simulate_groups(seed)
    X = lambda dx: x0 + dx  # noqa: E731
    Y = lambda dy: y0 + dy  # noqa: E731
    v, x, yv = toy["v"], toy["x"], toy["y"]
    signed = S.get_cmap("signed")
    vlim = float(np.abs(v).max())

    # ---------------- left block: regional signals x_i(t) and the weight column v_i
    lab_r = X(9.6)
    tx0, tx1 = X(10.8), X(31.4)
    vx0, vw = X(34.4), 3.8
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

    # ---------------- fork
    fork_x = X(44.4)
    y_mid = (rows[0] + rows[-1]) / 2.0
    r1_y = Y(15.6)
    mat_y, mat = Y(25.6), 13.0
    r2_y = mat_y + mat / 2.0
    cv.line([vx0 + vw + 4.6, fork_x], [y_mid, y_mid], lw=LW_ARROW_B, gid="A_fork_stem")
    cv.line([fork_x, fork_x], [r1_y, r2_y], lw=LW_ARROW_B, gid="A_fork_bar")
    mid_x0 = X(47.0)
    cv.arrow((fork_x, r1_y), (mid_x0 - 0.6, r1_y), lw=LW_ARROW_B, gid="A_fork_to_signal")
    cv.arrow((fork_x, r2_y), (mid_x0 - 0.6, r2_y), lw=LW_ARROW_B, gid="A_fork_to_fc")

    # ---------------- row 1: weighted collective signal
    sx0, sx1 = mid_x0, X(84.0)
    cv.text(sx0, head_y, "Weighted collective signal", FS_HEAD, gid="A_head_collective")
    cv.text(sx0 + 35.0, head_y, label("A_eq_y"), FS_EQ, gid="A_eq_y")
    ys = np.linspace(sx0, sx1, T_LEN)
    ydisp = yv / np.abs(yv).max() * 4.6
    cv.ax.fill_between(ys, r1_y, r1_y - ydisp, color=S.tint(PCFC_COL, 0.55), lw=0, zorder=1).set_gid("A_collective_fill")
    cv.line([sx0, sx1], [r1_y, r1_y], color=PCFC_COL, lw=0.5, gid="A_collective_mean")
    cv.line(ys, r1_y - ydisp, color=PCFC_COL, lw=1.4, solid_capstyle="round", gid="A_collective_signal")

    # ---------------- row 2: FC_p (.) W, summed
    fcx = mid_x0
    wx = fcx + mat + 5.4
    cv.text(fcx + mat / 2.0, mat_y - 1.4, label("A_label_FC"), FS_LAB, ha="center", gid="A_label_FC")
    cv.heat(toy["fc"], fcx, mat_y, mat, 1.0, gid="A_FC_matrix")
    cv.odot(fcx + mat + 2.7, r2_y, r=1.4, gid="A_elementwise")
    lim_w = float(np.abs(toy["W"]).max())
    cv.text(wx + mat / 2.0, mat_y - 1.4, label("A_label_W"), FS_LAB, ha="center", gid="A_label_W")
    cv.heat(toy["W"], wx, mat_y, mat, lim_w, gid="A_W_matrix")

    # ---------------- the two readings, joined by a large bold '='
    bx = X(94.0)
    cv.arrow((sx1 + 1.2, r1_y), (bx - 1.4, r1_y), lw=LW_ARROW_B, gid="A_arrow_var")
    cv.arrow((wx + mat + 1.2, r2_y), (bx - 1.4, r2_y), lw=LW_ARROW_B, gid="A_arrow_sum")
    cv.text((wx + mat + bx) / 2.0, r2_y - 1.3, "sum", FS_NOTE, ha="center", gid="A_label_sum")
    cv.text(bx, r1_y - 4.6, "PCFC", 10.0, color=PCFC_COL, fontweight="bold", gid="A_head_PCFC")
    q1_y = r1_y + 1.5
    q2_y = r2_y - 0.4
    cv.text(bx, q1_y, label("A_eq_var"), FS_KEY, gid="A_eq_var")
    cv.text(bx + 2.0, q1_y + 3.7, "fluctuation strength", FS_NOTE, color=MUTED, gid="A_gloss_signal_1")
    eq_c = (q1_y + 3.7 + q2_y) / 2.0 - 1.4
    cv.text(bx + 3.6, eq_c, "=", 20.0, fontweight="bold", ha="center", va="center", gid="A_same_symbol")
    cv.text(bx, q2_y, label("A_eq_quadratic"), FS_KEY, gid="A_eq_quadratic")
    cv.text(bx + 2.0, q2_y + 4.8, label("A_eq_expanded"), FS_KEY, gid="A_eq_expanded")
    cv.text(bx + 2.0, q2_y + 8.9, "low-rank weighted summary of FC", FS_NOTE, color=MUTED, gid="A_gloss_fc")
    bottom = max(mat_y + mat, q2_y + 9.6)

    # ---------------- right block: dot strips along v_max / v_min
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
    cv.text(s1, ay + 3.3, "PCFC", FS_NOTE, ha="right", gid="A_strip_axis_label")
    bottom = max(bottom, ay + 4.0)

    report = dict(
        kind="schematic (simulated toy signals; no participant data)", version="v13: v9b geometry, PR #1 math font",
        seed=seed, n_toy_regions=N_REG, n_toy_timepoints=T_LEN, traces_drawn=N_SHOWN,
        identity_check=dict(q_signal=toy["q_signal"], q_fc=toy["q_fc"], q_expanded=toy["q_expand"],
                            max_abs_diff=max(abs(toy["q_signal"] - toy["q_fc"]), abs(toy["q_fc"] - toy["q_expand"])),
                            note="Var_t[y] = v'FC v = sum v_i^2 + 2 sum_{i<j} v_i v_j FC_ij on the toy data (not printed)"),
        printed_counts=dict(n_regions=n_regions, n_edges=n_edges),
        math_font=dict(approach="PR #1: variables \\mathit (Arial italic), names / operators \\mathrm (Arial), "
                                "mathtext defaults untouched", labels={k: dict(v12=a, v13=b) for k, (a, b) in MATH.items()}),
        colours=dict(collective_signal=PCFC_COL, ASD=ASD_COL, TD=TD_COL, weights_and_matrices="signed ramp"),
        texts=cv.texts, box_mm=list(box), content_bottom_mm=round(float(bottom), 2))
    return report
