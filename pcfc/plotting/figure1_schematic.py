"""Figure 1A (v9, 2026-11-09): schematic of pattern-constrained functional connectivity (PCFC).

Drawn from the author's sketch (two readings of one number). SIMULATED toy signals only (fixed seed): nothing here is
read from the data, and the only numbers printed are the region and edge counts, which the caller passes in from
tables/fig1/figure1_numbers.json (p, n_edges).

For one participant p and one pattern of regional weights v:
  signal reading   y_p(t) = sum_i v_i x_i(t),   q_p = Var_t[y_p(t)]            fluctuation strength of the signal
  FC reading       q_p = v'FC_p v = sum_i v_i^2 + 2 sum_{i<j} v_i v_j FC_p,ij   low-rank weighted summary of FC
                   (FC_p weighted element-wise by W = vv', then summed)
The two readings give the same number (checked on the toy data; max |difference| goes to the build log).
A small contrast: PCFC edge weights w_ij = v_i v_j come from p regional weights; an edgewise model has an
independent weight for each of the n_edges edges. Right: simulated PCFC values of many participants (ASD vs TD)
along v_max (higher in ASD) and v_min (lower in ASD); PCFC learns v_max / v_min in the training data and the PCFC
model classifies with q_max, q_min and covariates.

Everything is drawn in one invisible overlay axes whose data units are figure millimetres (x right, y down), so the
geometry below reads directly in mm. Font sizes are final sizes (PNAS); text carrying math subscripts is >= 7 pt so
that subscripts (mathtext SHRINK_FACTOR 0.92, set by figure1.draw) stay >= 6 pt.
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from .common import S
from .pnas_style import PT_BODY, PT_TITLE
import palette as _palette  # noqa: E402  (vendor/palette.py, put on sys.path by .common)

SEED = 20261109
PCFC_COL = _palette.METHOD_COLORS["PCFC_L2 (ROI116)"]      # #BD4DA3, PCFC magenta
ASD_COL, TD_COL = _palette.PALETTE[0], _palette.PALETTE[1]  # project convention (Fig. 4A): ASD #BD4DA3, TD #8182BA
INK = S.INK
MUTED = S.MUTED
FS_HEAD = PT_BODY        # 7.5 pt: block headers, formulas
FS_EQ = PT_BODY
FS_LAB = 7.0             # labels / notes that carry subscripts (7 x 0.92 = 6.44 pt subscripts)
FS_NOTE = 7.0
LW_TRACE = 0.6
LW_ARROW = 0.6
LW_ARROW_B = 1.0       # v9b: thicker flow arrows
FS_KEY = 8.5           # v9b: key equations
ARROW_MS = 8.0           # arrow-head mutation scale (pt)

SUB_DROP_EM = 0.23       # subscript drop below the baseline (em of the base size)
SUB2_DROP_EM = 0.28      # ... when the same symbol also carries a superscript (v_i^2)

N_REG = 8                # toy regions (the first N_SHOWN drawn as traces)
N_SHOWN = 4
T_LEN = 150
V_TOY = np.array([0.62, -0.50, 0.30, -0.58, 0.44, 0.26, -0.36, 0.22])


# ------------------------------------------------------------------ mathtext metrics for Arial
def arial_math_metrics() -> float:
    """Correct mathtext script placement for Arial (call before drawing; affects this process only).

    matplotlib 3.10 reads Arial's x-height from its PCLT table as xHeight/64 * size/12 * dpi/100, which is 1.92x the
    true x-height (7.47 vs 3.89 pt at 7.5 pt); mathtext then raises superscripts (v^T, v_i^2) and lowers subscripts
    about twice as far as for fonts without that table (e.g. DejaVu Sans). Registering Arial-specific font constants
    restores matplotlib's intended superscript raise (0.7 x-height) and kerning; subscripts get an explicit drop of
    SUB_DROP_EM (SUB2_DROP_EM with a superscript), because scripts here are 0.92 of the base size and need a clear
    drop to read as subscripts. Returns the x-height ratio true / computed (1.0 = no change)."""
    import matplotlib._mathtext as _mt
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    try:
        f = FT2Font(font_manager.findfont("Arial", fallback_to_default=False))
    except Exception:
        return 1.0
    pclt = f.get_sfnt_table("pclt")
    if pclt is None or f.family_name != "Arial":
        return 1.0
    upem = float(f.get_sfnt_table("head")["unitsPerEm"])
    xh_mpl_em = pclt["xHeight"] / 64.0 / 12.0 * 0.72           # matplotlib's x-height, in em (any size, any dpi)
    xh_true_em = pclt["xHeight"] / upem                         # true x-height in em (0.519 for Arial)
    r = xh_true_em / xh_mpl_em
    base = _mt.FontConstantsBase
    consts = type("ArialFontConstants", (base,), dict(script_space=base.script_space * r, subdrop=base.subdrop * r,
                                                       sup1=base.sup1 * r, sub1=SUB_DROP_EM / xh_mpl_em,
                                                       sub2=SUB2_DROP_EM / xh_mpl_em, delta=base.delta * r))
    _mt._font_constant_mapping["Arial"] = consts
    return float(r)


# ------------------------------------------------------------------ toy data
def _smooth_noise(rng, n, sigma):
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= g.sum()
    z = rng.standard_normal(n + 2 * len(k))
    return np.convolve(z, g, mode="same")[len(k):len(k) + n]


def simulate(seed=SEED):
    """Toy participant: N_REG z-scored regional signals with two shared components, a unit-norm pattern v, the
    weighted collective signal y, the FC matrix, W = vv', and both readings of q (equal to machine precision)."""
    rng = np.random.default_rng(seed)
    f = np.vstack([_smooth_noise(rng, T_LEN, 2.4) for _ in range(2)])
    mix = np.array([[1.0, 0.2], [-0.8, 0.4], [0.6, -0.5], [-0.9, -0.1], [0.7, 0.6], [0.2, 0.9], [-0.4, 0.7],
                    [0.3, -0.8]])
    x = mix @ f + 0.75 * np.vstack([_smooth_noise(rng, T_LEN, 1.6) for _ in range(N_REG)])
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)           # z-scored, ddof = 0
    v = V_TOY / np.linalg.norm(V_TOY)
    y = v @ x
    fc = (x @ x.T) / T_LEN                                                 # = Pearson FC of z-scored signals
    W = np.outer(v, v)
    q_signal = float(y.var())                                              # Var_t[y_p(t)], ddof = 0
    q_fc = float(v @ fc @ v)                                               # v'FC_p v
    q_expand = float((v ** 2).sum() + 2.0 * sum(v[i] * v[j] * fc[i, j] for i in range(N_REG) for j in range(i + 1, N_REG)))
    rng2 = np.random.default_rng(seed + 1)
    edgewise = rng2.uniform(-1.0, 1.0, (N_REG, N_REG))
    edgewise = (edgewise + edgewise.T) / 2.0
    np.fill_diagonal(edgewise, 0.0)
    return dict(x=x, v=v, y=y, fc=fc, W=W, edgewise=edgewise, q_signal=q_signal, q_fc=q_fc, q_expand=q_expand)


def simulate_groups(seed=SEED, n=26):
    """Toy PCFC values of n ASD and n TD participants along v_max (higher in ASD) and v_min (lower in ASD)."""
    rng = np.random.default_rng(seed + 2)
    out = {}
    for key, shift in (("max", 0.55), ("min", -0.55)):
        td = rng.normal(-shift / 2.0, 0.75, n)
        asd = rng.normal(+shift / 2.0, 0.75, n)
        out[key] = dict(TD=td, ASD=asd, jit_TD=rng.uniform(-0.75, 0.75, n), jit_ASD=rng.uniform(-0.75, 0.75, n))
    return out


# ------------------------------------------------------------------ drawing helpers (overlay axes in mm)
class _Canvas:
    def __init__(self, fig, box):
        x0, y0, w, h = box
        self.ax = S.ax_mm(fig, x0, y0, w, h)
        self.ax.set_xlim(x0, x0 + w)
        self.ax.set_ylim(y0 + h, y0)              # y grows downward, in mm from the top of the page
        S.blank_axes(self.ax)
        self.ax.set_gid("A_schematic")
        self.texts = []

    def text(self, x, y, s, size=FS_NOTE, gid=None, **kw):
        kw.setdefault("ha", "left")
        kw.setdefault("va", "baseline")
        kw.setdefault("color", INK)
        t = self.ax.text(x, y, s, fontsize=size, **kw)
        if gid:
            t.set_gid(gid)
        self.texts.append(s)
        return t

    def line(self, xs, ys, **kw):
        kw.setdefault("color", INK)
        kw.setdefault("lw", LW_ARROW)
        kw.setdefault("solid_capstyle", "butt")
        ln = Line2D(xs, ys, **kw)
        ln.set_clip_on(False)
        self.ax.add_line(ln)
        return ln

    def arrow(self, p0, p1, color=INK, lw=LW_ARROW, gid=None, **kw):
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ARROW_MS, lw=lw, color=color,
                            shrinkA=0.0, shrinkB=0.0, joinstyle="miter", capstyle="butt", clip_on=False, **kw)
        if gid:
            a.set_gid(gid)
        self.ax.add_patch(a)
        return a

    def rect(self, x, y, w, h, **kw):
        kw.setdefault("clip_on", False)
        r = Rectangle((x, y), w, h, **kw)
        self.ax.add_patch(r)
        return r

    def dots(self, x, y0, pitch=1.25, r=0.27, n=3, color=INK):
        for k in range(n):
            self.ax.add_patch(Circle((x, y0 + k * pitch), r, facecolor=color, edgecolor="none", clip_on=False))

    def odot(self, x, y, r=1.15, gid=None):
        c = Circle((x, y), r, facecolor="white", edgecolor=INK, lw=0.6, clip_on=False)
        if gid:
            c.set_gid(gid)
        self.ax.add_patch(c)
        self.ax.add_patch(Circle((x, y), 0.26, facecolor=INK, edgecolor="none", clip_on=False))

    def heat(self, M, x, y, size, lim, gid=None, frame=True):
        im = self.ax.imshow(M, cmap=S.get_cmap("signed"), vmin=-lim, vmax=lim, extent=(x, x + size, y + size, y),
                            origin="upper", interpolation="nearest", aspect="auto", zorder=2)
        im.set_clip_on(False)
        if gid:
            im.set_gid(gid)
        if frame:
            self.rect(x, y, size, size, fill=False, edgecolor=INK, lw=0.5, zorder=3)
        return im


# ------------------------------------------------------------------ panel A
def draw_panel_a(fig, box, n_regions, n_edges, letter_fn=None, seed=SEED):
    """Draw the PCFC schematic into the mm box (x0, y0, w, h) of `fig`. `n_regions` / `n_edges` are the counts printed
    in the contrast (from figure1_numbers.json). Returns a report dict (no participant data: simulated values only)."""
    x0, y0, w, h = box
    cv = _Canvas(fig, box)
    toy = simulate(seed)
    grp = simulate_groups(seed)
    X = lambda dx: x0 + dx  # noqa: E731
    Y = lambda dy: y0 + dy  # noqa: E731
    v, x, yv = toy["v"], toy["x"], toy["y"]
    signed = S.get_cmap("signed")
    vlim = float(np.abs(v).max())

    # ---------------- left block: regional signals x_i(t) and the weight column v_i (v9b: compact)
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
        cv.text(lab_r, yc + 0.9, rf"$x_{k + 1}(t)$", FS_LAB, ha="right", gid=f"A_label_x{k + 1}")
        col = signed(0.5 + 0.5 * v[k] / vlim)
        cv.rect(vx0, yc - 2.3, vw, 4.6, facecolor=col, edgecolor="white", lw=0.6, zorder=2).set_gid(f"A_weight_v{k + 1}")
        cv.text(vx0 + vw + 0.9, yc + 0.9, rf"$v_{k + 1}$", FS_LAB, ha="left", gid=f"A_label_v{k + 1}")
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
    cv.text(sx0 + 35.0, head_y, r"$y_p(t) = \Sigma_i\, v_i\, x_i(t)$", FS_EQ, gid="A_eq_y")
    ys = np.linspace(sx0, sx1, T_LEN)
    ydisp = yv / np.abs(yv).max() * 4.6
    cv.ax.fill_between(ys, r1_y, r1_y - ydisp, color=S.tint(PCFC_COL, 0.55), lw=0, zorder=1).set_gid("A_collective_fill")
    cv.line([sx0, sx1], [r1_y, r1_y], color=PCFC_COL, lw=0.5, gid="A_collective_mean")
    cv.line(ys, r1_y - ydisp, color=PCFC_COL, lw=1.4, solid_capstyle="round", gid="A_collective_signal")

    # ---------------- row 2: FC_p (.) W, summed
    fcx = mid_x0
    wx = fcx + mat + 5.4
    cv.text(fcx + mat / 2.0, mat_y - 1.4, r"$\mathrm{FC}_p$", FS_LAB, ha="center", gid="A_label_FC")
    cv.heat(toy["fc"], fcx, mat_y, mat, 1.0, gid="A_FC_matrix")
    cv.odot(fcx + mat + 2.7, r2_y, r=1.4, gid="A_elementwise")
    lim_w = float(np.abs(toy["W"]).max())
    cv.text(wx + mat / 2.0, mat_y - 1.4, r"$W = vv^{\mathrm{T}}$", FS_LAB, ha="center", gid="A_label_W")
    cv.heat(toy["W"], wx, mat_y, mat, lim_w, gid="A_W_matrix")

    # ---------------- the two readings, joined by a large bold '='
    bx = X(94.0)
    cv.arrow((sx1 + 1.2, r1_y), (bx - 1.4, r1_y), lw=LW_ARROW_B, gid="A_arrow_var")
    cv.arrow((wx + mat + 1.2, r2_y), (bx - 1.4, r2_y), lw=LW_ARROW_B, gid="A_arrow_sum")
    cv.text((wx + mat + bx) / 2.0, r2_y - 1.3, "sum", FS_NOTE, ha="center", gid="A_label_sum")
    cv.text(bx, r1_y - 4.6, "PCFC", 10.0, color=PCFC_COL, fontweight="bold", gid="A_head_PCFC")
    q1_y = r1_y + 1.5
    q2_y = r2_y - 0.4
    cv.text(bx, q1_y, r"$q_p = \mathrm{Var}_t\,[\,y_p(t)\,]$", FS_KEY, gid="A_eq_var")
    cv.text(bx + 2.0, q1_y + 3.7, "fluctuation strength", FS_NOTE, color=MUTED, gid="A_gloss_signal_1")
    eq_c = (q1_y + 3.7 + q2_y) / 2.0 - 1.4
    cv.text(bx + 3.6, eq_c, "=", 20.0, fontweight="bold", ha="center", va="center", gid="A_same_symbol")
    cv.text(bx, q2_y, r"$q_p = v^{\mathrm{T}}\mathrm{FC}_p\,v$", FS_KEY, gid="A_eq_quadratic")
    cv.text(bx + 2.0, q2_y + 4.8, r"$=\Sigma_i\, v_i^2 + 2\,\Sigma_{i<j}\, v_i v_j\,\mathrm{FC}_{p,\!ij}$", FS_KEY,
            gid="A_eq_expanded")
    cv.text(bx + 2.0, q2_y + 8.9, "low-rank weighted summary of FC", FS_NOTE, color=MUTED, gid="A_gloss_fc")
    bottom = max(mat_y + mat, q2_y + 9.6)

    # ---------------- right block: dot strips along v_max / v_min
    rx0, rx1 = X(143.0), X(177.0)
    cv.line([X(140.2), X(140.2)], [Y(3.6), bottom], color=S.RULE, lw=0.5, gid="A_separator")
    lab_x = rx0 + 6.0
    s0, s1 = lab_x + 1.6, rx1 - 0.8
    span = 2.4
    to_x = lambda q: s0 + (np.clip(q, -span, span) + span) / (2 * span) * (s1 - s0)  # noqa: E731
    blocks = (("max", head_y, r"$v_{\mathrm{max}}$ pattern: higher in ASD"),
              ("min", head_y + 15.2, r"$v_{\mathrm{min}}$ pattern: lower in ASD"))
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
        kind="schematic (simulated toy signals; no participant data)", seed=seed, n_toy_regions=N_REG,
        n_toy_timepoints=T_LEN, traces_drawn=N_SHOWN,
        identity_check=dict(q_signal=toy["q_signal"], q_fc=toy["q_fc"], q_expanded=toy["q_expand"],
                            max_abs_diff=max(abs(toy["q_signal"] - toy["q_fc"]), abs(toy["q_fc"] - toy["q_expand"])),
                            note="Var_t[y] = v'FC v = sum v_i^2 + 2 sum_{i<j} v_i v_j FC_ij on the toy data (not printed)"),
        printed_counts=dict(n_regions=n_regions, n_edges=n_edges),
        colours=dict(collective_signal=PCFC_COL, ASD=ASD_COL, TD=TD_COL, weights_and_matrices="signed ramp"),
        elements=["regional signals x_1(t)..x_4(t) + ellipsis", "weight column v_i (signed ramp)",
                  "fork to the two readings", "weighted collective signal y_p(t) (magenta, filled about its mean)",
                  "q_p = Var_t[y_p(t)] + gloss 'fluctuation strength of the weighted collective signal'",
                  "rotated '=' + 'same quantity'", "FC_p heat map (.) W = vv' heat map, 'sum' arrow",
                  "q_p = v'FC_p v = sum_i v_i^2 + 2 sum_{i<j} v_i v_j FC_p,ij + gloss 'low-rank weighted summary of FC'",
                  "contrast: PCFC w_ij = v_i v_j from n_regions regional weights vs edgewise model n_edges weights",
                  "across participants: TD / ASD dot strips along v_max (higher in ASD) and v_min (lower in ASD)",
                  "note: PCFC learns v_max, v_min in training data; PCFC model uses q_max, q_min and covariates"],
        texts=cv.texts, box_mm=list(box), content_bottom_mm=round(float(bottom), 2))
    return report
