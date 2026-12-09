"""Figure 3, v30 (2026-11-30): v29 + FC key in the colour-bar row under the v_max column, D brains 0.9 x, no
node-size key.
Based on v29 (2026-11-30): author mock-up -- A without title / assembly key, Yeo-7 key bottom right, wider
weight bars, boxes aligned to the columns; C third matrix "Constrained dFC" in orange / blue (signed C_ij), colour bars
once (v_min column), FC key above C right; D nodes 3-9 pt.
Based on v28: v27 with red/blue W, green/grey C, solid D lines, node size = strength.
Based on v27: v26 with a two-column aligned layout for C / D and a clearer matrix encoding.

  1. C and D in two equal columns (v_max left at LX, v_min right at RX, the same columns as A).  C: per pattern one
     row of three equal matrices (Delta FC | W = v v^T | contribution C_ij), tops aligned, colour bars in one row
     under the matrices of each column.  The v26 C schematic (duplicate of the B brain + node-link cartoon) is
     dropped; its within / between convention is carried by the W sign marks and the D line-style key.
     D: ring + dorsal brain per column, same sizes and centres in both columns.
  2. Third matrix = signed C_ij = 2 W_ij Delta FC_ij in a grey (-) / white / green (+) map (v28).
  3. W drawn in a neutral sign map (grey diverging: + dark, - light); the edge bands are the only assembly colour.
  4. D lines: colour = sign of Delta FC, width ~ |C_ij|, all solid (v28); node size ~ summed |C_ij|.
A and B as v26 (imported read-only, colour switch in memory).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, Wedge, PathPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from pcfc.plotting import figure3_v26 as V26  # noqa: E402
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V23, V22, V21, V20, V19, V18 = V26.V23, V26.V22, V26.V21, V26.V20, V26.V19, V26.V18
V17C, V17B, V17, V16, F2, FCART = V26.V17C, V26.V17B, V26.V17, V26.V16, V26.F2, V26.FCART
check, tw, it, rm, vdir, fmt_s = V18.check, V18.tw, V18.it, V18.rm, V18.vdir, V18.fmt_s
patched = V22.patched

VERSION = "v30 (2026-11-30): v29 + FC key in colour-bar row, D brains 0.9x, no size key;  author mock-up layout; constrained dFC orange / blue; shared colour bars; nodes 3-9 pt"
STEM = "Figure3_v30"
W_PAGE, DIRS, INK = V18.W_PAGE, V18.DIRS, V18.INK
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
PT_TICK, PT_LAB, PT_TITLE, PT_MATH = V18.PT_TICK, V18.PT_LAB, V18.PT_TITLE, V18.PT_MATH
HEAD = V18.HEAD
H_LIMIT = 225.0
COLW = L_RIGHT - LX                       # 87 mm column width (both columns)

C_MAPS = {"main": ["#08519C", "#9ECAE1", "#FFFFFF", "#FDB863", "#B35806"]}
CMAP_C = LinearSegmentedColormap.from_list("GreenGrey_v28", C_MAPS["main"])
CMAP_W = LinearSegmentedColormap.from_list("RdBuHouse_v28", [V26.NEW_B, "#FFFFFF", V26.NEW_A])
NODE_D = (3.0, 9.0)                       # before the D brain shrink
BRAIN_SHRINK = 0.9                        # D glass brains (+ nodes, lines) vs v29                       # node diameter range (pt), linear in summed |C_ij|

M_X0 = 4.2                                # column left -> first matrix left (room for the A / B letters + band)
M_TOP = 12.6                              # letter top -> matrix top
M_HDR = 10.0                              # letter top -> header baseline
CB_DY, CB_H = 2.6, 1.1
D_GAP = 4.0                               # C end -> D letter
D_TOP = 5.4
RING_SCALE = V26.RING_SCALE
BRAIN_W = V26.BRAIN_W
RING_BRAIN_GAP = 3.0
DASH_ON, DASH_OFF = V18.DASH_ON, V18.DASH_OFF


def m_side():
    s = (COLW - M_X0 - V18.E_OP - V18.E_AR - 3.6) / 3.0
    return float(np.floor(s * 10.0) / 10.0)


def c_height(fig=None):
    s = m_side()
    return M_TOP + s + CB_DY + CB_H + 2.8 + 3.2


# ====================================================================================== C
def panel_c(fig, ov, y0, X, rep):
    title = "Pattern-weighted FC changes"
    V17.letter(fig, LX, y0, 2, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    eq = (rf"$\Delta {it('q')}=\Sigma_{{{it('i')}<{it('j')}}}\,{it('C')}_{{{it('ij')}}},\;\;"
          rf"{it('C')}_{{{it('ij')}}}=2{it('W')}_{{{it('ij')}}}\Delta{rm('FC')}_{{{it('ij')}}}$")
    S.text_mm(fig, title_end + 4.0, y0 + HEAD - 0.2, eq, fontsize=PT_LAB)
    check("v30_C_eq_fits", title_end + 4.0 + tw(fig, eq, PT_LAB) <= R_RIGHT)
    s, n = m_side(), 100
    kk = s / n
    lim, lim_c, wref = X["dfc_lim"], X["C_lim"], X["W_ref"]
    halo = [pe.withStroke(linewidth=1.4, foreground="white")]
    rep["C"] = dict(matrix=s, lim_dfc=lim, lim_C=lim_c, W_ref=wref, cols={})
    cm_chk = {}
    ends = []
    for col, dn in enumerate(DIRS):
        x0 = LX + col * (RX - LX)
        mx1 = x0 + M_X0
        mx2 = mx1 + s + V18.E_OP
        mx3 = mx2 + s + V18.E_AR
        my = y0 + M_TOP
        S.text_mm(fig, x0 + 0.2, y0 + M_HDR - 3.8, vdir(dn), fontsize=PT_TITLE)
        yh = y0 + M_HDR
        S.text_mm(fig, mx1 + s / 2.0, yh, rf"$\Delta{rm('FC')}$ (ASD $-$ TD)", fontsize=PT_MATH, ha="center")
        S.text_mm(fig, mx2 + s / 2.0, yh, "Pattern " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
        S.text_mm(fig, mx3 + s / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
        order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
        D = X["dfc_matrix"][np.ix_(order, order)]
        V17B.matrix_axes(fig, mx1, my, s, D, n, nA, cmap=V18.PUOR, lim=lim)
        V17B.margins(fig, mx1, my, s, nA, n)
        ox, oy = mx1 + s + V18.E_OP / 2.0 - 0.7, my + s / 2.0
        ov.add_patch(Circle((ox, oy), 1.1, facecolor="white", edgecolor=INK, lw=0.7, zorder=5))
        ov.add_patch(Circle((ox, oy), 0.28, facecolor=INK, edgecolor="none", zorder=6))
        Wo = X[f"W_{dn}"][np.ix_(order, order)]
        V17B.matrix_axes(fig, mx2, my, s, Wo, n, nA, cmap=CMAP_W, lim=wref)
        V17B.margins(fig, mx2, my, s, nA, n, letters=False)
        for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                          ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
            S.text_mm(fig, mx2 + (c0 + c1) / 2.0 * kk, my + (r0 + r1) / 2.0 * kk + 1.2, mark, fontsize=8.5,
                      fontweight="bold", ha="center", color=INK, path_effects=halo, gid="W_sign_mark")
        V17B.arrow(ov, mx2 + s + 0.9, my + s / 2.0, mx3 - 1.4 - 0.6, my + s / 2.0)
        Co = X[f"Cm_{dn}"][np.ix_(order, order)]
        ref = 2.0 * Wo * D
        ok = np.isfinite(Co) & np.isfinite(ref)
        cm_chk[dn] = float(np.nanmax(np.abs(Co[ok] - ref[ok]))) if ok.any() else float("nan")
        V17B.matrix_axes(fig, mx3, my, s, Co, n, nA, cmap=CMAP_C, lim=lim_c)
        V17B.margins(fig, mx3, my, s, nA, n, letters=False)
        # colour bars: once, under the v_min column (scales identical for both patterns)
        ycb = my + s + CB_DY
        if dn != DIRS[-1]:
            kf = F2.KeyRow(fig, fontsize=PT_MATH)
            kf.add("line", "FC higher in ASD", gap=4.0, w=3.6, style=dict(color=V18.FC_HI, lw=1.4))
            kf.add("line", "FC lower in ASD", gap=0.0, w=3.6, style=dict(color=V18.FC_LO, lw=1.4))
            kx = x0 + COLW / 2.0 - kf.width() / 2.0
            kf.draw(kx, ycb + CB_H / 2.0)
            rep["C"]["fc_key"] = dict(x0=round(kx, 2), x1=round(kx + kf.width(), 2), y=round(ycb + CB_H / 2.0, 2))
            rep["C"]["cols"][dn] = dict(x=[round(mx1, 2), round(mx2, 2), round(mx3, 2)], top=round(my, 2),
                                        right=round(mx3 + s, 2))
            continue
        bars = ((mx1, V18.PUOR, lim, 2, rf"$\Delta{rm('FC')}$"),
                (mx2, CMAP_W, wref, 3, rf"${it('W')}_{{{it('ij')}}}$"),
                (mx3, CMAP_C, lim_c, 4, rf"${it('C')}_{{{it('ij')}}}$ (+ raises ${it('q')}$, $-$ lowers)"))
        for bx, cmap, L, nd, lab in bars:
            cb = S.hcolorbar(fig, bx + 2.5, ycb, s - 5.0, CB_H, cmap, -L, L, ticks=[-L, 0.0, L],
                             ticklabels=[fmt_s(-L, nd), "0", fmt_s(L, nd)])
            cb.ax.tick_params(labelsize=PT_TICK)
            S.text_mm(fig, bx + s / 2.0, ycb + CB_H + 5.6, lab, fontsize=PT_MATH, ha="center")
        ends.append(ycb + CB_H + 6.0)
        rep["C"]["cols"][dn] = dict(x=[round(mx1, 2), round(mx2, 2), round(mx3, 2)], top=round(my, 2),
                                    right=round(mx3 + s, 2))
    rep["C"]["Cm_minus_2WdFC_maxabs"] = cm_chk
    return max(ends)


# ====================================================================================== A (mock-up)
A_BOX_X = 18.0                            # column left -> box left (v26 15.4): narrower boxes ending at the column edge
A_STRIP_W = 8.0                           # sorted-weight bar width (v26 5.0)
A_BOX_DY = 4.4                            # letter top -> first box top (no title / key line)
A_KEY_GAP = 3.4                           # last box bottom -> Yeo-7 key centre line


def a_height(blocks):
    return A_BOX_DY + max(V20.half_height(blocks, dn) for dn in DIRS) + A_KEY_GAP + 1.4


def panel_a(fig, ov, y0, X, blocks, rep):
    S.text_mm(fig, LX, y0, "A", fontsize=V18.PT_LETTER, fontweight="bold", va="top")
    W_, H_ = S.size_mm(fig)
    bw = V17C.block_width()
    pad = V17C.BOX_PAD
    COL = V17C.COL
    lab_pos, lab_neg = V17.MATH["vi_pos"].split(":")[0], V17.MATH["vi_neg"].split(":")[0]
    rep["A"] = dict(boxes={}, strip_w=A_STRIP_W, box_x=A_BOX_X)
    bottoms = []
    for n, dn in enumerate(DIRS):
        x0 = LX + n * (RX - LX)
        bx = x0 + A_BOX_X + pad[0]
        fy = y0 + A_BOX_DY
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
            rep["A"]["boxes"][f"{dn}_{st}"] = [round(bx - pad[0], 2), round(fy, 2), round(bx + bw + pad[0], 2),
                                               round(fh, 2)]
            fy = fy + fh + V17C.ROW_GAP_A
        right = bx + bw + pad[0]
        rep["A"][f"{dn}_box_right"] = round(right, 2)
        bA = blocks[(dn, "A")]
        S.text_mm(fig, x0 + V17C.A_STRIP_X + 3.6, ys["A"][0] + pad[1] + bA.line_h / 2.0 + 1.1, vdir(dn),
                  fontsize=PT_TITLE)
        top = ys["A"][0] + pad[1] + bA.top_y
        bot = ys["B"][1]
        n_pos = V17B.strip(fig, x0 + V17C.A_STRIP_X, top, A_STRIP_W, bot - top, X["D"][f"v_{dn}"])
        y_split = top + (bot - top) * n_pos / 100.0
        sx1 = x0 + V17C.A_STRIP_X + A_STRIP_W + V17C.A_ARROW_X0
        ax1 = bx - pad[0] - 0.3
        for st, lab in (("A", lab_pos), ("B", lab_neg)):
            yc = (ys[st][0] + ys[st][1]) / 2.0
            V17B.arrow(ov, sx1, yc, ax1, yc)
            S.text_mm(fig, (sx1 + ax1) / 2.0, yc - 1.0, lab, fontsize=PT_MATH, ha="center", color=COL[st])
            ok = (top < yc < y_split) if st == "A" else (y_split < yc < bot)
            check(f"v30_A_{dn}_arrow_{st}_on_its_sign", ok)
        bottoms.append(ys["B"][1])
    ky = F2.KeyRow(fig, fontsize=PT_MATH)
    nets = list(FCART.NET_LABEL.items())
    for m, (net_, ab) in enumerate(nets):
        ky.add("rect", ab, gap=2.4 if m < len(nets) - 1 else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FCART.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    yk = max(bottoms) + A_KEY_GAP
    ky.draw(R_RIGHT - ky.width(), yk)
    rep["A"]["yeo_key"] = [round(R_RIGHT - ky.width(), 2), round(yk, 2)]
    return yk + 1.4


# ====================================================================================== D
def d_key(fig, y, x_min):
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("text", r"Node size $\Sigma|C_{ij}|$:", gap=0.8)
    for m, v in enumerate(SIZE_KEY[0]):
        k.add("size", f"{v:.2g}", gap=1.6 if m < len(SIZE_KEY[0]) - 1 else 0.0, area=SIZE_KEY[1][m])
    x = R_RIGHT - k.width()
    check("v30_D_key_right_of_title", x >= x_min, key_left=round(x, 2), title_end=round(x_min, 2))
    k.draw(x, y)
    return x


def ring(fig, cx, cy, ang, groups, tt, cscale):
    M = V17C
    S_ = M.D_CH_BOX / 2.0
    ax = S.ax_mm(fig, cx - S_, cy - S_, 2 * S_, 2 * S_)
    ax.set_xlim(-S_, S_); ax.set_ylim(-S_, S_); ax.axis("off"); ax.patch.set_alpha(0.0)
    for half, (t1, t2) in (("A", (0.0, 180.0)), ("B", (180.0, 360.0))):
        ax.add_patch(Wedge((0, 0), M.CH_R_IN, t1, t2, facecolor=FCART.background(half), edgecolor="none", zorder=0))
    ax.plot([0.0, 0.0], [-M.CH_R_B1 - 0.25, M.CH_R_B1 + 0.25], color=S.BRAIN_OUTLINE, lw=0.45, zorder=1,
            solid_capstyle="butt")
    for g in groups:
        a0, a1 = sorted((g["a0"], g["a1"]))
        ax.add_patch(Wedge((0, 0), M.CH_R_RING, a0, a1, width=M.CH_R_RING - M.CH_R_IN,
                           facecolor=FCART.NET_COLOUR[g["net"]], edgecolor="none", zorder=2))
    for (half, h), (a_mid, sgn) in M.QUAD.items():
        a0, a1 = sorted((a_mid + sgn * M.CH_GAP / 2.0, a_mid + sgn * (90.0 - M.CH_GAP / 2.0)))
        ax.add_patch(Wedge((0, 0), M.CH_R_B1, a0, a1, width=M.CH_R_B1 - M.CH_R_B0, facecolor=M.COL[half],
                           edgecolor="none", zorder=2))
    rows = tt.iloc[np.argsort(tt.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        ai, aj = np.deg2rad(ang[int(r.i)]), np.deg2rad(ang[int(r.j)])
        pi_ = np.array([M.CH_R_IN * np.cos(ai), M.CH_R_IN * np.sin(ai)])
        pj_ = np.array([M.CH_R_IN * np.cos(aj), M.CH_R_IN * np.sin(aj)])
        ctrl = (pi_ + pj_) / 2.0 * M.CH_PULL
        lw = M.LW_E0 + (M.LW_E1 - M.LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        kw = dict(capstyle="round")
        ax.add_patch(PathPatch(MPath([pi_, ctrl, pj_], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]), facecolor="none",
                               edgecolor=M.FC_HI if float(r.delta_fc_pooled) > 0 else M.FC_LO, lw=lw,
                               alpha=M.EDGE_ALPHA, zorder=4, **kw))
    r_lab = M.CH_R_B1 + M.CH_LAB_GAP
    ax.text(0.0, r_lab, "A", ha="center", va="bottom", fontsize=PT_LAB, fontweight="bold", color=M.COL["A"], zorder=6)
    ax.text(0.0, -r_lab, "B", ha="center", va="top", fontsize=PT_LAB, fontweight="bold", color=M.COL["B"], zorder=6)
    ax.text(-r_lab, 0.0, "L", ha="right", va="center", fontsize=PT_LAB, color=INK, zorder=6)
    ax.text(r_lab, 0.0, "R", ha="left", va="center", fontsize=PT_LAB, color=INK, zorder=6)
    top = np.sin(np.deg2rad(ang)) > 0
    left = np.cos(np.deg2rad(ang)) < 0
    ii, jj = tt.i.to_numpy(int), tt.j.to_numpy(int)
    return dict(n_chords=int(len(tt)), n_top_bottom=int((top[ii] != top[jj]).sum()),
                n_left_right=int((left[ii] != left[jj]).sum()),
                n_fc_higher=int((tt.delta_fc_pooled > 0).sum()), n_fc_lower=int((tt.delta_fc_pooled < 0).sum()),
                n_dashed=int((tt.set_relation == "between").sum()))


def brain(fig, xy, x, y, w, rows, node_colour, cscale, area):
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = BRAIN_SHRINK * (V18.LW_E0 + (V18.LW_E1 - V18.LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0))
        kw = dict(solid_capstyle="round")
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=V18.FC_HI if float(r.delta_fc_pooled) > 0 else V18.FC_LO,
                lw=lw, alpha=V18.EDGE_ALPHA, zorder=4, clip_on=False, **kw)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    st = node_strength(rows)
    area = np.array([node_area(st[k]) for k in act]) * BRAIN_SHRINK ** 2
    o = np.argsort(-area, kind="stable")
    act, area = act[o], area[o]
    ax.scatter(xy[act, 0], xy[act, 1], s=area, c=[node_colour[k] for k in act], edgecolors="white",
               linewidths=V18.NODE_EW, zorder=6, clip_on=False)
    S.text_mm(fig, x + 0.4, y + 2.4, "L", fontsize=PT_TICK)
    S.text_mm(fig, x + w - 0.4, y + 2.4, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(len(act)),
                       strength_min=float(min(st.values())), strength_max=float(max(st.values())))


STRENGTH_MAX = [1.0]
SIZE_KEY = [(), ()]


def node_strength(rows):
    st = {}
    for r in rows.itertuples():
        for k in (int(r.i), int(r.j)):
            st[k] = st.get(k, 0.0) + abs(float(r.C_pooled))
    return st


def node_area(s):
    d = NODE_D[0] + (NODE_D[1] - NODE_D[0]) * min(s / STRENGTH_MAX[0], 1.0)
    return d * d                                       # scatter area in pt^2 = diameter^2


def d_height():
    bh = BRAIN_W * G.view_aspect("dorsal")
    with patched(V17C, **V22.ring_consts(RING_SCALE)):
        return D_TOP + max(bh, 2 * V17C.ring_extent())


def panel_d(fig, y0, X, rows_by, rep, cscale):
    title = "Largest contributing connections"
    V17.letter(fig, LX, y0, 3, title)
    title_end = LX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    smax = max(max(node_strength(rows_by[dn]).values()) for dn in DIRS)
    STRENGTH_MAX[0] = smax
    ref = [float(f"{smax * f:.1g}") for f in (0.1, 0.5)] + [smax]
    SIZE_KEY[0], SIZE_KEY[1] = tuple(ref), tuple(node_area(v) for v in ref)
    sm = X["sm"]
    _, node_colour = V18.f_node_colours(X)
    xy = G.project(X["at"].xyz, "dorsal")
    bh = BRAIN_W * G.view_aspect("dorsal")
    rep["D"] = dict(rows={})
    end = y0
    with patched(V17C, **V22.ring_consts(RING_SCALE)):
        box = V17C.D_CH_BOX
        ext = V17C.ring_extent()
        total = box + RING_BRAIN_GAP + BRAIN_W
        check("v30_D_pair_fits", total <= COLW, total=round(total, 2))
        hrow = max(bh, 2 * ext)
        y = y0 + D_TOP
        cy = y + hrow / 2.0
        for col, dn in enumerate(DIRS):
            x0 = LX + col * (RX - LX) + (COLW - total) / 2.0
            tt = rows_by[dn]
            ang, groups, _ = V17C.ring_layout(sm, dn)
            info = ring(fig, x0 + box / 2.0, cy, ang, groups, tt, cscale)
            check(f"v30_{dn}_40", info["n_chords"] == 40 and info["n_fc_higher"] == 20 and info["n_fc_lower"] == 20)
            check(f"v30_{dn}_AB_cross_eq_between", info["n_top_bottom"] == info["n_dashed"])
            rep["D"]["strength_max_shared"] = smax
            rep["D"]["size_key"] = SIZE_KEY[0]
            S.text_mm(fig, LX + col * (RX - LX) + 0.2, y + 2.6, vdir(dn), fontsize=PT_MATH)
            bx0 = x0 + box + RING_BRAIN_GAP
            bwS, bhS = BRAIN_W * BRAIN_SHRINK, bh * BRAIN_SHRINK
            bx = bx0 + (BRAIN_W - bwS) / 2.0
            e, bi = brain(fig, xy, bx, cy - bhS / 2.0, bwS, tt, node_colour, cscale, V23.NODE_AREA)
            end = max(end, cy + hrow / 2.0)
            rep["D"]["rows"][dn] = dict(ring_cx=round(x0 + box / 2.0, 2), ring_cy=round(cy, 2),
                                        ring_diam_outer=round(2 * V17C.CH_R_B1, 2), ring_box=round(box, 2),
                                        brain_x=round(bx, 2), brain_cy=round(cy, 2), brain_w=round(bwS, 2),
                                        brain_h=round(bhS, 2), brain_centre_x=round(bx + bwS / 2.0, 2), ring=info, brain=bi)
    return end


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, stem=STEM, log=print, formats=("png", "pdf", "svg"), c_map="main"):
    global CMAP_C
    CMAP_C = LinearSegmentedColormap.from_list(f"C_{c_map}_v28", C_MAPS[c_map])
    t0 = time.time()
    switched = V26.apply_colours()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    plans, _ = V17C.build_plans(X)
    with patched(V17C, A_BOX_X=A_BOX_X, A_STRIP_W=A_STRIP_W):
        blocks = V19.make_blocks(plans, V20.C_BRAIN_H)
    sch_h, _ = V26.sch_height()
    sch_b = dict(V22.SCH, SCH_BRAIN_H=sch_h)
    with patched(V18, **sch_b):
        gp = V18.schematic_plan(X)
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    rows_by = V21.pair_rows(X, f_sel)
    Ly = {"A": 1.0}
    Ly["B"] = Ly["A"] + a_height(blocks) + V20.GAP
    with patched(V18, **sch_b):
        hB_left = V18.A_Q_DY + 1.0
    b_row = min(max((hB_left - V20.forest_height(0.0)) / (len(V18.B_ROWS) - 1), V20.B_ROW_MIN), V20.B_ROW_MAX)
    hB = max(hB_left, V20.forest_height(b_row))
    Ly["C"] = Ly["B"] + hB + V20.GAP
    Ly["D"] = Ly["C"] + c_height() + D_GAP
    px = 25.4 / V18.DPI
    H = float(np.ceil((Ly["D"] + d_height() + 1.6) / px) * px)
    check("v30_page_le_225", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    rep = dict(version=VERSION, layout_y={k: round(v, 2) for k, v in Ly.items()}, schematic_h=sch_h)
    ends = {}
    with patched(V17C, A_BOX_X=A_BOX_X, A_STRIP_W=A_STRIP_W):
        ends["A"] = panel_a(fig, ov, Ly["A"], X, blocks, rep)
    with patched(V18, **sch_b):
        ends["B_left"] = V20.with_letter(1, V18.panel_a, fig, Ly["B"], X, gp, rep)
    rep["B_schematic"] = dict(rep["A"]["brain_mm"])
    ends["B_right"] = V20.panel_forests(fig, Ly["B"], B, rep, b_row)
    ends["C"] = panel_c(fig, ov, Ly["C"], X, rep)
    check("v30_C_inside", ends["C"] <= Ly["D"] - 1.0, end=round(ends["C"], 2), D=round(Ly["D"], 2))
    ends["D"] = panel_d(fig, Ly["D"], X, rows_by, rep, cscale)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["legacy_colour_hits"] = V26.legacy_colours(fig)
    lay = V18.text_report(fig)
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    log(f"  {stem}: {W_PAGE} x {H:.2f} mm, {round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, f_cscale=cscale, stem=stem, colour_switch=switched)
    return dict(X=X, report=rep, rows_by=rows_by)
