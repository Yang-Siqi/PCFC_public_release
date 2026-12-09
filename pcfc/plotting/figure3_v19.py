"""Figure 3, v19 (2026-11-19): v18c with the author's layout and panel-F changes.

Changes from v18c (figure3_v18.draw(variant="v18c"), reused read-only wherever a panel is unchanged):
  Layout  three rows, A | D, B | E, C | F: same top per row; A and D also share the bottom (D's body - "v_max" label,
          glass brain, node-link diagram, legend - is moved down as one piece, title line unchanged); B is stretched
          (row pitch and the gap between its two forests) so that its bottom meets E's; the vertical gap between rows
          is v18c's GAP + 4 mm.
  A, D    content unchanged (A: figure3_v18.panel_a; D: the v18 code with a body offset).
  B       both forests on one x scale: spine -0.6 .. 0.7, ticks -0.5 / 0 / +0.5, one value-column width, so the
          zero lines are vertically aligned; value column kept; data unchanged.
  C       v18c panel C (untinted assemblies) with smaller brains (C_BRAIN_H 16 mm; v18c 18 mm); Yeo-7 key kept on
          C's title rows (it now serves F too).
  E       v18c panel E without the circles and without the "o connections shown in F" key; middle header
          "Pattern W = v v^T" (was "Mask ...").  Everything else as v18c.
  F       regrouped.  Per pattern one dorsal glass brain with the same 40 connections as v18c (per sign of Delta FC
          the 20 largest |C_ij|): higher in ASD orange, lower in ASD purple, drawn together; solid = within
          assembly (v_i v_j > 0), dashed = between assemblies (v_i v_j < 0); edge width as v18c; nodes one fixed size
          in their Yeo-7 colour.  Beside each brain a "TD -> ASD" plot (x = FC (r) from 0): row "Higher in ASD" (the
          20 orange connections) and row "Lower in ASD" (the 20 purple ones), mean TD FC (lavender square) -> mean
          ASD FC (magenta circle) with an arrow in the row colour, and a "q up / q down" tag (sign of the row's summed
          C_ij).  TD level = mean FC over TD participants; ASD level = TD level + Delta FC (the OLS coefficient of
          panel E), so TD + Delta FC = ASD holds exactly.  No notes, counts, sums, Yeo-7 or size keys in F.

Data: figure3_v17c.collect (read-only, group-level tables) and the aggregated TD mean FC of every connection
(td_asd_levels: reads the participant-level FC stack read-only, returns only group means and the OLS coefficients).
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
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402

V17C, V17B, V17, V16, F2, FCART = V18.V17C, V18.V17B, V18.V17, V18.V16, V18.F2, V18.FCART
it, rm, vdir, fmt_s, tw, check = V18.it, V18.rm, V18.vdir, V18.fmt_s, V18.tw, V18.check

VERSION = "v19 (2026-11-19): v18c re-laid in three rows; B one x scale; E no circles; F regrouped with TD -> ASD"
STEM = "Figure3_v19"
W_PAGE = V18.W_PAGE
H_LIMIT = 225.0
DIRS = V18.DIRS
COL, FC_HI, FC_LO, INK = V18.COL, V18.FC_HI, V18.FC_LO, V18.INK
PT_TICK, PT_LAB, PT_TITLE, PT_MATH = V18.PT_TICK, V18.PT_LAB, V18.PT_TITLE, V18.PT_MATH
LX, RX, L_RIGHT, R_RIGHT = V18.LX, V18.RX, V18.L_RIGHT, V18.R_RIGHT
HEAD = V18.HEAD
GAP = V18.GAP + 4.0                 # v18c 2.4 mm -> 6.4 mm between rows
TD_COL, ASD_COL = "#8182BA", "#BD4DA3"   # house TD (lavender square) / ASD (magenta circle)

# ---- B: one x scale for both patterns
B_SPINE, B_TICKS = (-0.6, 0.7), (-0.5, 0.0, 0.5)
B_ROW_MAX = 4.4                     # row pitch when stretched (v18c 3.6)
# ---- C
C_BRAIN_H = 16.0                    # v18c 18.0
# ---- F
F_BRAIN_X = RX + 0.6
F_BRAIN_DY = 5.4                    # first brain top below the letter top
F_PLOT_GAP = 3.4                    # brain right -> axis left
F_AX_W = 42.0                       # FC axis width (option a: from 0, 40-45 mm)
F_XLIM = (0.0, 0.5)
F_XTICKS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
F_TAG_GAP = 1.4
F_ROW_GAP = 3.0
F_KEY_DY = 3.4                      # last brain bottom -> key centre line
F_KEY_DESC = 1.4
F_NODE_AREA = 7.5                   # pt^2, one size for every node
F_LR_PT = PT_TICK
MS_TD, MS_ASD = 2.9, 3.2            # marker sizes (pt); small, so the shortest arrow (2.3 mm) keeps a visible shaft
N_PER_SIGN = V18.N_PER_SIGN


# ====================================================================================== data: TD and ASD levels
def td_asd_levels(inputs_npz, X):
    """Aggregated levels of every connection (upper triangle, mean_C_edges order).  Reads the participant-level FC
    stack read-only and returns group means only: TD mean FC, the ASD - TD OLS coefficient (diagnosis, age, sex,
    mean FD, site; all participants; re-computed and checked equal to the Delta FC of panel E), and counts."""
    with np.load(inputs_npz, allow_pickle=False) as z:
        fc = z["FC"].astype(float)
        group, site = z["sub_group"].astype(str), z["sub_site"].astype(str)
        age, sex, fd = z["sub_age"].astype(float), z["sub_sex_code"].astype(float), z["sub_mean_FD"].astype(float)
    n = fc.shape[1]
    iu = np.triu_indices(n, 1)
    mce = X["T"]["mean_C_edges"]
    check("v19_levels_edge_order_eq_mean_C_edges", np.array_equal(mce.i.to_numpy(int), iu[0])
          and np.array_equal(mce.j.to_numpy(int), iu[1]))
    E = fc[:, iu[0], iu[1]]
    del fc
    y = (group == "ASD").astype(float)
    sites = sorted(set(site))
    D = np.column_stack([np.ones(len(y)), age, sex, fd] + [(site == s).astype(float) for s in sites[1:]] + [y])
    check("v19_levels_design_full_rank", int(np.linalg.matrix_rank(D)) == D.shape[1])
    coef, *_ = np.linalg.lstsq(D, E, rcond=None)
    dfc = coef[-1]
    err = float(np.abs(dfc - X["dfc_edges"]).max())
    check("v19_levels_dfc_eq_panel_E", err < 1e-12, max_abs_err=err)
    td = E[y == 0].mean(0)
    out = dict(td=td, dfc=np.asarray(X["dfc_edges"], float), n_all=int(len(y)), n_td=int((y == 0).sum()),
               n_asd=int((y == 1).sum()), n_sites=len(sites), dfc_max_abs_err=err)
    out["asd"] = out["td"] + out["dfc"]
    return out


def edge_index(X):
    mce = X["T"]["mean_C_edges"]
    return {(int(a), int(b)): k for k, (a, b) in enumerate(zip(mce.i.to_numpy(int), mce.j.to_numpy(int)))}


def f_tables(X, L, f_sel, roi):
    """Per pattern and displayed connection: labels, within / between, sign of v_i v_j, TD FC, Delta FC, ASD FC,
    C_ij; summary per pattern and row (higher / lower) and over all 4,950 connections per assembly block."""
    D = X["D"]
    mce = X["T"]["mean_C_edges"]
    idx = edge_index(X)
    lab = roi.roi.to_numpy(str)
    hemi = roi.hemisphere.to_numpy(str)
    net = np.asarray(X["at"].networks).astype(str)
    check("v19_roi_networks_eq_atlas", np.array_equal(net, roi.network.to_numpy(str)))
    rows, summ, blocks = [], [], []
    for dn in DIRS:
        g = f_sel[dn][0]
        st = D[f"set_{dn}"]
        v = D[f"v_{dn}"]
        Wm = mce[f"W_unit_mean_{dn}"].to_numpy(float)
        C = D[f"C_{dn}"]
        for col, word in (("hyper", "higher"), ("hypo", "lower")):
            r = g[col]["rows"]
            k = np.array([idx[(int(a), int(b))] for a, b in zip(r.i, r.j)])
            ii, jj = r.i.to_numpy(int), r.j.to_numpy(int)
            within = st[ii] == st[jj]
            check(f"v19_{dn}_{col}_W_sign_eq_relation", bool(np.all((Wm[k] > 0) == within)))
            check(f"v19_{dn}_{col}_vv_sign_eq_relation", bool(np.all((v[ii] * v[jj] > 0) == within)))
            check(f"v19_{dn}_{col}_C_eq_rows", np.allclose(C[k], r.C_pooled.to_numpy(float), atol=1e-15, rtol=0))
            check(f"v19_{dn}_{col}_dfc_sign", bool(np.all(np.sign(L["dfc"][k]) == (1 if col == "hyper" else -1))))
            for n_, (e, a, b) in enumerate(zip(k, ii, jj)):
                rows.append(dict(pattern=f"v_{dn}", row=f"{word} in ASD", rank_abs_C=n_ + 1, i=a, j=b,
                                 region_i=lab[a], region_j=lab[b], hemisphere_i=hemi[a], hemisphere_j=hemi[b],
                                 network_i=net[a], network_j=net[b],
                                 assembly_i=st[a], assembly_j=st[b],
                                 relation="within" if st[a] == st[b] else "between",
                                 vivj_sign="+" if Wm[e] > 0 else "-", W_ij=Wm[e],
                                 interhemispheric=bool(hemi[a] != hemi[b]),
                                 TD_FC=L["td"][e], delta_FC=L["dfc"][e], ASD_FC=L["asd"][e], C_ij=C[e],
                                 effect_on_q="raises q" if C[e] > 0 else "lowers q"))
            inter = hemi[ii] != hemi[jj]
            dmn_lr = inter & (net[ii] == "Default") & (net[jj] == "Default")
            sC = float(C[k].sum())
            summ.append(dict(pattern=f"v_{dn}", row=f"{word} in ASD", n=len(k),
                             mean_TD_FC=L["td"][k].mean(), mean_delta_FC=L["dfc"][k].mean(),
                             mean_ASD_FC=L["asd"][k].mean(), min_TD_FC=L["td"][k].min(), max_TD_FC=L["td"][k].max(),
                             n_TD_FC_positive=int((L["td"][k] > 0).sum()), n_ASD_FC_positive=int((L["asd"][k] > 0).sum()),
                             n_within=int(within.sum()), n_within_A=int((within & (st[ii] == "A")).sum()),
                             n_within_B=int((within & (st[ii] == "B")).sum()), n_between=int((~within).sum()),
                             n_interhemispheric=int(inter.sum()), n_DMN_DMN_interhemispheric=int(dmn_lr.sum()),
                             mean_TD_FC_DMN_DMN_inter=float(L["td"][k][dmn_lr].mean()) if dmn_lr.any() else np.nan,
                             mean_ASD_FC_DMN_DMN_inter=float(L["asd"][k][dmn_lr].mean()) if dmn_lr.any() else np.nan,
                             n_raise_q=int((C[k] > 0).sum()), n_lower_q=int((C[k] < 0).sum()), sum_C=sC,
                             q_tag="q up" if sC > 0 else "q down"))
        i_all, j_all = mce.i.to_numpy(int), mce.j.to_numpy(int)
        for blk, m in (("within A", (st[i_all] == "A") & (st[j_all] == "A")),
                       ("within B", (st[i_all] == "B") & (st[j_all] == "B")),
                       ("between A and B", st[i_all] != st[j_all])):
            w = np.abs(Wm[m])
            blocks.append(dict(pattern=f"v_{dn}", block=blk, n_connections=int(m.sum()),
                               absW_weighted_mean_TD_FC=float((w * L["td"][m]).sum() / w.sum()),
                               absW_weighted_mean_delta_FC=float((w * L["dfc"][m]).sum() / w.sum()),
                               absW_weighted_mean_ASD_FC=float((w * L["asd"][m]).sum() / w.sum()),
                               plain_mean_TD_FC=float(L["td"][m].mean()),
                               share_TD_FC_positive=float((L["td"][m] > 0).mean()),
                               sum_C=float(C[m].sum())))
    return pd.DataFrame(rows), pd.DataFrame(summ), pd.DataFrame(blocks)


# ====================================================================================== D: v18 code, body offset
def panel_d(fig, y0, X, gp, rep, dy=0.0):
    """figure3_v18.panel_d with the body ("v_max" label, brain, node-link, legend) moved down by dy."""
    title = "Same pattern as connections"
    V17.letter(fig, RX, y0, 3, title)
    title_end = RX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, V18.MATH["qFC"], fontsize=PT_LAB)
    eq_right = x_eq + tw(fig, V18.MATH["qFC"], PT_LAB)
    check("v19_D_equation_fits", eq_right <= R_RIGHT, right=round(eq_right, 2))
    yb = y0 + dy
    bx = RX + 0.6
    S.text_mm(fig, bx, yb + V18.SCH_LAB_DY, vdir("max"), fontsize=PT_TITLE)
    bw = V18.draw_glass(fig, gp, V18.SCH_VIEW, bx, yb + V18.SCH_BRAIN_DY, V18.SCH_BRAIN_H)
    nx = bx + bw + V18.D_NET_GAP
    net = V18.node_link(fig, nx, yb + V18.SCH_BRAIN_DY, V18.D_NET_W, V18.SCH_BRAIN_H)
    kx = nx + V18.D_NET_W + V18.D_KEY_GAP
    tx = kx + V18.F_GLYPH + 0.8
    yl = yb + V18.SCH_BRAIN_DY + 2.9
    rights = []
    for m, (rel, fc_up, q_up) in enumerate([("within", True, True), ("between", False, True)]):
        yy = yl + m * 7.0
        kw = dict(dashes=(2.6, 1.6), dash_capstyle="butt") if rel == "between" else dict(solid_capstyle="butt")
        F2.fig_line(fig, [kx, kx + V18.F_GLYPH], [yy - 0.9, yy - 0.9], color=V18.EDGE_GREY, lw=0.8, **kw)
        S.text_mm(fig, tx, yy, V18.MATH[rel], fontsize=PT_MATH)
        S.text_mm(fig, tx, yy + 3.1, V18.rule(fc_up, q_up), fontsize=PT_MATH)
        rights += [tx + tw(fig, V18.MATH[rel], PT_MATH), tx + tw(fig, V18.rule(fc_up, q_up), PT_MATH)]
    check("v19_D_legend_fits", max(rights) <= R_RIGHT, right=round(max(rights), 2))
    rep["D"] = dict(body_dy=round(dy, 2), brain_w=round(bw, 2), net_x=round(nx, 2), key_x=round(kx, 2),
                    key_right=round(max(rights), 2), equation_right=round(eq_right, 2),
                    net=dict(within_edges=net["within"], between_edges=net["between"]))
    return yb + V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6


def d_height(dy=0.0):
    return dy + V18.SCH_BRAIN_DY + V18.SCH_BRAIN_H + 0.6


# ====================================================================================== B: one x scale
def b_height(row=V18.B_ROW, extra=0.0):
    blk = V18.B_BLK + 3 * (row - V18.B_ROW) + extra
    return V18.B_TOP + (len(DIRS) - 1) * blk + 3.6 + (len(V18.B_ROWS) - 1) * row + 4.0 + 6.8


def b_stretch(target):
    """Row pitch and extra gap between the two forests so that B's height is `target` (never below v18c's)."""
    base = b_height()
    need = max(target - base, 0.0)
    d_row = min(need / 6.0, B_ROW_MAX - V18.B_ROW)
    row = V18.B_ROW + d_row
    extra = max(need - 6.0 * d_row, 0.0)
    return row, extra


def panel_b(fig, y0, B, rep, row=V18.B_ROW, extra=0.0):
    V17.letter(fig, LX, y0, 1, "Assembly-level differences")
    ax_w = V18.B_AX_X1 - V18.B_AX_X0
    val_w = max(tw(fig, fmt_s(B[(dn, q_)][0]), PT_TICK) for dn in DIRS for q_, *_ in V18.B_ROWS)
    k_ = (ax_w - V18.B_PAD_L - V18.B_GAP_V - val_w) / (B_SPINE[1] - B_SPINE[0])
    xlim = (B_SPINE[0] - V18.B_PAD_L / k_, B_SPINE[1] + (V18.B_GAP_V + val_w) / k_)
    x_zero = V18.B_AX_X0 + (0.0 - xlim[0]) * k_
    blk = V18.B_BLK + 3 * (row - V18.B_ROW) + extra
    rep["B"] = dict(row_pitch=round(row, 3), extra_gap=round(extra, 3), x_zero_mm=round(x_zero, 3),
                    mm_per_unit=round(k_, 3), spine=list(B_SPINE), ticks=list(B_TICKS), xlim=[round(x, 4) for x in xlim])
    end = y0
    for n, dn in enumerate(DIRS):
        yb = y0 + V18.B_TOP + n * blk
        S.text_mm(fig, x_zero, yb + 2.9, vdir(dn), fontsize=PT_TITLE, ha="center")
        ys = [yb + 5.6 + r * row for r in range(len(V18.B_ROWS))]
        for r, (q_, words, sym, col, _) in enumerate(V18.B_ROWS):
            S.text_mm(fig, V18.B_LAB_X, ys[r] + 1.0, f"{words} ({sym})", fontsize=PT_MATH, ha="right")
        ax_y = yb + 3.6
        ax_h = (ys[-1] - ys[0]) + 4.0
        ax = S.ax_mm(fig, V18.B_AX_X0, ax_y, ax_w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(ax_y + ax_h, ax_y)
        ax.plot([0.0, 0.0], [ys[0] - 2.0, ax_y + ax_h], color=S.MUTED, lw=0.5, zorder=1, solid_capstyle="butt")
        printed = []
        for r, (q_, words, sym, col, ms) in enumerate(V18.B_ROWS):
            d, lo, hi = B[(dn, q_)]
            check(f"v19_B_{dn}_{q_}_inside_axis", B_SPINE[0] <= lo and hi <= B_SPINE[1], lo=lo, hi=hi)
            yy = ys[r]
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.9 if q_ != "q" else 1.2, solid_capstyle="butt", zorder=3)
            ax.scatter([d], [yy], s=ms, color=col, edgecolors="white", linewidths=0.4, zorder=4)
            s_ = fmt_s(d)
            ax.text(xlim[1], yy, s_, ha="right", va="center", fontsize=PT_TICK, color=INK)
            printed.append(s_)
        ax.set_yticks([])
        ax.set_xticks(list(B_TICKS))
        ax.set_xticklabels([fmt_s(t, 1) if t else "0" for t in B_TICKS])
        F2.clean_axis(ax, keep=("bottom",))
        ax.spines["bottom"].set_bounds(*B_SPINE)
        S.text_mm(fig, x_zero, ax_y + ax_h + 6.0, "ASD − TD (SD units)", fontsize=PT_LAB, ha="center")
        end = ax_y + ax_h + 6.8
        rep["B"][dn] = dict(printed=printed, top=round(yb, 2), x_zero_mm=round(x_zero, 3))
    return end


# ====================================================================================== C: smaller brains
def make_blocks(plans, brain_h=C_BRAIN_H):
    bw = V17C.block_width()
    blocks = {}
    for (dn, st), gp in plans:
        b = V17C.RegionBlock(gp, bw, brain_h, V17C.VIEW_GAP, F2.RES, FCART.sub("v", dn) + f" assembly {st}: {gp.title}")
        check(f"v19_C_{dn}_{st}_views_fit", b.views_w <= bw and b.title_w <= bw)
        blocks[(dn, st)] = b
    return blocks


# ====================================================================================== E: no circles, "Pattern W"
def panel_e(fig, ov, y0, X, rep):
    title = "Pattern-weighted FC changes"
    V17.letter(fig, RX, y0, 4, title)
    title_end = RX + 4.4 + F2.tw(fig, title, PT_TITLE, "bold")
    x_eq = title_end + 4.0
    S.text_mm(fig, x_eq, y0 + HEAD - 0.2, V18.MATH["dq"], fontsize=PT_LAB)
    check("v19_E_equation_fits", x_eq + tw(fig, V18.MATH["dq"], PT_LAB) <= R_RIGHT)
    k = F2.KeyRow(fig, fontsize=PT_MATH)
    k.add("rect", "FC higher in ASD", gap=3.6, w=2.2, h=1.8, style=dict(facecolor=FC_HI, edgecolor="none"))
    k.add("rect", "FC lower in ASD", gap=0.0, w=2.2, h=1.8, style=dict(facecolor=FC_LO, edgecolor="none"))
    k_x = RX + 0.4 + (R_RIGHT - RX - 0.4 - k.width()) / 2.0
    _, k_out = k.draw(k_x, y0 + V18.E_KEY_DY)
    mx1, mx2, mx3 = V18.e_geometry()
    E_M, E_OP, n = V18.E_M, V18.E_OP, 100
    lim, lim_c = X["dfc_lim"], X["C_lim"]
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    halo_s = [pe.withStroke(linewidth=1.2, foreground="white")]
    kk = E_M / n
    yh = y0 + V18.E_HDR
    S.text_mm(fig, mx1 + E_M / 2.0, yh, V17.MATH["dfc"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx2 + E_M / 2.0, yh, "Pattern " + V17.MATH["W"], fontsize=PT_MATH, ha="center")
    S.text_mm(fig, mx3 + E_M / 2.0, yh, rf"Constrained $\Delta{rm('FC')}$", fontsize=PT_MATH, ha="center")
    rep["E"] = dict(dfc_lim=lim, constrained_lim=lim_c, key=k_out, circles=0, rows={})
    for r, dn in enumerate(DIRS):
        my = y0 + V18.E_TOP + r * (E_M + V18.E_ROW_GAP)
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
    my2 = y0 + V18.E_TOP + E_M + V18.E_ROW_GAP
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


# ====================================================================================== F: one brain + TD -> ASD
def f_geometry(fig):
    """Brain width from the column: brain | gap | FC axis | tag."""
    tag_w = max(tw(fig, f_tag(u), PT_MATH) for u in (True, False))
    w = R_RIGHT - F_BRAIN_X - F_PLOT_GAP - F_AX_W - F_TAG_GAP - tag_w
    return w, w * G.view_aspect("dorsal"), tag_w


def f_tag(q_up):
    return rf"${it('q')}$ {'↑' if q_up else '↓'}"


def f_height(h_brain):
    return F_BRAIN_DY + len(DIRS) * h_brain + (len(DIRS) - 1) * F_ROW_GAP + F_KEY_DY + F_KEY_DESC


def f_brain(fig, xy, x, y, w, rows, node_colour, cscale):
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    n_dash = 0
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = V18.LW_E0 + (V18.LW_E1 - V18.LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        if r.set_relation == "between":
            kw = dict(dashes=(V18.DASH_ON / lw, V18.DASH_OFF / lw), dash_capstyle="butt")
            n_dash += 1
        else:
            kw = dict(solid_capstyle="round")
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HI if float(r.delta_fc_pooled) > 0 else FC_LO,
                lw=lw, alpha=V18.EDGE_ALPHA, zorder=4, clip_on=False, **kw)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    ax.scatter(xy[act, 0], xy[act, 1], s=F_NODE_AREA, c=[node_colour[k] for k in act], edgecolors="white",
               linewidths=V18.NODE_EW, zorder=6, clip_on=False)
    S.text_mm(fig, x + 0.6, y + 2.6, "L", fontsize=F_LR_PT)
    S.text_mm(fig, x + w - 0.6, y + 2.6, "R", ha="right", fontsize=F_LR_PT)
    return y + h, dict(n_edges=int(len(rows)), n_nodes=int(len(act)), n_dashed=n_dash,
                       n_solid=int(len(rows)) - n_dash)


def f_plot(fig, x, y, means, tags, dn, tag_w):
    """TD -> ASD plot.  y = top of the block (pattern label).  means: {"hyper": (td, asd), "hypo": (td, asd)}."""
    k_ = F_AX_W / (F_XLIM[1] - F_XLIM[0])
    S.text_mm(fig, x, y + 2.6, vdir(dn), fontsize=PT_TITLE)
    rows = (("hyper", "Higher in ASD", FC_HI), ("hypo", "Lower in ASD", FC_LO))
    y_rows = [y + 8.8, y + 15.0]
    ax_top, ax_bot = y + 4.0, y + 17.4
    ax = S.ax_mm(fig, x, ax_top, F_AX_W, ax_bot - ax_top)
    ax.set_xlim(*F_XLIM)
    ax.set_ylim(ax_bot, ax_top)
    ax.patch.set_alpha(0.0)
    out = {}
    for (col, word, c), yr in zip(rows, y_rows):
        td, asd = means[col]
        S.text_mm(fig, x, yr - 2.0, word, fontsize=PT_LAB, color=c)
        ax.annotate("", xy=(asd, yr), xytext=(td, yr), zorder=3,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=c, lw=0.9,
                                    shrinkA=MS_TD / 2.0, shrinkB=MS_ASD / 2.0 + 0.1, mutation_scale=4.5))
        ax.plot([td], [yr], ls="none", marker="s", ms=MS_TD, mfc=TD_COL, mec="white", mew=0.3, zorder=4,
                clip_on=False)
        ax.plot([asd], [yr], ls="none", marker="o", ms=MS_ASD, mfc=ASD_COL, mec="white", mew=0.3, zorder=5,
                clip_on=False)
        S.text_mm(fig, x + F_AX_W + F_TAG_GAP, yr + 1.0, f_tag(tags[col]), fontsize=PT_MATH)
        out[col] = dict(td_mm=round(x + (td - F_XLIM[0]) * k_, 2), asd_mm=round(x + (asd - F_XLIM[0]) * k_, 2),
                        shift_mm=round((asd - td) * k_, 2), label_right_mm=round(x + tw(fig, word, PT_LAB), 2))
    ax.set_yticks([])
    ax.set_xticks(list(F_XTICKS))
    ax.set_xticklabels(["0" if t == 0 else f"{t:.1f}" for t in F_XTICKS])
    ax.tick_params(axis="x", labelsize=PT_TICK, length=1.6, width=0.5, pad=1.2)
    F2.clean_axis(ax, keep=("bottom",))
    S.text_mm(fig, x + F_AX_W / 2.0, ax_bot + 6.0, rf"FC (${it('r')}$)", fontsize=PT_LAB, ha="center")
    out["mm_per_unit"] = round(k_, 3)
    return ax_bot + 6.8, out


F_PLOT_H = 17.4 + 6.8               # pattern label top -> x label bottom


def panel_f(fig, y0, X, f_sel, L, rep, cscale):
    V18.letter_words(fig, RX, y0, 5, "Hyper and hypo FC act together", V18.F_TITLE_MAX_WORDS)
    title_end = RX + 4.4 + F2.tw(fig, "Hyper and hypo FC act together", PT_TITLE, "bold")
    kt = F2.KeyRow(fig, fontsize=PT_MATH)
    kt.add("marker", "TD", gap=2.6, w=1.8, style=dict(marker="s", ms=MS_TD, mfc=TD_COL, mec="white", mew=0.3))
    kt.add("marker", "ASD", gap=0.0, w=1.8, style=dict(marker="o", ms=MS_ASD, mfc=ASD_COL, mec="white", mew=0.3))
    kt_x = R_RIGHT - kt.width()
    check("v19_F_td_asd_key_right_of_title", kt_x >= title_end + 3.0, key=round(kt_x, 2), title=round(title_end, 2))
    kt.draw(kt_x, y0 + HEAD - 1.0)
    nets, node_colour = V18.f_node_colours(X)
    D = X["D"]
    xy = G.project(X["at"].xyz, "dorsal")
    w, h, tag_w = f_geometry(fig)
    idx = edge_index(X)
    ax_x = F_BRAIN_X + w + F_PLOT_GAP
    rep["F"] = dict(brain_w=round(w, 2), brain_h=round(h, 2), axis_x=[round(ax_x, 2), round(ax_x + F_AX_W, 2)],
                    xlim=list(F_XLIM), rows={})
    yb = y0 + F_BRAIN_DY
    for r, dn in enumerate(DIRS):
        g = f_sel[dn][0]
        rows = pd.concat([g[c]["rows"] for c in ("hyper", "hypo")], ignore_index=True)
        check(f"v19_F_{dn}_40_edges", len(rows) == 2 * N_PER_SIGN)
        ybe, bi = f_brain(fig, xy, F_BRAIN_X, yb, w, rows, node_colour, cscale)
        means, tags = {}, {}
        for col in ("hyper", "hypo"):
            rr = g[col]["rows"]
            k = np.array([idx[(int(a), int(b))] for a, b in zip(rr.i, rr.j)])
            td, dfc = float(L["td"][k].mean()), float(L["dfc"][k].mean())
            asd = float(L["asd"][k].mean())
            check(f"v19_F_{dn}_{col}_td_plus_dfc_eq_asd", abs(td + dfc - asd) < 1e-12)
            check(f"v19_F_{dn}_{col}_inside_axis", F_XLIM[0] <= min(td, asd) and max(td, asd) <= F_XLIM[1])
            means[col] = (td, asd)
            tags[col] = bool(g[col]["sum_C"] > 0)
        yp = yb + (h - F_PLOT_H) / 2.0
        _, po = f_plot(fig, ax_x, yp, means, tags, dn, tag_w)
        check(f"v19_F_{dn}_tag_inside_page", ax_x + F_AX_W + F_TAG_GAP + tag_w <= R_RIGHT + 1e-6)
        rep["F"]["rows"][dn] = dict(brain=bi, means={c: dict(td=means[c][0], asd=means[c][1]) for c in means},
                                    q_up=tags, plot=po, brain_top=round(yb, 2), plot_top=round(yp, 2))
        yb = ybe + F_ROW_GAP
    y_last = yb - F_ROW_GAP
    k2 = F2.KeyRow(fig, fontsize=PT_MATH)
    k2.add("line", "within assembly", gap=4.0, w=4.0, style=dict(color=V18.EDGE_GREY, lw=0.8))
    k2.add("line", "between assemblies", gap=0.0, w=4.0,
           style=dict(color=V18.EDGE_GREY, lw=0.8, dashes=(2.6, 1.6), dash_capstyle="butt"))
    yk = y_last + F_KEY_DY
    k2.draw(RX + (R_RIGHT - RX - k2.width()) / 2.0, yk)
    rep["F"]["key_width"] = round(k2.width(), 2)
    return yk + F_KEY_DESC


# ====================================================================================== page
def draw(tables_dir, figures_dir, cache_dir, L, stem=STEM, log=print, formats=("png", "pdf")):
    t0 = time.time()
    X = V17C.collect(tables_dir)
    set_render_cache(cache_dir)
    B, rows_B, b_src = V17B.read_threeterm(X)
    log(f"  data: {len(V17.CHECKS)} checks ({round(time.time() - t0, 1)} s)")
    plans, _ = V17C.build_plans(X)
    blocks = make_blocks(plans)                         # untinted (glass) assemblies, as v18c
    gp = V18.schematic_plan(X)
    log(f"  glass: {round(time.time() - t0, 1)} s")
    f_sel = {dn: V18.f_select_per_sign(X, dn) for dn in DIRS}
    cscale = float(max(np.abs(f_sel[dn][0][c]["rows"].C_pooled).max() for dn in DIRS for c in ("hyper", "hypo")))
    # ---- three rows
    hA = V18.A_Q_DY + 1.0
    dD = hA - d_height(0.0)                              # D body down so that D ends with A
    Ly = {"A": 1.0, "D": 1.0}
    row1_end = Ly["A"] + hA
    Ly["B"] = Ly["E"] = row1_end + GAP
    hE = V18.e_height()
    b_row, b_extra = b_stretch(hE)
    hB = b_height(b_row, b_extra)
    row2_end = Ly["B"] + max(hB, hE)
    Ly["C"] = Ly["F"] = row2_end + GAP
    hC = V18.c_height(blocks)
    H = float(np.ceil(Ly["C"] + hC + 1.0))
    check("v19_page_height_le_limit", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    V17C.setup_math()
    ov = V16.page_overlay(fig, 0.0, 0.0, W_PAGE, H)
    ov.set_zorder(20)
    w_f, h_f, _ = f_geometry(fig)
    hF = f_height(h_f)
    check("v19_F_inside_page", Ly["F"] + hF <= H - 0.5, end=round(Ly["F"] + hF, 2), H=H)
    rep = dict(version=VERSION, layout_y=dict(Ly), heights=dict(A=hA, B=hB, C=hC, D=d_height(dD), E=hE, F=hF))
    ends = {}
    ends["A"] = V18.panel_a(fig, Ly["A"], X, gp, rep)
    ends["B"] = panel_b(fig, Ly["B"], B, rep, b_row, b_extra)
    ends["C"] = V18.panel_c(fig, ov, Ly["C"], X, blocks, rep)
    ends["D"] = panel_d(fig, Ly["D"], X, gp, rep, dD)
    ends["E"] = panel_e(fig, ov, Ly["E"], X, rep)
    ends["F"] = panel_f(fig, Ly["F"], X, f_sel, L, rep, cscale)
    check("v19_A_D_same_bottom", abs(ends["A"] - ends["D"]) < 0.05, A=round(ends["A"], 2), D=round(ends["D"], 2))
    check("v19_row1_before_row2", max(ends["A"], ends["D"]) <= Ly["B"] - GAP + 1e-6)
    check("v19_row2_before_row3", max(ends["B"], ends["E"]) <= Ly["C"] - GAP + 1e-6)
    check("v19_C_inside_page", ends["C"] <= H - 0.5, end=round(ends["C"], 2), H=H)
    rep["ends"] = {k: round(v, 2) for k, v in ends.items()}
    rep["rows"] = {"1 (A | D)": dict(top=Ly["A"], bottom_left=round(ends["A"], 2), bottom_right=round(ends["D"], 2)),
                   "2 (B | E)": dict(top=round(Ly["B"], 2), bottom_left=round(ends["B"], 2),
                                     bottom_right=round(ends["E"], 2)),
                   "3 (C | F)": dict(top=round(Ly["C"], 2), bottom_left=round(ends["C"], 2),
                                     bottom_right=round(ends["F"], 2))}
    rep["gaps"] = dict(row1_row2=round(Ly["B"] - max(ends["A"], ends["D"]), 2),
                       row2_row3=round(Ly["C"] - max(ends["B"], ends["E"]), 2))
    lay = V18.text_report(fig)
    check("v19_no_regular_text_below_6p5", not lay["regular_below_6p5"], below=lay["regular_below_6p5"][:5])
    check("v19_script_labels_ge_7pt", not lay["script_labels_below_7"], below=lay["script_labels_below_7"][:5])
    check("v19_printed_scripts_ge_6pt", not lay["scripts_below_6pt"], below=lay["scripts_below_6pt"][:5])
    rep["layout"] = lay
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=V18.DPI)
    plt.close(fig)
    check("v19_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    check("v19_no_text_over_images", not lay["text_over_images"], over=lay["text_over_images"][:6])
    check("v19_text_margins_ge_1mm",
          lay["min_left_margin_mm"][0] >= V18.MARGIN_MIN - 0.05 and lay["min_right_margin_mm"][0] >= V18.MARGIN_MIN - 0.05,
          left=str(lay["min_left_margin_mm"]), right=str(lay["min_right_margin_mm"]))
    log(f"  {stem}: {W_PAGE} x {H} mm, min font {lay['min_font_pt']} pt, scripts {lay['min_printed_script_pt']} pt, "
        f"{round(time.time() - t0, 1)} s")
    rep.update(page_mm=[W_PAGE, H], paths=paths, B_values={f"{k[0]}_{k[1]}": v for k, v in B.items() if k != "n"},
               B_source=b_src, f_cscale=cscale, stem=stem)
    return dict(X=X, report=rep, f_sel=f_sel, B=B, checks=dict(V17.CHECKS))
