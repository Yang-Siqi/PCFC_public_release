"""Figures 2 and 3, v10 (2026-11-11): the v9 Figure 2 split in two pages (the author's mark-up of 2026-11-11).

    new Figure 2  A  between-release reproducibility (v9 panel A): edge glass brains SMALLER (27.8 -> 22 mm wide),
                     node-map surfaces a little larger (they take the freed room), comparison strip unchanged;
                  B  the two patterns (v9 panel B without the cartoons) in exactly the v9 arrangement (v10c, author
                     feedback 2026-11-11): v_max left half, v_min right half; per half a small dot brain, the
                     ABIDE I and ABIDE II 2 x 2 surface blocks next to each other, the colour bar, 'ABIDE I vs II:
                     r = ...' centred below -- only enlarged to the largest surface row height that fits the half
                     width (tighter gaps; dot brain matched to the block height); its own key row (assembly dots,
                     |v| sizes at the dot-brain scale).  Earlier drafts: one full-width row per pattern
                     (<authors archive>), stacked release blocks (<authors archive>).
    new Figure 3  A  the four assembly cartoons (v9 panel B, lower part) with the assembly / Yeo-7 key row;
                  B  the edge contributions (v9 panel C), unchanged.

Everything drawn comes from the v9 module pcfc/plotting/figure2.py (imported as F2, not modified): the same
inputs, data checks, drawn-value tables (written by the caller to tables/fig2, identical to v9), printed-string
records (LOG['printed'], same keys as v9) and the v9 helpers for the comparison strip, key rows, cartoons and panel C.
Only positions and sizes differ.  The v9 single-page figure stays available through scripts/p2_figure2.py.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pcfc.plotting import figure2 as F2  # noqa: E402  (v9 module: helpers, constants, LOG / CHECKS)
from pcfc.plotting.common import S, glass as G, set_render_cache  # noqa: E402
from pcfc.plotting import cartoon as FC  # noqa: E402
from pcfc.plotting.cartoon import RG  # noqa: E402

VERSION = "v10 split (2026-11-11)"
W_PAGE, H_MAX = F2.W_PAGE, F2.H_MAX
PT_TICK, PT_LAB, PT_TITLE, PT_MIN = F2.PT_TICK, F2.PT_LAB, F2.PT_TITLE, F2.PT_MIN

# ---- new Figure 2, panel A (left block)
A2_MAP_W = 30.0                 # slot of one 2 x 2 node-map block (v9: 26.4)
A2_GLASS_W = 22.0               # edge glass brain width (v9: MAP_W + GLASS_PAD = 27.8)
A2_CMP_KEY_PAD = 2.5            # node-map colour bar must end this far left of the comparison labels

# ---- new Figure 2, panel B (v10c, 2026-11-11 author feedback): EXACTLY the v9 arrangement -- v_max left half, v_min
# right half; per half: small dot brain, the ABIDE I and ABIDE II 2 x 2 surface blocks next to each other, colour bar,
# 'ABIDE I vs II: r = ..' centred below, title above -- only larger ("fang da yi dian"): tighter gaps, and the largest
# surface row height that fits the half width (the dot brain is matched to the block height).
B2_X0 = 2.0                     # left edge of the v_max half
B2_HALF_GAP = 2.4               # gap between the two halves
X_RIGHT = W_PAGE - 1.0          # right content limit
B2_HALF_W = (X_RIGHT - B2_X0 - B2_HALF_GAP) / 2.0
B2_TITLE_DY = 3.3               # title baseline below the panel top (v9 B_TITLE_DY)
B2_MAPS_DY = 7.4                # surface blocks top below the panel top (release titles at block top - 0.8, as v9)
B2_DOT_PAD = 1.2                # the dot brain is 2 x this taller than a block (v9: 21.6 mm vs 18.6 mm)
B2_DOT_GAP = 1.4                # dot brain -> ABIDE I block (v9: 20.4 - 1.0 - 17.0 = 2.4)
B2_MAP_GAP = 0.9                # ABIDE I block -> ABIDE II block (v9 B_MAP_GAP 1.2)
B2_CB_GAP = 0.6                 # ABIDE II block -> colour bar (v9 0.8)
B2_CB_ROOM = 8.7                # colour bar + tick labels (checked after drawing)
B2_R_DY = 2.9                   # r text baseline below the blocks (v9 B_R_DY 2.7)
B2_KEY_DY = 2.8                 # key centre line below the lower of the dot brain / r text


def _letter(fig, x, y, k):
    F2.letter(fig, x, y, k)


def _scaled_dot_area(v_abs, vmax_all, w):
    """v9 B dot area (pt^2) scaled with the dot-brain width (as C scales its nodes: (w / B_DOT_W)^2)."""
    return (w / F2.B_DOT_W) ** 2 * F2.b_dot_area(v_abs, vmax_all)


def _finish(fig, name, need, H_PAGE, figs_log):
    F2.check(f"{name}_page_height_covers_content", need <= H_PAGE, need=need, H_PAGE=H_PAGE)
    F2.check(f"{name}_page_width_eq_178", abs(W_PAGE - 178.0) < 1e-9, W_PAGE=W_PAGE)
    F2.check(f"{name}_page_height_le_225", H_PAGE <= H_MAX, H_PAGE=H_PAGE)
    lay = S.layout_check(fig)
    lay["below_pnas_floor_6pt"] = sorted({t.get_text().strip()[:40] for t in fig.findobj(matplotlib.text.Text)
                                          if t.get_visible() and t.get_text().strip() and t.get_fontsize() < PT_MIN - 1e-6})
    F2.check(f"{name}_min_font_ge_6pt", lay["min_font_pt"] is not None and lay["min_font_pt"] >= PT_MIN - 1e-9,
             min_font_pt=lay["min_font_pt"])
    figs_log[name] = dict(page_mm=[W_PAGE, H_PAGE], page_height_needed_mm=need, layout=lay)
    return lay


def draw_split(cfg, stems=("Figure2_v10", "Figure3_v10"), log=print):
    """Draw the new Figure 2 and Figure 3; returns dict(log, tables, paths={stem: [..]}, layouts, T)."""
    LOG, CHECKS = F2.LOG, F2.CHECKS
    LOG.clear(); CHECKS.clear()
    t0 = time.time()
    set_render_cache(cfg.results_dir / "_cache" / "render")
    labels, n_rel, short, n_all = F2.release_info(cfg)
    F2.COHORTS = tuple(labels)
    F2.CNAME = {c: c.replace("_", " ") for c in labels}
    F2.SHORT, F2.N_REL, F2.N_ALL = short, n_rel, n_all
    COHORTS, CNAME, N_REL = F2.COHORTS, F2.CNAME, F2.N_REL
    T = F2.read_inputs(cfg)
    F2.K_SHOW = int(T["top40_summary"].k.iloc[0])
    out_tables = {}
    at, roi = F2.atlas_project(cfg.roi_order_csv)
    edges = T["itahashi_edges_k200"]
    nodes = T["itahashi_node_maps_k200"]
    pairs = pd.concat([T["fair_comparison_pairs"], T["tmap_pairs"]], ignore_index=True)
    summ = pd.concat([T["fair_comparison_summary"], T["tmap_summary"]], ignore_index=True)
    sm = T["v2_set_membership_nodes"]
    snp = T["itahashi_node_maps_signed_null_pairs"]
    add_p = snp[snp.source == "observed"].rename(columns={"r_net": "value"})[["level", "source", "fit1", "fit2",
                                                                              "perm1", "perm2", "value"]].copy()
    add_p["method"], add_p["object"], add_p["direction"] = "Full FC", F2.SIGNED_OBJ, ""
    pairs = pd.concat([pairs, add_p], ignore_index=True)
    srows = []
    for nul in ("null_label_shuffle_full_protocol", "null_label_shuffle_fixed_setting"):
        x = snp[(snp.level == "cross_folds") & (snp.source == nul)].r_net.to_numpy(float)
        x = x[np.isfinite(x)]
        srows.append(dict(method="Full FC", object=F2.SIGNED_OBJ, direction="", level="cross_folds", null=nul,
                          n_null=len(x), null_median=float(np.median(x)), null_q05=float(np.quantile(x, .05)),
                          null_q95=float(np.quantile(x, .95))))
    summ = pd.concat([summ, pd.DataFrame(srows)], ignore_index=True)
    LOG["a_node_map_row_null"] = srows
    ref_rows = pairs[(pairs.method == "Full FC") & (pairs.object == "full_fc_weight_vector") &
                     (pairs.level == "cross_folds") & (pairs.source == "observed")]
    n_fold = {labels[0]: int(ref_rows.fit1.nunique()), labels[1]: int(ref_rows.fit2.nunique())}
    n_pairs = n_fold[labels[0]] * n_fold[labels[1]]
    K_ITA = int(edges.groupby("cohort").size().iloc[0])
    rows_a = F2.cmp_rows(K_ITA)
    printed_all = LOG.setdefault("printed", {})
    figs_log, paths, layouts = {}, {}, {}

    # ---- cartoon plans (same width as v9: the callout layout and its table stay identical)
    plans, ctab_callouts, sm_c = FC.build_groups(F2.RES, sm, T["cartoon_groups"], T["average_loading"])
    W_CART = W_PAGE - 6.0
    CL_ = FC.make_blocks(plans, W_CART, res=F2.RES)
    LOG["cartoon_gw"], LOG["cartoon_col_gap"] = CL_["gw"], CL_["col_gap"]
    col_x = {"max": 3.0, "min": 3.0 + CL_["gw"] + CL_["col_gap"]}
    log(f"  cartoon plans: {round(time.time() - t0, 1)} s")

    # ---- A data: signed node maps (identical checks to v9)
    nf = nodes[nodes.weights == "foldmean"]
    net = {c: (nf[nf.cohort == c].sort_values("node").strength_hyper.to_numpy(float)
               - nf[nf.cohort == c].sort_values("node").strength_hypo.to_numpy(float)) for c in COHORTS}
    cmap_n = S.get_cmap("signed")
    lim_n = float(np.ceil(max(np.abs(net[c]).max() for c in COHORTS) * 20) / 20)
    imgs_n = {c: F2.BS.render_rgba(F2.BS.colours_for(net[c], cmap_n, -lim_n, lim_n), renderer="mpl") for c in COHORTS}
    sg = T["itahashi_node_maps_signed_k200"]
    sg_sum = T["itahashi_node_maps_signed_summary"].iloc[0]
    for c in COHORTS:
        g = sg[(sg.cohort == c) & (sg.weights == "foldmean")].sort_values("node")
        assert np.allclose(g.net.to_numpy(float), net[c], atol=1e-15, rtol=0)
        assert np.allclose(g.net_recomputed.to_numpy(float), net[c], atol=1e-12, rtol=0)
    r_net_csv = float(np.corrcoef(net[COHORTS[0]], net[COHORTS[1]])[0, 1])
    assert abs(r_net_csv - sg_sum.r_foldmean) < 1e-6, (r_net_csv, sg_sum.r_foldmean)
    assert abs(lim_n - sg_sum.colour_limit_foldmean) < 1e-12
    LOG["a_node_map_signed"] = dict(quantity="net = strength_hyper - strength_hypo (foldmean)", cmap="signed",
                                    lim=lim_n, max_abs=float(max(np.abs(net[c]).max() for c in COHORTS)),
                                    r_foldmean=r_net_csv, r_whole=float(sg_sum.r_whole),
                                    median_225_pairs=float(sg_sum.median_225_pairs),
                                    null_q95_foldmean_full_protocol=float(sg_sum.null_q95_foldmean_full_protocol),
                                    null_q95_fixed_setting=float(sg_sum.null_q95_fixed_setting),
                                    n_perm=int(sg_sum.n_perm),
                                    values={c: [float(t) for t in net[c]] for c in COHORTS})
    w_v4 = max(F2.surf_width(imgs_n[c], F2.RH_V4) for c in COHORTS)
    RH_A = float(np.floor(F2.RH_V4 * (A2_MAP_W - 0.4) / w_v4 * 10) / 10)
    assert max(F2.surf_width(imgs_n[c], RH_A) for c in COHORTS) <= A2_MAP_W - 0.4 + 1e-9
    MX = {COHORTS[0]: F2.MAP_X0, COHORTS[1]: F2.MAP_X0 + A2_MAP_W + F2.MAP_GAP}
    GW_A = A2_GLASS_W
    GH_A = GW_A * G.view_aspect("dorsal")

    # ---- B data: per-release maps
    dv = T["direction_vectors_aligned"]
    vr_all = {dn: {c: dv[f"v_{dn}_{c}_whole"].to_numpy(float) for c in COHORTS} for dn in F2.DIRS}
    lim_b = {dn: float(np.ceil(max(np.abs(vr_all[dn][c]).max() for c in COHORTS) * 20) / 20) for dn in F2.DIRS}
    cmap_v = S.get_cmap("signed")
    imgs_b = {dn: {c: F2.BS.render_rgba(F2.BS.colours_for(vr_all[dn][c], cmap_v, -lim_b[dn], lim_b[dn]),
                                        renderer="mpl") for c in COHORTS} for dn in F2.DIRS}
    asp = G.view_aspect("dorsal")
    # the largest surface row height for which a half (dot brain matched to the block height, the two blocks next to
    # each other, the colour bar) fits the half-page width
    RH_B = None
    for rh in np.arange(16.0, 8.0, -0.1):
        rh = float(np.round(rh, 1))
        wd = (2 * rh + 0.6 + 2 * B2_DOT_PAD) / asp
        wmap = max(sum(F2.surf_width(imgs_b[dn][c], rh) for c in COHORTS) for dn in F2.DIRS)
        if 1.0 + wd + B2_DOT_GAP + wmap + B2_MAP_GAP + B2_CB_GAP + B2_CB_ROOM <= B2_HALF_W:
            RH_B = rh
            break
    assert RH_B is not None
    HB = 2 * RH_B + 0.6                                   # height of one 2 x 2 map block
    WD = (HB + 2 * B2_DOT_PAD) / asp
    half_x = {"max": B2_X0, "min": B2_X0 + B2_HALF_W + B2_HALF_GAP}

    # ---- vertical layout of the new Figure 2 (mm from the top)
    L = {}
    y_cmp0 = F2.A_HDR + 1.3
    L["cmp_end"] = y_cmp0 + F2.comparison_height(rows_a)
    L["cmp_key"] = L["cmp_end"] + 9.3
    a_right_bottom = L["cmp_key"] + 3.4 + 1.6
    # left block, tight: glass, key, node maps, r line; the slack to the comparison column is shared by the two gaps
    left_tight = F2.A_GLASS + GH_A + 2.3 + 4.5 + 0.9 + 2 * RH_A + 0.6 + 1.4 + 3.2 + 0.8
    slack = max(0.0, a_right_bottom - left_tight)
    L["a_glass_end"] = F2.A_GLASS + GH_A
    L["a_key"] = L["a_glass_end"] + 2.3 + 0.35 * slack          # the edge key stays nearer its glass brains
    L["a_maps_hdr"] = L["a_key"] + 4.5 + 0.65 * slack
    L["a_maps"] = L["a_maps_hdr"] + 0.9
    L["a_maps_end"] = L["a_maps"] + 2 * RH_A + 0.6
    L["a_r_line"] = L["a_maps_end"] + 1.4
    L["a_r_text"] = L["a_r_line"] + 3.2
    L["a_bottom"] = max(L["a_r_text"] + 0.8, a_right_bottom)
    L["b"] = L["a_bottom"] + 2.6
    L["b_maps"] = L["b"] + B2_MAPS_DY
    L["b_dots"] = L["b_maps"] - B2_DOT_PAD
    L["b_r_text"] = L["b_maps"] + HB + B2_R_DY
    L["b_key"] = max(L["b_r_text"] + 0.8, L["b_dots"] + WD * asp) + B2_KEY_DY
    L["b_bottom"] = L["b_key"] + 1.8
    H2 = float(np.ceil(L["b_bottom"] + 1.2))

    fig = S.new_figure(W_PAGE, H2)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.default": "it"})
    RG.math_rc()

    # ================================================================ new Figure 2, A left: edges, node maps
    _letter(fig, 1.0, 1.0, 0)
    sel = {c: edges[edges.cohort == c].sort_values("rank") for c in COHORTS}
    w_scale = max(float(sel[c].w_mean.abs().max()) for c in COHORTS)
    for c in COHORTS:
        e = sel[c]
        gx = MX[c] + A2_MAP_W / 2 - GW_A / 2
        hdr = f"{CNAME[c]} (n = {N_REL[c]:,})"
        S.text_mm(fig, gx + GW_A / 2, F2.A_HDR, hdr, ha="center", fontsize=PT_LAB)
        printed_all.setdefault("a_headers", []).append(hdr)
        h, info = F2.glass_edges(fig, at, gx, F2.A_GLASS, GW_A, e.w_mean.to_numpy(float), e[["i", "j"]].to_numpy(int),
                                 w_scale)
        LOG[f"a_glass_{c}"] = dict(info, x_mm=round(gx, 2), width_mm=round(GW_A, 2), height_mm=round(h, 2))
    ka = F2.KeyRow(fig)
    ka.add("line", F2.A_KEY[0], gap=4.0, style=dict(color=F2.POS, lw=1.2))
    ka.add("line", F2.A_KEY[1], gap=0.0, style=dict(color=F2.NEG, lw=1.2))
    xk = (MX[COHORTS[0]] + MX[COHORTS[1]] + A2_MAP_W) / 2 - ka.width() / 2
    ka_right, ka_out = ka.draw(xk, L["a_key"])
    LOG["a_key"] = dict(labels=ka_out, left_mm=round(xk, 2), right_mm=round(ka_right, 2))
    printed_all["a_key"] = ka_out
    F2.node_schematic(fig, F2.A_X0, L["a_maps"] + (2 * RH_A + 0.6 - F2.ICON_H) / 2, F2.ICON_W, F2.ICON_H)
    assert F2.A_X0 + F2.ICON_W <= MX[COHORTS[0]] + (A2_MAP_W - F2.surf_width(imgs_n[COHORTS[0]], RH_A)) / 2 + 0.2
    x_rule = []
    for c in COHORTS:
        wv = F2.surf_width(imgs_n[c], RH_A)
        x_map = MX[c] + (A2_MAP_W - wv) / 2
        S.text_mm(fig, MX[c] + A2_MAP_W / 2, L["a_maps_hdr"], CNAME[c], ha="center", fontsize=PT_TICK)
        printed_all.setdefault("a_map_titles", []).append(CNAME[c])
        F2.surf_2x2(fig, imgs_n[c], x_map, L["a_maps"], RH_A)
        x_rule.append((x_map, x_map + wv))
    xcb = MX[COHORTS[1]] + A2_MAP_W + 0.6
    tl_n, cb_right = F2.colourbar(fig, xcb, L["a_maps"] + 0.6, 2 * RH_A - 0.6, cmap_n, lim_n, r"$\tilde{s}$")
    LOG["a_node_map_signed"]["ticklabels"] = tl_n
    LOG["a_node_map_signed"]["colourbar_right_mm"] = round(cb_right, 2)
    printed_all["a_colourbar_ticks"] = tl_n
    x_l, x_r = x_rule[0][0] + 2.0, x_rule[1][1] - 2.0
    F2.fig_line(fig, [x_l, x_r], [L["a_r_line"]] * 2, color=S.INK, lw=S.LW_AUX)
    r_line = f"r = {r_net_csv:.2f}"
    S.text_mm(fig, (x_l + x_r) / 2, L["a_r_text"], r_line, ha="center", fontsize=PT_LAB)
    LOG["a_node_map_signed"]["r_line"] = r_line
    printed_all["a_r_line"] = r_line
    LOG["a_surface_row_height_mm"] = RH_A

    # ================================================================ new Figure 2, A right: comparison (unchanged)
    lab_w = max([F2.tw(fig, r[1]) for r in rows_a] + [F2.tw(fig, r[0], weight="bold") for r in rows_a])
    x_left = F2.CMP_LAB - lab_w
    assert x_left > cb_right + A2_CMP_KEY_PAD, (x_left, cb_right)
    a_title = f"Between releases ({CNAME[COHORTS[0]]} × {CNAME[COHORTS[1]]})"
    S.text_mm(fig, x_left, F2.A_HDR, a_title, fontsize=PT_TITLE)
    printed_all["a_title"] = a_title
    y_cmp_end, cmp_tab = F2.comparison_panel(fig, y_cmp0, rows_a, pairs, summ, n_pairs)
    assert abs(y_cmp_end - L["cmp_end"]) < 1e-9
    ky, k_right, k_out = F2.comparison_key(fig, x_left, L["cmp_key"], n_pairs)
    assert k_right <= W_PAGE - 0.5, k_right
    assert ky <= L["a_bottom"] + 1e-9, (ky, L["a_bottom"])
    printed_all["a_comparison_key"] = k_out
    out_tables["panel_a_comparison_drawn.csv"] = cmp_tab
    LOG["a_node_map_row"] = cmp_tab[cmp_tab.object == F2.SIGNED_OBJ].iloc[0].to_dict()
    LOG["a_n_pairs"] = n_pairs
    LOG["a_comparison_mm"] = dict(labels_left=round(x_left, 2), axis=[F2.CMP_X0, round(F2.CMP_W, 2)],
                                  key_right=round(k_right, 2))

    # ================================================================ new Figure 2, B: one row per pattern
    _letter(fig, 1.0, L["b"], 1)
    vmax_all = float(np.abs(sm[["v_max", "v_min"]].to_numpy()).max())
    xy = G.project(at.xyz, "dorsal")
    assert np.array_equal(dv.node.to_numpy(int), np.arange(1, 101))
    assert np.array_equal(dv.label.to_numpy(str), roi.roi.to_numpy(str))
    assert np.array_equal(dv.label.to_numpy(str), sm.label.to_numpy(str))
    LOG["b_titles"] = {}
    LOG["b_release_maps"] = {"source": T["_paths"]["direction_vectors_aligned"], "renderer": "mpl",
                             "row_height_mm": RH_B, "cmap": "signed", "dot_brain_width_mm": round(WD, 2),
                             "dot_area_scale": round((WD / F2.B_DOT_W) ** 2, 4)}
    bh2 = WD * asp
    for dn, ttl in F2.B_SETS.items():
        x0 = half_x[dn]
        S.text_mm(fig, x0 + (3.0 if dn == "max" else 1.0), L["b"] + B2_TITLE_DY, F2.sub("v", dn) + ": " + ttl,
                  fontsize=PT_TITLE)
        LOG["b_titles"][dn] = f"v_{dn}: {ttl}"
        dot_top = L["b_dots"]
        xd = x0 + 1.0
        ax = S.ax_mm(fig, xd, dot_top, WD, bh2)
        G.draw_outline(ax, "dorsal", scale=WD / 40.0)
        v = sm[f"v_{dn}"].to_numpy(float)
        assert np.allclose(v, dv[f"v_{dn}_{F2.POOLED}_fold_average"].to_numpy(float), atol=1e-12)
        cols = np.where(v > 0, F2.POS, F2.NEG)
        area = _scaled_dot_area(np.abs(v), vmax_all, WD)
        order = np.argsort(np.abs(v))
        ax.scatter(xy[order, 0], xy[order, 1], s=area[order], c=list(cols[order]), edgecolors="white",
                   linewidths=0.3, zorder=6, clip_on=False)
        G.frame_view(ax, "dorsal", (WD, bh2))
        vr = vr_all[dn]
        lim = lim_b[dn]
        mx = xd + WD + B2_DOT_GAP
        my = L["b_maps"]
        rec = dict(lim=lim, ticks=[-lim, 0.0, lim], dot_brain_mm=[round(xd, 2), round(dot_top, 2), round(WD, 2),
                                                                   round(bh2, 2)])
        for c in COHORTS:
            wv = F2.surf_width(imgs_b[dn][c], RH_B)
            ttl_c = f"{CNAME[c]} (n = {N_REL[c]:,})"
            S.text_mm(fig, mx + wv / 2, my - 0.8, ttl_c, ha="center", fontsize=PT_TICK)
            x_end, y_end = F2.surf_2x2(fig, imgs_b[dn][c], mx, my, RH_B)
            rec[c] = dict(column=f"v_{dn}_{c}_whole", title=ttl_c, x_mm=round(mx, 2), y_mm=round(my, 2),
                          width_mm=round(wv, 2), height_mm=round(HB, 2),
                          norm=float(np.linalg.norm(vr[c])), max_abs=float(np.abs(vr[c]).max()),
                          values=[float(t) for t in vr[c]])
            printed_all.setdefault("b_map_titles", {}).setdefault(dn, []).append(ttl_c)
            mx = mx + wv + B2_MAP_GAP
        xcb = mx - B2_MAP_GAP + B2_CB_GAP
        tl, cb_right_b = F2.colourbar(fig, xcb, my + 0.6, 2 * RH_B - 0.6, cmap_v, lim, r"$v$")
        assert cb_right_b <= x0 + B2_HALF_W + 0.3, (dn, cb_right_b, x0 + B2_HALF_W)
        r_rel = float(np.corrcoef(vr[COHORTS[0]], vr[COHORTS[1]])[0, 1])
        dia = pairs[(pairs.object == "v") & (pairs.direction == dn) & (pairs.level == "cross_whole") &
                    (pairs.source == "observed")]
        assert len(dia) == 1
        F2.check(f"b_r_{dn}_equals_whole_diamond", abs(abs(float(dia.value.iloc[0])) - r_rel) < 1e-3,
                 r=r_rel, diamond=float(dia.value.iloc[0]))
        F2.check(f"b_r_{dn}_positive", r_rel > 0, r=r_rel)
        r_str = f"{F2.pair_text(COHORTS[0], COHORTS[1])}: r = {r_rel:.2f}"
        x_mid = (xd + WD + B2_DOT_GAP + (mx - B2_MAP_GAP)) / 2
        y_r = L["b_r_text"]
        S.text_mm(fig, x_mid, y_r, r_str, ha="center", fontsize=PT_LAB)
        printed_all.setdefault("b_r", {})[dn] = r_str
        printed_all.setdefault("b_colourbar_ticks", {})[dn] = tl
        rec.update(r_release=r_rel, r_release_diamond=float(dia.value.iloc[0]), r_string=r_str, r_text_y_mm=round(y_r, 2))
        rec.update(ticklabels=tl, colorbar_x_mm=round(xcb, 2), colorbar_right_mm=round(cb_right_b, 2),
                   maps_bottom_mm=round(y_end, 2))
        LOG["b_release_maps"][dn] = rec
    # key of the dot brains: assembly dots and |v| sizes (at this figure's dot scale)
    kb2 = F2.KeyRow(fig)
    for st in ("A", "B"):
        kb2.add("marker", f"Assembly {st}", gap=3.0 if st == "A" else 5.0, w=2.6,
                style=dict(marker="o", ms=3.2, mfc=FC.SET_COLOUR[st], mec="white", mew=0.3))
    kb2.add("text", "|v|", gap=1.0)
    for val in (0.05, 0.10, 0.20):
        kb2.add("size", f"{val:.2f}", gap=2.0 if val < 0.2 else 0.0, w=3.0,
                area=float(_scaled_dot_area(val, vmax_all, WD)))
    kb2_right, kb2_out = kb2.draw(B2_X0 + 1.0, L["b_key"])
    LOG["b_key_mm"] = dict(y=round(L["b_key"], 2), left=B2_X0 + 1.0, right=round(kb2_right, 2), labels=kb2_out)
    printed_all["fig2_b_key"] = kb2_out
    drawn_b = dv[["node", "label"]].copy()
    for dn in F2.DIRS:
        drawn_b[f"v_{dn}_pooled_dotmap"] = sm[f"v_{dn}"].to_numpy(float)
        for c in COHORTS:
            drawn_b[f"v_{dn}_{c}_whole_drawn"] = LOG["b_release_maps"][dn][c]["values"]
        drawn_b[f"lim_{dn}"] = LOG["b_release_maps"][dn]["lim"]
    out_tables["panel_b_release_maps_drawn.csv"] = drawn_b
    LOG["layout_fig2_mm"] = {k: (round(v, 2) if not isinstance(v, dict) else {a: round(b, 2) for a, b in v.items()})
                             for k, v in L.items()}
    need2 = float(np.ceil(L["b_bottom"] + 1.0))
    layouts[stems[0]] = _finish(fig, "fig2", need2, H2, figs_log)
    paths[stems[0]] = S.save(fig, cfg.figures_dir / stems[0])
    plt.close(fig)
    log(f"  {stems[0]}: {round(time.time() - t0, 1)} s")

    # ================================================================ new Figure 3
    L3 = {}
    L3["key"] = 3.0
    L3["cart"] = L3["key"] + F2.B_CART_DY
    L3["cart_bottom"] = L3["cart"] + CL_["h"]
    L3["c"] = L3["cart_bottom"] + 3.0
    H3 = float(np.ceil(L3["c"] + F2.c_height_estimate() + 1.0))
    fig = S.new_figure(W_PAGE, H3)
    RG.math_rc()
    _letter(fig, 1.0, 1.0, 0)
    kb = F2.KeyRow(fig)
    for st in ("A", "B"):
        kb.add("pair", f"Assembly {st}", gap=3.0 if st == "A" else 5.0, tint=FC.background(st),
               style=dict(marker="o", ms=2.6, mfc=FC.SET_COLOUR[st], mec="white", mew=0.25))
    kb.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FC.NET_LABEL.items():
        kb.add("rect", ab, gap=2.2 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FC.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    kb_x = 6.0
    kb_right, kb_out = kb.draw(kb_x, L3["key"])
    assert kb_right <= W_PAGE - 1.0, kb_right
    LOG["fig3_a_key_mm"] = dict(y=L3["key"], left=kb_x, right=round(kb_right, 2), labels=kb_out)
    printed_all["fig3_a_key"] = kb_out
    printed_all["b_key"] = kb2_out[:2] + kb2_out[2:] + kb_out[2:]      # v9 key labels, now over two figures
    b_bottom, cart_log = FC.draw_blocks(fig, 3.0, L3["cart"], CL_, plans)
    assert abs(b_bottom - L3["cart_bottom"]) < 1e-6, (b_bottom, L3["cart_bottom"])
    LOG["cartoon"] = cart_log
    callouts = FC.final_table(ctab_callouts, plans)
    out_tables["cartoon_callouts.csv"] = callouts
    out_tables["cartoon_parcels_drawn.csv"] = FC.drawn_table(plans, sm_c)
    printed_all["cartoon_callouts"] = callouts.callout_text.astype(str).tolist()
    printed_all["cartoon_titles"] = [FC.group_title(dn, st) for (dn, st), _ in plans]
    # panel C of v9 = panel B here: v9 draws its letter with index 2; draw it with index 1
    orig_letter = F2.letter
    F2.letter = lambda f_, x_, y_, k_: orig_letter(f_, x_, y_, 1 if k_ == 2 else k_)
    try:
        c_end = F2.panel_c(fig, L3["c"], at, T, out_tables, col_x)
    finally:
        F2.letter = orig_letter
    L3["c_bottom"] = c_end
    LOG["layout_fig3_mm"] = {k: round(v, 2) for k, v in L3.items()}
    need3 = float(np.ceil(c_end + 1.0))
    layouts[stems[1]] = _finish(fig, "fig3", need3, H3, figs_log)
    paths[stems[1]] = S.save(fig, cfg.figures_dir / stems[1])
    plt.close(fig)

    LOG["figures"] = figs_log
    LOG["seconds"] = round(time.time() - t0, 1)
    LOG["version"] = VERSION
    LOG["node_style_c"] = F2.NODE_STYLE
    LOG["releases"] = dict(labels=list(COHORTS), names=CNAME, short=F2.SHORT, n=N_REL, n_all=F2.N_ALL)
    LOG["checks"] = CHECKS
    LOG["outputs"] = {k: [str(p) for p in v] for k, v in paths.items()}
    LOG["inputs"] = T["_paths"]
    return dict(log=LOG, tables=out_tables, paths=paths, layouts=layouts, T=T)
