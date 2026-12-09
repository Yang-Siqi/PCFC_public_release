"""Figure 1 v13 DRAFT (2026-11-17), built from v12 (2026-11-14). Not the manuscript figure.

  (i)   Panel A: every math label in the font approach of PR #1 (figure1_schematic_v13.py): variables in Arial italic
        through explicit \\mathit, names and operators upright; geometry and wording of the v12 schematic unchanged.
        The same convention is applied to the other symbols of the figure: G-bar in D (titles, r caption), r in the D
        key result and n in the B / C titles (ITALIC_SYMBOLS; False restores the v12 upright n / r / G).
  (ii)  Panel D, right: the 50 edges with the largest |G-bar_ij| (upper triangle, sign ignored) of each model, next to
        its matrix. VARIANT 'binary' (default; stem Figure1_v13): the same network-ordered matrix with only the selected
        edges marked (both triangles), so it reads as the thresholded version of the matrix on its left. VARIANT 'ring'
        (stem Figure1_v13b): the 100 parcels on a ring ordered as the matrix rows (LH left half, RH right half, VIS at the
        top to DMN at the bottom; Yeo colours as the matrix bars), one chord per selected edge, disc area = number of
        selected edges at the parcel. Descriptors of both edge sets, a random 50-edge reference, the rank
        structure of each G-bar and the |v_max| ranks of the PCFC hub parcels go to the build log and to
        <stem>_top50_descriptors.csv; the edge lists to <stem>_top50_edges.csv (aggregate model weights only).
  (iii) Layout: D gains a second sub-column; the matrices shrink from 38 to 32 mm; the B / C forest axes narrow from
        81.5 to 58.5 mm (C 26.5 mm each; C titles on two lines); page 178 mm wide. v12 alignment rules kept: letters A-C
        on one x; D letter on the B letter line; top of D = B title baseline; bottom of D = C key baseline; the B / C
        row pitch is solved so the left column ends where D ends.
Data, colours, B / C content, D matrices, colour limits and r are those of v12. The v9 and v12 modules are imported
read-only (their constants are patched in memory only); the chord helpers come from the sci-figures toolkit
(brainfig.chord), from the project copy vendor/sci-figures when the core_code copy lacks it.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

from . import figure1 as F1
from . import figure1_v12 as V12          # importing v12 applies its in-memory patches of the v9 constants (rows, labels)
from .figure1 import (S, A, M, check_fonts, mpl, _mathtext, svg_font_sizes, PT_MIN, FS, FS_TICK, FS_TITLE, INK,
                      PCFC, MAX_H_MM)
from .common import PKG_ROOT
from . import figure1_schematic_v13 as SC13

VERSION = "v13 draft (2026-11-17): PR #1 math font; D top-50 edges"
ROWS = V12.ROWS12
ITALIC_SYMBOLS = True
SYM_N = r"$\mathit{n}$" if ITALIC_SYMBOLS else "n"
SYM_GBAR = r"$\bar{\mathit{G}}$" if ITALIC_SYMBOLS else r"$\bar{G}$"
SYM_R_BOLD = r"$\mathbfit{r}$" if ITALIC_SYMBOLS else "r"
TOP_TITLE = (r"Top 50 edges ($|\bar{\mathit{G}}|$)" if ITALIC_SYMBOLS else r"Top 50 edges ($|\bar{G}|$)")

TOP_K = 50
RAND_DRAWS, RAND_SEED = 10_000, 20261117
HUB_DEGREE = 5                           # descriptive: a parcel with >= 5 of the selected edges
EDGE_COL = {"PCFC": PCFC, "EdgewiseFC": INK}

# ---- geometry (mm from the top-left corner)
W_MM = F1.W_MM                           # 178
LETTER_X = 1.5
B_LETTER_Y = F1.B_LETTER_Y               # 44.0
TOP_Y = B_LETTER_Y + 5.0                 # baseline of the B title and of the D row-1 titles
LAB_X = F1.LAB_X                         # 37.5: left edge of the forest axes
B_W = 58.5                               # v12: 81.5
C_W, C_GAP = 26.5, 5.5                   # v12: 37.5, 6.5; LAB_X + 2 C_W + C_GAP = LAB_X + B_W
D_LETTER_X = 99.0                        # v12: 123.5
MAT = 32.0                               # v12: 38.0
MAT_X0 = 110.4                           # v12: 137.0 (right sub-column ends 1 mm inside the page)
SUB_GAP = 2.6
SUB_X0 = MAT_X0 + MAT + SUB_GAP          # right sub-column of D (ring box or binary matrix)
SUB_W = MAT
D_Y0_1 = TOP_Y + 6.6
D_LAB = 10.0
D_R_DY, D_CAP_DY, D_TITLE2_DY = 6.2, 10.8, 16.8
D_Y0_2 = D_Y0_1 + MAT + D_LAB + D_TITLE2_DY + 6.6
BOTTOM_Y = D_Y0_2 + MAT + D_LAB
H_MM = round(BOTTOM_Y + 3.0, 1)
DESC_DY = (4.6, 8.0)                     # descriptor baselines below a sub-column box
AX_TOP_DY = 2.0
GAP_BC = 11.6
C_LETTER_TO_TITLE = 5.0
C_TITLE_LINE = 3.4                       # second line of the C titles
KEY_DY = 13.6
_NU = len(ROWS) - 1 + 1.1
PITCH = (BOTTOM_Y - TOP_Y - 2 * AX_TOP_DY - GAP_BC - C_LETTER_TO_TITLE - C_TITLE_LINE - KEY_DY) / (2 * _NU)
# ring
RING_LIM = 1.03                          # half-width of the ring box in ring units (ring radius 1)
LW_CHORD, ALPHA_CHORD = 0.45, 0.6
DISC_R1_MM = 0.42                        # disc radius for one selected edge; area proportional to the count
BIN_MARK_MM = 0.95                       # side of an edge mark in the binary variant
BIN_GRID = "#D2D2D2"                     # network boundaries of the binary matrix (structure only)

assert SUB_X0 + SUB_W <= W_MM - 0.9 and LAB_X + B_W <= D_LETTER_X - 2.5
F1.H_MM = H_MM                           # used by the inherited fline(); in memory only


# ------------------------------------------------------------------ toolkit: chord helpers
def chord_module():
    """brainfig.chord of the sci-figures toolkit. The core_code vendored copy has no chord.py; then the module is
    loaded from the project copy (vendor/sci-figures) into the same brainfig package, after checking that every
    module it imports is byte-identical in the two copies."""
    import brainfig
    try:
        from brainfig import chord          # noqa: F401
        return chord, str(Path(chord.__file__))
    except ImportError:
        pass
    core = PKG_ROOT / "vendor" / "core" / "sci-figures" / "scripts"
    proj = PKG_ROOT / "vendor" / "sci-figures" / "scripts"
    path = proj / "brainfig" / "chord.py"
    for rel in ("brainfig/atlas.py", "brainfig/style.py", "scifig/style.py"):
        if (core / rel).read_bytes() != (proj / rel).read_bytes():
            raise RuntimeError(f"vendored toolkit copies differ in {rel}; cannot borrow chord.py from {proj}")
    spec = importlib.util.spec_from_file_location("brainfig.chord", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["brainfig.chord"] = mod
    spec.loader.exec_module(mod)
    brainfig.chord = mod
    return mod, str(path)


# ------------------------------------------------------------------ top-k edges and descriptors
def top_edges(Gm, k=TOP_K):
    """Upper-triangle edges ranked by |G| (sign ignored). Returns (i, j, w, |w|_k, |w|_k+1), 0-based parcel ids."""
    p = Gm.shape[0]
    I, J = np.triu_indices(p, 1)
    w = Gm[I, J]
    o = np.argsort(-np.abs(w), kind="stable")[:k]
    a = np.sort(np.abs(w))[::-1]
    assert a[k - 1] > a[k], "tie at the top-k cut"
    return I[o], J[o], w[o], float(a[k - 1]), float(a[k])


def edge_set_stats(i, j, net_code, hemi_code, p, n_nets):
    """Descriptors of one edge set (0-based parcel ids). Ranks of parcels by their number of selected edges
    (degree) break ties by parcel order."""
    k = len(i)
    deg = np.bincount(np.r_[i, j], minlength=p)
    order = np.argsort(-deg, kind="stable")
    in5 = np.zeros(p, bool); in5[order[:5]] = True
    in10 = np.zeros(p, bool); in10[order[:10]] = True
    ni, nj = net_code[i], net_code[j]
    pair = np.minimum(ni, nj) * n_nets + np.maximum(ni, nj)
    _, cnt = np.unique(pair, return_counts=True)
    pr = cnt / k
    endp = deg[deg > 0] / deg.sum()
    hi, hj = hemi_code[i], hemi_code[j]
    return dict(n_edges=k, n_regions=int((deg > 0).sum()), max_degree=int(deg.max()),
                n_hub_regions=int((deg >= HUB_DEGREE).sum()),
                share_edges_touching_top5_regions=float(np.mean(in5[i] | in5[j])),
                share_edges_touching_top10_regions=float(np.mean(in10[i] | in10[j])),
                share_edges_within_top10_regions=float(np.mean(in10[i] & in10[j])),
                effective_n_regions=float(np.exp(-(endp * np.log(endp)).sum())),
                n_networks_touched=int(len(np.unique(np.r_[ni, nj]))), n_network_pairs=int(len(cnt)),
                network_pair_entropy_bits=float(-(pr * np.log2(pr)).sum()),
                within_network_share=float(np.mean(ni == nj)), top_network_pair_share=float(cnt.max() / k),
                n_LH_LH=int(np.sum((hi == 0) & (hj == 0))), n_RH_RH=int(np.sum((hi == 1) & (hj == 1))),
                n_LH_RH=int(np.sum(hi != hj)))


RAND_QUANT = ["n_regions", "max_degree", "n_hub_regions", "share_edges_touching_top5_regions",
              "share_edges_touching_top10_regions", "share_edges_within_top10_regions", "effective_n_regions",
              "n_networks_touched", "n_network_pairs", "network_pair_entropy_bits", "within_network_share",
              "top_network_pair_share", "n_LH_LH", "n_RH_RH", "n_LH_RH"]


def random_reference(p, k, net_code, hemi_code, n_nets, n_draws=RAND_DRAWS, seed=RAND_SEED):
    """Descriptors of n_draws random sets of k distinct upper-triangle edges. Returns (summary, draws)."""
    I, J = np.triu_indices(p, 1)
    rng = np.random.default_rng(seed)
    out = {q: np.empty(n_draws) for q in RAND_QUANT}
    for d in range(n_draws):
        sel = rng.choice(len(I), k, replace=False)
        st = edge_set_stats(I[sel], J[sel], net_code, hemi_code, p, n_nets)
        for q in RAND_QUANT:
            out[q][d] = st[q]
    summ = {q: dict(median=float(np.median(v)), q025=float(np.quantile(v, 0.025)), q975=float(np.quantile(v, 0.975)))
            for q, v in out.items()}
    return summ, out


def topk_robustness(mats, net_code, hemi_code, n_nets, ks=(25, 50, 100, 200), n_draws=2000, seed=RAND_SEED):
    """Main descriptors for other cut-offs k (both models) with a random k-edge reference (n_draws sets per k)."""
    rows = []
    for k in ks:
        ref, _ = random_reference(next(iter(mats.values())).shape[0], k, net_code, hemi_code, n_nets, n_draws, seed)
        for tag, Gm in mats.items():
            i, j, _, _, _ = top_edges(Gm, k)
            st = edge_set_stats(i, j, net_code, hemi_code, Gm.shape[0], n_nets)
            for q in ("n_regions", "max_degree", "share_edges_touching_top10_regions", "within_network_share", "n_network_pairs"):
                rows.append(dict(k=k, model=tag, quantity=q, value=st[q], random_median=ref[q]["median"],
                                 random_q025=ref[q]["q025"], random_q975=ref[q]["q975"], random_draws=n_draws))
    return pd.DataFrame(rows)


def rank_share(Gm):
    """Share of ||G||_F^2 in the leading 1 and 2 eigen-components (diagonal kept, and set to 0)."""
    out = {}
    for tag, X in (("", Gm), ("_offdiag", Gm - np.diag(np.diag(Gm)))):
        e2 = np.sort(np.linalg.eigvalsh(X) ** 2)[::-1]
        out[f"top1_share{tag}"] = float(e2[0] / e2.sum())
        out[f"top2_share{tag}"] = float(e2[:2].sum() / e2.sum())
    return out


class Figure1V13(V12.Figure1V12):
    def __init__(self, cfg, variant="binary"):
        super().__init__(cfg)
        assert variant in ("ring", "binary"), variant
        self.variant = variant

    # -------------------------------------------------------------- A
    def panel_a(self, fig):
        self.letter(fig, LETTER_X, 1.5, "A")
        p, ne = int(self.nums["p"]), int(self.nums["n_edges"])
        assert ne == p * (p - 1) // 2, "figure1_numbers.json: n_edges != p(p-1)/2"
        rep = SC13.draw_panel_a(fig, F1.A_BOX, n_regions=p, n_edges=ne)
        self.report["A"] = rep
        return rep["content_bottom_mm"]

    # -------------------------------------------------------------- B / C (v12 bodies, v13 grid)
    def _forest_axes(self, fig, tab, key, x0, y_top, w, labels):
        h = _NU * PITCH
        ax = S.data_axes(fig, (x0, y_top, w, h))
        self.style_axis(ax)
        pts = []
        ys = self.forest(ax, tab, ROWS, 0.0, pts, key)
        ax.set_ylim(ys[-1] + 0.55, -0.55)
        ax.set_yticks(ys)
        ax.set_yticklabels(self.row_labels(tab, key) if labels else [], fontsize=FS)
        return ax, pts, h

    def panel_b(self, fig, P):
        self.letter(fig, LETTER_X, B_LETTER_Y, "B")
        key = "Leave-site-out"
        tab = P[key]
        n_all = int(self.nums["n_total"])
        assert (tab.n == n_all).all() and tab.level.eq("heldout_site_oof").all()
        n_sites = int(self.nums["blocks"][key]["n_sites"])
        title = f"Leave-one-site-out, {n_sites} sites ({SYM_N} = {n_all:,})"
        self.tx(fig, LAB_X + B_W / 2.0, TOP_Y, title, ha="center", fontsize=FS_TITLE, gid="B_title")
        self.printed.append(dict(kind="title", block=key, printed=title, n_sites=n_sites, n=n_all))
        y_top = TOP_Y + AX_TOP_DY
        ax, pts, h = self._forest_axes(fig, tab, key, LAB_X, y_top, B_W, True)
        ax.set_xlabel("Diagnosis AUC (ASD vs TD)", fontsize=FS)
        self.report["B"] = dict(points=pts, xlim=list(F1.XLIM), row_pitch_mm=PITCH, axis_box_mm=[LAB_X, y_top, B_W, h],
                                level="heldout_site_oof", source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return y_top + h

    def panel_c(self, fig, P, y_letter):
        self.letter(fig, LETTER_X, y_letter, "C")
        blocks = [(key, head, x0) for (key, head, _), x0 in zip(self.transfer, (LAB_X, LAB_X + C_W + C_GAP))]
        y_title = y_letter + C_LETTER_TO_TITLE
        y_top = y_title + C_TITLE_LINE + AX_TOP_DY
        pts, boxes, bottom = [], [], y_top
        for k, (key, head, x0) in enumerate(blocks):
            tab = P[key]
            assert tab.level.eq("transfer_whole_cohort_fit").all()
            n = int(tab.n.iloc[0])
            ax, p, h = self._forest_axes(fig, tab, key, x0, y_top, C_W, k == 0)
            pts += p
            boxes.append([x0, y_top, C_W, h])
            bottom = y_top + h
            g = self.gid_block[key]
            self.tx(fig, x0 + C_W / 2.0, y_title, head, ha="center", fontsize=FS_TITLE, gid=f"{g}_title")
            self.tx(fig, x0 + C_W / 2.0, y_title + C_TITLE_LINE, f"({SYM_N} = {n:,})", ha="center", fontsize=FS_TITLE,
                    gid=f"{g}_title_n")
            self.printed.append(dict(kind="title", block=key, printed=f"{head} | ({SYM_N} = {n:,})".encode("ascii", "replace").decode(),
                                     n=n))
        self.tx(fig, LAB_X + C_W + C_GAP / 2.0, bottom + 7.4, "Diagnosis AUC (ASD vs TD)", ha="center", fontsize=FS)
        self.report["C"] = dict(points=pts, xlim=list(F1.XLIM), level="transfer_whole_cohort_fit", row_pitch_mm=PITCH,
                                axis_boxes_mm=boxes, source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return bottom

    # -------------------------------------------------------------- D helpers
    def net_labels(self, fig, x0, y0, blocks, at, tag, p):
        """v9 network_labels for a MAT-mm matrix (the v9 helper reads the 38-mm constant)."""
        cell = MAT / float(p)
        bar_left = x0 - 0.45 - 1.6
        centres = [y0 + (b["start"] + b["stop"]) / 2.0 * cell for b in blocks]
        pos = self.spread(centres, F1.NET_GAP, y0 + 1.0, y0 + MAT - 1.0)
        x_lab = bar_left - 2.6
        out = []
        for b, c, q in zip(blocks, centres, pos):
            lab = at.label_of(b["network"], "abbrev")
            self.tx(fig, x_lab, q, lab, ha="right", va="center", fontsize=F1.FS_NET, gid=f"D_{tag}_netlabel_{b['hemisphere']}_{lab}")
            self.fline(fig, [x_lab + 0.35, bar_left - 1.0, bar_left - 0.15], [q, q, c], color=S.INK, lw=0.3,
                       solid_capstyle="butt", gid=f"D_{tag}_leader_{b['hemisphere']}_{lab}")
            out.append(dict(hemisphere=b["hemisphere"], network=b["network"], label=lab, label_y_mm=round(float(q), 3)))
        return out

    def top50(self, g, p, at, roi):
        net = roi.network.to_numpy(str)
        hemi = roi.hemisphere.to_numpy(str)
        nets = list(dict.fromkeys(at.network_order))
        net_code = np.array([nets.index(n) for n in net])
        hemi_code = (hemi == "RH").astype(int)
        out = {}
        for col, tag in (("G_PCFC_L2", "PCFC"), ("G_fullFC", "EdgewiseFC")):
            Gm = g[col].to_numpy().reshape(p, p)
            i, j, w, wk, wk1 = top_edges(Gm, TOP_K)
            st = edge_set_stats(i, j, net_code, hemi_code, p, len(nets))
            pairs = pd.Series([" - ".join(sorted((net[a], net[b]))) for a, b in zip(i, j)]).value_counts()
            deg = np.bincount(np.r_[i, j], minlength=p)
            st.update(top_network_pair=str(pairs.index[0]), network_pairs=dict(pairs.astype(int)),
                      n_positive=int((w > 0).sum()), n_negative=int((w < 0).sum()), abs_w_kth=wk, abs_w_next=wk1,
                      abs_w_max=float(np.abs(w).max()), degree_counts={int(d): int((deg == d).sum()) for d in np.unique(deg[deg > 0])},
                      **rank_share(Gm))
            out[tag] = dict(column=col, i=i, j=j, w=w, deg=deg, stats=st)
        self.robust = topk_robustness({t: g[d["column"]].to_numpy().reshape(p, p) for t, d in out.items()},
                                      net_code, hemi_code, len(nets))
        ref, draws = random_reference(p, TOP_K, net_code, hemi_code, len(nets))
        for tag in out:                      # share of random sets at or below / at or above the model's value
            st = out[tag]["stats"]
            st["random_frac_le"] = {q: float(np.mean(draws[q] <= st[q] + 1e-12)) for q in RAND_QUANT}
            st["random_frac_ge"] = {q: float(np.mean(draws[q] >= st[q] - 1e-12)) for q in RAND_QUANT}
        a = set(zip(out["PCFC"]["i"].tolist(), out["PCFC"]["j"].tolist()))
        b = set(zip(out["EdgewiseFC"]["i"].tolist(), out["EdgewiseFC"]["j"].tolist()))
        extra = dict(shared_edges=len(a & b), jaccard=len(a & b) / len(a | b))
        cons = self.cfg.tables_dir / "patterns" / "average_loading.csv"
        if cons.is_file():
            cl = pd.read_csv(cons)
            assert np.array_equal(cl.label.to_numpy(str), roi.roi.to_numpy(str)), "average_loading.csv parcel order"
            rk = {d: np.argsort(np.argsort(-np.abs(cl[f"v_{d}"].to_numpy()))) + 1 for d in ("max", "min")}
            for tag in out:
                deg = out[tag]["deg"]
                hubs = np.flatnonzero(deg >= HUB_DEGREE)
                touched = np.flatnonzero(deg > 0)
                out[tag]["stats"].update(
                    hub_abs_vmax_ranks=sorted(rk["max"][hubs].tolist()),
                    touched_abs_vmax_ranks=sorted(rk["max"][touched].tolist()),
                    touched_abs_vmin_ranks=sorted(rk["min"][touched].tolist()),
                    n_touched_in_top10_abs_vmax=int(np.sum(rk["max"][touched] <= 10)))
            extra["average_patterns"] = "tables/fig2/average_loading.csv (v_max, v_min)"
            # PCFC G-bar ~ lambda_1 u1 u1' + lambda_2 u2 u2': which term dominates each selected edge
            Gp = g["G_PCFC_L2"].to_numpy().reshape(p, p)
            lam, U = np.linalg.eigh(Gp)
            o2 = np.argsort(-np.abs(lam))[:2]
            d = out["PCFC"]
            comp = [lam[c] * U[d["i"], c] * U[d["j"], c] for c in o2]
            out["PCFC"]["stats"].update(
                eig_components=[dict(eigenvalue=float(lam[c]),
                                     abs_r_vmax=float(abs(np.corrcoef(U[:, c], cl.v_max)[0, 1])),
                                     abs_r_vmin=float(abs(np.corrcoef(U[:, c], cl.v_min)[0, 1]))) for c in o2],
                n_top_edges_dominated_by_component=[int(np.sum(np.abs(comp[0]) > np.abs(comp[1]))),
                                                    int(np.sum(np.abs(comp[1]) >= np.abs(comp[0])))])
        rows = []
        for tag, d in out.items():
            for r, (ii, jj, ww) in enumerate(zip(d["i"], d["j"], d["w"])):
                rows.append(dict(model=tag, rank=r + 1, node_i=int(ii) + 1, node_j=int(jj) + 1, roi_i=roi.roi[ii], roi_j=roi.roi[jj],
                                 network_i=net[ii], network_j=net[jj], hemi_i=hemi[ii], hemi_j=hemi[jj], G_bar=float(ww),
                                 abs_G_bar=float(abs(ww))))
        return out, ref, extra, pd.DataFrame(rows)

    def draw_ring(self, fig, chord, at, x0, y0, d, tag):
        ax = S.ax_mm(fig, x0, y0, SUB_W, SUB_W)
        ax.set_xlim(-RING_LIM, RING_LIM)
        ax.set_ylim(-RING_LIM, RING_LIM)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        S.frame_axes(ax, on=False)
        ax.patch.set_alpha(0.0)
        ax.set_gid(f"D_{tag}_top50_ring")
        layout = chord.ring_layout(at, "hemi-network")
        chord.draw_ring(ax, at, layout, labels=False, hemi_labels=False)
        col = EDGE_COL[tag]
        info = chord.draw_parcel_chords(ax, layout, dict(ij=np.column_stack([d["i"], d["j"]]), weight=d["w"]),
                                        edge_color=col, lw_range=(LW_CHORD, LW_CHORD), alpha_range=(ALPHA_CHORD, ALPHA_CHORD))
        unit = (SUB_W / 2.0) / RING_LIM                      # mm per ring unit
        r_node = chord.RING_R - chord.RING_W
        mids = np.deg2rad(layout["parcel"].mean(axis=1))
        deg = d["deg"]
        for q in np.argsort(-deg, kind="stable"):            # large discs first, small ones on top
            if deg[q] == 0:
                continue
            ax.add_patch(Circle((r_node * np.cos(mids[q]), r_node * np.sin(mids[q])), DISC_R1_MM * np.sqrt(deg[q]) / unit,
                                facecolor=col, edgecolor="white", lw=0.3, zorder=5, clip_on=False))
        cx = x0 + SUB_W / 2.0
        for hh, sgn in (("LH", -1.0), ("RH", 1.0)):
            self.tx(fig, cx + sgn * 5.5, y0 - 2.85, hh, ha="center", fontsize=FS, gid=f"D_{tag}_ring_{hh}")
        info.update(ring_radius_mm=round(unit, 3), disc_radius_mm_per_sqrt_edge=DISC_R1_MM, chord_lw_pt=LW_CHORD,
                    chord_alpha=ALPHA_CHORD, order="hemi-network (as the matrix rows): LH left half, RH right half, top to bottom")
        return info

    def draw_binary(self, fig, at, perm, blocks, x0, y0, d, tag, p):
        n_txt = len(fig.texts)
        im, ax = M.draw_parcel_matrix(fig, (x0, y0, SUB_W, SUB_W), np.zeros((p, p)), blocks, at, cmap_name="signed",
                                      lo=-1.0, hi=1.0, hemi_labels=True)
        for t in fig.texts[n_txt:]:
            t.set_fontsize(FS)
        im.set_gid(f"D_{tag}_top50_binary")
        for prev, b in zip(blocks, blocks[1:]):              # network boundaries (the white separators vanish on white)
            if prev["hemisphere"] == b["hemisphere"]:
                ax.axhline(b["start"] - 0.5, color=BIN_GRID, lw=0.3, zorder=4.5)
                ax.axvline(b["start"] - 0.5, color=BIN_GRID, lw=0.3, zorder=4.5)
        rank = np.empty(p, int)
        rank[perm] = np.arange(p)
        r, c = rank[d["i"]], rank[d["j"]]
        side_pt = BIN_MARK_MM / 25.4 * 72.0
        ax.scatter(np.r_[c, r], np.r_[r, c], marker="s", s=side_pt ** 2, c=EDGE_COL[tag], linewidths=0, zorder=6, clip_on=False)
        return dict(marks=int(2 * len(r)), mark_side_mm=BIN_MARK_MM, note="each edge marked in both triangles")

    def descriptors(self, fig, x_c, y_box_bottom, st, tag):
        col = EDGE_COL[tag]
        l1 = f"{st['n_regions']} regions"
        l2 = f"up to {st['max_degree']} edges each"
        self.tx(fig, x_c, y_box_bottom + DESC_DY[0], l1, ha="center", fontsize=FS, fontweight="bold", color=col,
                gid=f"D_{tag}_top50_regions")
        self.tx(fig, x_c, y_box_bottom + DESC_DY[1], l2, ha="center", fontsize=7.0, color=col, gid=f"D_{tag}_top50_maxdeg")
        for s_, v in ((l1, st["n_regions"]), (l2, st["max_degree"])):
            self.printed.append(dict(kind="top-50 descriptor", model=tag, value=v, printed=s_))

    def key_ring(self, fig, x_c, y0, values):
        self.tx(fig, x_c, y0, "Edges per region", ha="center", fontsize=7.0, gid="D_key_title")
        unit = 1.0
        ax = S.ax_mm(fig, x_c - 13.0, y0 + 1.6, 26.0, 5.6)
        ax.set_xlim(-13.0, 13.0); ax.set_ylim(5.6, 0.0)
        S.blank_axes(ax)
        xs = np.linspace(-7.5, 7.5, len(values))
        for xk, v in zip(xs, values):
            ax.add_patch(Circle((xk, 2.2), DISC_R1_MM * np.sqrt(v) / unit, facecolor="white", edgecolor=INK, lw=0.5,
                                clip_on=False))
            self.tx(fig, x_c + xk, y0 + 1.6 + 6.6, f"{v}", ha="center", fontsize=FS_TICK, gid=f"D_key_{v}")
        return dict(values=list(values), disc="area proportional to the number of selected edges at the parcel")

    def key_binary(self, fig, x_c, y0):
        ax = S.ax_mm(fig, x_c - 14.0, y0 - 2.4, 3.0, 3.0)
        ax.set_xlim(0, 3); ax.set_ylim(3, 0)
        S.blank_axes(ax)
        for k, col in enumerate((PCFC, INK)):
            ax.add_patch(Rectangle((0.2 + 1.4 * k, 1.0), BIN_MARK_MM, BIN_MARK_MM, facecolor=col, edgecolor="none", clip_on=False))
        self.tx(fig, x_c - 10.4, y0, "one top-50 edge", ha="left", fontsize=7.0, gid="D_key_binary_1")
        self.tx(fig, x_c - 10.4, y0 + 3.2, "(both triangles)", ha="left", fontsize=7.0, gid="D_key_binary_2")
        return dict(glyph="square", note="each selected edge appears at (i, j) and (j, i)")

    # -------------------------------------------------------------- D
    def panel_d(self, fig):
        self.letter(fig, D_LETTER_X, B_LETTER_Y, "D")
        sim = pd.read_csv(self.tdir / "mean_G_similarity.csv").set_index("quantity")
        r_val = float(sim.loc["edge_pearson_r_mean_G", "value"])
        n_edges = int(sim.loc["edge_pearson_r_mean_G", "n"])
        at = self.project_atlas()
        roi = pd.read_csv(self.cfg.roi_order_csv, encoding="utf-8-sig")
        g = self.table("mean_G_matrices.csv")
        p = int(round(np.sqrt(len(g))))
        assert p * p == len(g) and p == len(at.networks) and g.i.iloc[1] == 1 and g.j.iloc[1] == 2
        perm, blocks = A.order_indices(at, "hemi-network")
        top, ref, extra, edge_rows = self.top50(g, p, at, roi)
        chord, chord_src = chord_module() if self.variant == "ring" else (None, None)
        rep, sub = {}, {}
        x0 = MAT_X0
        for col, lab, tag, y0 in (("G_PCFC_L2", "PCFC", "PCFC", D_Y0_1), ("G_fullFC", "Edgewise FC", "EdgewiseFC", D_Y0_2)):
            Gm = g[col].to_numpy().reshape(p, p)
            off = Gm[np.triu_indices(p, 1)]
            lim = float(np.quantile(np.abs(off), 0.99))
            Gd = Gm.copy(); np.fill_diagonal(Gd, 0.0)
            n_txt = len(fig.texts)
            im, _ = M.draw_parcel_matrix(fig, (x0, y0, MAT, MAT), Gd[np.ix_(perm, perm)], blocks, at, cmap_name="signed",
                                         lo=-lim, hi=lim, hemi_labels=True)
            for t in fig.texts[n_txt:]:
                t.set_fontsize(FS)
            im.set_gid(f"D_{tag}_Gbar_matrix")
            self.tx(fig, x0 + MAT / 2.0, y0 - 6.6, f"{lab} {SYM_GBAR}", ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_title")
            labs = self.net_labels(fig, x0, y0, blocks, at, tag, p)
            tick = float(f"{lim:.2g}")
            cb = S.hcolorbar(fig, x0 + 3.0, y0 + MAT + 2.2, MAT - 6.0, 1.3, S.get_cmap("signed"), -lim, lim,
                             ticks=[-tick, 0, tick], ticklabels=[f"{-tick:.2g}".replace("-", "−"), "0", f"{tick:.2g}"])
            cb.ax.tick_params(labelsize=FS_TICK)
            cb.ax.set_gid(f"D_{tag}_colourbar")
            self.tx(fig, x0 + MAT / 2.0, y0 + MAT + D_LAB, "Edge weight (logit per unit FC)", ha="center", fontsize=FS,
                    gid=f"D_{tag}_colourbar_label")
            self.printed.append(dict(kind="colour-bar limit", matrix=col, value=lim, printed=f"{tick:.2g}"))
            rep[col] = dict(colour_limit=lim, printed_limit=tick, box_mm=[x0, y0, MAT, MAT], network_labels=labs,
                            title=f"{lab} G-bar")
            # right sub-column: the top-50 edges of the same matrix
            xc = SUB_X0 + SUB_W / 2.0
            assert TOP_K == 50, "TOP_TITLE names 50 edges"
            self.tx(fig, xc, y0 - 6.6, TOP_TITLE, ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_top50_title")
            d = top[tag]
            if self.variant == "ring":
                info = self.draw_ring(fig, chord, at, SUB_X0, y0, d, tag)
            else:
                info = self.draw_binary(fig, at, perm, blocks, SUB_X0, y0, d, tag, p)
            self.descriptors(fig, xc, y0 + SUB_W, d["stats"], tag)
            sub[tag] = dict(box_mm=[SUB_X0, y0, SUB_W, SUB_W], drawing=info)
        # key result between the matrices (as v12) and the key of the sub-column
        xm = x0 + MAT / 2.0
        y_lab1 = D_Y0_1 + MAT + D_LAB
        self.tx(fig, xm, y_lab1 + D_R_DY, f"{SYM_R_BOLD} = {r_val:.2f}", ha="center", va="center", fontsize=13.0,
                fontweight="bold", color=PCFC, gid="D_r_value")
        self.tx(fig, xm, y_lab1 + D_CAP_DY, f"edge-wise correlation of {SYM_GBAR}", ha="center", va="center", fontsize=FS,
                gid="D_r_caption")
        self.printed.append(dict(kind="key result", value=r_val, printed=f"r = {r_val:.2f}", n_edges=n_edges,
                                 source="tables/fig1/mean_G_similarity.csv edge_pearson_r_mean_G"))
        xc = SUB_X0 + SUB_W / 2.0
        if self.variant == "ring":
            vals = sorted({1, top["EdgewiseFC"]["stats"]["max_degree"], top["PCFC"]["stats"]["max_degree"]})
            key = self.key_ring(fig, xc, y_lab1 + 4.2, vals)
        else:
            key = self.key_binary(fig, xc, y_lab1 + 6.2)
        self.top = dict(models={t: d["stats"] for t, d in top.items()}, random_reference=ref, between_models=extra,
                        edge_rows=edge_rows)
        self.report["D"] = dict(matrices=rep, r_edge_pearson_mean_G=r_val, n_edges=n_edges, variant=self.variant,
                                top50=dict(rule=f"top {TOP_K} |G-bar_ij| over the {n_edges} upper-triangle edges, sign ignored",
                                           sub_columns=sub, key=key, chord_module=chord_src,
                                           descriptors={t: d["stats"] for t, d in top.items()}, random_reference=dict(
                                               n_draws=RAND_DRAWS, seed=RAND_SEED, k=TOP_K, quantiles=ref),
                                           between_models=extra))
        return D_Y0_2 + MAT + D_LAB

    # -------------------------------------------------------------- audit
    @staticmethod
    def _ext(fig, artist):
        r = fig.canvas.get_renderer()
        bb = artist.get_window_extent(r)
        fw, fh = fig.bbox.width, fig.bbox.height
        return dict(x0=round(bb.x0 / fw * W_MM, 2), x1=round(bb.x1 / fw * W_MM, 2),
                    top=round(H_MM - bb.y1 / fh * H_MM, 2), bottom=round(H_MM - bb.y0 / fh * H_MM, 2))

    def alignment(self, fig):
        fig.canvas.draw()
        by_gid = {t.get_gid(): t for t in fig.texts if t.get_gid()}
        keys = ("letter_A", "letter_B", "letter_C", "letter_D", "B_title", "D_PCFC_title", "D_PCFC_top50_title",
                "key_chance", "D_EdgewiseFC_colourbar_label", "D_EdgewiseFC_top50_maxdeg")
        e = {k: self._ext(fig, by_gid[k]) for k in keys}
        axes = [a for a in fig.axes if a.get_yticks().size == len(ROWS)]
        right = max(self._ext(fig, t)["x1"] for t in fig.texts if t.get_text().strip())
        return dict(letters_x=[e[k]["x0"] for k in ("letter_A", "letter_B", "letter_C")],
                    letters_top={k[-1]: e[k]["top"] for k in ("letter_A", "letter_B", "letter_C", "letter_D")},
                    forest_axes_left_mm=sorted({round(a.get_position().x0 * W_MM, 3) for a in axes}),
                    forest_axes_right_mm=sorted({round(a.get_position().x1 * W_MM, 3) for a in axes}),
                    top_B_title_baseline_mm=TOP_Y, top_D_title_baseline_mm=D_Y0_1 - 6.6,
                    top_B_title_ink_mm=e["B_title"]["top"], top_D_title_ink_mm=e["D_PCFC_title"]["top"],
                    top_D_top50_title_ink_mm=e["D_PCFC_top50_title"]["top"],
                    bottom_C_key_baseline_mm=BOTTOM_Y, bottom_D_label_baseline_mm=D_Y0_2 + MAT + D_LAB,
                    bottom_C_key_ink_mm=e["key_chance"]["bottom"], bottom_D_label_ink_mm=e["D_EdgewiseFC_colourbar_label"]["bottom"],
                    bottom_D_top50_descriptor_ink_mm=e["D_EdgewiseFC_top50_maxdeg"]["bottom"],
                    rightmost_text_mm=right, row_pitch_mm=round(PITCH, 3))

    # -------------------------------------------------------------- page
    def draw(self, out_stem="Figure1_v13"):
        assert len(self.transfer) == 2
        assert H_MM <= MAX_H_MM
        fonts_ok = check_fonts()
        _mathtext.SHRINK_FACTOR = 0.92
        F1.H_MM = H_MM
        fig = S.new_figure(W_MM, H_MM)
        mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                             "mathtext.bf": "Arial:bold", "mathtext.bfit": "Arial:bold:italic", "mathtext.sf": "Arial",
                             "mathtext.default": "regular"})
        xh = SC13.arial_math_metrics()
        P = self.primary()
        a_bottom = self.panel_a(fig)
        assert a_bottom < B_LETTER_Y - 1.0, f"panel A content ({a_bottom:.1f} mm) runs into panel B"
        b_bottom = self.panel_b(fig, P)
        c_bottom = self.panel_c(fig, P, b_bottom + GAP_BC)
        d_bottom = self.panel_d(fig)
        yk = c_bottom + KEY_DY
        assert abs(yk - d_bottom) < 1e-6, (yk, d_bottom)
        x1 = LAB_X + 5.0
        dy = -0.95      # line at the visual middle of the 7.5 pt text whose baseline is yk
        self.fline(fig, [x1, x1 + 4.0], [yk + dy, yk + dy], color=INK, lw=0.5)
        self.tx(fig, x1 + 5.0, yk, "chance (0.5)", gid="key_chance")
        x2 = x1 + 26.0
        self.fline(fig, [x2, x2 + 4.0], [yk + dy, yk + dy], color=INK, lw=0.6, ls=(0, (3, 2)))
        self.tx(fig, x2 + 5.0, yk, "covariates only", gid="key_covariates_only")
        layout = S.layout_check(fig)
        align = self.alignment(fig)
        out = self.cfg.figures_dir / out_stem
        paths = S.save(fig, out, ("png", "pdf", "svg"), dpi=600)
        svg = [q for q in paths if q.endswith(".svg")][0]
        sizes = svg_font_sizes(svg)
        below = [s for s in sizes if s < PT_MIN - 1e-9]
        pnas = dict(page_mm=[W_MM, H_MM], ok=bool(layout.get("ok") and not below and H_MM <= MAX_H_MM),
                    svg_font_sizes_pt=sizes, svg_sizes_below_min=below, content_bottom_mm=round(d_bottom + 1.0, 2),
                    arial_available=fonts_ok, arial_xheight_ratio=xh)
        # tables next to the figure
        fdir = self.cfg.figures_dir
        e_rows = self.top["edge_rows"]
        e_rows.to_csv(fdir / f"{out_stem}_top50_edges.csv", index=False)
        st, ref = self.top["models"], self.top["random_reference"]
        drow = []
        for q in RAND_QUANT + ["top1_share", "top2_share", "top2_share_offdiag", "n_positive", "n_negative", "abs_w_kth",
                               "abs_w_next", "abs_w_max", "top_network_pair"]:
            r = ref.get(q, {})
            le = {t: st[t]["random_frac_le"].get(q) for t in st}
            ge = {t: st[t]["random_frac_ge"].get(q) for t in st}
            drow.append(dict(quantity=q, PCFC=st["PCFC"].get(q), EdgewiseFC=st["EdgewiseFC"].get(q),
                             random_median=r.get("median"), random_q025=r.get("q025"), random_q975=r.get("q975"),
                             random_frac_le_PCFC=le["PCFC"], random_frac_le_EdgewiseFC=le["EdgewiseFC"],
                             random_frac_ge_PCFC=ge["PCFC"], random_frac_ge_EdgewiseFC=ge["EdgewiseFC"]))
        for q in ("hub_abs_vmax_ranks", "touched_abs_vmax_ranks", "touched_abs_vmin_ranks", "n_touched_in_top10_abs_vmax",
                  "eig_components", "n_top_edges_dominated_by_component"):
            if q in st["PCFC"]:
                drow.append(dict(quantity=q, PCFC=json.dumps(st["PCFC"][q]), EdgewiseFC=json.dumps(st["EdgewiseFC"].get(q))))
        drow.append(dict(quantity="shared_top50_edges_between_models", PCFC=self.top["between_models"]["shared_edges"],
                         EdgewiseFC=self.top["between_models"]["shared_edges"]))
        pd.DataFrame(drow).to_csv(fdir / f"{out_stem}_top50_descriptors.csv", index=False)
        self.robust.to_csv(fdir / f"{out_stem}_topk_robustness.csv", index=False)
        self.report.update(layout_check=layout, pnas_check=pnas, alignment=align, outputs=paths, printed_values=self.printed,
                           version=VERSION, variant=self.variant,
                           geometry_mm=dict(B_W=B_W, C_W=C_W, C_GAP=C_GAP, MAT=MAT, MAT_X0=MAT_X0, SUB_X0=SUB_X0, SUB_W=SUB_W,
                                            D_LETTER_X=D_LETTER_X, row_pitch=PITCH, page=[W_MM, H_MM]),
                           tables=[str(fdir / f"{out_stem}_top50_edges.csv"), str(fdir / f"{out_stem}_top50_descriptors.csv"),
                                   str(fdir / f"{out_stem}_topk_robustness.csv")])
        log = self.cfg.logs_dir / f"{out_stem.lower()}_build_log.json"
        rep = dict(self.report)
        log.write_text(json.dumps(S.portable(rep), indent=2, default=S._json_default), encoding="utf-8")
        rows = [dict(panel=key, block=d["block"], model=d["model"], AUC=d["AUC"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                     n_features=d["n_features"])
                for key in ("B", "C") for d in self.report[key]["points"] if "ci_low" in d]
        rows.append(dict(panel="D", block="mean_G_similarity", model="edge_pearson_r_mean_G",
                         AUC=self.report["D"]["r_edge_pearson_mean_G"], n_features=self.report["D"]["n_edges"]))
        for tag in ("PCFC", "EdgewiseFC"):
            for q in ("n_regions", "max_degree"):
                rows.append(dict(panel="D", block=f"top{TOP_K}_edges", model=f"{tag}_{q}", AUC=st[tag][q], n_features=TOP_K))
        pd.DataFrame(rows).to_csv(fdir / f"{out_stem}_data.csv", index=False)
        return layout, paths, log, pnas, align
