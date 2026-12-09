"""Figure 1 (v9, 2026-11-09): diagnostic classification with pattern-constrained functional connectivity (PCFC).

v9 layout (PNAS, 178 mm wide, final-size text >= 6 pt; constants in pnas_style.py):
  A  NEW schematic of PCFC (figure1_schematic.py; simulated toy signals, no data; the only printed numbers are the
     region and edge counts p, n_edges from figure1_numbers.json)
  B  auc_three_blocks.csv (Leave-site-out, primary rows)            diagnosis AUC, leave-one-site-out   (v8 panel a)
  C  auc_three_blocks.csv (transfer, whole-release fits)            release A -> B and B -> A          (v8 panel b)
  D  mean_G_matrices.csv, roi_order_csv                             fold-mean edge-weight matrices G-bar (v8 panel c)
B-D read only the aggregate s4 tables (tables_dir/fig1/) and the ROI order csv; no model quantity is computed here.
Content and numbers of B-D are those of v8 (fig1_information_audit p5 port); v9 changes: 178 mm page, panel A, upper-
case 9 pt bold letters, PNAS text sizes (6.5 tick / 7.5 body / 8 titles), larger markers, glossary labels
("PCFC (2)", "PCFC G-bar"). Every printed number is recorded in the build log (printed_values) and the SVG font sizes
are checked (none below pnas_style.PT_MIN). The v8 module is kept at <authors archive>
Uses only the vendored toolkit (pcfc.plotting.common). ASCII console only.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mpl_fig1_")     # as p5: fresh matplotlib config / font cache
os.environ["SCIFIG_STYLE"] = "house"
os.environ["SCIFIG_OCCASION"] = "nature"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .common import S, atlas as A, matrix as M, check_fonts  # noqa: E402
from .pnas_style import PAGE_W_MM, MAX_H_MM, PT_MIN, PT_TICK, PT_BODY, PT_TITLE, PT_LETTER, LW_DATA_MIN  # noqa: E402
from . import figure1_schematic as SC  # noqa: E402
import palette as _palette  # noqa: E402  (vendor/palette.py, put on sys.path by .common)

PCFC = _palette.METHOD_COLORS["PCFC_L2 (ROI116)"]     # #BD4DA3
FULL = "#000000"
INK = S.INK
FS_TICK, FS, FS_TITLE = PT_TICK, PT_BODY, PT_TITLE     # 6.5 / 7.5 / 8 pt
FS_NET = PT_TICK                                       # network abbreviations along the matrices (dense labels)
W_MM, H_MM = PAGE_W_MM, 169.0
XLIM = (0.45, 0.84)
XT = [0.5, 0.6, 0.7, 0.8]

# panel A (schematic): full width, top
A_BOX = (0.0, 0.0, W_MM, 42.0)
# left column (B, C)
LAB_X = 37.5                     # left edge of the forest axes; row labels (<= 33 mm at 7.5 pt) to its left
B_W = 81.5
C_W, C_GAP = 37.5, 6.5
PITCH_B, PITCH_C = 5.6, 5.4
B_LETTER_Y = 44.0
# right column (D)
D_LETTER_X = 123.5
MAT = 38.0
MAT_X0 = 137.0
MAT_Y0 = (56.5, 119.0)
NET_GAP = 2.5                    # minimum spacing (mm) of the 6.5 pt network labels

LABEL = {"meanFC": "Mean FC", "ROI_meanFC": "ROI mean FC",
         "ROI_variance": "Relative ROI variance", "fullFC": "Full FC", "PCFC_L2": "PCFC",
         "vmax_only": r"$v_{\mathrm{max}}$ only", "vmin_only": r"$v_{\mathrm{min}}$ only"}
ROWS = ["meanFC", "ROI_meanFC", "ROI_variance", "fullFC", "PCFC_L2", "vmax_only", "vmin_only"]
STYLE = {m: ("o", INK, False, 4.6) for m in ROWS}           # (marker, colour, filled, size pt); v8: 3.0-3.6 pt
STYLE.update(fullFC=("D", FULL, True, 4.8), PCFC_L2=("o", PCFC, True, 5.6),
             vmax_only=("^", PCFC, True, 5.4), vmin_only=("^", PCFC, False, 5.4))
LW_CI = 1.0
MEW = 0.8


def disp(lab):
    return str(lab).replace("_", " ")


def short_tags(a, b):
    """Release tags for gids: strip the common prefix up to the last separator ('ABIDE_I', 'ABIDE_II' -> 'I', 'II')."""
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    cut = max(a.rfind("_", 0, k), a.rfind(" ", 0, k)) + 1
    ta, tb = a[cut:], b[cut:]
    clean = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s) or "X"  # noqa: E731
    return clean(ta), clean(tb)


def svg_font_sizes(path) -> list[float]:
    """Every font size (pt; matplotlib writes 1 px = 1 pt) used by text in an SVG written with svg.fonttype 'none',
    including mathtext sub- and superscripts."""
    txt = Path(path).read_text(encoding="utf-8")
    return sorted({float(s) for s in re.findall(r"font-size:\s*([0-9.]+)px", txt)})


class Figure1:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tdir = cfg.tables_dir / "discrimination"
        self.nums = json.loads((self.tdir / "figure1_numbers.json").read_text(encoding="utf-8"))
        self.report = {}
        self.printed = []                    # every printed number (value text, titles, colour-bar ticks, counts)
        labs = self.nums.get("release_labels")
        self.transfer = []
        if labs:
            a, b = labs
            ta, tb = short_tags(a, b)
            self.transfer = [(f"Transfer {disp(a)} -> {disp(b)}", f"{disp(a)} → {disp(b)}", f"C_{ta}_to_{tb}"),
                             (f"Transfer {disp(b)} -> {disp(a)}", f"{disp(b)} → {disp(a)}", f"C_{tb}_to_{ta}")]
        self.gid_block = {"Leave-site-out": "B_LSO", **{k: g for k, _, g in self.transfer}}

    # -------------------------------------------------------------- helpers
    def table(self, name):
        return pd.read_csv(self.tdir / name)

    @staticmethod
    def tx(fig, x, y, s, **kw):
        kw.setdefault("fontsize", FS)
        kw.setdefault("color", INK)
        return S.text_mm(fig, x, y, s, **kw)

    @staticmethod
    def letter(fig, x, y, s):
        """PNAS panel letter: bold, upper case, PT_LETTER, top at y."""
        return S.text_mm(fig, x, y, s.upper(), fontsize=PT_LETTER, fontweight="bold", va="top", color=INK,
                         gid=f"letter_{s.upper()}")

    @staticmethod
    def feat(n):
        return f"{n:,}"

    @staticmethod
    def fline(fig, xs, ys, **kw):
        fig.lines.append(Line2D([x / W_MM for x in xs], [1 - y / H_MM for y in ys], transform=fig.transFigure, **kw))

    def forest(self, ax, tab, rows, y0, fig_report, block):
        g = self.gid_block[block]
        ys = [y0 + k for k in range(len(rows))]
        lo_y, hi_y = ys[0] - 0.5, ys[-1] + 0.5
        ax.vlines(0.5, lo_y, hi_y, color=INK, lw=0.5, zorder=1).set_gid(f"{g}_chance")
        cov = float(tab.loc["covariates", "AUC"])
        ax.vlines(cov, lo_y, hi_y, color=INK, lw=0.6, linestyles=(0, (3, 2)), zorder=1).set_gid(f"{g}_covariates_only")
        for m, y in zip(rows, ys):
            r = tab.loc[m]
            mk, col, filled, size = STYLE[m]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=LW_CI, zorder=2, solid_capstyle="butt",
                    gid=f"{g}_{m}_ci")
            ax.plot(r.AUC, y, marker=mk, markersize=size, markerfacecolor=col if filled else "white", markeredgecolor=col,
                    markeredgewidth=MEW, linestyle="none", zorder=3, gid=f"{g}_{m}_auc")
            ax.text(r.ci_high + 0.007, y, f"{r.AUC:.3f}", ha="left", va="center", fontsize=FS, color=INK,
                    gid=f"{g}_{m}_value")
            fig_report.append(dict(block=block, model=m, n_features=int(r.n_brain_features), AUC=float(r.AUC),
                                   ci_low=float(r.ci_low), ci_high=float(r.ci_high), printed=f"{r.AUC:.3f}"))
            self.printed.append(dict(kind="AUC value text", block=block, model=m, value=float(r.AUC), printed=f"{r.AUC:.3f}",
                                     gid=f"{g}_{m}_value"))
        fig_report.append(dict(block=block, model="covariates", AUC=cov))
        return ys

    @staticmethod
    def style_axis(ax):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(*XLIM)
        ax.set_xticks(XT); ax.set_xticklabels([f"{t:.1f}" for t in XT])
        ax.tick_params(axis="x", labelsize=FS_TICK)
        ax.tick_params(axis="y", length=0, pad=2.0)

    def primary(self):
        t = self.table("auc_three_blocks.csv")
        t = t[t.primary_in_figure & t.score.eq("covariate_plus")]
        return {b: g.set_index("model") for b, g in t.groupby("block")}

    def row_labels(self, tab, block):
        out = []
        for m in ROWS:
            nf = int(tab.loc[m, "n_brain_features"])
            out.append(f"{LABEL[m]} ({self.feat(nf)})")
            self.printed.append(dict(kind="row label feature count", block=block, model=m, value=nf, printed=self.feat(nf)))
        return out

    # -------------------------------------------------------------- A: schematic
    def panel_a(self, fig):
        self.letter(fig, 1.5, 1.5, "A")
        p, ne = int(self.nums["p"]), int(self.nums["n_edges"])
        assert ne == p * (p - 1) // 2, "figure1_numbers.json: n_edges != p(p-1)/2"
        rep = SC.draw_panel_a(fig, A_BOX, n_regions=p, n_edges=ne)
        self.printed.append(dict(kind="schematic count", what="regional weights (p)", value=p, printed=f"{p:,}",
                                 source="tables/fig1/figure1_numbers.json p"))
        self.printed.append(dict(kind="schematic count", what="edges (p(p-1)/2)", value=ne, printed=f"{ne:,}",
                                 source="tables/fig1/figure1_numbers.json n_edges"))
        self.report["A"] = rep
        return rep["content_bottom_mm"]

    # -------------------------------------------------------------- B: leave-site-out
    def panel_b(self, fig, P):
        self.letter(fig, 1.5, B_LETTER_Y, "B")
        key = "Leave-site-out"
        tab = P[key]
        n_all = int(self.nums["n_total"])
        assert (tab.n == n_all).all() and tab.level.eq("heldout_site_oof").all()
        n_sites = int(self.nums["blocks"][key]["n_sites"])
        y_top = B_LETTER_Y + 7.0
        title = f"Leave-one-site-out, {n_sites} sites (n = {n_all:,})"
        self.tx(fig, LAB_X + B_W / 2.0, y_top - 2.0, title, ha="center", fontsize=FS_TITLE, gid="B_title")
        self.printed.append(dict(kind="title", block=key, printed=title, n_sites=n_sites, n=n_all))
        h = (len(ROWS) - 1 + 1.1) * PITCH_B
        ax = S.data_axes(fig, (LAB_X, y_top, B_W, h))
        self.style_axis(ax)
        pts = []
        ys = self.forest(ax, tab, ROWS, 0.0, pts, key)
        ax.set_ylim(ys[-1] + 0.55, -0.55)
        ax.set_yticks(ys); ax.set_yticklabels(self.row_labels(tab, key), fontsize=FS)
        ax.set_xlabel("Diagnosis AUC (ASD vs TD)", fontsize=FS)
        self.report["B"] = dict(points=pts, xlim=list(XLIM), row_pitch_mm=PITCH_B, axis_box_mm=[LAB_X, y_top, B_W, h],
                                level="heldout_site_oof", v8_panel="a",
                                source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return y_top + h

    # -------------------------------------------------------------- C: cross-release transfer (whole-release fits)
    def panel_c(self, fig, P, y_letter):
        self.letter(fig, 1.5, y_letter, "C")
        blocks = [(key, head, x0) for (key, head, _), x0 in zip(self.transfer, (LAB_X, LAB_X + C_W + C_GAP))]
        h = (len(ROWS) - 1 + 1.1) * PITCH_C
        y_top = y_letter + 7.0
        bottom = y_top + h
        pts = []
        for k, (key, head, x0) in enumerate(blocks):
            tab = P[key]
            assert tab.level.eq("transfer_whole_cohort_fit").all()
            n = int(tab.n.iloc[0])
            ax = S.data_axes(fig, (x0, y_top, C_W, h))
            self.style_axis(ax)
            ys = self.forest(ax, tab, ROWS, 0.0, pts, key)
            ax.set_ylim(ys[-1] + 0.55, -0.55)
            ax.set_yticks(ys)
            if k == 0:
                ax.set_yticklabels(self.row_labels(tab, key), fontsize=FS)
            else:
                ax.set_yticklabels([])
            title = f"{head} (n = {n:,})"
            self.tx(fig, x0 + C_W / 2.0, y_top - 2.0, title, ha="center", fontsize=FS_TITLE,
                    gid=f"{self.gid_block[key]}_title")
            self.printed.append(dict(kind="title", block=key, printed=title.encode("ascii", "replace").decode(), n=n))
        self.tx(fig, LAB_X + C_W + C_GAP / 2.0, bottom + 7.4, "Diagnosis AUC (ASD vs TD)", ha="center", fontsize=FS)
        self.report["C"] = dict(points=pts, xlim=list(XLIM), level="transfer_whole_cohort_fit", row_pitch_mm=PITCH_C,
                                v8_panel="b", source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return bottom

    # -------------------------------------------------------------- D: fold-mean edge-weight matrices, stacked
    def project_atlas(self):
        at = A.load_atlas("schaefer100_7net")
        roi = pd.read_csv(self.cfg.roi_order_csv, encoding="utf-8-sig")
        assert np.array_equal(roi.network.to_numpy(str), at.networks) and np.array_equal(roi.hemisphere.to_numpy(str), at.hemispheres), \
            "roi_order_csv network / hemisphere columns differ from the Schaefer-100 7-network atlas used by panel D"
        return at

    @staticmethod
    def spread(targets, gap, lo, hi):
        t = np.asarray(targets, float)
        z = t - gap * np.arange(len(t))
        blocks = []
        for v in z:
            blocks.append([v, 1])
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                v2, c2 = blocks.pop(); v1, c1 = blocks.pop()
                blocks.append([(v1 * c1 + v2 * c2) / (c1 + c2), c1 + c2])
        q = np.concatenate([[v] * c for v, c in blocks])
        p = q + gap * np.arange(len(t))
        p += max(0.0, lo - p[0]) - max(0.0, p[-1] - hi)
        return p

    def network_labels(self, fig, x0, y0, blocks, at, tag, p):
        cell = MAT / float(p)
        bar_left = x0 - 0.45 - 1.6
        centres = [y0 + (b["start"] + b["stop"]) / 2.0 * cell for b in blocks]
        pos = self.spread(centres, NET_GAP, y0 + 1.0, y0 + MAT - 1.0)
        x_lab = bar_left - 2.6
        out = []
        for b, c, q in zip(blocks, centres, pos):
            lab = at.label_of(b["network"], "abbrev")
            self.tx(fig, x_lab, q, lab, ha="right", va="center", fontsize=FS_NET,
                    gid=f"D_{tag}_netlabel_{b['hemisphere']}_{lab}")
            self.fline(fig, [x_lab + 0.35, bar_left - 1.0, bar_left - 0.15], [q, q, c], color=S.INK, lw=0.3,
                       solid_capstyle="butt", gid=f"D_{tag}_leader_{b['hemisphere']}_{lab}")
            out.append(dict(hemisphere=b["hemisphere"], network=b["network"], label=lab, block_centre_mm=round(c, 3),
                            label_y_mm=round(float(q), 3)))
        return out

    def panel_d(self, fig):
        self.letter(fig, D_LETTER_X, B_LETTER_Y, "D")
        at = self.project_atlas()
        g = self.table("mean_G_matrices.csv")
        p = int(round(np.sqrt(len(g))))
        assert p * p == len(g) and p == len(at.networks) and g.i.iloc[1] == 1 and g.j.iloc[1] == 2
        perm, blocks = A.order_indices(at, "hemi-network")
        rep = {}
        for k, (col, lab, tag) in enumerate((("G_PCFC_L2", "PCFC", "PCFC"), ("G_fullFC", "Full FC", "FullFC"))):
            y0 = MAT_Y0[k]
            x0 = MAT_X0
            Gm = g[col].to_numpy().reshape(p, p)
            off = Gm[np.triu_indices(p, 1)]
            lim = float(np.quantile(np.abs(off), 0.99))
            Gd = Gm.copy(); np.fill_diagonal(Gd, 0.0)
            n_txt = len(fig.texts)
            im, _ = M.draw_parcel_matrix(fig, (x0, y0, MAT, MAT), Gd[np.ix_(perm, perm)], blocks, at, cmap_name="signed",
                                         lo=-lim, hi=lim, hemi_labels=True)
            for t in fig.texts[n_txt:]:                          # LH / RH written by the toolkit at its body size
                t.set_fontsize(FS)
            im.set_gid(f"D_{tag}_Gbar_matrix")
            self.tx(fig, x0 + MAT / 2.0, y0 - 6.6, lab + r" $\bar{G}$", ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_title")
            labs = self.network_labels(fig, x0, y0, blocks, at, tag, p)
            tick = float(f"{lim:.2g}")
            cb = S.hcolorbar(fig, x0 + 3.0, y0 + MAT + 2.2, MAT - 6.0, 1.3, S.get_cmap("signed"), -lim, lim,
                             ticks=[-tick, 0, tick], ticklabels=[f"{-tick:.2g}".replace("-", "−"), "0", f"{tick:.2g}"])
            cb.ax.tick_params(labelsize=FS_TICK)
            cb.ax.set_gid(f"D_{tag}_colourbar")
            self.tx(fig, x0 + MAT / 2.0, y0 + MAT + 10.0, "Edge weight (logit per unit FC)", ha="center", fontsize=FS,
                    gid=f"D_{tag}_colourbar_label")
            self.printed.append(dict(kind="colour-bar limit", matrix=col, value=lim, printed=f"{tick:.2g}"))
            rep[col] = dict(colour_limit=lim, printed_limit=tick, rule="symmetric, 99th percentile of |off-diagonal|; larger values saturate",
                            n_saturated=int((np.abs(off) > lim).sum()), max_abs=float(np.abs(off).max()),
                            box_mm=[x0, y0, MAT, MAT], network_labels=labs, title=lab + " G-bar")
        self.report["D"] = dict(matrices=rep, order="LH then RH; Yeo7 canonical within hemisphere", v8_panel="c",
                                diagonal="hidden (white): diag(FC) = 1 carries no participant information",
                                network_key=f"text abbreviations along the left edge ({FS_NET} pt) with leader lines to the colour bars; no swatch key",
                                source="tables/fig1/mean_G_matrices.csv, roi_order_csv")
        return MAT_Y0[1] + MAT + 10.0

    # -------------------------------------------------------------- page
    def draw(self, out_stem="Figure1"):
        assert len(self.transfer) == 2, "panel C needs two release labels (figure1_numbers.json release_labels)"
        assert W_MM == PAGE_W_MM and H_MM <= MAX_H_MM, "Figure 1 page exceeds the PNAS size"
        fonts_ok = check_fonts()
        _mathtext.SHRINK_FACTOR = 0.92
        fig = S.new_figure(W_MM, H_MM)
        mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                             "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
        xh_ratio = SC.arial_math_metrics()
        P = self.primary()
        missing = [b for b in ["Leave-site-out"] + [k for k, _, _ in self.transfer] if b not in P]
        assert not missing, f"auc_three_blocks.csv lacks blocks {missing}"
        a_bottom = self.panel_a(fig)
        assert a_bottom < B_LETTER_Y - 1.0, f"panel A content ({a_bottom:.1f} mm) runs into panel B"
        b_bottom = self.panel_b(fig, P)
        c_top = b_bottom + 11.6
        c_bottom = self.panel_c(fig, P, c_top)
        d_bottom = self.panel_d(fig)
        yk = c_bottom + 12.8
        x1 = LAB_X + 8.0
        self.fline(fig, [x1, x1 + 4.0], [yk, yk], color=INK, lw=0.5)
        self.tx(fig, x1 + 5.0, yk, "chance (0.5)", va="center", gid="key_chance")
        x2 = x1 + 28.0
        self.fline(fig, [x2, x2 + 4.0], [yk, yk], color=INK, lw=0.6, ls=(0, (3, 2)))
        self.tx(fig, x2 + 5.0, yk, "covariates only", va="center", gid="key_covariates_only")
        layout = S.layout_check(fig)
        out = self.cfg.figures_dir / out_stem
        paths = S.save(fig, out, ("png", "pdf", "svg"), dpi=600)
        svg = [p for p in paths if p.endswith(".svg")][0]
        sizes = svg_font_sizes(svg)
        below = [s for s in sizes if s < PT_MIN - 1e-9]
        bottoms = dict(A=a_bottom, B=b_bottom, C_key=yk, D_caption=d_bottom)
        pnas = dict(page_mm=[W_MM, H_MM], width_ok=W_MM == PAGE_W_MM, height_ok=H_MM <= MAX_H_MM,
                    content_bottom_mm=round(max(yk + 1.5, d_bottom + 1.0), 2), pt_min=PT_MIN,
                    svg_font_sizes_pt=sizes, svg_min_font_pt=min(sizes) if sizes else None, svg_sizes_below_min=below,
                    matplotlib_min_font_pt=layout.get("min_font_pt"),
                    sizes_used=dict(tick=FS_TICK, body=FS, title=FS_TITLE, letter=PT_LETTER, network_labels=FS_NET,
                                    schematic_math_labels=SC.FS_LAB),
                    data_line_min_pt=min(LW_CI, LW_DATA_MIN), markers_pt={m: STYLE[m][3] for m in ROWS},
                    mathtext=dict(shrink_factor=0.92, arial_xheight_ratio=xh_ratio,
                                  note="Arial x-height correction for mathtext script placement (figure1_schematic.arial_math_metrics)"))
        pnas["ok"] = bool(layout.get("ok") and pnas["width_ok"] and pnas["height_ok"] and not below)
        self.report.update(layout_check=layout, pnas_check=pnas, canvas_mm=[W_MM, H_MM], panel_bottoms_mm=bottoms,
                           colours=dict(PCFC=PCFC, Full_FC=FULL, baselines="open black circles",
                                        single_patterns="magenta triangles, filled v_max / open v_min", palette="vendor/palette.py"),
                           outputs=paths, printed_values=self.printed, arial_available=fonts_ok, style=S.STYLE_NAME,
                           version="v9 (2026-11-09)")
        log = self.cfg.logs_dir / "figure1_build_log.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(S.portable(self.report), indent=2, default=S._json_default), encoding="utf-8")
        return layout, paths, log, (yk, d_bottom), pnas


# ------------------------------------------------------------------ legend (v9)
LEGEND = """# Figure 1 legend (v9)

**Fig. 1. Diagnostic classification with pattern-constrained functional connectivity (PCFC).** (A) Schematic (simulated signals). For participant p, regional weights v_i define the weighted collective signal y_p(t) = Σ_i v_i x_i(t); PCFC is its variance (fluctuation strength), q_p = Var_t[y_p(t)]. The same number is a low-rank weighted summary of FC, q_p = v^T FC_p v, with connection weights w_ij = v_i v_j (⊙, element-wise product): {p} regional weights set all {n_edges} edge weights; an edgewise model fits each independently. PCFC learns two patterns in the training data, v_max (PCFC higher in autism) and v_min (lower); the PCFC model uses q_max, q_min and covariates (age, sex, mean framewise displacement, training-site indicators). (B) AUC (area under the ROC curve) for autism (ASD) vs. typically developing (TD), leave-one-site-out over {n_lso_sites} sites (n = {n_total}: {n_ASD} ASD, {n_TD} TD). (C) Transfer: models fitted on one release, applied unchanged to the other ({rel_a} → {rel_b}, n = {n_ab}; {rel_b} → {rel_a}, n = {n_ba}). Rows: PCFC model, single-pattern models, full-FC model, and mean-FC, ROI-mean-FC and ROI-variance models; parentheses, brain features per participant. Bars, 95% intervals from {n_boot} site- and diagnosis-stratified bootstraps; dashed line, covariate-only model. (D) Edge-weight matrices Ḡ of the PCFC and full-FC models, averaged over the {n_units} cross-validation models ({n_folds} folds × {n_repeats} repeats); each entry is half the classifier's log-odds change per unit change in that connection's FC. Regions ordered by hemisphere (LH/RH, left/right) and Yeo network (VIS, visual; SMN, somatomotor; DAN, dorsal attention; VAN, salience/ventral attention; LIM, limbic; FPN, frontoparietal control; DMN, default mode); colour scales symmetric at the 99th percentile of |Ḡ|.

Source: `{tables}/auc_three_blocks.csv` (B, C; rows with primary_in_figure and score covariate_plus; blocks Leave-site-out, {blk_ab}, {blk_ba}); `{tables}/mean_G_matrices.csv` and the ROI order table (D); `{tables}/figure1_numbers.json` (counts; A: p and n_edges); `{logs}/s1_log.json` (units_run: folds x repeats). Panel A is a schematic drawn from simulated toy signals (seed {seed}); it shows no data. Figure: `{figs}/{stem}.{{png,pdf,svg}}`{copy_note} (`scripts/p1_figure1.py`, `pcfc/plotting/figure1.py`, `pcfc/plotting/figure1_schematic.py`; build log `{logs}/figure1_build_log.json`). v8 figure and legend: `<authors archive>`.

<!-- Caption words: {n_words}. Numbers substituted from the data (v8 published value in brackets):
{subst}
-->
"""
PUBLISHED = dict(n_total="1,392", n_ASD="602", n_TD="790", n_sites="35", rel_a="ABIDE I", n_rel_a="754", rel_b="ABIDE II",
                 n_rel_b="638", n_edges="4,950", n_lso_sites="35", n_ab="638", n_ba="754", n_boot="2,000", n_units="15",
                 p="100", n_folds="5", n_repeats="3")


def cv_design(cfg, n_units):
    """(folds, repeats) of the internal cross-validation from the s1 log unit ids 'combined_r<rep>f<fold>'."""
    log = cfg.logs_dir / "s1_log.json"
    uids = json.loads(log.read_text(encoding="utf-8")).get("units_run", []) if log.is_file() else []
    pairs = [tuple(int(x) for x in m.groups()) for m in (re.fullmatch(r"combined_r(\d+)f(\d+)", str(u)) for u in uids) if m]
    reps, folds = {r for r, _ in pairs}, {f for _, f in pairs}
    if not pairs or len(reps) * len(folds) != n_units or len(pairs) != n_units:
        raise SystemExit(f"cannot derive folds x repeats from {log} (units {len(pairs)}, n_cv_units {n_units})")
    return len(folds), len(reps)


def legend_values(nums, tab, stem, cfg):
    la, lb = nums["release_labels"]
    blk_ab, blk_ba = f"Transfer {disp(la)} -> {disp(lb)}", f"Transfer {disp(lb)} -> {disp(la)}"
    nb = {b: int(g.n.iloc[0]) for b, g in tab.groupby("block")}
    n_folds, n_reps = cv_design(cfg, int(nums["n_cv_units"]))
    v = dict(n_total=f"{nums['n_total']:,}", n_ASD=f"{nums['n_ASD']:,}", n_TD=f"{nums['n_TD']:,}", n_sites=f"{nums['n_sites']:,}",
             rel_a=disp(la), n_rel_a=f"{nums['releases'][la]['n']:,}", rel_b=disp(lb), n_rel_b=f"{nums['releases'][lb]['n']:,}",
             n_edges=f"{nums['n_edges']:,}", n_lso_sites=f"{nums['blocks']['Leave-site-out']['n_sites']:,}",
             n_ab=f"{nb[blk_ab]:,}", n_ba=f"{nb[blk_ba]:,}", n_boot=f"{nums['n_boot']:,}", n_units=f"{nums['n_cv_units']:,}",
             p=f"{nums['p']:,}", n_folds=f"{n_folds:,}", n_repeats=f"{n_reps:,}")
    rel = lambda p: os.path.relpath(p, cfg.results_dir).replace("\\", "/")  # noqa: E731
    v.update(tables=rel(cfg.tables_dir / "discrimination"), figs=rel(cfg.figures_dir), logs=rel(cfg.logs_dir), stem=stem,
             blk_ab=blk_ab, blk_ba=blk_ba, seed=SC.SEED)
    return v


def caption_words(text):
    """Words of the caption paragraph (the bold-title paragraph), markdown markers removed."""
    para = next(par for par in text.split("\n\n") if par.startswith("**Fig."))
    plain = re.sub(r"[*~^]", "", para)
    return len(plain.split())


def write_legend(cfg, stem="Figure1", copy_stem=None):
    """Write figures_dir/legend_<stem>.md (and the identical legend_<copy_stem>.md). Returns (paths, substituted
    numbers, caption word count)."""
    nums = json.loads((cfg.tables_dir / "discrimination" / "figure1_numbers.json").read_text(encoding="utf-8"))
    tab = pd.read_csv(cfg.tables_dir / "discrimination" / "auc_three_blocks.csv")
    v = legend_values(nums, tab, stem, cfg)
    v["subst"] = "\n".join(f"  {k}: {v[k]}  [{PUBLISHED[k]}]" for k in PUBLISHED)
    v["copy_note"] = f" (copy `{v['figs']}/{copy_stem}.{{png,pdf,svg}}`)" if copy_stem else ""
    v["n_words"] = 0
    v["n_words"] = caption_words(LEGEND.format(**v))
    text = LEGEND.format(**v)
    paths = []
    for s in [stem] + ([copy_stem] if copy_stem else []):
        p = cfg.figures_dir / f"legend_{s}.md"
        p.write_text(text, encoding="utf-8", newline="\n")
        paths.append(p)
    return paths, {k: v[k] for k in PUBLISHED}, v["n_words"]
