"""Figure 1 v12 (2026-11-14): author revision of v11.
  (i)   the v_max-only and v_min-only rows are removed from B and both panels of C (rows: Mean FC, ROI mean FC,
        Relative ROI variance, Edgewise FC, PCFC);
  (ii)  the three reference models are no longer grey: black ink, open black markers with distinct shapes
        (Mean FC circle, ROI mean FC square, Relative ROI variance down-triangle), black labels and values;
        Edgewise FC (black filled diamond) and PCFC (magenta filled circle) unchanged;
  (iii) panel D title "Similar discrimination, different connectivity representations" removed;
  (iv)  alignment: letters A-C on one x, D letter on the B letter line; B and C share the left axis edge; top of D
        (PCFC G-bar title baseline) = top of B (title baseline); bottom of D (lower colour-bar label baseline) = bottom
        of C (key baseline). Panel D keeps its sizes; B/C row pitch is solved so the left column ends where D ends.
Data, colours, fonts, panel A, D matrices and r unchanged. Imports the v9 module read-only and patches its constants
in memory only (v9 / v11 files are not modified)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import figure1 as F1
from .figure1 import (S, A, M, check_fonts, SC, mpl, _mathtext, svg_font_sizes, PT_MIN,
                      FS, FS_TICK, FS_TITLE, INK, PCFC, LW_CI, MEW, XLIM, MAX_H_MM)

REF = ["meanFC", "ROI_meanFC", "ROI_variance"]
ROWS12 = ["meanFC", "ROI_meanFC", "ROI_variance", "fullFC", "PCFC_L2"]
SEP_LINE = "#C4C4C4"      # dotted separator between reference models and the two connectivity models (as v11)
STYLE12 = {"meanFC": ("o", INK, False, 4.6), "ROI_meanFC": ("s", INK, False, 4.2),
           "ROI_variance": ("v", INK, False, 4.8), "fullFC": ("D", INK, True, 4.8), "PCFC_L2": ("o", PCFC, True, 5.6)}

# ---- geometry (mm, from the top-left corner)
W_MM = F1.W_MM
LETTER_X = 1.5
B_LETTER_Y = F1.B_LETTER_Y              # 44.0; D letter on the same line
TOP_Y = B_LETTER_Y + 5.0                # baseline of the B title and of the PCFC G-bar title (top of B = top of D)
MAT = F1.MAT
D_Y0_1 = TOP_Y + 6.6                    # matrix 1 top (title baseline 6.6 mm above, as v9/v11)
D_LAB = 10.0                            # colour-bar label baseline below a matrix bottom (as v9/v11)
D_R_DY, D_CAP_DY, D_TITLE2_DY = 6.2, 10.8, 16.8   # r value, r caption, matrix-2 title below label-1 baseline
D_Y0_2 = D_Y0_1 + MAT + D_LAB + D_TITLE2_DY + 6.6
BOTTOM_Y = D_Y0_2 + MAT + D_LAB         # baseline of the lower colour-bar label = baseline of the C key line
H_MM = round(BOTTOM_Y + 3.0, 1)

AX_TOP_DY = 2.0                         # axes top below the title baseline (v9: y_top - 2)
GAP_BC = 11.6                           # B axes bottom -> C letter (as v9/v11)
C_LETTER_TO_TITLE = 5.0                 # C letter top -> C title baseline (same as B)
KEY_DY = 13.6                           # C axes bottom -> key baseline (v11: centre 12.8 below)
_NU = len(ROWS12) - 1 + 1.1             # axis height in row-pitch units
PITCH = (BOTTOM_Y - TOP_Y - AX_TOP_DY - GAP_BC - C_LETTER_TO_TITLE - AX_TOP_DY - KEY_DY) / (2 * _NU)

# ---- in-memory patches of the v9 module constants (used by inherited helpers: fline, row_labels, style_axis)
F1.LABEL = dict(F1.LABEL, fullFC="Edgewise FC")
F1.ROWS = ROWS12
F1.STYLE = dict(F1.STYLE, **STYLE12)
F1.H_MM = H_MM
F1.PITCH_B = F1.PITCH_C = PITCH


class Figure1V12(F1.Figure1):
    def forest(self, ax, tab, rows, y0, fig_report, block):
        g = self.gid_block[block]
        ys = [y0 + k for k in range(len(rows))]
        lo_y, hi_y = ys[0] - 0.5, ys[-1] + 0.5
        ax.vlines(0.5, lo_y, hi_y, color=INK, lw=0.5, zorder=1).set_gid(f"{g}_chance")
        cov = float(tab.loc["covariates", "AUC"])
        ax.vlines(cov, lo_y, hi_y, color=INK, lw=0.6, linestyles=(0, (3, 2)), zorder=1).set_gid(f"{g}_covariates_only")
        ax.hlines(ys[len(REF)] - 0.5, XLIM[0], XLIM[1], color=SEP_LINE, lw=0.4, linestyles=(0, (1, 2)), zorder=0)
        for m, y in zip(rows, ys):
            r = tab.loc[m]
            mk, col, filled, size = STYLE12[m]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=LW_CI, zorder=2, solid_capstyle="butt", gid=f"{g}_{m}_ci")
            ax.plot(r.AUC, y, marker=mk, markersize=size, markerfacecolor=col if filled else "white", markeredgecolor=col,
                    markeredgewidth=MEW, linestyle="none", zorder=3, gid=f"{g}_{m}_auc")
            ax.text(r.ci_high + 0.007, y, f"{r.AUC:.3f}", ha="left", va="center", fontsize=FS, color=INK, gid=f"{g}_{m}_value")
            fig_report.append(dict(block=block, model=m, n_features=int(r.n_brain_features), AUC=float(r.AUC),
                                   ci_low=float(r.ci_low), ci_high=float(r.ci_high), printed=f"{r.AUC:.3f}",
                                   marker=mk, filled=filled, colour=col))
            self.printed.append(dict(kind="AUC value text", block=block, model=m, value=float(r.AUC), printed=f"{r.AUC:.3f}",
                                     gid=f"{g}_{m}_value"))
        fig_report.append(dict(block=block, model="covariates", AUC=cov))
        return ys

    # -------------------------------------------------------------- B / C (v9 bodies with the v12 grid)
    def _forest_axes(self, fig, tab, key, x0, y_top, w, labels):
        h = _NU * PITCH
        ax = S.data_axes(fig, (x0, y_top, w, h))
        self.style_axis(ax)
        pts = []
        ys = self.forest(ax, tab, ROWS12, 0.0, pts, key)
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
        title = f"Leave-one-site-out, {n_sites} sites (n = {n_all:,})"
        self.tx(fig, F1.LAB_X + F1.B_W / 2.0, TOP_Y, title, ha="center", fontsize=FS_TITLE, gid="B_title")
        self.printed.append(dict(kind="title", block=key, printed=title, n_sites=n_sites, n=n_all))
        y_top = TOP_Y + AX_TOP_DY
        ax, pts, h = self._forest_axes(fig, tab, key, F1.LAB_X, y_top, F1.B_W, True)
        ax.set_xlabel("Diagnosis AUC (ASD vs TD)", fontsize=FS)
        self.report["B"] = dict(points=pts, xlim=list(XLIM), row_pitch_mm=PITCH, axis_box_mm=[F1.LAB_X, y_top, F1.B_W, h],
                                level="heldout_site_oof", source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return y_top + h

    def panel_c(self, fig, P, y_letter):
        self.letter(fig, LETTER_X, y_letter, "C")
        blocks = [(key, head, x0) for (key, head, _), x0 in zip(self.transfer, (F1.LAB_X, F1.LAB_X + F1.C_W + F1.C_GAP))]
        y_title = y_letter + C_LETTER_TO_TITLE
        y_top = y_title + AX_TOP_DY
        pts, boxes, bottom = [], [], y_top
        for k, (key, head, x0) in enumerate(blocks):
            tab = P[key]
            assert tab.level.eq("transfer_whole_cohort_fit").all()
            n = int(tab.n.iloc[0])
            ax, p, h = self._forest_axes(fig, tab, key, x0, y_top, F1.C_W, k == 0)
            pts += p
            boxes.append([x0, y_top, F1.C_W, h])
            bottom = y_top + h
            title = f"{head} (n = {n:,})"
            self.tx(fig, x0 + F1.C_W / 2.0, y_title, title, ha="center", fontsize=FS_TITLE, gid=f"{self.gid_block[key]}_title")
            self.printed.append(dict(kind="title", block=key, printed=title.encode("ascii", "replace").decode(), n=n))
        self.tx(fig, F1.LAB_X + F1.C_W + F1.C_GAP / 2.0, bottom + 7.4, "Diagnosis AUC (ASD vs TD)", ha="center", fontsize=FS)
        self.report["C"] = dict(points=pts, xlim=list(XLIM), level="transfer_whole_cohort_fit", row_pitch_mm=PITCH,
                                axis_boxes_mm=boxes, source="tables/fig1/auc_three_blocks.csv (primary_in_figure, covariate_plus)")
        return bottom

    # -------------------------------------------------------------- D (v11 body without the header)
    def panel_d(self, fig):
        self.letter(fig, F1.D_LETTER_X, B_LETTER_Y, "D")
        sim = pd.read_csv(self.tdir / "mean_G_similarity.csv").set_index("quantity")
        r_val = float(sim.loc["edge_pearson_r_mean_G", "value"])
        n_edges = int(sim.loc["edge_pearson_r_mean_G", "n"])
        at = self.project_atlas()
        g = self.table("mean_G_matrices.csv")
        p = int(round(np.sqrt(len(g))))
        assert p * p == len(g) and p == len(at.networks) and g.i.iloc[1] == 1 and g.j.iloc[1] == 2
        perm, blocks = A.order_indices(at, "hemi-network")
        rep = {}
        x0 = F1.MAT_X0
        for k, (col, lab, tag, y0) in enumerate((("G_PCFC_L2", "PCFC", "PCFC", D_Y0_1),
                                                 ("G_fullFC", "Edgewise FC", "EdgewiseFC", D_Y0_2))):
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
            self.tx(fig, x0 + MAT / 2.0, y0 - 6.6, lab + r" $\bar{G}$", ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_title")
            labs = self.network_labels(fig, x0, y0, blocks, at, tag, p)
            tick = float(f"{lim:.2g}")
            cb = S.hcolorbar(fig, x0 + 3.0, y0 + MAT + 2.2, MAT - 6.0, 1.3, S.get_cmap("signed"), -lim, lim,
                             ticks=[-tick, 0, tick], ticklabels=[f"{-tick:.2g}".replace("-", "−"), "0", f"{tick:.2g}"])
            cb.ax.tick_params(labelsize=FS_TICK)
            cb.ax.set_gid(f"D_{tag}_colourbar")
            self.tx(fig, x0 + MAT / 2.0, y0 + MAT + D_LAB, "Edge weight (logit per unit FC)", ha="center", fontsize=FS,
                    gid=f"D_{tag}_colourbar_label")
            self.printed.append(dict(kind="colour-bar limit", matrix=col, value=lim, printed=f"{tick:.2g}"))
            rep[col] = dict(colour_limit=lim, printed_limit=tick, box_mm=[x0, y0, MAT, MAT], network_labels=labs,
                            title=lab + " G-bar")
        xc = x0 + MAT / 2.0
        y_lab1 = D_Y0_1 + MAT + D_LAB
        self.tx(fig, xc, y_lab1 + D_R_DY, f"r = {r_val:.2f}", ha="center", va="center", fontsize=13.0, fontweight="bold",
                color=PCFC, gid="D_r_value")
        self.tx(fig, xc, y_lab1 + D_CAP_DY, r"edge-wise correlation of $\bar{G}$", ha="center", va="center", fontsize=FS,
                gid="D_r_caption")
        self.printed.append(dict(kind="key result", value=r_val, printed=f"r = {r_val:.2f}", n_edges=n_edges,
                                 source="tables/fig1/mean_G_similarity.csv edge_pearson_r_mean_G"))
        self.report["D"] = dict(matrices=rep, r_edge_pearson_mean_G=r_val, n_edges=n_edges)
        return D_Y0_2 + MAT + D_LAB

    # -------------------------------------------------------------- alignment audit (rendered extents, mm)
    @staticmethod
    def _ext(fig, artist):
        r = fig.canvas.get_renderer()
        bb = artist.get_window_extent(r)
        W, H = W_MM, H_MM
        fw, fh = fig.bbox.width, fig.bbox.height
        return dict(x0=round(bb.x0 / fw * W, 2), x1=round(bb.x1 / fw * W, 2),
                    top=round(H - bb.y1 / fh * H, 2), bottom=round(H - bb.y0 / fh * H, 2))

    def alignment(self, fig):
        fig.canvas.draw()
        by_gid = {t.get_gid(): t for t in fig.texts if t.get_gid()}
        e = {k: self._ext(fig, by_gid[k]) for k in ("letter_A", "letter_B", "letter_C", "letter_D", "B_title", "D_PCFC_title",
                                                     "key_chance", "D_EdgewiseFC_colourbar_label")}
        axes = [a for a in fig.axes if a.get_yticks().size == len(ROWS12)]
        ax_left = sorted({round(a.get_position().x0 * W_MM, 3) for a in axes})
        out = dict(letters_x=[e[k]["x0"] for k in ("letter_A", "letter_B", "letter_C")],
                   letters_top=dict(A=e["letter_A"]["top"], B=e["letter_B"]["top"], C=e["letter_C"]["top"], D=e["letter_D"]["top"]),
                   forest_axes_left_mm=ax_left,
                   top_B_title_baseline_mm=TOP_Y, top_D_title_baseline_mm=D_Y0_1 - 6.6,
                   top_B_title_ink_mm=e["B_title"]["top"], top_D_title_ink_mm=e["D_PCFC_title"]["top"],
                   bottom_C_key_baseline_mm=BOTTOM_Y, bottom_D_label_baseline_mm=D_Y0_2 + MAT + D_LAB,
                   bottom_C_key_ink_mm=e["key_chance"]["bottom"], bottom_D_label_ink_mm=e["D_EdgewiseFC_colourbar_label"]["bottom"],
                   row_pitch_mm=round(PITCH, 3))
        return out

    def draw(self, out_stem="Figure1_v12"):
        assert len(self.transfer) == 2
        check_fonts()
        _mathtext.SHRINK_FACTOR = 0.92
        fig = S.new_figure(W_MM, H_MM)
        mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                             "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
        SC.arial_math_metrics()
        P = self.primary()
        a_bottom = self.panel_a(fig)
        assert a_bottom < B_LETTER_Y - 1.0, f"panel A content ({a_bottom:.1f} mm) runs into panel B"
        b_bottom = self.panel_b(fig, P)
        c_bottom = self.panel_c(fig, P, b_bottom + GAP_BC)
        d_bottom = self.panel_d(fig)
        yk = c_bottom + KEY_DY
        assert abs(yk - d_bottom) < 1e-6, (yk, d_bottom)
        x1 = F1.LAB_X + 8.0
        dy = -0.95      # line at the visual middle of the 7.5 pt text whose baseline is yk
        self.fline(fig, [x1, x1 + 4.0], [yk + dy, yk + dy], color=INK, lw=0.5)
        self.tx(fig, x1 + 5.0, yk, "chance (0.5)", gid="key_chance")
        x2 = x1 + 28.0
        self.fline(fig, [x2, x2 + 4.0], [yk + dy, yk + dy], color=INK, lw=0.6, ls=(0, (3, 2)))
        self.tx(fig, x2 + 5.0, yk, "covariates only", gid="key_covariates_only")
        layout = S.layout_check(fig)
        align = self.alignment(fig)
        out = self.cfg.figures_dir / out_stem
        paths = S.save(fig, out, ("png", "pdf", "svg"), dpi=600)
        svg = [p for p in paths if p.endswith(".svg")][0]
        sizes = svg_font_sizes(svg)
        below = [s for s in sizes if s < PT_MIN - 1e-9]
        pnas = dict(page_mm=[W_MM, H_MM], ok=bool(layout.get("ok") and not below and H_MM <= MAX_H_MM),
                    svg_font_sizes_pt=sizes, svg_sizes_below_min=below, content_bottom_mm=round(d_bottom + 1.0, 2))
        self.report.update(layout_check=layout, pnas_check=pnas, alignment=align, outputs=paths, printed_values=self.printed,
                           version="v12 (2026-11-14): v_max/v_min-only rows removed; reference models black; D header removed; grid alignment")
        log = self.cfg.logs_dir / f"{out_stem.lower()}_build_log.json"
        log.write_text(json.dumps(S.portable(self.report), indent=2, default=S._json_default), encoding="utf-8")
        rows = [dict(panel=key, block=d["block"], model=d["model"], AUC=d["AUC"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                     n_features=d["n_features"])
                for key in ("B", "C") for d in self.report[key]["points"] if "ci_low" in d]
        rows.append(dict(panel="D", block="mean_G_similarity", model="edge_pearson_r_mean_G",
                         AUC=self.report["D"]["r_edge_pearson_mean_G"], n_features=self.report["D"]["n_edges"]))
        pd.DataFrame(rows).to_csv(self.cfg.figures_dir / f"{out_stem}_data.csv", index=False)
        return layout, paths, log, pnas, align
