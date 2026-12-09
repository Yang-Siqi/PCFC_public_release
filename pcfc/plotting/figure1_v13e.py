"""Figure 1 v13e DRAFT (2026-11-19): v13d with the author's removals and label changes. Not the manuscript figure.

  A  figure1_schematic_v13e.py: pale gray (#F3F4F6) rounded rectangle behind the left (schematic) block; the arrow
     axis label 'PCFC' -> 'PCFC value'.
  D  colour-bar labels 'Edge weight (logit per unit FC)' -> 'Edge weight'; '21 regions' / '58 regions', the large
     'r = 0.38' with 'edge-wise correlation of G-bar' and the 'Edges per region' size key are removed. Panels B and C
     keep their geometry (the page height is the one of v13d: C and its key end at the same place); the two D rows
     use the freed space: matrices 32 -> MAT_E mm, brains larger (BR_H mm tall, nodes scaled with them), and the
     remaining space is shared by the row gaps. Matrix data, colour limits, brain edges and nodes are as v13d.
Imports v13d / v13c / v13 read-only; module constants read by the inherited code are patched only while drawing.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import figure1_v13 as V13
from . import figure1_v13c as V13C
from . import figure1_v13d as V13D
from . import figure1_schematic_v13e as SC13E
from . import figure1 as F1
from .figure1_v13 import S, A, M, FS, FS_TICK, FS_TITLE, SYM_GBAR, TOP_K, MAT_X0, W_MM

VERSION = "v13e draft (2026-11-19): v13d with shaded A, 'PCFC value', D without r / region counts / size key"
CHANGES = [
    "A: pale gray rounded rectangle (#F3F4F6, no outline) behind the left schematic block, behind everything; the "
    "group dot strips stay on white",
    "A: right arrow axis label 'PCFC' -> 'PCFC value'",
    "D: colour-bar labels 'Edge weight (logit per unit FC)' -> 'Edge weight' (both matrices)",
    "D: '21 regions' / '58 regions' removed",
    "D: large 'r = 0.38' and 'edge-wise correlation of G-bar' removed",
    "D: 'Edges per region' size key removed",
    "D: freed space used inside the fixed page height (B and C unchanged): matrices and brains larger, row gap closed",
]
MAT_E = 33.0                    # D matrices (v13d 32.0)
BR_H = 37.0                     # brain height (v13d 32.0); nodes scale with it
TITLE_DY = 7.0                  # title baseline above the matrix (v13d 6.6)
LAB_E = 10.5                    # colour-bar label baseline below the matrix (v13d 10.0)
BR_X0 = MAT_X0 + MAT_E + 2.0    # left edge of the brain column
BR_X1 = W_MM - 1.0              # 177.0
D_Y0_1E = V13.TOP_Y + TITLE_DY
D_Y0_2E = V13.BOTTOM_Y - MAT_E - LAB_E      # lower matrix ends so that its label sits on the C key line (as v13d)
LABEL = "Edge weight"


class Figure1V13e(V13D.Figure1V13d):
    def panel_a(self, fig):
        self.letter(fig, V13.LETTER_X, 1.5, "A")
        p, ne = int(self.nums["p"]), int(self.nums["n_edges"])
        assert ne == p * (p - 1) // 2
        rep = SC13E.draw_panel_a(fig, F1.A_BOX, n_regions=p, n_edges=ne)
        self.report["A"] = rep
        return rep["content_bottom_mm"]

    def descriptors(self, fig, x_c, y_box_bottom, st, tag):
        return None

    def panel_d(self, fig):
        self.letter(fig, V13.D_LETTER_X, V13.B_LETTER_Y, "D")
        sim = pd.read_csv(self.tdir / "mean_G_similarity.csv").set_index("quantity")
        r_val = float(sim.loc["edge_pearson_r_mean_G", "value"])
        n_edges = int(sim.loc["edge_pearson_r_mean_G", "n"])
        at = self.project_atlas()
        roi = pd.read_csv(self.cfg.roi_order_csv, encoding="utf-8-sig")
        g = self.table("mean_G_matrices.csv")
        p = int(round(np.sqrt(len(g))))
        assert p * p == len(g) and p == len(at.networks)
        perm, blocks = A.order_indices(at, "hemi-network")
        top, ref, extra, edge_rows = self.top50(g, p, at, roi)
        rep, sub = {}, {}
        x0 = MAT_X0
        scale = BR_H / 32.0
        br_x0 = BR_X0 + (BR_X1 - BR_X0 - BR_H) / 2.0       # draw_binary centres the brain in a BR_H-wide box
        xc = BR_X0 + (BR_X1 - BR_X0) / 2.0
        with V13D.patched(V13, MAT=MAT_E), V13D.patched(V13C, SUB_W=BR_H, DISC_R1_MM=V13.DISC_R1_MM * scale):
            for col, lab, tag, y0 in (("G_PCFC_L2", "PCFC", "PCFC", D_Y0_1E), ("G_fullFC", "Edgewise FC", "EdgewiseFC", D_Y0_2E)):
                Gm = g[col].to_numpy().reshape(p, p)
                off = Gm[np.triu_indices(p, 1)]
                lim = float(np.quantile(np.abs(off), 0.99))
                Gd = Gm.copy(); np.fill_diagonal(Gd, 0.0)
                n_txt = len(fig.texts)
                im, _ = M.draw_parcel_matrix(fig, (x0, y0, MAT_E, MAT_E), Gd[np.ix_(perm, perm)], blocks, at, cmap_name="signed",
                                             lo=-lim, hi=lim, hemi_labels=True)
                for t in fig.texts[n_txt:]:
                    t.set_fontsize(FS)
                im.set_gid(f"D_{tag}_Gbar_matrix")
                self.tx(fig, x0 + MAT_E / 2.0, y0 - TITLE_DY, f"{lab} {SYM_GBAR}", ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_title")
                labs = self.net_labels(fig, x0, y0, blocks, at, tag, p)
                tick = float(f"{lim:.2g}")
                cb = S.hcolorbar(fig, x0 + 3.0, y0 + MAT_E + 2.2, MAT_E - 6.0, 1.3, S.get_cmap("signed"), -lim, lim,
                                 ticks=[-tick, 0, tick], ticklabels=[f"{-tick:.2g}".replace("-", "−"), "0", f"{tick:.2g}"])
                cb.ax.tick_params(labelsize=FS_TICK)
                cb.ax.set_gid(f"D_{tag}_colourbar")
                self.tx(fig, x0 + MAT_E / 2.0, y0 + MAT_E + LAB_E, LABEL, ha="center", fontsize=FS,
                        gid=f"D_{tag}_colourbar_label")
                self.printed.append(dict(kind="colour-bar limit", matrix=col, value=lim, printed=f"{tick:.2g}"))
                rep[col] = dict(colour_limit=lim, printed_limit=tick, box_mm=[x0, y0, MAT_E, MAT_E], network_labels=labs,
                                title=f"{lab} G-bar")
                self.tx(fig, xc, y0 - TITLE_DY, V13.TOP_TITLE, ha="center", fontsize=FS_TITLE, gid=f"D_{tag}_top50_title")
                info = self.draw_binary(fig, at, perm, blocks, br_x0, y0, top[tag], tag, p)
                sub[tag] = dict(box_mm=[br_x0, y0, BR_H, BR_H], drawing=info)
        self.top = dict(models={t: d["stats"] for t, d in top.items()}, random_reference=ref, between_models=extra,
                        edge_rows=edge_rows)
        self.report["D"] = dict(matrices=rep, r_edge_pearson_mean_G=r_val, n_edges=n_edges, variant=self.variant,
                                top50=dict(rule=f"top {TOP_K} |G-bar_ij| over the {n_edges} upper-triangle edges, sign ignored",
                                           sub_columns=sub, descriptors={t: d["stats"] for t, d in top.items()},
                                           random_reference=ref, between_models=extra),
                                note="v13e: r value, region counts and size key are not drawn (r kept here and in _data.csv only)")
        return V13.BOTTOM_Y

    def alignment(self, fig):
        fig.canvas.draw()
        by_gid = {t.get_gid(): t for t in fig.texts if t.get_gid()}
        keys = ("letter_A", "letter_B", "letter_C", "letter_D", "B_title", "D_PCFC_title", "D_PCFC_top50_title",
                "key_chance", "D_EdgewiseFC_colourbar_label", "D_PCFC_colourbar_label")
        e = {k: self._ext(fig, by_gid[k]) for k in keys}
        right = max(self._ext(fig, t)["x1"] for t in fig.texts if t.get_text().strip())
        return dict(letters_x=[e[k]["x0"] for k in ("letter_A", "letter_B", "letter_C")],
                    D_matrix_mm=MAT_E, D_row_y0_mm=[D_Y0_1E, D_Y0_2E], brain_h_mm=BR_H,
                    top_B_title_ink_mm=e["B_title"]["top"], top_D_title_ink_mm=e["D_PCFC_title"]["top"],
                    bottom_C_key_ink_mm=e["key_chance"]["bottom"],
                    bottom_D_label_ink_mm=e["D_EdgewiseFC_colourbar_label"]["bottom"],
                    D_row1_label_ink_bottom_mm=e["D_PCFC_colourbar_label"]["bottom"],
                    rightmost_text_mm=right, row_pitch_mm=round(V13.PITCH, 3))

    def draw(self, out_stem="Figure1_v13e"):
        with V13D.patched(V13, VERSION=VERSION, TOP_TITLE=V13D.TOP_TITLE):
            layout, paths, log, pnas, align, chk = V13C.Figure1V13c.draw(self, out_stem)
        rep = json.loads(log.read_text(encoding="utf-8"))
        rep["v13e_changes"] = CHANGES
        rep["v13e_settings"] = dict(MAT=MAT_E, brain_h=BR_H, title_dy=TITLE_DY, lab=LAB_E, shade=SC13E.SHADE,
                                    shade_col=SC13E.SHADE_COL)
        log.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return layout, paths, log, pnas, align, chk
