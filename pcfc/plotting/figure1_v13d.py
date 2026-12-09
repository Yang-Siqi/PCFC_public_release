"""Figure 1 v13d DRAFT (2026-11-17): v13c revised after the author's note on it. Not the manuscript figure.

Author's note on v13c (translated below):
(A: make the arrows a little longer, put PCFC in the middle; D: make all connection lines of the brain maps on the
right black, and there is too much text.)

  A  figure1_schematic_v13d.py: longer flow arrows (fork stem and branches, collective signal -> Var, 'sum'), the
     schematic re-spaced for them; 'PCFC' moved from the top of the formula column to the middle, between the two
     expressions of q_p, joined to each by a vertical '='. The right block (dot strips) is unchanged.
  D  right column (dorsal brains, top 50 |G-bar| edges): every edge line in ink in both brains (v13c: PCFC magenta);
     less text: the 'up to 12 / 4 edges each' lines are dropped (one line per model: '21 regions', '58 regions',
     as v13c in weight and colour); the titles read 'Top 50 edges' (v13c: 'Top 50 edges (|G-bar|)'; the legend gives
     the |G-bar| rule); the disc-size key ('Edges per region', discs 1 / 4 / 12) is one line, on the line of the
     r value.
Everything else is v13c (figure1_v13c.py, imported read-only): data, B and C, the D matrices, r, colours, the PR #1
math font, nodes, LH / RH labels, page size (178 x 166 mm) and all tables. The v13 / v13c module constants that the
inherited code reads (VERSION, TOP_TITLE in figure1_v13; EDGE_COL in figure1_v13c) are swapped only while v13d draws
and restored afterwards, so the earlier modules behave as before in the same process.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
from matplotlib.patches import Circle

from . import figure1 as F1
from . import figure1_v13 as V13
from . import figure1_v13c as V13C
from . import figure1_schematic_v13d as SC13D
from .figure1_v13 import S, INK, FS, FS_TICK, DISC_R1_MM, W_MM, MAT_X0, MAT

VERSION = "v13d draft (2026-11-17): v13c with longer A arrows, PCFC mid-column, ink brain edges, less D text"
TOP_TITLE = "Top 50 edges"           # v13c: "Top 50 edges (|G-bar|)"
LINE_COL = INK                       # brain edge lines, both models (v13c: PCFC magenta, Edgewise FC ink)
KEY_FS = FS_TICK                     # 6.5 pt, the whole key line (v13c: title 7.0 pt, counts 6.5 pt)
KEY_GAP_TITLE, KEY_GAP_NUM, KEY_GAP_GROUP = 1.3, 0.45, 1.3      # mm: title-disc, disc-count, count-next disc
KEY_RIGHT = W_MM - 1.0               # 177.0: the key line ends at most here (the right edge of panel A's strips)
KEY_LEFT_MIN = MAT_X0 + MAT + 1.0    # 143.4: and starts right of the D matrices

CHANGES = [
    "A: fork stem 1.6 -> 3.2 mm; branch arrows (weights -> collective signal / FC_p) 2.0 -> 5.0 mm; collective signal "
    "-> q_p = Var_t[y_p(t)] 7.4 -> 13.3 mm; 'sum' arrow 13.0 -> 14.9 mm",
    "A: re-spacing for the arrows: regional-signal traces 20.6 -> 16.6 mm (weight column 4 mm left), collective signal "
    "37 -> 33 mm, formula column x 94.0 -> 96.5 mm; heat maps (13 mm), rows, sizes, colours unchanged",
    "A: 'PCFC' (magenta bold 10 pt) moved from the top of the formula column to the middle between the two expressions "
    "of q_p, centred under q_p, joined to each q_p by a vertical '=' (two bars, lines); the large bold '=' (20 pt) is gone",
    "A: both grey glosses kept; 'fluctuation strength' moved 4 mm right (under Var_t[...]) to clear the upper bars",
    "A: right block (v_max / v_min dot strips) and separator unchanged",
    "D: brain edge lines in ink in both brains (PCFC was magenta); width 0.5 pt, opacity 0.8 as before",
    "D: 'up to 12 edges each' and 'up to 4 edges each' removed; '21 regions' / '58 regions' kept (bold, model colour)",
    "D: sub-column titles 'Top 50 edges (|G-bar|)' -> 'Top 50 edges'",
    "D: disc-size key on one line ('Edges per region' + discs 1 / 4 / 12 each with its count), 6.5 pt, centred on the "
    "r-value line; v13c had three rows (title 7 pt, discs, counts)",
]


@contextmanager
def patched(mod, **values):
    """Temporarily rebind module-level names (restored on exit)."""
    old = {k: getattr(mod, k) for k in values}
    for k, v in values.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


class Figure1V13d(V13C.Figure1V13c):
    # -------------------------------------------------------------- A
    def panel_a(self, fig):
        self.letter(fig, V13.LETTER_X, 1.5, "A")
        p, ne = int(self.nums["p"]), int(self.nums["n_edges"])
        assert ne == p * (p - 1) // 2, "figure1_numbers.json: n_edges != p(p-1)/2"
        rep = SC13D.draw_panel_a(fig, F1.A_BOX, n_regions=p, n_edges=ne)
        self.report["A"] = rep
        return rep["content_bottom_mm"]

    # -------------------------------------------------------------- D, right column
    def draw_binary(self, fig, at, perm, blocks, x0, y0, d, tag, p):
        """v13c's dorsal brain with the edge lines in LINE_COL (ink) for both models."""
        with patched(V13C, EDGE_COL={**V13C.EDGE_COL, tag: LINE_COL}):
            return super().draw_binary(fig, at, perm, blocks, x0, y0, d, tag, p)

    def descriptors(self, fig, x_c, y_box_bottom, st, tag):
        """v13d: one line per model, the number of regions (v13c line 1, same place, weight and colour)."""
        col = V13.EDGE_COL[tag]
        l1 = f"{st['n_regions']} regions"
        self.tx(fig, x_c, y_box_bottom + V13.DESC_DY[0], l1, ha="center", fontsize=FS, fontweight="bold", color=col,
                gid=f"D_{tag}_top50_regions")
        self.printed.append(dict(kind="top-50 descriptor", model=tag, value=st["n_regions"], printed=l1))

    def _text_w_mm(self, fig, s, fs):
        t = self.tx(fig, 0.0, 0.0, s, fontsize=fs)
        w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
        t.remove()
        return float(w)

    def key_binary(self, fig, x_c, y0):
        """v13d: the disc-size key of v13c on one line, discs centred on y0 (the r-value line):
        'Edges per region  o 1  O 4  O 12'. Discs as v13c (white, ink rim; area proportional to the count, on the
        scale of the brain nodes). Centred on the sub-column when it fits, else right-aligned at KEY_RIGHT."""
        vals = sorted({1, *self._maxdeg.values()})
        title = "Edges per region"
        w_title = self._text_w_mm(fig, title, KEY_FS)
        diam = {v: 2.0 * DISC_R1_MM * np.sqrt(v) for v in vals}
        w_num = {v: self._text_w_mm(fig, f"{v}", KEY_FS) for v in vals}
        total = w_title + KEY_GAP_TITLE + sum(diam[v] + KEY_GAP_NUM + w_num[v] for v in vals) + KEY_GAP_GROUP * (len(vals) - 1)
        x_left = x_c - total / 2.0
        if x_left + total > KEY_RIGHT:
            x_left = KEY_RIGHT - total
        assert x_left >= KEY_LEFT_MIN - 1e-9, f"key line too wide: {total:.2f} mm from {x_left:.2f} mm"
        em = KEY_FS * 25.4 / 72.0
        base = y0 + 0.36 * em                           # digits (cap height 0.716 em) centred on the disc centres
        self.tx(fig, x_left, base, title, ha="left", fontsize=KEY_FS, gid="D_key_title")
        ax = S.ax_mm(fig, x_left, y0 - 2.5, total, 5.0)
        ax.set_xlim(x_left, x_left + total); ax.set_ylim(y0 + 2.5, y0 - 2.5)
        S.blank_axes(ax)
        ax.set_gid("D_key_discs")
        xk = x_left + w_title + KEY_GAP_TITLE
        items = []
        for k, v in enumerate(vals):
            r = diam[v] / 2.0
            ax.add_patch(Circle((xk + r, y0), r, facecolor="white", edgecolor=INK, lw=0.5, clip_on=False))
            xn = xk + diam[v] + KEY_GAP_NUM
            self.tx(fig, xn, base, f"{v}", ha="left", fontsize=KEY_FS, gid=f"D_key_{v}")
            items.append(dict(value=v, disc_diameter_mm=round(float(diam[v]), 3), disc_x_mm=round(float(xk), 3),
                              count_x_mm=round(float(xn), 3)))
            xk = xn + w_num[v] + KEY_GAP_GROUP
        return dict(values=list(vals), layout="one line: title, then each disc followed by its count",
                    line_mm=dict(x0=round(float(x_left), 3), x1=round(float(x_left + total), 3), centre_y=round(float(y0), 3),
                                 text_baseline=round(float(base), 3)),
                    font_pt=KEY_FS, items=items,
                    disc="area proportional to the number of selected edges at the parcel (white, ink rim, as v13c)")

    # -------------------------------------------------------------- audit
    def alignment(self, fig):
        """v13 alignment audit, with the v13d text (the second descriptor line and the 3-row key are gone)."""
        fig.canvas.draw()
        by_gid = {t.get_gid(): t for t in fig.texts if t.get_gid()}
        keys = ("letter_A", "letter_B", "letter_C", "letter_D", "B_title", "D_PCFC_title", "D_PCFC_top50_title",
                "key_chance", "D_EdgewiseFC_colourbar_label", "D_EdgewiseFC_top50_regions", "D_key_title", "D_r_value")
        e = {k: self._ext(fig, by_gid[k]) for k in keys}
        axes = [a for a in fig.axes if a.get_yticks().size == len(V13.ROWS)]
        right = max(self._ext(fig, t)["x1"] for t in fig.texts if t.get_text().strip())
        return dict(letters_x=[e[k]["x0"] for k in ("letter_A", "letter_B", "letter_C")],
                    letters_top={k[-1]: e[k]["top"] for k in ("letter_A", "letter_B", "letter_C", "letter_D")},
                    forest_axes_left_mm=sorted({round(a.get_position().x0 * W_MM, 3) for a in axes}),
                    forest_axes_right_mm=sorted({round(a.get_position().x1 * W_MM, 3) for a in axes}),
                    top_B_title_baseline_mm=V13.TOP_Y, top_D_title_baseline_mm=V13.D_Y0_1 - 6.6,
                    top_B_title_ink_mm=e["B_title"]["top"], top_D_title_ink_mm=e["D_PCFC_title"]["top"],
                    top_D_top50_title_ink_mm=e["D_PCFC_top50_title"]["top"],
                    bottom_C_key_baseline_mm=V13.BOTTOM_Y, bottom_D_label_baseline_mm=V13.D_Y0_2 + MAT + V13.D_LAB,
                    bottom_C_key_ink_mm=e["key_chance"]["bottom"],
                    bottom_D_label_ink_mm=e["D_EdgewiseFC_colourbar_label"]["bottom"],
                    bottom_D_top50_descriptor_ink_mm=e["D_EdgewiseFC_top50_regions"]["bottom"],
                    size_key_line_mm=dict(x0=e["D_key_title"]["x0"], top=e["D_key_title"]["top"],
                                          bottom=e["D_key_title"]["bottom"]),
                    r_value_mm=dict(x0=e["D_r_value"]["x0"], x1=e["D_r_value"]["x1"], top=e["D_r_value"]["top"],
                                    bottom=e["D_r_value"]["bottom"]),
                    rightmost_text_mm=right, row_pitch_mm=round(V13.PITCH, 3))

    # -------------------------------------------------------------- page
    def draw(self, out_stem="Figure1_v13d"):
        with patched(V13, VERSION=VERSION, TOP_TITLE=TOP_TITLE):
            layout, paths, log, pnas, align, chk = super().draw(out_stem)
        rep = json.loads(log.read_text(encoding="utf-8"))
        rep["v13d_changes"] = CHANGES
        rep["v13d_settings"] = dict(top_title=TOP_TITLE, brain_edge_colour=LINE_COL, key_font_pt=KEY_FS,
                                    key_gaps_mm=dict(title_disc=KEY_GAP_TITLE, disc_count=KEY_GAP_NUM,
                                                     count_next_disc=KEY_GAP_GROUP))
        log.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return layout, paths, log, pnas, align, chk
