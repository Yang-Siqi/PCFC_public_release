"""Figure 1 v13f DRAFT (2026-11-19): v13e with the pale gray panel-A shading across the full width of A (including the
v_max / v_min group plots). Everything else (B, C, D) is v13e; imports it read-only."""
from __future__ import annotations

import json

from . import figure1 as F1
from . import figure1_v13 as V13
from . import figure1_v13c as V13C
from . import figure1_v13d as V13D
from . import figure1_v13e as V13E
from . import figure1_schematic_v13f as SC13F

VERSION = "v13f draft (2026-11-19): v13e with the A shading across the full panel width and smaller D brains"
BR_H_F = 32.0     # brain height (v13e 37.0, v13d 32.0); node discs scale with it; centred on the 33-mm matrix


class Figure1V13f(V13E.Figure1V13e):
    def panel_a(self, fig):
        self.letter(fig, V13.LETTER_X, 1.5, "A")
        p, ne = int(self.nums["p"]), int(self.nums["n_edges"])
        assert ne == p * (p - 1) // 2
        rep = SC13F.draw_panel_a(fig, F1.A_BOX, n_regions=p, n_edges=ne)
        self.report["A"] = rep
        return rep["content_bottom_mm"]

    def draw_binary(self, fig, at, perm, blocks, x0, y0, d, tag, p):
        """Brain vertically centred on its matrix (matrix height V13E.MAT_E); LH / RH labels follow the brain."""
        return super().draw_binary(fig, at, perm, blocks, x0, y0 + (V13E.MAT_E - BR_H_F) / 2.0, d, tag, p)

    def draw(self, out_stem="Figure1_v13f"):
        with V13D.patched(V13, VERSION=VERSION, TOP_TITLE=V13D.TOP_TITLE), V13D.patched(V13E, BR_H=BR_H_F):
            layout, paths, log, pnas, align, chk = V13C.Figure1V13c.draw(self, out_stem)
        rep = json.loads(log.read_text(encoding="utf-8"))
        rep["v13f_changes"] = ["A: shading spans x 0.5-177.5 mm (full panel width); separator drawn on it; D brains 37 -> 32 mm (nodes scaled), centred on the matrices; all else v13e"]
        rep["v13f_shade"] = dict(box=SC13F.SHADE, colour=SC13F.SHADE_COL)
        log.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return layout, paths, log, pnas, align, chk
