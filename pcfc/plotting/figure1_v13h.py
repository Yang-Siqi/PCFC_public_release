"""Figure 1 v13h (2026-11-28): v13f with the panel-D brain SURFACE in white (author's correction of v13g: "change
only the brain surface to white, no network tint"). Every parcel and the medial wall get white as base colour; the
v13c Lambert shading (floor v13c.SHADE_LO) is kept so the white brain keeps its relief against the white page.
Node discs (Yeo-7 colours, white halo), node size rule, positions, edges, labels and everything else are v13f.
v13f / v13d / v13c are imported read-only."""
from __future__ import annotations

import json

from . import figure1_v13c as V13C
from . import figure1_v13d as V13D
from . import figure1_v13f as V13F

VERSION = "v13h (2026-11-28): v13f with a white (shaded) D brain surface; nodes, edges and all else v13f"
SURF = "#FFFFFF"


class Figure1V13h(V13F.Figure1V13f):
    def brain(self, at):
        if self._brain is None:
            orig = V13C.dorsal_brain

            def white_brain(net, _colour_of, res=V13C.BRAIN_RES):
                img, ext, info = orig(net, lambda _n: SURF, res)
                info["v13h_surface"] = f"all parcels and medial wall {SURF}, v13c shading floor {V13C.SHADE_LO}"
                return img, ext, info

            with V13D.patched(V13C, dorsal_brain=white_brain):
                super().brain(at)
        return self._brain

    def draw(self, out_stem="Figure1_v13h"):
        with V13D.patched(V13F, VERSION=VERSION):
            layout, paths, log, pnas, align, chk = super().draw(out_stem)
        rep = json.loads(log.read_text(encoding="utf-8"))
        rep["version"] = VERSION
        rep["v13h_changes"] = ["D brains: surface base colour white (no network tint), v13c shading kept; node discs "
                               "(Yeo-7), sizes, positions, edges and everything else as v13f"]
        log.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return layout, paths, log, pnas, align, chk
