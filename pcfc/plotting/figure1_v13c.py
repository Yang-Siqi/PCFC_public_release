"""Figure 1 v13c DRAFT (2026-11-17): v13 with the top-50 edges of panel D drawn on a dorsal brain (author's choice:
brain maps, not a matrix or a ring). Not the manuscript figure.

Everything except the right sub-column of D is v13 (figure1_v13.py, imported read-only): the PR #1 math font, the
italic n / r / G-bar, the B / C grid, the D matrices, r, the descriptors and the tables. The sub-column shows, for each
model, the same 50 edges (largest |G-bar_ij|, sign ignored) as straight lines between the Schaefer-100 parcel
centroids (project ROI table, MNI R / A; the coordinates Fig. 2A uses) on a dorsal view of the brain:

  brain  - the fs_LR 32k midthickness surface (vendored, MNI space; the mesh of the house glass-brain cartoon,
           cartoon.mesh) seen from above, anterior up, LH left; every parcel painted with its Yeo-7 colour mixed
           TINT toward white and shaded with the cartoon's light (soft, coloured, never grey); rendered once as a
           raster (BRAIN_RES MNI mm per pixel) and placed 1:1 in MNI mm, so centroids and surface share coordinates
  edges  - one line per selected edge, model colour (PCFC magenta, Edgewise FC ink), uniform width
  nodes  - only the parcels that carry a selected edge; disc area proportional to the number of selected edges at the
           parcel (the v13b scale: radius DISC_R1_MM * sqrt(n), key 1 / 4 / 12), Yeo-7 colour, white halo, drawn above
           the edges, largest first
The v13 hooks draw_binary / key_binary are overridden to draw the brain and the size key (variant 'brain'). The drawn
edge list is checked against <figures>/Figure1_v13_top50_edges.csv (same 50 per model) and logged.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

from . import figure1_v13 as V13
from .figure1_v13 import S, INK, FS, SUB_W, DISC_R1_MM, EDGE_COL
from . import cartoon as CT

V13.VERSION = "v13c draft (2026-11-17): v13 with the top-50 edges on a dorsal brain"   # in memory only (build log)
BRAIN_RES = 0.25            # MNI mm per pixel of the rendered surface (about 560 dpi at the drawn size)
TINT = 0.76                 # parcel colour = Yeo-7 colour mixed this far toward white
MEDIAL_TINT = 0.80          # medial wall (rarely visible from above): the DMN colour mixed this far toward white
SHADE_LO = 0.74             # Lambert shading floor (1 = flat)
LIGHT = np.array([-0.45, 0.70, 1.0])       # page right, page up, toward the viewer (the cartoon / regions light)
LW_EDGE, ALPHA_EDGE = 0.5, 0.8
HALO_LW = 0.3
PAD = 2.0                   # MNI mm round the brain


def dorsal_brain(net_of_parcel, colour_of_net, res=BRAIN_RES):
    """RGBA raster of the midthickness surface seen from above (anterior up, LH left) with every parcel in its
    lightened Yeo-7 colour, and its extent in MNI mm (R0, R1, A0, A1). Faces painted far to near (painter's
    algorithm on the face's mean height)."""
    M = CT.mesh()
    L = LIGHT / np.linalg.norm(LIGHT)
    medial = S.tint(colour_of_net("Default"), MEDIAL_TINT)
    fill = {}
    polys, cols, height, n_faces = [], [], [], 0
    for h in "LR":
        m = M[h]
        xyz, tri = m["xyz"], m["tri"]
        vn = m["vn"][tri].mean(axis=1)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        lam = np.clip(vn @ L, 0.0, 1.0)                      # dorsal view: page axes = MNI x, y, z
        base = np.empty((len(tri), 3))
        for p in np.unique(m["fparc"]):
            if p not in fill:
                fill[p] = to_rgb(medial if p < 0 else S.tint(colour_of_net(net_of_parcel[p]), TINT))
            base[m["fparc"] == p] = fill[p]
        polys.append(xyz[:, :2][tri])
        cols.append(base * (SHADE_LO + (1.0 - SHADE_LO) * lam)[:, None])
        height.append(xyz[tri][:, :, 2].mean(axis=1))
        n_faces += len(tri)
    polys, cols, height = np.concatenate(polys), np.concatenate(cols), np.concatenate(height)
    o = np.argsort(height, kind="stable")                   # lowest first: the viewer is above
    polys, cols = polys[o], cols[o]
    v = polys.reshape(-1, 2)
    u0, v0 = v.min(axis=0) - PAD
    u1, v1 = v.max(axis=0) + PAD
    nu, nv = int(np.ceil((u1 - u0) / res)), int(np.ceil((v1 - v0) / res))
    ext = (float(u0), float(u0 + nu * res), float(v0), float(v0 + nv * res))
    rgba = np.column_stack([cols, np.ones(len(cols))])

    def draw(ax):
        ax.add_collection(PolyCollection(polys, facecolors=rgba, edgecolors=rgba, linewidths=0.35, antialiaseds=True))

    img = CT.RG._offscreen(ext, (nu, nv), draw)
    info = dict(surface="fs_LR 32k midthickness (vendor/surface_resources), MNI space", view="dorsal, anterior up, LH left",
                faces=int(n_faces), res_mm_per_px=res, size_px=[nu, nv], extent_mm=list(ext), tint_toward_white=TINT,
                shade_floor=SHADE_LO, light=LIGHT.tolist(), medial_wall=medial)
    return img, ext, info


class Figure1V13c(V13.Figure1V13):
    def __init__(self, cfg):
        super().__init__(cfg, "binary")
        self.variant = "brain"
        self._brain = None
        self._maxdeg = {}
        self.drawn = {}

    def brain(self, at):
        if self._brain is None:
            roi = pd.read_csv(self.cfg.roi_order_csv, encoding="utf-8-sig")
            net = roi.network.to_numpy(str)
            img, ext, info = dorsal_brain(net, at.color_of)
            # alignment of the ROI-table centroids with the surface parcels (display check, logged)
            M = CT.mesh()
            cen = np.full((len(roi), 3), np.nan)
            for h in "LR":
                xyz, tri, fp = M[h]["xyz"], M[h]["tri"], M[h]["fparc"]
                for p in np.unique(fp[fp >= 0]):
                    cen[p] = xyz[np.unique(tri[fp == p])].mean(axis=0)
            xy = roi[["R", "A"]].to_numpy(float)
            dist = np.linalg.norm(cen[:, :2] - xy, axis=1)
            alpha = img[..., 3]
            col = np.clip(((xy[:, 0] - ext[0]) / BRAIN_RES).astype(int), 0, img.shape[1] - 1)
            row = np.clip(((ext[3] - xy[:, 1]) / BRAIN_RES).astype(int), 0, img.shape[0] - 1)
            info.update(centroid_vs_surface_parcel_xy_mm=dict(median=float(np.nanmedian(dist)), max=float(np.nanmax(dist))),
                        centroids_inside_silhouette=int(np.sum(alpha[row, col] > 0.5)), n_parcels=len(roi),
                        node_coordinates="ROI table R, A (atlas/roi_order_schaefer100.csv; as Fig. 2A)")
            self._brain = (img, ext, info, xy)
        return self._brain

    def draw_binary(self, fig, at, perm, blocks, x0, y0, d, tag, p):
        """v13c: the dorsal brain with the selected edges (replaces the v13 binary matrix)."""
        img, ext, binfo, xy = self.brain(at)
        h_b = SUB_W
        w_b = h_b * (ext[1] - ext[0]) / (ext[3] - ext[2])
        bx = x0 + (SUB_W - w_b) / 2.0
        ax = S.ax_mm(fig, bx, y0, w_b, h_b)
        ax.imshow(img, extent=ext, origin="upper", interpolation="antialiased", zorder=1)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        S.frame_axes(ax, on=False)
        ax.patch.set_alpha(0.0)
        ax.set_gid(f"D_{tag}_top50_brain")
        col = EDGE_COL[tag]
        pairs = []
        for a, b in zip(d["i"], d["j"]):
            ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color=col, lw=LW_EDGE, alpha=ALPHA_EDGE,
                    solid_capstyle="round", zorder=3, clip_on=False)
            pairs.append((int(min(a, b)) + 1, int(max(a, b)) + 1))
        deg = d["deg"]
        act = np.flatnonzero(deg > 0)
        act = act[np.argsort(-deg[act], kind="stable")]       # largest first, small discs on top
        d_pt = 2.0 * DISC_R1_MM * np.sqrt(deg[act]) * 72.0 / 25.4
        ax.scatter(xy[act, 0], xy[act, 1], s=d_pt ** 2, c=[at.color_of(n) for n in at.networks[act]],
                   edgecolors="white", linewidths=HALO_LW, zorder=4, clip_on=False)
        mm_per_unit = w_b / (ext[1] - ext[0])
        for hh, sgn in (("LH", -1.0), ("RH", 1.0)):
            xc = bx + (sgn * 35.0 - ext[0]) * mm_per_unit       # over each hemisphere (|R| = 35 mm)
            self.tx(fig, xc, y0 - 2.85, hh, ha="center", fontsize=FS, gid=f"D_{tag}_brain_{hh}")
        self.drawn[tag] = sorted(pairs)
        self._maxdeg[tag] = int(deg.max())
        return dict(kind="dorsal brain", brain=binfo, box_mm=[round(bx, 3), y0, round(w_b, 3), h_b],
                    n_edges_drawn=len(pairs), n_nodes_drawn=int(len(act)), edge_lw_pt=LW_EDGE, edge_alpha=ALPHA_EDGE,
                    edge_colour=col, node_colour="Yeo-7 network (house LUT)",
                    node_disc_diameter_mm=dict(per_sqrt_edge=2.0 * DISC_R1_MM, max=float(2.0 * DISC_R1_MM * np.sqrt(deg.max()))))

    def key_binary(self, fig, x_c, y0):
        """v13c: the disc-size key of v13b (white discs, ink rim) in place of the binary-matrix key."""
        vals = sorted({1, *self._maxdeg.values()})
        return self.key_ring(fig, x_c, y0 - 2.0, vals)

    def check_drawn(self, edges_csv):
        """The drawn edges vs the v13 top-50 list (1-based parcel pairs)."""
        ref = pd.read_csv(edges_csv)
        out = dict(reference=str(edges_csv))
        for tag, pairs in self.drawn.items():
            r = ref[ref.model == tag]
            want = sorted((int(min(a, b)), int(max(a, b))) for a, b in zip(r.node_i, r.node_j))
            out[tag] = dict(n_drawn=len(pairs), n_listed=len(want), n_distinct_drawn=len(set(pairs)),
                            identical=pairs == want)
        return out

    def draw(self, out_stem="Figure1_v13c"):
        layout, paths, log, pnas, align = super().draw(out_stem)
        chk = self.check_drawn(self.cfg.previous_dir / "Figure1_v13_top50_edges.csv")
        rep = json.loads(log.read_text(encoding="utf-8"))
        rep["drawn_edges_check"] = chk
        log.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        assert all(chk[t]["identical"] for t in ("PCFC", "EdgewiseFC")), chk
        return layout, paths, log, pnas, align, chk
