"""Panel b region cartoons of Figure 2: one module = the two published modules, bodies verbatim.

Port of  fig2_edges_to_patterns/v4/code/cartoon_lib_v4.py   (glass brain from the fs_LR 32k midthickness meshes,
         parcel layers, compositing, callout search, GroupBlock drawing; brainfig.regions style)
and      fig2_edges_to_patterns/v4/code/fig2b_cartoon_v4_named.py   (labelled-parcel colouring, the 2 x 2 layout).
Changes: the sci-figures path, the midthickness mesh folder and the dlabel are the vendored files
(pcfc.plotting.common.SURFACE_RESOURCES; vendor/sci-figures/assets/wb/ dlabel, sha256-identical to the one the
original read; network colours from vendor/sci-figures/assets/atlas/schaefer100_7net/network_colors.json);
`load_tables()` (which read the published CSVs) is replaced by `check_tables(sm, cg, cl)` and `build_groups` takes the
three tables (v2_set_membership_nodes, cartoon_groups, average_loading) as arguments.  Everything else is the
original code (CL.<name> references of the second module are now module-level names; its VIEWS tuple is renamed
GROUP_VIEWS because the library part defines VIEWS as the view geometry).

v9 (2026-11-09, the author's annotations of Fig. 2B; v8 module archived in <authors archive>):
only the six named (strongest) regions of an assembly are painted, opaque, in their Yeo-7 colour; every other region,
in the assembly or not, is left as glass (no pale tint, no outline); the glass is cleaner (lighter x-ray texture, a
thinner veil over the regions) and the regions are shaded less (less grey); region labels carry the short name only
(no percentage); titles read "v_max assembly A: right DMN"; text at the PNAS sizes (labels 6.5 pt, titles 7 pt bold).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from pcfc.plotting.common import S, regions as RG, surface as BS, SURFACE_RESOURCES, VENDOR_ROOT
from pcfc.plotting import pnas_style as P

DLABEL = Path(BS.DEFAULT_DLABEL)                       # vendor/sci-figures/assets/wb/Schaefer2018_100Parcels_7Networks_order.dlabel.nii
MID = {h: Path(SURFACE_RESOURCES) / f"tpl-fsLR_den-32k_hemi-{h}_midthickness.surf.gii" for h in "LR"}
NETWORK_COLOURS_JSON = VENDOR_ROOT / "sci-figures" / "assets" / "atlas" / "schaefer100_7net" / "network_colors.json"


def _no_download(*a, **k):
    raise RuntimeError("Harvard-Oxford access is disabled in this project (no downloads); "
                       "the cartoon uses the Schaefer-100 surface parcels only")


RG._harvard_oxford = _no_download          # the template's only network entry points
RG.grid = _no_download


def _math_rc():
    """RG.math_rc with the Figure 2 subscript factor (0.92: 6-pt labels keep >= 5.5-pt subscripts)."""
    import matplotlib.pyplot as plt
    import matplotlib._mathtext as _mt
    plt.rcParams.update(RG.MATH_RC)
    _mt.SHRINK_FACTOR = 0.92
    _mt.GROW_FACTOR = 1.0 / 0.92


RG.math_rc = _math_rc

# view = (hemispheres, page right, page up, toward the viewer) in MNI axes
VIEWS = {
    "L_lateral": (("L",), (0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)),
    "R_lateral": (("R",), (0., 1., 0.), (0., 0., 1.), (1., 0., 0.)),
    "dorsal": (("L", "R"), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
    "L_medial": (("L",), (0., 1., 0.), (0., 0., 1.), (1., 0., 0.)),
    "R_medial": (("R",), (0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)),
}
PAD = 2.0                 # MNI mm round the silhouette

# look: the template's values, two of them retuned for a folded midthickness mesh (recorded in ROUNDS.md)
LOOK = dict(xray_alpha=RG.XRAY_ALPHA, xray_power=RG.XRAY_POWER, veil=RG.VEIL, normal_smooth=12,
            alpha_lo=0.16, alpha_hi=0.93, alpha_gamma=0.75, ramp_lo=0.10, lw_parcel=0.25, lw_named=0.6,
            outline_min_pct=0.5)
# v9: cleaner glass and less grey regions (v8 values in brackets): x-ray texture 0.075 (0.11), veil over the regions
# 0.12 (0.40), shading floor 0.84 (0.60), glint 0.08 (0.22), named regions opaque 1.0 (0.93), outline 35 % toward
# black (45 %)
LOOK.update(xray_alpha=0.075, veil=0.12, shade_lo=0.84, glint=0.08, alpha_hi=1.0, named_line_shade=0.35)


# ------------------------------------------------------------------ mesh + parcels
@lru_cache(maxsize=1)
def mesh() -> dict:
    """{'L': dict(xyz, tri, fparc, fn_unit, vn_smooth), 'R': ...}; fparc = parcel row 0..99 or -1."""
    import logging
    import nibabel as nib
    logging.getLogger("nibabel").setLevel(logging.ERROR)
    parcels, n = BS._vertex_parcels(str(DLABEL))
    assert n == 100
    out = {}
    for h in "LR":
        g = nib.load(str(MID[h]))
        xyz = np.asarray(g.agg_data("pointset"), float)
        tri = np.asarray(g.agg_data("triangle"), np.int64)
        lab = parcels[h][tri]                                     # (F, 3)
        fp = np.where(lab[:, 1] == lab[:, 2], lab[:, 1], lab[:, 0])   # majority of three (first if all differ)
        fn = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
        fu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        vn = np.zeros_like(xyz)
        for k in range(3):
            np.add.at(vn, tri[:, k], fu)
        # smoothed vertex normals: a softer, cartoon-like shading of the folds (display only)
        import scipy.sparse as sp
        r = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
        c = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
        A = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(len(xyz), len(xyz))).tocsr()
        A.data[:] = 1.0
        A = A + sp.identity(len(xyz), format="csr")
        deg = np.asarray(A.sum(axis=1)).ravel()
        for _ in range(LOOK["normal_smooth"]):
            vn = (A @ vn) / deg[:, None]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        out[h] = dict(xyz=xyz, tri=tri, fparc=fp, fu=fu, vn=vn)
    return out


def parcel_hemi(p: int) -> str:
    return "L" if p < 50 else "R"


# ------------------------------------------------------------------ glass
def _proj(xyz, view):
    _, right, up, toward = VIEWS[view]
    return xyz @ np.asarray(right), xyz @ np.asarray(up), -(xyz @ np.asarray(toward))   # u, v, depth (larger = farther)


@lru_cache(maxsize=8)
def glass_view(view: str, res: float) -> dict:
    """The glass brain of a view on a grid of `res` MNI mm per pixel, in the format of RG.glass_view."""
    import matplotlib
    from matplotlib.collections import PolyCollection
    from scipy import ndimage as ndi
    from skimage import measure
    hemis, right, up, toward = VIEWS[view]
    M = mesh()
    uvs, tris, graz = [], [], []
    for h in hemis:
        u, v, _ = _proj(M[h]["xyz"], view)
        uv = np.column_stack([u, v])
        uvs.append(uv)
        tris.append(uv[M[h]["tri"]])
        graz.append((1.0 - np.abs(M[h]["fu"] @ np.asarray(toward))) ** LOOK["xray_power"])
    allv = np.vstack(uvs)
    u0, v0 = allv.min(axis=0) - PAD
    u1, v1 = allv.max(axis=0) + PAD
    nu, nv = int(np.ceil((u1 - u0) / res)), int(np.ceil((v1 - v0) / res))
    extent = (float(u0), float(u0 + nu * res), float(v0), float(v0 + nv * res))
    tris = np.concatenate(tris)
    graz = np.concatenate(graz)

    def xray(ax):
        rgba = np.zeros((len(tris), 4))
        rgba[:, :3] = matplotlib.colors.to_rgb(RG.XRAY_INK)
        rgba[:, 3] = np.clip(LOOK["xray_alpha"] * graz, 0.0, 1.0)
        ax.add_collection(PolyCollection(tris, facecolors=rgba, edgecolors="none", linewidths=0, antialiaseds=False))

    def body(ax):
        ax.add_collection(PolyCollection(tris, facecolors="k", edgecolors="k", linewidths=0.25, antialiaseds=True))

    xr = RG._offscreen(extent, (nu, nv), xray)
    sil = ndi.gaussian_filter(RG._offscreen(extent, (nu, nv), body)[..., 3], 0.6)
    inside = sil > 0.5
    cols_any = inside.any(axis=0)
    top = np.where(cols_any, np.argmax(inside, axis=0), nv)
    bottom = np.where(cols_any, nv - 1 - np.argmax(inside[::-1], axis=0), -1)
    contours = []
    for cc in measure.find_contours(np.pad(sil, 1), 0.5):
        if len(cc) > 40:
            cc = cc - 1.0
            contours.append(np.column_stack([extent[0] + (cc[:, 1] + 0.5) * res, extent[3] - (cc[:, 0] + 0.5) * res]))
    return {"view": view, "res": res, "extent": extent, "size": (nu, nv), "xray": xr, "silhouette": sil,
            "top": top, "bottom": bottom, "contours": contours}


# ------------------------------------------------------------------ one parcel in one view
_LAYER = {}


def parcel_layer(p: int, view: str, res: float):
    """(row0, col0, depth, coverage, light) crop of parcel p on the view grid, or None if p is not in
    the view's hemispheres.  Painter's algorithm in an offscreen canvas, each face coloured by its
    index (antialiasing off), so every pixel knows its front-most face of this parcel."""
    key = (p, view, res)
    if key in _LAYER:
        return _LAYER[key]
    hemis, right, up, toward = VIEWS[view]
    h = parcel_hemi(p)
    if h not in hemis:
        _LAYER[key] = None
        return None
    from matplotlib.collections import PolyCollection
    from scipy import ndimage as ndi
    gv = glass_view(view, res)
    M = mesh()[h]
    sel = np.nonzero(M["fparc"] == p)[0]
    u, v, d = _proj(M["xyz"], view)
    tri = M["tri"][sel]
    fd = d[tri].mean(axis=1)
    order = np.argsort(-fd, kind="stable")                 # far first, near last
    tri, sel, fd = tri[order], sel[order], fd[order]
    e = gv["extent"]
    pu, pv = u[tri], v[tri]
    c0 = max(int(np.floor((pu.min() - e[0]) / res)) - 3, 0)
    c1 = min(int(np.ceil((pu.max() - e[0]) / res)) + 3, gv["size"][0])
    r0 = max(int(np.floor((e[3] - pv.max()) / res)) - 3, 0)
    r1 = min(int(np.ceil((e[3] - pv.min()) / res)) + 3, gv["size"][1])
    sub = (e[0] + c0 * res, e[0] + c1 * res, e[3] - r1 * res, e[3] - r0 * res)
    idx = np.arange(1, len(tri) + 1)
    cols = np.column_stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255]) / 255.0
    polys = np.stack([pu, pv], axis=-1)

    def draw(ax):
        ax.add_collection(PolyCollection(polys, facecolors=np.column_stack([cols, np.ones(len(cols))]),
                                         edgecolors="none", linewidths=0, antialiaseds=False))

    buf = RG._offscreen(sub, (c1 - c0, r1 - r0), draw)
    rgb = np.rint(buf[..., :3] * 255).astype(np.int64)
    fid = (rgb[..., 0] << 16) + (rgb[..., 1] << 8) + rgb[..., 2]
    hit = (buf[..., 3] > 0.5) & (fid > 0) & (fid <= len(tri))
    # pin-holes between triangles: close, then take the nearest face
    closed = ndi.binary_closing(hit, iterations=1) | hit
    if (closed & ~hit).any():
        _, (ii, jj) = ndi.distance_transform_edt(~hit, return_indices=True)
        fid = np.where(hit, fid, fid[ii, jj])
    hit = closed
    f = np.clip(fid - 1, 0, len(tri) - 1)
    depth = np.where(hit, fd[f], np.inf).astype(np.float32)
    vn = M["vn"][tri].mean(axis=1)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    n_page = np.column_stack([vn @ np.asarray(right), vn @ np.asarray(up), vn @ np.asarray(toward)])
    L = np.array([-RG.LIGHT[0], RG.LIGHT[1], 1.0])          # light from the page's upper left, toward the viewer
    L /= np.linalg.norm(L)
    lam_f = np.clip(n_page @ L, 0.0, 1.0)
    light = np.where(hit, lam_f[f], 0.0).astype(np.float32)
    cov = ndi.gaussian_filter(hit.astype(np.float32), 0.7)
    cov = np.where(hit, np.maximum(cov, 0.5), cov * 0.0)   # soft inside the edge only
    out = (r0, c0, depth, cov.astype(np.float32), light)
    _LAYER[key] = out
    return out


def full_layer(layer, gv):
    nu, nv = gv["size"]
    D = np.full((nv, nu), np.inf, np.float32)
    C = np.zeros((nv, nu), np.float32)
    Lm = np.zeros((nv, nu), np.float32)
    r0, c0, d, c, l = layer
    D[r0:r0 + d.shape[0], c0:c0 + d.shape[1]] = d
    C[r0:r0 + d.shape[0], c0:c0 + d.shape[1]] = c
    Lm[r0:r0 + d.shape[0], c0:c0 + d.shape[1]] = l
    return D, C, Lm


def compose(gv: dict, layers: list, fills: list, alphas: list, n_main: int | None = None):
    """RG.compose_view with an opacity per parcel (strong parcels solid, weak ones see-through).
    v4: the first `n_main` layers are the set's parcels; `vis` (front-most) is decided among them only."""
    n_main = len(layers) if n_main is None else n_main
    from matplotlib.colors import to_rgb
    nu, nv = gv["size"]
    img = np.zeros((nv, nu, 4), np.float32)
    img[..., :3] = to_rgb(RG.GLASS_FILL)
    img[..., 3] = np.clip(gv["silhouette"], 0, 1)
    img = RG._over(img, gv["xray"])
    vis, full = [], []
    if layers:
        D = np.stack([l[0] for l in layers])
        C = np.stack([RG._smoothstep(l[1]) for l in layers])
        Lm = np.stack([l[2] for l in layers])
        base = np.array([to_rgb(c) for c in fills], np.float32)[:, None, None, :]
        shade = (LOOK["shade_lo"] + (1.0 - LOOK["shade_lo"]) * Lm)[..., None]
        rgb = base * shade + (1.0 - shade) * 0.15 * base
        glint = (np.clip(Lm - 0.86, 0.0, None) / 0.14 * LOOK["glint"])[..., None]
        rgb = rgb * (1.0 - glint) + glint
        a = C * np.asarray(alphas, np.float32)[:, None, None] * np.isfinite(D)
        order = np.argsort(D, axis=0, kind="stable")
        acc, T = np.zeros((nv, nu, 3), np.float32), np.ones((nv, nu), np.float32)
        for k in range(len(layers)):
            idx = order[k]
            ak = np.take_along_axis(a, idx[None], 0)[0]
            ck = np.take_along_axis(rgb, idx[None, ..., None], 0)[0]
            acc += (T * ak)[..., None] * ck
            T *= 1.0 - ak
        A = 1.0 - T
        layer = np.concatenate([acc / np.maximum(A[..., None], 1e-6), A[..., None]], -1)
        img = RG._over(img, layer)
        front = np.argsort(D[:n_main], axis=0, kind="stable")[0] if n_main else None
        for r in range(n_main):
            own = (C[r] > 0.5) & np.isfinite(D[r])
            full.append(own)
            vis.append(own & (front == r))
    veil = gv["xray"].copy()
    veil[..., 3] *= LOOK["veil"]
    img = RG._over(img, veil)
    return np.clip(img, 0.0, 1.0), vis, full


# ------------------------------------------------------------------ a group: three views, callouts
@dataclass
class Callout:
    node: int                 # 1-based project node
    text: str
    pct: float
    net_colour: str
    view: str
    anchor: tuple             # (u, v) view mm
    lane: str
    hidden: bool
    w: float = 0.0
    h: float = 0.0
    x: float = 0.0            # group mm, box left
    y: float = 0.0            # group mm, box top
    gxy: tuple = (0.0, 0.0)   # anchor in group mm


@dataclass
class GroupPlan:
    title: str
    colour: str
    views: list
    images: dict = field(default_factory=dict)
    vis: dict = field(default_factory=dict)
    full: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)        # view -> list of parcel rows drawn (0-based)
    fills: dict = field(default_factory=dict)
    callouts: list = field(default_factory=list)
    log: dict = field(default_factory=dict)
    pct: object = None


def ramp_colour(cmap, pct, vmax_pct):
    t = float(np.clip(pct / vmax_pct, 0.0, 1.0))
    return cmap(LOOK["ramp_lo"] + (1.0 - LOOK["ramp_lo"]) * t), t


def plan_group(title, colour, fill_fn, set_nodes, pct, named, views, res, vmax_pct, net_colour, short, brain_h=15.0,
               hidden_mm2=0.75, others=(), other_fill="#C9CDD1", other_alpha=0.0):
    """set_nodes: 0-based parcel rows of the set; pct: (100,) share of v^2 (%); named: 0-based rows to label.
    v4: fill_fn(p) -> (hex colour, t in 0..1) per parcel of the set (opacity follows t as in v2);
    others: parcels outside the set, painted `other_fill` at opacity `other_alpha` (0 = not painted)."""
    gp = GroupPlan(title, colour, list(views))
    gp.pct = np.asarray(pct, float)
    for vw in views:
        gv = glass_view(vw, res)
        rows, layers, fills, alphas = [], [], [], []
        for p in set_nodes:
            lay = parcel_layer(int(p), vw, res)
            if lay is None:
                continue
            c, t = fill_fn(int(p))
            rows.append(int(p))
            layers.append(full_layer(lay, gv))
            fills.append(c)
            alphas.append(LOOK["alpha_lo"] + (LOOK["alpha_hi"] - LOOK["alpha_lo"]) * t ** LOOK["alpha_gamma"])
        n_main = len(layers)
        if other_alpha > 0:
            for p in others:
                lay = parcel_layer(int(p), vw, res)
                if lay is None:
                    continue
                layers.append(full_layer(lay, gv))
                fills.append(other_fill)
                alphas.append(other_alpha)
        img, vis, full = compose(gv, layers, fills, alphas, n_main=n_main)
        gp.images[vw], gp.vis[vw], gp.full[vw], gp.nodes[vw], gp.fills[vw] = img, vis, full, rows, fills
    # callout options: every view where the parcel is front-most over >= 35 % of its best view, x both lanes
    vis_px = {}
    for p in named:
        cnt = {vw: int(gp.vis[vw][gp.nodes[vw].index(p)].sum()) for vw in views if p in gp.nodes[vw]}
        vis_px[p] = cnt
        best = max(cnt.values())
        # printed front-most area per view (mm2): every view is drawn brain_h mm tall
        area = {vw: n * (res * brain_h / (glass_view(vw, res)["extent"][3] - glass_view(vw, res)["extent"][2])) ** 2
                for vw, n in cnt.items()}
        hidden_all = max(area.values()) < hidden_mm2
        gp.log.setdefault("visible_mm2", {})[str(p + 1)] = {k: round(v, 2) for k, v in area.items()}
        opts = []
        for vw, n in cnt.items():
            if not hidden_all and n < 0.35 * best:
                continue
            k = gp.nodes[vw].index(p)
            gv = glass_view(vw, res)
            for lane in ("top", "bottom"):
                anchor, _, hidden = RG._anchor(gp.vis[vw][k], gp.full[vw][k], gv, lane, ())
                opts.append((vw, lane, anchor, bool(hidden)))
        c = Callout(p + 1, short[p] + ("†" if hidden_all else ""), float(pct[p]), net_colour[p],
                    opts[0][0], opts[0][2], opts[0][1], hidden_all)
        c.options = opts
        gp.callouts.append(c)
    gp.log["visible_px_per_view"] = {str(p + 1): v for p, v in vis_px.items()}
    return gp


def _segments_cross(a, b, c, d) -> bool:
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return (orient(a, b, c) * orient(a, b, d) < 0) and (orient(c, d, a) * orient(c, d, b) < 0)


class GroupBlock:
    """One group: the title and the top lane share the first line, the views in a row, the bottom lane.

    Callouts: every combination of (view, lane) per named parcel is tried; a combination is kept if both
    lanes fit, and the kept one with no crossing leaders and the least cost (leader length, a leader
    running over another view, anchor dots closer than 3 mm) is drawn."""

    TEXT_PT = P.PT_TICK         # v9: 6.5 pt region labels (v8: 5.5 pt)
    TITLE_PT = 7.0              # v9: 7 pt bold titles (v8: 6 pt); the subscript prints at 0.92 x 7 = 6.4 pt
    SW = 1.6            # Yeo-7 swatch (mm)
    PADX, PADY = 0.7, 0.42
    LANE_GAP = 1.0
    LEAD_GAP = 1.0      # box -> brain row

    def __init__(self, gp: GroupPlan, width: float, brain_h: float, gap: float, res: float, mathtitle: str):
        self.gp, self.w, self.bh, self.gap, self.res, self.mathtitle = gp, width, brain_h, gap, res, mathtitle
        self.place = {}
        tot = 0.0
        for vw in gp.views:
            e = glass_view(vw, res)["extent"]
            tot += brain_h * (e[1] - e[0]) / (e[3] - e[2])
        tot += gap * (len(gp.views) - 1)
        x = (width - tot) / 2.0
        tw, th = RG.measure(mathtitle, self.TITLE_PT, "bold")
        self.title_wh = (tw, th)
        _, bth = RG.measure("Ag", self.TEXT_PT)
        self.box_h = bth + 2 * self.PADY
        self.line_h = max(th + 0.64, self.box_h)
        self.top_y = self.line_h + self.LEAD_GAP                     # brain row top
        for vw in gp.views:
            e = glass_view(vw, res)["extent"]
            wv = brain_h * (e[1] - e[0]) / (e[3] - e[2])
            self.place[vw] = (x, self.top_y, wv, brain_h, brain_h / (e[3] - e[2]))
            x += wv + gap
        self.h = self.top_y + brain_h + self.LEAD_GAP + self.box_h
        self.title_end = 0.9 + tw + 2 * RG.BOX_PAD[0] + 1.2
        self._layout()

    def _gxy(self, view, anchor):
        x0, y0, wv, hv, k = self.place[view]
        e = glass_view(view, self.res)["extent"]
        return (x0 + (anchor[0] - e[0]) * k, y0 + (e[3] - anchor[1]) * k)

    def _layout(self):
        import itertools
        cs = self.gp.callouts
        for c in cs:
            tw, _ = RG.measure(c.text, self.TEXT_PT)              # v9: the short name only (v8: name + share %)
            c.w = self.PADX * 2 + self.SW + 0.6 + tw
            c.h = self.box_h
        bounds = {"top": (self.title_end, self.w), "bottom": (0.0, self.w)}
        ys = {"top": (self.line_h - self.box_h) / 2.0, "bottom": self.top_y + self.bh + self.LEAD_GAP}
        spans = {vw: (p[0], p[0] + p[2]) for vw, p in self.place.items()}
        best = None
        self._ctx = (bounds, ys, spans)
        for combo in itertools.product(*[range(len(c.options)) for c in cs]):
            r = self._evaluate(combo, bounds, ys, spans)
            if r is not None and (best is None or r[0] < best[0]):
                best = r
        if best is None:
            raise RuntimeError(f"{self.gp.title}: the callouts do not fit in two lanes of {self.w:.1f} mm")
        self.cost, self.crossings, boxes = best
        for c, xl, ln, a, g, vw in boxes:
            c.x, c.lane, c.view, c.gxy = xl, ln, vw, g
            c.y = ys[ln]
            c.lead = (a, g)

    def _evaluate(self, combo, bounds, ys, spans):
        cs = self.gp.callouts
        if True:
            lanes = {"top": [], "bottom": []}
            for c, k in zip(cs, combo):
                vw, lane, anc, _ = c.options[k]
                lanes[lane].append((c, self._gxy(vw, anc), vw))
            ok = True
            boxes = []
            for ln, items in lanes.items():
                lo, hi = bounds[ln]
                if not items:
                    continue
                items.sort(key=lambda t: t[1][0])
                left = RG._pack([g[0] for _, g, _ in items], [c.w for c, _, _ in items], lo, hi, self.LANE_GAP)
                if left is None:
                    ok = False
                    break
                for (c, g, vw), xl in zip(items, left):
                    lx = float(np.clip(g[0], xl + 0.9, xl + c.w - 0.9))
                    ly = ys[ln] + (c.h if ln == "top" else 0.0)
                    boxes.append((c, xl, ln, (lx, ly), g, vw))
            if not ok:
                return None
            cost = 0.0
            for (_, _, _, a, g, vw) in boxes:
                cost += float(np.hypot(a[0] - g[0], a[1] - g[1])) + 1.5 * abs(a[0] - g[0])
                lo_x, hi_x = min(a[0], g[0]), max(a[0], g[0])
                for v2, (s0, s1) in spans.items():           # a leader that runs over another view
                    if v2 != vw and min(hi_x, s1) - max(lo_x, s0) > 0.5:
                        cost += 12.0
            n_cross = 0
            tt = np.linspace(0.04, 1.0, 24)
            for i in range(len(boxes)):                      # a leader passing within 0.6 mm of another box
                (ax_, ay_), (gx_, gy_) = boxes[i][3], boxes[i][4]
                px, py = ax_ + (gx_ - ax_) * tt, ay_ + (gy_ - ay_) * tt
                for j in range(len(boxes)):
                    if i == j:
                        continue
                    cj, xj, lnj = boxes[j][0], boxes[j][1], boxes[j][2]
                    yj = ys[lnj]
                    if np.any((px > xj - 0.6) & (px < xj + cj.w + 0.6) & (py > yj - 0.6) & (py < yj + cj.h + 0.6)):
                        cost += 60.0
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if _segments_cross(boxes[i][3], boxes[i][4], boxes[j][3], boxes[j][4]):
                        n_cross += 1
                    d = np.hypot(boxes[i][4][0] - boxes[j][4][0], boxes[i][4][1] - boxes[j][4][1])
                    if d < 3.0:
                        cost += 8.0 * (3.0 - d)
            cost += 200.0 * n_cross
            return cost, n_cross, boxes

    def leader(self, c: Callout):
        return c.lead

    # ---- drawing (page mm; y from the top)
    def draw(self, fig, X: float, Y: float, view_letters: bool = False):
        mathtitle = self.mathtitle
        from matplotlib.patches import FancyBboxPatch
        from matplotlib.colors import to_rgb
        gp = self.gp
        named = {c.node - 1 for c in gp.callouts}
        for vw in gp.views:
            x0, y0, wv, hv, k = self.place[vw]
            gv = glass_view(vw, self.res)
            e = gv["extent"]
            ax = S.ax_mm(fig, X + x0, Y + y0, wv, hv)
            ax.imshow(gp.images[vw], extent=e, origin="upper", interpolation="bilinear", zorder=1)
            for cc in gv["contours"]:
                ax.plot(cc[:, 0], cc[:, 1], color=S.BRAIN_OUTLINE, lw=RG.LW_SILHOUETTE, zorder=2, solid_joinstyle="round")
            rows = gp.nodes[vw]
            for k_, p in enumerate(rows):
                vis = gp.vis[vw][k_]
                if vis.sum() < 4:
                    continue
                fc = gp.fills[vw][k_]
                if p in named:
                    lc, lw = S.shade(fc, LOOK["named_line_shade"]), LOOK["lw_named"]   # dark shade of its own fill
                elif gp.pct[p] < LOOK["outline_min_pct"]:
                    continue
                else:
                    lc, lw = S.shade(fc, 0.2), LOOK["lw_parcel"]
                for cc in RG._contours(vis, gv, smooth=2, min_len=10):
                    ax.plot(cc[:, 0], cc[:, 1], color=lc, lw=lw, zorder=3 if p not in named else 3.5,
                            solid_joinstyle="round")
            # a named parcel hidden behind nearer ones (dagger): its whole outline dotted, as in the template
            for c in gp.callouts:
                if c.hidden and c.view == vw and (c.node - 1) in rows:
                    full = gp.full[vw][rows.index(c.node - 1)]
                    for cc in RG._contours(full, gv, smooth=2, min_len=10):
                        ax.plot(cc[:, 0], cc[:, 1], color=S.shade(gp.fills[vw][rows.index(c.node - 1)],
                                                                  LOOK["named_line_shade"]),
                                lw=LOOK["lw_named"],
                                ls=(0, (1.0, 1.2)), zorder=3.6, dash_joinstyle="round")
            ax.set_xlim(e[0], e[1])
            ax.set_ylim(e[2], e[3])
            ax.set_aspect("auto")
            ax.axis("off")
        ov = S.ax_mm(fig, X, Y, self.w, self.h)
        ov.set_xlim(0, self.w)
        ov.set_ylim(self.h, 0)
        ov.axis("off")
        ov.patch.set_alpha(0.0)
        ov.set_zorder(10)
        # title (template style: bold, white box framed in the set colour)
        tw, th = self.title_wh
        ov.text(0.9 + RG.BOX_PAD[0], self.line_h / 2.0, mathtitle, fontsize=self.TITLE_PT, fontweight="bold", ha="left",
                va="center", color=S.INK, zorder=6)
        ov.add_patch(FancyBboxPatch((0.9, self.line_h / 2.0 - th / 2.0 - 0.32), tw + 2 * RG.BOX_PAD[0],
                                    th + 0.64, boxstyle="round,pad=0,rounding_size=0.7", fc="white", ec=gp.colour,
                                    lw=RG.LW_TITLE_BOX, zorder=5, clip_on=False))
        for c in gp.callouts:
            ov.add_patch(FancyBboxPatch((c.x, c.y), c.w, c.h, boxstyle="round,pad=0,rounding_size=0.5", fc="white",
                                        ec=gp.colour, lw=RG.LW_BOX, zorder=5, clip_on=False))
            sx = c.x + self.PADX
            ov.add_patch(FancyBboxPatch((sx, c.y + (c.h - self.SW) / 2.0), self.SW, self.SW,
                                        boxstyle="square,pad=0", fc=c.net_colour, ec="none", zorder=6, clip_on=False))
            ov.text(sx + self.SW + 0.6, c.y + c.h / 2.0, c.text, fontsize=self.TEXT_PT, ha="left", va="center",
                    color=S.INK, zorder=6)
            (lx, ly), (axx, ayy) = self.leader(c)
            ov.plot([lx, axx], [ly, ayy], color=S.INK, lw=RG.LW_LEADER, zorder=7, clip_on=False, solid_capstyle="butt")
            ov.plot([axx], [ayy], marker="o", ms=RG.LEADER_DOT, mfc=S.INK, mec="white", mew=0.3, ls="none", zorder=7.5,
                    clip_on=False)
        return ov


# ====================================================================== labelled-parcel layer (fig2b_cartoon_v4_named.py)
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NET_LABEL = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN", "Limbic": "LIM",
             "Cont": "FPN", "Default": "DMN"}
NET_COLOUR = json.loads(NETWORK_COLOURS_JSON.read_text())
# reading order of the 2 x 2 layout: row 0 = set A (v_max, v_min), row 1 = set B (v_max, v_min)
GROUPS = [("max", "A"), ("min", "A"), ("max", "B"), ("min", "B")]
GROUP_VIEWS = ("L_lateral", "dorsal", "R_lateral")   # renamed, see the module docstring
VMAX_PCT = 10.0          # one intensity range for all four groups: 0-10 % of the direction's v^2 (max 9.93 %)
N_NAMED = 6
HIDDEN_MM2 = 0.75
BRAIN_H = 16.5
GREY0 = S.NAN_GREY       # intensity 0 of every network ramp (#D5D8DB)
OTHER_FILL = "#C9CDD1"   # parcels outside the set (light grey solid)
OTHER_ALPHA = 0.16
GAMMA = 0.8              # colour mix exponent: share 2.5 % of v^2 is already 33 % of the way to the network colour
TINT = 0.90              # block background = set colour mixed 90 % toward white
SET_COLOUR = {"A": S.SIGN_POS, "B": S.SIGN_NEG}
# labelled-parcel colouring (this copy)
PALE_BASE = "#D3D6D9"                      # light grey of the rest of the set
PALE_CAST = 0.30                           # share of the set colour mixed into it (a slight brick / steel cast)
PALE = {st: S.mix(PALE_BASE, SET_COLOUR[st], PALE_CAST) for st in SET_COLOUR}
NAMED_ALPHA = LOOK["alpha_hi"]          # 0.93
PALE_ALPHA = 0.62
LOOK["lw_named"] = 0.7                  # outline of the labelled parcels (fig2b_cartoon_v4: 0.6)


def _t_for_alpha(a):
    """plan_group maps t -> opacity alpha_lo + (alpha_hi - alpha_lo) t^alpha_gamma; its inverse."""
    lo, hi, g = LOOK["alpha_lo"], LOOK["alpha_hi"], LOOK["alpha_gamma"]
    return float(((a - lo) / (hi - lo)) ** (1.0 / g))


T_PALE = _t_for_alpha(PALE_ALPHA)


def set_fill(p, named, net, st):
    """(fill, t) of a parcel of the set: labelled -> full network colour, t = 1; the rest -> the pale tint (v8 only;
    v9 paints the labelled parcels alone, see build_groups)."""
    return (NET_COLOUR[net], 1.0) if p in named else (PALE[st], T_PALE)


def named_fill(net):
    """v9: (fill, t) of a named parcel: its Yeo-7 colour, full opacity (t = 1 -> LOOK['alpha_hi'])."""
    return NET_COLOUR[net], 1.0


def sub(name, d):
    return rf"$\mathbf{{{name}}}_{{\mathbf{{{d}}}}}$"


def titles():
    return {("max", "A"): "right DMN", ("max", "B"): "left DMN + somatomotor",
            ("min", "A"): "salience / control", ("min", "B"): "somatomotor"}


def group_title(dn, st):
    """Plain-text block title (v9: 'assembly'; v8: 'set')."""
    return f"v_{dn} assembly {st}: {titles()[(dn, st)]}"


def net_fill(net, pct):
    t = float(np.clip(pct / VMAX_PCT, 0.0, 1.0))
    return S.mix(GREY0, NET_COLOUR[net], t ** GAMMA), t


def background(st):
    return S.tint(SET_COLOUR[st], TINT)



def check_tables(sm, cg, cl=None):
    """fig2b_cartoon_v4_named.load_tables checks on tables passed in (roi order = node 1..100; average_loading
    consistency when given)."""
    assert (sm.node.to_numpy() == np.arange(1, 101)).all()
    if cl is not None:
        for d in ("max", "min"):
            assert np.allclose(sm[f"v_{d}"], cl[f"v_{d}"], atol=1e-12), d
            assert ((sm[f"set_{d}"] == "A") == (cl[f"v_{d}"] > 0)).all(), d
            e = 100.0 * cl[f"v_{d}"] ** 2 / (cl[f"v_{d}"] ** 2).sum()
            assert np.allclose(e, sm[f"energy_pct_{d}"], atol=1e-9), d
    return sm, cg


def build_groups(res: float, sm, cg, cl=None):
    sm, cg = check_tables(sm, cg, cl)
    net_col = [NET_COLOUR[n] for n in sm.network]
    plans, rows = [], []
    for dn, st in GROUPS:
        inset = np.nonzero(sm[f"set_{dn}"].to_numpy(str) == st)[0]
        others = np.nonzero(sm[f"set_{dn}"].to_numpy(str) != st)[0]
        pct = sm[f"energy_pct_{dn}"].to_numpy(float)
        top = cg[(cg.direction == dn) & (cg.set == st)].sort_values("rank")
        named = [int(n) - 1 for n in top.node.head(N_NAMED)]
        assert named == list(inset[np.argsort(-pct[inset], kind="stable")][:N_NAMED]), (dn, st)
        short = {int(r.node) - 1: r.short_name for r in top.itertuples()}
        # v9: only the named (strongest) parcels are painted; the rest of the assembly and the parcels outside it are
        # glass alike (v8 painted the rest of the set in a pale tint and the others light grey at 16 %)
        painted = [int(p) for p in inset if int(p) in named]
        fill_fn = (lambda p: named_fill(sm.network.iloc[p]))
        gp = plan_group(titles()[(dn, st)], SET_COLOUR[st], fill_fn, painted, pct, named, GROUP_VIEWS, res, VMAX_PCT,
                        net_col, short, brain_h=BRAIN_H, hidden_mm2=HIDDEN_MM2, others=(),
                        other_fill=OTHER_FILL, other_alpha=0.0)
        plans.append(((dn, st), gp))
        for c in gp.callouts:
            r = sm.iloc[c.node - 1]
            rows.append(dict(direction=dn, set=st, group_title=group_title(dn, st),
                             node=c.node, label=r.label, short_name=short[c.node - 1], network=r.network,
                             yeo7_colour=c.net_colour, v=float(r[f"v_{dn}"]), share_of_direction_v2_pct=c.pct,
                             share_of_set_v2_pct=100.0 * pct[c.node - 1] / pct[inset].sum(),
                             hidden_in_all_views=c.hidden,
                             visible_page_mm2=json.dumps(gp.log["visible_mm2"][str(c.node)]),
                             n_parcels_in_set=len(inset), set_share_of_direction_pct=float(pct[inset].sum())))
    return plans, pd.DataFrame(rows), sm


def final_table(tab, plans):
    tab = tab.copy()
    for (dn, st), gp in plans:
        for c in gp.callouts:
            m = (tab.direction == dn) & (tab.set == st) & (tab.node == c.node)
            tab.loc[m, "callout_view"] = c.view
            tab.loc[m, "callout_lane"] = c.lane
            tab.loc[m, "callout_text"] = c.text                  # v9: short name only (v8: name + "  x.x%")
    return tab


def drawn_table(plans, sm):
    """v9 colouring of every parcel in every block: named -> Yeo-7 colour, opaque; everything else -> glass."""
    rows = []
    for (dn, st), gp in plans:
        named = {c.node for c in gp.callouts}
        for p in range(100):
            inset = sm[f"set_{dn}"].iloc[p] == st
            pct = float(gp.pct[p])
            if (p + 1) in named:
                col, t = named_fill(sm.network.iloc[p])
                alpha = LOOK["alpha_lo"] + (LOOK["alpha_hi"] - LOOK["alpha_lo"]) * t ** LOOK["alpha_gamma"]
            else:
                col, alpha = "none", 0.0
            rows.append(dict(direction=dn, set=st, node=p + 1, label=sm.label.iloc[p], hemi=sm.hemi.iloc[p],
                             network=sm.network.iloc[p], in_set=bool(inset), share_of_direction_v2_pct=pct,
                             fill=col, opacity=round(alpha, 3), named=(p + 1) in named,
                             fill_rule=("labelled: Yeo-7 colour" if (p + 1) in named else
                                        ("rest of assembly: glass (not painted)" if inset else
                                         "outside the assembly: glass (not painted)")),
                             outline=(f"named, {LOOK['lw_named']:g} pt" if (p + 1) in named else "none"),
                             block_background=background(st)))
    return pd.DataFrame(rows)


def make_blocks(plans, W, brain_h=BRAIN_H, gap=1.2, col_gap=5.0, row_gap=1.6, res=0.25):
    gw = (W - col_gap) / 2.0
    blocks = [GroupBlock(gp, gw, brain_h, gap, res, sub("v", dn) + f" assembly {st}: {gp.title}")
              for (dn, st), gp in plans]
    rows_h = [max(blocks[0].h, blocks[1].h), max(blocks[2].h, blocks[3].h)]
    h = sum(rows_h) + row_gap
    return dict(blocks=blocks, gw=gw, col_gap=col_gap, row_gap=row_gap, rows_h=rows_h, h=h, W=W)


BG_PAD = (0.9, 0.7)      # mm of tinted background round a block (x, y)


def draw_blocks(fig, X, Y, L, plans):
    """2 x 2 at page mm (X, Y): column = direction, row = set.  Returns (bottom y, log)."""
    from matplotlib.patches import FancyBboxPatch
    log = {}
    y = Y
    W_, H_ = S.size_mm(fig)
    for r in range(2):
        for c in range(2):
            gi = 2 * r + c
            (dn, st), gp = plans[gi]
            b = L["blocks"][gi]
            bx = X + c * (L["gw"] + L["col_gap"])
            fig.patches.append(FancyBboxPatch(((bx - BG_PAD[0]) / W_, 1 - (y + L["rows_h"][r] + BG_PAD[1]) / H_),
                                              (L["gw"] + 2 * BG_PAD[0]) / W_, (L["rows_h"][r] + 2 * BG_PAD[1]) / H_,
                                              boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                              facecolor=background(st), edgecolor="none", zorder=-5))
            b.draw(fig, bx, y)
            log[f"{dn}_{st}"] = dict(crossings=b.crossings, cost=round(b.cost, 1), block_mm=[round(bx, 2), round(y, 2),
                                                                                             round(L["gw"], 2), round(b.h, 2)],
                                     callouts=[dict(node=cc.node, view=cc.view, lane=cc.lane, hidden=cc.hidden)
                                               for cc in gp.callouts])
        y += L["rows_h"][r] + L["row_gap"]
    return y - L["row_gap"], log


def draw_key(fig, x, y, label_w=None):
    """Intensity key: one strip per network, light grey (share 0) -> the network colour (share >= 10 %), and the
    two background tints.  Returns the bottom y."""
    from matplotlib.colors import LinearSegmentedColormap
    strip_w, strip_h, pitch = 11.0, 1.25, 1.9
    tx = x + 5.2
    S.text_mm(fig, x, y + 1.0, "Share of the direction’s v² (%)", fontsize=S.PT_DENSE)
    yy = y + 2.4
    for k, n in enumerate(NETS):
        ts = np.linspace(0, 1, 64)
        cm = LinearSegmentedColormap.from_list(n, [S.mix(GREY0, NET_COLOUR[n], t ** GAMMA) for t in ts])
        ax = S.ax_mm(fig, tx, yy + k * pitch, strip_w, strip_h)
        ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cm, extent=(0, 1, 0, 1))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        S.text_mm(fig, tx - 0.8, yy + k * pitch + strip_h - 0.1, NET_LABEL[n], ha="right", fontsize=S.PT_FLOOR)
    yb = yy + (len(NETS) - 1) * pitch + strip_h
    ax = S.ax_mm(fig, tx, yb, strip_w, 0.01)
    ax.set_xlim(0, VMAX_PCT); ax.set_yticks([])
    ax.set_xticks([0, 5, 10]); ax.set_xticklabels(["0", "5", "≥10"])
    ax.tick_params(axis="x", labelsize=S.PT_FLOOR, length=1.2, width=S.LW_TICK, pad=0.8)
    for sd in ("top", "right", "left"):
        ax.spines[sd].set_visible(False)
    ax.spines["bottom"].set_linewidth(S.LW_TICK)
    return yb + 3.2
