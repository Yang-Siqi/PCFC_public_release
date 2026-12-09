#!/usr/bin/env python3
r"""The lateral "family brain": a few couplings on a light silhouette.

The brain glyph of schematics and small panels.  Where the dorsal glass brain
(``glass.py``) shows a whole selection of edges, this one is drawn to be read at
10-30 mm: a light silhouette with thin sulci, BOTH hemispheres projected on the
sagittal plane (anterior LEFT) so that every region and every coupling is in
the picture, every parcel a small pale dot, the shown couplings as fairly thick
lines, the regions that carry them as discs with a white rim, the strongest
ones (the hubs) in their own colour.

    LAT_ASPECT                          height / width of the lateral view
    family_height(w_mm)                 height of a brain drawn w_mm wide
    family_edges(values, k)             the display rule: the k largest |value| among
                                        pairs at least min_len mm apart in the view
    family_scale(*edge_sets)            one width / disc scale for brains that are compared
    draw_family(fig, box, edges, ...)   the brain, box = (x, y, w) in page mm

What the marks mean (write it in the legend):

* line width is LINEAR in |weight|: ``lw[0]`` pt at zero, ``lw[1]`` pt at the
  largest weight of the scale (0.45 and 1.0 pt by default).  No coupling is
  thinner than the floor and none is clipped: a width outside 0.25-1 pt is
  refused.  In a brain narrower than 21 mm the top follows sqrt(w / 21 mm), so
  a small brain is not all line (``shrink=False`` keeps one range at every size,
  for brains of different widths that are compared);
* disc AREA is linear in the region's summed |weight| over the drawn couplings
  (or in ``node_values``), discs print above the lines;
* which couplings are drawn is a display rule (``family_edges``), not a result.

Sizes are given at a width of 21 mm and scale with sqrt(w / 21 mm), never below
0.74 (a 12 mm brain).  Colours and the two outline weights come from the design
tokens (``style``); the silhouette is nilearn's side schematic, read through
``glass.schematic``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

from . import atlas as A
from . import glass as G
from . import style as S

LAT_VIEW = "sagittal"                    # both hemispheres on the sagittal plane, anterior LEFT
LAT_ASPECT = G.view_aspect(LAT_VIEW)     # height / width of the lateral silhouette (0.8185)
REF_W = 21.0                             # mm; every mark size below is given at this width
SCALE_FLOOR = 0.74                       # marks never shrink below this factor (a 12 mm brain)
LW_RANGE = (0.45, 1.0)                   # pt: a coupling of zero weight .. of the largest weight of the scale
LW_LIMITS = (0.25, 1.0)                  # pt: a width outside the journal's range is refused, not clipped
LW_SILHOUETTE = 0.45                     # pt: the outline of the silhouette is never thinner than this
AREA = (2.0, 3.0, 15.0)                  # pt^2 at REF_W: silent parcel, weakest end point, strongest region
RIM = 0.35                               # pt at REF_W: white rim of the discs
ALPHA = 0.92                             # couplings
MIN_LEN = 15.0                           # mm in the view: default lower bound of family_edges()

_B = S.TOKENS.get("brain", {})           # `family_hub` / `family_idle` are optional tokens; the fallbacks are mixes
HUB = _B.get("family_hub", S.mix(S.INK, S.MUTED, 0.38))          # default colour of the discs
IDLE = _B.get("family_idle", S.tint(max(S.CONTEXT, S.NODE_SLATE, key=S.cie_lightness), 0.40))   # a parcel that
#                                                                  carries no shown coupling: the paler neutral, tinted
NEUTRAL = S.MUTED                        # couplings that carry no sign (colour=NEUTRAL)

_ATLAS: dict = {}
_GID = [0]


def _mark(artist, cls: str):
    """SVG group id '<cls>__<n>' so the strokes of an exported page can be listed by class of
    object (figkit.schematic.stroke_audit).  Classes used here: brain-<role>, silhouette, sulci,
    coupling.  Nothing visible changes."""
    _GID[0] += 1
    artist.set_gid(f"{cls}__{_GID[0]}")
    return artist


def _atlas(spec=None):
    """An Atlas object, a bundled name or a path -> Atlas (None = the bundled Schaefer-100)."""
    if isinstance(spec, A.Atlas):
        return spec
    key = str(spec or A.DEFAULT_ATLAS)
    if key not in _ATLAS:
        _ATLAS[key] = A.load_atlas(spec)
    return _ATLAS[key]


def family_height(w_mm: float, view: str = LAT_VIEW) -> float:
    """Height in mm of a family brain drawn w_mm wide (the lateral view unless another is named)."""
    return w_mm * G.view_aspect(view)


def lateral_xy(atlas=None) -> np.ndarray:
    """[N, 2] positions of the parcels in the lateral view, in mm of MNI space:
    anterior to the LEFT, superior up."""
    return G.project(_atlas(atlas).xyz, LAT_VIEW)


def _triu_values(values, n: int) -> np.ndarray:
    """The N(N-1)/2 couplings (numpy.triu_indices(N, 1) order) of a coupling vector, a parameter
    vector (N regional terms first) or an N x N matrix."""
    arr = np.asarray(values, float)
    tri = n * (n - 1) // 2
    if arr.ndim == 2 and arr.shape == (n, n):
        v = arr[np.triu_indices(n, 1)]
    elif arr.ndim == 1 and arr.size == tri:
        v = arr
    elif arr.ndim == 1 and arr.size == tri + n:
        v = arr[n:]
    else:
        raise ValueError(f"expected {tri} couplings, {tri + n} parameters or a {n} x {n} matrix, got {arr.shape}")
    return np.where(np.isfinite(v), v, 0.0)


def _as_matrix(edges, n: int) -> np.ndarray:
    """Any accepted form of an edge set -> symmetric N x N matrix (zero where nothing is drawn)."""
    if isinstance(edges, dict) and "ij" in edges and "weight" in edges:      # atlas.select_edges()
        ij = np.asarray(edges["ij"], int).reshape(-1, 2)
        edges = (ij[:, 0], ij[:, 1], edges["weight"])
    if isinstance(edges, (tuple, list)) and len(edges) == 3:
        i, j, w = (np.asarray(v) for v in edges)
        M = np.zeros((n, n))
        M[i.astype(int), j.astype(int)] = w
        M[j.astype(int), i.astype(int)] = w
        return M
    if isinstance(edges, (tuple, list)) and len(edges) == 2:
        idx, w = np.asarray(edges[0], int), np.asarray(edges[1], float)
        iu = np.triu_indices(n, 1)
        return _as_matrix((iu[0][idx], iu[1][idx], w), n)
    arr = np.asarray(edges, float)
    if arr.ndim == 2 and arr.shape == (n, n):
        M = np.triu(np.where(np.isfinite(arr), arr, 0.0), 1)
        return M + M.T
    if arr.ndim == 1:
        return A.vector_to_matrix(_triu_values(arr, n), n)
    raise ValueError("edges must be (triu_index, weight), (i, j, weight), the result of select_edges(), "
                     f"a {n} x {n} matrix, or a vector of couplings / parameters")


def family_edges(values, k: int, min_len: float = MIN_LEN, atlas=None, metric: str = "view"):
    """The display rule of the family brains: the k couplings with the largest
    |value| among the pairs of regions that lie at least min_len mm apart in the
    lateral view (a shorter coupling would print as a dot under its two regions).

    values   N(N-1)/2 couplings, N + N(N-1)/2 parameters, or an N x N matrix.
    metric   'view' (default): min_len is measured in the lateral view, where
             both hemispheres fall on one plane.  'mni': it is the distance of
             the two centroids in MNI space - the rule of a figure that shows the
             same couplings in several views.
    Returns (triu_index, value): positions in numpy.triu_indices(N, 1) and the
    values there, strongest first.  It is a rule for what is SHOWN - say so in
    the legend ("the 30 strongest couplings between regions at least 15 mm apart
    in the view")."""
    at = _atlas(atlas)
    iu = np.triu_indices(at.n, 1)
    v = _triu_values(values, at.n)
    if metric == "mni":
        length = np.linalg.norm(at.xyz[iu[0]] - at.xyz[iu[1]], axis=1)
    elif metric == "view":
        xy = lateral_xy(at)
        length = np.hypot(*(xy[iu[0]] - xy[iu[1]]).T)
    else:
        raise ValueError(f"metric must be 'view' or 'mni', not {metric!r}")
    mag = np.where(length >= min_len, np.abs(v), 0.0)
    idx = np.argsort(-mag, kind="stable")[:int(k)]
    idx = idx[mag[idx] > 0]
    return idx, v[idx]


def family_scale(*edge_sets, atlas=None) -> tuple[float, float]:
    """(w_scale, size_scale) shared by several family brains: the largest |weight|
    and the largest summed |weight| per region over the given edge sets (the forms
    draw_family accepts).  Pass the result as scale= to each brain that is compared."""
    n = _atlas(atlas).n
    w_max, s_max = 0.0, 0.0
    for e in edge_sets:
        sel = A.select_edges(_as_matrix(e, n))
        if sel["k"]:
            w_max = max(w_max, float(np.abs(sel["weight"]).max()))
            s_max = max(s_max, float(sel["strength"].max()))
    return (w_max or 1.0, s_max or 1.0)


def _outline(ax, f: float, fill: str | None = "white", view: str = LAT_VIEW) -> None:
    """The schematic of a view: ONE closed silhouette (filled, so that a brain on a tinted region
    stays a white shape), then the inner structure and the sulci at the library's weights."""
    g = G.schematic(view)
    k = max(f, 0.8)
    verts, codes = [tuple(g["silhouette"][0].vertices[0])], [MPath.MOVETO]
    for seg in g["silhouette"]:                             # the segments chain into one closed curve
        verts += [tuple(p) for p in seg.vertices[1:]]
        codes += list(seg.codes[1:])
    verts.append(verts[0])
    codes.append(MPath.CLOSEPOLY)
    ax.add_patch(_mark(PathPatch(MPath(verts, codes), facecolor=fill or "none", edgecolor=S.BRAIN_OUTLINE,
                                 lw=max(S.LW_BRAIN_OUTLINE * k, LW_SILHOUETTE), joinstyle="round", zorder=2),
                       "silhouette"))
    for p in g["structure"]:
        ax.add_patch(_mark(PathPatch(p, facecolor="none", edgecolor=S.BRAIN_OUTLINE,
                                     lw=max(S.LW_BRAIN_OUTLINE * k, G.LW_FLOOR), zorder=3), "sulci"))
    for p in g["detail"]:
        ax.add_patch(_mark(PathPatch(p, facecolor="none", edgecolor=S.BRAIN_SULCUS,
                                     lw=max(S.LW_BRAIN_SULCUS * k, G.LW_FLOOR), zorder=3), "sulci"))


def draw_family(fig, box, edges, colour="sign", hub_colour: str | None = None,
                end_colour: str | None = None, n_hubs: int = 5,
                scale: tuple[float, float] | None = None, node_values=None, atlas=None,
                lw: tuple[float, float] = LW_RANGE, shrink: bool = True, role: str = "brain",
                fill: str | None = "white", view: str = LAT_VIEW, strength=None, hubs=None,
                node_colours=None, mark_w: float | None = None):
    """Family brain in box = (x, y, w): top-left corner and WIDTH in page mm; the
    height is family_height(w, view).  (A fourth value h is accepted: the brain
    is then fitted into the box and centred.)  The default view is the lateral
    one with both hemispheres on the sagittal plane, anterior LEFT.

    edges       (triu_index, weight) as family_edges() returns, (i, j, weight)
                arrays of 0-based regions, the dict of atlas.select_edges(), an
                N x N matrix, or a vector of couplings / parameters.  EVERY nonzero
                entry is drawn - select with family_edges() first.
    colour      'sign' (positive / negative in the sign pair of the tokens), a
                pair (positive, negative), or ONE colour (NEUTRAL: couplings
                without a sign role).
    hub_colour  colour of the n_hubs regions with the largest summed |weight|
                over the drawn couplings (default: a dark neutral).
    end_colour  colour of the other end points (default: hub_colour).
    scale       (w_scale, size_scale) from family_scale(): one line-width and
                disc-size scale for brains that are compared; None = this brain's
                own maxima.
    node_values optional [N] values: disc area then follows |value| of the
                region instead of its summed |weight|.
    atlas       an Atlas, a bundled name or a path (default: Schaefer-100).
    lw          (pt at zero weight, pt at the largest weight of the scale).
    shrink      True: in a brain narrower than 21 mm the top of lw follows
                sqrt(w / 21 mm); False: the same range at every width.
    role        a word for the SVG class of this brain ('brain-<role>').
    fill        fill of the silhouette (None = transparent).
    view        'sagittal' (default), 'dorsal', 'left' or 'right'.  'left' and
                'right' show one hemisphere: its regions, and the couplings whose
                two ends lie in it.  A region is a disc only where a coupling
                drawn in that view ends at it; elsewhere it is a pale dot.
    strength    optional [N] summed |weight| per region, and
    hubs        optional indices of the hub regions: pass both when one set of
                couplings is drawn in several views, so that a region has the
                same disc in every view that shows it as one (default: computed
                from `edges`).
    node_colours optional [N] colours, one per region (network colours): hubs
                take their colour, the other end points a tint of it.
    mark_w      width in mm that sets the size of the marks (default: w).  Give
                the views of one figure the same value.
    Returns the box used, (x, y, w, h) in mm.
    """
    at = _atlas(atlas)
    aspect = G.view_aspect(view)
    if len(box) == 4:                                       # fit into (x, y, w, h), centred
        bx, by, bw, bh = box
        w = min(bw, bh / aspect)
        x, y = bx + (bw - w) / 2.0, by + (bh - w * aspect) / 2.0
    else:
        x, y, w = box
    h = w * aspect
    sel = A.select_edges(_as_matrix(edges, at.n))
    f = max(float(np.sqrt((mark_w or w) / REF_W)), SCALE_FLOOR)   # linear factor of every mark
    ax = _mark(S.ax_mm(fig, x, y, w, h), f"brain-{role}")
    _outline(ax, f, fill, view)

    xy = G.project(at.xyz, view)
    seen = G.hemisphere_mask(at, view)                      # 'left' / 'right': that hemisphere only
    ij, wt = sel["ij"], sel["weight"]
    strength = sel["strength"] if strength is None else np.asarray(strength, float)
    w_ref, s_ref = scale if scale is not None else (None, None)
    w_ref = w_ref or (float(np.abs(wt).max()) if wt.size else 1.0)
    active = strength > 0
    mag = np.abs(np.nan_to_num(np.asarray(node_values, float))) if node_values is not None else strength
    if node_values is not None or not s_ref:
        s_ref = float(mag[active].max()) if active.any() else 1.0
    s_ref = s_ref or 1.0

    lo, top = float(lw[0]), float(lw[1])
    if shrink:
        top = max(min(top * f, top), lo)
    if isinstance(colour, (tuple, list)) and len(colour) == 2 and all(isinstance(c, str) for c in colour):
        pos, neg = colour
    elif isinstance(colour, str) and colour == "sign":
        pos, neg = S.SIGN_POS, S.SIGN_NEG
    else:
        pos = neg = colour
    shown = seen[ij[:, 0]] & seen[ij[:, 1]] if len(ij) else np.zeros(0, bool)
    joined = np.zeros(strength.size, bool)                  # regions that end a coupling drawn in THIS view:
    joined[ij[shown].ravel()] = True                        # only they are discs here, so no disc stands alone
    on = active & joined
    idle = seen & ~on
    ax.scatter(xy[idle, 0], xy[idle, 1], s=AREA[0] * f * f, c=IDLE, linewidths=0,
               zorder=3.5, clip_on=False)
    for k in np.argsort(np.abs(wt)):                        # the strongest coupling is drawn last
        i, j = ij[k]
        if not shown[k]:
            continue
        width = lo + (top - lo) * abs(float(wt[k])) / w_ref
        if not (LW_LIMITS[0] - 1e-9 <= width <= LW_LIMITS[1] + 1e-9):
            raise ValueError(f"a coupling would be {width:.2f} pt wide; line widths stay within "
                             f"{LW_LIMITS[0]:g}-{LW_LIMITS[1]:g} pt (the scale is smaller than this brain's "
                             "largest weight, or lw is out of range)")
        ln, = ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=pos if wt[k] > 0 else neg,
                      lw=width, alpha=ALPHA, solid_capstyle="round", zorder=4, clip_on=False)
        _mark(ln, "coupling")

    hub_colour = hub_colour or HUB
    area = (AREA[1] + (AREA[2] - AREA[1]) * np.clip(mag / s_ref, 0.0, 1.0)) * f * f
    hub = np.zeros(strength.size, bool)
    if hubs is None:
        hub[np.argsort(-strength)[:int(n_hubs)]] = True
    else:
        hub[np.asarray(hubs, int)] = True
    hub &= on
    ends = on & ~hub
    rim = RIM * f
    cols = None if node_colours is None else np.asarray(list(node_colours), dtype=object)
    if ends.any():
        c_end = (end_colour or hub_colour) if cols is None else [S.tint(c, 0.35) for c in cols[ends]]
        ax.scatter(xy[ends, 0], xy[ends, 1], s=area[ends], c=c_end, edgecolors="white",
                   linewidths=rim, zorder=6, clip_on=False)
    if hub.any():
        o = np.flatnonzero(hub)
        o = o[np.argsort(-area[o])]                         # the largest disc is drawn first
        ax.scatter(xy[o, 0], xy[o, 1], s=area[o], c=hub_colour if cols is None else list(cols[o]),
                   edgecolors="white", linewidths=rim, zorder=7, clip_on=False)
    G.frame_view(ax, view, (w, h))
    return (x, y, w, h)
