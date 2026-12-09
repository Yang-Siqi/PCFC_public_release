#!/usr/bin/env python3
r"""Glass-brain node-edge maps (the manuscript's Figure 2c language).

Outline: nilearn's own glass-brain schematics (the vector paths in
``nilearn/plotting/glass_brain_files``), placed in MNI millimetres with
nilearn's hand-tuned affines, restyled as thin neutral strokes (0.37 pt
silhouette, 0.30 pt sulcal detail).  Views:

    dorsal    - axial schematic, anterior UP, left hemisphere on the LEFT
    left      - sagittal schematic mirrored (anterior LEFT): the left hemisphere
                seen from the left; only LH nodes / LH-internal edges
    right     - sagittal schematic (anterior RIGHT): the right hemisphere seen
                from the right; only RH nodes / RH-internal edges
    sagittal  - every node and edge projected on the sagittal plane, anterior left

Node / edge balance (revised 2026-09-06 after the author found the first
version's dots and lines "not in proportion"):

* nodes print ABOVE the edges, each with a thin white halo, so a bundle of
  edges visibly ends ON a node instead of burying it;
* node AREA is linear in the node's strength (summed |w| over the shown
  edges), from 2.6 pt^2 for the weakest active node to 12 pt^2 for the
  strongest, so hubs are unmistakable; a parcel that carries no shown edge is
  a small (1.7 pt^2) LIGHT-grey dot - present for anatomy, silent otherwise;
* edge width grows linearly with |w| between 0.3 and 0.9 pt, i.e. the widest
  edge is still narrower than the smallest active node's diameter;
* all of these are given at the reference 40 mm dorsal view and scale with
  the drawn view (area with the square of the scale, widths linearly, never
  below 0.28 pt), so a 26 mm and a 40 mm figure are one enlargement of the
  other rather than differently weighted drawings.

Colour: edges carry the sign pair (brick = positive, steel = negative, or the
pair chosen with ``style.set_sign_pair``); active nodes are slate or their
network colour, idle nodes light grey (or a 60 % tint of the network colour).
When two maps are drawn with ``shared`` emphasis, an edge present in both
selections is opaque and thicker while a map-specific edge is thin and
translucent (Figure 2c).

Ink budget: a picture with 250 edges cannot use the stroke weights that suit
50.  Unless a width range is forced, edge widths and opacities shrink with
sqrt(60 / k) (floored at half); node sizes do not, they anchor the picture.

Layout: views run along a ROW (left | dorsal | right), maps stack as rows; a
single view with several maps puts the maps side by side under their titles.

The other look (``family_figure``, ``glass --look family``): the lateral
"family brain" of ``family.py`` - a light silhouette with both hemispheres on
the sagittal plane, every parcel a small pale dot, a FEW couplings as fairly
thick lines, the regions that carry them as discs with a white rim.  It shows
the k strongest couplings between regions far enough apart in that view to
print as a line (``family.family_edges``), which is a display rule of its own
and is written into the report.
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D

from . import style as S

# nilearn's json -> MNI affines (nilearn.plotting.glass_brain._get_json_and_transform)
_AFFINE = {"top": (0.36, 0.0, 0.0, 0.37, -71.0, -107.0),
           "side": (0.38, 0.0, 0.0, 0.38, -108.0, -70.0)}
_STRUCTURE_LW = 1.9      # nilearn's stroke classes: 2.0 structure, 1.7 gyri, 0.8 detail

REF_VIEW_W = 40.0        # mm; every size below is given at this dorsal width
S_NODE_IDLE = 1.7        # pt^2, a parcel carrying no displayed edge
S_NODE_MIN = 2.6         # pt^2, the weakest active node
S_NODE_MAX = 12.0        # pt^2, the strongest node
S_NODE_FIXED = 3.2       # pt^2, --node-size fixed
HALO_LW = 0.3            # white rim around every node
LW_EDGE_MIN = 0.3
LW_EDGE_MAX = 0.9
LW_FLOOR = 0.28          # nothing prints thinner than this
ALPHA_EDGE = 0.85
ALPHA_SPECIFIC = 0.45    # map-specific edge when shared emphasis is on
LW_SHARED = 0.7
INK_REF_EDGES = 60       # the edge count the default stroke weights are tuned for
NODE_IDLE = "#B8BDC2"    # light grey for silent parcels
IDLE_TINT = 0.6          # network-coloured idle nodes: colour mixed this far toward white

# relative widths of the views in one row (the lateral schematic is wider
# than tall; the dorsal one taller than wide)
VIEW_REL_W = {"dorsal": 1.0, "left": 1.28, "right": 1.28, "sagittal": 1.28}

LOOKS = ("glass", "family")
FAMILY_W = 30.0          # mm, default width of one family brain
FAMILY_K = 30            # couplings a family brain shows when no number is asked for


def _codes(kind: str, pts) -> list[int]:
    if kind == "segment":
        return [MPath.MOVETO, MPath.LINETO]
    n = len(pts)
    return [MPath.MOVETO] + [getattr(MPath, f"CURVE{n}")] * (n - 1)


@lru_cache(maxsize=4)
def schematic(view: str) -> dict:
    """{'silhouette': [Path], 'structure': [Path], 'detail': [Path], 'bbox'}
    in MNI mm for a view (top schematic for dorsal, side for the rest)."""
    base = "top" if view == "dorsal" else "side"
    try:
        from nilearn.plotting import glass_brain as gb
        src = (pathlib.Path(gb.__file__).resolve().parent / "glass_brain_files"
               / f"brain_schematics_{base}.json")
    except ImportError:   # PATCH(core_code): vendored fallback (dorsal schematic only)
        src = (pathlib.Path(__file__).resolve().parents[3] / "nilearn_glass"
               / f"brain_schematics_{base}.json")
    content = json.loads(src.read_text())
    tf = Affine2D.from_values(*_AFFINE[base])
    if view in ("left", "sagittal"):          # anterior to the LEFT
        tf = tf + Affine2D().scale(-1.0, 1.0)
    structure, detail, spans = [], [], []
    for entry in content["paths"]:
        paths = [MPath(item["pts"], _codes(item["type"], item["pts"])).transformed(tf)
                 for item in entry["items"]]
        if float(entry.get("linewidth", 0.0)) >= _STRUCTURE_LW:
            verts = np.vstack([p.vertices for p in paths])
            span = np.ptp(verts, axis=0)
            structure.append(paths)
            spans.append(float(span[0] * span[1]))
        else:
            detail.extend(paths)
    biggest = int(np.argmax(spans))
    silhouette = structure[biggest]
    rest = [p for k, group in enumerate(structure) if k != biggest for p in group]
    verts = np.vstack([p.vertices for p in silhouette])
    x0, y0 = verts.min(axis=0)
    x1, y1 = verts.max(axis=0)
    return {"silhouette": silhouette, "structure": rest, "detail": detail,
            "bbox": (float(x0), float(y0), float(x1), float(y1))}


def view_aspect(view: str) -> float:
    """height / width of the schematic."""
    x0, y0, x1, y1 = schematic(view)["bbox"]
    return (y1 - y0) / (x1 - x0)


def project(xyz: np.ndarray, view: str) -> np.ndarray:
    """MNI (R, A, S) -> 2-D drawing coordinates for the view."""
    R, A, Sz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if view == "dorsal":
        return np.column_stack([R, A])
    if view in ("left", "sagittal"):
        return np.column_stack([-A, Sz])
    if view == "right":
        return np.column_stack([A, Sz])
    raise ValueError(f"unknown view {view!r}")


def draw_outline(ax, view: str, dx: float = 0.0, dy: float = 0.0, fill: bool = True,
                 scale: float = 1.0) -> None:
    g = schematic(view)
    tf = Affine2D().translate(dx, dy) + ax.transData
    lw_o = max(S.LW_BRAIN_OUTLINE * scale, LW_FLOOR)
    lw_s = max(S.LW_BRAIN_SULCUS * scale, LW_FLOOR)
    for p in g["silhouette"]:
        ax.add_patch(PathPatch(p, transform=tf, facecolor="white" if fill else "none",
                               edgecolor=S.BRAIN_OUTLINE, lw=lw_o, joinstyle="round", zorder=2))
    for p in g["structure"]:
        ax.add_patch(PathPatch(p, transform=tf, facecolor="none",
                               edgecolor=S.BRAIN_OUTLINE, lw=lw_o, zorder=3))
    for p in g["detail"]:
        ax.add_patch(PathPatch(p, transform=tf, facecolor="none",
                               edgecolor=S.BRAIN_SULCUS, lw=lw_s, zorder=3))


def hemisphere_mask(atlas, view: str) -> np.ndarray:
    h = atlas.hemispheres
    if view == "left":
        return np.isin(h, ["LH", "L", "left", "Left"])
    if view == "right":
        return np.isin(h, ["RH", "R", "right", "Right"])
    return np.ones(atlas.n, bool)


def ink_factor(k: int) -> float:
    """Stroke scale for a picture with k edges (1 at <= 60 edges, floor 0.5)."""
    return float(np.clip(np.sqrt(INK_REF_EDGES / max(k, 1)), 0.5, 1.0))


def draw_network(ax, atlas, edges: dict, view: str, *, dx: float = 0.0, dy: float = 0.0,
                 node_size: str = "strength", node_values=None, node_color: str = "slate",
                 edge_color: str = "sign", lw_range=(LW_EDGE_MIN, LW_EDGE_MAX),
                 alpha: float = ALPHA_EDGE, size_scale: float | None = None,
                 w_scale: float | None = None, shared_idx=None, show_all_nodes: bool = True,
                 scale: float = 1.0) -> dict:
    """Nodes + selected edges of one map onto `ax` (outline drawn separately).

    node_size: 'strength' (summed |w| over the shown edges; 'degree' is an
               alias), 'value' (|node_values|), 'fixed'.
    node_color: 'slate' or 'network'.  edge_color: 'sign' or a single colour.
    lw grows linearly with |w| between lw_range; `w_scale` / `size_scale` fix
    the normalisation so several maps share one scale (pass the max over all
    maps).  `scale` = drawn dorsal width / 40 mm: areas scale with scale^2,
    widths with scale.
    """
    xy = project(atlas.xyz, view)
    keep = hemisphere_mask(atlas, view)
    ij, w, idx = edges["ij"], edges["weight"], edges["idx"]
    in_view = keep[ij[:, 0]] & keep[ij[:, 1]]
    ij, w, idx = ij[in_view], w[in_view], idx[in_view]
    k2 = scale * scale

    # ---- node magnitude -> area (linear), idle parcels small and light
    if node_size == "value" and node_values is not None:
        mag = np.abs(np.nan_to_num(np.asarray(node_values, float)))
        encodes = "|node value|"
    elif node_size == "fixed":
        mag = np.ones(atlas.n)
        encodes = "nothing (constant)"
    else:
        mag = np.zeros(atlas.n)
        np.add.at(mag, ij[:, 0], np.abs(w))
        np.add.at(mag, ij[:, 1], np.abs(w))
        encodes = "summed |w| over the shown edges (strength)"
    ref = size_scale if size_scale else (float(mag.max()) or 1.0)
    active = mag > 0
    if node_size == "fixed":
        sizes = np.full(atlas.n, S_NODE_FIXED)
    else:
        sizes = np.where(active, S_NODE_MIN + (S_NODE_MAX - S_NODE_MIN) * np.clip(mag / ref, 0, 1),
                         S_NODE_IDLE)
    sizes = sizes * k2
    if node_color == "network":
        base = np.array([atlas.color_of(n) for n in atlas.networks], dtype=object)
        colours = np.array([c if a else S.tint(c, IDLE_TINT) for c, a in zip(base, active)], dtype=object)
    else:
        colours = np.where(active, S.NODE_SLATE, NODE_IDLE).astype(object)
    sel = keep if show_all_nodes else (keep & active)

    # ---- edges first (weakest first so the strongest print on top) ...
    wmax = w_scale if w_scale else (float(np.abs(w).max()) if w.size else 1.0)
    order = np.argsort(np.abs(w))
    shared = set(int(e) for e in shared_idx) if shared_idx is not None else None
    lo, hi = lw_range
    for k in order:
        i, j = ij[k]
        col = (S.SIGN_POS if w[k] > 0 else S.SIGN_NEG) if edge_color == "sign" else edge_color
        lw = lo + (hi - lo) * min(abs(w[k]) / wmax, 1.0)
        a = alpha
        z = 4
        if shared is not None:
            if int(idx[k]) in shared:
                lw, a, z = max(lw, LW_SHARED), 1.0, 5
            else:
                a = ALPHA_SPECIFIC
        ax.plot([xy[i, 0] + dx, xy[j, 0] + dx], [xy[i, 1] + dy, xy[j, 1] + dy],
                color=col, lw=max(lw * scale, LW_FLOOR), alpha=a, solid_capstyle="round",
                zorder=z, clip_on=False)

    # ---- ... then the nodes on top, idle below active, each with a white halo
    halo = max(HALO_LW * scale, 0.2)
    for group, z in ((sel & ~active, 6), (sel & active, 7)):
        if group.any():
            ax.scatter(xy[group, 0] + dx, xy[group, 1] + dy, s=sizes[group],
                       c=list(colours[group]), edgecolors="white", linewidths=halo,
                       zorder=z, clip_on=False)
    return {"n_edges_drawn": int(len(w)), "n_positive": int((w > 0).sum()),
            "n_negative": int((w < 0).sum()), "w_abs_max": float(wmax),
            "node_size_encodes": encodes, "node_strength_max": float(ref),
            "n_active_nodes": int((sel & active).sum()),
            "lw_range_pt": [round(max(lo * scale, LW_FLOOR), 3), round(max(hi * scale, LW_FLOOR), 3)],
            "node_area_pt2": [round(S_NODE_IDLE * k2, 2), round(S_NODE_MIN * k2, 2), round(S_NODE_MAX * k2, 2)]}


def frame_view(ax, view: str, box_mm, pad_frac: float = 0.03, frame: bool = False) -> dict:
    """Axis limits so the schematic prints 1:1, centred inside a `box_mm` (w, h) box."""
    x0, y0, x1, y1 = schematic(view)["bbox"]
    width, height = x1 - x0, y1 - y0
    box_w, box_h = box_mm
    pad = pad_frac * width
    per_mm = max((width + 2 * pad) / box_w, (height + 2 * pad) / box_h)
    span_x, span_y = box_w * per_mm, box_h * per_mm
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ax.set_xlim(cx - span_x / 2.0, cx + span_x / 2.0)
    ax.set_ylim(cy - span_y / 2.0, cy + span_y / 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    S.frame_axes(ax, on=frame)
    ax.patch.set_alpha(0.0)
    return {"per_mm": per_mm}


def glass_figure(atlas, maps: list[dict], views=("dorsal",), *, view_w: float = 40.0,
                 node_size: str = "strength", node_color: str = "slate", edge_color: str = "sign",
                 shared: bool = False, legend: bool = True, frame: bool = False,
                 gap_mm: float = 2.5, margin_mm: float = 1.5, share_scale: bool = True,
                 lw_range=None, legend_labels=("Positive", "Negative"),
                 show_all_nodes: bool = True) -> tuple:
    """Standalone figure.  Columns = views, rows = maps; with a single view the
    maps sit side by side under their titles.

    maps = [{'title': str, 'edges': select_edges(...), 'node_values': ...}, ...]
    `view_w` is the width of the dorsal view in mm (lateral views are wider);
    marker areas and stroke widths scale with it (reference 40 mm).
    lw_range None = automatic ink budget from the edge count.
    Returns (fig, report).
    """
    n_maps, n_views = len(maps), len(views)
    by_column = n_views == 1 and n_maps > 1
    cell_w = {v: view_w * VIEW_REL_W.get(v, 1.0) for v in views}
    cell_h = {v: cell_w[v] * view_aspect(v) for v in views}
    row_h = max(cell_h.values())
    if by_column:
        ncol, nrow = n_maps, 1
        col_w = [cell_w[views[0]]] * n_maps
    else:
        ncol, nrow = n_views, n_maps
        col_w = [cell_w[v] for v in views]
    has_titles = any(m.get("title") for m in maps)
    top_titles = has_titles and (by_column or n_maps == 1)
    row_labels = has_titles and not top_titles
    title_mm = 3.4 if top_titles else 0.0
    label_w = 4.0 if row_labels else 0.0
    content_w = sum(col_w) + (ncol - 1) * gap_mm
    W = 2 * margin_mm + label_w + content_w
    legend_mm = 0.0
    if legend:
        legend_mm += 2.8 if edge_color == "sign" else 0.0
        if node_color == "network":
            labels = [atlas.label_of(n, "short") for n in atlas.network_order]
            ncols_leg, col_leg = S.legend_columns(content_w, labels)
            legend_mm += 2.6 * int(np.ceil(len(labels) / ncols_leg)) + 0.6
    H = margin_mm + title_mm + nrow * row_h + (nrow - 1) * gap_mm + legend_mm + margin_mm
    fig = S.new_figure(W, H)

    shared_idx = None
    if shared and n_maps >= 2:
        shared_idx = set.intersection(*[set(m["edges"]["idx"].tolist()) for m in maps])
    w_scale = max((float(np.abs(m["edges"]["weight"]).max()) if m["edges"]["weight"].size else 1.0)
                  for m in maps) if share_scale else None
    size_scale = max(float(m["edges"]["strength"].max()) or 1.0 for m in maps) if share_scale else None
    k_max = max(m["edges"]["k"] for m in maps)
    f = ink_factor(k_max) if lw_range is None else 1.0
    lw = (LW_EDGE_MIN * max(f, 0.8), LW_EDGE_MAX * f) if lw_range is None else tuple(lw_range)
    alpha = ALPHA_EDGE * max(f, 0.8)
    scale = view_w / REF_VIEW_W

    report = {"maps": [], "views": list(views), "shared_edges": None, "ink_factor": round(f, 3),
              "view_scale": round(scale, 3)}
    x_start = margin_mm + label_w
    y = margin_mm + title_mm
    for r in range(nrow):
        x = x_start
        for c in range(ncol):
            m = maps[c] if by_column else maps[r]
            view = views[0] if by_column else views[c]
            w_cell = col_w[c]
            h_cell = cell_h[view]
            ax = S.ax_mm(fig, x, y + (row_h - h_cell) / 2.0, w_cell, h_cell)
            draw_outline(ax, view, scale=scale)
            info = draw_network(ax, atlas, m["edges"], view, node_size=node_size,
                                node_values=m.get("node_values"), node_color=node_color,
                                edge_color=edge_color, lw_range=lw, alpha=alpha,
                                size_scale=size_scale, w_scale=w_scale,
                                shared_idx=shared_idx, show_all_nodes=show_all_nodes, scale=scale)
            frame_view(ax, view, (w_cell, h_cell), frame=frame)
            mi = c if by_column else r
            if len(report["maps"]) <= mi:
                report["maps"].append({"title": m.get("title"), "rule": m["edges"]["rule"],
                                       "k_selected": m["edges"]["k"], "views": {}})
            report["maps"][mi]["views"][view] = info
            if top_titles and r == 0 and m.get("title"):
                if by_column:
                    S.text_mm(fig, x + w_cell / 2.0, margin_mm + title_mm - 0.8, m["title"],
                              ha="center", va="baseline")
                elif c == 0:
                    S.text_mm(fig, x_start + content_w / 2.0, margin_mm + title_mm - 0.8, m["title"],
                              ha="center", va="baseline")
            x += w_cell + gap_mm
        if row_labels and maps[r].get("title"):
            S.rot_text_mm(fig, margin_mm + 1.4, y + row_h / 2.0, maps[r]["title"])
        y += row_h + gap_mm
    if shared_idx is not None:
        report["shared_edges"] = len(shared_idx)
    if legend:
        y_leg = y - gap_mm + 1.0
        if edge_color == "sign":
            S.line_legend(fig, x_start + 0.5, y_leg,
                          [(S.SIGN_POS, 0.9, legend_labels[0]), (S.SIGN_NEG, 0.9, legend_labels[1])],
                          columns=2, col_mm=14.0)
            y_leg += 2.8
        if node_color == "network":
            labels = [atlas.label_of(n, "short") for n in atlas.network_order]
            ncols_leg, col_leg = S.legend_columns(content_w, labels)
            S.swatch_legend(fig, x_start + 0.5, y_leg + 0.2,
                            [(atlas.color_of(n), l) for n, l in zip(atlas.network_order, labels)],
                            columns=ncols_leg, col_mm=col_leg)
    report["layout"] = S.layout_check(fig)
    report["size_mm"] = [W, H]
    return fig, report


def _family_views(atlas, maps: list[dict], views: tuple, *, view_w: float, k: int, min_len: float,
                  edge_color, node_color: str, legend: bool, gap_mm: float, margin_mm: float,
                  share_scale: bool, lw_range, legend_labels, n_hubs: int) -> tuple:
    """The family look in the views asked for: columns = views, rows = maps (with
    one view the maps sit side by side).  ONE set of couplings per map is drawn
    in every view, with one line-width scale and the same disc for a region
    wherever it appears; a lateral view of one hemisphere shows the couplings
    within that hemisphere."""
    from . import family as F
    several = views != (F.LAT_VIEW,)
    metric = "mni" if several else "view"
    picked = [F.family_edges(m["values"], k, min_len, atlas, metric=metric) for m in maps]
    scale = F.family_scale(*picked, atlas=atlas) if share_scale else None
    n_maps, n_views = len(maps), len(views)
    by_column = n_views == 1 and n_maps > 1
    rel = VIEW_REL_W if "dorsal" in views else {}           # beside a dorsal view the lateral ones are wider
    cell_w = {v: view_w * rel.get(v, 1.0) for v in views}
    cell_h = {v: cell_w[v] * view_aspect(v) for v in views}
    mark_w = view_w * (VIEW_REL_W["sagittal"] if "dorsal" in views else 1.0)   # one mark size in every view
    row_h = max(cell_h.values())
    ncol, nrow = (n_maps, 1) if by_column else (n_views, n_maps)
    col_w = [cell_w[views[0]]] * n_maps if by_column else [cell_w[v] for v in views]
    has_titles = any(m.get("title") for m in maps)
    top_titles = has_titles and (by_column or n_maps == 1)
    row_labels = has_titles and not top_titles
    title_mm = 3.4 if top_titles else 0.0
    label_w = 4.0 if row_labels else 0.0
    content_w = sum(col_w) + (ncol - 1) * gap_mm
    W = 2 * margin_mm + label_w + content_w
    signed = isinstance(edge_color, str) and edge_color == "sign"
    by_network = node_color == "network"
    legend_mm = 0.0
    if legend:
        legend_mm += 2.8 if signed else 0.0
        if by_network:
            labels = [atlas.label_of(n, "short") for n in atlas.network_order]
            ncols_leg, col_leg = S.legend_columns(content_w, labels)
            legend_mm += 2.6 * int(np.ceil(len(labels) / ncols_leg)) + 0.6
    H = margin_mm + title_mm + nrow * row_h + (nrow - 1) * gap_mm + legend_mm + margin_mm
    fig = S.new_figure(W, H)

    where = "in the lateral view" if metric == "view" else "(distance of the centroids)"
    rule = f"top {int(k)} |w| among the pairs at least {min_len:g} mm apart {where} (family.family_edges)"
    shows = {"sagittal": "lateral, both hemispheres on the sagittal plane, anterior left",
             "left": "left hemisphere from the side, anterior left; couplings within the hemisphere",
             "right": "right hemisphere from the side, anterior right; couplings within the hemisphere",
             "dorsal": "from above, anterior up, left hemisphere on the left; all couplings"}
    report = {"look": "family", "views": list(views), "maps": [], "display_rule": rule,
              "view": "; ".join(f"{v}: {shows[v]}" for v in views),
              "marks": {"line_width": "linear in |w|", "disc_area": "linear in the region's summed |w| over ALL "
                        "the drawn couplings of the map (or in |node value|); a region is a disc in the views "
                        "where a coupling drawn there ends at it, a pale dot elsewhere",
                        "hubs": f"the {int(n_hubs)} largest discs",
                        "disc_colour": "network (hubs), a tint of it (other end points)" if by_network
                        else "one dark neutral"},
              "scale": None if scale is None else {"w_abs_max": scale[0], "strength_max": scale[1]}}
    iu = np.triu_indices(atlas.n, 1)
    cols = [atlas.color_of(n) for n in atlas.networks] if by_network else None
    kw = {} if lw_range is None else {"lw": tuple(lw_range)}
    x_start = margin_mm + label_w
    y = margin_mm + title_mm
    for r in range(nrow):
        x = x_start
        for c in range(ncol):
            mi = c if by_column else r
            m, (idx, val) = maps[mi], picked[mi]
            view = views[0] if by_column else views[c]
            w_cell, h_cell = col_w[c], cell_h[view]
            i, j = iu[0][idx], iu[1][idx]
            strength = np.zeros(atlas.n)
            np.add.at(strength, i, np.abs(val))
            np.add.at(strength, j, np.abs(val))
            hubs = [int(h) for h in np.argsort(-strength, kind="stable")[:int(n_hubs)] if strength[h] > 0]
            F.draw_family(fig, (x, y + (row_h - h_cell) / 2.0, w_cell), (idx, val), colour=edge_color,
                          n_hubs=n_hubs, scale=scale, node_values=m.get("node_values"), atlas=atlas,
                          view=view, strength=strength, hubs=hubs, node_colours=cols, mark_w=mark_w, **kw)
            seen = hemisphere_mask(atlas, view)
            if len(report["maps"]) <= mi:
                report["maps"].append({"title": m.get("title"), "rule": rule, "k_asked": int(k),
                                       "k_selected": int(len(idx)), "n_positive": int((val > 0).sum()),
                                       "n_negative": int((val < 0).sum()),
                                       "w_abs_max": float(np.abs(val).max()) if len(val) else 0.0,
                                       "n_regions_with_a_coupling": int((strength > 0).sum()),
                                       "hubs": [str(atlas.nodes["label"].iloc[h]) for h in hubs],
                                       "couplings_drawn": {}})
            report["maps"][mi]["couplings_drawn"][view] = int((seen[i] & seen[j]).sum())
            if top_titles and r == 0 and m.get("title"):
                if by_column:
                    S.text_mm(fig, x + w_cell / 2.0, margin_mm + title_mm - 0.8, m["title"],
                              ha="center", va="baseline")
                elif c == 0:
                    S.text_mm(fig, x_start + content_w / 2.0, margin_mm + title_mm - 0.8, m["title"],
                              ha="center", va="baseline")
            x += w_cell + gap_mm
        if row_labels and maps[r].get("title"):
            S.rot_text_mm(fig, margin_mm + 1.4, y + row_h / 2.0, maps[r]["title"])
        y += row_h + gap_mm
    if legend:
        y_leg = y - gap_mm + 1.0
        if signed:
            S.line_legend(fig, x_start + 0.5, y_leg,
                          [(S.SIGN_POS, 0.9, legend_labels[0]), (S.SIGN_NEG, 0.9, legend_labels[1])],
                          columns=2, col_mm=14.0)
            y_leg += 2.8
        if by_network:
            S.swatch_legend(fig, x_start + 0.5, y_leg + 0.2,
                            [(atlas.color_of(n), l) for n, l in zip(atlas.network_order, labels)],
                            columns=ncols_leg, col_mm=col_leg)
    report["layout"] = S.layout_check(fig)
    report["size_mm"] = [W, H]
    return fig, report


def family_figure(atlas, maps: list[dict], *, views=None, view_w: float = FAMILY_W, k: int = FAMILY_K,
                  min_len: float | None = None, edge_color="sign", node_color: str = "slate",
                  legend: bool = True, gap_mm: float = 2.5, margin_mm: float = 1.5, share_scale: bool = True,
                  lw_range=None, legend_labels=("Positive", "Negative"), n_hubs: int = 5) -> tuple:
    """Standalone figure in the "family brain" look (`family.draw_family`): a
    light silhouette with sulci, every region a small pale dot, a few thick
    couplings, the regions they join as discs with a white rim.

    maps = [{'title': str, 'values': N x N matrix or coupling vector,
             'node_values': optional (N,)}, ...]
    views None = one lateral brain per map with both hemispheres on the sagittal
    plane, the maps side by side.  A list such as ('left', 'dorsal', 'right')
    gives that row of views per map: the same couplings in each, one scale.
    Each map shows the `k` largest |value| among the pairs at least `min_len`
    mm apart (`family.family_edges`; None = its default; measured in the view
    for the single lateral brain, between centroids when several views are
    drawn) - mask the values first to restrict the choice (one sign, a
    threshold).  With `share_scale` the brains share one line-width and disc
    scale.  `view_w` is the width of one brain in mm (of the dorsal view when
    there is one; the lateral views beside it are wider).  `node_color`
    'network' colours the discs by network.  Returns (fig, report).
    """
    from . import family as F           # family reads the silhouette from this module
    min_len = F.MIN_LEN if min_len is None else float(min_len)
    views = tuple(views) if views else (F.LAT_VIEW,)
    if views != (F.LAT_VIEW,) or node_color == "network":
        return _family_views(atlas, maps, views, view_w=view_w, k=k, min_len=min_len, edge_color=edge_color,
                             node_color=node_color, legend=legend, gap_mm=gap_mm, margin_mm=margin_mm,
                             share_scale=share_scale, lw_range=lw_range, legend_labels=legend_labels,
                             n_hubs=n_hubs)
    picked = [F.family_edges(m["values"], k, min_len, atlas) for m in maps]
    scale = F.family_scale(*picked, atlas=atlas) if share_scale else None
    n_maps = len(maps)
    h = F.family_height(view_w)
    title_mm = 3.4 if any(m.get("title") for m in maps) else 0.0
    signed = isinstance(edge_color, str) and edge_color == "sign"
    legend_mm = 2.8 if legend and signed else 0.0
    W = 2 * margin_mm + n_maps * view_w + (n_maps - 1) * gap_mm
    H = margin_mm + title_mm + h + legend_mm + margin_mm
    fig = S.new_figure(W, H)
    rule = (f"top {int(k)} |w| among the pairs at least {min_len:g} mm apart in the lateral view "
            "(family.family_edges)")
    report = {"look": "family", "maps": [], "display_rule": rule,
              "view": "lateral: both hemispheres on the sagittal plane, anterior left",
              "marks": {"line_width": "linear in |w|", "disc_area": "linear in the region's summed |w| over "
                        "the drawn couplings (or in |node value|)", "hubs": f"the {int(n_hubs)} largest discs"},
              "scale": None if scale is None else {"w_abs_max": scale[0], "strength_max": scale[1]}}
    iu = np.triu_indices(atlas.n, 1)
    x = margin_mm
    for m, (idx, val) in zip(maps, picked):
        kw = {} if lw_range is None else {"lw": tuple(lw_range)}
        F.draw_family(fig, (x, margin_mm + title_mm, view_w), (idx, val), colour=edge_color,
                      n_hubs=n_hubs, scale=scale, node_values=m.get("node_values"), atlas=atlas, **kw)
        if m.get("title"):
            S.text_mm(fig, x + view_w / 2.0, margin_mm + title_mm - 0.8, m["title"],
                      ha="center", va="baseline")
        strength = np.zeros(atlas.n)
        np.add.at(strength, iu[0][idx], np.abs(val))
        np.add.at(strength, iu[1][idx], np.abs(val))
        hubs = [int(i) for i in np.argsort(-strength, kind="stable")[:int(n_hubs)] if strength[i] > 0]
        report["maps"].append({"title": m.get("title"), "rule": rule, "k_asked": int(k),
                               "k_selected": int(len(idx)), "n_positive": int((val > 0).sum()),
                               "n_negative": int((val < 0).sum()),
                               "w_abs_max": float(np.abs(val).max()) if len(val) else 0.0,
                               "n_regions_with_a_coupling": int((strength > 0).sum()),
                               "hubs": [str(atlas.nodes["label"].iloc[i]) for i in hubs]})
        x += view_w + gap_mm
    if legend_mm:
        S.line_legend(fig, margin_mm + 0.5, margin_mm + title_mm + h + 0.4,
                      [(S.SIGN_POS, 0.9, legend_labels[0]), (S.SIGN_NEG, 0.9, legend_labels[1])],
                      columns=2, col_mm=14.0)
    report["layout"] = S.layout_check(fig)
    report["size_mm"] = [W, H]
    return fig, report
