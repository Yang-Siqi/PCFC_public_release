#!/usr/bin/env python3
r"""Chord (circos-style) diagrams of parcel or network connections.

Ring: the left hemisphere occupies the LEFT half, the right hemisphere the RIGHT
half, both starting at the top and running down, so homologous networks face
each other across the vertical axis (visual at the top, default-mode at the
bottom for Yeo-7).  Each parcel is one equal arc segment; parcels are grouped
into network arcs painted with the Yeo LUT, separated by small gaps; the two
hemispheres are separated by larger gaps at the top and bottom.  Network
abbreviations sit just outside the ring, hemisphere labels in the top gap.

Custom sectors (``sectors=``): the large arcs may be the levels of ANY
categorical column of the node table instead of the two hemispheres - a
``role`` with Core / OBJ / CRE, a module, a lobe.  The sectors run clockwise
from the top in the order given (or of first appearance), separated by the
sector gap; inside a sector the parcels keep the network colour band (networks
in atlas order, then parcel id), so the ring still says which networks a
sector is made of.  A thin arc and the sector's name sit outside the ring and
the networks are named in a swatch legend.  A parcel without a level is left
off the ring, and so are its edges; the report counts both.

Chords:
  * parcel level - one cubic Bezier per edge, pulled toward the centre;
    colour = sign (brick / steel), width and opacity grow with |w|;
  * network level - the connections are summed per network pair and drawn as
    classic chord ribbons whose widths at the ring are proportional to the
    summed |w|, each network arc split among its partners; a ribbon is coloured
    by the sign of the net sum (or by the source network on request).
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Arc, PathPatch, Wedge
from matplotlib.path import Path as MPath

from . import style as S
from .atlas import order_indices

RING_R = 1.0          # outer radius of the parcel ring (data units)
RING_W = 0.075        # ring thickness
LABEL_PAD = 0.055     # gap between ring and network labels
NET_GAP_DEG = 1.6     # between networks
HEMI_GAP_DEG = 9.0    # between hemispheres (top and bottom)
SECTOR_GAP_DEG = 8.0  # between custom sectors
SECTOR_ARC_PAD = 0.028    # gap between the ring and a sector's arc
SECTOR_LABEL_PAD = 0.07   # gap between that arc and the middle of the sector's name
LW_SECTOR = 0.6       # pt, the sector arc
CTRL = 0.28           # chord control-point radius (0 = through the centre)


def sector_layout(atlas, sectors, sector_order=None, sector_gap: float = SECTOR_GAP_DEG) -> dict:
    """Ring whose large arcs are the levels of `sectors` (one value per parcel in
    atlas order; None = the parcel is not drawn).

    The first sector starts just right of the top and the ring runs clockwise.
    Inside a sector: networks in atlas order, then parcel id - the same parcels
    always land on the same arcs.  `sector_order` must name every level once;
    None = order of first appearance (by parcel id).
    Returns the `ring_layout` dict plus 'sectors': [{'name','a0','a1','n'}],
    'on_ring' (N,) bool, and per block 'sector' and 'members'.
    """
    level = np.array([None if s is None else str(s) for s in sectors], dtype=object)
    if level.size != atlas.n:
        raise ValueError(f"{level.size} sector values for {atlas.n} parcels")
    on = np.array([s is not None for s in level])
    seen = list(dict.fromkeys(level[on]))
    if not seen:
        raise ValueError("no parcel has a sector")
    if sector_order is None:
        order = seen
    else:
        order = [str(s) for s in sector_order]
        if len(set(order)) != len(order) or set(order) != set(seen):
            raise ValueError(f"the sector order must name every level exactly once: asked {order}, "
                             f"the column holds {seen}")
    nets = atlas.networks
    rank = {net: k for k, net in enumerate(atlas.network_order)}
    groups = []                                         # (sector, network, member indices)
    for s in order:
        idx = np.flatnonzero(level == s)
        idx = idx[np.argsort([rank.get(nets[i], len(rank)) for i in idx], kind="stable")]
        for net in dict.fromkeys(nets[idx]):
            groups.append((s, net, idx[nets[idx] == net]))
    n_on = int(on.sum())
    span = 360.0 - len(order) * sector_gap - (len(groups) - len(order)) * NET_GAP_DEG
    if span <= 0:
        raise ValueError("the sector and network gaps leave no room for the parcels")
    per = span / n_on
    parcel = np.full((atlas.n, 2), np.nan)
    blocks, spans, perm = [], [], []
    a = 90.0 - sector_gap / 2.0
    for s in order:
        start = a
        for sec, net, members in [g for g in groups if g[0] == s]:
            m = len(members)
            blocks.append({"network": net, "hemisphere": None, "sector": sec, "members": members,
                           "a0": a - per * m, "a1": a})
            for k, p in enumerate(members):
                parcel[p] = [a - per * (k + 1), a - per * k]
            perm.extend(members.tolist())
            a -= per * m + NET_GAP_DEG
        a += NET_GAP_DEG                                # no network gap after a sector's last block ...
        spans.append({"name": s, "a0": a, "a1": start, "n": int((level == s).sum())})
        a -= sector_gap                                 # ... the sector gap instead
    return {"perm": np.array(perm), "blocks": blocks, "parcel": parcel, "hemis": [],
            "sectors": spans, "on_ring": on}


def ring_layout(atlas, order: str = "hemi-network", sectors=None, sector_order=None,
                sector_gap: float = SECTOR_GAP_DEG) -> dict:
    """Angles (degrees, counter-clockwise from +x) of every parcel arc.

    Returns {'perm', 'blocks': [{'network','hemisphere','a0','a1'}],
             'parcel': (N, 2) [a0, a1] per parcel in ATLAS index order}.
    With `sectors` the ring is `sector_layout`'s instead of the two hemispheres.
    """
    if sectors is not None:
        return sector_layout(atlas, sectors, sector_order, sector_gap)
    perm, blocks = order_indices(atlas, order)
    hemis = list(dict.fromkeys(b["hemisphere"] for b in blocks))
    n_par = {h: sum(b["stop"] - b["start"] for b in blocks if b["hemisphere"] == h) for h in hemis}
    n_blk = {h: sum(1 for b in blocks if b["hemisphere"] == h) for h in hemis}
    parcel = np.zeros((atlas.n, 2))
    out_blocks = []
    if len(hemis) == 2:
        # each hemisphere gets 180 - HEMI_GAP degrees, starting at the top
        for hi, h in enumerate(hemis):
            span = 180.0 - HEMI_GAP_DEG - (n_blk[h] - 1) * NET_GAP_DEG
            per = span / max(n_par[h], 1)
            # LH (first): from 90 + gap/2 going counter-clockwise (increasing angle)
            # RH (second): from 90 - gap/2 going clockwise (decreasing angle)
            a = 90.0 + HEMI_GAP_DEG / 2.0 if hi == 0 else 90.0 - HEMI_GAP_DEG / 2.0
            sgn = +1.0 if hi == 0 else -1.0
            for b in [b for b in blocks if b["hemisphere"] == h]:
                m = b["stop"] - b["start"]
                a_end = a + sgn * per * m
                out_blocks.append({"network": b["network"], "hemisphere": h,
                                   "a0": min(a, a_end), "a1": max(a, a_end)})
                for k in range(m):
                    p = perm[b["start"] + k]
                    s, e = a + sgn * per * k, a + sgn * per * (k + 1)
                    parcel[p] = [min(s, e), max(s, e)]
                a = a_end + sgn * NET_GAP_DEG
    else:
        span = 360.0 - len(blocks) * NET_GAP_DEG
        per = span / atlas.n
        a = 90.0
        for b in blocks:
            m = b["stop"] - b["start"]
            out_blocks.append({"network": b["network"], "hemisphere": b["hemisphere"],
                               "a0": a - per * m, "a1": a})
            for k in range(m):
                p = perm[b["start"] + k]
                parcel[p] = [a - per * (k + 1), a - per * k]
            a -= per * m + NET_GAP_DEG
    return {"perm": perm, "blocks": out_blocks, "parcel": parcel, "hemis": hemis}


def _pol(r, deg):
    t = np.deg2rad(deg)
    return np.array([r * np.cos(t), r * np.sin(t)])


def _chord_path(a_deg, b_deg, r=RING_R - RING_W, ctrl=CTRL):
    p0, p3 = _pol(r, a_deg), _pol(r, b_deg)
    p1, p2 = p0 * ctrl, p3 * ctrl
    return MPath([p0, p1, p2, p3], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])


def _arc_points(r, a0, a1, n=12):
    t = np.deg2rad(np.linspace(a0, a1, n))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _ribbon_path(a0, a1, b0, b1, r=RING_R - RING_W, ctrl=CTRL):
    """Filled ribbon: arc a0->a1, bezier to b0, arc b0->b1, bezier back to a0."""
    verts, codes = [], []
    arc_a = _arc_points(r, a0, a1)
    verts.append(arc_a[0]); codes.append(MPath.MOVETO)
    for p in arc_a[1:]:
        verts.append(p); codes.append(MPath.LINETO)
    pa1, pb0 = _pol(r, a1), _pol(r, b0)
    verts += [pa1 * ctrl, pb0 * ctrl, pb0]; codes += [MPath.CURVE4] * 3
    arc_b = _arc_points(r, b0, b1)
    for p in arc_b[1:]:
        verts.append(p); codes.append(MPath.LINETO)
    pb1, pa0 = _pol(r, b1), _pol(r, a0)
    verts += [pb1 * ctrl, pa0 * ctrl, pa0]; codes += [MPath.CURVE4] * 3
    verts.append(pa0); codes.append(MPath.CLOSEPOLY)
    return MPath(np.array(verts), codes)


def _upright(deg: float) -> float:
    """Rotation of a text that runs along the ring at angle `deg` and stays readable."""
    rot = (deg - 90.0 + 180.0) % 360.0 - 180.0
    return rot - 180.0 if rot > 90.0 else rot + 180.0 if rot < -90.0 else rot


def draw_ring(ax, atlas, layout: dict, label_kind: str = "abbrev", labels: bool = True,
              hemi_labels: bool = True) -> None:
    if layout.get("sectors"):
        # custom sectors: an arc and the sector's name outside the ring; the networks
        # inside a sector are too many and too short to label there (swatch legend)
        for b in layout["blocks"]:
            ax.add_patch(Wedge((0, 0), RING_R, b["a0"], b["a1"], width=RING_W,
                               facecolor=atlas.color_of(b["network"]), edgecolor="none", zorder=3))
        r = RING_R + SECTOR_ARC_PAD
        for s in layout["sectors"]:
            ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=s["a0"], theta2=s["a1"], lw=LW_SECTOR,
                             edgecolor=S.INK, capstyle="butt", zorder=3))
            if labels:
                mid = (s["a0"] + s["a1"]) / 2.0
                x, y = _pol(r + SECTOR_LABEL_PAD, mid)
                ax.text(x, y, s["name"], rotation=_upright(mid), rotation_mode="anchor", ha="center",
                        va="center", fontsize=S.PT_BODY, color=S.INK, zorder=5)
        return
    for b in layout["blocks"]:
        ax.add_patch(Wedge((0, 0), RING_R, b["a0"], b["a1"], width=RING_W,
                           facecolor=atlas.color_of(b["network"]), edgecolor="none", zorder=3))
        if labels:
            mid = (b["a0"] + b["a1"]) / 2.0
            x, y = _pol(RING_R + LABEL_PAD, mid)
            rot = mid if np.cos(np.deg2rad(mid)) >= 0 else mid + 180.0
            ha = "left" if np.cos(np.deg2rad(mid)) >= 0 else "right"
            ax.text(x, y, atlas.label_of(b["network"], label_kind), rotation=rot,
                    rotation_mode="anchor", ha=ha, va="center", fontsize=S.PT_BODY,
                    color=S.INK, zorder=5)
    if hemi_labels and len(layout["hemis"]) == 2:
        for hh, sgn in zip(layout["hemis"], (-1.0, 1.0)):
            ax.text(sgn * 0.16, RING_R + 0.02, hh, ha="center", va="bottom",
                    fontsize=S.PT_DENSE, color=S.MUTED, zorder=5)


def ink_factor(k: int, ref: int = 80) -> float:
    """Stroke scale for k chords (1 at <= ref chords, floor 0.45)."""
    return float(np.clip(np.sqrt(ref / max(k, 1)), 0.45, 1.0))


def draw_parcel_chords(ax, layout: dict, edges: dict, *, edge_color: str = "sign",
                       lw_range=None, alpha_range=(0.45, 0.95), w_scale=None) -> dict:
    ij, w = edges["ij"], edges["weight"]
    on = layout.get("on_ring")
    n_off = 0
    if on is not None:                                  # a parcel left off the ring takes its edges with it
        keep = on[ij[:, 0]] & on[ij[:, 1]]
        n_off = int((~keep).sum())
        ij, w = ij[keep], w[keep]
    f = ink_factor(len(w)) if lw_range is None else 1.0
    lw_range = (0.35 * max(f, 0.7), 1.1 * f) if lw_range is None else tuple(lw_range)
    alpha_range = (alpha_range[0] * max(f, 0.8), alpha_range[1] * max(f, 0.85))
    wmax = w_scale or (float(np.abs(w).max()) if w.size else 1.0)
    mids = layout["parcel"].mean(axis=1)
    order = np.argsort(np.abs(w))
    for k in order:
        i, j = ij[k]
        f = min(abs(w[k]) / wmax, 1.0)
        col = (S.SIGN_POS if w[k] > 0 else S.SIGN_NEG) if edge_color == "sign" else edge_color
        ax.add_patch(PathPatch(_chord_path(mids[i], mids[j]), facecolor="none", edgecolor=col,
                               lw=lw_range[0] + (lw_range[1] - lw_range[0]) * f,
                               alpha=alpha_range[0] + (alpha_range[1] - alpha_range[0]) * f,
                               capstyle="round", zorder=2))
    info = {"n_edges_drawn": int(len(w)), "n_positive": int((w > 0).sum()),
            "n_negative": int((w < 0).sum()), "w_abs_max": float(wmax),
            "lw_range": [round(lw_range[0], 3), round(lw_range[1], 3)]}
    if on is not None:
        sector = {p: b["sector"] for b in layout["blocks"] for p in b["members"]}
        within = int(sum(sector[i] == sector[j] for i, j in ij))
        info.update({"n_edges_off_ring": n_off, "n_edges_within_sector": within,
                     "n_edges_between_sectors": int(len(w)) - within})
    return info


def draw_network_ribbons(ax, atlas, layout: dict, matrix: np.ndarray, *, stat: str = "sum",
                         ribbon_color: str = "sign", alpha: float = 0.75, min_frac: float = 0.0,
                         within: bool = False) -> dict:
    """Classic chord ribbons between network arcs (per hemisphere block, or per
    sector block when the ring has custom sectors).

    Each block's arc is split among its partners in proportion to the summed
    |w|, so ribbon width at the ring IS the aggregate.  Within-block sums are
    left out unless `within` is set (they become petals hugging the ring)."""
    blocks = layout["blocks"]
    perm = layout["perm"]
    nodes = atlas.nodes
    members = []
    for b in blocks:
        if "members" in b:                              # sector x network block
            members.append(np.sort(b["members"]))
            continue
        m = ((nodes["network"] == b["network"]) & (nodes["hemisphere"] == b["hemisphere"])).to_numpy()
        members.append(np.flatnonzero(m))
    G = len(blocks)
    Wm = np.zeros((G, G))
    for a in range(G):
        for b in range(a, G):
            blk = matrix[np.ix_(members[a], members[b])]
            vals = blk[np.triu_indices(len(members[a]), 1)] if a == b else blk.reshape(-1)
            v = vals.sum() if stat == "sum" else (np.count_nonzero(vals) if stat == "count" else vals.mean())
            Wm[a, b] = Wm[b, a] = v
    mag = np.abs(Wm)
    if not within:
        np.fill_diagonal(mag, 0.0)
    total = mag.sum(axis=1) + np.diag(mag)          # within-block flow uses both ends
    # allocate each block's arc among its partners, partners ordered by angle
    mid = np.array([(b["a0"] + b["a1"]) / 2.0 for b in blocks])
    cursor = {}
    alloc = {}
    for a in range(G):
        a0, a1 = blocks[a]["a0"], blocks[a]["a1"]
        span = a1 - a0
        partners = [b for b in range(G) if mag[a, b] > 0]
        # order partners so ribbons do not cross more than necessary:
        # walk them by relative angle around the circle
        partners.sort(key=lambda b: ((mid[b] - mid[a]) % 360.0))
        pos = a0
        for b in partners:
            frac = mag[a, b] / total[a] if total[a] > 0 else 0.0
            width = span * frac * (2.0 if b == a else 1.0)
            alloc[(a, b)] = (pos, pos + width)
            pos += width
    thresh = min_frac * mag.max() if mag.size else 0.0
    n_drawn = 0
    for a in range(G):
        for b in range(a, G):
            if mag[a, b] <= thresh or mag[a, b] == 0:
                continue
            s0, s1 = alloc[(a, b)]
            if a == b:
                half = (s1 - s0) / 2.0
                t0, t1 = s0 + half, s1
                s1 = s0 + half
            else:
                t0, t1 = alloc[(b, a)]
            if ribbon_color == "sign":
                col = S.SIGN_POS if Wm[a, b] > 0 else S.SIGN_NEG
            elif ribbon_color == "network":
                col = atlas.color_of(blocks[a]["network"])
            else:
                col = ribbon_color
            ax.add_patch(PathPatch(_ribbon_path(s0, s1, t0, t1, ctrl=0.62 if a == b else CTRL),
                                   facecolor=col, edgecolor=col, lw=0.15, alpha=alpha, zorder=2))
            n_drawn += 1
    return {"n_ribbons": n_drawn, "stat": stat, "within_blocks": within,
            "blocks": [f"{b.get('sector') or b['hemisphere']} {b['network']}" for b in blocks],
            "block_matrix_abs_max": float(mag.max()) if mag.size else 0.0}


def chord_figure(atlas, *, edges: dict | None = None, matrix: np.ndarray | None = None,
                 level: str = "parcel", size_mm: float = 60.0, title: str | None = None,
                 edge_color: str = "sign", ribbon_color: str = "sign", stat: str = "sum",
                 legend: bool = True, label_kind: str = "abbrev", frame: bool = False,
                 legend_labels=("Positive", "Negative"), lw_range=None, within: bool = False,
                 sectors=None, sector_order=None, sector_gap: float = SECTOR_GAP_DEG,
                 sector_source: dict | None = None):
    """Standalone chord figure. Returns (fig, report).

    `sectors`: one level per parcel (atlas order, None = leave the parcel out)
    turns the two hemisphere halves into custom sectors (`sector_layout`);
    `sector_source` ({'column', 'source'}, as `atlas.node_column` returns it)
    is copied into the report."""
    margin = 1.5
    title_mm = 3.4 if title else 0.0
    legend_mm = 3.2 if legend and (edge_color == "sign" or ribbon_color == "sign") else 0.0
    layout = ring_layout(atlas, sectors=sectors, sector_order=sector_order, sector_gap=sector_gap)
    nets_mm, net_entries = 0.0, []
    if legend and layout.get("sectors") and len(layout["blocks"]) > len(layout["sectors"]):
        # the networks of a sector ring are named below it, in atlas order (a ring
        # whose sectors are one network each needs no key: the sector names say it)
        shown = {b["network"] for b in layout["blocks"]}
        net_entries = [(atlas.color_of(n), atlas.label_of(n, label_kind)) for n in atlas.network_order
                       if n in shown]
        net_entries += [(atlas.color_of(n), atlas.label_of(n, label_kind)) for n in sorted(shown)
                        if n not in atlas.network_order]
        n_cols, col_mm = S.legend_columns(size_mm, [l for _, l in net_entries])
        col_mm = max(col_mm, size_mm / n_cols)          # spread the columns over the ring's width
        nets_mm = 2.6 * int(np.ceil(len(net_entries) / n_cols)) + 0.6
    W = size_mm + 2 * margin
    H = margin + title_mm + size_mm + legend_mm + nets_mm + margin
    fig = S.new_figure(W, H)
    if title:
        S.text_mm(fig, margin, margin + 2.4, title, fontweight="bold")
    ax = S.ax_mm(fig, margin, margin + title_mm, size_mm, size_mm)
    lim = RING_R + LABEL_PAD + 0.22
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    S.frame_axes(ax, on=frame)
    ax.patch.set_alpha(0.0)
    draw_ring(ax, atlas, layout, label_kind=label_kind)
    if level == "network":
        if matrix is None:
            raise ValueError("network-level chords need the full matrix")
        info = draw_network_ribbons(ax, atlas, layout, matrix, stat=stat, ribbon_color=ribbon_color,
                                    within=within)
    else:
        if edges is None:
            raise ValueError("parcel-level chords need a selection of edges")
        info = draw_parcel_chords(ax, layout, edges, edge_color=edge_color, lw_range=lw_range)
        info["rule"] = edges["rule"]
    if legend_mm:
        S.line_legend(fig, margin + 0.5, margin + title_mm + size_mm + 0.6,
                      [(S.SIGN_POS, 1.1, legend_labels[0]), (S.SIGN_NEG, 1.1, legend_labels[1])],
                      columns=2, col_mm=14.0)
    if net_entries:
        S.swatch_legend(fig, margin + 0.5, margin + title_mm + size_mm + legend_mm + 0.6, net_entries,
                        columns=n_cols, col_mm=col_mm)
    report = {"kind": f"chord_{level}", "size_mm": [W, H], **info}
    if layout.get("sectors"):
        on = layout["on_ring"]
        report["sectors"] = {
            **(sector_source or {}),
            "order": [s["name"] for s in layout["sectors"]],
            "order_from": "given" if sector_order is not None else "first appearance by parcel id",
            "counts": {s["name"]: s["n"] for s in layout["sectors"]},
            "gap_deg": sector_gap,
            "inside_a_sector": "networks in atlas order, then parcel id; clockwise from the top",
            "n_parcels_on_ring": int(on.sum()), "n_parcels_off_ring": int((~on).sum()),
            "blocks": [{"sector": b["sector"], "network": b["network"], "n": int(len(b["members"]))}
                       for b in layout["blocks"]]}
    report["layout"] = S.layout_check(fig)
    return fig, report
