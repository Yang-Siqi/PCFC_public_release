#!/usr/bin/env python3
r"""Anatomical regions on a glass hemisphere: the `regions` picture.

    Library(extra=None)                         the anatomy: assets/regions/library.json (+ --library files)
    plan_regions(table, panels=None, ...)       read the tables, resolve the anatomy, render the brains
    regions_figure(plan, width=None, ...)       -> (fig, report): the picture on its own page
    RegionsBlock(plan).height(w) / .draw(...)   the same picture inside a box of a composed page

What it draws.  One panel per group of regions (a lobe, a system, a stimulation target): a
lateral view of one hemisphere of the MNI152 template seen as glass - the folds of its surface
as a faint x-ray, the outline as a thin grey line - and in it the regions of the group, each
painted in the colour of its category and shaded as a solid, nearer regions in front of
farther ones.  A callout names every region: a white box framed in the colour of the
category, a marker that repeats the category in shape (so the picture still reads in
greyscale), black text, a leader to the region.  Above the brain the panel's name (bold, in a
box framed in the panel's category colour) and one line of reference numbers (n, share, p);
under it the entries of the panel that belong to none of its drawn regions.  One legend for
the figure.

Anatomy.  A region is a union of atlas labels cut by half-spaces, or an ellipsoid where no
atlas has the structure: `assets/regions/library.json`, which writes down every
approximation; the note goes into the report and into the caption draft.  The atlas
(Harvard-Oxford, fetched by nilearn into ~/nilearn_data on first use) and the template
(the ICBM 2009 grey- and white-matter maps nilearn ships) are both in MNI152 space, so a
region sits where the atlas puts it.  The glass brain is the template's cerebrum of one
hemisphere (grey + white matter, ventricles filled; cerebellum and brainstem left out).

What the marks mean (say it in the caption): fill and box frame = category; marker = category
again; dashed outline and box = a category marked untested; the number in a callout is
whatever the label template prints (n by default).  Which regions are drawn, how they are
grouped and the approximations of the library are display choices, not results.
"""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import style as S

LIB_PATH = S.ASSETS / "regions" / "library.json"
VIEWS = ("left", "right")
GRID_ATLAS = "cort-maxprob-thr25-1mm"      # its 1 mm MNI152 grid is the grid of every volume here
PAD_MNI = 2.0                              # mm of MNI space round the silhouette in the view image

# ------------------------------------------------------------------ look (sizes in pt unless said)
XRAY_ALPHA = 0.11          # opacity of one face of the glass seen edge-on
XRAY_POWER = 2.5           # how fast that opacity falls as the face turns toward the viewer
XRAY_INK = S.mix(S.INK, S.NODE_SLATE, 0.30)
GLASS_FILL = S.tint(S.FILL, 0.55)          # the body of the glass hemisphere
VEIL = 0.40                # the glass drawn again over the regions at this fraction (they sit inside it)
FILL_ALPHA = 0.86          # opacity of one region
LIGHT = (0.45, 0.70)       # light from the front (anterior on the page's left) and above
LW_SILHOUETTE = 0.45
LW_REGION = 0.6
LW_BOX = 0.6
LW_TITLE_BOX = 0.8
LW_LEADER = 0.4
LEADER_DOT = 1.6           # diameter of the dot where a leader ends
DASH = (0, (3.2, 2.0))     # untested: outline and box (scaled by the line width, as matplotlib does)
MARKER_PT = {"^": 4.2, "v": 4.2, "o": 3.5, "D": 3.2, "s": 3.3, "P": 3.8, "X": 3.8, "h": 3.8}
TEXT_PT = S.PT_DENSE       # callouts, legend, unassigned entries
TITLE_PT = S.PT_BODY       # the panel's name
ANN_PT = S.PT_BODY         # the reference line: its sub- and superscripts (p_FDR, 10^-7) print at 0.75 x 7 pt

# ------------------------------------------------------------------ geometry (mm)
BRAIN_W = 40.0             # default width of one brain
SIDE = 8.0                 # default room on each side of the brain inside a panel
COL_GAP = 4.0              # between panels of a row
ROW_GAP = 4.0              # between rows of panels
BOX_PAD = (0.75, 0.45)     # inside a callout box (x, y)
MARK_GAP = 0.7             # marker -> text
LANE_GAP = 1.2             # between boxes of a lane
SIL_GAP = 1.1              # box -> silhouette
LABEL_W = 27.0             # longest line of a callout before it wraps
MATH_RC = {"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
           "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.fallback": None}

# ------------------------------------------------------------------ categories
_POS = {"positive", "pos", "+", "increase", "increased", "up", "higher"}
_NEG = {"negative", "neg", "-", "decrease", "decreased", "down", "lower"}
NEUTRALS = [S.GROUPS[5], S.GROUPS[2], S.GROUPS[4], S.GROUPS[1], S.GROUPS[6]]   # tested, neither sign
NEUTRAL_MARKERS = ["D", "s", "P", "X", "h"]
UNTESTED_FILL = S.mix(S.CONTEXT, S.NODE_SLATE, 0.40)
UNTESTED_LINE = S.NODE_SLATE
UNCLASSIFIED = "unclassified"


def _norm(s) -> str:
    return re.sub(r"[\s_]+", " ", str(s).strip().lower())


def is_untested(key: str) -> bool:
    k = _norm(key)
    return k.startswith(("not tested", "untested", "not assessed")) or k in {"n/a", "na", "insufficient", "too few"}


@dataclass
class Category:
    key: str
    label: str            # legend text
    word: str             # the word of the reference line ({category})
    colour: str
    marker: str
    untested: bool = False
    role: str = "neutral"

    @property
    def fill(self) -> str:
        return UNTESTED_FILL if self.untested else self.colour

    @property
    def line(self) -> str:
        return UNTESTED_LINE if self.untested else S.shade(self.colour, 0.12)

    @property
    def frame(self) -> str:
        return UNTESTED_LINE if self.untested else self.colour

    def describe(self) -> dict:
        return {"key": self.key, "label": self.label, "colour": self.colour, "fill": self.fill,
                "marker": self.marker, "untested": self.untested, "role": self.role}


def make_categories(keys, order=None, labels=None, colours=None, untested=None) -> dict:
    """{key: Category} in legend order.  Roles come from the names (positive / negative /
    untested), unless `untested` names the untested keys; `colours` and `labels` override."""
    labels, colours = dict(labels or {}), dict(colours or {})
    keys = list(dict.fromkeys([k for k in (order or []) if k] + [k for k in keys if k]))
    marked = {_norm(k) for k in (untested or [])}
    out, k_neutral = {}, 0
    for key in keys:
        n = _norm(key)
        unt = (n in marked) if untested else is_untested(key)
        if n == UNCLASSIFIED:
            cat = Category(key, labels.get(key, "Unclassified"), key, S.CONTEXT, "o", False, "unclassified")
        elif unt:
            cat = Category(key, labels.get(key, key), key, UNTESTED_LINE, "o", True, "untested")
        elif n in _POS:
            cat = Category(key, labels.get(key, key), key, S.SIGN_POS, "^", False, "positive")
        elif n in _NEG:
            cat = Category(key, labels.get(key, key), key, S.SIGN_NEG, "v", False, "negative")
        else:
            if k_neutral >= len(NEUTRALS):
                raise ValueError(f"{len(keys)} categories: more than {len(NEUTRALS)} that are neither positive, "
                                 "negative nor untested cannot be told apart; merge some of them")
            cat = Category(key, labels.get(key, key), key, NEUTRALS[k_neutral], NEUTRAL_MARKERS[k_neutral])
            k_neutral += 1
        if key in colours:
            cat.colour = colours[key]
        out[key] = cat
    return out


# ------------------------------------------------------------------ volumes
@lru_cache(maxsize=None)
def _harvard_oxford(name: str):
    """(labels [X, Y, Z] int32, affine, label names, image) of a Harvard-Oxford map, through nilearn."""
    import nibabel as nib
    from nilearn import datasets
    try:
        at = datasets.fetch_atlas_harvard_oxford(name, verbose=0)
    except Exception as exc:                                        # no network on the first use, ...
        raise RuntimeError(f"nilearn could not fetch the Harvard-Oxford atlas {name!r} ({exc}). It is downloaded "
                           "once into ~/nilearn_data; run again with a network connection, or define the regions "
                           "on your own atlas with --library (references/brain/regions.md)") from exc
    img = at.maps if not isinstance(at.maps, (str, Path)) else nib.load(str(at.maps))
    A = img.affine
    if not np.allclose(A[:3, :3], np.diag(np.diag(A[:3, :3]))) or np.any(np.diag(A)[:3] <= 0):
        raise RuntimeError(f"unexpected orientation of the Harvard-Oxford map {name!r}: {A[:3, :3].tolist()}")
    return np.asarray(img.dataobj).astype(np.int32), A, [str(l) for l in at.labels], img


@lru_cache(maxsize=1)
def grid() -> dict:
    """The 1 mm MNI152 grid of every volume: shape, affine, the coordinates along each axis."""
    d, A, _, img = _harvard_oxford(GRID_ATLAS)
    axes = [A[i, 3] + np.arange(d.shape[i]) * A[i, i] for i in range(3)]
    return {"shape": d.shape, "affine": A, "axes": axes, "img": img, "step": float(A[0, 0])}


def _xyz():
    X, Y, Z = grid()["axes"]
    return X[:, None, None], Y[None, :, None], Z[None, None, :]


def _side(hemi: str) -> np.ndarray:
    X, _, _ = _xyz()
    return (X < 0) if hemi == "left" else (X > 0)


@lru_cache(maxsize=2)
def hemisphere_mesh(hemi: str):
    """Vertices (MNI mm) and faces of the template's cerebrum of one hemisphere."""
    from nilearn import datasets, image
    from scipy import ndimage as ndi
    from skimage import measure
    g = grid()
    gm = image.resample_to_img(datasets.load_mni152_gm_template(resolution=1), g["img"],
                               interpolation="continuous", force_resample=True, copy_header=True)
    wm = image.resample_to_img(datasets.load_mni152_wm_template(resolution=1), g["img"],
                               interpolation="continuous", force_resample=True, copy_header=True)
    tissue = ndi.gaussian_filter(np.asarray(gm.dataobj, np.float32) + np.asarray(wm.dataobj, np.float32), 0.6)
    sub, _, names, _ = _harvard_oxford("sub-maxprob-thr25-1mm")
    H = hemi.capitalize()
    cerebral = [names.index(n) for n in names if n.startswith(H) and n != f"{H} Lateral Ventricle"]
    vent = sub == names.index(f"{H} Lateral Ventricle")
    side = _side(hemi)
    cerebrum = ndi.binary_dilation(np.isin(sub, cerebral) | vent, iterations=2) & side
    solid = ((tissue > 0.5) & cerebrum) | (vent & side)
    solid = ndi.binary_fill_holes(solid)
    lab, n = ndi.label(solid)
    if n > 1:                                                      # the hemisphere, not specks at its edge
        solid = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    F = ndi.gaussian_filter(solid.astype(np.float32), 0.8)
    v, f, _, _ = measure.marching_cubes(F, 0.5)
    v = v * g["step"] + g["affine"][:3, 3]
    return v.astype(np.float64), f.astype(np.int64)


def project(xyz: np.ndarray, hemi: str) -> np.ndarray:
    """MNI -> the lateral view of `hemi`: anterior toward the face (left view: page left), superior up."""
    y = xyz[:, 1]
    return np.column_stack([-y if hemi == "left" else y, xyz[:, 2]])


def _offscreen(extent, size, draw) -> np.ndarray:
    """RGBA float [rows, cols, 4] (row 0 = top) of what `draw(ax)` puts into `extent`."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    nu, nv = size
    fig = Figure(figsize=((nu + 0.25) / 100.0, (nv + 0.25) / 100.0), dpi=100)    # int() of the size is nu, nv
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, nu / (nu + 0.25), nv / (nv + 0.25)])
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    draw(ax)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.float32) / 255.0
    if buf.shape[:2] != (nv, nu):
        raise RuntimeError(f"offscreen canvas is {buf.shape[:2]}, expected {(nv, nu)}")
    return buf


@lru_cache(maxsize=4)
def glass_view(hemi: str, res: float) -> dict:
    """The glass hemisphere in its lateral view on a grid of `res` mm (MNI) per pixel."""
    import matplotlib
    from matplotlib.collections import PolyCollection
    from scipy import ndimage as ndi
    from skimage import measure
    if hemi not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, not {hemi!r}")
    v, f = hemisphere_mesh(hemi)
    uv = project(v, hemi)
    u0, v0 = uv.min(axis=0) - PAD_MNI
    u1, v1 = uv.max(axis=0) + PAD_MNI
    nu, nv = int(np.ceil((u1 - u0) / res)), int(np.ceil((v1 - v0) / res))
    extent = (float(u0), float(u0 + nu * res), float(v0), float(v0 + nv * res))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    grazing = (1.0 - np.abs(n[:, 0])) ** XRAY_POWER
    tris = uv[f]

    def xray(ax):
        rgba = np.zeros((len(f), 4))
        rgba[:, :3] = matplotlib.colors.to_rgb(XRAY_INK)
        rgba[:, 3] = np.clip(XRAY_ALPHA * grazing, 0.0, 1.0)
        ax.add_collection(PolyCollection(tris, facecolors=rgba, edgecolors="none", linewidths=0,
                                         antialiaseds=False))

    def body(ax):
        ax.add_collection(PolyCollection(tris, facecolors="k", edgecolors="k", linewidths=0.25, antialiaseds=True))

    xr = _offscreen(extent, (nu, nv), xray)
    sil = _offscreen(extent, (nu, nv), body)[..., 3]
    sil = ndi.gaussian_filter(sil, 0.6)
    inside = sil > 0.5
    cols_any = inside.any(axis=0)
    top = np.where(cols_any, np.argmax(inside, axis=0), nv)                     # first row inside, per column
    bottom = np.where(cols_any, nv - 1 - np.argmax(inside[::-1], axis=0), -1)
    contours = []
    for cc in measure.find_contours(np.pad(sil, 1), 0.5):
        if len(cc) > 40:
            cc = cc - 1.0
            contours.append(np.column_stack([extent[0] + (cc[:, 1] + 0.5) * res, extent[3] - (cc[:, 0] + 0.5) * res]))
    return {"hemi": hemi, "res": res, "extent": extent, "size": (nu, nv), "xray": xr, "silhouette": sil,
            "top": top, "bottom": bottom, "contours": contours, "faces": int(len(f))}


def view_aspect(hemi: str = "left") -> float:
    """Height / width of the view (from the coarse grid; enough for layout)."""
    gv = glass_view(hemi, 0.5)
    e = gv["extent"]
    return (e[3] - e[2]) / (e[1] - e[0])


# ------------------------------------------------------------------ the anatomy
class Library:
    """Regions and atlases: the bundled library with any --library files merged over it."""

    def __init__(self, extra=None):
        self.atlases, self.regions, self.sources = {}, {}, []
        for path in [LIB_PATH] + [Path(p) for p in (extra or [])]:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for k, v in data.get("atlases", {}).items():
                self.atlases[k] = dict(v, _base=str(Path(path).resolve().parent))
            self.regions.update(data.get("regions", {}))
            self.sources.append(str(path))
        self._vol, self._mask, self._view = {}, {}, {}

    # ---- atlases
    def atlas(self, key: str):
        """(labels on the grid, {name: id}, title) of an atlas of the library."""
        if key in self._vol:
            return self._vol[key]
        if key not in self.atlases:
            raise ValueError(f"no atlas {key!r} in the region library; it has {', '.join(self.atlases)}")
        spec = self.atlases[key]
        if spec.get("source") == "nilearn:harvard_oxford":
            d, _, names, _ = _harvard_oxford(spec["name"])
            table = {n: i for i, n in enumerate(names)}
        elif "path" in spec:
            d, table = self._user_atlas(spec)
        else:
            raise ValueError(f"atlas {key!r}: give `source: nilearn:harvard_oxford` + `name`, or `path` + `labels`")
        self._vol[key] = (d, table, spec.get("title", key))
        return self._vol[key]

    @staticmethod
    def _user_atlas(spec):
        import nibabel as nib
        from nilearn import image
        base = Path(spec.get("_base", "."))
        p = Path(spec["path"])
        img = nib.load(str(p if p.is_absolute() else base / p))
        img = image.resample_to_img(img, grid()["img"], interpolation="nearest", force_resample=True,
                                    copy_header=True)
        d = np.rint(np.asarray(img.dataobj)).astype(np.int32)
        lab = spec.get("labels", {})
        if isinstance(lab, str):                                    # a table: id + name columns
            import pandas as pd
            lp = Path(lab) if Path(lab).is_absolute() else base / lab
            t = pd.read_csv(lp, sep=None, engine="python")
            idc = next(c for c in t.columns if _norm(c) in ("id", "index", "label id", "value"))
            nmc = next(c for c in t.columns if _norm(c) in ("name", "label", "region"))
            table = {str(n): int(i) for i, n in zip(t[idc], t[nmc])}
        elif isinstance(lab, list):
            table = {str(n): i for i, n in enumerate(lab)}
        else:
            table = {str(n): int(i) for n, i in lab.items()}
        return d, table

    # ---- regions
    def parse(self, structure: str) -> list[dict]:
        """`key`, `atlas:Label`, `atlas:12`, or several joined by '+' -> a list of parts."""
        parts = []
        for item in [t.strip() for t in re.split(r"\s+\+\s+|\+", str(structure)) if t.strip()]:
            if item in self.regions:
                parts.append({"region": item})
            elif ":" in item and item.split(":", 1)[0] in self.atlases:
                a, lab = item.split(":", 1)
                parts.append({"atlas": a, "labels": [int(lab) if lab.strip().isdigit() else lab.strip()]})
            else:
                import difflib
                near = difflib.get_close_matches(item, list(self.regions), n=3, cutoff=0.5)
                raise ValueError(f"unknown structure {item!r}" + (f" (did you mean {', '.join(near)}?)" if near else "")
                                 + "; `fig.py regions --list-regions` lists the library, `atlas:Label` names an "
                                   "atlas label directly")
        return parts

    def name(self, structure: str) -> str:
        parts = self.parse(structure)
        if len(parts) == 1 and "region" in parts[0]:
            return self.regions[parts[0]["region"]].get("name", parts[0]["region"])
        return str(structure)

    def mask(self, structure: str, hemi: str):
        """(bool volume, info) of a structure in one hemisphere."""
        key = (str(structure), hemi)
        if key not in self._mask:
            info = {"structure": str(structure), "definition": [], "notes": [], "atlases": []}
            m = self._parts(self.parse(structure), hemi, info, seen=())
            info["voxels"] = int(m.sum())
            if not info["voxels"]:
                raise ValueError(f"structure {structure!r} is empty in the {hemi} hemisphere")
            info["definition"] = "; ".join(dict.fromkeys(info["definition"]))
            info["notes"] = list(dict.fromkeys(info["notes"]))
            info["atlases"] = list(dict.fromkeys(info["atlases"]))
            self._mask[key] = (m, info)
        return self._mask[key]

    def _parts(self, parts, hemi, info, seen) -> np.ndarray:
        out = np.zeros(grid()["shape"], bool)
        for p in parts:
            out |= self._part(p, hemi, info, seen)
        return out

    def _part(self, p, hemi, info, seen) -> np.ndarray:
        X, Y, Z = _xyz()
        side = _side(hemi)
        if "region" in p:
            key = p["region"]
            if key in seen:
                raise ValueError(f"region {key!r} contains itself")
            spec = self.regions[key]
            if spec.get("note"):
                info["notes"].append(spec["note"])
            return self._parts(spec["parts"], hemi, info, seen + (key,))
        if "ellipsoid" in p:
            c, r = p["ellipsoid"]["centre"], p["ellipsoid"]["radii"]
            m = (((np.abs(X) - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2 <= 1.0) & side
            info["definition"].append(f"ellipsoid centred at |x| {c[0]:g}, y {c[1]:g}, z {c[2]:g} mm, "
                                      f"semi-axes {r[0]:g}, {r[1]:g}, {r[2]:g} mm")
            return m
        if "atlas" in p:
            d, table, title = self.atlas(p["atlas"])
            ids = []
            for lab in p.get("labels", []):
                if isinstance(lab, (int, np.integer)):
                    ids.append(int(lab))
                    continue
                name = str(lab).replace("{Hemi}", hemi.capitalize()).replace("{hemi}", hemi)
                if name not in table:
                    import difflib
                    near = difflib.get_close_matches(name, list(table), n=3, cutoff=0.5)
                    raise ValueError(f"atlas {p['atlas']!r} has no label {name!r}"
                                     + (f" (close: {'; '.join(near)})" if near else ""))
                ids.append(table[name])
            m = np.isin(d, ids) & side
            text = f"{title}: " + ", ".join(str(l).replace("{Hemi} ", "") for l in p.get("labels", []))
            for a, b, c, e in p.get("keep", []):
                m &= (a * np.abs(X) + b * Y + c * Z + e) >= 0
                text += f"; kept {_halfspace(a, b, c, e)}"
            info["definition"].append(text)
            info["atlases"].append(title)
            return m
        raise ValueError(f"a region part needs `region`, `atlas` or `ellipsoid`: {p}")

    def view(self, structure: str, hemi: str, res: float):
        """(depth, coverage, light) of a structure on the view grid of glass_view(hemi, res)."""
        key = (str(structure), hemi, res)
        if key not in self._view:
            self._view[key] = _render_region(self.mask(structure, hemi)[0], hemi, glass_view(hemi, res))
        return self._view[key]

    def listing(self) -> list[tuple[str, str, str]]:
        return [(k, v.get("name", k), "approximation" if v.get("note") else "") for k, v in self.regions.items()]


def _halfspace(a, b, c, d) -> str:
    terms = [(a, "|x|"), (b, "y"), (c, "z")]
    s = " ".join(f"{'-' if k < 0 else '+'} {abs(k):g} {v}".replace(" 1 ", " ") for k, v in terms if k)
    s = s[2:] if s.startswith("+ ") else s
    return f"{s} >= {-d:g} mm"


def _render_region(mask: np.ndarray, hemi: str, gv: dict):
    """Depth (mm from a plane in front of the view; inf outside), soft coverage and Lambert light of
    a region on the view grid: the nearest surface of the smoothed volume, seen from the side."""
    from scipy import ndimage as ndi
    g = grid()
    sl = ndi.find_objects(mask.astype(np.int8))[0]
    sl = tuple(slice(max(s.start - 4, 0), min(s.stop + 4, n)) for s, n in zip(sl, g["shape"]))
    up = 2
    F = ndi.zoom(ndi.gaussian_filter(mask[sl].astype(np.float32), 1.2), up, order=1)
    step = g["step"] / up
    xs = g["axes"][0][sl[0]][0] + np.arange(F.shape[0]) * step
    ys = g["axes"][1][sl[1]][0] + np.arange(F.shape[1]) * step
    zs = g["axes"][2][sl[2]][0] + np.arange(F.shape[2]) * step
    if hemi == "right":                                             # the viewer is at +x: nearest = largest x
        F, d0 = F[::-1], -xs[-1]
    else:
        d0 = xs[0]
    inside = F > 0.5
    has = inside.any(axis=0)
    i1 = np.argmax(inside, axis=0)
    i0 = np.clip(i1 - 1, 0, None)
    f0 = np.take_along_axis(F, i0[None], 0)[0]
    f1 = np.take_along_axis(F, i1[None], 0)[0]
    t = np.clip((0.5 - f0) / np.maximum(f1 - f0, 1e-6), 0.0, 1.0)
    depth = d0 + (i0 + t * (i1 - i0)) * step
    far = float(depth[has].max()) if has.any() else 0.0
    smooth = ndi.gaussian_filter(np.where(has, depth, far), 1.0)
    gy, gz = np.gradient(smooth, step, step)
    nrm = np.stack([-np.ones_like(gy), gy, gz], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    ly = LIGHT[0] if hemi == "left" else -LIGHT[0]                  # the light comes from the page's upper left
    L = np.array([-1.0, ly, LIGHT[1]])
    lam = np.clip(nrm @ (L / np.linalg.norm(L)), 0.0, 1.0)
    cov = F.max(axis=0)
    # the view grid -> (y, z) of the crop
    e, res = gv["extent"], gv["res"]
    nu, nv = gv["size"]
    uu = e[0] + (np.arange(nu) + 0.5) * res
    vv = e[3] - (np.arange(nv) + 0.5) * res
    yy = -uu if hemi == "left" else uu
    jy = np.broadcast_to(((yy - ys[0]) / step)[None, :], (nv, nu))
    kz = np.broadcast_to(((vv - zs[0]) / step)[:, None], (nv, nu))
    coords = np.stack([jy.ravel(), kz.ravel()])

    def sample(a, fill):
        return ndi.map_coordinates(a, coords, order=1, cval=fill, mode="constant").reshape(nv, nu)

    hit = sample(has.astype(np.float32), 0.0) > 0.5
    depth_v = np.where(hit, sample(np.where(has, depth, far), far), np.inf)
    return depth_v.astype(np.float32), sample(cov, 0.0).astype(np.float32), sample(lam, 0.0).astype(np.float32)


def _smoothstep(x, lo=0.35, hi=0.65):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """src over dst, straight (not premultiplied) RGBA."""
    a, b = src[..., 3:4], dst[..., 3:4]
    out_a = a + b * (1.0 - a)
    rgb = (src[..., :3] * a + dst[..., :3] * b * (1.0 - a)) / np.maximum(out_a, 1e-6)
    return np.concatenate([np.where(out_a > 1e-6, rgb, 0.0), out_a], -1)


def compose_view(gv: dict, views: list, fills: list) -> tuple[np.ndarray, list, list]:
    """The finished picture of one panel as RGBA, and for every region the mask of the pixels where it
    is the front-most region, and of all its pixels.  Regions are composited front to back per pixel,
    so the nearer of two overlapping regions covers the farther (FILL_ALPHA lets a little through)."""
    from matplotlib.colors import to_rgb
    nu, nv = gv["size"]
    img = np.zeros((nv, nu, 4), np.float32)
    img[..., :3] = to_rgb(GLASS_FILL)
    img[..., 3] = np.clip(gv["silhouette"], 0, 1)
    img = _over(img, gv["xray"])
    vis, full = [], []
    if views:
        D = np.stack([v[0] for v in views])
        C = np.stack([_smoothstep(v[1]) for v in views])
        Lm = np.stack([v[2] for v in views])
        base = np.array([to_rgb(c) for c in fills], np.float32)[:, None, None, :]
        shade = (0.60 + 0.40 * Lm)[..., None]
        rgb = base * shade + (1.0 - shade) * 0.15 * base
        glint = (np.clip(Lm - 0.86, 0.0, None) / 0.14 * 0.22)[..., None]
        rgb = rgb * (1.0 - glint) + glint
        a = C * FILL_ALPHA * np.isfinite(D)
        order = np.argsort(D, axis=0, kind="stable")
        acc, T = np.zeros((nv, nu, 3), np.float32), np.ones((nv, nu), np.float32)
        for k in range(len(views)):
            idx = order[k]
            ak = np.take_along_axis(a, idx[None], 0)[0]
            ck = np.take_along_axis(rgb, idx[None, ..., None], 0)[0]
            acc += (T * ak)[..., None] * ck
            T *= 1.0 - ak
        A = 1.0 - T
        layer = np.concatenate([acc / np.maximum(A[..., None], 1e-6), A[..., None]], -1)
        img = _over(img, layer)
        front = order[0]
        for r in range(len(views)):
            own = (C[r] > 0.5) & np.isfinite(D[r])
            full.append(own)
            vis.append(own & (front == r))
    veil = gv["xray"].copy()
    veil[..., 3] *= VEIL
    img = _over(img, veil)
    return np.clip(img, 0.0, 1.0), vis, full


def _contours(mask: np.ndarray, gv: dict, smooth: int = 2, min_len: int = 12) -> list:
    from scipy import ndimage as ndi
    from skimage import measure
    e, res = gv["extent"], gv["res"]
    m = ndi.gaussian_filter(mask.astype(np.float32), 0.8)
    out = []
    for cc in measure.find_contours(np.pad(m, 1), 0.5):
        if len(cc) < min_len:
            continue
        cc = cc - 1.0
        closed = np.allclose(cc[0], cc[-1])
        if smooth and len(cc) > 2 * smooth + 2:
            k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
            if closed:
                cc = np.column_stack([np.convolve(np.r_[cc[-smooth - 1:-1, i], cc[:, i], cc[1:smooth + 1, i]], k,
                                                  "valid") for i in (0, 1)])
        out.append(np.column_stack([e[0] + (cc[:, 1] + 0.5) * res, e[3] - (cc[:, 0] + 0.5) * res]))
    return out


def _anchor(vis: np.ndarray, full: np.ndarray, gv: dict, lane: str | None, taken=()):
    """A point well inside the visible part of a region (view mm), the lane it suggests, and whether
    the region is hidden (less than 5 % of it in front).  Among the points well inside, the one
    nearest the lane's side of the brain, kept away from the points already `taken` in the panel
    (leaders that end on one spot cannot be told apart)."""
    from scipy import ndimage as ndi
    hidden = vis.sum() < 0.05 * max(full.sum(), 1)
    m = full if hidden else vis
    lab, n = ndi.label(m)
    if n > 1:                                                      # the largest visible piece
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    dist = ndi.distance_transform_edt(m)
    rows, cols = np.nonzero(dist >= 0.55 * dist.max())
    top, bottom = gv["top"], gv["bottom"]
    cols_in = np.clip(cols, 0, len(top) - 1)
    if lane is None:                                               # nearer the top or the bottom of the brain here
        r_all, c_all = np.nonzero(m)
        cmid = int(np.median(c_all))
        lane = "top" if np.median(r_all) - top[cmid] < bottom[cmid] - np.median(r_all) else "bottom"
    e, res = gv["extent"], gv["res"]
    reach = (rows - top[cols_in]) if lane == "top" else (bottom[cols_in] - rows)
    reach = (reach - reach.min()) * res                             # mm farther from the lane than the best point
    u = e[0] + (cols + 0.5) * res
    v = e[3] - (rows + 0.5) * res
    crowd = np.zeros_like(u)
    for tu, tv in taken:                                            # within 12 mm (view) of another end: penalised
        crowd = np.maximum(crowd, np.clip(1.0 - np.hypot(u - tu, v - tv) / 12.0, 0.0, 1.0))
    k = int(np.argmin(reach + 40.0 * crowd))
    return (float(u[k]), float(v[k])), lane, bool(hidden)


# ------------------------------------------------------------------ text: measure, format, wrap
_SCRATCH = {}


def math_rc() -> None:
    """Math in Arial, sub- and superscripts at 0.75 x the text (5.25 pt under 7 pt text; matplotlib's own
    0.7 would print 4.9 pt).  Process-wide, as in figkit.schematic, which sets the same values."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(MATH_RC)
    try:
        import matplotlib._mathtext as _mt
        _mt.SHRINK_FACTOR = 0.75
        _mt.GROW_FACTOR = 1.0 / 0.75
    except Exception:                      # pragma: no cover - private constant moved
        pass


def measure(s: str, size: float, weight: str = "normal") -> tuple[float, float]:
    """(width, height) in mm of a text as matplotlib draws it (several lines included)."""
    key = (s, size, weight)
    if key not in _SCRATCH:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        if "fig" not in _SCRATCH:
            S.set_style()                                           # Arial, as the page will be drawn
            math_rc()
            fig = Figure(figsize=(4, 4), dpi=72)
            FigureCanvasAgg(fig)
            _SCRATCH["fig"] = fig
        fig = _SCRATCH["fig"]
        t = fig.text(0, 0, s, fontsize=size, fontweight=weight, linespacing=1.15)
        bb = t.get_window_extent(fig.canvas.get_renderer())
        t.remove()
        _SCRATCH[key] = (bb.width / 72.0 * 25.4, bb.height / 72.0 * 25.4)
    return _SCRATCH[key]


def fmt_p(p: float, label: str = "p") -> str:
    """'p = 0.15', 'p = 0.012' (the house style above 0.001), and below it the exact value in
    scientific notation, '1.85 × 10^-7' in mathtext, as the figure being redrawn prints it."""
    sym = _p_symbol(label)
    if p is None or not np.isfinite(p):
        return f"{sym} = n/a"
    if p >= 0.001:
        return f"{sym} = {p:.3f}" if p < 0.1 else f"{sym} = {p:.2f}"
    e = int(np.floor(np.log10(p)))
    m = p / 10.0 ** e
    if round(m, 2) >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{sym} = {m:.2f} × 10$^{{\\mathrm{{{e}}}}}$"


def _p_symbol(label: str) -> str:
    base, _, sub = str(label).partition("_")
    base = base or "p"
    return f"$\\mathit{{{base}}}$" if not sub else f"$\\mathit{{{base}}}_{{\\mathrm{{{sub}}}}}$"


class _Val:
    def __init__(self, name, value, p_label):
        self.name, self.value, self.p_label = name, value, p_label

    def __format__(self, spec):
        v = self.value
        if spec:
            try:
                return format(v, spec)
            except (TypeError, ValueError):
                return format(str(v), spec)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "n/a"
        if _norm(self.name) in ("p", "p value", "pvalue", "q", "p fdr", "pfdr", "p adj", "padj"):
            return fmt_p(float(v), self.p_label).split(" = ", 1)[-1]
        if isinstance(v, (float, np.floating)):
            if _norm(self.name) in ("pct", "percent", "share"):
                return f"{v:.1f}"
            return f"{int(v)}" if float(v).is_integer() else f"{v:.3g}"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        return str(v)

    def __str__(self):
        return format(self, "")


def fill_template(template: str, row: dict, p_label: str = "p") -> str:
    """str.format with the values of a row; numbers get sensible defaults ({pct} one decimal, {p} exact
    and in scientific notation below 0.001, {p_label} the symbol)."""
    vals = {k: _Val(k, v, p_label) for k, v in row.items()}
    vals.setdefault("p_label", _p_symbol(p_label))
    try:
        return string.Formatter().vformat(template, (), vals)
    except KeyError as exc:
        raise ValueError(f"the template {template!r} names {exc}, which is not a column; columns: "
                         f"{', '.join(k for k in row)}") from None


def wrap_parts(text: str, size: float, width_mm: float, sep: str = " · ") -> str:
    """Break a reference line at its separators (never inside a part) so each line fits `width_mm`."""
    parts = text.split(sep)
    lines, cur = [], ""
    for part in parts:
        trial = f"{cur}{sep}{part}" if cur else part
        if cur and measure(trial, size)[0] > width_mm:
            lines.append(cur)
            cur = part
        else:
            cur = trial
    lines.append(cur)
    return "\n".join(lines)


def wrap(text: str, size: float, width_mm: float) -> str:
    """Greedy word wrap by measured width; a parenthesis such as '(n = 165)' is never broken."""
    words = re.findall(r"\([^()]*\)|\S+", text)
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and measure(trial, size)[0] > width_mm:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return "\n".join(lines)


# ------------------------------------------------------------------ reading the tables
def _read(path):
    import pandas as pd
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    return pd.read_csv(p, sep=None, engine="python")


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "-", "nan", "None")


@dataclass
class RegionEntry:
    text: str
    structure: str | None
    category: str
    row: dict
    side: str | None = None


@dataclass
class PanelPlan:
    name: str
    category: str | None
    annotation: str
    regions: list                      # RegionEntry with a structure, in drawing order
    unassigned: list                   # RegionEntry without one
    image: np.ndarray | None = None
    contours: list = field(default_factory=list)     # per region: (visible contours, hidden?)
    anchors: list = field(default_factory=list)
    lanes: list = field(default_factory=list)
    infos: list = field(default_factory=list)


@dataclass
class RegionsPlan:
    panels: list
    categories: dict
    view: str
    gv: dict
    library: Library
    options: dict
    report: dict


def plan_regions(data, panels=None, *, view: str = "left", library=None, cols: dict | None = None,
                 label: str | None = None, panel_label: str | None = None, unassigned: str | None = None,
                 p_label: str = "p", total: float | None = None, category_order=None, category_labels=None,
                 category_colours=None, untested=None, only=None, markers: bool = True, legend: bool = True,
                 brain_w: float = BRAIN_W, dpi: int = 600, label_width: float = LABEL_W,
                 claim: str | None = None) -> RegionsPlan:
    """Read the region table (and the optional panel table), resolve every structure in the
    library, render each panel's brain.  `data` / `panels` are paths or DataFrames."""
    import pandas as pd
    lib = library if isinstance(library, Library) else Library(library)
    c = {"panel": "panel", "region": "region", "structure": "structure", "n": "n", "category": "category",
         "side": "side"}
    c.update({k: v for k, v in (cols or {}).items() if v})
    t = data if isinstance(data, pd.DataFrame) else _read(data)
    pt = None if panels is None else (panels if isinstance(panels, pd.DataFrame) else _read(panels))
    named = [k for k, v in (cols or {}).items() if v]                 # columns the caller named must exist
    for need in ["panel"] + [k for k in named if k != "panel"]:
        if c[need] not in t.columns:
            raise ValueError(f"the region table has no column {c[need]!r}; columns: {', '.join(map(str, t.columns))}")
    if c["structure"] not in t.columns and c["region"] not in t.columns:
        raise ValueError(f"the region table needs a {c['structure']!r} column (library keys) or a {c['region']!r} "
                         "column whose values are library keys")
    has_n = c["n"] in t.columns
    label = label or ("{region} (n = {n})" if has_n else "{region}")
    unassigned = unassigned or label

    order = list(dict.fromkeys(t[c["panel"]].astype(str)))
    if pt is not None:
        if c["panel"] not in pt.columns:
            raise ValueError(f"the panel table has no column {c['panel']!r}")
        order = list(dict.fromkeys(list(pt[c["panel"]].astype(str)) + order))
    if only:
        missing = [p for p in only if p not in order]
        if missing:
            raise ValueError(f"no panel {missing} in the tables; panels: {', '.join(order)}")
        order = list(only)
    prow = {}
    if pt is not None:
        for _, r in pt.iterrows():
            prow[str(r[c["panel"]])] = {k: (None if _blank(v) else v) for k, v in r.items()}

    # categories: panels first, then regions
    keys = []
    if pt is not None and c["category"] in pt.columns:
        keys += [str(v) for v in pt[c["category"]] if not _blank(v)]
    if c["category"] in t.columns:
        keys += [str(v) for v in t[c["category"]] if not _blank(v)]
    cat_missing = c["category"] not in t.columns or any(_blank(v) for v in t[c["category"]])
    if cat_missing and pt is None:
        keys.append(UNCLASSIFIED)
    cats = make_categories(keys or [UNCLASSIFIED], category_order, category_labels, category_colours, untested)

    res = _res_for(view, brain_w, dpi)
    gv = glass_view(view, res)
    plans, rep_panels = [], []
    for name in order:
        rows = t[t[c["panel"]].astype(str) == name]
        pr = prow.get(name, {})
        pcat = None if _blank(pr.get(c["category"])) else str(pr.get(c["category"]))
        entries, loose = [], []
        for _, r in rows.iterrows():
            rd = {k: (None if _blank(v) else v) for k, v in r.items()}
            struct = rd.get(c["structure"]) if c["structure"] in t.columns else rd.get(c["region"])
            disp = rd.get(c["region"]) or (lib.name(struct) if struct else None)
            if disp is None:
                raise ValueError(f"panel {name!r}: a row has neither a region name nor a structure")
            cat = rd.get(c["category"]) or pcat or UNCLASSIFIED
            if str(cat) not in cats:
                cats.update(make_categories(list(cats) + [str(cat)], category_order, category_labels,
                                            category_colours, untested))
            row = dict(rd, region=disp, category=cats[str(cat)].word)
            side = rd.get(c["side"]) if c["side"] in t.columns else None
            e = RegionEntry(fill_template(label if struct else unassigned, row, p_label), struct, str(cat), row,
                            None if side is None else str(side).lower())
            (entries if struct else loose).append(e)
        # the reference line of the panel
        prow_full = dict(pr)
        if pcat:
            prow_full["category"] = cats[pcat].word
        if total and "n" in prow_full and prow_full.get("n") is not None and "pct" not in prow_full:
            prow_full["pct"] = 100.0 * float(prow_full["n"]) / float(total)
        tmpl = panel_label if panel_label is not None else _default_panel_label(prow_full)
        annotation = fill_template(tmpl, prow_full, p_label) if tmpl else ""
        plans.append(PanelPlan(name, pcat, annotation, entries, loose))

    # render the brains
    for pp in plans:
        views, fills, infos = [], [], []
        for e in pp.regions:
            m, info = lib.mask(e.structure, view)
            infos.append(info)
            views.append(lib.view(e.structure, view, res))
            fills.append(cats[e.category].fill)
        pp.image, vis, full = compose_view(gv, views, fills)
        pp.infos = infos
        n_reg = len(pp.regions)
        pp.anchors, pp.lanes, pp.contours = [None] * n_reg, [None] * n_reg, [None] * n_reg
        for k in np.argsort([v.sum() for v in vis], kind="stable"):  # the smallest visible region chooses first
            e = pp.regions[k]
            taken = [a for a in pp.anchors if a is not None]
            anchor, lane, hidden = _anchor(vis[k], full[k], gv, e.side if e.side in ("top", "bottom") else None,
                                           taken)
            pp.anchors[k], pp.lanes[k] = anchor, lane
            pp.contours[k] = (_contours(full[k] if hidden else vis[k], gv), hidden)
        rep_panels.append({
            "panel": pp.name, "category": pp.category, "annotation": pp.annotation,
            "regions": [{"label": e.text.replace("\n", " "), "structure": e.structure, "category": e.category,
                         "definition": inf["definition"], "voxels": inf["voxels"],
                         "hidden_behind_nearer_regions": pp.contours[k][1],
                         **({"n": e.row.get(c["n"])} if has_n else {})}
                        for k, (e, inf) in enumerate(zip(pp.regions, pp.infos))],
            "unassigned": [e.text.replace("\n", " ") for e in pp.unassigned]})
    used = {e.category for pp in plans for e in pp.regions + pp.unassigned} | {pp.category for pp in plans if pp.category}
    cats = {k: v for k, v in cats.items() if k in used}
    notes = list(dict.fromkeys(n for pp in plans for inf in pp.infos for n in inf["notes"]))
    atlases = list(dict.fromkeys(a for pp in plans for inf in pp.infos for a in inf["atlases"]))
    options = {"label_width": label_width, "markers": markers, "legend": legend, "brain_w": brain_w,
               "p_label": p_label, "dpi": dpi, "label_has_n": "{n" in label}
    report = {"picture": "regions", "view": f"{view} hemisphere, lateral", "resolution_mm": res,
              "template": "MNI152 ICBM 2009 grey + white matter (nilearn), cerebrum of one hemisphere",
              "atlases": atlases, "library": [S.portable(p) for p in lib.sources],
              "categories": [v.describe() for v in cats.values()], "panels": rep_panels,
              "approximations": notes, "claim": claim}
    plan = RegionsPlan(plans, cats, view, gv, lib, options, report)
    report["caption"] = caption(plan)
    return plan


def _default_panel_label(row: dict) -> str:
    parts = []
    if row.get("n") is not None:
        parts.append("n = {n}" + (" ({pct}%)" if row.get("pct") is not None else ""))
    if row.get("category"):
        parts.append("{category}")
    for k in ("p", "q", "p_fdr", "pfdr"):
        if row.get(k) is not None:
            parts.append("{p_label} = {" + k + "}")
            break
    return " · ".join(parts)


def _res_for(view: str, brain_w: float, dpi: int) -> float:
    """MNI mm per pixel so the brain image prints at about `dpi` (0.15-0.5 mm)."""
    width_mni = 182.0                                              # a hemisphere seen from the side, with the pad
    r = width_mni / (brain_w / 25.4 * max(dpi, 300))
    return float(np.clip(round(r, 3), 0.15, 0.5))


def caption(plan: RegionsPlan) -> str:
    cats = list(plan.categories.values())
    hemi = plan.view
    claim = plan.report.get("claim")
    bits = [claim.strip().rstrip(".") + "."] if claim else []
    bits += [f"Regions drawn on a lateral view of the {hemi} hemisphere of the MNI152 template (ICBM 2009, seen as "
            f"glass; nearer regions cover farther ones), from the "
            + " and ".join(plan.report["atlases"] or ["region library"]) + "."]
    if cats:
        enc = "Fill and frame colour = category" + (", repeated by the marker shape" if plan.options["markers"] else "")
        enc += " (" + "; ".join(f"{c.label}" for c in cats) + ")"
        unt = [c for c in cats if c.untested]
        if unt:
            enc += f"; dashed outlines and frames = {unt[0].label.lower()}"
        bits.append(enc + ".")
    if any(pp.annotation for pp in plan.panels):
        bits.append("Under each panel's name: the values of its row in the panel table (state here what n counts, "
                    "what the share is of, and which test and correction gave p).")
    if plan.options.get("label_has_n"):
        bits.append("n in a callout = the n of that region in the region table.")
    if any(pp.unassigned for pp in plan.panels):
        bits.append("Entries listed under a brain belong to its panel but to none of the drawn regions.")
    hidden = [e.text.replace("\n", " ") for pp in plan.panels for e, (_, h) in zip(pp.regions, pp.contours) if h]
    if hidden:
        bits.append("Outlined only (hidden behind nearer regions in this view): " + "; ".join(hidden) + ".")
    if plan.report["approximations"]:
        bits.append("Approximations: " + "; ".join(plan.report["approximations"]) + ".")
    return " ".join(bits)


# ------------------------------------------------------------------ layout
@dataclass
class Box:
    entry: RegionEntry
    cat: Category
    text: str
    anchor: tuple          # page-free panel mm (x from panel left, y from brain top, down)
    lane: str
    w: float
    h: float
    tw: float
    x: float = 0.0
    y: float = 0.0         # top of the box, panel mm from the brain top (negative = above it)
    route: list | None = None   # leader as a polyline (same coordinates); None = straight to the anchor


def _free_x(target: float, inner: list, lo: float, hi: float, pad: float = 0.45) -> float | None:
    """The x in [lo, hi] nearest `target` that no box of `inner` covers (with `pad`); None if there is none."""
    blocked = [(b.x - pad, b.x + b.w + pad) for b in inner]
    cands = [min(max(target, lo), hi)] + [e for a, c in blocked for e in (a, c) if lo <= e <= hi]
    free = [x for x in cands if not any(a < x < c for a, c in blocked)]
    return min(free, key=lambda x: abs(x - target)) if free else None


def _pack(centres, widths, lo, hi, gap) -> list[float] | None:
    """Left edges of boxes kept in order, as near their centres as possible, inside [lo, hi];
    None when they do not fit."""
    n = len(centres)
    if n == 0:
        return []
    if sum(widths) + gap * (n - 1) > hi - lo + 1e-9:
        return None
    off = np.concatenate([[0.0], np.cumsum(np.asarray(widths[:-1]) + gap)])    # offset of box k in a run
    want = np.asarray(centres) - np.asarray(widths) / 2.0 - off                 # where box 0 would sit for box k
    clusters = []                                                               # [start, end, position]
    for k in range(n):
        clusters.append([k, k, want[k]])
        while len(clusters) > 1:
            a, b = clusters[-2], clusters[-1]
            end_a = a[2] + off[a[1]] + widths[a[1]] + gap
            if end_a - 1e-9 <= b[2] + off[b[0]]:
                break
            s, e = a[0], b[1]
            clusters[-2:] = [[s, e, float(np.mean(want[s:e + 1]))]]
    left = []
    for s, e, pos in clusters:
        span = off[e] + widths[e] - off[s]
        start = min(max(pos + off[s], lo), hi - span)
        left += [start + off[k] - off[s] for k in range(s, e + 1)]
    for k in range(1, n):                                                       # clamping may have pushed into a neighbour
        left[k] = max(left[k], left[k - 1] + widths[k - 1] + gap)
    for k in range(n - 2, -1, -1):
        left[k] = min(left[k], left[k + 1] - widths[k] - gap)
    return left


@dataclass
class PanelLayout:
    plan: PanelPlan
    boxes: list
    above: float           # mm the boxes reach above the brain top
    below: float           # mm the boxes reach below the brain bottom
    loose_h: float         # height of the unassigned lines
    header_h: float
    title_wh: tuple
    ann_h: float
    ann: str = ""          # the reference line, wrapped at its separators


class RegionsBlock:
    """The picture laid out at a width: `height(w)`, then `draw(fig, x, y, w)` (page mm, y from the top)."""

    def __init__(self, plan: RegionsPlan, columns: int | None = None, brain_w: float | None = None):
        self.plan = plan
        n = len(plan.panels)
        self.columns = max(1, min(columns or min(3, n), n))
        self.rows = int(np.ceil(n / self.columns))
        self.brain_w = brain_w or plan.options["brain_w"]
        self._cache = {}

    # ---- sizes
    def natural_width(self) -> float:
        return self.columns * (self.brain_w + 2 * SIDE) + (self.columns - 1) * COL_GAP

    def _geometry(self, w: float) -> dict:
        key = round(w, 3)
        if key in self._cache:
            return self._cache[key]
        pw = (w - (self.columns - 1) * COL_GAP) / self.columns
        bw = min(self.brain_w, pw - 4.0)
        if bw < 18.0:
            raise ValueError(f"a brain would be {bw:.1f} mm wide; give the picture more width or fewer columns")
        gv = self.plan.gv
        e = gv["extent"]
        k = bw / (e[1] - e[0])
        bh = (e[3] - e[2]) * k
        lays = [self._panel(pp, pw, bw, bh, k) for pp in self.plan.panels]
        rows = []
        for r in range(self.rows):
            ls = lays[r * self.columns:(r + 1) * self.columns]
            head = max(l.header_h for l in ls)
            above = max(l.above for l in ls)
            low = max(l.below + l.loose_h for l in ls)
            rows.append({"layouts": ls, "header": head, "above": above, "below": low,
                         "h": head + above + bh + low})
        legend_h, legend_rows = self._legend_rows(w)
        h = sum(r["h"] for r in rows) + ROW_GAP * (len(rows) - 1) + legend_h
        geo = {"pw": pw, "bw": bw, "bh": bh, "k": k, "rows": rows, "legend_h": legend_h,
               "legend_rows": legend_rows, "h": h, "w": w}
        self._cache[key] = geo
        return geo

    def height(self, w: float) -> float:
        return self._geometry(w)["h"]

    def _panel(self, pp: PanelPlan, pw: float, bw: float, bh: float, k: float) -> PanelLayout:
        gv = self.plan.gv
        e, res = gv["extent"], gv["res"]
        bx = (pw - bw) / 2.0
        cats = self.plan.categories
        mark = self.plan.options["markers"]
        lw = min(self.plan.options["label_width"], pw - 2.0 * BOX_PAD[0] - (3.0 if mark else 0.0) - 1.0)
        def sized(b: Box, width: float) -> Box:
            b.text = wrap(b.entry.text, TEXT_PT, width)
            b.tw, th = measure(b.text, TEXT_PT)
            mw = (MARKER_PT[b.cat.marker] / 72.0 * 25.4 + MARK_GAP) if mark else 0.0
            b.w, b.h = b.tw + mw + 2 * BOX_PAD[0], th + 2 * BOX_PAD[1]
            return b

        boxes = []
        for ent, anc, lane in zip(pp.regions, pp.anchors, pp.lanes):
            ax = bx + (anc[0] - e[0]) * k
            ay = (e[3] - anc[1]) * k
            boxes.append(sized(Box(ent, cats[ent.category], "", (ax, ay), lane, 0.0, 0.0, 0.0), lw))
        # the silhouette, per column, in panel mm
        cols_x = bx + (np.arange(gv["size"][0]) + 0.5) * res * k
        top_y = gv["top"] * res * k
        bot_y = (gv["bottom"] + 1) * res * k
        inside = gv["bottom"] >= 0

        def span(x0, x1):
            m = inside & (cols_x >= x0) & (cols_x <= x1)
            return m

        lanes = {"top": [b for b in boxes if b.lane == "top"], "bottom": [b for b in boxes if b.lane == "bottom"]}

        def fits(bs):
            return not bs or sum(b.w for b in bs) + LANE_GAP * (len(bs) - 1) <= pw + 1e-9

        def squeeze(bs, max_lines):
            """Wrap an overfull lane's callouts narrower while none of them needs more than `max_lines`
            lines: a two-line box near its region beats a long leader, a five-line box does not."""
            for narrower in (0.8, 0.65, 0.5):
                if fits(bs):
                    return
                before = [(b.text, b.tw, b.w, b.h) for b in bs]
                for b in bs:
                    sized(b, max(lw * narrower, 14.0))
                if any(b.text.count("\n") + 1 > max_lines for b in bs):
                    for b, (tx, tw_, w_, h_) in zip(bs, before):
                        b.text, b.tw, b.w, b.h = tx, tw_, w_, h_
                    return

        for bs in lanes.values():
            squeeze(bs, 2)
        for _ in range(len(boxes)):                                  # then move callouts out of a lane still too full
            full = [ln for ln in ("top", "bottom") if not fits(lanes[ln])]
            if not full:
                break
            src = full[0]
            dst = "bottom" if src == "top" else "top"
            movable = [b for b in lanes[src] if b.entry.side not in ("top", "bottom")]
            if not movable:
                break
            mid = bh / 2.0
            b = min(movable, key=lambda b: abs(b.anchor[1] - mid))
            if not fits(lanes[dst] + [b]):
                break
            lanes[src].remove(b)
            lanes[dst].append(b)
            b.lane = dst
        for lane, bs in lanes.items():
            bs.sort(key=lambda b: b.anchor[0])
            for b in bs:                                            # a callout that changed lanes: full width again
                sized(b, lw)
            squeeze(bs, 2)
            squeeze(bs, 3)
            rows = [bs] if fits(bs) else [bs[0::2], bs[1::2]]
            prev_edge, inner = None, []
            for r, row in enumerate(rows):
                # an outer row sits over the gaps of the inner one, so its leaders can pass between its boxes
                want = [b.anchor[0] if r == 0 else _free_x(b.anchor[0], inner, 0.0, pw) for b in row]
                want = [b.anchor[0] if x is None else x for b, x in zip(row, want)]
                left = _pack(want, [b.w for b in row], 0.0, pw, LANE_GAP)
                if left is None:                                     # wider than the panel: start at its left edge
                    left = list(np.cumsum([0.0] + [b.w + LANE_GAP for b in row[:-1]]))
                edge = []
                for b, x in zip(row, left):
                    b.x = x
                    m = span(x, x + b.w)
                    if lane == "top":
                        sil = float(top_y[m].min()) if m.any() else b.anchor[1] - 3.0
                        base = sil if r == 0 else prev_edge
                        b.y = min(base, b.anchor[1] - 2.0) - SIL_GAP - b.h
                        edge.append(b.y)
                    else:
                        sil = float(bot_y[m].max()) if m.any() else b.anchor[1] + 3.0
                        base = sil if r == 0 else prev_edge
                        b.y = max(base, b.anchor[1] + 2.0) + SIL_GAP
                        edge.append(b.y + b.h)
                    if r > 0:                                        # down a gap of the inner row, then to the region
                        if lane == "top":
                            start, past = b.y + b.h, max(i.y + i.h for i in inner) + 0.8
                            between = (b.y + b.h + min(i.y for i in inner)) / 2.0
                        else:
                            start, past = b.y, min(i.y for i in inner) - 0.8
                            between = (b.y + max(i.y + i.h for i in inner)) / 2.0
                        xl = _free_x(b.anchor[0], inner, b.x + 0.9, b.x + b.w - 0.9)
                        if xl is not None:
                            b.route = [(xl, start), (xl, past), b.anchor]
                        else:                                        # no gap under the box: along the rows to one
                            xg = _free_x(b.anchor[0], inner, 0.3, pw - 0.3)
                            if xg is not None:
                                sx = float(np.clip(xg, b.x + 0.9, b.x + b.w - 0.9))
                                b.route = [(sx, start), (sx, between), (xg, between), (xg, past), b.anchor]
                if edge:
                    prev_edge = min(edge) if lane == "top" else max(edge)
                if r == 0:
                    inner = list(row)
        above = max([0.0] + [-b.y for b in boxes])
        below = max([0.0] + [b.y + b.h - bh for b in boxes])
        loose_h = 0.0
        for ent in pp.unassigned:
            loose_h += measure(wrap(ent.text, TEXT_PT, pw - 2.0), TEXT_PT)[1] + 0.6
        if loose_h:
            loose_h += 1.4
        title_wh = measure(pp.name, TITLE_PT, "bold")
        ann = wrap_parts(pp.annotation, ANN_PT, pw - 1.0) if pp.annotation else ""
        ann_h = measure(ann, ANN_PT)[1] if ann else 0.0
        header = title_wh[1] + 2 * BOX_PAD[1] + 0.2 + (ann_h + 0.9 if ann_h else 0.0) + 1.6
        return PanelLayout(pp, boxes, above, below, loose_h, header, title_wh, ann_h, ann)

    def _legend_entries(self):
        return [c for c in self.plan.categories.values()] if self.plan.options["legend"] else []

    def _legend_rows(self, w: float):
        cats = self._legend_entries()
        if not cats:
            return 0.0, []
        items = [(c, 4.4 + 1.0 + measure(c.label, TEXT_PT)[0]) for c in cats]
        rows, cur, cw = [], [], 0.0
        for c, iw in items:
            add = iw + (4.0 if cur else 0.0)
            if cur and cw + add > w:
                rows.append((cur, cw))
                cur, cw = [], 0.0
                add = iw
            cur.append((c, iw))
            cw += add
        rows.append((cur, cw))
        return 3.0 + 3.6 * len(rows), rows

    # ---- drawing
    def draw(self, fig, x: float, y: float, w: float) -> dict:
        """Draw at page mm (x, y) with width w; returns the block's report entries."""
        math_rc()
        g = self._geometry(w)
        pw, bw, bh = g["pw"], g["bw"], g["bh"]
        e = self.plan.gv["extent"]
        cy = y
        for r, row in enumerate(g["rows"]):
            for cidx, lay in enumerate(row["layouts"]):
                px = x + cidx * (pw + COL_GAP)
                self._draw_panel(fig, lay, px, cy, pw, bw, bh, row, e)
            cy += row["h"] + ROW_GAP
        cy -= ROW_GAP
        if g["legend_rows"]:
            self._draw_legend(fig, x, cy + 3.0, w, g["legend_rows"])
        return {"width_mm": round(w, 2), "height_mm": round(g["h"], 2), "brain_width_mm": round(bw, 2),
                "panel_width_mm": round(pw, 2), "columns": self.columns}

    def _draw_panel(self, fig, lay: PanelLayout, px, py, pw, bw, bh, row, e):
        from matplotlib.patches import FancyBboxPatch
        pp = lay.plan
        bx = (pw - bw) / 2.0
        brain_top = row["header"] + row["above"]
        h = row["h"]
        # the brain
        ax = S.ax_mm(fig, px + bx, py + brain_top, bw, bh)
        ax.set_gid(f"regions-brain-{_slug(pp.name)}")
        ax.imshow(pp.image, extent=e, origin="upper", interpolation="bilinear", zorder=1)
        for cc in self.plan.gv["contours"]:
            ax.plot(cc[:, 0], cc[:, 1], color=S.BRAIN_OUTLINE, lw=LW_SILHOUETTE, zorder=2, solid_joinstyle="round")
        order = np.argsort([-np.nanmean(np.where(np.isfinite(v), v, np.nan))
                            for v in [self.plan.library.view(r.structure, self.plan.view, self.plan.gv["res"])[0]
                                      for r in pp.regions]]) if pp.regions else []
        for k in order:
            ent = pp.regions[k]
            cat = self.plan.categories[ent.category]
            lines, hidden = pp.contours[k]
            for cc in lines:
                ln, = ax.plot(cc[:, 0], cc[:, 1], color=cat.line, lw=LW_REGION, zorder=3,
                              solid_joinstyle="round", dash_joinstyle="round")
                if cat.untested or hidden:
                    ln.set_linestyle(DASH if cat.untested else (0, (1.0, 1.2)))
        ax.set_xlim(e[0], e[1])
        ax.set_ylim(e[2], e[3])
        ax.set_aspect("auto")
        ax.axis("off")
        # the overlay: names, callouts, leaders (panel mm, y down from the row top)
        ov = S.ax_mm(fig, px, py, pw, h)
        ov.set_xlim(0, pw)
        ov.set_ylim(h, 0)
        ov.axis("off")
        ov.patch.set_alpha(0.0)
        ov.set_zorder(ax.get_zorder() + 1)
        cats = self.plan.categories
        # title
        tw, th = lay.title_wh
        ty = BOX_PAD[1] + th / 2.0 + 0.1
        ov.text(pw / 2.0, ty, pp.name, fontsize=TITLE_PT, fontweight="bold", ha="center", va="center",
                color=S.INK, zorder=6)
        if pp.category and pp.category in cats:
            c = cats[pp.category]
            patch = FancyBboxPatch((pw / 2.0 - tw / 2.0 - BOX_PAD[0], ty - th / 2.0 - BOX_PAD[1]),
                                   tw + 2 * BOX_PAD[0], th + 2 * BOX_PAD[1],
                                   boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=c.frame,
                                   lw=LW_TITLE_BOX, zorder=5, clip_on=False)
            if c.untested:
                patch.set_linestyle(DASH)
            ov.add_patch(patch)
        if lay.ann:
            ov.text(pw / 2.0, ty + th / 2.0 + BOX_PAD[1] + 0.9 + lay.ann_h / 2.0, lay.ann, fontsize=ANN_PT,
                    ha="center", va="center", color=S.INK, zorder=6, linespacing=1.15)
        # callouts
        for b in lay.boxes:
            ay = brain_top + b.anchor[1]
            bxl, byt = b.x, brain_top + b.y
            patch = FancyBboxPatch((bxl, byt), b.w, b.h, boxstyle="round,pad=0,rounding_size=0.6", fc="white",
                                   ec=b.cat.frame, lw=LW_BOX, zorder=5, clip_on=False)
            if b.cat.untested:
                patch.set_linestyle(DASH)
            ov.add_patch(patch)
            tx = bxl + BOX_PAD[0]
            if self.plan.options["markers"]:
                ms = MARKER_PT[b.cat.marker]
                mx = tx + ms / 72.0 * 25.4 / 2.0
                ov.plot([mx], [byt + b.h / 2.0], marker=b.cat.marker, ms=ms, ls="none", zorder=6, clip_on=False,
                        mfc="white" if b.cat.untested else b.cat.colour, mec=b.cat.frame, mew=0.6)
                tx += ms / 72.0 * 25.4 + MARK_GAP
            ov.text(tx, byt + b.h / 2.0, b.text, fontsize=TEXT_PT, ha="left", va="center", color=S.INK,
                    linespacing=1.15, zorder=6)
            if b.route:
                xs, ys = [p[0] for p in b.route], [brain_top + p[1] for p in b.route]
            else:
                lx = float(np.clip(b.anchor[0], bxl + 0.9, bxl + b.w - 0.9))
                xs, ys = [lx, b.anchor[0]], [byt + b.h if b.lane == "top" else byt, ay]
            ov.plot(xs, ys, color=S.INK, lw=LW_LEADER, zorder=4, clip_on=False, solid_capstyle="butt",
                    solid_joinstyle="round")
            ov.plot([b.anchor[0]], [ay], marker="o", ms=LEADER_DOT, mfc=S.INK, mec="white", mew=0.3, ls="none",
                    zorder=4.5, clip_on=False)
        # entries under the brain
        if pp.unassigned:
            yy = brain_top + bh + lay.below + 1.4
            for ent in pp.unassigned:
                s = wrap(ent.text, TEXT_PT, pw - 2.0)
                hh = measure(s, TEXT_PT)[1]
                ov.text(pw / 2.0, yy + hh / 2.0, s, fontsize=TEXT_PT, ha="center", va="center", color=S.INK,
                        linespacing=1.15)
                yy += hh + 0.6

    def _draw_legend(self, fig, x, y, w, rows):
        from matplotlib.patches import FancyBboxPatch
        g = self._geometry(w)
        ov = S.ax_mm(fig, x, y - 0.5, w, g["legend_h"])
        ov.set_xlim(0, w)
        ov.set_ylim(g["legend_h"], 0)
        ov.axis("off")
        ov.patch.set_alpha(0.0)
        yy = 0.5 + 1.6
        for items, rw in rows:
            xx = (w - rw) / 2.0
            for c, iw in items:
                patch = FancyBboxPatch((xx, yy - 1.3), 4.4, 2.6, boxstyle="round,pad=0,rounding_size=0.6", fc="white",
                                       ec=c.frame, lw=LW_BOX, clip_on=False)
                if c.untested:
                    patch.set_linestyle(DASH)
                ov.add_patch(patch)
                if self.plan.options["markers"]:
                    ov.plot([xx + 2.2], [yy], marker=c.marker, ms=MARKER_PT[c.marker], ls="none", clip_on=False,
                            mfc="white" if c.untested else c.colour, mec=c.frame, mew=0.6)
                ov.text(xx + 4.4 + 1.0, yy, c.label, fontsize=TEXT_PT, ha="left", va="center", color=S.INK)
                xx += iw + 4.0
            yy += 3.6


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def regions_figure(plan: RegionsPlan, width: float | None = None, columns: int | None = None):
    """The picture on its own page -> (fig, report).  `width` in mm (default: what the panels need)."""
    block = RegionsBlock(plan, columns=columns)
    w = float(width) if width else block.natural_width()
    h = block.height(w)
    fig = S.new_figure(w + 2.0, h + 2.0)
    geo = block.draw(fig, 1.0, 1.0, w)
    report = dict(plan.report, size_mm=[round(w + 2.0, 2), round(h + 2.0, 2)], geometry=geo)
    report["layout"] = S.layout_check(fig)
    return fig, report
