#!/usr/bin/env python3
r"""Design system shared by every figure this skill draws.

The values are the SNM manuscript's - the same ones brain-figures pins in
``brainfig/style.py`` - but here they are read from ``assets/tokens.json`` so the
Python renderers and the R renderers (``r/R/theme.R``) cannot drift apart:
Arial, 7 pt for everything a reader reads, 6 pt only for colour-bar ticks,
legend text and in-cell numbers, 8 pt bold panel letters; 0.8 pt four-sided
frames, 0.6 x 1.5 pt ticks, 0.4 pt grid in #d9dfe7; 600 dpi PNG, type-42 PDF,
editable SVG.

Colour has ONE job per use:

* identity of a group / series      -> ``GROUPS`` in fixed order (validated for
  colour-blind separation; never cycled, never re-ranked);
* the sign of an effect             -> ``SIGN_POS`` brick, ``SIGN_NEG`` steel;
* a magnitude                       -> one sequential ramp (``RAMPS``);
* context / "the rest"              -> ``CONTEXT`` grey;
* structure (frames, grids, text)   -> neutral greys.

Millimetre helpers put things at absolute page positions: ``y`` is measured from
the TOP of the canvas, so a layout reads like a page description.  The helper
names and conventions equal those of brain-figures, so panels from both skills
can be drawn on one canvas.

Style presets and occasions.  ``assets/tokens.json`` IS the house style.  A
preset is a JSON overlay in ``assets/styles/`` that is deep-merged over it when
this module is imported: colours, and also geometry (frame style of data
panels, frame and tick widths, tick direction, the font-size hierarchy, the
panel letter).  It is chosen per PROCESS, before the import, through the
environment variable ``SCIFIG_STYLE`` (a preset name or the path of a JSON
file; unset or ``house`` leaves tokens.json as it is), so the same figure in
three styles is three processes.  ``STYLE_NAME``, ``list_styles()`` and
``describe_style()`` say what is active and what exists.  An occasion (a
journal, a grant, a slide) is a page specification from
``assets/occasions.json``: ``occasion()`` and ``page_width()``, chosen through
``SCIFIG_OCCASION`` (default ``nature``).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1.0 / 25.4  # millimetres -> inches

ASSETS = Path(__file__).resolve().parents[2] / "assets"
TOKENS_PATH = ASSETS / "tokens.json"
STYLES_DIR = ASSETS / "styles"
OCCASIONS_PATH = ASSETS / "occasions.json"


# ---------------------------------------------------------------- style presets
def _read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _deep_merge(base: dict, over: dict) -> dict:
    """`over` on top of `base`: dicts merge key by key, anything else (lists
    included) replaces.  Keys that start with `_` describe a preset
    (`_about`, `_provenance`, `_notes`, `_extends`, `_order`); they are not tokens."""
    out = dict(base)
    for k, v in over.items():
        if k.startswith("_"):
            continue
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def list_styles() -> list[str]:
    """Names of the presets in assets/styles/, `house` first, then in their `_order`."""
    found = {}
    for p in STYLES_DIR.glob("*.json") if STYLES_DIR.is_dir() else ():
        try:
            found[p.stem] = float(_read_json(p).get("_order", 99))
        except (ValueError, OSError):
            found[p.stem] = 99.0
    found["house"] = -1.0
    return sorted(found, key=lambda n: (found[n], n))


def style_path(name: str) -> Path | None:
    """The overlay file of a preset name, or the file itself when `name` is the
    path of a JSON file.  None for `house` when it has no file."""
    p = Path(name)
    if p.suffix.lower() == ".json":
        if not p.is_file():
            raise ValueError(f"style file {name!r} does not exist")
        return p
    q = STYLES_DIR / f"{name}.json"
    if q.is_file():
        return q
    if name == "house":
        return None
    raise ValueError(f"unknown style {name!r}: choose from {', '.join(list_styles())}, "
                     "or give the path of a JSON overlay (SCIFIG_STYLE)")


def _overlays(name: str, seen: tuple = ()) -> list[dict]:
    """The overlays a style applies, parents first (`_extends` names one parent)."""
    path = style_path(name)
    if path is None:
        return []
    key = str(path.resolve())
    if key in seen:
        raise ValueError(f"style {name!r} extends itself")
    over = _read_json(path)
    parent = over.get("_extends")
    return (_overlays(parent, seen + (key,)) if parent else []) + [over]


def load_style(spec: str | None = None) -> tuple[str, dict, dict]:
    """(name, tokens, overlay) of a style: tokens.json with the preset merged
    over it, and the preset's own keys (its `_about` ... and what it changes).
    `spec` is a preset name, the path of a JSON overlay, or None / '' / 'house'."""
    spec = (spec or "").strip() or "house"
    base = _read_json(TOKENS_PATH)
    chain = _overlays(spec)
    name = Path(spec).stem if spec.lower().endswith(".json") else spec
    if name == "house":                      # tokens.json as it is; house.json only describes it
        return name, base, {k: v for o in chain for k, v in o.items() if k.startswith("_")}
    tokens, over = base, {}
    for o in chain:
        tokens = _deep_merge(tokens, o)
        over = {**_deep_merge(over, o), **{k: v for k, v in o.items() if k.startswith("_")}}
    return name, tokens, over


STYLE_NAME, TOKENS, STYLE = load_style(os.environ.get("SCIFIG_STYLE"))
_F, _L, _G = TOKENS["font"], TOKENS["line"], TOKENS["grey"]
_FR, _TK, _LT = TOKENS.get("frame", {}), TOKENS.get("tick", {}), TOKENS.get("letter", {})

# ---------------------------------------------------------------- type sizes
PT_LETTER = float(_F["letter"])   # panel letters, bold (the only size above 7 pt)
PT_BODY = float(_F["body"])       # titles, axis labels, tick labels, annotations
PT_DENSE = float(_F["dense"])     # colour-bar tick labels, legends, in-cell numbers
PT_FLOOR = float(_F["floor"])     # nothing may print smaller than this
FONT_WEIGHT = _F.get("weight", "normal")   # weight of ordinary text: normal | bold

# ---------------------------------------------------------------- line widths (pt)
LW_FRAME = float(_L["frame"])     # four-sided panel frames
LW_TICK = float(_L["tick"])
TICK_LEN = float(_L["tick_len"])
LW_GRID = float(_L["grid"])
LW_AUX = float(_L["aux"])         # separators, guides, reference lines
LW_CURVE = float(_L["curve"])     # data lines
LW_MARK = float(_L["mark"])       # box outlines, error bars, whiskers
LW_HALO = float(_L["halo"])       # white rim round overlapping markers (0 = none)
TICK_LEN_MINOR = float(_L.get("tick_minor_len", TICK_LEN * 0.6))
LW_TICK_MINOR = float(_L.get("tick_minor", LW_AUX))
LW_ZERO = float(_L.get("zero", LW_TICK))                       # the line at zero (`zero_line`)
REF_DASH = tuple(_L["ref_dash"]) if _L.get("ref_dash") else None   # its dash pattern in pt; None = solid

# ---------------------------------------------------------------- frames, ticks, panel letters
FRAME_STYLE = _FR.get("style", "box")       # panels with value axes: box | open | detached
FRAME_IMAGE = _FR.get("image", "box")       # image-like panels (heat maps, matrices): box | same
FRAME_OFFSET = float(_FR.get("offset", 2.5))   # pt between a detached axis line and the data box
TICK_DIR = _TK.get("direction", "out")      # out | in
TICK_MIRROR = bool(_TK.get("mirror", False))   # boxed panels: ticks on the top and right as well
TICK_MINOR = bool(_TK.get("minor", False))     # minor ticks on automatic linear axes
LETTER_CASE = _LT.get("case", "lower")      # lower | upper
LETTER_WEIGHT = _LT.get("weight", "bold")
if FRAME_STYLE not in ("box", "open", "detached") or FRAME_IMAGE not in ("box", "same") or TICK_DIR not in ("out", "in"):
    raise ValueError(f"style {STYLE_NAME!r}: frame.style is box, open or detached; frame.image is box or same; "
                     "tick.direction is out or in")

# ---------------------------------------------------------------- greys
INK = _G["ink"]                   # text
FRAME = _G["frame"]               # frames
MUTED = _G["muted"]               # secondary text
GRID = _G["grid"]
RULE = _G["rule"]                 # light rules, colour-bar outlines
NAN_GREY = _G["nan"]              # missing value
NODE_SLATE = _G["slate"]          # neutral mark (one series, no identity)
CONTEXT = _G["context"]           # "the rest" in an emphasis chart, individual traces
FILL = _G["fill"]                 # neutral fill (boxes, bars that carry no identity)

# ---------------------------------------------------------------- brain pictures
_B = TOKENS.get("brain", {})
MEDIAL_WALL = _B.get("medial_wall", "#BFC3C7")    # Workbench-like medial wall / missing parcel
BRAIN_OUTLINE = _B.get("outline", "#8E9296")      # silhouette
BRAIN_SULCUS = _B.get("sulcus", "#C3C8CD")        # inner (sulcal) detail, one step lighter
LW_BRAIN_OUTLINE = float(_B.get("lw_outline", 0.37))
LW_BRAIN_SULCUS = float(_B.get("lw_sulcus", 0.30))

# ---------------------------------------------------------------- semantic colours
SIGN_POS = TOKENS["sign"]["pos"]  # positive effect, brick
SIGN_NEG = TOKENS["sign"]["neg"]  # negative effect, steel
GROUPS = list(TOKENS["groups"])   # group / series identity, fixed order
CATEGORICAL = {k: list(v) for k, v in TOKENS["categorical"].items()}
if "groups" in STYLE:             # a preset's group palette is also what `--palette groups` means
    CATEGORICAL["groups"] = list(GROUPS)
PANEL_W = float(TOKENS["panel"]["w"])
PANEL_H = float(TOKENS["panel"]["h"])

# ---------------------------------------------------------------- ramps
# Every paper ramp is monotone in CIE L* (checked by `check_ramp`), so it survives
# greyscale.  Names are what the CLI accepts for --cmap; any matplotlib name or
# a comma-separated hex list ("#2166ac,#f7f7f7,#d6604d") is accepted as well.
# In a preset the names are ROLES: `signed` a signed quantity, `pos` / `neg` the
# magnitude of one sign, `blue` (alias `seq`) a plain magnitude - blue in the
# house style, the preset's sequential map elsewhere.  A stop is a colour, or
# [position 0..1, colour] when the stops are not evenly spaced.
_RAMP_STOPS = {k: [tuple(s) if isinstance(s, (list, tuple)) else s for s in v]
               for k, v in TOKENS["ramps"].items()}
_RAMP_ALIAS = {"sign": "signed", "seq": "blue", "seq_r": "blue_r"}
DIVERGING = set(TOKENS["diverging"]) | {"sign"}


def diverging_from_pair(pos: str, neg: str, centre: str = "#F7F7F7"):
    """navy-ish -> neg -> white -> pos -> wine-ish: the ramp a sign pair defines."""
    return LinearSegmentedColormap.from_list(
        f"signed_{pos}_{neg}", [shade(neg, 0.35), neg, centre, pos, shade(pos, 0.35)], N=256)


def set_sign_pair(pos: str, neg: str) -> None:
    """Switch the sign pair for the whole process (edges, chords, ribbons AND the
    `signed` matrix / surface ramp, which is rebuilt from the pair)."""
    global SIGN_POS, SIGN_NEG
    SIGN_POS, SIGN_NEG = pos, neg
    _RAMP_STOPS["signed"] = [shade(neg, 0.35), neg, "#F7F7F7", pos, shade(pos, 0.35)]


def get_cmap(name: str):
    """A colormap from a ramp name (optionally `_r`), a matplotlib name, a
    Crameri `cmc.<name>` (needs cmcrameri) or a comma-separated hex list."""
    name = _RAMP_ALIAS.get(name, name)
    base, rev = (name[:-2], True) if name.endswith("_r") and name[:-2] in _RAMP_STOPS else (name, False)
    if base in _RAMP_STOPS:
        cm = LinearSegmentedColormap.from_list(base, _RAMP_STOPS[base], N=256)
        return cm.reversed() if rev else cm
    if "," in name:
        stops = [s.strip() for s in name.split(",") if s.strip()]
        return LinearSegmentedColormap.from_list("custom", stops, N=256)
    if name.startswith("cmc."):
        try:
            import cmcrameri.cm as cmc
        except ImportError as exc:
            raise ValueError("Crameri maps need `pip install cmcrameri`") from exc
        return getattr(cmc, name[4:])
    if name.lower().removesuffix("_r") in ("jet", "rainbow", "hsv", "turbo", "gist_rainbow", "nipy_spectral"):
        raise ValueError(f"{name!r} is a rainbow map: it is not perceptually uniform and invents boundaries. "
                         "Use a sequential ramp (blue, viridis, ...) or, for signed data, 'signed'.")
    if name in matplotlib.colormaps:
        return matplotlib.colormaps[name]
    raise ValueError(f"unknown colour map {name!r}; run `brainfig palettes` for the menu")


def is_diverging(name: str) -> bool:
    if name in DIVERGING:
        return True
    n = name.lower()
    if n.endswith("_r"):
        n = n[:-2]
    return n in {"rdbu", "coolwarm", "bwr", "seismic", "prgn", "piyg", "brbg", "puor",
                 "rdgy", "rdylbu", "rdylgn", "spectral", "vlag", "icefire", "berlin",
                 "managua", "vanimo", "cmc.vik", "cmc.roma", "cmc.broc", "cmc.cork",
                 "cmc.bam", "cmc.lisbon", "cmc.tofino", "cmc.berlin", "cmc.managua", "cmc.vanimo"}


# ---------------------------------------------------------------- colour helpers
def tint(color, amount: float) -> str:
    """Mix toward white."""
    r, g, b = to_rgb(color)
    return "#{:02X}{:02X}{:02X}".format(
        *(int(round((c + (1.0 - c) * amount) * 255)) for c in (r, g, b)))


def shade(color, amount: float) -> str:
    """Mix toward black."""
    r, g, b = to_rgb(color)
    return "#{:02X}{:02X}{:02X}".format(
        *(int(round(c * (1.0 - amount) * 255)) for c in (r, g, b)))


def mix(color, other, amount: float) -> str:
    a, b = to_rgb(color), to_rgb(other)
    return "#{:02X}{:02X}{:02X}".format(
        *(int(round((x + (y - x) * amount) * 255)) for x, y in zip(a, b)))


# a preset that changes the sign pair without giving a `signed` ramp of its own
# gets the ramp its pair defines (what `set_sign_pair` builds)
if "sign" in STYLE and "signed" not in STYLE.get("ramps", {}):
    _RAMP_STOPS["signed"] = [shade(SIGN_NEG, 0.35), SIGN_NEG, "#F7F7F7", SIGN_POS, shade(SIGN_POS, 0.35)]


def cie_lightness(color) -> float:
    rgb = np.asarray(to_rgb(color), float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])
    return 116.0 * y ** (1.0 / 3.0) - 16.0 if y > 0.008856 else 903.3 * y


def check_ramp(cmap, diverging: bool = False) -> dict:
    """Monotone L* (sequential) or V-shaped L* with the light point at the
    centre (diverging).  Returns a small report; raises on failure."""
    vals = cmap(np.linspace(0, 1, 21))
    L = np.array([cie_lightness(v[:3]) for v in vals])
    if diverging:
        left, right = L[:11], L[10:]
        ok = bool(np.all(np.diff(left) >= -0.8) and np.all(np.diff(right) <= 0.8))
    else:
        d = np.diff(L)
        ok = bool(np.all(d >= -0.8) or np.all(d <= 0.8))
    if not ok:
        raise ValueError(f"colour ramp is not monotone in CIE L*: {L.round(1)}")
    return {"monotone": ok, "L_star": [round(float(v), 1) for v in L]}


# ---------------------------------------------------------------- fonts / rc
def _install_fonts() -> None:
    for path in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf",
                 r"C:\Windows\Fonts\ariali.ttf", r"C:\Windows\Fonts\arialbi.ttf",
                 "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
                 "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(path).is_file():
            try:
                font_manager.fontManager.addfont(path)
            except Exception:
                pass


def set_style() -> None:
    _install_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [_F["family"], *_F["fallback"]],
        "font.size": PT_BODY,
        "font.weight": FONT_WEIGHT,
        "axes.labelweight": FONT_WEIGHT,
        "axes.labelsize": PT_BODY,
        "axes.titlesize": PT_BODY,
        "xtick.labelsize": PT_BODY,
        "ytick.labelsize": PT_BODY,
        "legend.fontsize": PT_BODY,
        "axes.linewidth": LW_FRAME,
        "axes.edgecolor": FRAME,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": LW_TICK,
        "ytick.major.width": LW_TICK,
        "xtick.major.size": TICK_LEN,
        "ytick.major.size": TICK_LEN,
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.6,
        "xtick.direction": TICK_DIR,
        "ytick.direction": TICK_DIR,
        "axes.labelpad": 2.0,
        "lines.linewidth": LW_CURVE,
        "lines.solid_capstyle": "round",
        "hatch.linewidth": LW_AUX,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "scifig",          # fixed ids: with the dates left out by save(), a figure rendered twice is the same file
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 150,
    })


# ---------------------------------------------------------------- mm layout
def new_figure(w_mm: float, h_mm: float):
    """A canvas of `w_mm` x `h_mm`; every helper below positions in mm."""
    set_style()
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig._mm = (float(w_mm), float(h_mm))
    return fig


def size_mm(fig) -> tuple[float, float]:
    if hasattr(fig, "_mm"):
        return fig._mm
    w, h = fig.get_size_inches()
    return float(w / MM), float(h / MM)


def ax_mm(fig, x: float, y: float, w: float, h: float):
    """Axes at (x from the left, y from the TOP), size w x h, all in mm."""
    W, H = size_mm(fig)
    return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])


def text_mm(fig, x: float, y: float, s: str, **kw):
    """Text whose BASELINE sits `y` mm below the top edge (default ha='left')."""
    W, H = size_mm(fig)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "baseline")
    kw.setdefault("fontsize", PT_BODY)
    return fig.text(x / W, 1.0 - y / H, s, **kw)


def rot_text_mm(fig, x: float, y: float, s: str, **kw):
    """Vertical text centred on (x, y) mm."""
    W, H = size_mm(fig)
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("rotation", 90)
    kw.setdefault("rotation_mode", "anchor")
    kw.setdefault("fontsize", PT_BODY)
    return fig.text(x / W, 1.0 - y / H, s, **kw)


def panel_letter(fig, x: float, y: float, letter: str, title: str | None = None):
    """Bold 8 pt letter with its top at `y`; optional bold 7 pt title after it.
    Case, weight and size are the style's (`letter` tokens and `font.letter`;
    lower-case bold 8 pt in the house style, as Nature asks)."""
    if len(letter.strip()) <= 2:
        letter = letter.upper() if LETTER_CASE == "upper" else letter.lower()
    text_mm(fig, x, y, letter, fontsize=PT_LETTER, fontweight=LETTER_WEIGHT, va="top")
    if title:
        text_mm(fig, x + 3.4, y, title, fontsize=PT_BODY, fontweight="bold", va="top")


def frame_axes(ax, on: bool = True, color: str = FRAME, lw: float = LW_FRAME, kind: str = "image") -> None:
    """Frame of a panel, or no frame at all (pictorial panels).

    `kind="image"` (the default: heat maps, matrices, a framed picture) is a
    four-sided box in every style.  `kind="data"` is the frame of a panel with
    value axes, which the style decides (`frame.style`): `box`, `open` (left +
    bottom) or `detached` (left + bottom, `frame.offset` pt off the data box and
    trimmed to the outer ticks by `finish_frames`)."""
    style = FRAME_STYLE if (kind == "data" or FRAME_IMAGE == "same") else "box"
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(on and (style == "box" or side in ("left", "bottom")))
        ax.spines[side].set_linewidth(lw)
        ax.spines[side].set_color(color)
    if on and style == "detached":
        for side in ("left", "bottom"):
            ax.spines[side].set_position(("outward", FRAME_OFFSET))


def _tick_marks(axis) -> bool:
    """Whether an axis shows tick marks (it has ticks, and they have a length)."""
    length = axis.get_tick_params(which="major").get("length")
    if length is None:
        length = plt.rcParams[f"{axis.axis_name}tick.major.size"]
    return float(length) > 0 and len(axis.get_ticklocs()) > 0


def finish_frames(fig) -> None:
    """Settle what a frame style can only decide once the panels are drawn.

    * A `data_axes` panel without tick marks on either axis (a dot matrix, a
      min-max parallel plot) holds categories, not a pair of scales: it is
      image-like and gets the four-sided box.
    * `detached`: each axis line is trimmed to its outer ticks.
    * `tick.minor`: minor ticks on automatic linear axes that show tick marks.

    `layout_check`, `tight_size_mm` and `save` call it; calling it again changes
    nothing.  The house style (box frames, no minor ticks) has nothing to settle."""
    from matplotlib.ticker import AutoMinorLocator, FixedLocator, NullLocator
    for ax in getattr(fig, "_data_axes", ()):
        if ax.figure is not fig:
            continue
        marks = {"bottom": _tick_marks(ax.xaxis), "left": _tick_marks(ax.yaxis)}
        if FRAME_STYLE != "box":
            if not any(marks.values()) and FRAME_IMAGE == "box":
                if FRAME_STYLE == "open":
                    for side in ("top", "right"):
                        ax.spines[side].set_visible(True)
                elif not getattr(ax, "_boxed", False):
                    # A detached axis line cannot be moved back: Spine.set_position resets the ticks and
                    # with them the rotation of their labels.  The box is drawn as a patch instead.
                    from matplotlib.patches import Rectangle
                    left = ax.spines["left"]
                    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes, fill=False, clip_on=False,
                                           edgecolor=left.get_edgecolor(), linewidth=left.get_linewidth(),
                                           zorder=left.get_zorder()))
                    for side in ("left", "bottom"):
                        ax.spines[side].set_visible(False)
                    ax._boxed = True
            elif FRAME_STYLE == "detached":
                for side, axis, lim in (("bottom", ax.xaxis, ax.get_xlim()), ("left", ax.yaxis, ax.get_ylim())):
                    lo, hi = sorted(lim)
                    tol = (hi - lo) * 1e-9
                    ticks = [t for t in axis.get_ticklocs() if lo - tol <= t <= hi + tol]
                    if len(ticks) >= 2:
                        ax.spines[side].set_bounds(min(ticks), max(ticks))
        if TICK_MINOR:
            for side, axis in (("bottom", ax.xaxis), ("left", ax.yaxis)):
                if marks[side] and axis.get_scale() == "linear" \
                        and not isinstance(axis.get_major_locator(), (FixedLocator, NullLocator)):
                    axis.set_minor_locator(AutoMinorLocator(2))


def add_grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=LW_GRID, zorder=0)
    ax.set_axisbelow(True)


def blank_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    frame_axes(ax, on=False)
    ax.patch.set_alpha(0.0)


# ---------------------------------------------------------------- colour bars / legends
def _fmt(v: float) -> str:
    s = f"{v:g}"
    return s.replace("-", "\u2212")


def nice_ticks(lo: float, hi: float, n: int = 3) -> list[float]:
    """Round tick positions inside [lo, hi]: symmetric +-t/0 for diverging limits,
    otherwise MaxNLocator steps.  Limits themselves stay data-true; only the
    labelled positions are rounded, so a colour bar never says '3.2674'."""
    from matplotlib.ticker import MaxNLocator
    if lo < 0 < hi and np.isclose(-lo, hi, rtol=1e-6):
        m = hi
        exp = np.floor(np.log10(m)) if m > 0 else 0
        for step in (8.0, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0):
            t = step * 10 ** exp
            if t <= m * 1.0001:
                return [-t, 0.0, t]
        return [lo, 0.0, hi]
    ticks = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = [float(t) for t in ticks if lo - 1e-9 <= t <= hi + 1e-9]
    if len(ticks) < 2:
        ticks = [float(f"{lo:.2g}"), float(f"{hi:.2g}")]
    return ticks


def text_width_mm(s: str, fontsize: float = PT_DENSE) -> float:
    """Rough advance width of Arial text (0.52 em per glyph)."""
    return 0.52 * fontsize * 0.352778 * len(s) + 0.4


def legend_columns(width_mm: float, labels, fontsize: float = PT_DENSE,
                   swatch_mm: float = 2.0, max_columns: int = 4) -> tuple[int, float]:
    """(columns, column width) so a swatch legend fits inside `width_mm`."""
    col = swatch_mm + 1.0 + max(text_width_mm(l, fontsize) for l in labels) + 1.8
    n = int(max(1, min(max_columns, width_mm // col)))
    return n, col


def vcolorbar(fig, x: float, y: float, w: float, h: float, cmap, vmin: float,
              vmax: float, ticks=None, label: str | None = None,
              ticklabels=None, outline: str = RULE, label_gap: float | None = None):
    """Vertical colour bar at mm (x, y, w, h); label rotated (reading upward)
    to the right of the tick labels."""
    cax = ax_mm(fig, x, y, w, h)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax)
    if ticks is None:
        ticks = nice_ticks(vmin, vmax)
    cb.set_ticks(list(ticks))
    labels = list(ticklabels) if ticklabels is not None else [_fmt(t) for t in ticks]
    cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=PT_DENSE, length=1.2, width=LW_TICK, pad=1.0, direction="out")
    cb.outline.set_linewidth(LW_AUX)
    cb.outline.set_edgecolor(outline)
    if label:
        gap = label_gap if label_gap is not None else \
            1.6 + max(text_width_mm(s, PT_DENSE) for s in labels) + 1.2
        rot_text_mm(fig, x + w + gap, y + h / 2.0, label, fontsize=PT_BODY, rotation=90)
    return cb


def colorbar_extent_mm(ticks_or_labels, label: str | None) -> float:
    """Horizontal room a vertical colour bar's ticks (+ rotated label) need."""
    labels = [t if isinstance(t, str) else _fmt(t) for t in ticks_or_labels]
    room = 1.6 + max(text_width_mm(s, PT_DENSE) for s in labels)
    if label:
        room += 1.2 + PT_BODY * 0.352778 * 1.1
    return room


def hcolorbar(fig, x: float, y: float, w: float, h: float, cmap, vmin: float,
              vmax: float, ticks=None, label: str | None = None,
              ticklabels=None, outline: str = RULE):
    """Horizontal colour bar; label to the LEFT on the same line."""
    cax = ax_mm(fig, x, y, w, h)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    if ticks is None:
        ticks = nice_ticks(vmin, vmax)
    cb.set_ticks(list(ticks))
    cb.set_ticklabels(list(ticklabels) if ticklabels is not None
                      else [_fmt(t) for t in ticks])
    cb.ax.tick_params(labelsize=PT_DENSE, length=1.2, width=LW_TICK, pad=1.0, direction="out")
    cb.outline.set_linewidth(LW_AUX)
    cb.outline.set_edgecolor(outline)
    if label:
        text_mm(fig, x - 1.6, y + h / 2.0, label, fontsize=PT_BODY, ha="right",
                va="center")
    return cb


def swatch_legend(fig, x: float, y: float, entries, row_mm: float = 2.6,
                  swatch_mm: float = 2.0, fontsize: float = PT_DENSE,
                  columns: int = 1, col_mm: float = 18.0) -> float:
    """Colour swatches with labels, top-left corner at (x, y) mm.

    `entries` is a list of (colour, label).  Returns the bottom edge in mm.
    """
    from matplotlib.patches import Rectangle
    W, H = size_mm(fig)
    n = len(entries)
    rows = int(np.ceil(n / columns))
    for k, (color, label) in enumerate(entries):
        c, r = divmod(k, rows)
        xx = x + c * col_mm
        yy = y + r * row_mm
        fig.patches.append(Rectangle(
            (xx / W, 1.0 - (yy + swatch_mm) / H), swatch_mm / W, swatch_mm / H,
            transform=fig.transFigure, facecolor=color, edgecolor="none"))
        text_mm(fig, xx + swatch_mm + 1.0, yy + swatch_mm / 2.0, label,
                fontsize=fontsize, va="center")
    return y + rows * row_mm


def line_legend(fig, x: float, y: float, entries, row_mm: float = 2.6,
                line_mm: float = 3.2, fontsize: float = PT_DENSE,
                columns: int = 1, col_mm: float = 16.0) -> float:
    """Short line samples with labels: entries = [(colour, lw, label), ...]."""
    from matplotlib.lines import Line2D
    W, H = size_mm(fig)
    rows = int(np.ceil(len(entries) / columns))
    for k, (color, lw, label) in enumerate(entries):
        c, r = divmod(k, rows)
        xx = x + c * col_mm
        yy = y + r * row_mm + row_mm / 2.0
        fig.lines.append(Line2D([xx / W, (xx + line_mm) / W],
                                [1.0 - yy / H, 1.0 - yy / H],
                                transform=fig.transFigure, color=color, lw=lw,
                                solid_capstyle="round"))
        text_mm(fig, xx + line_mm + 1.0, yy, label, fontsize=fontsize, va="center")
    return y + rows * row_mm


# ---------------------------------------------------------------- QA
def layout_check(fig, pad_mm: float = 0.15, tight: bool = False) -> dict:
    """Text off the canvas, text overlapping text, tick labels too close,
    and the smallest font used.  Every renderer writes this into its report.
    `tight=True` is for figures saved with the tight crop (standalone panels):
    the canvas then grows round the content, so nothing can fall off it."""
    finish_frames(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    pad = pad_mm / 25.4 * dpi
    # tick labels of ticks outside the view exist as Text objects but are never
    # drawn; they must not count as collisions
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = (hi - lo) * 1e-6
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - tol <= tick.get_loc() <= hi + tol):
                    undrawn.update((id(tick.label1), id(tick.label2)))
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or id(t) in undrawn:
            continue
        try:
            # the base-class extent: an Annotation's own one also covers its leader line
            bb = matplotlib.text.Text.get_window_extent(t, renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((s, bb))
    w_px, h_px = fig.get_size_inches() * dpi
    out = {"offcanvas": [], "overlaps": [], "min_font_pt": None}
    for s, bb in items:
        if not tight and (bb.x0 < -pad or bb.y0 < -pad or bb.x1 > w_px + pad or bb.y1 > h_px + pad):
            out["offcanvas"].append(s)
    for i in range(len(items)):
        si, bi = items[i]
        for j in range(i + 1, len(items)):
            sj, bj = items[j]
            ox = min(bi.x1, bj.x1) - max(bi.x0, bj.x0) - pad
            oy = min(bi.y1, bj.y1) - max(bi.y0, bj.y0) - pad
            if ox <= 0 or oy <= 0:
                continue
            smaller = min(bi.width * bi.height, bj.width * bj.height)
            if smaller > 0 and (ox * oy) / smaller > 0.20:
                out["overlaps"].append(f"{si!r} <-> {sj!r}")
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip()]
    out["min_font_pt"] = float(min(sizes)) if sizes else None
    out["below_floor"] = sorted({t.get_text().strip()[:40] for t in
                                 fig.findobj(matplotlib.text.Text)
                                 if t.get_visible() and t.get_text().strip()
                                 and t.get_fontsize() < PT_FLOOR - 1e-6})
    out["ok"] = not (out["offcanvas"] or out["overlaps"] or out["below_floor"])
    return out


# ---------------------------------------------------------------- output
RASTER_DPI = 600    # least resolution of the rasters embedded in PDF / SVG


def tight_size_mm(fig, pad_mm: float = 1.0) -> tuple[float, float]:
    """Size the figure will have after the tight crop (content + pad)."""
    finish_frames(fig)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    return round(bb.width / MM + 2 * pad_mm, 2), round(bb.height / MM + 2 * pad_mm, 2)


def save(fig, out_base, formats=("png", "pdf", "svg"), dpi: int = 600,
         tight: bool = False, pad_mm: float = 1.0) -> list[str]:
    """Write `<out_base>.<ext>` for every format; returns the paths.

    `tight=True` crops the canvas to the drawn content plus `pad_mm`: the data
    box keeps its exact millimetre size and the page grows round the labels,
    legends and colour bars (standalone panels).  A composed figure whose
    canvas IS the page is saved with `tight=False`.

    `dpi` is the resolution of the PNG.  The vector files are written at
    `max(dpi, RASTER_DPI)`: in a PDF or SVG that number only sets the resolution
    of rasterised artists (cortical-surface renders, matrix images, colour-bar
    gradients), which must not print coarser than the PNG."""
    finish_frames(fig)
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "pad_inches": pad_mm * MM} if tight else {}
    undated = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}      # no time stamp in the vector files
    paths = []
    for ext in formats:
        p = out_base.with_name(out_base.name + f".{ext}")
        for attempt in range(4):        # Windows thumbnailers / scanners hold a fresh image for a moment
            try:
                fig.savefig(p, dpi=dpi if ext == "png" else max(dpi, RASTER_DPI), facecolor="white",
                            metadata=undated.get(ext), **kw)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                import time
                time.sleep(0.8)
        paths.append(str(p))
    return paths


SKILL_DIR_MARK = "<skill-dir>"
_SKILL_DIR_RE = re.compile(r"[\\/]".join(re.escape(part) for part in re.split(r"[\\/]", str(ASSETS.parent)))
                           + r"""(?=[\\/\s"']|$)([^\s"']*)""", re.IGNORECASE)


def portable(obj):
    """A copy of a report in which every file under the skill folder is named
    `<skill-dir>/...` (in paths and inside the recorded command line): the
    bundled demo data and the shipped examples then read the same on every
    machine.  A path anywhere else stays as it was given."""
    if isinstance(obj, dict):
        return {k: portable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [portable(v) for v in obj]
    if isinstance(obj, Path):
        obj = str(obj)
    if isinstance(obj, str):
        return _SKILL_DIR_RE.sub(lambda m: SKILL_DIR_MARK + m.group(1).replace("\\", "/"), obj)
    return obj


def write_report(out_base, report: dict) -> str:
    out_base = Path(out_base)
    p = out_base.with_name(out_base.name + ".report.json")
    if isinstance(report, dict):
        report.setdefault("style", STYLE_NAME)
    p.write_text(json.dumps(portable(report), indent=2, default=_json_default), encoding="utf-8")
    return str(p)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ---------------------------------------------------------------- stat-figure helpers
def group_colors(labels, palette=None) -> dict:
    """{label: colour} in FIXED slot order (slot k always means the k-th level,
    so removing a level never repaints the others).  `palette` is a name from
    tokens.json `categorical`, a comma list of hex colours, or a ready dict."""
    labels = [str(l) for l in labels]
    if isinstance(palette, dict):
        return {l: palette.get(l, CONTEXT) for l in labels}
    if palette is None:
        cols = GROUPS
    elif palette in CATEGORICAL:
        cols = CATEGORICAL[palette]
    else:
        cols = [c.strip() for c in str(palette).split(",") if c.strip()]
    if len(labels) > len(cols):
        raise ValueError(
            f"{len(labels)} groups but the palette has {len(cols)} colours. More hues will not be "
            "told apart: merge the tail into 'Other', facet into small multiples, or highlight a few "
            "groups and grey the rest (see references/pitfalls.md).")
    return dict(zip(labels, cols))


def data_axes(fig, box, grid: str | None = None, frame: bool = True):
    """The data box: axes at mm `box` (x, y, w, h) with the frame and the ticks
    the style gives a panel with value axes (in the house style the four-sided
    frame and out-pointing ticks).  `grid` is None, 'x', 'y' or 'both'."""
    ax = ax_mm(fig, *box)
    frame_axes(ax, on=frame, kind="data")
    ax.tick_params(axis="both", which="major", length=TICK_LEN, width=LW_TICK, labelsize=PT_BODY)
    ax.tick_params(axis="both", which="minor", length=TICK_LEN_MINOR, width=LW_TICK_MINOR)
    if frame and TICK_MIRROR and FRAME_STYLE == "box":
        ax.tick_params(axis="both", which="both", top=True, right=True)
    if frame and (FRAME_STYLE != "box" or TICK_MINOR):       # finish_frames settles these when the figure is done
        if not hasattr(fig, "_data_axes"):
            fig._data_axes = []
        fig._data_axes.append(ax)
    if grid:
        add_grid(ax, grid)
    return ax


def marker_legend(fig, x: float, y: float, entries, row_mm: float = 2.6,
                  fontsize: float | None = None, columns: int = 1, col_mm: float = 18.0,
                  size_pt: float = 2.6) -> float:
    """Round markers with labels: entries = [(colour, label), ...]; returns the bottom edge."""
    from matplotlib.lines import Line2D
    fontsize = PT_DENSE if fontsize is None else fontsize
    W, H = size_mm(fig)
    rows = int(np.ceil(len(entries) / columns))
    for k, (color, label) in enumerate(entries):
        c, r = divmod(k, rows)
        xx = x + c * col_mm
        yy = y + r * row_mm + row_mm / 2.0
        fig.add_artist(Line2D([(xx + 1.0) / W], [1.0 - yy / H], transform=fig.transFigure,
                              marker="o", ms=size_pt, mfc=color, mec="none", ls="none"))
        text_mm(fig, xx + 3.0, yy, label, fontsize=fontsize, va="center")
    return y + rows * row_mm


def legend_width_mm(labels, fontsize: float | None = None, swatch_mm: float = 2.0) -> float:
    fontsize = PT_DENSE if fontsize is None else fontsize
    return swatch_mm + 1.0 + max(text_width_mm(str(l), fontsize) for l in labels)


def fmt_p(p: float, prefix: str = "p") -> str:
    """'p = 0.012' / 'p < 0.001' - exact values, never stars alone."""
    if p is None or not np.isfinite(p):
        return f"{prefix} = n/a"
    if p < 0.001:
        return f"{prefix} < 0.001"
    return f"{prefix} = {p:.3f}" if p < 0.1 else f"{prefix} = {p:.2f}"


def fmt_num(v: float, digits: int = 2) -> str:
    return f"{v:.{digits}f}".replace("-", "\u2212")


def pad_limits(lo: float, hi: float, frac: float = 0.05) -> tuple[float, float]:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0, 1.0
    if hi == lo:
        hi = lo + (abs(lo) if lo else 1.0)
    d = (hi - lo) * frac
    return lo - d, hi + d


def zero_line(ax, axis: str = "y") -> None:
    """A recessive line at zero when zero lies strictly inside the axis limits.
    Where the data cross zero, zero is the reference the reader compares with
    (a change, a difference, a z-score); with no background grid it must be drawn."""
    lo, hi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    if lo < 0 < hi:
        dash = {"ls": (0, REF_DASH)} if REF_DASH else {}
        (ax.axhline if axis == "y" else ax.axvline)(0.0, color=RULE, lw=LW_ZERO, zorder=1.2, **dash)


# ---------------------------------------------------------------- styles: what is active, what exists
def style_info(name: str | None = None) -> dict:
    """What a style is, as plain data: its description and the tokens a look is
    made of.  `name` None = the style of this process; any other name (or JSON
    path) is read from its file without changing the process."""
    if name is None:
        nm, tok, over = STYLE_NAME, TOKENS, STYLE
    else:
        nm, tok, over = load_style(name)
    fr, tk, ln, fo = tok.get("frame", {}), tok.get("tick", {}), tok["line"], tok["font"]
    return {"name": nm, "about": over.get("_about", ""), "provenance": over.get("_provenance", ""),
            "notes": over.get("_notes", ""), "palette": over.get("_palette", ""), "extends": over.get("_extends"),
            "frame": fr.get("style", "box"), "frame_image": fr.get("image", "box"),
            "tick": tk.get("direction", "out") + (", four sides" if tk.get("mirror") else "")
                    + (", minor" if tk.get("minor") else ""),
            "lw": {k: ln[k] for k in ("frame", "tick", "curve", "mark", "aux")},
            "font": {k: fo[k] for k in ("letter", "body", "dense", "floor")},
            "letter": dict(tok.get("letter", {})), "groups": list(tok["groups"]),
            "sign": [tok["sign"]["pos"], tok["sign"]["neg"]], "changes": sorted(k for k in over if not k.startswith("_"))}


def describe_style(name: str | None = None) -> str:
    """A few lines on a style (default: the one this process draws in)."""
    i = style_info(name)
    return "\n".join([
        f"style {i['name']}" + (f" (extends {i['extends']})" if i["extends"] else "") + f": {i['about']}",
        f"  frame {i['frame']} {i['lw']['frame']:g} pt (image-like panels: {i['frame_image']}); ticks {i['tick']}, "
        f"{i['lw']['tick']:g} pt; data line {i['lw']['curve']:g} pt; text {i['font']['body']:g} / {i['font']['dense']:g} pt, "
        f"floor {i['font']['floor']:g} pt; panel letter {i['font']['letter']:g} pt {i['letter'].get('weight', 'bold')} "
        f"{i['letter'].get('case', 'lower')} case",
        f"  groups {' '.join(i['groups'])}",
        f"  sign +{i['sign'][0]} / -{i['sign'][1]}" + (f"; palette: {i['palette']}" if i["palette"] else ""),
    ] + ([f"  notes: {i['notes']}"] if i["notes"] else []))


# ---------------------------------------------------------------- occasions (journal, grant, slide, poster)
OCCASION_NAME = (os.environ.get("SCIFIG_OCCASION") or "nature").strip() or "nature"


def list_occasions() -> list[str]:
    return [k for k in _read_json(OCCASIONS_PATH) if not k.startswith("_")]


def occasion(name: str | None = None, allow_unverified: bool = False) -> dict:
    """The page specification of a venue or occasion (assets/occasions.json):
    widths, greatest height, fonts and sizes, panel-letter convention, line
    limits, colour mode, formats, and the matching arguments of the
    figure-rules checker.  `name` None = SCIFIG_OCCASION, else `nature`.

    An entry whose official page could not be read is marked `verified: false`
    and is refused unless `allow_unverified=True`: its numbers are candidates
    from search-engine extracts, not a specification."""
    name = (name or OCCASION_NAME).strip()
    table = _read_json(OCCASIONS_PATH)
    if name.startswith("_") or name not in table:
        raise ValueError(f"unknown occasion {name!r}: choose from {', '.join(k for k in table if not k.startswith('_'))}")
    occ = dict(table[name], name=name)
    if not occ.get("verified") and not allow_unverified:
        raise ValueError(
            f"occasion {name!r} is UNVERIFIED: its official page could not be read on {occ.get('retrieved', 'the retrieval date')}, "
            f"so the stored values are unconfirmed extracts. Read {occ.get('check', occ.get('source', 'the official author guidelines'))} "
            "and correct assets/occasions.json (then set `verified` to true), or pass allow_unverified=True to use "
            "the candidates knowingly.")
    return occ


def page_width(kind: str = "double", name: str | None = None, allow_unverified: bool = False) -> float:
    """Width in mm of a `single`, `onehalf` or `double` column figure for the
    occasion.  Where the venue gives a range (Nature's 120-136 mm) the upper end
    is returned; where it has no such size the error says so."""
    if kind not in ("single", "onehalf", "double"):
        raise ValueError(f"page width kind is single, onehalf or double, not {kind!r}")
    occ = occasion(name, allow_unverified)
    w = (occ.get("width_mm") or {}).get(kind)
    if w is None:
        have = ", ".join(f"{k} {v}" for k, v in (occ.get("width_mm") or {}).items() if v is not None) or "none"
        raise ValueError(f"occasion {occ['name']!r} states no {kind} width (it has: {have}); see its notes: {occ.get('notes', '')}")
    return float(max(w) if isinstance(w, (list, tuple)) else w)


def occasion_conflicts(name: str | None = None, allow_unverified: bool = False) -> list[str]:
    """Where the active style lies outside the occasion's limits (font sizes,
    line widths, panel letter).  An empty list means the style fits."""
    occ = occasion(name, allow_unverified)
    out = []
    lo, hi = (occ.get("font_pt") or {}).get("min"), (occ.get("font_pt") or {}).get("max")
    if lo is not None and PT_FLOOR < lo - 1e-6:
        out.append(f"font floor {PT_FLOOR:g} pt is below the occasion's minimum {lo:g} pt")
    for role, pt in (("body", PT_BODY), ("dense", PT_DENSE)):
        if lo is not None and pt < lo - 1e-6:
            out.append(f"{role} text {pt:g} pt is below the occasion's minimum {lo:g} pt")
        if hi is not None and pt > hi + 1e-6:
            out.append(f"{role} text {pt:g} pt is above the occasion's maximum {hi:g} pt")
    llo, lhi = (occ.get("line_pt") or {}).get("min"), (occ.get("line_pt") or {}).get("max")
    widths = {"frame": LW_FRAME, "tick": LW_TICK, "curve": LW_CURVE, "mark": LW_MARK, "aux": LW_AUX}
    for k, v in widths.items():
        if llo is not None and v < llo - 1e-6:
            out.append(f"line.{k} {v:g} pt is thinner than the occasion's minimum {llo:g} pt")
        if lhi is not None and v > lhi + 1e-6:
            out.append(f"line.{k} {v:g} pt is thicker than the occasion's maximum {lhi:g} pt")
    pl = occ.get("panel_letter") or {}
    if pl.get("case") in ("lower", "upper") and pl["case"] != LETTER_CASE:
        out.append(f"panel letters are {LETTER_CASE} case; the occasion asks for {pl['case']} case")
    if pl.get("size_pt") is not None and abs(float(pl["size_pt"]) - PT_LETTER) > 1e-6:
        out.append(f"panel letters are {PT_LETTER:g} pt; the occasion asks for {pl['size_pt']:g} pt")
    return out
