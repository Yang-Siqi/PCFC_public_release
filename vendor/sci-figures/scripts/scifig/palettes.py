#!/usr/bin/env python3
r"""Colour menu - ONE for the whole skill: what `--palette` and
`--network-colors`, `--sign-colors` and `--cmap` accept, and a swatch sheet to
choose from.  `brainfig.palettes` is this module (as `brainfig.style` is
`scifig.style`), so the statistical and the brain commands print the same menu.

Where the colours come from (all public; none is an official house palette -
journals do not publish one):

* `groups` - the group palette of the active style.  In the house style it was
  stepped until it passed a colour-blind validator: OKLab lightness 0.43-0.77
  for every slot, chroma >= 0.10, adjacent slots at least Delta E 8 apart under
  deuteranopia / protanopia, at least 15 apart with normal vision, >= 3:1
  contrast on white.  Slot 4 is the manuscript's brick, so two- and three-group
  figures never borrow the sign colours.
* NPG, AAAS, NEJM, Lancet, JAMA - the palettes the `ggsci` R package distilled
  from those journals' figures ("inspired by"; not official).
* Okabe-Ito - the colour-blind-safe set of Nature Methods' "Points of view:
  Color blindness" (Wong, 2011), the palette Nature's figure guide prints.
* Paul Tol's bright / muted / vibrant / high-contrast / medium-contrast schemes
  and Petroff's 6 / 8 / 10 colour cycles (colour-blind safe by design).
* `paper` - the manuscript's own method / set colours, too close to one another
  for more than about three groups; `yeo7` - the Yeo 7-network LUT.
* ColorBrewer (Brewer & Harrower) sequential and diverging schemes, which
  matplotlib ships by name (Blues, Reds, RdBu_r, PuOr_r, BrBG, PiYG ...);
  matplotlib's perceptually uniform ramps (viridis, magma, inferno, plasma,
  cividis) and the Crameri diverging trio it bundles since 3.9 (berlin,
  managua, vanimo).  Crameri's sequential maps become available as
  `cmc.batlow` after `pip install cmcrameri`.

The palettes themselves live in `assets/tokens.json` (`categorical`, `ramps`)
and, for a style preset, in its overlay; this module adds the notes, the named
sign pairs and the sheet.

Rainbow maps (jet, rainbow, hsv, turbo) are refused on purpose: they are not
perceptually uniform and invent boundaries (Crameri, Shephard & Heron, Nat
Commun 2020).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import style as S

# ---------------------------------------------------------------- categorical
CATEGORICAL = S.CATEGORICAL            # {name: colours}: tokens.json, with the active style's `groups`
CATEGORICAL_NOTE = {
    "groups": "the default groups of the style (house: 7 slots, colour-blind validated; slot 4 = brick)",
    "okabe_ito": "colour-blind safe (Wong 2011; printed in Nature's figure guide); yellow is weak on white",
    "tol_bright": "colour-blind safe, 7 colours", "tol_muted": "colour-blind safe, 10 softer colours",
    "tol_vibrant": "colour-blind safe, 7 saturated colours",
    "tol_high_contrast": "colour-blind safe and greyscale-separable, 3 colours",
    "tol_medium_contrast": "colour-blind safe, 6 colours in light / dark pairs",
    "petroff6": "Petroff 2021, optimised for colour vision and greyscale; matplotlib petroff6",
    "petroff8": "Petroff 2021, 8 colours", "petroff10": "Petroff 2021, 10 colours (matplotlib petroff10)",
    "npg": "Nature-family look (ggsci NPG; unofficial): coral, cyan, teal, navy ...",
    "aaas": "Science look (ggsci AAAS)", "nejm": "NEJM look (ggsci)",
    "lancet": "Lancet look (ggsci)", "jama": "JAMA look (ggsci); its brick is the house sign colour",
    "paper": "the manuscript's method / set colours - up to about 3 groups",
    "yeo7": "Yeo 7-network LUT, for network identity only",
}
# As a NETWORK palette Okabe-Ito keeps the order of its source (orange first, black
# last), which is what `--network-colors okabe_ito` has always drawn.  As a GROUP
# palette the slots in tokens.json are reordered so that the weak yellow comes late.
NETWORK_ORDER = {
    "okabe_ito": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"],
}

# ---------------------------------------------------------------- sign pairs (positive, negative)
SIGN_PAIRS = {
    "paper": (S.SIGN_POS, S.SIGN_NEG),    # the pair of the active style (house: JAMA brick / steel)
    "rdbu": ("#B2182B", "#2166AC"),       # ColorBrewer RdBu ends - the most common signed pair in NN
    "warm_cool": ("#D6604D", "#4393C3"),  # RdBu inner stops, lighter
    "coolwarm": ("#B40426", "#3B4CC0"),   # Moreland cool-warm ends
    "okabe": ("#D55E00", "#0072B2"),      # vermilion / blue, colour-blind safe
    "puor": ("#E08214", "#8073AC"),       # orange / purple, colour-blind safe, no red-green
    "npg": ("#E64B35", "#4DBBD5"),
    "nejm": ("#BC3C29", "#0072B5"),
    "aaas": ("#EE0000", "#3B4992"),
    "lancet": ("#ED0000", "#00468B"),
    "berlin": ("#FFACAC", "#9EB0FF"),     # light ends of matplotlib's berlin (dark centre map)
}
SIGN_NOTE = {
    "paper": "the pair of the style (house: brick / steel; equal lightness, so not greyscale-separable)",
    "rdbu": "saturated ColorBrewer ends; classic FC / t-map pair",
    "warm_cool": "softer RdBu stops, good on dense edge bundles",
    "coolwarm": "matplotlib coolwarm ends",
    "okabe": "Okabe-Ito vermilion / blue; safest for colour-blind readers",
    "puor": "orange / purple: avoids red-green entirely",
    "npg": "NPG coral / cyan", "nejm": "NEJM brick / cerulean", "aaas": "AAAS red / indigo",
    "lancet": "Lancet red / navy", "berlin": "for dark backgrounds only",
}

# ---------------------------------------------------------------- ramp menus (name -> note)
# The first seven are ROLES whose colours belong to the style (the words in
# brackets describe the house style); the rest are fixed maps.
SEQUENTIAL = {
    "blue": "a plain magnitude, the default; alias `seq` (house: pale -> deep blue)",
    "pos": "positive magnitude (house: blush -> wine)",
    "neg": "negative magnitude (house: ice -> navy)",
    "expr": "an external quantity, e.g. gene expression (sage -> pine)",
    "r": "prediction r (yellow -> rose -> purple)",
    "sim": "similarity (mint -> ocean)",
    "grey": "counts (light -> ink)",
    "Blues": "ColorBrewer single hue", "Reds": "ColorBrewer single hue",
    "Purples": "ColorBrewer single hue", "Greens": "ColorBrewer single hue",
    "Oranges": "ColorBrewer single hue", "Greys": "ColorBrewer single hue",
    "YlOrRd": "ColorBrewer multi-hue, warm", "YlGnBu": "ColorBrewer multi-hue, cool",
    "GnBu": "ColorBrewer multi-hue", "BuPu": "ColorBrewer multi-hue", "PuRd": "ColorBrewer multi-hue",
    "OrRd": "ColorBrewer multi-hue",
    "viridis": "perceptually uniform, colour-blind safe",
    "magma": "perceptually uniform, dark -> light warm", "inferno": "perceptually uniform, high contrast",
    "plasma": "perceptually uniform, purple -> yellow",
    "cividis": "perceptually uniform, blue -> yellow, optimised for colour-vision deficiency",
}
DIVERGING = {
    "signed": "a signed quantity, the default; follows the sign pair (house: navy -> white -> wine)",
    "rdbu": "3-stop red-white-blue",
    "RdBu_r": "ColorBrewer 11-class red-white-blue (the most common signed ramp)",
    "coolwarm": "Moreland cool-warm (smooth, no white centre)",
    "PuOr_r": "purple-white-orange, colour-blind safe",
    "BrBG": "brown-white-teal, colour-blind safe",
    "PiYG": "pink-white-green",
    "berlin": "Crameri, blue-black-red (dark centre)",
    "managua": "Crameri, dark centre",
    "vanimo": "Crameri, purple-black-green (dark centre)",
}
AVOID = ["jet", "rainbow", "hsv", "turbo", "gist_rainbow", "nipy_spectral"]


def style_ramps() -> dict:
    """{name: note} of the ramps the active style adds to the menu (e.g. `pred`
    and `stab` of the `snm` style): sequential unless listed as diverging."""
    return {n: f"a ramp of the `{S.STYLE_NAME}` style" for n in S.TOKENS["ramps"]
            if n not in SEQUENTIAL and n not in DIVERGING}


def categorical(name: str, n: int | None = None) -> list[str]:
    """A named palette in the order that colours atlas networks (the order of
    its source); the first `n` colours when `n` is given."""
    cols = NETWORK_ORDER.get(name) or CATEGORICAL[name]
    if n is None:
        return list(cols)
    if n > len(cols):
        raise ValueError(f"palette {name!r} has {len(cols)} colours, {n} requested")
    return list(cols[:n])


def network_colors(atlas, spec: str) -> dict:
    """{network: colour} for the atlas' network order from a palette name, a
    JSON file {network: colour}, or a comma list of hex colours."""
    import json
    p = Path(spec)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if spec in CATEGORICAL:
        cols = categorical(spec, len(atlas.network_order))
    elif "," in spec:
        cols = [c.strip() for c in spec.split(",") if c.strip()]
        if len(cols) < len(atlas.network_order):
            raise ValueError(f"{len(cols)} colours for {len(atlas.network_order)} networks")
    else:
        raise ValueError(f"unknown network palette {spec!r}; choose from {list(CATEGORICAL)} or a JSON file")
    return dict(zip(atlas.network_order, cols))


def sign_pair(spec: str) -> tuple[str, str]:
    """(positive, negative) from a preset name or 'POS,NEG'."""
    if spec in SIGN_PAIRS:
        return SIGN_PAIRS[spec]
    parts = [s.strip() for s in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"sign colours must be a preset {list(SIGN_PAIRS)} or 'POS,NEG'")
    return parts[0], parts[1]


def menu_text() -> str:
    lines = [f"Colour menu (style: {S.STYLE_NAME})",
             "Group / network palettes (--palette NAME, --network-colors NAME, or a comma list of hex colours):"]
    lines += [f"  {n:19s} {' '.join(c)}\n  {'':19s} {CATEGORICAL_NOTE.get(n, '')}" for n, c in CATEGORICAL.items()]
    lines += ["Sign pairs (--sign-colors NAME or 'POS,NEG'; scifig takes 'POS,NEG' only):"]
    lines += [f"  {n:10s} {p} / {q}   {SIGN_NOTE.get(n, '')}" for n, (p, q) in SIGN_PAIRS.items()]
    lines += ["Sequential ramps (--cmap):"] + [f"  {n:10s} {note}" for n, note in {**SEQUENTIAL, **style_ramps()}.items()]
    lines += ["Diverging ramps (--cmap; limits symmetric about 0):"] + [f"  {n:10s} {note}" for n, note in DIVERGING.items()]
    lines += ["Refused: " + ", ".join(AVOID)]
    return "\n".join(lines)


# ---------------------------------------------------------------- the sheet
def _ramp_strip(fig, x, y, w, h, cmap):
    ax = S.ax_mm(fig, x, y, w, h)
    ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto", extent=[0, 1, 0, 1], interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(S.LW_AUX)
        sp.set_color(S.RULE)


def _swatches(fig, x, y, colours, sw=3.2, h=3.2, gap=0.5):
    from matplotlib.patches import Rectangle
    W, H = S.size_mm(fig)
    for k, c in enumerate(colours):
        xx = x + k * (sw + gap)
        fig.patches.append(Rectangle((xx / W, 1.0 - (y + h) / H), sw / W, h / H, transform=fig.transFigure,
                                     facecolor=c, edgecolor="none"))
    return x + len(colours) * (sw + gap)


def palette_sheet(out_png: str | Path, sign_pair_name: str = "paper") -> str:
    """Render every option as swatches / strips with its name and note."""
    import matplotlib.pyplot as plt
    row = 5.2
    seq = {**SEQUENTIAL, **style_ramps()}
    n_rows = len(CATEGORICAL) + len(SIGN_PAIRS) + len(seq) + len(DIVERGING) + 9
    W, H = 180.0, 6.0 + n_rows * row
    fig = S.new_figure(W, H)
    y = 4.0
    x_name, x_strip, w_strip, x_note = 2.0, 30.0, 36.0, 70.0

    def header(text):
        nonlocal y
        S.text_mm(fig, x_name, y + 3.0, text, fontweight="bold")
        y += row

    def note(text, x=x_note):
        S.text_mm(fig, x, y + 2.6, text, color=S.MUTED, fontsize=S.PT_DENSE)

    header(f"Group and network palettes  (--palette NAME, --network-colors NAME)   style: {S.STYLE_NAME}")
    for name, cols in CATEGORICAL.items():
        S.text_mm(fig, x_name, y + 2.6, name)
        _swatches(fig, x_strip, y, cols)
        note(CATEGORICAL_NOTE.get(name, ""))
        y += row
    y += row * 0.5
    header("Sign pairs  (--sign-colors NAME or POS,NEG)   positive | negative | the diverging ramp they define")
    for name, (pos, neg) in SIGN_PAIRS.items():
        S.text_mm(fig, x_name, y + 2.6, name + (" (active)" if name == sign_pair_name else ""))
        _swatches(fig, x_strip, y, [pos, neg], sw=5.0, h=3.4, gap=0.8)
        _ramp_strip(fig, x_strip + 13.0, y, w_strip - 13.0, 3.4, S.diverging_from_pair(pos, neg))
        note(SIGN_NOTE.get(name, ""))
        y += row
    y += row * 0.5
    header("Sequential ramps  (--cmap NAME)")
    for name, text in seq.items():
        S.text_mm(fig, x_name, y + 2.6, name)
        _ramp_strip(fig, x_strip, y, w_strip, 3.4, S.get_cmap(name))
        note(text)
        y += row
    y += row * 0.5
    header("Diverging ramps  (--cmap NAME; limits symmetric about 0)")
    for name, text in DIVERGING.items():
        S.text_mm(fig, x_name, y + 2.6, name)
        _ramp_strip(fig, x_strip, y, w_strip, 3.4, S.get_cmap(name))
        note(text)
        y += row
    note("Refused: " + ", ".join(AVOID) + "  (rainbow maps are not perceptually uniform - Crameri et al., Nat Commun 2020)",
         x=x_name)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return str(out)
