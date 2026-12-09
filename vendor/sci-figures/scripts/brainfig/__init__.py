"""brainfig - publication brain figures in the SNM manuscript style.

Sub-modules: style (the shared design system + mm layout), atlas (tables,
matrices, selection), glass (node-edge glass brains), family (the lateral
"family brain" look), matrix (parcel / network matrices), chord (circos-style
ribbons), surface (cortical surfaces by wb_command or matplotlib),
regions (anatomical regions on a glass hemisphere), qa (colour-blind proof).  `python scripts/brainfig.py --help` is the CLI.
"""

from . import style, atlas, glass, family, matrix, chord, surface, regions, qa, palettes  # noqa: F401

__version__ = "1.0.0"
