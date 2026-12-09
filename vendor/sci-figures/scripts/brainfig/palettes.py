#!/usr/bin/env python3
r"""The colour menu of the brain figures IS the shared one: ``scifig.palettes``.

There used to be two menus that differed (the statistical one read its group
palettes from ``assets/tokens.json``, the brain one carried its own lists and
the named sign pairs).  They are one module now: ``from . import palettes`` in
the brain renderers and ``brainfig.py palettes`` receive ``scifig.palettes``
itself, with everything the brain commands use - ``CATEGORICAL``,
``SIGN_PAIRS``, ``categorical``, ``network_colors``, ``sign_pair``,
``menu_text`` and ``palette_sheet``.  As a network palette ``okabe_ito`` keeps
the order of its source (``NETWORK_ORDER``), so earlier brain figures redraw
unchanged.
"""

import sys

from scifig import palettes as _shared

sys.modules[__name__] = _shared
