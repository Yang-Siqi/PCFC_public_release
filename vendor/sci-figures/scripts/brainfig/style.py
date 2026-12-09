#!/usr/bin/env python3
r"""The design system of the brain figures IS the shared one: ``scifig.style``.

Statistical panels and brain panels are drawn by one figure language - Arial,
7 pt for everything a reader reads, brick / steel for the sign of a weight,
single-hue ramps, millimetre boxes measured from the top of the page - and its
values live in one place, ``assets/tokens.json``, read by ``scifig/style.py``.
The brain-only values (medial wall, outline and sulcus greys, the two outline
weights) are the ``brain`` block of that file.

This module therefore holds no values of its own.  ``from . import style as S``
in the brain renderers, and ``from brainfig import style`` in older project
scripts, both receive the ``scifig.style`` module object itself, so a call such
as ``S.set_sign_pair(...)`` changes the one copy every renderer reads.
"""

import sys

from scifig import style as _shared

sys.modules[__name__] = _shared
