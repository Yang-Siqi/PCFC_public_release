#!/usr/bin/env python3
"""Greyscale / colour-vision proof sheet: the shared implementation in ``scifig.qa``."""

import sys

from scifig import qa as _shared

sys.modules[__name__] = _shared
