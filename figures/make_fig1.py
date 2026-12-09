"""Fig. 1  Diagnostic discrimination with PCFC: redraw from the group-level data and compare with the published PNG.

    python figures/make_fig1.py

Drawing code: figures/_lib/core/p1_figure1_v13h.py.
The figure in the paper is a hand-edited version of this drawing (layout and text only):
figures/published_edited/Figure1.svg.
Output: figures/out/fig1/Figure1_v13h.png and figures/out/Figure1.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("fig1"))
