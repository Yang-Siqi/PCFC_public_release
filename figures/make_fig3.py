"""Fig. 3  Regional assemblies and connection contributions to the PCFC differences: redraw from the group-level data and compare with the published PNG.

    python figures/make_fig3.py

Drawing code: figures/_lib/core/p3_figure3_v30.py.
The figure in the paper is a hand-edited version of this drawing (layout and text only):
figures/published_edited/Figure3.svg.
Output: figures/out/fig3/Figure3_v30.png and figures/out/Figure3.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("fig3"))
