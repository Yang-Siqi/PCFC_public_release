"""Fig. 4  Molecular and functional correspondence of the Haufe maps: redraw from the group-level data and compare with the published PNG.

    python figures/make_fig4.py

Drawing code: figures/_lib/spatial/fig4_compact_v3.py.
Library: figures/_lib/spatial/plot_figure4_v18.py (imported by the drawing code).
The figure in the paper is a hand-edited version of this drawing (layout only):
figures/published_edited/Figure4.svg.
Output: figures/out/spatial/Figure4_compact_v3.png and figures/out/Figure4.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("fig4"))
