"""Fig. 5  PCFC along v_max and clinical scores within ASD: redraw from the group-level data and compare with the published PNG.

    python figures/make_fig5.py

Drawing code: figures/_lib/clinical/fig5_compact_v2.py.
Library: figures/_lib/clinical/plot_figure5_v17.py (imported by the drawing code).
The points of panels C-E come from figures/data/clinical/fig5_scatter_points.csv (one row per autistic
participant, no IDs).
The PNG in the paper is this drawing's SVG exported by Inkscape at 900 dpi, without edits:
figures/published_edited/Figure5.png.
Output: figures/out/clinical/Figure5_compact_v2.png and figures/out/Figure5.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("fig5"))
