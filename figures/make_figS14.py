"""Fig. S14  Neurotransmitter maps and the principal gradient against the Haufe maps: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS14.py

Drawing code: figures/_lib/spatial_maps/figureS13_v2.py.
Output: figures/out/spatial_maps/FigureS13_v2.png and figures/out/FigureS14.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS14"))
