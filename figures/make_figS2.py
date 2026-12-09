"""Fig. S2  Learning a pattern, one statistic in two expressions, and a four-ROI example: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS2.py

Drawing code: figures/_lib/schematic/toy_example.py, figures/_lib/schematic/plot_figureS2_v5.py.
Output: figures/out/schematic/FigureS2_v5.png and figures/out/FigureS2.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS2"))
