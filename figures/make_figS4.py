"""Fig. S4  PCFC with the Schaefer atlas with 200 ROIs: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS4.py

Drawing code: figures/_lib/schaefer200/plot_FigureS5_v4.py.
Output: figures/out/schaefer200/FigureS5_v4.png and figures/out/FigureS4.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS4"))
