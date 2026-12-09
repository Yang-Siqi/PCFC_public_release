"""Fig. S10  Hyper- and hypoconnectivity of one hub ROI along v_max: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS10.py

Drawing code: figures/_lib/edgewise/plot_FigureS10_v2.py.
Output: figures/out/edgewise/FigureS10_v2.png and figures/out/FigureS10.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS10"))
