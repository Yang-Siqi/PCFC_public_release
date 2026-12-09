"""Fig. S9  The learned pattern v_max compared with a left-right contrast: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS9.py

Drawing code: figures/_lib/discrimination/plot_FigureS9_v2.py.
Output: figures/out/discrimination/FigureS9_v2.png and figures/out/FigureS9.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS9"))
