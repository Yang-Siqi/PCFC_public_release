"""Fig. S8  Held-out group differences in cross-release transfer: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS8.py

Drawing code: figures/_lib/group_effects/plot_FigureS8_v1.py.
Output: figures/out/group_effects/FigureS8_v1.png and figures/out/FigureS8.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS8"))
