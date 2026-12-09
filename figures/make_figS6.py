"""Fig. S6  PCFC with and without global signal regression: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS6.py

Drawing code: figures/_lib/gsr/p3_figureS12_gsr_v3.py.
Output: figures/out/gsr/FigureS12_GSR_v3.png and figures/out/FigureS6.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS6"))
