"""Fig. S5  PCFC with ComBat site harmonization: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS5.py

Drawing code: figures/_lib/combat/plot_FigureS6_v1.py.
Output: figures/out/combat/FigureS6_v1.png and figures/out/FigureS5.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS5"))
