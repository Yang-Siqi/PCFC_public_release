"""Fig. S1  Composition of the 1,392 participants from 35 sites: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS1.py

Drawing code: figures/_lib/cohort/s1_plot_v3.py.
Output: figures/out/cohort/FigureS1_v3.png and figures/out/FigureS1.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS1"))
