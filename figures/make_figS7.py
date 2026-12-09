"""Fig. S7  The 36 connections shared by the two releases in Edgewise FC: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS7.py

Drawing code: figures/_lib/edgewise/plot_figure_s4_si165_2026-11-19.py.
Output: figures/out/edgewise/FigureS4_si165_2026-11-19.png and figures/out/FigureS7.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS7"))
