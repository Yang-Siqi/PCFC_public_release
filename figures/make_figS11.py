"""Fig. S11  Held-out q_min and IQ and ADOS scores within autism: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS11.py

Drawing code: figures/_lib/clinical/plot_figure_s11_panelA_2026-11-20.py.
Output: figures/out/clinical/FigureS11_panelA_2026-11-20.png and figures/out/FigureS11.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS11"))
