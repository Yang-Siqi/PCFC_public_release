"""Fig. S13  Neurosynth terms and neurotransmitter maps against the patterns: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS13.py

Drawing code: figures/_lib/spatial/figureS12_v2.py.
Output: figures/out/spatial/FigureS12_v2.png and figures/out/FigureS13.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS13"))
