"""Fig. S12  Gene expression and autism risk genes along the patterns: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS12.py

Drawing code: figures/_lib/gene/g13_figure_gene_si.py.
Output: figures/out/gene/gene_context_v10.png and figures/out/FigureS12.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS12"))
