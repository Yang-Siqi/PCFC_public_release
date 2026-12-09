"""Fig. S3  Diagnostic discrimination in three validation schemes: redraw from the group-level data and compare with the published PNG.

    python figures/make_figS3.py

Drawing code: figures/_lib/discrimination/plot_figS03_v3b.py.
Output: figures/out/discrimination/FigureS03_validation_v3b.png and figures/out/FigureS3.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("figS3"))
