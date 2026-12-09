"""Fig. 2  Cross-release reproducibility of edgewise and regional representations: redraw from the group-level data and compare with the published PNG.

    python figures/make_fig2.py

Drawing code: figures/_lib/core/fig2_compact_v2.py.
The PNG is rendered from the drawing's PDF with MuPDF (PyMuPDF).
Output: figures/out/fig2/Figure2_compact_v2.png and figures/out/Figure2.png.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402

if __name__ == "__main__":
    sys.exit(runner.main("fig2"))
