"""Smoke test of the vendored plotting toolkit. Run from the package root:
    python -B tests/test_vendor_smoke.py
"""
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))

import numpy as np  # noqa: E402
from pcfc.plotting.common import S, atlas, matrix, glass, surface, set_render_cache, check_fonts  # noqa: E402

OUT = PKG / "figures" / "out" / "_smoke"  # smoke output (regenerable, not tracked)
OUT.mkdir(parents=True, exist_ok=True)
set_render_cache(OUT / "render")
for f in (OUT / "render").glob("*.npz"):
    f.unlink()                                   # force a cold render

print("font check (Arial available):", check_fonts())
rng = np.random.default_rng(0)
A = atlas.load_atlas("schaefer100_7net")
assert len(A.nodes) == 100

values = rng.normal(size=100)
rgba = surface.colours_for(values, S.get_cmap("signed"), -2, 2)
t0 = time.time(); imgs = surface.render_rgba(rgba, renderer="mpl"); t_cold = time.time() - t0
t0 = time.time(); imgs2 = surface.render_rgba(rgba, renderer="mpl"); t_warm = time.time() - t0
assert set(imgs) == {"L_lateral", "L_medial", "dorsal", "R_medial", "R_lateral"}
assert all(np.array_equal(imgs[k], imgs2[k]) for k in imgs)
print(f"surface render cold {t_cold:.2f} s, cached reload {t_warm:.2f} s")

M = rng.normal(size=(100, 100)); M = (M + M.T) / 2; np.fill_diagonal(M, 0)
perm, blocks = atlas.order_indices(A, "hemi-network")
fig = S.new_figure(120, 45)
ax = S.ax_mm(fig, 2, 2, 55, 40)
glass.frame_view(ax, "dorsal", (55, 40))
glass.draw_outline(ax, "dorsal")
matrix.draw_parcel_matrix(fig, (65, 5, 38, 38), M[np.ix_(perm, perm)], blocks, A, lo=-2, hi=2)
img = imgs["dorsal"]
axi = S.ax_mm(fig, 105, 8, 14, 14)
axi.imshow(img); axi.axis("off")
S.text_mm(fig, 2, 44, "smoke test", fontsize=S.PT_DENSE)
S.save(fig, OUT / "smoke", formats=("png",), dpi=150)
assert (OUT / "smoke.png").stat().st_size > 5000
print("saved", OUT / "smoke.png")
print("SMOKE OK")
