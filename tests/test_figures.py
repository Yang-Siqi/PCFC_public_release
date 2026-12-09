"""Figure regeneration: every figure script redraws the published PNG from figures/data.

Slow (several minutes for all 19 figures: Figs. 1 to 5 and S1 to S14), so it runs only when PCFC_TEST_FIGURES=1 is set:

    PCFC_TEST_FIGURES=1 python -m pytest tests/test_figures.py

Byte-identical PNGs need the pinned environment (environment.yml) and the Arial font; on another system expect
small anti-aliasing differences.  How each figure is compared (whole PNG or some pixel rows) is set in the column
`compare` of figures/expected_png_md5.csv.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures" / "_lib"))
import runner  # noqa: E402

FIGS = list(runner.FIGURES)


def test_every_figure_has_an_entry_script_and_an_expected_md5():
    exp = runner.expected()
    assert FIGS == ["fig1", "fig2", "fig3", "fig4", "fig5"] + [f"figS{i}" for i in range(1, 15)]
    assert sorted(exp) == sorted(FIGS)
    for tag in FIGS:
        assert (ROOT / "figures" / f"make_{tag}.py").is_file(), tag
        assert tag in exp, tag
        for script, _, _ in runner.FIGURES[tag][0]:
            assert (runner.LIB / script).is_file(), script


@pytest.mark.skipif(os.environ.get("PCFC_TEST_FIGURES") != "1", reason="set PCFC_TEST_FIGURES=1 to redraw all figures")
@pytest.mark.parametrize("tag", FIGS)
def test_figure_regenerates(tag):
    res = runner.run(tag, quiet=True)
    assert res["ok"], res["status"] + "\n" + res["log"][-2000:]


@pytest.mark.skipif(os.environ.get("PCFC_TEST_FIGURES") != "1", reason="set PCFC_TEST_FIGURES=1 to redraw all figures")
def test_schematic_tables_reproduce():
    """figures/_lib/schematic/make_maps_figureS2_v3.py, the provenance code of the shipped tables in
    figures/data/schematic (Fig. S2 no longer runs it), rewrites both tables byte for byte.  The third file it writes,
    FigureS2_v3_maps_meta.json, records the input paths of the run and is not compared."""
    script = runner.LIB / "schematic" / "make_maps_figureS2_v3.py"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", S2V3_ALLOW_REWRITE="1")
    p = subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=str(script.parent), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    for name in ("FigureS2_v3_brain_maps.csv", "FigureS2_v3_coefficients.csv"):
        got = (runner.OUT / "schematic" / name).read_bytes()
        assert got == (ROOT / "figures" / "data" / "schematic" / name).read_bytes(), name


def test_published_edited_versions():
    """The published versions of Figs. 1, 3 and 4 (finished by hand in Inkscape: SVG and its 900-dpi PNG export) and of
    Fig. 5 (the script's SVG exported by Inkscape at 900 dpi; PNG only, because its SVG and PDF would hold the
    coordinates of the per-participant points of panels C to E): present, raster images embedded in the SVGs, no
    editor fields that hold file names of the authors' machines, and each PNG equal to the column published_png_md5
    of figures/expected_png_md5.csv."""
    import hashlib
    d = ROOT / "figures" / "published_edited"
    for name in ("Figure1.svg", "Figure3.svg", "Figure4.svg"):
        s = (d / name).read_text(encoding="utf-8")
        assert "sodipodi:docname" not in s and "inkscape:export-filename" not in s, name
        assert "<image" in s and 'xlink:href="data:image/' in s, name
        assert "file:" not in s.lower(), name
    exp = runner.expected()
    for n in (1, 3, 4, 5):
        png = d / f"Figure{n}.png"
        assert png.is_file(), png.name
        assert hashlib.md5(png.read_bytes()).hexdigest() == exp[f"fig{n}"]["published_png_md5"], png.name
    assert not (d / "Figure5.svg").exists() and not (d / "Figure5.pdf").exists()
    assert sorted(p.name for p in d.iterdir()) == ["Figure1.png", "Figure1.svg", "Figure3.png", "Figure3.svg",
                                                   "Figure4.png", "Figure4.svg", "Figure5.png"]
