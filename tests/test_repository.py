"""Repository checks: every figure data file is listed in figures/data/MANIFEST.csv with its md5; participant-level
content only in the one file where it belongs (the Fig. 5C-E points, without identifiers; its columns and row counts
are checked here) and no top-level data/ folder; no fitting code; no imaging data or time series; no very large
files; the SI tables are Table S1 and Dataset S1 (si/tables) and the result tables listed in si/results/README.md.

    python -m pytest tests/test_repository.py

"Repository files" are the files git would commit (tracked plus untracked, not ignored); without git, every file
outside .git, figures/out and the Python caches.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "figures" / "data"
PARTICIPANT_COLUMNS = re.compile(r"^(sub_?id|subject(_id)?|participant(_id)?)$", re.I)
# participant-level content is published only in this file (Fig. 5C-E points, no identifiers); the participant-level
# derived data (FC matrices, participant table, cross-validation outputs) are not distributed, so there is no
# top-level data/ folder
PARTICIPANT_FILES = {"figures/data/clinical/fig5_scatter_points.csv"}
FIG5_POINTS = "figures/data/clinical/fig5_scatter_points.csv"
WITHDRAWN_DIR = "data/"
# the fitting code is not distributed (pcfc/interface.py documents it)
FORBIDDEN_DIRS = ("pcfc/engines/", "analysis/")
FORBIDDEN_MODULES = {"unified_engine", "m9s1_engine", "m2_core", "release_fit_core", "fit_units", "cross_release",
                     "fig1_tables", "fig2_tables"}
FORBIDDEN_DEFS = {"pcfc_directions", "training_target_z", "fit_readout", "unified_engine", "m9s1_engine", "m2_core",
                  "standard_residual", "template_basis", "bands_for_rows", "r_candidates", "project_S",
                  "quad_scores", "combined_unit", "loso_unit", "frozen_readout", "frozen_readouts", "fit_m3", "fit_m2",
                  "conventional_m2", "make_units", "load_td"}
# imaging data and regional time series are not distributed (atlas label files are allowed)
FORBIDDEN_SUFFIXES = (".mat", ".1d", ".nii", ".nii.gz", ".h5", ".hdf5", ".dtseries.nii", ".func.gii")
ALLOWED_SUFFIXES = (".dlabel.nii",)
MAX_BYTES = 50 * 1024 ** 2


def _md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def _repo_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8")
        files = [f for f in out.split("\0") if f]
        return sorted(f for f in files if (ROOT / f).is_file())                  # skip deletions not yet staged
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", "__pycache__", ".pytest_cache"}
        return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                      if p.is_file() and not skip & set(p.relative_to(ROOT).parts)
                      and not p.relative_to(ROOT).as_posix().startswith("figures/out/"))


FILES = _repo_files()


def _participant_level_allowed(rel: str) -> bool:
    return rel in PARTICIPANT_FILES


def test_manifest_lists_every_data_file_with_its_md5():
    with open(DATA / "MANIFEST.csv", newline="", encoding="utf-8") as fh:
        rows = {r["file"]: r for r in csv.DictReader(fh)}
    files = sorted(p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "MANIFEST.csv")
    assert sorted(rows) == files
    for f in files:
        assert rows[f]["md5"] == _md5(DATA / f), f
        assert rows[f]["licence"], f


def test_no_top_level_data_folder():
    """The participant-level derived data are not distributed: no repository file (tracked, or untracked and not
    ignored) lies under a top-level data/ folder, and no file at all lies there on disk apart from the git-ignored
    local working copies in data/private/."""
    assert not [f for f in FILES if f.startswith(WITHDRAWN_DIR)]
    d = ROOT / WITHDRAWN_DIR
    left = [p.relative_to(ROOT).as_posix() for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
    assert not [f for f in left if not f.startswith(WITHDRAWN_DIR + "private/")], left[:10]


def test_fig5_points():
    """The Fig. 5C-E points: columns score, x, y only (no identifier), no missing value, and one row per autistic
    participant with the score, as many as the n of that score in the group-level table of Fig. 5."""
    import pandas as pd
    pts = pd.read_csv(ROOT / FIG5_POINTS, float_precision="round_trip")
    assert list(pts.columns) == ["score", "x", "y"] and not pts.isna().any().any()
    n = pd.read_csv(ROOT / "figures/data/clinical/figure4_iq_ados_values.csv").set_index("task_id").n
    counts = pts.score.value_counts()
    assert set(counts.index) == {"ASD_ADOS_COMM", "ASD_ADOS_GOTHAM_SEVERITY", "ASD_VIQ"}
    for t, c in counts.items():
        assert c == n[t], t


def test_participant_level_tables_only_in_the_fig5_points_file():
    for rel in FILES:
        p = ROOT / rel
        assert "private" not in p.name.lower(), rel
        if _participant_level_allowed(rel):
            continue
        if p.suffix.lower() in (".csv", ".tsv"):
            first = p.read_text(encoding="utf-8-sig").split("\n", 1)[0]
            head = next(csv.reader(io.StringIO(first), delimiter="\t" if p.suffix.lower() == ".tsv" else ","), [])
            assert not any(PARTICIPANT_COLUMNS.match(h.strip()) for h in head), rel
        elif p.suffix.lower() == ".npz":
            with zipfile.ZipFile(p) as z:
                keys = [n[:-4] if n.endswith(".npy") else n for n in z.namelist()]
            assert not any(PARTICIPANT_COLUMNS.match(k) or k.lower().endswith("sub_id") for k in keys), rel


def test_no_fitting_code():
    for rel in FILES:
        assert not rel.startswith(FORBIDDEN_DIRS), rel
        if not rel.endswith(".py"):
            continue
        assert Path(rel).stem not in FORBIDDEN_MODULES, rel
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert node.name not in FORBIDDEN_DEFS, f"{rel}: def {node.name}"
            elif isinstance(node, ast.Import):
                for a in node.names:
                    assert not set(a.name.split(".")) & FORBIDDEN_MODULES, f"{rel}: import {a.name}"
            elif isinstance(node, ast.ImportFrom):
                mods = set((node.module or "").split(".")) | {a.name for a in node.names}
                assert not mods & FORBIDDEN_MODULES, f"{rel}: from {node.module} import ..."
                assert "engines" not in (node.module or "").split("."), f"{rel}: from {node.module} import ..."


def test_no_imaging_data_or_time_series():
    for rel in FILES:
        low = rel.lower()
        if low.endswith(ALLOWED_SUFFIXES):
            continue
        assert not low.endswith(FORBIDDEN_SUFFIXES), rel


def test_no_file_larger_than_50_mb():
    for rel in FILES:
        assert (ROOT / rel).stat().st_size <= MAX_BYTES, rel


SI_RESULT_TABLES = ("combat_auc.csv", "combat_group_differences.csv", "combat_pattern_similarity.csv", "gsr_auc.csv",
                    "gsr_group_differences.csv", "gsr_pattern_similarity.csv", "assembly_block_delta_fc.csv",
                    "cross_release_similarity.csv", "neurosynth_calibration.csv", "neurotransmitter_pattern_tests.csv")


def test_si_tables_present():
    tables = ROOT / "si" / "tables"
    for name in ("TableS1.csv", "TableS1.md", "DatasetS1.csv", "DatasetS1_legend.md"):
        assert (tables / name).is_file(), name
    left = sorted(p.name for p in tables.iterdir() if re.match(r"TableS[2-9]", p.name))
    assert not left, f"numbered SI tables other than Table S1: {left}"
    results = ROOT / "si" / "results"
    for name in ("README.md", "build_result_tables.py"):
        assert (results / name).is_file(), name
    assert sorted(p.name for p in results.glob("*.csv")) == sorted(SI_RESULT_TABLES)
