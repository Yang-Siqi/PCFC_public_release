"""Checks on the SI table, Dataset S1 and the result tables of si/.

    python -m pytest tests/test_si_tables.py -q

(i)   si/results/build_result_tables.py --check: every shipped result table is rebuilt byte for byte; and
      si/tables/build_tables.py --check: Table S1 and Dataset S1 are rebuilt byte for byte, and Dataset S1 is the
      file submitted with the paper (md5);
(ii)  every source_file named in a result table exists in the repository (relative path);
(iii) Table S1 agrees with figures/data/spatial/neurosynth/neurosynth_tests_v2.csv at the printed precision, and
      Dataset S1 with the same file;
(iv)  the result tables hold no participant-level rows: no identifier-like column, no participant identifier as a
      value, and the expected number of rows.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "si" / "results"
BUILD = RES / "build_result_tables.py"
NEUROSYNTH = ROOT / "figures" / "data" / "spatial" / "neurosynth" / "neurosynth_tests_v2.csv"
BUILD_TABLES = ROOT / "si" / "tables" / "build_tables.py"
# md5 of DatasetS1.csv as submitted with the paper (Dataset S1 of the SI); the shipped file must stay identical.
DATASET_S1_SUBMITTED_MD5 = "3a27da4e19487c8ffd826ce366fb88d5"

EXPECTED_ROWS = {
    "assembly_block_delta_fc.csv": 18,
    "combat_auc.csv": 6,
    "combat_group_differences.csv": 20,
    "combat_pattern_similarity.csv": 262,
    "cross_release_similarity.csv": 137,
    "gsr_auc.csv": 37,
    "gsr_group_differences.csv": 30,
    "gsr_pattern_similarity.csv": 113,
    "neurosynth_calibration.csv": 35,
    "neurotransmitter_pattern_tests.csv": 80,
}


def tables():
    return {p.name: pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(RES.glob("*.csv"))}


def test_build_check():
    r = subprocess.run([sys.executable, "-B", str(BUILD), "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_build_tables_check():
    r = subprocess.run([sys.executable, "-B", str(BUILD_TABLES), "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_dataset_s1_is_submitted_file():
    data = (ROOT / "si" / "tables" / "DatasetS1.csv").read_bytes()
    assert hashlib.md5(data).hexdigest() == DATASET_S1_SUBMITTED_MD5


def test_expected_files_and_rows():
    t = tables()
    assert sorted(t) == sorted(EXPECTED_ROWS)
    for name, n in EXPECTED_ROWS.items():
        assert len(t[name]) == n, (name, len(t[name]))


def test_source_files_exist():
    for name, df in tables().items():
        assert {"source_file", "source_selector"} <= set(df.columns), name
        assert (df.source_file != "").all() and (df.source_selector != "").all(), name
        for entry in sorted(set(df.source_file)):
            for rel in entry.split("; "):
                assert not Path(rel).is_absolute() and ":" not in rel and "\\" not in rel, (name, rel)
                assert (ROOT / rel).exists(), (name, rel)


N_PARTICIPANTS = 1392  # participants of the paper
# ABIDE identifiers (SUB_ID) of the cohort lie in these ranges (as in tests/test_privacy.py, which scans every file
# of the repository); a column may hold in-range integers by chance (e.g. counts of 100,000 randomizations), but an
# identifier column would consist mostly of them
ID_RANGES = ((50000, 51999), (28000, 30999))
MAX_CHANCE_IDS = 3
MAX_SHARE_IN_RANGE = 0.5


def test_no_participant_level_rows():
    for name, df in tables().items():
        assert len(df) < N_PARTICIPANTS, name
        for c in df.columns:
            low = c.lower()
            assert not any(k in low for k in ("sub_id", "subject", "participant_id", "subid")), (name, c)
            distinct = {v for v in set(df[c]) if v != ""}
            hits = {v for v in distinct if v.isdigit() and any(lo <= int(v) <= hi for lo, hi in ID_RANGES)}
            assert len(hits) < MAX_CHANCE_IDS or len(hits) < MAX_SHARE_IN_RANGE * len(distinct), (name, c, len(hits))


def _printed_ok(printed, value):
    """value (full precision) agrees with the printed string at its precision; '<x' means value < x."""
    s = printed.replace("−", "-").strip()
    if s.startswith("<"):
        return 0 <= value < float(s[1:])
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(value - float(s)) <= 0.5 * 10 ** (-dec) + 1e-12


def test_table_s1_against_source():
    t = pd.read_csv(ROOT / "si" / "tables" / "TableS1.csv", dtype=str, keep_default_na=False)
    t = t[t.part != "part"]
    src = pd.read_csv(NEUROSYNTH, float_precision="round_trip")
    src = src[src.family != "F5_supplementary"]  # the family of the 123 standard terms of each map
    cols = {"r": "r", "P_Moran": "p_moran", "P_FDR": "q_moran", "r, G1 partialled": "r_partial_G1"}
    n = 0
    for _, row in t.iterrows():
        if row["r"] == "":
            continue  # sub-heading row ("other attention terms")
        target = {"A": "a_max", "B": "a_min"}[row.part]
        term = row.Term.replace("†", "").strip()
        s = src[(src.target == target) & (src.term_display == term)]
        assert len(s) == 1, (target, term)
        s = s.iloc[0]
        for c, sc in cols.items():
            assert _printed_ok(row[c], float(s[sc])), (target, term, c, row[c], s[sc])
            n += 1
    assert n == 4 * (9 + 20)


def test_dataset_s1_against_source():
    d = pd.read_csv(ROOT / "si" / "tables" / "DatasetS1.csv", float_precision="round_trip")
    assert len(d) == 492 and d.groupby("target").size().to_dict() == {"a_max": 123, "a_min": 123, "v_max": 123,
                                                                      "v_min": 123}
    src = pd.read_csv(NEUROSYNTH, float_precision="round_trip")
    m = d.merge(src, on=["target", "family", "term"], how="left", validate="one_to_one", suffixes=("", "_src"))
    for c, sc in (("r", "r_src"), ("P_Moran", "p_moran"), ("P_FDR", "q_moran"), ("r_G1_partialled", "r_partial_G1"),
                  ("P_Moran_G1_partialled", "p_moran_partial_G1"), ("n_studies", "n_studies_selected")):
        assert np.nanmax(np.abs(m[c].to_numpy(float) - m[sc].to_numpy(float))) < 1e-12, c


@pytest.mark.parametrize("name", sorted(EXPECTED_ROWS))
def test_floats_round_trip(name):
    """Numbers are written so that reading them back gives the same text (repr round trip)."""
    df = pd.read_csv(RES / name, dtype=str, keep_default_na=False)
    for c in df.columns:
        for v in df[c]:
            try:
                x = float(v)
            except ValueError:
                continue
            if "." in v or "e" in v:
                assert repr(x) == v, (name, c, v)
