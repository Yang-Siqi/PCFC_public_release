"""Privacy checks: no participant identifier anywhere, participant-level values only where the authors decided.

    python -m pytest tests/test_privacy.py -q

The repository publishes region-level and group-level results only. The one file with one row per participant is
figures/data/clinical/fig5_scatter_points.csv (the Fig. 5C to E points, without identifiers); the participant-level
derived data (FC matrices, participant table, cross-validation outputs) are not distributed, and there is no
top-level data/ folder. Every repository file (tracked plus untracked-not-ignored, as tests/test_repository.py) is
scanned; no list of expected files is needed. The tests:

  A  no participant identifiers (ABIDE SUB_ID) as values, in two layers:
     (i)  always: a CSV / TSV column, a JSON list or the keys of a JSON object, the string values of a JSON file, an
          npz / npy array or the text of a file is flagged when it holds MIN_DISTINCT_IN_RANGE or more distinct values
          in the identifier ranges of ABIDE I and ABIDE II (ID_RANGES) that also make up at least MIN_SHARE_IN_RANGE
          of its distinct values (ordinary numbers fall into the ranges by chance, but never make up most of a
          column), or MAX_DISTINCT_IDS or more distinct in-range identifiers written in the unambiguous forms
          "sub-<id>" or zero-padded to 7 digits; the rule is unit-tested on constructed examples;
     (ii) for the authors: when the environment variable PCFC_PRIVATE_PARTICIPANTS names a participant table (CSV
          with a column SUB_ID; not part of the repository), the exact scan: at most MAX_DISTINCT_IDS - 1 distinct
          SUB_IDs of that table in any column, list, key set, array or text file (see ID_TOKEN for what counts).
          Skipped when the variable is not set;
  B  no table, list or array with one entry per participant set (row count or axis length equal to the size of a
     participant set or 3 x that size; the sizes are the documented cohort counts below), unless the file is in
     SIZE_EXCEPTIONS with what a row really is;
  C  no column / key named like a participant identifier, and no column / key named like an ABIDE phenotype field that
     holds per-row values (>= MIN_ROWS_PER_PARTICIPANT entries), unless in NAME_EXCEPTIONS;
  D  no file under a top-level data/ folder; the Fig. 5 points file has exactly its three columns (no identifier) and
     no column that follows the participant order;
  F  no traces of the authors' machines in text files: absolute paths, e-mail addresses (allow-list below), CJK text.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ what may hold participant-level data
ALLOWED_FILES = {"figures/data/clinical/fig5_scatter_points.csv"}
FIG5_POINTS = "figures/data/clinical/fig5_scatter_points.csv"
FIG5_COLUMNS = ["score", "x", "y"]
WITHDRAWN_DIR = "data/"          # participant-level derived data: not distributed (local copies only in data/private/)

# formats that cannot hold a table of values, skipped by A to C and F:
SKIP_SUFFIXES = {
    ".png": "raster image", ".jpg": "raster image", ".jpeg": "raster image", ".gif": "raster image",
    ".tif": "raster image", ".tiff": "raster image", ".ico": "raster image",
    ".pdf": "rendered document",
    ".ttf": "font", ".otf": "font", ".woff": "font", ".woff2": "font",
    ".gii": "GIFTI surface mesh / atlas (vertex coordinates and labels of a template brain)",
    ".nii": "NIfTI / CIFTI atlas label file (test_repository allows only .dlabel.nii)",
    ".obj": "surface mesh", ".vtk": "surface mesh", ".ply": "surface mesh",
}
TABLE_SUFFIXES = {".csv": ",", ".tsv": "\t"}

# ------------------------------------------------------------------ A: identifiers
# (i) ABIDE identifiers (SUB_ID) are 5-digit integers. Those of the 1,392 participants of the paper lie in these two
# ranges (taken once from the authors' participant table, rounded outward to whole thousands):
ID_RANGES = {"ABIDE I": (50000, 51999), "ABIDE II": (28000, 30999)}
MIN_DISTINCT_IN_RANGE = 20      # A(i): flag at 20 or more distinct in-range values ...
MIN_SHARE_IN_RANGE = 0.5        # ... that are also at least half of the distinct values of the column / list / text
# (ii) authors only: path of the private participant table (CSV with a column SUB_ID) for the exact scan
PRIVATE_PARTICIPANTS_ENV = "PCFC_PRIVATE_PARTICIPANTS"
MAX_DISTINCT_IDS = 5            # A(ii), and A(i) for the unambiguous forms: fail at 5 or more distinct identifiers
MIN_ROWS_PER_PARTICIPANT = 20   # C: a phenotype-named column with fewer rows is a table of group statistics

# ------------------------------------------------------------------ B: participant-set sizes
# cohort counts printed in the paper (all, per release, per diagnosis, per release x diagnosis)
COHORT_SIZES = {
    1392: "all participants of the paper",
    754: "ABIDE I", 638: "ABIDE II",
    602: "ASD", 790: "TD",
    340: "ABIDE I ASD", 414: "ABIDE I TD", 262: "ABIDE II ASD", 376: "ABIDE II TD",
}
# analysis subsets that the paper and the repository document:
DOCUMENTED_SUBSET_SIZES = {
    1348: "participants of the 200-ROI analysis (data_access/preprocessing.md)",
    1391: "participants with r_AB defined after ComBat (paper)",
    1113: "training participants of an internal cross-validation model (4/5 of 1,392)",
    1114: "training participants of an internal cross-validation model (4/5 of 1,392)",
    278: "held-out participants of an internal cross-validation model (1/5 of 1,392)",
    279: "held-out participants of an internal cross-validation model (1/5 of 1,392)",
    1217: "rows of the Fig. 5C to E points (347 + 367 + 503)",
}
# plus the n of every clinical score of Fig. 5 / Fig. S11, read from this group-level table; all sizes also x 3
# (one entry per repeat of the internal cross-validation):
CLINICAL_N_TABLE = "figures/data/clinical/figure4_iq_ados_values.csv"

# file -> reason (what a row / entry really is). Granted only after inspecting the file.
SIZE_EXCEPTIONS: dict[str, str] = {
    "si/results/combat_pattern_similarity.csv":
        "one row per (pattern, comparison, statistic, pair of fits): per pattern 1 average + 15 same-split fits + "
        "105 pairs of splits + 2 x 5 summary statistics = 131, x 2 patterns = 262; |r| between patterns, no participants",
}

# ------------------------------------------------------------------ C: names
PARTICIPANT_NAME = re.compile(r"(sub_?id|subject(_?id)?|participant(_?id)?|file_?id|anonymi[sz]ed_?id)$", re.I)
PHENOTYPE_NAME = re.compile(
    r"(^|_)(dx_group|dsm_iv_tr|age_at_scan|fiq|viq|piq|ados|adi_?r|srs|scq|rbs_?r|vineland|handedness\w*|"
    r"bmi|current_med_status|eye_status_at_scan)(_|$)", re.I)
# (file, column or key) -> reason
NAME_EXCEPTIONS: dict[tuple[str, str], str] = {
}

# ------------------------------------------------------------------ F: machine traces
# patterns are built from pieces so that this file does not match them itself
ABS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>]|/(?:Users|home)/[A-Za-z]|"
                      + "Baidu" + "Sync" + r"disk|[Cc]:\\\\?Users", re.I)
# the Windows system font folder is a standard location, not a trace of a personal machine (the house style looks
# for Arial there: vendor/*/sci-figures/scripts/scifig/style.py, vendor/core/VENDOR_PROVENANCE.md)
ABS_PATH_ALLOWED = re.compile(r"[A-Za-z]:\\+Windows\\+Fonts\b", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
EMAIL_ALLOWED = {
    "noreply@example.invalid": "placeholder address (RFC 2606 reserved domain)",
    "cszhou@hkbu.edu.hk": "address of the corresponding author as printed in the paper (code and data on request)",
}
EMAIL_ALLOWED_PREFIXES = ("vendor/", "LICENSE")   # addresses inside third-party licence / citation texts
CJK = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in ((0x3000, 0x303F), (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
                                           (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF))) + "]")

# embedded images (data URIs); Inkscape writes the payload as "base64, <payload>" wrapped with spaces and line breaks
BASE64 = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=\s]+")
# an identifier token: 5 to 7 digits (optionally zero-padded, optionally "sub-" / "sub_" / "sub" in front, optionally
# ".0" behind), not part of a longer alphanumeric word (hashes) and not the fraction or integer part of a decimal
ID_TOKEN = re.compile(r"(?<![0-9A-Za-z])(?<![0-9]\.)(?:sub[-_]?)?(\d{5,7})(?:\.0+)?(?![0-9A-Za-z])(?!\.[0-9])", re.I)
# the unambiguous identifier forms: "sub-" / "sub_" / "sub" prefix, or zero-padded to 7 digits
ID_FORM = re.compile(r"(?<![0-9A-Za-z])(?<![0-9]\.)(?:sub[-_]?(\d{5,7})|(00\d{5}))(?:\.0+)?(?![0-9A-Za-z])(?!\.[0-9])",
                     re.I)


def _repo_files() -> list[str]:
    """Same logic as tests/test_repository.py::_repo_files (copied so that this file runs on its own)."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode("utf-8")
        files = [f for f in out.split("\0") if f]
        return sorted(f for f in files if (ROOT / f).is_file())
    except (OSError, subprocess.CalledProcessError):
        skip = {".git", "__pycache__", ".pytest_cache"}
        return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                      if p.is_file() and not skip & set(p.relative_to(ROOT).parts)
                      and not p.relative_to(ROOT).as_posix().startswith("figures/out/"))


FILES = _repo_files()


def _allowed(rel: str) -> bool:
    return rel in ALLOWED_FILES


def _suffix(rel: str) -> str:
    return Path(rel).suffix.lower()


def _scanned() -> list[str]:
    """Files scanned by B and C (every file apart from the Fig. 5 points and the skipped formats)."""
    return [f for f in FILES if not _allowed(f) and _suffix(f) not in SKIP_SUFFIXES]


def _scanned_for_ids() -> list[str]:
    """Files scanned by A (every file apart from the skipped formats, the Fig. 5 points included)."""
    return [f for f in FILES if _suffix(f) not in SKIP_SUFFIXES]


def _read_table(rel: str) -> tuple[list[str], list[list[str]]]:
    text = (ROOT / rel).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text), delimiter=TABLE_SUFFIXES[_suffix(rel)]))
    rows = [r for r in rows if r]
    return (rows[0], rows[1:]) if rows else ([], [])


def _text(rel: str) -> str | None:
    try:
        return (ROOT / rel).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return None


def _npy_arrays(rel: str):
    """(name, array) of an npz / npy file, loaded without pickle."""
    p = ROOT / rel
    if _suffix(rel) == ".npy":
        yield p.name, np.load(p, allow_pickle=False)
        return
    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            yield k, z[k]


def _npz_shapes(rel: str) -> dict[str, tuple]:
    """Shapes of an npz / npy file from the array headers only (large files are not loaded)."""
    def shape(fh):
        version = np.lib.format.read_magic(fh)
        hdr = np.lib.format.read_array_header_1_0(fh) if version == (1, 0) else np.lib.format.read_array_header_2_0(fh)
        return tuple(hdr[0]), hdr[2]
    p = ROOT / rel
    if _suffix(rel) == ".npy":
        with open(p, "rb") as fh:
            return {p.name: shape(fh)}
    out = {}
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            with z.open(n) as fh:
                out[n[:-4] if n.endswith(".npy") else n] = shape(fh)
    return out


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def private_ids() -> set[int]:
    """SUB_IDs of the private participant table named by PCFC_PRIVATE_PARTICIPANTS (authors only)."""
    path = os.environ.get(PRIVATE_PARTICIPANTS_ENV)
    if not path:
        pytest.skip(f"exact identifier scan skipped: set {PRIVATE_PARTICIPANTS_ENV} to a participant table (CSV with "
                    "a column SUB_ID) to run it; the range-based scan runs always")
    p = Path(path)
    assert p.is_file(), f"{PRIVATE_PARTICIPANTS_ENV} does not name a file"
    rows = list(csv.reader(io.StringIO(p.read_text(encoding="utf-8-sig"))))
    head, rows = rows[0], [r for r in rows[1:] if r]
    assert "SUB_ID" in head, f"the table named by {PRIVATE_PARTICIPANTS_ENV} has no column SUB_ID"
    j = head.index("SUB_ID")
    out = {int(float(r[j])) for r in rows}
    assert len(out) == len(rows) > 0
    return out


@pytest.fixture(scope="module")
def sizes() -> dict[int, str]:
    base: dict[int, str] = dict(COHORT_SIZES)
    for n, why in DOCUMENTED_SUBSET_SIZES.items():
        base.setdefault(n, why)
    if (ROOT / CLINICAL_N_TABLE).is_file():
        h, rr = _read_table(CLINICAL_N_TABLE)
        for r in rr:
            base.setdefault(int(float(r[h.index("n")])), f"autistic participants with {r[h.index('task_id')]}")
    out = dict(base)
    for n, why in base.items():
        out.setdefault(3 * n, f"3 x ({why})")
    return out


def _numbers(values) -> list[int]:
    """Integer values among values (int, float with zero fraction, or the ID tokens of strings)."""
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)) or v is None:
            continue
        if isinstance(v, (int, np.integer)):
            out.append(int(v))
        elif isinstance(v, (float, np.floating)):
            if np.isfinite(v) and float(v).is_integer():
                out.append(int(v))
        elif isinstance(v, (str, np.str_, bytes, np.bytes_)):
            s = v.decode("utf-8", "replace") if isinstance(v, (bytes, np.bytes_)) else str(v)
            out += [int(m.group(1)) for m in ID_TOKEN.finditer(s)]
    return out


def _in_range(n: int) -> bool:
    return any(lo <= n <= hi for lo, hi in ID_RANGES.values())


def _strong_ids(values) -> set[int]:
    """Distinct in-range identifiers written as "sub-<id>" or zero-padded to 7 digits."""
    found = set()
    for v in values:
        if isinstance(v, (str, np.str_, bytes, np.bytes_)):
            s = v.decode("utf-8", "replace") if isinstance(v, (bytes, np.bytes_)) else str(v)
            for m in ID_FORM.finditer(s):
                n = int(m.group(1) or m.group(2))
                if _in_range(n):
                    found.add(n)
    return found


def _range_flag(values) -> str | None:
    """A(i): why these values look like a list of ABIDE identifiers, or None."""
    values = list(values)
    distinct = set(_numbers(values))
    hits = {n for n in distinct if _in_range(n)}
    if len(hits) >= MIN_DISTINCT_IN_RANGE and len(hits) >= MIN_SHARE_IN_RANGE * len(distinct):
        return (f"{len(hits)} of its {len(distinct)} distinct integer values lie in the ABIDE identifier ranges, "
                f"e.g. {sorted(hits)[:3]}")
    strong = _strong_ids(values)
    if len(strong) >= MAX_DISTINCT_IDS:
        return f"{len(strong)} distinct identifiers in the form sub-<id> / zero-padded, e.g. {sorted(strong)[:3]}"
    return None


def _count_ids(values, ids: set[int]) -> set[int]:
    """distinct SUB_IDs among values (int, float with zero fraction, or strings holding ID tokens)."""
    return {n for n in _numbers(values) if n in ids}


def _json_walk(obj, path="$"):
    """yield (path, kind, items): kind 'list' (scalars of a list), 'records' (list of objects), 'keys'."""
    if isinstance(obj, dict):
        yield path, "keys", list(obj.keys())
        for k, v in obj.items():
            yield from _json_walk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        scal = [v for v in obj if not isinstance(v, (dict, list))]
        if scal:
            yield path, "list", scal
        if obj and all(isinstance(v, dict) for v in obj):
            yield path, "records", obj
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                yield from _json_walk(v, f"{path}[{i}]")


def _json_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _json_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_strings(v)
    elif isinstance(obj, str):
        yield obj


def _value_groups(rel: str):
    """(where, values) of every column / list / key set / string set / array / text of a file, as scanned by A."""
    suf = _suffix(rel)
    if suf in TABLE_SUFFIXES:
        head, rows = _read_table(rel)
        for j, h in enumerate(head):
            yield f"column {h!r}", [r[j] for r in rows if j < len(r)]
    elif suf == ".json":
        obj = json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
        for path, kind, items in _json_walk(obj):
            if kind != "records":
                yield f"{kind} at {path}", items
        yield "the string values", list(_json_strings(obj))
    elif suf in (".npz", ".npy"):
        for k, a in _npy_arrays(rel):
            if a.dtype.kind in "iuUSf":
                vals = np.unique(a.ravel()) if a.size else a.ravel()
                if a.dtype.kind == "f":
                    vals = vals[np.isfinite(vals) & (vals == np.round(vals))]
                yield f"array {k!r} {a.shape}", vals.tolist()
    else:
        text = _text(rel)
        yield "the text", None if text is None else [BASE64.sub(" ", text)]


# ------------------------------------------------------------------ A
def test_a_range_rule_on_constructed_examples():
    """A(i) catches an identifier column of 30 real-looking values and the unambiguous forms, and does not flag a
    column of exceedance counts of 100,000 randomizations (which fall into the ranges by chance)."""
    rng = np.random.default_rng(20261209)
    lo, hi = ID_RANGES["ABIDE I"]
    ids_a = rng.choice(np.arange(lo, hi + 1), 30, replace=False)
    lo2, hi2 = ID_RANGES["ABIDE II"]
    ids_b = rng.choice(np.arange(lo2, hi2 + 1), 15, replace=False)
    assert _range_flag([str(v) for v in ids_a])                                   # CSV cells
    assert _range_flag([float(v) for v in np.r_[ids_a[:10], ids_b]] + [1.0, 2.0])  # floats, mixed releases
    assert _range_flag([" ".join(f"{v}.0" for v in ids_a)])                        # a text that lists them
    assert _range_flag([f"sub-{v:07d}" for v in ids_a[:5]])                        # 5 identifiers, unambiguous form
    assert _range_flag([f"{v:07d}" for v in ids_b[:5]])                            # zero-padded to 7 digits
    assert not _range_flag([f"sub-{v:07d}" for v in ids_a[:4]])                    # 4 are tolerated
    counts = rng.integers(0, 100_001, 1000)                                        # exceedance counts
    assert sum(_in_range(int(c)) for c in set(counts.tolist())) >= MIN_DISTINCT_IN_RANGE   # many chance hits ...
    assert not _range_flag([str(c) for c in counts])                               # ... but not most of the column
    assert not _range_flag([str(c) for c in counts[:200]] + [f"{x:.6f}" for x in rng.random(50)])
    assert not _range_flag(["0.5012345", "50123.5", "1e5", "a50123", "50123b", "hash 0050123abc"])


def test_a_no_identifier_values_by_range():
    problems = []
    for rel in _scanned_for_ids():
        try:
            for where, values in _value_groups(rel):
                if values is None:
                    problems.append(f"{rel}: not UTF-8 text and not a skipped binary format ({sorted(SKIP_SUFFIXES)})")
                    continue
                why = _range_flag(values)
                if why:
                    problems.append(f"{rel}: {where}: {why}")
        except ValueError as e:                          # object arrays need pickle: not allowed, cannot be checked
            problems.append(f"{rel}: cannot be read without pickle ({e})")
    assert not problems, "values that look like ABIDE participant identifiers:\n" + "\n".join(problems)


def test_a_no_identifier_values_exact(private_ids):
    """Authors only (PCFC_PRIVATE_PARTICIPANTS): no file holds MAX_DISTINCT_IDS or more SUB_IDs of the cohort."""
    problems = []
    for rel in _scanned_for_ids():
        try:
            groups = list(_value_groups(rel))
        except ValueError as e:
            problems.append(f"{rel}: cannot be read without pickle ({e})")
            continue
        for where, values in groups:
            if values is None:
                continue
            f = _count_ids(values, private_ids)
            if len(f) >= MAX_DISTINCT_IDS:
                problems.append(f"{rel}: {where} holds {len(f)} distinct SUB_IDs of the participant table")
    assert not problems, "participant identifiers in the repository:\n" + "\n".join(problems)


# ------------------------------------------------------------------ B
def test_b_no_per_participant_rows_outside_allowed_files(sizes):
    problems = []
    for rel in _scanned():
        if rel in SIZE_EXCEPTIONS:
            continue
        suf = _suffix(rel)
        if suf in TABLE_SUFFIXES:
            head, rows = _read_table(rel)
            if len(rows) in sizes:
                problems.append(f"{rel}: {len(rows)} data rows = {sizes[len(rows)]}")
            if len(head) in sizes:                        # wide layout, one column per participant
                problems.append(f"{rel}: {len(head)} columns = {sizes[len(head)]}")
        elif suf == ".json":
            obj = json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
            for path, kind, items in _json_walk(obj):     # lists, lists of records and objects (one key each)
                if len(items) in sizes:
                    problems.append(f"{rel}: {kind} at {path} has {len(items)} entries = {sizes[len(items)]}")
        elif suf in (".npz", ".npy"):
            for k, (shape, _) in _npz_shapes(rel).items():
                for ax, n in enumerate(shape):
                    if n in sizes:
                        problems.append(f"{rel}: array {k!r} {shape}, axis {ax} has length {n} = {sizes[n]}")
    assert not problems, ("tables / arrays with one entry per participant outside the allowed files (add to "
                          "SIZE_EXCEPTIONS only with what a row really is):\n" + "\n".join(problems))


def test_b_exceptions_still_exist():
    missing = [f for f in SIZE_EXCEPTIONS if f not in FILES]
    missing += [f"{f} ({c})" for f, c in NAME_EXCEPTIONS if f not in FILES]
    assert not missing, f"exceptions for files that no longer exist (remove them): {missing}"


# ------------------------------------------------------------------ C
def _names(rel: str):
    """(name, number of entries) of every column / key of a table, JSON or npz file."""
    suf = _suffix(rel)
    if suf in TABLE_SUFFIXES:
        head, rows = _read_table(rel)
        return [(h.strip(), len(rows)) for h in head]
    if suf == ".json":
        out = []
        obj = json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))
        for _, kind, items in _json_walk(obj):            # a key shared by a list of records: one entry per record
            if kind == "records":
                out += [(k, len(items)) for k in {k for d in items for k in d}]

        def walk(o):                                      # every key with the length of its value
            if isinstance(o, dict):
                for k, v in o.items():
                    out.append((k, len(v) if isinstance(v, (list, dict)) else 1))
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(obj)
        return out
    if suf in (".npz", ".npy"):
        return [(k, shape[0] if shape else 1) for k, (shape, _) in _npz_shapes(rel).items()]
    return []


def test_c_no_participant_or_phenotype_names_outside_allowed_files():
    problems = []
    for rel in _scanned():
        for name, n in _names(rel):
            if (rel, name) in NAME_EXCEPTIONS:
                continue
            if PARTICIPANT_NAME.search(name):
                problems.append(f"{rel}: column / key {name!r} is named like a participant identifier ({n} entries)")
            elif PHENOTYPE_NAME.search(name) and n >= MIN_ROWS_PER_PARTICIPANT:
                problems.append(f"{rel}: column / key {name!r} is named like a phenotype field and has {n} entries")
    assert not problems, "participant / phenotype names outside the allowed files:\n" + "\n".join(problems)


# ------------------------------------------------------------------ D
def test_d_no_top_level_data_folder():
    """The participant-level derived data are not distributed: no repository file under a top-level data/ folder,
    and on disk no file there apart from the git-ignored local working copies in data/private/."""
    assert not [f for f in FILES if f.startswith(WITHDRAWN_DIR)]
    d = ROOT / WITHDRAWN_DIR
    left = [p.relative_to(ROOT).as_posix() for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
    assert not [f for f in left if not f.startswith(WITHDRAWN_DIR + "private/")], left[:10]


def test_d_fig5_points_columns():
    """The Fig. 5 points file has exactly its three columns: no identifier, no phenotype field, no other column."""
    head, rows = _read_table(FIG5_POINTS)
    assert head == FIG5_COLUMNS, head
    assert not [h for h in head if PARTICIPANT_NAME.search(h) or PHENOTYPE_NAME.search(h)]
    assert rows and all(len(r) == len(FIG5_COLUMNS) for r in rows)


def test_d_fig5_points_do_not_follow_the_participant_order():
    """No column of the points file increases with the row order within a score (an index or a sorted ID would);
    no column is integer-valued (an index, an ID or a raw score)."""
    head, rows = _read_table(FIG5_POINTS)
    assert "score" in head
    s = head.index("score")
    problems = []
    for j, h in enumerate(head):
        if j == s:
            continue
        for task in sorted({r[s] for r in rows}):
            v = np.array([float(r[j]) for r in rows if r[s] == task])
            if len(v) > 2 and np.all(np.diff(v) > 0):
                problems.append(f"{FIG5_POINTS}: column {h!r} increases with the row order for {task}")
            if np.all(v == np.round(v)):
                problems.append(f"{FIG5_POINTS}: column {h!r} is integer-valued for {task}")
    assert not problems, "\n".join(problems)


# ------------------------------------------------------------------ F
def _text_files():
    for rel in FILES:
        if _suffix(rel) in SKIP_SUFFIXES or _suffix(rel) in (".npz", ".npy"):
            continue
        text = _text(rel)
        if text is not None:
            yield rel, BASE64.sub(" ", text)


def test_f_no_machine_traces_in_text_files():
    problems = []
    for rel, text in _text_files():
        for i, line in enumerate(text.splitlines(), 1):
            m = ABS_PATH.search(ABS_PATH_ALLOWED.sub(" ", line))
            if m:
                problems.append(f"{rel}:{i}: absolute machine path {line.strip()[:120]!r}")
            for e in EMAIL.findall(line):
                if e.lower() in EMAIL_ALLOWED or rel.startswith(EMAIL_ALLOWED_PREFIXES):
                    continue
                problems.append(f"{rel}:{i}: e-mail address {e!r}")
            m = CJK.search(line)
            if m:
                problems.append(f"{rel}:{i}: CJK character {m.group(0)!r}")
    assert not problems, "traces of the authors' machines:\n" + "\n".join(problems[:200])


def test_base64_payloads_are_removed_before_scanning():
    """The scans above remove embedded images first (BASE64), so that digits inside an image payload are not read as
    identifiers.  Inkscape writes the payload as "base64, <payload>" with spaces and line breaks: the whole payload
    must go, in a constructed example and in every SVG of the repository (no long base64 run is left)."""
    sample = ('<image xlink:href="data:image/png;base64, iVBORw0KGgoAAAANSUhEUgAA\n   AAEAAAABCAYAAAAf 123456/AB+\n'
              '   CDEF== " width="1" />')
    out = BASE64.sub(" ", sample)
    assert "123456" not in out and "iVBOR" not in out and out.endswith('" width="1" />'), out
    svgs = [f for f in FILES if _suffix(f) == ".svg"]
    long_run = re.compile(r"[A-Za-z0-9+/=]{200,}")
    assert svgs, "no SVG file found"
    problems = []
    for rel in svgs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        left = long_run.findall(BASE64.sub(" ", text))
        if left:
            problems.append(f"{rel}: {text.count('base64,')} embedded images, {len(left)} base64 runs left")
    assert not problems, "\n".join(problems)
