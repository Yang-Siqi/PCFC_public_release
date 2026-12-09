#!/usr/bin/env python3
r"""Atlas tables, weight matrices, parcel values and edge selection.

One atlas identity feeds every renderer: ``nodes.csv`` with the columns
``id, label, network, hemisphere, R, A, S`` (id = 1-based parcel id = matrix
index + 1; R/A/S = MNI centroid in mm).  The bundled default is Schaefer-100
7-network order (ids 1-50 LH, 51-100 RH).  A custom atlas is a folder or a
``nodes.csv`` with the same columns, optionally with ``network_colors.json`` and
``network_labels.json`` beside it.  Any further categorical column of the node
table (a ``role``, a module, a lobe), or of an extra table keyed by id, can be
read per parcel with ``node_column`` - the chord ring takes its sectors from it.

Weights may arrive as an N x N matrix (.npy / .npz / .csv / .tsv / .txt / .mat),
as a long edge table (``source, target, value`` with optional ``map``), or as the
SNM representative vector (N field terms followed by the N(N-1)/2 upper-triangle
couplings, ``np.triu_indices(N, 1)`` order) - the format the manuscript's
``*_mean_outer_fold_final_vector.npy`` files use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parents[2] / "assets"
DEFAULT_ATLAS = "schaefer100_7net"

_ID_COLS = ("id", "parcel_id", "roi_id", "roi", "ROI Label", "label_id", "index")
_SRC_COLS = ("source", "source_id", "i", "from", "roi1", "node1", "a")
_DST_COLS = ("target", "target_id", "j", "to", "roi2", "node2", "b")
_VAL_COLS = ("value", "weight", "w", "J", "j_value", "coupling", "r", "effect")


@dataclass
class Atlas:
    nodes: pd.DataFrame
    name: str = DEFAULT_ATLAS
    network_order: list = field(default_factory=list)
    colors: dict = field(default_factory=dict)
    short: dict = field(default_factory=dict)
    abbrev: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def xyz(self) -> np.ndarray:
        return self.nodes[["R", "A", "S"]].to_numpy(float)

    @property
    def networks(self) -> np.ndarray:
        return self.nodes["network"].to_numpy(str)

    @property
    def hemispheres(self) -> np.ndarray:
        return self.nodes["hemisphere"].to_numpy(str)

    def color_of(self, network: str):
        return self.colors.get(network, "#8E9296")

    def label_of(self, network: str, kind: str = "abbrev") -> str:
        table = self.abbrev if kind == "abbrev" else self.short
        return table.get(network, network)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_atlas(spec: str | Path | None = None) -> Atlas:
    """Bundled atlas name, a folder holding nodes.csv, or a nodes.csv path."""
    spec = spec or DEFAULT_ATLAS
    p = Path(spec)
    if not p.exists():
        p = ASSETS / "atlas" / str(spec)
    folder = p if p.is_dir() else p.parent
    nodes_path = p / "nodes.csv" if p.is_dir() else p
    if not nodes_path.is_file():
        raise FileNotFoundError(f"atlas not found: {spec} (no {nodes_path})")
    nodes = pd.read_csv(nodes_path)
    # tolerate the older skills' column names
    ren = {"parcel_id": "id", "roi_id": "id", "ROI Label": "id", "ROI Name": "label",
           "hemi": "hemisphere", "x": "R", "y": "A", "z": "S"}
    nodes = nodes.rename(columns={k: v for k, v in ren.items() if k in nodes.columns})
    for col in ("id", "label", "network", "hemisphere"):
        if col not in nodes.columns:
            if col == "hemisphere" and "label" in nodes.columns:
                nodes["hemisphere"] = nodes["label"].str.extract(r"_(LH|RH)_")[0]
            elif col == "network" and "label" in nodes.columns:
                nodes["network"] = nodes["label"].str.split("_").str[2]
            else:
                raise ValueError(f"atlas {nodes_path} lacks column {col!r}")
    nodes = nodes.sort_values("id").reset_index(drop=True)
    ids = nodes["id"].to_numpy(int)
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError("atlas ids must be 1..N without gaps (matrix index + 1)")
    colors = _read_json(folder / "network_colors.json") or {}
    labels = _read_json(folder / "network_labels.json") or {}
    order = labels.get("order") or list(dict.fromkeys(nodes["network"]))
    if not colors:
        # a neutral fallback palette when the atlas ships no LUT
        base = ["#781286", "#4682B4", "#00760E", "#C43AFA", "#DCF8A4", "#E69422",
                "#CD3E4E", "#6B6F73", "#8C6D31", "#3B7A8C"]
        colors = {net: base[k % len(base)] for k, net in enumerate(order)}
    return Atlas(nodes=nodes, name=folder.name if p.is_dir() else nodes_path.stem,
                 network_order=list(order), colors=colors,
                 short=labels.get("short", {}), abbrev=labels.get("abbrev", {}))


# ---------------------------------------------------------------- matrices
def vector_to_matrix(v: np.ndarray, n: int | None = None) -> np.ndarray:
    """SNM vector (n + n(n-1)/2) or a bare upper triangle (n(n-1)/2) -> N x N."""
    v = np.asarray(v, float).reshape(-1)
    L = v.size
    if n is None:
        # solve n(n-1)/2 = L  or  n + n(n-1)/2 = L
        for cand in range(2, 5000):
            tri = cand * (cand - 1) // 2
            if tri == L or tri + cand == L:
                n = cand
                break
        else:
            raise ValueError(f"cannot infer N from a vector of length {L}")
    tri = n * (n - 1) // 2
    if L == tri + n:
        v = v[n:]
    elif L != tri:
        raise ValueError(f"vector length {L} matches neither N(N-1)/2 nor N+N(N-1)/2 for N={n}")
    m = np.zeros((n, n), float)
    m[np.triu_indices(n, 1)] = v
    return m + m.T


def _find_col(df: pd.DataFrame, names) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for nm in names:
        if nm.lower() in lower:
            return lower[nm.lower()]
    return None


def edges_to_matrix(df: pd.DataFrame, n: int, map_name: str | None = None) -> np.ndarray:
    src = _find_col(df, _SRC_COLS)
    dst = _find_col(df, _DST_COLS)
    val = _find_col(df, _VAL_COLS)
    if not (src and dst and val):
        raise ValueError(f"edge table needs source/target/value columns; got {list(df.columns)}")
    mcol = _find_col(df, ("map",))
    if mcol is not None:
        maps = list(dict.fromkeys(df[mcol]))
        if map_name is None:
            if len(maps) > 1:
                raise ValueError(f"edge table holds several maps {maps}; pass --map")
            map_name = maps[0]
        df = df[df[mcol] == map_name]
        if df.empty:
            raise ValueError(f"map {map_name!r} not in edge table; have {maps}")
    i = df[src].to_numpy(int) - 1
    j = df[dst].to_numpy(int) - 1
    w = df[val].to_numpy(float)
    if (i < 0).any() or (j < 0).any() or (i >= n).any() or (j >= n).any():
        raise ValueError(f"edge ids must be 1..{n}")
    if (i == j).any():
        raise ValueError("self-edges are not allowed")
    m = np.zeros((n, n), float)
    m[i, j] = w
    m[j, i] = w
    return m


def load_matrix(path: str | Path, n: int | None = None, key: str | None = None,
                map_name: str | None = None) -> tuple[np.ndarray, dict]:
    """Any supported weight file -> symmetric N x N matrix (zero diagonal)."""
    path = Path(path)
    meta = {"source": str(path)}
    suf = path.suffix.lower()
    if suf == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif suf == ".npz":
        z = np.load(path, allow_pickle=False)
        k = key or (list(z.keys())[0])
        arr = z[k]
        meta["key"] = k
    elif suf == ".mat":
        import scipy.io as sio
        d = sio.loadmat(path)
        if key is None:
            cands = [k for k, v in d.items() if not k.startswith("__")
                     and isinstance(v, np.ndarray) and v.ndim == 2 and v.size > 1]
            if not cands:
                raise ValueError(f"{path}: no 2-D numeric array found; pass --key")
            key = cands[0]
        arr = d[key]
        meta["key"] = key
    elif suf in (".csv", ".tsv", ".txt"):
        sep = "\t" if suf == ".tsv" else None
        df = pd.read_csv(path, sep=sep, engine="python")
        if _find_col(df, _SRC_COLS) and _find_col(df, _DST_COLS) and _find_col(df, _VAL_COLS):
            if n is None:
                raise ValueError("an edge table needs the atlas size (pass n)")
            meta["kind"] = "edge_table"
            return edges_to_matrix(df, n, map_name), meta
        # square numeric table, with or without header / index column
        df2 = pd.read_csv(path, sep=sep, engine="python", header=None)
        num = df2.apply(pd.to_numeric, errors="coerce")
        if num.iloc[0].isna().all():
            num = num.iloc[1:]
        if num.iloc[:, 0].isna().all():
            num = num.iloc[:, 1:]
        arr = num.to_numpy(float)
    else:
        raise ValueError(f"unsupported weight file type: {path.suffix}")
    arr = np.asarray(arr, float)
    if arr.ndim == 1 or 1 in arr.shape:
        meta["kind"] = "vector"
        m = vector_to_matrix(arr.reshape(-1), n)
    elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        meta["kind"] = "matrix"
        m = arr.copy()
        if not np.allclose(m, m.T, equal_nan=True):
            meta["symmetrised"] = True
            m = np.where(np.isnan(m), 0.0, m)
            m = np.triu(m, 1)
            m = m + m.T
    else:
        raise ValueError(f"{path}: expected a square matrix or a vector, got {arr.shape}")
    m = np.where(np.isnan(m), 0.0, m)
    np.fill_diagonal(m, 0.0)
    if n is not None and m.shape[0] != n:
        raise ValueError(f"{path}: matrix is {m.shape[0]} x {m.shape[0]}, atlas has {n} parcels")
    return m, meta


# ---------------------------------------------------------------- parcel values
def load_values(path: str | Path, n: int, column: str | None = None,
                map_name: str | None = None) -> tuple[np.ndarray, dict]:
    """One value per parcel (atlas order); NaN where a parcel has no value."""
    path = Path(path)
    meta = {"source": str(path)}
    suf = path.suffix.lower()
    if suf in (".npy", ".npz", ".txt"):
        arr = (np.load(path)[column or "arr_0"] if suf == ".npz"
               else np.load(path) if suf == ".npy" else np.loadtxt(path))
        arr = np.asarray(arr, float).reshape(-1)
        if arr.size != n:
            raise ValueError(f"{path}: {arr.size} values for {n} parcels")
        return arr, meta
    df = pd.read_csv(path, sep="\t" if suf == ".tsv" else ",")
    mcol = _find_col(df, ("map",))
    if mcol is not None and map_name is not None:
        df = df[df[mcol] == map_name]
    idc = _find_col(df, _ID_COLS)
    if column is None:
        numeric = [c for c in df.columns if c not in (idc, mcol, "label")
                   and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            raise ValueError(f"{path}: no numeric value column")
        column = "value" if "value" in numeric else numeric[0]
    if column not in df.columns:
        raise ValueError(f"{path}: column {column!r} not found; have {list(df.columns)}")
    meta["column"] = column
    out = np.full(n, np.nan)
    if idc is None:
        if len(df) != n:
            raise ValueError(f"{path}: {len(df)} rows for {n} parcels and no id column")
        out[:] = df[column].to_numpy(float)
    else:
        ids = df[idc].to_numpy(int)
        if (ids < 1).any() or (ids > n).any():
            raise ValueError(f"{path}: ids must be 1..{n}")
        out[ids - 1] = df[column].to_numpy(float)
    return out, meta


def value_columns(path: str | Path) -> list[str]:
    """Numeric columns of a parcel-values CSV (for multi-map rows)."""
    df = pd.read_csv(path)
    idc = _find_col(df, _ID_COLS)
    return [c for c in df.columns if c != idc and c != "label"
            and pd.api.types.is_numeric_dtype(df[c])]


# ---------------------------------------------------------------- node categories
def _level(v) -> str | None:
    """A cell of a categorical column as text; None for an empty one."""
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        v = int(v)                              # a module numbered 1, 2, 3 read as 1.0, 2.0, 3.0
    s = str(v).strip()
    return s or None


def node_column(atlas: Atlas, column: str, table: str | Path | None = None) -> tuple[np.ndarray, dict]:
    """One categorical level per parcel (atlas order) - the sectors of a chord ring.

    The column is looked up in the atlas node table, or in an extra `table`
    (CSV / TSV) that has it beside an id column (or the parcel `label`s; with
    neither, N rows in atlas order).  A parcel the table does not list, or
    lists with an empty cell, gets None.  Returns (levels, {'column','source'}).
    """
    if table is None:
        if column not in atlas.nodes.columns:
            raise ValueError(f"the node table of atlas {atlas.name} has no column {column!r} "
                             f"(it has {list(atlas.nodes.columns)}); pass a table that does")
        return np.array([_level(v) for v in atlas.nodes[column]], dtype=object), \
            {"column": column, "source": f"node table of atlas {atlas.name}"}
    path = Path(table)
    df = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    if column not in df.columns:
        raise ValueError(f"{path}: column {column!r} not found; have {list(df.columns)}")
    out = np.full(atlas.n, None, dtype=object)
    idc = _find_col(df, _ID_COLS)
    if idc is not None:
        ids = pd.to_numeric(df[idc], errors="coerce")
        if ids.isna().any() or (ids < 1).any() or (ids > atlas.n).any() or (ids % 1 != 0).any():
            raise ValueError(f"{path}: ids must be whole numbers 1..{atlas.n}")
        rows = ids.to_numpy(int) - 1
    elif "label" in df.columns:
        where = {l: k for k, l in enumerate(atlas.nodes["label"])}
        unknown = [l for l in df["label"] if l not in where]
        if unknown:
            raise ValueError(f"{path}: labels not in atlas {atlas.name}: {unknown[:5]}")
        rows = np.array([where[l] for l in df["label"]], int)
    elif len(df) == atlas.n:
        rows = np.arange(atlas.n)
    else:
        raise ValueError(f"{path}: {len(df)} rows for {atlas.n} parcels and neither an id nor a label column")
    if len(set(rows.tolist())) != len(rows):
        raise ValueError(f"{path}: a parcel is listed twice")
    out[rows] = [_level(v) for v in df[column]]
    return out, {"column": column, "source": str(path)}


# ---------------------------------------------------------------- selection
def select_edges(matrix: np.ndarray, top_k: int | None = None,
                 top_frac: float | None = None, threshold: float | None = None,
                 sign: str = "both") -> dict:
    """Choose the edges a picture will show.

    Exactly one of top_k / top_frac / threshold; none = every nonzero edge.
    Returns {'ij': (k,2) 0-based pairs, 'weight': (k,), 'idx': indices into the
    upper triangle, 'strength': per-node sum |w| over the shown edges,
    'rule': text of the rule, 'n_available': nonzero edges in the matrix}.
    """
    n = matrix.shape[0]
    iu = np.triu_indices(n, 1)
    w = matrix[iu]
    if sign == "positive":
        w = np.where(w > 0, w, 0.0)
    elif sign == "negative":
        w = np.where(w < 0, w, 0.0)
    mag = np.abs(w)
    n_avail = int(np.count_nonzero(mag))
    if top_k is not None:
        k = int(min(top_k, n_avail))
        idx = np.argsort(-mag, kind="stable")[:k]
        rule = f"top {top_k} |w|"
    elif top_frac is not None:
        k = int(min(int(np.ceil(top_frac * mag.size)), n_avail))
        idx = np.argsort(-mag, kind="stable")[:k]
        rule = f"top {top_frac * 100:g}% |w| of all {mag.size} pairs"
    elif threshold is not None:
        idx = np.flatnonzero(mag >= threshold)
        idx = idx[np.argsort(-mag[idx], kind="stable")]
        rule = f"|w| >= {threshold:g}"
    else:
        idx = np.flatnonzero(mag)
        idx = idx[np.argsort(-mag[idx], kind="stable")]
        rule = "all nonzero"
    ij = np.column_stack([iu[0][idx], iu[1][idx]])
    weight = w[idx]
    strength = np.zeros(n)
    np.add.at(strength, ij[:, 0], np.abs(weight))
    np.add.at(strength, ij[:, 1], np.abs(weight))
    return {"ij": ij, "weight": weight, "idx": idx, "strength": strength,
            "rule": rule, "n_available": n_avail, "k": int(len(idx))}


# ---------------------------------------------------------------- ordering
def order_indices(atlas: Atlas, scheme: str = "hemi-network") -> tuple[np.ndarray, list[dict]]:
    """Row order for matrices / rings and the resulting blocks.

    schemes: 'atlas' (file order), 'hemi-network' (LH networks then RH networks,
    networks in atlas order), 'network' (network, LH then RH inside each).
    Returns (perm, blocks) where blocks = [{'network','hemisphere','start','stop'}].
    """
    nodes = atlas.nodes
    nets = atlas.network_order
    hemis = list(dict.fromkeys(nodes["hemisphere"]))
    keys = []
    for idx, row in nodes.iterrows():
        ni = nets.index(row["network"]) if row["network"] in nets else len(nets)
        hi = hemis.index(row["hemisphere"])
        if scheme == "atlas":
            keys.append((idx,))
        elif scheme == "network":
            keys.append((ni, hi, idx))
        else:
            keys.append((hi, ni, idx))
    perm = np.array(sorted(range(len(keys)), key=lambda k: keys[k]))
    blocks = []
    start = 0
    for k in range(1, len(perm) + 1):
        if k == len(perm) or (nodes.loc[perm[k], "network"], nodes.loc[perm[k], "hemisphere"]) != \
                (nodes.loc[perm[start], "network"], nodes.loc[perm[start], "hemisphere"]):
            blocks.append({"network": nodes.loc[perm[start], "network"],
                           "hemisphere": nodes.loc[perm[start], "hemisphere"],
                           "start": start, "stop": k})
            start = k
    return perm, blocks


def aggregate(matrix: np.ndarray, atlas: Atlas, by: str = "network",
              stat: str = "mean") -> tuple[np.ndarray, list[str], list[str]]:
    """Parcel matrix -> block matrix.  `by`: 'network' or 'hemi-network'.
    `stat`: mean (over all pairs in the block), sum, count (nonzero), mean_nonzero.
    Returns (M, labels, networks_of_labels)."""
    nodes = atlas.nodes
    if by == "network":
        groups = [(net, None) for net in atlas.network_order]
    else:
        hemis = list(dict.fromkeys(nodes["hemisphere"]))
        groups = [(net, h) for h in hemis for net in atlas.network_order]
    members = []
    labels = []
    nets = []
    for net, h in groups:
        m = (nodes["network"] == net).to_numpy()
        if h is not None:
            m &= (nodes["hemisphere"] == h).to_numpy()
        if not m.any():
            continue
        members.append(np.flatnonzero(m))
        labels.append(atlas.label_of(net) if h is None else f"{h} {atlas.label_of(net)}")
        nets.append(net)
    G = len(members)
    M = np.zeros((G, G))
    for a in range(G):
        for b in range(G):
            block = matrix[np.ix_(members[a], members[b])]
            if a == b:
                iu = np.triu_indices(len(members[a]), 1)
                vals = block[iu]
            else:
                vals = block.reshape(-1)
            if stat == "sum":
                M[a, b] = vals.sum()
            elif stat == "count":
                M[a, b] = np.count_nonzero(vals)
            elif stat == "mean_nonzero":
                nz = vals[vals != 0]
                M[a, b] = nz.mean() if nz.size else 0.0
            else:
                M[a, b] = vals.mean() if vals.size else 0.0
    return M, labels, nets
