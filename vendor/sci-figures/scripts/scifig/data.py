#!/usr/bin/env python3
"""Reading tables and checking columns, with errors that say what to fix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_table(path, sheet=None) -> pd.DataFrame:
    """CSV / TSV / TXT / XLSX / Parquet / JSON / a 2-D .npy -> DataFrame."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"data file not found: {p}")
    ext = p.suffix.lower()
    if ext in (".csv", ".txt"):
        with open(p, encoding="utf-8-sig") as fh:
            head = fh.readline()
        # the delimiter is whichever candidate the header uses most (a one-column
        # file has none, and then pandas' sniffer would split on a letter)
        sep = max((",", "\t", ";", "|"), key=head.count)
        return pd.read_csv(p, sep=sep if head.count(sep) else ",", encoding="utf-8-sig")
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t", encoding="utf-8-sig")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet if sheet is not None else 0)
    if ext == ".parquet":
        return pd.read_parquet(p)
    if ext == ".json":
        return pd.read_json(p)
    if ext == ".npy":
        a = np.load(p)
        if a.ndim == 1:
            return pd.DataFrame({"value": a})
        return pd.DataFrame(a, columns=[f"V{k + 1}" for k in range(a.shape[1])])
    raise SystemExit(f"unsupported table type {ext!r}: use csv, tsv, xlsx, parquet, json or npy")


def need(df: pd.DataFrame, *cols) -> None:
    missing = [c for c in cols if c is not None and c not in df.columns]
    if missing:
        raise SystemExit(f"column(s) {missing} not in the table; it has {list(df.columns)}")


def as_list(v) -> list[str] | None:
    """'a,b,c' or ['a', 'b'] -> ['a', 'b', 'c']; None stays None."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        out = []
        for item in v:
            out += [s.strip() for s in str(item).split(",") if s.strip()]
        return out
    return [s.strip() for s in str(v).split(",") if s.strip()]


def levels(series: pd.Series, order=None) -> list[str]:
    """Category order: the given one, the categorical dtype's, or first appearance."""
    s = series.dropna()
    present = list(pd.unique(s.astype(str)))
    if order:
        order = [str(o) for o in order]
        unknown = [o for o in order if o not in present]
        if unknown:
            raise SystemExit(f"level(s) {unknown} not in column {series.name!r}; it has {present}")
        return order
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [str(c) for c in series.cat.categories if str(c) in present]
    return present


def numeric_columns(df: pd.DataFrame, columns=None, exclude=()) -> list[str]:
    if columns:
        need(df, *columns)
        return list(columns)
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def matrix_from(df: pd.DataFrame, rows: str | None = None, cols: str | None = None,
                value: str | None = None, columns=None) -> pd.DataFrame:
    """A labelled matrix from either layout:

    * long: `rows`, `cols`, `value` name three columns -> pivot;
    * wide: the first non-numeric column (or `rows`) holds the row labels, the
      numeric columns (or `columns`) are the matrix columns."""
    if rows and cols and value:
        need(df, rows, cols, value)
        m = df.pivot_table(index=rows, columns=cols, values=value, aggfunc="mean", sort=False)
        m.index = m.index.astype(str)
        m.columns = m.columns.astype(str)
        return m
    label_col = rows
    if label_col is None:
        non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        label_col = non_num[0] if non_num else None
    num = numeric_columns(df, columns, exclude=(label_col,) if label_col else ())
    m = df[num].copy()
    m.index = df[label_col].astype(str) if label_col else [str(i + 1) for i in range(len(df))]
    m.index.name = None
    return m.astype(float)
