"""Rebuild Table S1 and Dataset S1 of the SI from the Neurosynth test table of this repository.

    python si/tables/build_tables.py           # rewrites si/tables/DatasetS1.csv and si/tables/TableS1.csv
    python si/tables/build_tables.py --check   # rebuilds in memory; exit status 1 if a shipped file differs

Source: figures/data/spatial/neurosynth/neurosynth_tests_v2.csv (one row per map and term: Pearson r over the
100 ROIs, P_Moran from 100,000 Moran spectral randomizations, P_FDR = Benjamini-Hochberg adjustment of P_Moran
within the 123 terms of each map (column q_moran), and r and P_Moran with G1 partialled out of both maps).
No statistic is computed here; the script selects, orders, renames and formats.

Dataset S1 (DatasetS1.csv; 492 rows = 4 maps x 123 terms)
    rows      the rows of the four families of 123 standard terms (F1_primary = a_max, F2 = v_max, F3 = a_min,
              F4 = v_min), in the order of the source file; the family F5_supplementary is not part of the dataset;
    columns   target, family, term, term_display: copied; family_label: the constant FAMILY_LABEL;
              n_studies = n_studies_selected; r; P_Moran = p_moran; P_FDR = q_moran;
              r_G1_partialled = r_partial_G1; P_Moran_G1_partialled = p_moran_partial_G1;
              rank_r_desc_in_family: rank of r within the family, largest r = 1;
              attention_term: True for the terms whose name contains "attention" (see ATTENTION_RULE);
    numbers   read with pandas' default CSV parser and written with pandas' default float format, CRLF line
              ends (this reproduces the submitted file byte for byte).

Table S1 (TableS1.csv)
    A   the terms of a_max (family F1_primary) with P_FDR < 0.05, in descending order of r;
    B   the terms of a_min (family F3) with P_FDR < 0.05 and r > 0, in descending order of r; then the separator
        row SEPARATOR_LABEL; then the attention terms of a_min with P_FDR >= 0.05, in descending order of r;
    each part starts with the header row; columns part, row (1, 2, ... within the part, the separator counted),
    Term (display name; DAGGER appended to attention terms), r and "r, G1 partialled" with two decimals,
    P_Moran and P_FDR as in fmt_p_moran and fmt_p_fdr; minus sign U+2212. Bold type of the SI (P_FDR < 0.05)
    is not carried in the CSV.

Elements that are fixed choices of the SI layout rather than consequences of the data are module constants:
FAMILY_LABEL, ATTENTION_RULE, SEPARATOR_LABEL, DAGGER, HEADER, the number formats of fmt_r / fmt_p_moran /
fmt_p_fdr, and the decision to list the non-significant attention terms of a_min (and not of a_max) after the
separator row.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "figures" / "data" / "spatial" / "neurosynth" / "neurosynth_tests_v2.csv"
OUT_DATASET = ROOT / "si" / "tables" / "DatasetS1.csv"
OUT_TABLE = ROOT / "si" / "tables" / "TableS1.csv"

FAMILIES = ["F1_primary", "F2", "F3", "F4"]          # the 123 standard terms of a_max, v_max, a_min, v_min
FAMILY_LABEL = "123 standard terms (one BH family per map)"
ATTENTION_RULE = "attention"                         # a term is an attention term if its name contains this
N_ATTENTION_TERMS = 5                                # attention, selective, spatial, sustained, visual attention
ALPHA = 0.05
MINUS, DAGGER = "−", " †"
SEPARATOR_LABEL = "other attention terms"
HEADER = ["part", "row", "Term", "r", "P_Moran", "P_FDR", "r, G1 partialled"]
DATASET_COLUMNS = {
    "target": "target", "family": "family", "family_label": "family_label", "term": "term",
    "term_display": "term_display", "n_studies_selected": "n_studies", "r": "r", "p_moran": "P_Moran",
    "q_moran": "P_FDR", "r_partial_G1": "r_G1_partialled", "p_moran_partial_G1": "P_Moran_G1_partialled",
    "rank_r_desc_in_family": "rank_r_desc_in_family", "attention_term": "attention_term",
}
EOL = "\r\n"


def load() -> pd.DataFrame:
    ns = pd.read_csv(SOURCE)
    ns = ns[ns.family.isin(FAMILIES)].copy()
    ns["family_label"] = FAMILY_LABEL
    ns["attention_term"] = ns.term.str.contains(ATTENTION_RULE, regex=False)
    ns["rank_r_desc_in_family"] = ns.groupby(["family", "target"]).r.rank(ascending=False,
                                                                          method="first").astype(int)
    sizes = ns.groupby(["family", "target"]).size()
    assert len(sizes) == 4 and (sizes == 123).all(), sizes
    n_att = ns.groupby("target").attention_term.sum()
    assert (n_att == N_ATTENTION_TERMS).all(), n_att
    return ns


def build_dataset(ns: pd.DataFrame) -> bytes:
    out = ns[list(DATASET_COLUMNS)].rename(columns=DATASET_COLUMNS)
    return out.to_csv(index=False, lineterminator=EOL).encode("utf-8")


def fmt_r(x: float) -> str:
    return f"{x:.2f}".replace("-", MINUS)


def fmt_p_moran(x: float) -> str:
    """P_Moran: below 0.0001 as "<0.0001" (100,000 randomizations); two decimals from 0.1, three from 0.01,
    two significant digits below 0.01."""
    if x < 0.0001:
        return "<0.0001"
    if x >= 0.1:
        return f"{x:.2f}"
    if x >= 0.01:
        return f"{x:.3f}"
    return f"{x:.2g}"


def fmt_p_fdr(x: float) -> str:
    """P_FDR: four decimals below 0.001, three below 0.1, two otherwise."""
    if x < 0.001:
        return f"{x:.4f}"
    return f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def table_row(part: str, i: int, s: pd.Series) -> list[str]:
    term = s.term_display + (DAGGER if s.attention_term else "")
    return [part, str(i), term, fmt_r(s.r), fmt_p_moran(s.p_moran), fmt_p_fdr(s.q_moran), fmt_r(s.r_partial_G1)]


def build_table(ns: pd.DataFrame) -> bytes:
    amax = ns[ns.family == "F1_primary"].sort_values("r", ascending=False, kind="stable")
    amin = ns[ns.family == "F3"].sort_values("r", ascending=False, kind="stable")
    assert set(amax.target) == {"a_max"} and set(amin.target) == {"a_min"}
    part_a = amax[amax.q_moran < ALPHA]
    part_b = amin[(amin.q_moran < ALPHA) & (amin.r > 0)]
    part_b_other = amin[amin.attention_term & (amin.q_moran >= ALPHA)]

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=EOL)
    w.writerow(HEADER)
    for i, (_, s) in enumerate(part_a.iterrows(), 1):
        w.writerow(table_row("A", i, s))
    w.writerow(HEADER)
    i = 0
    for i, (_, s) in enumerate(part_b.iterrows(), 1):
        w.writerow(table_row("B", i, s))
    i += 1
    w.writerow(["B", str(i), SEPARATOR_LABEL, "", "", "", ""])
    for j, (_, s) in enumerate(part_b_other.iterrows(), i + 1):
        w.writerow(table_row("B", j, s))
    return buf.getvalue().encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the shipped files; write nothing")
    args = ap.parse_args()
    ns = load()
    built = {OUT_DATASET: build_dataset(ns), OUT_TABLE: build_table(ns)}
    status = 0
    for path, data in built.items():
        rel = path.relative_to(ROOT).as_posix()
        if args.check:
            same = path.exists() and path.read_bytes() == data
            print(("OK      " if same else "DIFFERS ") + rel)
            status |= 0 if same else 1
        else:
            path.write_bytes(data)
            print("wrote " + rel)
    return status


if __name__ == "__main__":
    sys.exit(main())
