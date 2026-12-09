"""Figure 3, v16b draft (2026-11-14): v16 with four changes approved by the user.

v16b changes to v16 (copied from figure3_v16.py, which is unchanged):
  1  panel D lines (chords and glass brains) coloured by the direction of the FC difference, red = FC higher in ASD,
     blue = FC lower (the panel C / v11 bar colours, S.SIGN_POS / S.SIGN_NEG); width still ~ |C_ij|; D key updated;
  2  panel D assembly marking without red / blue: pale panel-A box tints as a half-disc behind each half and as the
     outer band (dark grey outline); dark grey A / B labels just outside the band at the middle of each half (7 pt);
     the red / blue corner letters are gone;
  3  panel B 'raises q' colour olive #8C7A1E (CIELAB dE > 20 against all Yeo-7 colours and the house red / blue;
     amber #C27C0E was dE 11.6 from FPN); purple #5B4FA8 kept (dE 29.3 from VIS, 57.7 from VAN); olive / purple
     appear in panel B only;
  4  legend: the uniform-offset sentence is dropped (offset rows relabelled not_in_legend_v16b in the data table).

v16 docstring follows: the user's mock-up layout.

v16 (copied from figure3_v13.py, which is unchanged); raw adjusted DeltaFC everywhere (no offset removal):
  A  unchanged (v11 cartoons + the formula q = Q_A + Q_B - 2 K_AB at the right end of the key row).
  B  (middle row, left) schematic of section 1, one column per pattern: a 2 x 2 Hinton tile (rows / columns A, B;
     diagonal Delta Q_A, Delta Q_B; each off-diagonal cell -Delta K_AB; square area ~ |value| on one scale for both
     patterns; amber #C27C0E raises q, purple #5B4FA8 lowers q; Delta q under the tile) and an abstract two-assembly
     cartoon (chords inside the circles ~ Delta Q_A, Delta Q_B, links across ~ -2 Delta K_AB; line width ~ |value|;
     no numbers); one key row.
  C  (middle row, right) the v11 panel-B bars (within / between x FC higher / lower, net Delta q; whiskers = range over
     the 15 models; red = FC higher in ASD, blue = FC lower), v_max above v_min, v11 two-line titles.
  D  (bottom row) per pattern: chord diagram organised by assembly (left half A, right half B; L then R hemisphere,
     Yeo-7 networks in canonical order; equal angle per parcel within a half; inner ring Yeo-7 colours, outer band
     assembly colour) with the top-40 connections by |C_ij| (width ~ |C_ij|, amber / purple), and the v11 dorsal
     glass brains (between / within) recoloured amber / purple; caption with the top-40 share.
  Uniform-offset numbers for the legend: tables/fig3_v16/offset_term_summary.csv (scripts/p3_figure3_v16_step0.py).

Earlier docstrings follow.v13 changes to v12 (copied from figure3_v12.py, which is unchanged; v12 was rejected because its connector band was too
subtle):
  A  back to the v11 cartoon layout (four boxes, callouts, key; row gap 1.6 mm); no connector / loop marks and no
     raises / lowers key; the formula q = Q_A + Q_B - 2 K_AB once at the right end of the key row.
  B  one waterfall per pattern on one shared value axis: 0 -> Delta Q_A -> Delta Q_B -> -2 Delta K_AB -> net Delta q
     (outlined bar from 0); each term drawn as two consecutive sub-steps (FC higher in ASD, hatched light tint; then FC
     lower, solid); term colours by identity: Delta Q_A house red (assembly A), Delta Q_B house blue (assembly B),
     -2 Delta K_AB dark grey; thin dashed connectors between step ends; whiskers on each term's end and on the net =
     range over the 15 models of the per-model running sum; value labels on the three term totals and the net only.
     Values: tables/fig3_v12/assembly_terms_{summary,by_model}.csv (scripts/p3_figure3_v12_assembly_terms.py),
     checked against the v11 panel B cells.
  C  unchanged.

v12 docstring follows (its panel A / B notes are superseded by the above).
v12 changes to v11 (copied from figure3_v11.py, which is unchanged):
  A  the four assembly cartoons, callouts and key are the v10/v11 ones, but the rows are pulled apart (ROW_GAP_A) and the
     gap between the assembly-A and assembly-B boxes of each column carries the assembly terms of the PCFC difference,
     q = Q_A + Q_B - 2 K_AB: a vertical connector between the two boxes (width ~ |-2 Delta K_AB|) and a self-loop on
     each box (line width ~ |Delta Q_A|, |Delta Q_B|); one scale for both columns; red = raises q, blue = lowers q;
     value labels only; the formula once at the right end of the key row.  Values: tables/fig3_v12/
     assembly_terms_summary.csv (scripts/p3_figure3_v12_assembly_terms.py), checked against the v11 panel B cells.
  B  seven bars per pattern, matching the formula: Delta Q_A, Delta Q_B, -2 Delta K_AB (each FC higher / lower in ASD)
     and the net Delta q; whiskers, range over the 15 models; one-line titles.
  C  unchanged.

v11 docstring follows.
Redesign of the v10 Figure 3 (second page of figure2_split.py) after the author's figure plan of 2026-11-12, with the
author's decision of the same day to keep panel A as it is.  Two columns below panel A, v_max left and v_min right:
  A  regional assemblies: the four v10 assembly cartoons (v_max / v_min x assembly A / B; glass-brain views with the six
     strongest regions of each assembly in Yeo-7 colours, network-coloured labels, pink / blue assembly backgrounds) and
     the v10 key row (Assembly A / B, Yeo-7).  Drawn by the v10 code (cartoon.py through figure2_split's F2 / FC,
     read-only), unchanged; the drawn callouts are checked against the v10 tables tables/fig2/cartoon_*.csv;
  B  coordination decomposition (replaces the 2 x 2 tables): bars of the raw contributions to Delta q = sum_{i<j} C_ij
     (no sign flip for v_min) from connections within / between assemblies with FC higher / lower in ASD, and the net
     Delta q (outlined bar); whiskers, range over the 15 models.  DECOMP_RULE = "per_fit" (each model's own assemblies,
     averaged; the v10 table values) or "average" (the average assemblies of A, fold-mean C of the edge table);
  C  connection-level contributions: the 40 connections with the largest |C_ij| per pattern (glass brains, between /
     within assemblies; thinner lines, thinner node outlines, no idle parcels), the counts in the titles, and the sums by
     hemisphere pair and for the three largest network blocks (raw sign, bars as v10).
Inputs are aggregate tables only; no participant-level file is opened.  Every drawn or printed number is read from a
table of the release folder and, where possible, re-derived from the edge-level tables (asserted).  Modifies nothing on
disk except its own outputs and the render cache.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pcfc.plotting import figure2_split as FS  # noqa: E402  (v10 split module; its F2 = the v9 module)
from pcfc.plotting.common import S, glass as G, set_render_cache, PKG_ROOT  # noqa: E402
from pcfc.plotting import pnas_style as P  # noqa: E402
from pcfc.plotting import cartoon as FC  # noqa: E402
from pcfc.plotting.cartoon import RG  # noqa: E402

F2 = FS.F2
VERSION = "v16b draft (2026-11-14, v16 + D coloured by FC direction, pale assembly tints in D, olive raises-q in B)"
REL_ROOT = PKG_ROOT                         # the repository root
W_PAGE = P.PAGE_W_MM                        # 178 mm
H_LIMIT = 200.0                             # page height asked for this figure (PNAS maximum 225 mm)
PT_TICK, PT_LAB, PT_TITLE, PT_MIN = P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_MIN
LW_DATA = P.LW_DATA_MIN
POS, NEG = S.SIGN_POS, S.SIGN_NEG
DIRS = ("max", "min")
POOLED = "pooled_1392"                      # identifier of the pooled source in the s5 tables (a name, not a count)
DECOMP_RULE = "per_fit"                     # "per_fit" | "average"
NODE_OUTLINE = "yeo7"                       # "yeo7" (v10 style, thinner) | "ink"

# ---- columns of B and C (the v_min column starts 1 mm right of the v_min cartoon column)
X_COL = {"max": 5.0, "min": 92.5}
CW = 84.0

# ---- A (v10 geometry: key row 2 mm below the letter top, cartoons B_CART_DY below the key)
A_KEY_DY = 2.0

ROW_GAP_A = 1.6                             # v11 / cartoon.make_blocks default (v12: 8.4)
TERMS = ("dQ_A", "dQ_B", "m2dK_AB")
TERM_TEX = {"dQ_A": r"$\Delta Q_{\mathrm{A}}$", "dQ_B": r"$\Delta Q_{\mathrm{B}}$",
            "m2dK_AB": r"$-2\Delta K_{\mathrm{AB}}$"}
FORMULA = r"$q = Q_{\mathrm{A}} + Q_{\mathrm{B}} - 2K_{\mathrm{AB}}$"

# ---- B
TITLE_B = {"max": "higher PCFC in autism, mostly between assemblies",
           "min": "lower PCFC in autism, mostly within assemblies"}
CLAIM_B = {"max": (1.0, ("between", "lower")), "min": (-1.0, ("within", "lower"))}   # checked against the data
B_AX_DY, B_AX_H, B_AX_X = 5.3, 26.0, 10.5
B_SLOT = {"dQ_A": 0.0, "dQ_B": 2.0, "m2dK_AB": 4.0, "net": 6.0}     # waterfall slot centres
B_SUB_DX, B_SUB_W = 0.36, 0.62              # sub-steps (FC higher, FC lower) at centre -/+ B_SUB_DX
B_NET_W = 0.9
B_XLIM = (-0.8, 6.8)
TERM_COLOUR = {"dQ_A": S.SIGN_POS, "dQ_B": S.SIGN_NEG, "m2dK_AB": "#5A5A5A"}
LIGHT_MIX = 0.55                            # FC-higher sub-step: term colour mixed this far toward white, hatched
HATCH = "//////"
TERM_SUB = {"dQ_A": "within A", "dQ_B": "within B", "m2dK_AB": "between", "net": "net"}

# ---- v16 layout (mm)
HDR_DY = 3.3
PANEL_GAP = 1.6
OLIVE, PURPLE = "#8C7A1E", "#5B4FA8"        # panel B only: raises q / lowers q (CIELAB dE > 20 vs Yeo-7, house)
CH_BAND_EDGE, CH_AB_COL, CH_AB_PT = "#5A5A5A", "#404040", PT_MIN + 1.0
SET_COL = {"A": S.SIGN_POS, "B": S.SIGN_NEG}  # assembly colours (panel A)
B16_W, B16_H = 80.0, 60.0
B16_X = {"max": 21.0, "min": 60.0}          # column centres of panel B
B16_TILE_DY, B16_CELL, B16_FILL, B16_GRID = 7.0, 9.5, 0.92, "#CFCFCF"
B16_CART_CY, B16_CART_DX, B16_CART_R = 42.5, 9.0, 7.0
B16_DOTS = {"A": [(-3.4, 0.0), (2.2, -3.0), (2.4, 3.0)], "B": [(3.4, 0.0), (-2.2, -3.0), (-2.4, 3.0)]}
B16_LINKS = [(1, 1), (2, 2), (1, 2)]
B16_LW_MAX, B16_LW_MIN, B16_DOT_S = 3.4, 0.3, 9.0
B16_KEY_DY = 55.5
C16_LETTER_X, C16_X0, C16_AX_X, C16_AX_DY, C16_AX_H, C16_ROW = 81.0, 84.5, 10.5, 8.4, 19.0, 30.0
C16_POS = {("within", "higher"): 0.0, ("within", "lower"): 1.0, ("between", "higher"): 2.5,
           ("between", "lower"): 3.5, "net": 5.0}
TITLE_C16 = {"max": ("higher PCFC in autism,", "mostly from lower between-assembly FC"),
             "min": ("lower PCFC in autism,", "mostly from lower within-assembly FC")}
D16_X = {"max": 1.5, "min": 90.0}
D16_GAP, D16_BRAIN_W, D16_BRAIN_GAP = 1.5, 24.0, 1.6
D16_CH_CY, D16_HDR_DY, D16_BRAIN_DY = 23.0, 7.6, 8.8
CH_BOX = 36.0
CH_R_IN, CH_R_RING, CH_R_BAND0, CH_R_BAND1, CH_R_LAB, CH_R_HEMI = 10.6, 11.8, 12.1, 12.8, 13.3, 9.0
CH_GAP_HALF, CH_GAP_HEMI, CH_GAP_NET = 4.0, 6.0, 1.5
CH_LABEL_MIN, CH_LABEL_SEP, CH_PULL = 3, 12.5, 0.25
CH_AB_DX, CH_AB_Y = 15.5, 16.4

# ---- C
CB_W, CB_GAP = 27.0, 0.8                    # glass brain width, gap
C_HDR_DY, C_BRAIN_DY = 10.3, 11.3
LW_E0, LW_E1 = LW_DATA, 1.2                 # v10: 0.5 .. 1.6 pt
EDGE_ALPHA = 0.85
NODE_SCALE = 0.8                            # node area relative to the v10 panel (same |v| scaling)
NODE_EW_YEO = 0.55                          # v10: 0.7 pt
BAR_PITCH = 3.4
REL_NAME = {"within": "Within assembly", "between": "Between assemblies"}

LOG: dict = {}
CHECKS: dict = {}


# ====================================================================================== small helpers
def check(name, ok, **info):
    CHECKS[name] = dict(ok=bool(ok), **{k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
                                        for k, v in info.items()})
    if not ok:
        raise AssertionError(f"Figure 3 v16b data check failed: {name} {info}")


def pct(x, nd=1):
    return f"{100.0 * x:.{nd}f}%"


class Rows:
    """Long table of every drawn / printed value (Figure3_v11_data.csv)."""

    def __init__(self):
        self.rows = []

    def add(self, panel, direction, item, value, source, lo=np.nan, hi=np.nan, note="", printed=""):
        self.rows.append(dict(panel=panel, direction=direction, item=item, value=value, range_lo=lo, range_hi=hi,
                              printed=printed, source=source, note=note))

    def frame(self):
        return pd.DataFrame(self.rows)


# ====================================================================================== inputs
def input_paths(tables_dir: Path) -> dict:
    f2 = Path(tables_dir) / "patterns"
    names = ["v2_set_membership_nodes", "average_loading", "cartoon_groups", "cartoon_callouts",
             "cartoon_parcels_drawn", "fourcell", "fourcell_by_fold", "deltaq_summary", "deltaq_by_fold",
             "mean_C_edges", "top40_edges", "top40_summary", "hemisphere_block_bars", "adjusted_delta_fc_summary"]
    p = {n: f2 / f"{n}.csv" for n in names}
    v5 = REL_ROOT / "figures" / "data" / "edgewise" / "contributions"
    p["edge_contributions_v5"] = v5 / "edge_contributions_v5.csv"
    p["top40_edges_v5"] = v5 / "top40_edges_v5.csv"
    td = REL_ROOT / "figures" / "data" / "assemblies" / "two_patterns"
    p["v2_deltaq_set_decomposition"] = td / "v2_deltaq_set_decomposition.csv"
    p["v2_homologous_share"] = td / "v2_homologous_share.csv"
    p["setlevel_hyperhypo_by_cohort"] = REL_ROOT / "figures" / "data" / "assemblies" / "sign_audit" / "setlevel_hyperhypo_by_cohort.csv"
    f3 = Path(tables_dir) / "assemblies/terms"           # scripts/p3_figure3_v12_assembly_terms.py
    p["assembly_terms_summary"] = f3 / "assembly_terms_summary.csv"
    p["assembly_terms_by_model"] = f3 / "assembly_terms_by_model.csv"
    p["offset_term_summary"] = Path(tables_dir) / "assemblies/offset" / "offset_term_summary.csv"  # p3_figure3_v16_step0.py
    return p


def read_inputs(tables_dir: Path) -> dict:
    paths = input_paths(tables_dir)
    missing = [str(v) for v in paths.values() if not v.is_file()]
    if missing:
        raise FileNotFoundError("Figure 3 v16b inputs missing: " + "; ".join(missing))
    T = {k: pd.read_csv(v, encoding="utf-8-sig") for k, v in paths.items()}
    T["_paths"] = {k: str(v) for k, v in paths.items()}
    return T


def rel(path: str) -> str:
    """Path relative to the release folder (for the source column)."""
    try:
        return str(Path(path).resolve().relative_to(REL_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


# ====================================================================================== data (all numbers of B and C)
def build_data(T, roi, R: Rows) -> dict:
    src = {k: rel(v) for k, v in T["_paths"].items()}
    sm = T["v2_set_membership_nodes"]
    assert np.array_equal(sm.label.to_numpy(str), roi.roi.to_numpy(str))
    D = {"src": src}
    adj = T["adjusted_delta_fc_summary"].iloc[0]
    D["n_all"] = int(adj.n_subjects)
    mce = T["mean_C_edges"]
    n_edges = len(mce)
    check("n_edges_eq_summary", n_edges == int(adj.n_edges), n=n_edges, summary=int(adj.n_edges))
    D["n_edges"] = n_edges
    mean_dfc = float(mce.delta_fc.mean())
    check("mean_dfc_eq_summary", abs(mean_dfc - float(adj.mean_delta_fc)) < 1e-12, mean=mean_dfc)
    D["mean_dfc"] = mean_dfc
    R.add("legend", "", "mean_delta_fc_all_edges", mean_dfc, src["adjusted_delta_fc_summary"],
          note="global offset caveat; recomputed as the mean of mean_C_edges.delta_fc", printed=f"{mean_dfc:.3f}")
    R.add("legend", "", "n_participants", D["n_all"], src["adjusted_delta_fc_summary"], printed=f"{D['n_all']:,}",
          note=f"{int(adj.n_ASD)} ASD, {int(adj.n_TD)} TD")
    R.add("C", "", "n_edges", n_edges, src["mean_C_edges"], printed=f"{n_edges:,}")
    for dn in DIRS:
        v = sm[f"v_{dn}"].to_numpy(float)
        st = sm[f"set_{dn}"].to_numpy(str)
        check(f"{dn}_sets_are_signs", np.array_equal(st, np.where(v > 0, "A", "B")))
        D[f"v_{dn}"], D[f"set_{dn}"] = v, st

    # ---------------------------------------------------------------- B
    fc = T["fourcell"]
    fb = T["fourcell_by_fold"]
    dqs = T["deltaq_summary"].set_index("direction")
    dqf = T["deltaq_by_fold"]
    dec = T["v2_deltaq_set_decomposition"]
    e5 = T["edge_contributions_v5"]
    check("b_edge_table_eq_v5", np.allclose(mce.C_mean_max, e5.C_max_pooled, atol=1e-12, rtol=0)
          and np.allclose(mce.C_mean_min, e5.C_min_pooled, atol=1e-12, rtol=0)
          and np.allclose(mce.delta_fc, e5.delta_fc_pooled, atol=1e-12, rtol=0))
    i_, j_ = mce.i.to_numpy(int), mce.j.to_numpy(int)
    dfc = mce.delta_fc.to_numpy(float)
    sign_fc = np.where(dfc > 0, "higher", "lower")
    for dn in DIRS:
        C = mce[f"C_mean_{dn}"].to_numpy(float)
        check(f"b_{dn}_C_eq_2W_dFC", np.allclose(C, 2 * mce[f"W_unit_mean_{dn}"].to_numpy(float) * dfc, atol=1e-15))
        st = D[f"set_{dn}"]
        relc = np.where(st[i_] == st[j_], "within", "between")
        check(f"b_{dn}_average_relation_eq_v5", np.array_equal(relc, e5[f"set_relation_{dn}"].to_numpy(str)))
        D[f"C_{dn}"], D[f"rel_{dn}"] = C, relc
        f_ = fc[(fc.direction == dn) & (fc.delta_fc_source == POOLED)]
        per = f_[f_.set_relation_rule.str.startswith("per fit")]
        con = f_[f_.set_relation_rule.str.startswith("average")]
        cells = {}
        for r in per.itertuples():
            k = (r.set_relation, r.delta_fc_sign)
            fold = fb[(fb.direction == dn) & (fb.cell == r.cell_fig2)].signed_sum.to_numpy(float)
            check(f"b_{dn}_{r.cell_fig2}_per_fit_eq_fold_mean", len(fold) == 15 and
                  abs(fold.mean() - r.sum_C_foldmean) < 1e-12 and abs(fold.min() - r.sum_C_min) < 1e-12 and
                  abs(fold.max() - r.sum_C_max) < 1e-12, n=len(fold))
            cells[("per_fit",) + k] = (float(r.sum_C_foldmean), float(r.sum_C_min), float(r.sum_C_max),
                                       float(r.n_edges_foldmean))
        for r in con.itertuples():
            k = (r.set_relation, r.delta_fc_sign)
            m = (relc == k[0]) & (sign_fc == k[1])
            check(f"b_{dn}_{r.cell_fig2}_average_eq_edge_table", abs(C[m].sum() - r.sum_C_foldmean) < 1e-12
                  and int(m.sum()) == int(r.n_edges_foldmean), recomputed=float(C[m].sum()), table=float(r.sum_C_foldmean))
            cells[("average",) + k] = (float(C[m].sum()), np.nan, np.nan, int(m.sum()))
        dq = float(dqs.loc[dn, "delta_q_unitnorm_foldmean"])
        dq_lo, dq_hi = float(dqs.loc[dn, "delta_q_unitnorm_min"]), float(dqs.loc[dn, "delta_q_unitnorm_max"])
        fq = dqf[dqf.direction == dn].delta_q_unitnorm.to_numpy(float)
        check(f"b_{dn}_dq_eq_fold_mean", abs(fq.mean() - dq) < 1e-12 and abs(fq.min() - dq_lo) < 1e-12
              and abs(fq.max() - dq_hi) < 1e-12)
        check(f"b_{dn}_dq_eq_edge_sum", abs(C.sum() - dq) < 1e-10, edge_sum=float(C.sum()), dq=dq)
        for rule in ("per_fit", "average"):
            s4 = sum(cells[(rule, a, b)][0] for a in ("within", "between") for b in ("higher", "lower"))
            check(f"b_{dn}_{rule}_cells_sum_to_dq", abs(s4 - dq) < 1e-10, sum=s4, dq=dq)
        for g in ("within", "between"):          # three-way decomposition table (per fold sets, within / between totals)
            x = dec[(dec.direction == dn) & (dec.set_pair == g) & (dec.hemisphere_pair == "all")].signed_sum_foldmean
            check(f"b_{dn}_{g}_total_eq_decomposition_table",
                  abs(float(x.iloc[0]) - sum(cells[("per_fit", g, b)][0] for b in ("higher", "lower"))) < 1e-9)
        # the panel title must be what the data say
        s_exp, big = CLAIM_B[dn]
        draw = {k[1:]: v_ for k, v_ in cells.items() if k[0] == DECOMP_RULE}
        same_sign = {k: v_[0] for k, v_ in draw.items() if np.sign(v_[0]) == np.sign(dq)}
        check(f"b_{dn}_title_sign", np.sign(dq) == s_exp, dq=dq)
        check(f"b_{dn}_title_largest_cell", max(same_sign, key=lambda k: abs(same_sign[k])) == big,
              largest=str(max(same_sign, key=lambda k: abs(same_sign[k]))))
        D[f"cells_{dn}"] = draw
        D[f"cells_all_{dn}"] = cells
        D[f"dq_{dn}"] = (dq, dq_lo, dq_hi)
        for (rule, a, b), (val, lo, hi, ne) in cells.items():
            R.add("B_v11_cells_not_drawn", dn, f"{rule}_{a}_FC_{b}", val,
                  src["fourcell"] if rule == "per_fit" else src["mean_C_edges"], lo=lo, hi=hi,
                  printed="",
                  note=("bar; whisker = min..max over the 15 models (fourcell_by_fold.csv)" if rule == "per_fit" else
                        "average assemblies x sign of pooled adjusted DeltaFC, fold-mean C (mean_C_edges.csv); "
                        "equals the fourcell.csv average rows") + f"; n_edges = {ne:g}")
        R.add("B", dn, "net_delta_q", dq, src["deltaq_summary"], lo=dq_lo, hi=dq_hi, printed=F2.fmt_s(dq),
              note="outlined bar; whisker = min..max over the 15 models; = sum of the four bars")
        # global offset (not drawn): average assemblies, edge-mean DeltaFC removed from every edge
        W = mce[f"W_unit_mean_{dn}"].to_numpy(float)
        Co = 2 * W * (dfc - mean_dfc)
        off = {"within_A": float(Co[(st[i_] == "A") & (st[j_] == "A")].sum()),
               "within_B": float(Co[(st[i_] == "B") & (st[j_] == "B")].sum()),
               "between": float(Co[relc == "between"].sum()), "delta_q": float(Co.sum())}
        D[f"offset_{dn}"] = off
        for k, x in off.items():
            R.add("legend_not_drawn", dn, f"offset_removed_{k}", x, src["mean_C_edges"],
                  note="post hoc: C_ij recomputed with DeltaFC_ij - mean DeltaFC; average assemblies; not drawn")
        # ---- v12: assembly terms (Delta Q_A, Delta Q_B, -2 Delta K_AB), per model then mean / range
        ts_ = T["assembly_terms_summary"]
        ts_ = ts_[ts_.direction == dn].set_index("term")
        bm = T["assembly_terms_by_model"]
        bm = bm[bm.direction == dn]
        check(f"a_{dn}_terms_n_models_15", len(bm) == 15 and set(bm.uid) == set(fb[fb.direction == dn].uid))
        terms = {}
        for t in TERMS:
            for suf in ("", "_FC_higher", "_FC_lower"):
                x = bm[t + suf].to_numpy(float)
                r_ = ts_.loc[t + suf]
                check(f"a_{dn}_{t}{suf}_summary_eq_by_model", abs(x.mean() - r_.mean_over_models) < 1e-12
                      and abs(x.min() - r_.min_over_models) < 1e-12 and abs(x.max() - r_.max_over_models) < 1e-12)
                terms[t + suf] = (float(x.mean()), float(x.min()), float(x.max()))
            check(f"a_{dn}_{t}_eq_higher_plus_lower", abs(terms[t][0] - terms[t + "_FC_higher"][0]
                                                           - terms[t + "_FC_lower"][0]) < 1e-12)
        for hl in ("higher", "lower"):     # the v11 bars, split: within = Delta Q_A + Delta Q_B, between = -2 Delta K_AB
            w_ = terms[f"dQ_A_FC_{hl}"][0] + terms[f"dQ_B_FC_{hl}"][0]
            check(f"a_{dn}_dQA_plus_dQB_FC_{hl}_eq_v11_within_bar", abs(w_ - cells[("per_fit", "within", hl)][0]) < 1e-9,
                  mine=w_, v11=cells[("per_fit", "within", hl)][0])
            b_ = terms[f"m2dK_AB_FC_{hl}"][0]
            check(f"a_{dn}_m2dK_FC_{hl}_eq_v11_between_bar", abs(b_ - cells[("per_fit", "between", hl)][0]) < 1e-9,
                  mine=b_, v11=cells[("per_fit", "between", hl)][0])
        wsum = terms["dQ_A"][0] + terms["dQ_B"][0]
        check(f"a_{dn}_dQA_plus_dQB_eq_within_bars", abs(wsum - sum(cells[("per_fit", "within", hl)][0]
                                                                   for hl in ("higher", "lower"))) < 1e-9, sum=wsum)
        check(f"a_{dn}_m2dK_eq_between_bars", abs(terms["m2dK_AB"][0] - sum(cells[("per_fit", "between", hl)][0]
                                                                          for hl in ("higher", "lower"))) < 1e-9)
        net_ = sum(terms[t][0] for t in TERMS)
        check(f"a_{dn}_terms_sum_to_net", abs(net_ - dq) < 1e-9, net=net_, dq=dq)
        check(f"a_{dn}_net_printed_eq_v11", F2.fmt_s(net_) == {"max": "+0.376", "min": "−0.332"}[dn])
        per_model_net = (bm.dQ_A + bm.dQ_B + bm.m2dK_AB).to_numpy(float)
        dq_model = dqf[dqf.direction == dn].set_index("uid").delta_q_unitnorm.loc[bm.uid].to_numpy(float)
        check(f"a_{dn}_per_model_terms_sum_to_deltaq_by_fold", np.abs(per_model_net - dq_model).max() < 1e-9)
        # B title claim (v12 wording): sign of Delta q, and the larger of |within| / |between| in the claimed group
        big_term = "between" if abs(terms["m2dK_AB"][0]) > abs(wsum) else "within"
        check(f"b_{dn}_v12_title_group", big_term == CLAIM_B[dn][1][0], big=big_term)
        D[f"terms_{dn}"] = terms
        for k_, (m_, lo_, hi_) in terms.items():
            R.add("B", dn, k_, m_, src["assembly_terms_summary"], lo=lo_, hi=hi_,
                  printed=F2.fmt_s(m_) if k_ in TERMS else "",
                  note=("waterfall term total (label; its whisker is on the running sum, see cum_*)" if k_ in TERMS
                        else "waterfall sub-step (no label, no whisker)")
                  + "; mean over the 15 models, range min..max; " + {"dQ_A": "Delta Q_A", "dQ_B": "Delta Q_B",
                                                                    "m2dK_AB": "-2 Delta K_AB"}[k_.split("_FC")[0]])
        # ---- v13: running sums of the waterfall (per model, then mean / range) -> step ends and whiskers
        run = np.zeros(len(bm))
        cum = {}
        for t in TERMS:
            run = run + bm[t].to_numpy(float)
            cum[t] = (float(run.mean()), float(run.min()), float(run.max()))
        check(f"b_{dn}_running_sum_end_eq_net", abs(cum["m2dK_AB"][0] - dq) < 1e-9 and abs(cum["m2dK_AB"][1] - dq_lo)
              < 1e-9 and abs(cum["m2dK_AB"][2] - dq_hi) < 1e-9, end=cum["m2dK_AB"][0], dq=dq)
        check(f"b_{dn}_running_sum_means_eq_cumsum_of_terms",
              abs(cum["dQ_A"][0] - terms["dQ_A"][0]) < 1e-12
              and abs(cum["dQ_B"][0] - terms["dQ_A"][0] - terms["dQ_B"][0]) < 1e-12)
        D[f"cum_{dn}"] = cum
        for t, (m_, lo_, hi_) in cum.items():
            R.add("B", dn, f"cum_after_{t}", m_, src["assembly_terms_by_model"], lo=lo_, hi=hi_,
                  note="waterfall step end = running sum after this term; whisker = min..max over the 15 models of "
                       "the per-model running sum")
        sl = T["setlevel_hyperhypo_by_cohort"]
        sl = sl[(sl.participants == POOLED) & (sl.direction == dn)]
        nb = int(sl[sl.edge_class == "between A-B"].n_edges.iloc[0])
        check(f"b_{dn}_sign_audit_between_count_eq_average", nb == int((relc == "between").sum()), n=nb)

    # ---------------------------------------------------------------- C
    top = T["top40_edges"]
    t5 = T["top40_edges_v5"]
    ts = T["top40_summary"].set_index(["direction", "part"])
    K = int(T["top40_summary"].k.iloc[0])
    D["K"] = K
    hb = T["hemisphere_block_bars"]
    hom = T["v2_homologous_share"]
    for dn in DIRS:
        C, relc = D[f"C_{dn}"], D[f"rel_{dn}"]
        order = np.argsort(-np.abs(C), kind="stable")[:K]
        tt = top[top.direction == dn].sort_values("rank")
        check(f"c_{dn}_top{K}_edges_eq_recomputed",
              np.array_equal(np.c_[i_[order], j_[order]], tt[["i", "j"]].to_numpy(int)) and
              np.allclose(C[order], tt.C_pooled.to_numpy(float), atol=1e-12, rtol=0))
        t5d = t5[t5.direction == dn].sort_values("rank")
        check(f"c_{dn}_top{K}_eq_v5", np.array_equal(t5d[["i", "j"]].to_numpy(int), tt[["i", "j"]].to_numpy(int)))
        check(f"c_{dn}_relation_eq_average", np.array_equal(tt.set_relation.to_numpy(str), relc[order]))
        counts = {}
        for part in ("between", "within", "all"):
            m = np.ones(K, bool) if part == "all" else (relc[order] == part)
            n = int(m.sum())
            nl = int((dfc[order][m] < 0).sum())
            nh = int((dfc[order][m] > 0).sum())
            row = ts.loc[(dn, part)]
            check(f"c_{dn}_{part}_counts_eq_summary", n == int(row.n_edges) and nl == int(row.n_lower)
                  and nh == int(row.n_higher), n=n, n_lower=nl, n_higher=nh)
            counts[part] = dict(n=n, n_lower=nl, n_higher=nh)
            R.add("C", dn, f"top{K}_{part}_n", n, src["top40_edges"], note=f"{nl} FC lower, {nh} FC higher in ASD")
            R.add("C", dn, f"top{K}_{part}_n_FC_lower", nl, src["top40_edges"])
            R.add("C", dn, f"top{K}_{part}_n_FC_higher", nh, src["top40_edges"])
        share_abs = float(np.abs(C[order]).sum() / np.abs(C).sum())
        check(f"c_{dn}_share_abs_C_eq_summary", abs(share_abs - float(ts.loc[(dn, "all")].share_abs_C)) < 1e-9)
        D[f"counts_{dn}"] = counts
        D[f"share_abs_{dn}"] = share_abs
        R.add("C", dn, f"top{K}_share_of_sum_abs_C", share_abs, src["top40_summary"], printed=pct(share_abs, 0))
        D[f"top_{dn}"] = tt.reset_index(drop=True)
        for r in tt.itertuples():
            R.add("C", dn, f"edge_rank{r.rank}_{r.label_i}--{r.label_j}", float(r.C_pooled), src["top40_edges"],
                  note=f"{r.set_relation}; DeltaFC {r.delta_fc_pooled:+.5f} ({r.delta_fc_sign}); {r.hemisphere_pair}")
        b = hb[hb.direction == dn]
        hp = b[b.partition == "hemisphere_pair"].set_index("category").loc[["LL", "LR", "RR"]].reset_index()
        bl = b[b.partition == "network_block"].sort_values("rank_abs_block")
        bars = pd.concat([hp, bl], ignore_index=True)
        for r in bars.itertuples():
            col = "hemisphere_pair" if r.partition == "hemisphere_pair" else "network_block"
            m = mce[col].to_numpy(str) == r.category
            check(f"c_{dn}_bar_{r.category}_eq_edge_sum", abs(C[m].sum() - r.sum_C_foldmean) < 1e-10
                  and int(m.sum()) == int(r.n_edges), recomputed=float(C[m].sum()), table=float(r.sum_C_foldmean))
            check(f"c_{dn}_bar_{r.category}_share_eq", abs(r.sum_C_foldmean / D[f"dq_{dn}"][0] - r.share_of_delta_q) < 1e-9)
            R.add("C", dn, f"bar_{r.label}", float(r.sum_C_foldmean), src["hemisphere_block_bars"],
                  lo=float(min(r.sum_C_min, r.sum_C_max)), hi=float(max(r.sum_C_min, r.sum_C_max)),
                  note=f"share of Delta q {r.share_of_delta_q:.4f}; {int(r.n_edges)} edges; whisker min..max over 15 models")
        D[f"bars_{dn}"] = bars
        lr = float(hp.set_index("category").loc["LR", "share_of_delta_q"])
        D[f"lr_share_{dn}"] = lr
        R.add("legend", dn, "LR_share_of_delta_q", lr, src["hemisphere_block_bars"], printed=pct(lr, 0))
        h = hom[(hom.direction == dn) & (hom.definition == "mirror_hungarian_50")].iloc[0]
        D[f"hom_{dn}"] = dict(share=float(h.share_of_delta_q), edge_share=float(h.edge_share), n_pairs=int(h.n_pairs),
                              abs_share=float(h.share_of_absolute_contribution))
        R.add("legend", dn, "homologous_share_of_delta_q", float(h.share_of_delta_q), src["v2_homologous_share"],
              printed=pct(float(h.share_of_delta_q), 1),
              note=f"definition mirror_hungarian_50: {int(h.n_pairs)} pairs = {float(h.edge_share):.4f} of edges")
        R.add("legend", dn, "homologous_share_of_abs_contribution", float(h.share_of_absolute_contribution),
              src["v2_homologous_share"], printed=pct(float(h.share_of_absolute_contribution), 1))
    return D


# ====================================================================================== panels
def panel_a(fig, y0, T, cart, R, printed, D):
    """The v10 panel A, drawn by the v10 code (figure2_split.draw_split, Figure 3 part) at y0."""
    plans, ctab, sm_c, CL_ = cart
    src = {k: rel(v) for k, v in T["_paths"].items()}
    F2.letter(fig, 1.0, y0, 0)
    y_key = y0 + A_KEY_DY
    kb = F2.KeyRow(fig)
    for st in ("A", "B"):
        kb.add("pair", f"Assembly {st}", gap=3.0 if st == "A" else 5.0, tint=FC.background(st),
               style=dict(marker="o", ms=2.6, mfc=FC.SET_COLOUR[st], mec="white", mew=0.25))
    kb.add("text", "Yeo-7 network", gap=1.8)
    for net_, ab in FC.NET_LABEL.items():
        kb.add("rect", ab, gap=2.2 if net_ != "Default" else 0.0, w=1.7, h=1.7,
               style=dict(facecolor=FC.NET_COLOUR[net_], edgecolor=S.FRAME, lw=0.25))
    kb_right, kb_out = kb.draw(6.0, y_key)
    assert kb_right <= W_PAGE - 1.0, kb_right
    printed["a_key"] = kb_out
    y_cart = y_key + F2.B_CART_DY
    b_bottom, cart_log = FC.draw_blocks(fig, 3.0, y_cart, CL_, plans)
    assert abs(b_bottom - (y_cart + CL_["h"])) < 1e-6
    callouts = FC.final_table(ctab, plans)
    drawn = FC.drawn_table(plans, sm_c)
    # identical to the v10 run (the tables it wrote to tables/fig2)
    ref = T["cartoon_callouts"]
    cols = ["direction", "set", "node", "short_name", "callout_view", "callout_lane", "callout_text"]
    check("a_callouts_eq_v10", callouts[cols].astype(str).reset_index(drop=True)
          .equals(ref[cols].astype(str).reset_index(drop=True)))
    refp = T["cartoon_parcels_drawn"]
    colp = ["direction", "set", "node", "named", "fill", "opacity"]
    check("a_parcels_eq_v10", drawn[colp].astype(str).reset_index(drop=True)
          .equals(refp[colp].astype(str).reset_index(drop=True)))
    titles = [FC.group_title(dn, st) for (dn, st), _ in plans]
    printed["a_titles"] = titles
    printed["a_callouts"] = callouts.callout_text.astype(str).tolist()
    for r in callouts.itertuples():
        R.add("A", r.direction, f"region_{r.set}_{r.short_name}", float(r.v), src["cartoon_callouts"],
              printed=str(r.callout_text),
              note=f"{r.group_title}; {r.label}; Yeo-7 {r.network} {r.yeo7_colour}; share of v^2 "
                   f"{r.share_of_direction_v2_pct:.2f}% of the pattern, {r.share_of_set_v2_pct:.2f}% of the assembly; "
                   f"view {r.callout_view}")
    LOG["a_cartoon"] = cart_log
    LOG["a_key"] = dict(y=round(y_key, 2), right=round(kb_right, 2), labels=kb_out)
    # ---- v12: formula once, at the right end of the key row (baseline as the key labels)
    ftx = S.text_mm(fig, W_PAGE - 1.5, y_key + 0.9, FORMULA, ha="right", fontsize=PT_LAB)
    fbb = ftx.get_window_extent(fig.canvas.get_renderer())
    f_left = fbb.x0 / fig.dpi * 25.4
    check("a_formula_right_of_key", f_left > kb_right + 3.0, formula_left=round(f_left, 2), key_right=round(kb_right, 2))
    printed["a_formula"] = "q = Q_A + Q_B - 2K_AB"
    return b_bottom


def node_paint(st):
    """(face, ink edge, ink edge width) of an assembly-A / assembly-B node (v10 'ink' style)."""
    if st == "A":
        return S.INK, "white", 0.25
    return "white", S.INK, 0.45


def sign_colour(x):
    return OLIVE if x > 0 else PURPLE


def fc_colour(dfc):
    """Panel D: red = FC higher in ASD, blue = FC lower in ASD (the panel C / v11 bar colours)."""
    return POS if dfc > 0 else NEG


def page_overlay(fig, x, y, w, h):
    """Transparent axes in page mm (x right, y down) at (x, y) of size w x h."""
    ov = S.ax_mm(fig, x, y, w, h)
    ov.set_xlim(x, x + w); ov.set_ylim(y + h, y); ov.axis("off"); ov.patch.set_alpha(0.0)
    return ov


# ====================================================================================== v16 offset numbers (legend)
def build_v16(T, D, R):
    src = {k: rel(v) for k, v in T["_paths"].items()}
    o = T["offset_term_summary"].set_index(["direction", "quantity"])
    off = {}
    for dn in DIRS:
        g = lambda q_: float(o.loc[(dn, q_), "mean_over_models"])  # noqa: E731
        check(f"v16_{dn}_offset_terms_eq_v12", abs(g("dQ_A") - D[f"terms_{dn}"]["dQ_A"][0]) < 1e-9
              and abs(g("m2dK_AB") - D[f"terms_{dn}"]["m2dK_AB"][0]) < 1e-9 and abs(g("delta_q") - D[f"dq_{dn}"][0]) < 1e-9)
        off[dn] = dict(total=g("offset_total"), within=g("offset_AA") + g("offset_BB"), between=g("offset_AB"),
                       AA=g("offset_AA"), BB=g("offset_BB"))
        check(f"v16_{dn}_offset_parts_sum", abs(off[dn]["within"] + off[dn]["between"] - off[dn]["total"]) < 1e-9)
        check(f"v16_{dn}_offset_below_10pct_of_dq", abs(off[dn]["total"]) < 0.1 * abs(D[f"dq_{dn}"][0]))
        for k, x in off[dn].items():
            R.add("legend", dn, f"uniform_offset_term_{k}", x, src["offset_term_summary"],
                  printed=f"{x:+.3f}" if k == "total" else f"{x:+.2f}",
                  note="contribution of a uniform DeltaFC = mean DeltaFC (-0.010) to Delta q (total) and to the "
                       "within (AA + BB) and between (AB) terms; mean over the 15 models")
    D["offset16"] = off


# ====================================================================================== B: schematic of section 1
def panel_b(fig, y0, D, R, printed):
    from matplotlib.patches import Rectangle, Circle
    F2.letter(fig, 1.0, y0, 1)
    ov = page_overlay(fig, 0.0, y0, B16_W, B16_H)
    cells_all = {dn: {"AA": D[f"terms_{dn}"]["dQ_A"][0], "BB": D[f"terms_{dn}"]["dQ_B"][0],
                      "AB": D[f"terms_{dn}"]["m2dK_AB"][0] / 2.0} for dn in DIRS}
    cmax = max(abs(x) for c_ in cells_all.values() for x in c_.values())
    lmax = max(abs(D[f"terms_{dn}"][t][0]) for dn in DIRS for t in TERMS)
    geo = {}
    for dn in DIRS:
        cx = B16_X[dn]
        S.text_mm(fig, cx, y0 + HDR_DY, F2.sub("v", dn), ha="center", fontsize=PT_TITLE)
        cells = cells_all[dn]
        check(f"b_{dn}_tile_cells_sum_to_dq", abs(cells["AA"] + cells["BB"] + 2 * cells["AB"] - D[f"dq_{dn}"][0]) < 1e-9)
        c = B16_CELL
        tx, ty = cx - c, y0 + B16_TILE_DY
        g = {}
        for (r_, k_), b in {(0, 0): "AA", (0, 1): "AB", (1, 0): "AB", (1, 1): "BB"}.items():
            ov.add_patch(Rectangle((tx + k_ * c, ty + r_ * c), c, c, facecolor="none", edgecolor=B16_GRID, lw=0.5,
                                   zorder=1))
            val = cells[b]
            s = B16_FILL * c * np.sqrt(abs(val) / cmax)
            ov.add_patch(Rectangle((tx + (k_ + 0.5) * c - s / 2.0, ty + (r_ + 0.5) * c - s / 2.0), s, s,
                                   facecolor=sign_colour(val), edgecolor="none", zorder=2))
            g[f"{b}_{r_}{k_}"] = dict(value=val, side_mm=round(s, 3))
        for n, lab in enumerate(("A", "B")):
            S.text_mm(fig, tx + (n + 0.5) * c, ty - 0.9, lab, ha="center", fontsize=PT_TICK, fontweight="bold",
                      color=SET_COL[lab])
            S.text_mm(fig, tx - 1.0, ty + (n + 0.5) * c + 0.8, lab, ha="right", fontsize=PT_TICK, fontweight="bold",
                      color=SET_COL[lab])
        s_ = r"$\Delta q$ = " + F2.fmt_s(D[f"dq_{dn}"][0])
        S.text_mm(fig, cx, ty + 2 * c + 3.6, s_, ha="center", fontsize=PT_LAB)
        printed[f"b_dq_{dn}"] = s_
        for b, val in cells.items():
            R.add("B", dn, f"tile_{b}", val, rel(T_PATHS["assembly_terms_summary"]),
                  note=("diagonal cell, Delta Q" if b != "AB" else "each off-diagonal cell, -Delta K_AB = (-2 Delta K_AB)/2")
                  + f"; square side {B16_FILL} x cell x sqrt(|value| / {cmax:.4f})")
        # cartoon: two assemblies, chords inside (within terms), links across (between term)
        cy = y0 + B16_CART_CY
        xa, xb = cx - B16_CART_DX, cx + B16_CART_DX
        rr = B16_CART_R
        pa = [(xa + dx, cy + dy) for dx, dy in B16_DOTS["A"]]
        pb = [(xb + dx, cy + dy) for dx, dy in B16_DOTS["B"]]
        lw = {t: max(B16_LW_MIN, B16_LW_MAX * abs(D[f"terms_{dn}"][t][0]) / lmax) for t in TERMS}
        col = {t: sign_colour(D[f"terms_{dn}"][t][0]) for t in TERMS}
        for pts, t in ((pa, "dQ_A"), (pb, "dQ_B")):
            for i_ in range(len(pts)):
                for j_ in range(i_ + 1, len(pts)):
                    ov.plot([pts[i_][0], pts[j_][0]], [pts[i_][1], pts[j_][1]], color=col[t], lw=lw[t],
                            solid_capstyle="round", zorder=3)
        for (ia, ib) in B16_LINKS:
            ov.plot([pa[ia][0], pb[ib][0]], [pa[ia][1], pb[ib][1]], color=col["m2dK_AB"], lw=lw["m2dK_AB"],
                    solid_capstyle="round", zorder=3)
        for x_, lab in ((xa, "A"), (xb, "B")):
            ov.add_patch(Circle((x_, cy), rr, facecolor="none", edgecolor=SET_COL[lab], lw=0.9, zorder=2))
        for pts, st in ((pa, "A"), (pb, "B")):
            fc_, ec_, ew_ = node_paint(st)
            ov.scatter([p[0] for p in pts], [p[1] for p in pts], s=B16_DOT_S, c=fc_, edgecolors=S.INK, linewidths=0.5,
                       zorder=5)
        for t in TERMS:
            R.add("B", dn, f"cartoon_lw_pt_{t}", lw[t], "drawn", note=f"line width {B16_LW_MAX} pt x |value| / {lmax:.4f}"
                                                                     f" (floor {B16_LW_MIN} pt); schematic, no numbers drawn")
        g["cartoon_lw_pt"] = {t: round(v, 3) for t, v in lw.items()}
        geo[dn] = g
    # key row
    k = F2.KeyRow(fig)
    k.add("rect", "raises $q$", gap=3.2, w=1.8, h=1.8, style=dict(facecolor=OLIVE, edgecolor="none"))
    k.add("rect", "lowers $q$", gap=3.2, w=1.8, h=1.8, style=dict(facecolor=PURPLE, edgecolor="none"))
    k.add("text", "size = |contribution|", gap=0.0)
    wk = k.width()
    _, out = k.draw((B16_W - wk) / 2.0 + 0.5, y0 + B16_KEY_DY)
    printed["b_key"] = out
    LOG["b_geometry_mm"] = dict(geo, cell_mm=B16_CELL, max_cell=cmax, line_max=lmax)
    return y0 + B16_H


# ====================================================================================== C: v11 bars, stacked
def panel_c(fig, y0, D, R, printed):
    F2.letter(fig, C16_LETTER_X, y0, 2)
    vals = []
    for dn in DIRS:
        for k_, (v_, lo, hi, _) in D[f"cells_{dn}"].items():
            vals += [v_] + ([lo, hi] if np.isfinite(lo) else [])
        vals += list(D[f"dq_{dn}"])
    pad = 0.22
    ylo = float(np.floor((min(vals + [0.0]) - pad) / 0.05) * 0.05)
    yhi = float(np.ceil((max(vals + [0.0]) + pad) / 0.05) * 0.05)
    off = 0.7 / (C16_AX_H / (yhi - ylo))
    geo = {}
    x0 = C16_X0
    ax_x = x0 + C16_AX_X
    ax_w = W_PAGE - 1.0 - ax_x
    for n, dn in enumerate(DIRS):
        yt = y0 + n * C16_ROW
        l1, l2 = TITLE_C16[dn]
        S.text_mm(fig, x0, yt + 3.3, F2.sub("v", dn) + ": " + l1, fontsize=PT_TITLE)
        S.text_mm(fig, x0, yt + 6.6, l2, fontsize=PT_TITLE)
        printed[f"c_title_{dn}"] = f"v_{dn}: {l1} {l2}"
        ax_y = yt + C16_AX_DY
        ax = S.ax_mm(fig, ax_x, ax_y, ax_w, C16_AX_H)
        ax.set_xlim(-0.6, 5.6); ax.set_ylim(ylo, yhi)
        ax.axhline(0, color=S.INK, lw=S.LW_TICK, zorder=4)
        txt = []
        items = [(k_, D[f"cells_{dn}"][k_]) for k_ in (("within", "higher"), ("within", "lower"),
                                                      ("between", "higher"), ("between", "lower"))]
        dq, dq_lo, dq_hi = D[f"dq_{dn}"]
        items.append(("net", (dq, dq_lo, dq_hi, np.nan)))
        for k_, (v_, lo, hi, _) in items:
            xp = C16_POS[k_]
            if k_ == "net":
                ax.bar(xp, v_, width=0.62, color="white", edgecolor=S.INK, lw=0.7, zorder=2)
            else:
                ax.bar(xp, v_, width=0.62, color=POS if k_[1] == "higher" else NEG, edgecolor="none", zorder=2)
            ends = [v_]
            if np.isfinite(lo):
                ax.plot([xp, xp], [lo, hi], color=S.INK, lw=LW_DATA, zorder=3, solid_capstyle="butt")
                ends += [lo, hi]
            s_ = F2.fmt_s(v_)
            if v_ >= 0:
                ax.text(xp, max(ends) + off, s_, ha="center", va="bottom", fontsize=PT_TICK, color=S.INK)
            else:
                ax.text(xp, min(ends) - off, s_, ha="center", va="top", fontsize=PT_TICK, color=S.INK)
            txt.append(s_)
        ticks = [t for t in (-0.5, 0.0, 0.5) if ylo <= t <= yhi]
        ax.set_yticks(ticks); ax.set_yticklabels([F2.fmt_s(t, 1) if t else "0" for t in ticks])
        ax.set_xticks([])
        F2.clean_axis(ax, keep=("left",))
        S.rot_text_mm(fig, x0 + 1.6, ax_y + C16_AX_H / 2.0, "Contribution to Δq", fontsize=PT_TICK)
        printed[f"c_values_{dn}"] = txt
        geo[dn] = dict(axes=[round(ax_x, 2), round(ax_y, 2), round(ax_w, 2), C16_AX_H])

    def xmm(p_):
        return ax_x + (p_ + 0.6) / 6.2 * ax_w
    y_t = y0 + C16_ROW + C16_AX_DY + C16_AX_H + 2.6
    y_g = y_t + 3.1
    S.text_mm(fig, ax_x - 0.8, y_t, "FC in ASD", ha="right", fontsize=PT_TICK, color=S.MUTED)
    for k_, p_ in C16_POS.items():
        if k_ != "net":
            S.text_mm(fig, xmm(p_), y_t, k_[1], ha="center", fontsize=PT_TICK)
    for g_ in ("within", "between"):
        xc = (xmm(C16_POS[(g_, "higher")]) + xmm(C16_POS[(g_, "lower")])) / 2.0
        S.text_mm(fig, xc, y_g, {"within": "Within assembly", "between": "Between assemblies"}[g_], ha="center",
                  fontsize=PT_TICK)
    S.text_mm(fig, xmm(C16_POS["net"]), y_t, "Net", ha="center", fontsize=PT_TICK)
    S.text_mm(fig, xmm(C16_POS["net"]), y_g, "Δq", ha="center", fontsize=PT_TICK)
    LOG["c_geometry_mm"] = dict(geo, ylim=[ylo, yhi], rule=DECOMP_RULE)
    return y_g + 1.4


# ====================================================================================== D: chord diagram + glass brains
def chord_layout(sm, dn):
    """Angles (deg) of the 100 parcels: assembly A on the left half (from the top, counter-clockwise), assembly B on the
    right half (from the top, clockwise); within each half L hemisphere, then R, then Yeo-7 networks in canonical order;
    equal angle per parcel within a half."""
    st = sm[f"set_{dn}"].to_numpy(str)
    hemi = sm.hemi.to_numpy(str)
    net = sm.network.to_numpy(str)
    ang = np.full(100, np.nan)
    groups = []
    for half, sgn in (("A", 1.0), ("B", -1.0)):
        seq = []
        for h in ("LH", "RH"):
            for nt in FC.NETS:
                idx = [k for k in range(100) if st[k] == half and hemi[k] == h and net[k] == nt]
                if idx:
                    seq.append((h, nt, idx))
        n_par = sum(len(s_[2]) for s_ in seq)
        n_hgap = sum(1 for a_, b_ in zip(seq[:-1], seq[1:]) if a_[0] != b_[0])
        n_ngap = len(seq) - 1 - n_hgap
        avail = 180.0 - 2 * CH_GAP_HALF - n_hgap * CH_GAP_HEMI - n_ngap * CH_GAP_NET
        slot = avail / n_par
        t = CH_GAP_HALF
        prev_h = None
        for h, nt, idx in seq:
            if prev_h is not None:
                t += CH_GAP_HEMI if h != prev_h else CH_GAP_NET
            t0 = t
            for k in idx:
                ang[k] = 90.0 + sgn * (t + slot / 2.0)
                t += slot
            groups.append(dict(half=half, hemi=h, net=nt, n=len(idx), a0=90.0 + sgn * t0, a1=90.0 + sgn * t))
            prev_h = h
    assert np.isfinite(ang).all()
    return ang, groups


def chord_diagram(fig, cx, cy, ang, groups, tt, cscale, R_, dn):
    from matplotlib.patches import Wedge, PathPatch
    from matplotlib.path import Path as MPath
    S_ = CH_BOX / 2.0
    ax = S.ax_mm(fig, cx - S_, cy - S_, 2 * S_, 2 * S_)
    ax.set_xlim(-S_, S_); ax.set_ylim(-S_, S_); ax.axis("off"); ax.patch.set_alpha(0.0)
    r_in, r_ring, r_b0, r_b1 = CH_R_IN, CH_R_RING, CH_R_BAND0, CH_R_BAND1
    for g in groups:
        a0, a1 = sorted((g["a0"], g["a1"]))
        ax.add_patch(Wedge((0, 0), r_ring, a0, a1, width=r_ring - r_in, facecolor=FC.NET_COLOUR[g["net"]],
                           edgecolor="none", zorder=2))
    # pale half-disc behind each half (panel-A box tints); outer band per hemisphere block in the same tint,
    # outlined; L / R letters inside
    for half, (t1, t2) in (("A", (90.0, 270.0)), ("B", (-90.0, 90.0))):
        ax.add_patch(Wedge((0, 0), r_b1, t1, t2, facecolor=FC.background(half), edgecolor="none", zorder=0))
    for half in ("A", "B"):
        for h in ("LH", "RH"):
            gs = [g for g in groups if g["half"] == half and g["hemi"] == h]
            if not gs:
                continue
            a_all = [g["a0"] for g in gs] + [g["a1"] for g in gs]
            a0, a1 = min(a_all), max(a_all)
            ax.add_patch(Wedge((0, 0), r_b1, a0, a1, width=r_b1 - r_b0, facecolor=FC.background(half),
                               edgecolor=CH_BAND_EDGE, lw=0.3, zorder=2))
            am = np.deg2rad((a0 + a1) / 2.0)
            ax.text(CH_R_HEMI * np.cos(am), CH_R_HEMI * np.sin(am), h[0], ha="center", va="center", fontsize=PT_TICK,
                    color=S.MUTED, zorder=6)
    # network abbreviations, radial, outside the band (groups of at least CH_LABEL_MIN parcels)
    n_lab = 0
    kept = []                                   # greedy by group size: labels at least CH_LABEL_SEP degrees apart
    reserved = [180.0, 0.0]                     # the A / B labels, centred on each half
    for g in sorted(groups, key=lambda g_: -g_["n"]):
        am = (g["a0"] + g["a1"]) / 2.0
        if g["n"] >= CH_LABEL_MIN and all(abs(((am - k_ + 180.0) % 360.0) - 180.0) >= CH_LABEL_SEP
                                          for k_ in kept + reserved):
            kept.append(am)
    for g in groups:
        am = (g["a0"] + g["a1"]) / 2.0
        if am not in kept:
            continue
        ar = np.deg2rad(am)
        x_, y_ = CH_R_LAB * np.cos(ar), CH_R_LAB * np.sin(ar)
        right = np.cos(ar) >= 0
        rot = am if right else am - 180.0
        ax.text(x_, y_, FC.NET_LABEL[g["net"]], rotation=rot, rotation_mode="anchor", ha="left" if right else "right",
                va="center", fontsize=PT_MIN, color=S.INK, zorder=6)
        n_lab += 1
    # chords: the top-40 connections, quadratic Bezier through a point pulled toward the centre
    rows = tt.iloc[np.argsort(tt.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        ai, aj = np.deg2rad(ang[int(r.i)]), np.deg2rad(ang[int(r.j)])
        pi_ = np.array([r_in * np.cos(ai), r_in * np.sin(ai)])
        pj_ = np.array([r_in * np.cos(aj), r_in * np.sin(aj)])
        ctrl = (pi_ + pj_) / 2.0 * CH_PULL
        lw = LW_E0 + (LW_E1 - LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        ax.add_patch(PathPatch(MPath([pi_, ctrl, pj_], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]), facecolor="none",
                               edgecolor=fc_colour(float(r.delta_fc_pooled)), lw=lw, alpha=EDGE_ALPHA, zorder=4,
                               capstyle="round"))
    # A / B labels just outside the band, centred on each half (dark grey)
    for half, sgn in (("A", -1.0), ("B", 1.0)):
        ax.text(sgn * CH_R_LAB, 0.0, half, ha="right" if sgn < 0 else "left", va="center", fontsize=CH_AB_PT,
                color=CH_AB_COL, zorder=6)
    n_cross = int(sum(np.sign(np.cos(np.deg2rad(ang[int(r.i)]))) != np.sign(np.cos(np.deg2rad(ang[int(r.j)])))
                      for r in tt.itertuples()))
    rel_ = np.where(np.sign(np.cos(np.deg2rad(ang[tt.i.to_numpy(int)])))
                    != np.sign(np.cos(np.deg2rad(ang[tt.j.to_numpy(int)]))), "between", "within")
    hi_ = tt.delta_fc_pooled.to_numpy(float) > 0
    counts = {f"{r_}_{c_}": int(((rel_ == r_) & (hi_ if c_ == "red_FC_higher" else ~hi_)).sum())
              for r_ in ("between", "within") for c_ in ("red_FC_higher", "blue_FC_lower")}
    return dict(n_labels=n_lab, n_chords=int(len(tt)), n_crossing_midline=n_cross, colour_counts=counts)


def glass16(fig, xy, x, y, rows, v, vmax_all, cscale, nets, lr=False):
    w = D16_BRAIN_W
    h = w * G.view_aspect("dorsal")
    ax = S.ax_mm(fig, x, y, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = LW_E0 + (LW_E1 - LW_E0) * min(abs(float(r.C_pooled)) / cscale, 1.0)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=fc_colour(float(r.delta_fc_pooled)), lw=lw,
                alpha=EDGE_ALPHA, solid_capstyle="round", zorder=4, clip_on=False)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    act = act[np.argsort(np.abs(v[act]), kind="stable")]
    area = (w / F2.B_DOT_W) ** 2 * F2.b_dot_area(np.abs(v[act]), vmax_all) * NODE_SCALE
    paint = [node_paint("A" if v[k] > 0 else "B") for k in act]
    ax.scatter(xy[act, 0], xy[act, 1], s=area, c=[p_[0] for p_ in paint],
               edgecolors=[FC.NET_COLOUR[nets[k]] for k in act], linewidths=NODE_EW_YEO, zorder=6, clip_on=False)
    if lr:
        S.text_mm(fig, x + 0.6, y + 3.0, "L", fontsize=PT_TICK)
        S.text_mm(fig, x + w - 0.6, y + 3.0, "R", ha="right", fontsize=PT_TICK)
    return y + h, dict(n_edges=int(len(rows)), n_raise=int((rows.C_pooled > 0).sum()),
                       n_lower=int((rows.C_pooled < 0).sum()), n_fc_higher=int((rows.delta_fc_pooled > 0).sum()),
                       n_fc_lower=int((rows.delta_fc_pooled < 0).sum()))


def panel_d(fig, y0, D, T, at, R, printed):
    F2.letter(fig, 1.0, y0, 3)
    sm = T["v2_set_membership_nodes"]
    xy = G.project(at.xyz, "dorsal")
    nets = at.networks
    vmax_all = float(max(np.abs(D["v_max"]).max(), np.abs(D["v_min"]).max()))
    cscale = float(max(D[f"top_{dn}"].C_pooled.abs().max() for dn in DIRS))
    K = D["K"]
    geo, ends = {}, []
    for dn in DIRS:
        x0 = D16_X[dn]
        S.text_mm(fig, x0 + 4.0, y0 + HDR_DY, F2.sub("v", dn), fontsize=PT_TITLE)
        tt = D[f"top_{dn}"]
        ang, groups = chord_layout(sm, dn)
        ccx, ccy = x0 + CH_BOX / 2.0, y0 + D16_CH_CY
        info = chord_diagram(fig, ccx, ccy, ang, groups, tt, cscale, CH_R_IN, dn)
        cnt = D[f"counts_{dn}"]
        cc_ = info["colour_counts"]
        check(f"d_{dn}_chord_colour_counts_eq_v11_counts", all(cc_[f"{r_}_red_FC_higher"] == cnt[r_]["n_higher"] and cc_[f"{r_}_blue_FC_lower"] == cnt[r_]["n_lower"] for r_ in ("between", "within")), counts=str(cc_))
        for k_, x_ in cc_.items():
            R.add("D", dn, f"top{D['K']}_{k_}", x_, "tables/fig2/top40_edges.csv", note="line colour = sign of the adjusted DeltaFC")
        check(f"d_{dn}_chords_crossing_midline_eq_between", info["n_crossing_midline"] == cnt["between"]["n"],
              crossing=info["n_crossing_midline"], between=cnt["between"]["n"])
        bx0 = x0 + CH_BOX + D16_GAP
        yb_end = None
        binfo = {}
        for m, part in enumerate(("between", "within")):
            bx = bx0 + m * (D16_BRAIN_W + D16_BRAIN_GAP)
            rows = tt[tt.set_relation == part]
            hdr = f"{REL_NAME[part]} ({len(rows)})"
            S.text_mm(fig, bx + D16_BRAIN_W / 2.0, y0 + D16_HDR_DY, hdr, ha="center", fontsize=PT_TICK)
            printed[f"d_brain_{dn}_{part}"] = hdr
            yb_end, bi = glass16(fig, xy, bx, y0 + D16_BRAIN_DY, rows, D[f"v_{dn}"], vmax_all, cscale, nets,
                                 lr=(m == 0))
            check(f"d_{dn}_{part}_drawn_n_eq_count", bi["n_edges"] == cnt[part]["n"])
            binfo[part] = bi
        cap = f"{K} of {D['n_edges']:,} connections; {pct(D[f'share_abs_{dn}'], 0)} of the summed |$C_{{ij}}$|"
        yc_ = yb_end + 3.0                      # under the brains, right-aligned, clear of the chord labels
        S.text_mm(fig, bx0 + 2 * D16_BRAIN_W + D16_BRAIN_GAP, yc_, cap, ha="right", fontsize=PT_TICK, color=S.MUTED)
        ends.append(ccy + CH_BOX / 2.0 - 0.6)
        printed[f"d_caption_{dn}"] = cap
        ends.append(yc_)
        geo[dn] = dict(chord=dict(info, centre=[round(ccx, 2), round(ccy, 2)], groups=len(groups)), brains=binfo,
                       brains_bottom=round(yb_end, 2))
        R.add("D", dn, "chord_n_crossing_midline", info["n_crossing_midline"], "tables/fig2/top40_edges.csv")
        R.add("D", dn, f"top{K}_n_raise_q", binfo["between"]["n_raise"] + binfo["within"]["n_raise"],
              "tables/fig2/top40_edges.csv")
        R.add("D", dn, f"top{K}_n_lower_q", binfo["between"]["n_lower"] + binfo["within"]["n_lower"],
              "tables/fig2/top40_edges.csv")
    k = F2.KeyRow(fig)
    for st in ("A", "B"):
        fc_, ec_, _ = node_paint(st)
        k.add("marker", f"Assembly {st}", gap=2.6 if st == "A" else 4.4, w=2.4,
              style=dict(marker="o", ms=3.0, mfc=fc_, mec=S.INK, mew=0.45))
    k.add("text", "|v|", gap=1.0)
    for val in (0.05, 0.10, 0.20):
        a_ = float((D16_BRAIN_W / F2.B_DOT_W) ** 2 * F2.b_dot_area(val, vmax_all) * NODE_SCALE)
        k.add("size", f"{val:.2f}", gap=2.0 if val < 0.2 else 4.4, area=a_)
    k.add("line", "FC higher in ASD", gap=3.0, style=dict(color=POS, lw=1.0))
    k.add("line", "FC lower in ASD", gap=0.0, style=dict(color=NEG, lw=1.0))
    wk = k.width()
    y_key = max(ends) + 3.4
    right, out = k.draw((W_PAGE - wk) / 2.0, y_key)
    printed["d_key"] = out
    LOG["d_geometry_mm"] = dict(geo, key=[round((W_PAGE - wk) / 2.0, 2), round(y_key, 2), round(right, 2)],
                                edge_lw_pt=f"{LW_E0} + {LW_E1 - LW_E0} |C| / {cscale:.6f}",
                                chord=dict(gap_half_deg=CH_GAP_HALF, gap_hemi_deg=CH_GAP_HEMI, gap_net_deg=CH_GAP_NET,
                                           label_min_parcels=CH_LABEL_MIN,
                                           arc="equal angle per parcel within each half (A left, B right)"))
    return y_key + 1.8


# ====================================================================================== main
T_PATHS = {}


def draw(tables_dir, figures_dir, cache_dir, stem="Figure3_v16b", roi_csv=None, log=print):
    LOG.clear(); CHECKS.clear()
    t0 = time.time()
    set_render_cache(cache_dir)
    roi_csv = roi_csv or (PKG_ROOT / "atlas" / "roi_order_schaefer100.csv")
    at, roi = F2.atlas_project(roi_csv)
    T = read_inputs(tables_dir)
    T_PATHS.clear(); T_PATHS.update(T["_paths"])
    R = Rows()
    D = build_data(T, roi, R)
    build_v16(T, D, R)
    log(f"  data and checks: {round(time.time() - t0, 1)} s ({len(CHECKS)} checks passed)")
    plans, ctab, sm_c = FC.build_groups(F2.RES, T["v2_set_membership_nodes"], T["cartoon_groups"],
                                        T["average_loading"])
    CL_ = FC.make_blocks(plans, W_PAGE - 6.0, row_gap=ROW_GAP_A, res=F2.RES)
    log(f"  cartoon plans: {round(time.time() - t0, 1)} s")
    Ly = {"a": 1.0}
    Ly["a_end"] = Ly["a"] + A_KEY_DY + F2.B_CART_DY + CL_["h"]
    Ly["bc"] = Ly["a_end"] + 3.0
    mid_h = max(B16_H, C16_ROW + C16_AX_DY + C16_AX_H + 2.6 + 3.1 + 1.4)
    Ly["d"] = Ly["bc"] + mid_h + PANEL_GAP
    d_need = max(D16_CH_CY + CH_BOX / 2.0 - 0.6,
                 D16_BRAIN_DY + D16_BRAIN_W * G.view_aspect("dorsal") + 3.0) + 3.4 + 1.8
    H = float(np.ceil(Ly["d"] + d_need + 1.0))
    check("page_height_le_limit", H <= H_LIMIT, H=H)
    fig = S.new_figure(W_PAGE, H)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.default": "it"})
    RG.math_rc()
    printed = {}
    ya = panel_a(fig, Ly["a"], T, (plans, ctab, sm_c, CL_), R, printed, D)
    assert abs(ya - Ly["a_end"]) < 1e-6, (ya, Ly["a_end"])
    yb = panel_b(fig, Ly["bc"], D, R, printed)
    yc = panel_c(fig, Ly["bc"], D, R, printed)
    assert max(yb, yc) <= Ly["d"] + 1e-9, (yb, yc, Ly["d"])
    yd = panel_d(fig, Ly["d"], D, T, at, R, printed)
    check("page_height_covers_content", yd + 0.6 <= H, need=yd, H=H)
    lay = S.layout_check(fig)
    lay["below_pnas_floor_6pt"] = sorted({t.get_text().strip()[:40] for t in fig.findobj(matplotlib.text.Text)
                                          if t.get_visible() and t.get_text().strip() and t.get_fontsize() < PT_MIN - 1e-6})
    check("min_font_ge_6pt", lay["min_font_pt"] is not None and lay["min_font_pt"] >= PT_MIN - 1e-9,
          min_font_pt=lay["min_font_pt"])
    paths = S.save(fig, Path(figures_dir) / stem)
    plt.close(fig)
    LOG.update(version=VERSION, page_mm=[W_PAGE, H], content_bottom_mm=round(yd, 2), layout_y_mm=Ly,
               layout_check=lay, printed=printed, checks=dict(CHECKS), decomposition_rule=DECOMP_RULE,
               inputs=T["_paths"], outputs=paths, seconds=round(time.time() - t0, 1),
               colours=dict(panel_B_raises_q=OLIVE, panel_B_lowers_q=PURPLE, panel_D_fc_higher=POS, panel_D_fc_lower=NEG,
                            assembly_tints_D={h_: FC.background(h_) for h_ in ("A", "B")}, assembly_A=SET_COL["A"], assembly_B=SET_COL["B"],
                            fc_higher_bars=POS, fc_lower_bars=NEG),
               numbers=dict(n_all=D["n_all"], n_edges=D["n_edges"], mean_dfc=D["mean_dfc"], K=D["K"],
                            dq={dn: D[f"dq_{dn}"] for dn in DIRS},
                            terms={dn: D[f"terms_{dn}"] for dn in DIRS},
                            cells={dn: {f"{a}_{b}": v_ for (a, b), v_ in D[f"cells_{dn}"].items()} for dn in DIRS},
                            uniform_offset=D["offset16"],
                            counts={dn: D[f"counts_{dn}"] for dn in DIRS},
                            share_abs={dn: D[f"share_abs_{dn}"] for dn in DIRS}))
    df = R.frame()
    it = df["item"].astype(str)
    df.loc[it.str.startswith("bar_"), "panel"] = "not_drawn_v11_bars"
    df.loc[it.str.startswith("cum_after_"), "panel"] = "not_drawn_v13_waterfall"
    df.loc[df.panel == "B_v11_cells_not_drawn", "panel"] = "C"
    df.loc[(df.panel == "C") & it.str.startswith("average_"), "panel"] = "not_drawn_average_rule"
    df.loc[(df.panel == "B") & it.str.match(r"^(dQ_A|dQ_B|m2dK_AB)$"), "panel"] = "B_tile_source"
    df.loc[(df.panel == "B") & it.str.match(r"^(dQ_A|dQ_B|m2dK_AB)_FC_(higher|lower)$"), "panel"] = "not_drawn"
    df.loc[(df.panel == "B") & (it == "net_delta_q"), "panel"] = "B_and_C"
    df.loc[(df.panel == "C") & (it.str.startswith("top") | it.str.startswith("edge_rank")), "panel"] = "D"
    df.loc[it.str.startswith("uniform_offset_term_"), "panel"] = "not_in_legend_v16b"
    return dict(log=LOG, data=df, paths=paths, layout=lay, D=D)
