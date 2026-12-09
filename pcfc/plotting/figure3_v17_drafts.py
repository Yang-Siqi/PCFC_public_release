"""Figure 3, v17 drafts A1 / A2 (2026-11-17): one 4-panel structure in two assembly-colour variants.

Why: the author and her advisor found v16b too abstract (red / blue meant three things, a gold / purple pair for
'raises / lowers q', partial region cartoons, broken circular layouts, three colour-coded quantities).  The new figure
walks the reader step by step, pattern -> assemblies -> assembly-level summary -> actual FC change -> strongest
connections, and keeps the abstract assembly-level part (A, B: no red / blue, no FC edges) apart from the actual FC
differences (C, D: red / blue only for FC higher / lower in ASD, the v16b codes S.SIGN_POS #B24745 / S.SIGN_NEG
#4E79A7).  A thin rule separates the two bands.

  A  From pattern to assemblies.  Left, schematic with v_max: the 100 regional weights in assembly order (assembly A by
     v descending, then assembly B by |v| descending; ORDER) as a thin bar strip coloured by assembly, above
     W = v v^T in the same order: within-A block in the A hue and within-B block in the B hue (depth ~ v_i v_j, '+'),
     between blocks neutral grey (depth ~ |v_i v_j|, '-').  Right, whole-brain maps of v_max and v_min (fs_LR
     inflated; lateral / medial; the toolkit's matplotlib renderer): every region in its assembly hue, depth ~ |v_i|
     (one scale for both patterns, key in the title row); short assembly names; the two strongest regions of each
     assembly (distinct plain names, among its six strongest) labelled with leaders.
  B  Assembly-level summary per pattern; whiskers = range over the 15 models; values printed; one y range for every
     version.  Two framings (FRAMING), because a uniform Delta FC shift c (mean over the 4,950 connections, -0.010)
     barely changes q but inflates the raw within / between terms in opposite directions:
       raw       Delta Q_A (A hue), Delta Q_B (B hue), -2 Delta K_AB (neutral dark grey), net Delta q (white, black
                 outline) = the v16b panel-B numbers (tables/fig3_v12/assembly_terms_*.csv through
                 figure3_v16b.build_data: block sums of 2 v_i v_j Delta FC_ij with each model's own assemblies);
       relative  uniform shift c((sum v)^2 - 1) (white, hatched), then the same three terms from Delta FC - c (tilde),
                 then the net (tables/fig3_v16/offset_term_summary.csv, written by p3_figure3_v16_step0.py; checked
                 against offset_term_by_model.csv and the v16b terms).
     The parts are checked to sum to the net (+0.376 / -0.332) per model and on average.
  C  FC difference by assembly: the covariate-adjusted ASD - TD Delta FC of v16b (tables/fig2/mean_C_edges.csv), raw
     or minus c (relative framing), as a 100 x 100 matrix in the assembly order of A, one matrix per pattern; block
     lines, assembly margins, house signed ramp (red = higher in ASD), one symmetric limit for both framings.  Block
     means (unweighted, |v_i v_j|-weighted) of both framings go to the CSV and the design note, not to the figure.
  D  Largest contributions: the 40 connections with the largest |2 v_i v_j Delta FC_ij| (model-averaged v_i v_j; the
     v16b top-40 table, recomputed and checked by build_data) on one dorsal glass brain per pattern; red / blue = sign
     of the raw Delta FC in every version; width ~ |Delta q_ij|; nodes in the assembly hue, constant size (no key).

Outputs (OUTPUTS): Figure3_draftA1 = raw framing, pair A1; Figure3_draftA2 = relative framing, pair A2;
Figure3_draftA2_pair1 = relative framing, pair A1 (framing and colours judged separately).
Colour pairs (VARIANTS): A1 amber #E69F00 / bluish green #009E73 (Okabe-Ito); A2 orange #E6862A / dark teal #00796B.
An ochre / violet pair was not used: gold / purple is excluded, and such a pair is within CIEDE2000 ~11-14 / 6-12 of the
v16b olive / purple 'raises / lowers q' pair, with violet 14-20 from TD lavender.

Inputs: the v16b tables only (figure3_v16b.read_inputs / build_data, imported read-only; their data checks run
unchanged) plus the atlas ROI table; group-level aggregates, no participant-level file.  Every drawn number is
re-derived where possible and checked (CHECKS).  Writes only what draw() is asked to write.
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from pcfc.plotting import figure3_v16b as V16  # noqa: E402  read-only: inputs, build_data and its checks
from pcfc.plotting import figure1_schematic as SC0  # noqa: E402  read-only: Arial mathtext metrics
from pcfc.plotting.common import S, glass as G, surface as BS, set_render_cache, PKG_ROOT  # noqa: E402
from pcfc.plotting import pnas_style as P  # noqa: E402

F2 = V16.F2
FCART = V16.FC                      # cartoon module (v16b assembly names, segment test)
RG = V16.RG

VERSION = "v17 drafts A1 / A2 (2026-11-17): one 4-panel structure, two assembly-colour variants"
W_PAGE = P.PAGE_W_MM                # 178 mm
H_AIM = 190.0                       # asked for this figure (PNAS maximum 225 mm)
PT_MIN, PT_TICK, PT_LAB, PT_TITLE, PT_LETTER = P.PT_MIN, P.PT_TICK, P.PT_BODY, P.PT_TITLE, P.PT_LETTER
PT_MATH = 7.0                       # text carrying sub- / superscripts: scripts print at 0.92 x 7 = 6.44 pt
SCRIPT_SHRINK = 0.92
DPI = 600
FC_HIGHER, FC_LOWER = S.SIGN_POS, S.SIGN_NEG
NEUTRAL_DARK = "#5A5A5A"            # -2 Delta K_AB bar (the v16b neutral term colour)
NEUTRAL_W = "#7A7E83"               # between blocks of W: white -> this grey
DIRS = ("max", "min")
N_TOP = 40                          # D: connections shown (= the v16b top-40 table; asserted)
ORDER = "strongest_first"           # "strongest_first": A by v desc, then B by |v| desc | "descending": v desc throughout

VARIANTS = {
    "A1": dict(name="amber / bluish green", A="#E69F00", B="#009E73",
               note="Okabe-Ito orange and bluish green (colour-vision-deficiency safe pair)"),
    "A2": dict(name="orange / dark teal", A="#E6862A", B="#00796B",
               note="redder orange and a darker, bluer teal than A1; same warm / cool logic"),
}
# reference colours for the colour-distance report (CIEDE2000): what the assembly hues must stay away from
REF_COLOURS = {"FC higher (red)": "#B24745", "FC lower (blue)": "#4E79A7", "ASD magenta": "#BD4DA3",
               "TD lavender": "#8182BA", "v16b olive (raises q)": "#8C7A1E", "v16b purple (lowers q)": "#5B4FA8"}
DEPTH_TINT = 0.84                   # |v_i| = 0 -> the assembly hue mixed this far toward white
DEPTH_GAMMA = 0.8                   # depth t = (|v_i| / V_REF) ** gamma
W_GAMMA, W_FLOOR = 0.5, 0.10        # W schematic: t = floor + (1 - floor) (|v_i v_j| / max) ** gamma

# assembly names (v16b cartoon titles, DMN written out)
WORDS = {("max", "A"): "right default mode", ("max", "B"): "left default mode + somatomotor",
         ("min", "A"): "salience / control", ("min", "B"): "somatomotor"}

# plain region names: Schaefer-100 sub-labels in words; three parcels named from their MNI centroid
PLAIN_TOKEN = {"PCC": "posterior cingulate", "PFCm": "medial prefrontal", "PFCv": "ventral prefrontal",
               "PFCl": "lateral prefrontal", "PFCd": "dorsal prefrontal", "PFCmp": "medial prefrontal",
               "PFC": "prefrontal", "Temp": "temporal", "TempOccPar": "temporoparietal", "TempOcc": "temporo-occipital",
               "TempPole": "temporal pole", "FrOper": "frontal operculum", "FrOperIns": "frontal operculum",
               "ParOper": "parietal operculum", "Med": "medial frontal", "Par": "parietal", "pCun": "precuneus",
               "pCunPCC": "precuneus", "Cing": "cingulate", "OFC": "orbitofrontal", "FEF": "frontal eye field",
               "PrCv": "ventral precentral", "Post": "posterior parietal", "Ins": "insula"}
PLAIN_NETWORK = {"SomMot": "somatomotor", "Vis": "visual"}
PLAIN_OVERRIDE = {"7Networks_RH_DorsAttn_Post_1": "occipitotemporal",      # MNI (51, -63, 16)
                  "7Networks_LH_Default_PFC_1": "inferior frontal"}         # MNI (-35, 22, -11)
N_LABEL, N_POOL = 2, 6              # labels per assembly, chosen among its N_POOL strongest regions

# ---- page geometry (mm, y from the top)
X_L = 1.0                           # panel letters
HEAD = 3.4                          # title baseline below the letter top
A_Y = 1.0
A_SCH_X, A_SCH_W = 2.5, 44.0        # schematic block
A_MAP_X0 = 50.0                     # first map block (v_max); the v_min block follows
A_MAP_W = 62.0                      # width of one map block (lanes included)
A_MAP_GAP = 2.0
RH = 18.6                           # surface row height (lateral view ~ 26 mm wide)
LANE_GAP = 1.2
B_GAP = 2.4                         # A content -> B letter
B_AX_H = 22.0
C_GAP = 2.2                         # B content -> rule -> C letter
MAT = 37.0                          # C matrix side
BRAIN_W = 33.0                      # D dorsal brain width
LW_E_MAX = 1.7                      # D: edge width of the largest |Delta q_ij| (pt), proportional
NODE_PT2 = 9.0                      # D: node area (pt^2), constant
DFC_LIM_RULE = "max"                # symmetric colour limit: max |Delta FC| rounded up to 0.01

CHECKS: dict = {}
OBM = None                          # tables/fig3_v16/offset_term_by_model.csv, read by collect()


# ====================================================================================== helpers
def check(name, ok, **info):
    CHECKS[name] = dict(ok=bool(ok), **{k: (v if isinstance(v, (int, float, str, bool, list)) else str(v))
                                        for k, v in info.items()})
    if not ok:
        raise AssertionError(f"Figure 3 v17 check failed: {name} {info}")


def it(s: str) -> str:
    return rf"\mathit{{{s}}}"


def rm(s: str) -> str:
    return rf"\mathrm{{{s}}}"


def vdir(dn: str) -> str:
    return rf"${it('v')}_{{{rm(dn)}}}$"


VI = rf"{it('v')}_{{{it('i')}}}"
VJ = rf"{it('v')}_{{{it('j')}}}"
MATH = {
    "dQA": rf"$\Delta {it('Q')}_{{{rm('A')}}}$",
    "dQB": rf"$\Delta {it('Q')}_{{{rm('B')}}}$",
    "m2dK": rf"$-2\Delta {it('K')}_{{{rm('AB')}}}$",
    "dq": rf"$\Delta {it('q')}$",
    "eq": rf"${it('q')} = {it('Q')}_{{{rm('A')}}} + {it('Q')}_{{{rm('B')}}} - 2{it('K')}_{{{rm('AB')}}}$",
    "W": rf"${it('W')} = {it('v')}\,{it('v')}^{{{rm('T')}}}$",
    "vi_pos": rf"${VI} > 0$: assembly A",
    "vi_neg": rf"${VI} < 0$: assembly B",
    "absv": rf"$|{VI}|$",
    "dfc": rf"$\Delta{rm('FC')}$ (ASD $-$ TD)",
    "contrib": rf"Contribution to $\Delta {it('q')}$",
}


def fmt_s(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "−")


def tw(fig, s, fs):
    return F2.tw(fig, s, fs)


def has_script(s: str) -> bool:
    return "$" in s and ("_" in s or "^" in s)


def depth_colour(base, t):
    return S.mix(S.tint(base, DEPTH_TINT), base, float(np.clip(t, 0.0, 1.0)) ** DEPTH_GAMMA)


def fig_line(fig, xs, ys, **kw):
    F2.fig_line(fig, xs, ys, **kw)


def fig_rect(fig, x, y, w, h, **kw):
    F2.fig_rect(fig, x, y, w, h, **kw)


def letter(fig, x, y, k, title):
    """Panel letter (9 pt bold, top at y) and its short title (8 pt bold, 2-5 words, checked)."""
    S.text_mm(fig, x, y, P.letter_text(k), fontsize=PT_LETTER, fontweight="bold", va="top")
    S.text_mm(fig, x + 4.4, y + HEAD - 0.2, title, fontsize=PT_TITLE, fontweight="bold")
    n_words = len(title.split())
    check(f"title_{P.letter_text(k)}_2_to_5_words", 2 <= n_words <= 5, title=title, words=n_words)


def plain_name(label: str) -> str:
    parts = label.split("_")                       # 7Networks, RH, Default, PCC, 2
    hemi = parts[1][0]
    if label in PLAIN_OVERRIDE:
        name = PLAIN_OVERRIDE[label]
    elif len(parts) == 4:
        name = PLAIN_NETWORK.get(parts[2], parts[2])
    else:
        name = PLAIN_TOKEN.get(parts[3], parts[3])
    return f"{hemi} {name}"


# ====================================================================================== data
def collect(tables_dir, roi_csv=None) -> dict:
    """Everything the figure draws, from the v16b inputs (read-only) with checks.  Group-level tables only."""
    CHECKS.clear()
    roi_csv = Path(roi_csv) if roi_csv else PKG_ROOT / "atlas" / "roi_order_schaefer100.csv"
    at, roi = F2.atlas_project(roi_csv)
    T = V16.read_inputs(Path(tables_dir))
    V16.T_PATHS.clear(); V16.T_PATHS.update(T["_paths"])
    V16.CHECKS.clear()
    D = V16.build_data(T, roi, V16.Rows())          # v16b numbers and its data checks
    src = {k: V16.rel(v) for k, v in T["_paths"].items()}
    obm_path = Path(T["_paths"]["offset_term_summary"]).with_name("offset_term_by_model.csv")
    global OBM
    OBM = pd.read_csv(obm_path)                      # per-model offset terms (p3_figure3_v16_step0.py)
    src["offset_term_by_model"] = V16.rel(str(obm_path))
    sm = T["v2_set_membership_nodes"]
    mce = T["mean_C_edges"]
    n = len(sm)
    check("n_regions_100", n == 100, n=n)
    X = dict(at=at, roi=roi, D=D, src=src, sm=sm, n_v16b_checks=len(V16.CHECKS))
    # v16b assembly names, written out
    for (dn, st), w in WORDS.items():
        check(f"names_{dn}_{st}_eq_v16b", FCART.titles()[(dn, st)].replace("DMN", "default mode") == w,
              v16b=FCART.titles()[(dn, st)], here=w)
    i_, j_ = mce.i.to_numpy(int), mce.j.to_numpy(int)
    dfc = mce.delta_fc.to_numpy(float)
    check("dfc_is_v16b_adjusted", abs(dfc.mean() - D["mean_dfc"]) < 1e-15 and len(dfc) == D["n_edges"] == 4950,
          mean=float(dfc.mean()))
    M = np.full((n, n), np.nan)
    M[i_, j_] = dfc
    M[j_, i_] = dfc
    X["dfc_matrix"], X["dfc_edges"] = M, dfc
    # one symmetric colour limit for both framings (raw Delta FC and Delta FC - c): the largest |value|, rounded up
    lim = float(np.ceil(max(np.abs(dfc).max(), np.abs(dfc - dfc.mean()).max()) * 100.0) / 100.0)
    X["dfc_lim"] = lim
    hemi = sm.hemi.to_numpy(str)
    rows_csv = []
    for dn in DIRS:
        v = D[f"v_{dn}"]
        st = D[f"set_{dn}"]
        A = np.nonzero(st == "A")[0]
        B = np.nonzero(st == "B")[0]
        if ORDER == "strongest_first":
            order = np.r_[A[np.argsort(-v[A], kind="stable")], B[np.argsort(-np.abs(v[B]), kind="stable")]]
        else:
            order = np.argsort(-v, kind="stable")
        check(f"{dn}_order_is_permutation", np.array_equal(np.sort(order), np.arange(n)))
        check(f"{dn}_order_A_first", bool((v[order[:len(A)]] > 0).all() and (v[order[len(A):]] < 0).all()))
        X[f"order_{dn}"], X[f"nA_{dn}"] = order, len(A)
        # ---- panel B, raw framing: the v16b assembly terms (mean / min / max over the 15 models)
        terms = D[f"terms_{dn}"]
        dq, dq_lo, dq_hi = D[f"dq_{dn}"]
        s3 = terms["dQ_A"][0] + terms["dQ_B"][0] + terms["m2dK_AB"][0]
        check(f"B_raw_{dn}_terms_sum_to_net", abs(s3 - dq) < 1e-9, sum=s3, net=dq)
        check(f"B_{dn}_net_printed", fmt_s(dq) == {"max": "+0.376", "min": "−0.332"}[dn], net=fmt_s(dq))
        X[f"B_raw_{dn}"] = [("dQ_A", *terms["dQ_A"]), ("dQ_B", *terms["dQ_B"]), ("m2dK_AB", *terms["m2dK_AB"]),
                            ("net", dq, dq_lo, dq_hi)]
        # ---- panel B, relative framing: uniform shift c((sum v)^2 - 1) and the terms of Delta FC - c, per model then
        #      mean / min / max (tables/fig3_v16/offset_term_summary.csv, written by p3_figure3_v16_step0.py)
        o = T["offset_term_summary"].set_index(["direction", "quantity"])
        ob = OBM[OBM.direction == dn]
        check(f"B_rel_{dn}_15_models_same_as_v12", len(ob) == 15 and set(ob.uid) == set(
            T["assembly_terms_by_model"].query("direction == @dn").uid))
        check(f"B_rel_{dn}_c_eq_mean_dfc", np.allclose(ob.c.to_numpy(float), D["mean_dfc"], atol=1e-15, rtol=0))
        rel = {}
        for key, q_ in (("uniform", "offset_total"), ("dQ_A_rel", "dQ_A_offset_removed"),
                        ("dQ_B_rel", "dQ_B_offset_removed"), ("m2dK_AB_rel", "m2dK_AB_offset_removed")):
            x_ = ob[q_].to_numpy(float)
            r_ = o.loc[(dn, q_)]
            check(f"B_rel_{dn}_{key}_summary_eq_by_model", abs(x_.mean() - r_.mean_over_models) < 1e-12
                  and abs(x_.min() - r_.min_over_models) < 1e-12 and abs(x_.max() - r_.max_over_models) < 1e-12)
            rel[key] = (float(r_.mean_over_models), float(r_.min_over_models), float(r_.max_over_models))
        per_model = (ob.offset_total + ob.dQ_A_offset_removed + ob.dQ_B_offset_removed
                     + ob.m2dK_AB_offset_removed).to_numpy(float)
        check(f"B_rel_{dn}_per_model_parts_sum_to_dq", np.abs(per_model - ob.delta_q.to_numpy(float)).max() < 1e-9)
        for t_, q_ in (("dQ_A", "dQ_A"), ("dQ_B", "dQ_B"), ("m2dK_AB", "m2dK_AB")):
            check(f"B_rel_{dn}_{t_}_raw_eq_v12", abs(float(o.loc[(dn, q_)].mean_over_models) - terms[t_][0]) < 1e-9)
        s4 = sum(rel[k][0] for k in rel)
        check(f"B_rel_{dn}_parts_sum_to_net", abs(s4 - dq) < 1e-9, sum=s4, net=dq)
        X[f"B_rel_{dn}"] = [("uniform", *rel["uniform"]), ("dQ_A_rel", *rel["dQ_A_rel"]),
                            ("dQ_B_rel", *rel["dQ_B_rel"]), ("m2dK_AB_rel", *rel["m2dK_AB_rel"]),
                            ("net", dq, dq_lo, dq_hi)]
        for fr, key_src in (("raw", {"net": src["deltaq_summary"]}), ("relative", {"net": src["deltaq_summary"]})):
            for key, m_, lo_, hi_ in X[f"B_{'raw' if fr == 'raw' else 'rel'}_{dn}"]:
                rows_csv.append(dict(
                    pattern=f"v_{dn}", panel="B", framing=fr, quantity=key, value=m_, range_lo=lo_, range_hi=hi_,
                    n_edges=np.nan, weighting="",
                    source=key_src.get(key, src["assembly_terms_summary"] if fr == "raw" else src["offset_term_summary"]),
                    note=("mean over the 15 models; range = min..max over the models; each model's own assemblies"
                          + ("; the net Delta q = sum of the other bars" if key == "net" else "")
                          + ("; c [(sum v)^2 - 1], c = mean Delta FC over the 4,950 connections" if key == "uniform"
                             else "") + ("; from Delta FC - c" if key.endswith("_rel") else ""))))
            parts = X[f"B_{'raw' if fr == 'raw' else 'rel'}_{dn}"][:-1]
            rows_csv.append(dict(pattern=f"v_{dn}", panel="B", framing=fr, quantity="sum_of_parts_minus_net",
                                 value=sum(p_[1] for p_ in parts) - dq, range_lo=np.nan, range_hi=np.nan,
                                 n_edges=np.nan, weighting="", source="computed", note="check: zero up to rounding"))
        # ---- panel C: block means of Delta FC (raw) and of Delta FC - c (relative); average assemblies (signs of
        #      the model-averaged v), i < j pairs
        c0 = D["mean_dfc"]
        vv_cons = np.abs(v[i_] * v[j_])
        W_mean = mce[f"W_unit_mean_{dn}"].to_numpy(float)
        C_mean = mce[f"C_mean_{dn}"].to_numpy(float)
        blocks = {"AA": (st[i_] == "A") & (st[j_] == "A"), "BB": (st[i_] == "B") & (st[j_] == "B"),
                  "AB": st[i_] != st[j_]}
        check(f"C_{dn}_blocks_partition", int(sum(m.sum() for m in blocks.values())) == len(dfc))
        check(f"C_{dn}_block_sums_eq_dq", abs(sum(float(C_mean[m].sum()) for m in blocks.values()) - dq) < 1e-9)
        B_parts = {"raw": {"AA": terms["dQ_A"][0], "BB": terms["dQ_B"][0], "AB": terms["m2dK_AB"][0]},
                   "relative": {"AA": rel["dQ_A_rel"][0], "BB": rel["dQ_B_rel"][0], "AB": rel["m2dK_AB_rel"][0]}}
        for fr, shift in (("raw", 0.0), ("relative", c0)):
            x_e = dfc - shift
            bm = {}
            for b, m in blocks.items():
                unw = float(x_e[m].mean())
                wv = float((vv_cons[m] * x_e[m]).sum() / vv_cons[m].sum())
                wW = float((np.abs(W_mean[m]) * x_e[m]).sum() / np.abs(W_mean[m]).sum())
                csum = float((2.0 * W_mean[m] * x_e[m]).sum())
                bm[b] = dict(n=int(m.sum()), unweighted=unw, weighted_v=wv, weighted_W=wW, block_sum_C=csum)
                for q_, val_, wt_ in (("mean_dFC_unweighted", unw, "none"),
                                      ("mean_dFC_weighted_v", wv, "|v_i v_j|, average v"),
                                      ("mean_dFC_weighted_W", wW, "|mean over models of v_i v_j|"),
                                      ("block_sum_contribution", csum, "2 v_i v_j (model-averaged)")):
                    rows_csv.append(dict(
                        pattern=f"v_{dn}", panel="C", framing=fr, quantity=f"{b}_{q_}", value=val_, range_lo=np.nan,
                        range_hi=np.nan, n_edges=int(m.sum()), weighting=wt_,
                        source=src["mean_C_edges"] + (" + " + src["v2_set_membership_nodes"] if "average" in wt_
                                                      else ""),
                        note=("Delta FC" if fr == "raw" else "Delta FC - c, c = mean Delta FC")
                        + "; average assemblies (signs of the model-averaged v); i < j pairs"
                        + ("; average-assembly analogue of the panel-B term (B uses each model's own assemblies)"
                           if q_ == "block_sum_contribution" else "")))
            X[f"blocks_{fr}_{dn}"] = bm
            # does the unweighted picture agree with B?  Within a block v_i v_j > 0, so a term has the sign of the
            # block's weighted mean; between, v_i v_j < 0, so the between term has the opposite sign
            sgn_B = {"AA": np.sign(B_parts[fr]["AA"]), "BB": np.sign(B_parts[fr]["BB"]), "AB": -np.sign(B_parts[fr]["AB"])}
            w_agree = {b: bool(np.sign(bm[b]["weighted_v"]) == sgn_B[b] and np.sign(bm[b]["weighted_W"]) == sgn_B[b])
                       for b in blocks}
            if fr == "raw":
                for b in blocks:
                    check(f"C_raw_{dn}_{b}_weighted_mean_sign_eq_B", w_agree[b], weighted=bm[b]["weighted_v"])
            agree = {b: bool(np.sign(bm[b]["unweighted"]) == sgn_B[b]) for b in blocks}
            X[f"agree_{fr}_{dn}"] = dict(
                unweighted_sign_agrees_with_B=agree, weighted_sign_agrees_with_B=w_agree,
                order_weighted=sorted(blocks, key=lambda b: bm[b]["weighted_v"]),
                order_unweighted=sorted(blocks, key=lambda b: bm[b]["unweighted"]))
        # ---- panel A labels: N_LABEL strongest regions per assembly with distinct plain names
        labs = []
        for stn in ("A", "B"):
            idx = np.nonzero(st == stn)[0]
            idx = idx[np.argsort(-np.abs(v[idx]), kind="stable")][:N_POOL]
            seen = []
            for k in idx:
                nm = plain_name(str(sm.label.iloc[k]))
                if nm in seen:
                    continue
                seen.append(nm)
                labs.append(dict(node=int(k), set=stn, text=nm, label=str(sm.label.iloc[k]), v=float(v[k]),
                                 rank=int(np.nonzero(idx == k)[0][0]) + 1,
                                 mni=[float(sm.R.iloc[k]), float(sm.A.iloc[k]), float(sm.S.iloc[k])]))
                if len(seen) == N_LABEL:
                    break
        X[f"labels_{dn}"] = labs
        # ---- panel D: the v16b top-40 table
        tt = D[f"top_{dn}"]
        check(f"D_{dn}_top_is_{N_TOP}", len(tt) == N_TOP == D["K"])
        C_all = D[f"C_{dn}"]
        ordr = np.argsort(-np.abs(C_all), kind="stable")[:N_TOP]
        check(f"D_{dn}_top_eq_largest_abs_contribution",
              np.array_equal(np.sort(np.abs(C_all[ordr])), np.sort(np.abs(tt.C_pooled.to_numpy(float)))))
        hp = np.where(hemi[tt.i.to_numpy(int)] == hemi[tt.j.to_numpy(int)],
                      np.where(hemi[tt.i.to_numpy(int)] == "LH", "LL", "RR"), "LR")
        check(f"D_{dn}_hemisphere_pairs_eq_table", np.array_equal(hp, tt.hemisphere_pair.to_numpy(str)))
        X[f"D_{dn}"] = dict(n_between=int((tt.set_relation == "between").sum()),
                            n_within=int((tt.set_relation == "within").sum()),
                            n_lower=int((tt.delta_fc_pooled < 0).sum()), n_higher=int((tt.delta_fc_pooled > 0).sum()),
                            n_cross_midline=int((hp == "LR").sum()),
                            n_cross_midline_lower=int(((hp == "LR") & (tt.delta_fc_pooled.to_numpy(float) < 0)).sum()),
                            share_abs=float(D[f"share_abs_{dn}"]),
                            max_abs=float(tt.C_pooled.abs().max()), min_abs=float(tt.C_pooled.abs().min()))
    X["csv"] = pd.DataFrame(rows_csv)
    X["cscale"] = float(max(D[f"top_{dn}"].C_pooled.abs().max() for dn in DIRS))
    X["v_ref"] = float(max(np.abs(D["v_max"]).max(), np.abs(D["v_min"]).max()))
    return X


# ====================================================================================== surfaces
def map_rgba(v, pal, v_ref):
    rgba = np.ones((len(v), 4))
    for k, x in enumerate(v):
        rgba[k, :3] = to_rgb(depth_colour(pal["A"] if x > 0 else pal["B"], abs(x) / v_ref))
    return rgba


VIEW_ROWS = (("L_lateral", "R_lateral"), ("L_medial", "R_medial"))


def _codes(n=100):
    """Distinct parcel colours for the look-up render (grid in RGB, away from the medial-wall grey)."""
    vals = np.array([24, 72, 120, 168, 216])
    grid = np.array(list(itertools.product(vals, vals, vals)))
    wall = np.rint(np.array(to_rgb(S.MEDIAL_WALL)) * 255)
    grid = grid[np.abs(grid - wall).max(axis=1) > 30]
    rng = np.random.default_rng(20261117)
    return grid[rng.permutation(len(grid))[:n]].astype(float)


def parcel_anchors(views=("L_lateral", "R_lateral", "L_medial", "R_medial")):
    """For every (view, parcel): visible area (px) and the most interior visible pixel, from a flat render with one
    colour per parcel on the same surfaces and views as the maps (same crops: asserted by the caller)."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    codes = _codes()
    rgba = np.c_[codes / 255.0, np.ones(len(codes))]
    imgs = BS.render_rgba(rgba, renderer="mpl", lighting=False)
    tree = cKDTree(codes)
    out, shapes = {}, {}
    for vw in views:
        img = imgs[vw]
        shapes[vw] = img.shape[:2]
        d, k = tree.query(img[..., :3].reshape(-1, 3).astype(float))
        lab = np.where((d <= 2.0) & (img[..., 3].reshape(-1) > 127), k, -1).reshape(img.shape[:2])
        for p in range(len(codes)):
            m = ndi.binary_erosion(lab == p, iterations=2)
            if not m.any():
                continue
            cc, nc = ndi.label(m)
            sizes = ndi.sum(m, cc, range(1, nc + 1))
            big = cc == (1 + int(np.argmax(sizes)))
            dt = ndi.distance_transform_edt(big)
            r, c = np.unravel_index(int(np.argmax(dt)), dt.shape)
            out[(vw, p)] = dict(area_px=int(big.sum()), r=int(r), c=int(c), depth_px=float(dt.max()))
    return out, shapes


def place_maps(fig, imgs, x, y, rh, gap=0.6, rgap=0.6):
    boxes = {}
    yy = y
    for r, row in enumerate(VIEW_ROWS):
        xx = x
        for vw in row:
            img = imgs[vw]
            w = rh * img.shape[1] / img.shape[0]
            BS.place_native(fig, img, xx, yy, w, rh, dpi=DPI)
            boxes[vw] = (xx, yy, w, rh, r)
            xx += w + gap
        yy += rh + rgap
    return boxes, yy - rgap


def maps_width(imgs, rh, gap=0.6):
    return max(sum(rh * imgs[vw].shape[1] / imgs[vw].shape[0] for vw in row) + gap for row in VIEW_ROWS)


def plan_labels(fig, items, boxes, anchors, shapes, lane_lo, lane_hi, lane_y, fs=PT_TICK):
    """Choose a view per label (front-most area >= 35 % of its best view), pack each lane (top = lateral row,
    bottom = medial row) and keep the combination with the shortest leaders and no crossing."""
    opts = []
    for it_ in items:
        areas = {vw: anchors.get((vw, it_["node"]), {}).get("area_px", 0) for vw in boxes}
        best = max(areas.values())
        check(f"label_{it_['label']}_visible", best > 0, label=it_["label"])
        cand = []
        for vw, a in sorted(areas.items(), key=lambda t: -t[1]):
            if a <= 0 or a < 0.35 * best:
                continue
            an = anchors[(vw, it_["node"])]
            x, y, w, h, r = boxes[vw]
            Hp, Wp = shapes[vw]
            cand.append((vw, "top" if r == 0 else "bottom",
                         (x + (an["c"] + 0.5) / Wp * w, y + (an["r"] + 0.5) / Hp * h), a))
        opts.append(cand)
    widths = [tw(fig, it_["text"], fs) for it_ in items]
    best = None
    for combo in itertools.product(*[range(len(o)) for o in opts]):
        lanes = {"top": [], "bottom": []}
        for k, ci in enumerate(combo):
            lanes[opts[k][ci][1]].append(k)
        place, ok = {}, True
        for ln, ks in lanes.items():
            ks = sorted(ks, key=lambda k: opts[k][combo[k]][2][0])
            lefts = RG._pack([opts[k][combo[k]][2][0] for k in ks], [widths[k] for k in ks], lane_lo, lane_hi,
                             LANE_GAP)
            if lefts is None:
                ok = False
                break
            for k, l_ in zip(ks, lefts):
                place[k] = (ln, l_)
        if not ok:
            continue
        segs, cost = [], 0.0
        for k in range(len(items)):
            ln, l_ = place[k]
            ax_, ay_ = opts[k][combo[k]][2]
            lx = float(np.clip(ax_, l_ + 0.8, l_ + widths[k] - 0.8))
            ly = lane_y[ln] + (0.75 if ln == "top" else -2.15)
            segs.append(((lx, ly), (ax_, ay_)))
            cost += float(np.hypot(ax_ - lx, ay_ - ly)) + 1.5 * abs(ax_ - lx) - 1e-4 * opts[k][combo[k]][3]
        n_cross = sum(FCART._segments_cross(*segs[a], *segs[b]) for a, b in itertools.combinations(range(len(segs)), 2))
        cost += 200.0 * n_cross
        if best is None or cost < best["cost"]:
            best = dict(cost=cost, n_cross=int(n_cross), place=dict(place), segs=list(segs),
                        views=[opts[k][combo[k]][0] for k in range(len(items))], widths=widths)
    if best is None:
        raise RuntimeError("region labels do not fit in the two lanes")
    return best


def draw_labels(fig, items, plan, lane_y, fs=PT_TICK):
    for k, it_ in enumerate(items):
        ln, l_ = plan["place"][k]
        S.text_mm(fig, l_, lane_y[ln], it_["text"], fontsize=fs, color=S.INK)
        (lx, ly), (ax_, ay_) = plan["segs"][k]
        fig_line(fig, [lx, ax_], [ly, ay_], color=S.INK, lw=0.4, solid_capstyle="butt")
        F2.key_marker(fig, ax_, ay_, marker="o", ms=1.7, mfc=S.INK, mec="white", mew=0.3)


def draw_map_block(fig, x0, y0, width, dn, X, pal, imgs, anchors, shapes, log):
    """Title, assembly names, 2 x 2 surface views (L / R lateral above L / R medial) with labelled regions."""
    S.text_mm(fig, x0, y0 + 3.0, vdir(dn), fontsize=PT_TITLE)
    yk = y0 + 6.6
    for n, stn in enumerate(("A", "B")):
        yy = yk + n * 3.3
        fig_rect(fig, x0 + 0.2, yy - 1.75, 2.4, 1.8, facecolor=pal[stn], edgecolor="none")
        S.text_mm(fig, x0 + 3.4, yy, f"{stn}: {WORDS[(dn, stn)]}", fontsize=PT_LAB)
    w_maps = maps_width(imgs, RH)
    mx = x0 + (width - w_maps) / 2.0
    lane_top = yk + 3.3 + 3.9                   # baseline of the top lane
    my = lane_top + 1.3
    boxes, mb = place_maps(fig, imgs, mx, my, RH)
    lane_bot = mb + 2.9
    for row, vw_l, vw_r in ((0, "L_lateral", "R_lateral"), (1, "L_medial", "R_medial")):
        yc = boxes[vw_l][1] + RH / 2.0 + 0.9
        S.text_mm(fig, boxes[vw_l][0] - 0.5, yc, "L", fontsize=PT_TICK, color=S.MUTED, ha="right")
        S.text_mm(fig, boxes[vw_r][0] + boxes[vw_r][2] + 0.5, yc, "R", fontsize=PT_TICK, color=S.MUTED)
    items = X[f"labels_{dn}"]
    lane_y = {"top": lane_top, "bottom": lane_bot}
    plan = plan_labels(fig, items, boxes, anchors, shapes, x0, x0 + width, lane_y)
    check(f"A_{dn}_label_leaders_do_not_cross", plan["n_cross"] == 0, n=plan["n_cross"])
    draw_labels(fig, items, plan, lane_y)
    log[f"A_maps_{dn}"] = dict(block=[round(x0, 2), round(y0, 2), round(width, 2)], maps_xy=[round(mx, 2), round(my, 2)],
                               maps_w=round(w_maps, 2), labels=[dict(text=i_["text"], node=i_["node"] + 1,
                                                                     label=i_["label"], view=vw, mni=i_["mni"])
                                                                for i_, vw in zip(items, plan["views"])])
    return lane_bot + 1.0


DK_W, DK_H, DK_GAP = 15.0, 1.8, 0.5        # depth key: ramp width / height / gap between the A and B ramps (mm)


def depth_key(fig, x_right, y, pal, v_ref):
    """|v_i| key of the maps: the A ramp above the B ramp (one scale for both patterns), ticks 0 / 0.1 / 0.2 under
    the B ramp; right edge at x_right, top at y.  Returns (left edge, bottom)."""
    x1 = x_right - DK_W
    for n, stn in enumerate(("A", "B")):
        yy = y + n * (DK_H + DK_GAP)
        ts = np.linspace(0.0, 1.0, 256)
        row = np.array([to_rgb(depth_colour(pal[stn], t)) for t in ts])[None, :, :]
        ax = S.ax_mm(fig, x1, yy, DK_W, DK_H)
        ax.imshow(row, aspect="auto", extent=(0, v_ref, 0, 1), interpolation="bilinear")
        ax.set_xlim(0, v_ref)
        ax.set_yticks([])
        if n == 0:
            ax.set_xticks([])
        else:
            ax.set_xticks([0.0, 0.1, 0.2])
            ax.set_xticklabels(["0", "0.1", "0.2"])
            ax.tick_params(axis="x", labelsize=PT_TICK, length=1.0, width=S.LW_TICK, pad=0.6)
        for sd in ("top", "right", "left", "bottom"):
            ax.spines[sd].set_visible(n == 1 and sd == "bottom")
        ax.spines["bottom"].set_linewidth(S.LW_TICK)
        S.text_mm(fig, x1 - 0.7, yy + DK_H / 2.0 + 0.8, stn, fontsize=PT_TICK, ha="right", color=S.MUTED)
    lab_x = x1 - 0.7 - tw(fig, "A", PT_TICK) - 1.4
    S.text_mm(fig, lab_x, y + DK_H + DK_GAP / 2.0 + 1.1, MATH["absv"], fontsize=PT_MATH, ha="right")
    return lab_x - tw(fig, MATH["absv"], PT_MATH), y + 2 * DK_H + DK_GAP + 3.0


def colour_report():
    """CIEDE2000 distances of every assembly hue to the reference colours and between the two hues of a pair, in
    normal vision and with simulated deuteranopia (Machado et al. 2009, severity 1)."""
    from skimage.color import rgb2lab, deltaE_ciede2000
    deut = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])

    def lab(rgb):
        return rgb2lab(np.asarray(rgb, float)[None, None, :])[0, 0]

    def sim(h):
        c = np.asarray(to_rgb(h))
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        o = np.clip(deut @ lin, 0, 1)
        return np.where(o <= 0.0031308, 12.92 * o, 1.055 * o ** (1 / 2.4) - 0.055)

    def de(a, b, cvd=False):
        ra, rb = (sim(a), sim(b)) if cvd else (to_rgb(a), to_rgb(b))
        return round(float(deltaE_ciede2000(lab(ra), lab(rb))), 1)
    out = {}
    for k, p in VARIANTS.items():
        out[k] = dict(A=p["A"], B=p["B"], A_vs_B=de(p["A"], p["B"]), A_vs_B_deuteranopia=de(p["A"], p["B"], True),
                      A_vs_ref={n: de(p["A"], h) for n, h in REF_COLOURS.items()},
                      B_vs_ref={n: de(p["B"], h) for n, h in REF_COLOURS.items()},
                      B_vs_FC_lower_deuteranopia=de(p["B"], FC_LOWER, True),
                      A_vs_FC_higher_deuteranopia=de(p["A"], FC_HIGHER, True))
    out["A1_vs_A2"] = dict(A=de(VARIANTS["A1"]["A"], VARIANTS["A2"]["A"]), B=de(VARIANTS["A1"]["B"], VARIANTS["A2"]["B"]))
    return out


# ====================================================================================== A, left: schematic
def w_colour(base, t):
    return S.mix("#FFFFFF", base, W_FLOOR + (1.0 - W_FLOOR) * float(np.clip(t, 0, 1)) ** W_GAMMA)


def draw_schematic(fig, x0, y0, width, X, pal, dn="max"):
    """Strip of the sorted weights above W = v v^T in the same order (v_max as the example)."""
    D = X["D"]
    order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
    v = D[f"v_{dn}"][order]
    n = len(v)
    S.text_mm(fig, x0, y0 + 3.0, "Example: " + vdir(dn), fontsize=PT_TITLE)
    mx_l = x0 + 5.6                                 # matrix left (room for the rotated W label and A / B letters)
    size = width - (mx_l - x0) - 0.6
    # strip
    y_la = y0 + 7.4                                 # label above the strip (A)
    sy, sh = y0 + 8.3, 7.0
    ax = S.ax_mm(fig, mx_l, sy, size, sh)
    cols = [pal["A"] if x > 0 else pal["B"] for x in v]
    vl = float(np.abs(v).max()) * 1.04
    ax.bar(np.arange(n), v, width=1.0, color=cols, linewidth=0, align="center")
    ax.axhline(0.0, color=S.INK, lw=0.4)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-vl, vl)
    ax.axis("off")
    S.text_mm(fig, mx_l, y_la, MATH["vi_pos"], fontsize=PT_MATH)
    y_lb = sy + sh + 2.6
    S.text_mm(fig, mx_l + size, y_lb, MATH["vi_neg"], fontsize=PT_MATH, ha="right")
    # W
    my = y_lb + 1.6
    W = np.outer(v, v)
    wmax = float(np.abs(W).max())
    img = np.zeros((n, n, 3))
    lut = {}
    for a in range(n):
        for b in range(n):
            ia, ib = a < nA, b < nA
            base = pal["A"] if (ia and ib) else (pal["B"] if (not ia and not ib) else NEUTRAL_W)
            t = abs(W[a, b]) / wmax
            key = (base, round(t, 3))
            if key not in lut:
                lut[key] = to_rgb(w_colour(base, t))
            img[a, b] = lut[key]
    axm = S.ax_mm(fig, mx_l, my, size, size)
    axm.imshow(img, interpolation="nearest", extent=(0, n, n, 0))
    for p_ in (nA,):
        axm.axhline(p_, color=S.INK, lw=0.5)
        axm.axvline(p_, color=S.INK, lw=0.5)
    axm.set_xlim(0, n); axm.set_ylim(n, 0)
    axm.set_xticks([]); axm.set_yticks([])
    for sp in axm.spines.values():
        sp.set_linewidth(0.4); sp.set_edgecolor(S.INK)
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    k_mm = size / n
    for (r0, r1), (c0, c1), mark in (((0, nA), (0, nA), "+"), ((nA, n), (nA, n), "+"),
                                      ((0, nA), (nA, n), "−"), ((nA, n), (0, nA), "−")):
        cx = mx_l + (c0 + c1) / 2.0 * k_mm
        cy = my + (r0 + r1) / 2.0 * k_mm
        S.text_mm(fig, cx, cy + 1.6, mark, fontsize=11.0, fontweight="bold", ha="center", color=S.INK,
                  path_effects=halo, gid="W_sign_mark")
    for stn, (r0, r1) in (("A", (0, nA)), ("B", (nA, n))):
        S.text_mm(fig, mx_l - 0.8, my + (r0 + r1) / 2.0 * k_mm + 1.0, stn, fontsize=PT_LAB, ha="right",
                  fontweight="bold", color=S.shade(pal[stn], 0.25))
    S.rot_text_mm(fig, x0 + 0.9, my + size / 2.0, MATH["W"], fontsize=PT_MATH)
    return my + size, dict(strip=[round(mx_l, 2), round(sy, 2), round(size, 2), sh],
                           matrix=[round(mx_l, 2), round(my, 2), round(size, 2)], wmax=wmax, nA=int(nA))


# ====================================================================================== B: assembly terms
TILDE = {k: rf"\tilde{{{it(k)}}}" for k in ("Q", "K")}
B_WORDS = {"dQ_A": "Within A", "dQ_B": "Within B", "m2dK_AB": "Between A and B", "net": "Net",
           "uniform": "Uniform shift", "dQ_A_rel": "Within A", "dQ_B_rel": "Within B", "m2dK_AB_rel": "Between A and B"}
B_SYM = {"dQ_A": MATH["dQA"], "dQ_B": MATH["dQB"], "m2dK_AB": MATH["m2dK"], "net": MATH["dq"],
         "uniform": rf"${it('c')}\,[(\Sigma_{{{it('i')}}}\,{VI})^{{2}} - 1]$",
         "dQ_A_rel": rf"$\Delta {TILDE['Q']}_{{{rm('A')}}}$", "dQ_B_rel": rf"$\Delta {TILDE['Q']}_{{{rm('B')}}}$",
         "m2dK_AB_rel": rf"$-2\Delta {TILDE['K']}_{{{rm('AB')}}}$"}
FRAMING = {
    "raw": dict(label="raw", B_key="B_raw", shift=False, cbar=MATH["dfc"],
                note=None),
    "relative": dict(label="relative to the average difference", B_key="B_rel", shift=True,
                     cbar=rf"$\Delta{rm('FC')}$ relative to the mean",
                     note=rf"$\Delta{TILDE['Q']}$, $\Delta{TILDE['K']}$: from $\Delta{rm('FC')}_{{{it('ij')}}} - "
                          rf"{it('c')}$;  ${it('c')}$: mean $\Delta{rm('FC')}$"),
}


def bar_style(key, pal):
    """(face, edge, edge width, hatch) of a panel-B bar: assembly hues for the within terms, neutral dark grey for the
    between term, white + black outline for the net, white hatched for the uniform shift (no new colour)."""
    k = key.replace("_rel", "")
    if k == "dQ_A":
        return pal["A"], "none", 0.0, None
    if k == "dQ_B":
        return pal["B"], "none", 0.0, None
    if k == "m2dK_AB":
        return NEUTRAL_DARK, "none", 0.0, None
    if k == "uniform":
        return "white", S.INK, 0.5, "//////"
    return "white", S.INK, 0.7, None


def draw_terms(fig, x, y, w, bars, dn, pal, ylim, ylabel=True):
    """One pattern's assembly-level bars: `bars` = [(key, mean, lo, hi), ...]; returns (bottom, printed values)."""
    ax_off = 11.0
    S.text_mm(fig, x + ax_off, y + 3.0, vdir(dn), fontsize=PT_TITLE)
    ax_x, ax_y = x + ax_off, y + 5.0
    ax_w = w - ax_off
    nb = len(bars)
    ax = S.ax_mm(fig, ax_x, ax_y, ax_w, B_AX_H)
    ax.set_xlim(-0.6, nb - 0.4)
    ax.set_ylim(*ylim)
    ax.axhline(0.0, color=S.INK, lw=S.LW_TICK, zorder=4)
    off = 0.8 / (B_AX_H / (ylim[1] - ylim[0]))
    printed = []
    for k, (key, m_, lo_, hi_) in enumerate(bars):
        face, edge, lw_, hatch = bar_style(key, pal)
        ax.bar(k, m_, width=0.56, color=face, edgecolor=edge, lw=lw_, hatch=hatch, zorder=2)
        ax.plot([k, k], [lo_, hi_], color=S.INK, lw=0.5, zorder=3, solid_capstyle="butt")
        s_ = fmt_s(m_)
        if m_ >= 0:
            ax.text(k, max(m_, hi_) + off, s_, ha="center", va="bottom", fontsize=PT_TICK, color=S.INK)
        else:
            ax.text(k, min(m_, lo_) - off, s_, ha="center", va="top", fontsize=PT_TICK, color=S.INK)
        printed.append(s_)
    ticks = [t for t in (-0.25, 0.0, 0.25, 0.5) if ylim[0] <= t <= ylim[1]]
    ax.set_yticks(ticks)
    ax.set_yticklabels([fmt_s(t, 2) if t else "0" for t in ticks])
    ax.set_xticks([])
    F2.clean_axis(ax, keep=("left",))
    if ylabel:
        S.rot_text_mm(fig, x + 1.8, ax_y + B_AX_H / 2.0, MATH["contrib"], fontsize=PT_MATH)

    def xmm(k):
        return ax_x + (k + 0.6) / nb * ax_w
    y1 = ax_y + B_AX_H + 2.9
    for k, (key, *_r) in enumerate(bars):
        S.text_mm(fig, xmm(k), y1, B_WORDS[key], fontsize=PT_TICK, ha="center")
        S.text_mm(fig, xmm(k), y1 + 3.4, B_SYM[key], fontsize=PT_MATH, ha="center")
    return y1 + 4.4, printed


# ====================================================================================== C: Delta FC matrices
def draw_dfc(fig, x, y, size, X, dn, pal, cmap, lim, shift=0.0):
    """Delta FC - shift (shift 0: raw; shift c: relative to the mean) in the assembly order of panel A."""
    order, nA = X[f"order_{dn}"], X[f"nA_{dn}"]
    M = X["dfc_matrix"][np.ix_(order, order)] - shift
    n = len(order)
    S.text_mm(fig, x + size / 2.0, y + 3.0, vdir(dn), fontsize=PT_TITLE, ha="center")
    band = 1.3
    my = y + 4.8 + band + 0.3
    mx = x + band + 0.3 + 2.4
    ax = S.ax_mm(fig, mx, my, size, size)
    cm = cmap.copy()
    cm.set_bad("#FFFFFF")
    ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=-lim, vmax=lim, interpolation="nearest", extent=(0, n, n, 0))
    for p_ in (nA,):
        ax.axhline(p_, color=S.INK, lw=0.5)
        ax.axvline(p_, color=S.INK, lw=0.5)
    ax.set_xlim(0, n); ax.set_ylim(n, 0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_edgecolor(S.INK)
    k_mm = size / n
    for stn, (a0, a1) in (("A", (0, nA)), ("B", (nA, n))):
        fig_rect(fig, mx + a0 * k_mm, my - band - 0.3, (a1 - a0) * k_mm, band, facecolor=pal[stn], edgecolor="none")
        fig_rect(fig, mx - band - 0.3, my + a0 * k_mm, band, (a1 - a0) * k_mm, facecolor=pal[stn], edgecolor="none")
        S.text_mm(fig, mx - band - 0.9, my + (a0 + a1) / 2.0 * k_mm + 1.0, stn, fontsize=PT_LAB, ha="right",
                  fontweight="bold", color=S.shade(pal[stn], 0.25))
    return my + size, dict(matrix=[round(mx, 2), round(my, 2), size], nA=int(nA))


# ====================================================================================== D: dorsal brains
def draw_top(fig, x, y, w, X, dn, pal, xy, lr=True):
    D = X["D"]
    h = w * G.view_aspect("dorsal")
    S.text_mm(fig, x + w / 2.0, y + 3.0, vdir(dn), fontsize=PT_TITLE, ha="center")
    by = y + 4.4
    ax = S.ax_mm(fig, x, by, w, h)
    G.draw_outline(ax, "dorsal", scale=w / 40.0)
    G.frame_view(ax, "dorsal", (w, h))
    rows = D[f"top_{dn}"]
    rows = rows.iloc[np.argsort(rows.C_pooled.abs().to_numpy(), kind="stable")]
    cs = X["cscale"]
    lws = []
    for r in rows.itertuples():
        i, j = int(r.i), int(r.j)
        lw = LW_E_MAX * abs(float(r.C_pooled)) / cs
        lws.append(lw)
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=FC_HIGHER if r.delta_fc_pooled > 0 else FC_LOWER,
                lw=lw, alpha=0.9, solid_capstyle="round", zorder=4, clip_on=False)
    act = np.unique(np.r_[rows.i.to_numpy(int), rows.j.to_numpy(int)])
    st = D[f"set_{dn}"]
    ax.scatter(xy[act, 0], xy[act, 1], s=NODE_PT2 * (w / 33.0) ** 2, c=[pal[st[k]] for k in act],
               edgecolors=S.INK, linewidths=0.4, zorder=6, clip_on=False)
    if lr:
        S.text_mm(fig, x + 0.4, by + 3.0, "L", fontsize=PT_TICK, color=S.MUTED)
        S.text_mm(fig, x + w - 0.4, by + 3.0, "R", fontsize=PT_TICK, color=S.MUTED, ha="right")
    check(f"D_{dn}_edges_drawn_eq_{N_TOP}", len(rows) == N_TOP)
    return by + h, dict(n_edges=len(rows), n_nodes=int(len(act)), lw_pt=[round(min(lws), 3), round(max(lws), 3)])


# ====================================================================================== page
OUTPUTS = {                          # stem: (framing of B and C, colour pair)
    "Figure3_draftA1": ("raw", "A1"),
    "Figure3_draftA2": ("relative", "A2"),
    "Figure3_draftA2_pair1": ("relative", "A1"),
}


def draw_variant(X, stem, framing, pair, figures_dir, cache_dir, log=print, formats=("png", "pdf")):
    """One version of the figure (framing of panels B and C x colour pair); returns a report dict."""
    t0 = time.time()
    key = stem
    pal = VARIANTS[pair]
    FR = FRAMING[framing]
    set_render_cache(cache_dir)
    D = X["D"]
    # ---- surfaces (cached) and the parcel look-up
    imgs = {dn: BS.render_rgba(map_rgba(D[f"v_{dn}"], pal, X["v_ref"]), renderer="mpl") for dn in DIRS}
    if "anchors" not in X:
        X["anchors"], X["anchor_shapes"] = parcel_anchors()
    for dn in DIRS:
        for vw, shp in X["anchor_shapes"].items():
            check(f"{key}_{dn}_{vw}_lookup_geometry_eq_map", imgs[dn][vw].shape[:2] == shp)
    # ---- page height from the content
    a_h = 4.4 + 6.6 + 3.3 + 3.9 + 1.3 + 2 * RH + 0.6 + 2.9 + 1.0
    b_y = A_Y + a_h + B_GAP
    b_h = 4.4 + 5.0 + B_AX_H + 2.9 + 4.4 + 1.0
    rule_y = b_y + b_h + C_GAP
    c_y = rule_y + C_GAP
    c_h = 4.4 + 4.8 + 1.6 + MAT
    d_h = 4.4 + 4.4 + BRAIN_W * G.view_aspect("dorsal") + 6.0
    H = float(np.ceil(c_y + max(c_h, d_h) + 1.5))
    check(f"{key}_page_height_le_aim", H <= H_AIM, H=H)
    fig = S.new_figure(W_PAGE, H)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.default": "regular"})
    _mathtext.SHRINK_FACTOR = SCRIPT_SHRINK
    _mathtext.GROW_FACTOR = 1.0 / SCRIPT_SHRINK
    SC0.arial_math_metrics()
    rep = dict(stem=stem, framing=framing, pair=pair, pair_name=pal["name"],
               colours=dict(assembly_A=pal["A"], assembly_B=pal["B"], fc_higher=FC_HIGHER, fc_lower=FC_LOWER,
                            between_W=NEUTRAL_W, between_term=NEUTRAL_DARK))
    # ================================================================ A
    letter(fig, X_L, A_Y, 0, "From pattern to assemblies")
    dk_left, dk_bottom = depth_key(fig, W_PAGE - 1.2, A_Y + 1.0, pal, X["v_ref"])
    rep["A_depth_key"] = dict(left=round(dk_left, 2), bottom=round(dk_bottom, 2))
    ya = A_Y + 4.4
    sch_bottom, rep["A_schematic"] = draw_schematic(fig, A_SCH_X, ya, A_SCH_W, X, pal, "max")
    bottoms = [sch_bottom]
    for n, dn in enumerate(DIRS):
        x0 = A_MAP_X0 + n * (A_MAP_W + A_MAP_GAP)
        bottoms.append(draw_map_block(fig, x0, ya, A_MAP_W, dn, X, pal, imgs[dn], X["anchors"], X["anchor_shapes"],
                                      rep))
    a_end = max(bottoms)
    check(f"{key}_A_fits", a_end <= b_y - 0.8, a_end=round(a_end, 2), b_y=round(b_y, 2))
    # ================================================================ B
    letter(fig, X_L, b_y, 1, "Assembly-level summary")
    eq_x = 60.0
    S.text_mm(fig, eq_x, b_y + HEAD - 0.2, MATH["eq"], fontsize=PT_LAB)
    if FR["note"]:
        S.text_mm(fig, eq_x + tw(fig, MATH["eq"], PT_LAB) + 6.0, b_y + HEAD - 0.2, FR["note"], fontsize=PT_MATH,
                  color=S.MUTED)
    vals = []                                    # one y range for every framing: the drafts compare on one scale
    for fr in FRAMING.values():
        for dn in DIRS:
            for _, m_, lo_, hi_ in X[f"{fr['B_key']}_{dn}"]:
                vals += [m_, lo_, hi_]
    pad = 0.17
    ylim = (float(np.floor((min(vals + [0]) - pad) / 0.05) * 0.05), float(np.ceil((max(vals + [0]) + pad) / 0.05) * 0.05))
    bw = (W_PAGE - 4.0) / 2.0
    printed_B = {}
    b_end = []
    for n, dn in enumerate(DIRS):
        yb, printed_B[dn] = draw_terms(fig, 2.0 + n * (bw + 2.0), b_y + 4.4, bw - 2.0, X[f"{FR['B_key']}_{dn}"], dn,
                                       pal, ylim, ylabel=(n == 0))
        b_end.append(yb)
    check(f"{key}_B_fits", max(b_end) <= rule_y - 0.6, b_end=round(max(b_end), 2), rule=round(rule_y, 2))
    rep["B"] = dict(ylim=list(ylim), printed=printed_B,
                    bars={dn: [(k_, m_, lo_, hi_) for k_, m_, lo_, hi_ in X[f"{FR['B_key']}_{dn}"]] for dn in DIRS})
    # ---- band separator: abstract (A, B) above, actual FC (C, D) below
    fig_line(fig, [X_L, W_PAGE - 1.0], [rule_y, rule_y], color=S.RULE, lw=0.6)
    # ================================================================ C
    letter(fig, X_L, c_y, 2, "FC difference by assembly")
    lim = X["dfc_lim"]
    shift = X["D"]["mean_dfc"] if FR["shift"] else 0.0
    cmap = S.get_cmap("signed")
    cx0 = 2.0
    c_end = []
    rep["C"] = {}
    for n, dn in enumerate(DIRS):
        yb, rep["C"][dn] = draw_dfc(fig, cx0 + n * (MAT + 7.0), c_y + 4.4, MAT, X, dn, pal, cmap, lim, shift=shift)
        c_end.append(yb)
    cb_x = cx0 + 2 * (MAT + 7.0) - 2.6
    cb_y = c_y + 4.4 + 4.8 + 1.6
    cb = S.vcolorbar(fig, cb_x, cb_y, 1.4, MAT, cmap, -lim, lim, ticks=[-lim, 0.0, lim],
                     ticklabels=[fmt_s(-lim, 2), "0", fmt_s(lim, 2)], label=None)
    cb.ax.tick_params(labelsize=PT_TICK)
    S.rot_text_mm(fig, cb_x + 1.4 + 1.2 + tw(fig, fmt_s(-lim, 2), PT_TICK) + 2.0, cb_y + MAT / 2.0, FR["cbar"],
                  fontsize=PT_MATH)
    rep["C"].update(lim=lim, shift=shift, colourbar_label=FR["cbar"])
    c_right = cb_x + 1.4 + 1.2 + tw(fig, fmt_s(-lim, 2), PT_TICK) + 2.0 + 1.6
    # ================================================================ D
    d_x = max(c_right + 3.0, 106.0)
    letter(fig, d_x - 4.4, c_y, 3, "Largest contributions")
    xy = G.project(X["at"].xyz, "dorsal")
    gap = (W_PAGE - 1.0 - d_x - 2 * BRAIN_W)
    check(f"{key}_D_fits_width", gap >= 1.0, gap=round(gap, 2))
    d_end = []
    rep["D"] = {}
    for n, dn in enumerate(DIRS):
        bx = d_x + n * (BRAIN_W + gap)
        yb, rep["D"][dn] = draw_top(fig, bx, c_y + 4.4, BRAIN_W, X, dn, pal, xy)
        d_end.append(yb)
    yk = max(d_end) + 2.6
    k = F2.KeyRow(fig, fontsize=PT_LAB)
    k.add("line", "FC higher in ASD", gap=4.0, style=dict(color=FC_HIGHER, lw=1.2))
    k.add("line", "FC lower in ASD", gap=0.0, style=dict(color=FC_LOWER, lw=1.2))
    kw_ = k.width()
    k_right, k_out = k.draw(d_x + (W_PAGE - 1.0 - d_x - kw_) / 2.0, yk)
    check(f"{key}_D_key_inside", k_right <= W_PAGE - 0.8, right=round(k_right, 2))
    content_bottom = max(max(c_end), yk + 1.2)
    check(f"{key}_content_inside_page", content_bottom <= H - 0.5, bottom=round(content_bottom, 2), H=H)
    # ---- checks of the drawn page
    lay = S.layout_check(fig)
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    eff = []
    for t in texts:
        fs_ = t.get_fontsize()
        eff.append(fs_ * SCRIPT_SHRINK if has_script(t.get_text()) else fs_)
    lay["min_font_pt"] = float(min(t.get_fontsize() for t in texts))
    lay["min_script_pt"] = float(min(eff))
    lay["below_6pt"] = sorted({t.get_text().strip()[:40] for t, e in zip(texts, eff) if e < PT_MIN - 1e-6})
    check(f"{key}_no_text_below_6pt", not lay["below_6pt"], below=lay["below_6pt"][:5])
    check(f"{key}_no_text_overlap_offcanvas", not lay["overlaps"] and not lay["offcanvas"],
          overlaps=lay["overlaps"][:6], offcanvas=lay["offcanvas"][:6])
    lay["text_over_images"] = text_over_images(fig)
    paths = S.save(fig, Path(figures_dir) / stem, formats=formats, dpi=DPI)
    plt.close(fig)
    rep.update(page_mm=[W_PAGE, H], content_bottom_mm=round(content_bottom, 2), band_rule_mm=round(rule_y, 2),
               layout=lay, paths=paths, seconds=round(time.time() - t0, 1), D_key=k_out)
    log(f"  {key}: page {W_PAGE} x {H} mm, min font {lay['min_font_pt']} pt (scripts {lay['min_script_pt']:.2f} pt), "
        f"{round(time.time() - t0, 1)} s")
    return rep


def text_over_images(fig):
    """Text boxes that overlap an image axes (surface renders, matrices, strip) - labels must sit outside them."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    imgs = [ax.get_window_extent(r) for ax in fig.axes if ax.images]
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or t.axes is not None or t.get_gid() == "W_sign_mark":
            continue
        bb = matplotlib.text.Text.get_window_extent(t, r)
        for ib in imgs:
            ox = min(bb.x1, ib.x1) - max(bb.x0, ib.x0)
            oy = min(bb.y1, ib.y1) - max(bb.y0, ib.y0)
            if ox > 1 and oy > 1:
                out.append(s[:40])
                break
    return out


def draw(tables_dir, figures_dir, cache_dir, stems=tuple(OUTPUTS), roi_csv=None, log=print, formats=("png", "pdf")):
    """Collect the data once, draw every requested version (OUTPUTS).  Returns dict(X, reports, csv, checks)."""
    t0 = time.time()
    X = collect(tables_dir, roi_csv)
    log(f"  data: {len(CHECKS)} v17 checks + {X['n_v16b_checks']} v16b checks passed ({round(time.time() - t0, 1)} s)")
    reports = {}
    for stem in stems:
        framing, pair = OUTPUTS[stem]
        reports[stem] = draw_variant(X, stem, framing, pair, figures_dir, cache_dir, log=log, formats=formats)
    return dict(X=X, reports=reports, csv=X["csv"], checks=dict(CHECKS))
