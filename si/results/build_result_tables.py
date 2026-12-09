"""Build the result tables of si/results/ from the group-level data shipped in this repository.

This is table assembly, not analysis: every value is read from a file of this repository (paths relative to the
repository root) and written with its source file and the row / column selection it came from.  The only values
computed here are listed in si/results/README.md ("Values computed by this script").

    python si/results/build_result_tables.py           # rewrite every CSV of si/results/ in place
    python si/results/build_result_tables.py --check   # rebuild in memory; exit 1 if a shipped CSV differs

Output: UTF-8, "\\n" line ends, deterministic row order, floats written with repr() (exact round trip).
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "si" / "results"


def read(rel):
    return pd.read_csv(ROOT / rel, float_precision="round_trip", keep_default_na=True)


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k].fillna("").astype(str) == str(v)).to_numpy()
    if int(m.sum()) != 1:
        raise ValueError(f"selection {kw} matched {int(m.sum())} rows")
    return df[m].iloc[0]


def sel(**kw):
    return ", ".join(f"{k}={v}" for k, v in kw.items())


def num(x):
    """Plain Python number (int stays int, float stays float); NaN -> None."""
    if x is None:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (int,)):
        return x
    raise TypeError(type(x))


def count(x):
    """A count: written as an integer when its value is integral (pandas reads integer columns with gaps as float);
    NaN -> None.  A non-integral value is returned unchanged."""
    v = num(x)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def shared_from_jaccard(k, j):
    """Shared connections of two lists of k connections with Jaccard index j: 2kj / (1 + j).  A count by construction
    (j = s / (2k - s)): written as that integer when within 1e-9 of one, otherwise the full-precision float."""
    s = 2 * k * j / (1 + j)
    return int(round(s)) if abs(s - round(s)) <= 1e-9 else s


# columns that hold counts (pairs, models, participants, connections, randomizations)
COUNT_COLUMNS = {"n", "n_pairs", "n_ASD", "n_TD", "n_undefined", "n_connections", "null_n_abs_r_ge_observed"}


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else repr(float(v))
    return str(v)


def to_csv_text(columns, rows):
    buf = io.StringIO()
    pd.DataFrame([[fmt(count(r.get(c)) if c in COUNT_COLUMNS else r.get(c)) for c in columns] for r in rows],
                 columns=columns).to_csv(
        buf, index=False, lineterminator="\n")
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------------- ComBat
COMBAT_AUC = "figures/data/combat/auc_by_variant.csv"
COMBAT_3T = "figures/data/combat/threeterm_summary.csv"
COMBAT_SIM_PAIRS = "figures/data/combat/pattern_similarity_by_model.csv"
COMBAT_SIM_SUM = "figures/data/combat/pattern_similarity_summary.csv"
COMBAT_ANALYSES = [("main_repro", "main analysis (site indicators)"),
                   ("combat_nosite", "ComBat (in place of the site indicators)")]
CV_MODELS = [("covariates", "Covariates only"), ("PCFC_L2", "PCFC"), ("fullFC", "Edgewise FC"),
             ("vmax_only", "v_max only"), ("vmin_only", "v_min only")]
PATTERN = {"max": "v_max", "min": "v_min"}
QUANTITIES = ["q", "Q_A", "Q_B", "K_AB", "r_AB"]


def combat_auc():
    d = read(COMBAT_AUC)
    rows = []
    for var, lab in COMBAT_ANALYSES:
        for code, name in CV_MODELS[:3]:
            s = one(d, variant=var, model=code, score="covariate_plus")
            rows.append(dict(analysis=lab, model=name, validation="internal cross-validation", n=num(s.n),
                             n_ASD=num(s.n_ASD), AUC=num(s.AUC), ci_low=num(s.ci_low), ci_high=num(s.ci_high),
                             source_file=COMBAT_AUC,
                             source_selector=sel(variant=var, model=code, score="covariate_plus") +
                             "; columns n, n_ASD, AUC, ci_low, ci_high"))
    cols = ["analysis", "model", "validation", "n", "n_ASD", "AUC", "ci_low", "ci_high", "source_file",
            "source_selector"]
    return cols, rows


def combat_group_differences():
    d = read(COMBAT_3T)
    rows = []
    for var, lab in COMBAT_ANALYSES:
        for dn in ("max", "min"):
            for qn in QUANTITIES:
                s = one(d, variant=var, direction=dn, quantity=qn)
                rows.append(dict(analysis=lab, pattern=PATTERN[dn], quantity=qn, n_ASD=num(s.n_ASD), n_TD=num(s.n_TD),
                                 n_undefined=num(s.n_missing_undefined),
                                 difference_pooled_sd=num(s.ASD_minus_TD_pooled_sd),
                                 ci_low=num(s.ci95_low_pooled_sd), ci_high=num(s.ci95_high_pooled_sd),
                                 source_file=COMBAT_3T,
                                 source_selector=sel(variant=var, direction=dn, quantity=qn) +
                                 "; columns n_ASD, n_TD, n_missing_undefined, ASD_minus_TD_pooled_sd, "
                                 "ci95_low_pooled_sd, ci95_high_pooled_sd"))
    cols = ["analysis", "pattern", "quantity", "n_ASD", "n_TD", "n_undefined", "difference_pooled_sd", "ci_low",
            "ci_high", "source_file", "source_selector"]
    return cols, rows


def combat_pattern_similarity():
    p = read(COMBAT_SIM_PAIRS)
    s = read(COMBAT_SIM_SUM)
    comp = {"ComBat vs main, same split": "ComBat vs. main analysis, same split",
            "Main, pairs of splits": "main analysis, pairs of different splits"}
    rows = []
    for pat in ("v_max", "v_min"):
        for i, r in p[p.direction == pat].iterrows():
            rows.append(dict(pattern=pat, comparison=comp.get(r.comparison, r.comparison), statistic="abs_r",
                             model_1=r.model, model_2=r.model2, n_pairs=None, value=num(r.abs_r),
                             source_file=COMBAT_SIM_PAIRS,
                             source_selector=f"data row {i + 1} (direction={pat}, model={r.model}, model2={r.model2}); "
                                             "column abs_r"))
        r = one(s, direction=pat)
        for pre, cmp_, ncol in (("same_split", "ComBat vs. main analysis, same split", "n_same_split"),
                                ("main_pairs", "main analysis, pairs of different splits", "n_main_pairs")):
            for st in ("median", "q25", "q75", "min", "max"):
                rows.append(dict(pattern=pat, comparison=cmp_, statistic=st, n_pairs=num(r[ncol]),
                                 value=num(r[f"{pre}_{st}"]), source_file=COMBAT_SIM_SUM,
                                 source_selector=f"direction={pat}; columns {pre}_{st}, {ncol}"))
        rows.append(dict(pattern=pat, comparison="ComBat vs. main analysis, average patterns", statistic="abs_r",
                         value=num(r.average_patterns_abs_r), source_file=COMBAT_SIM_SUM,
                         source_selector=f"direction={pat}; column average_patterns_abs_r"))
    cols = ["pattern", "comparison", "statistic", "model_1", "model_2", "n_pairs", "value", "source_file",
            "source_selector"]
    return cols, rows


# ---------------------------------------------------------------------------------------------------- GSR
GSR_AUC = "si/data/gsr_auc_by_variant.csv"
GSR_AUC_D = "si/data/gsr_auc_paired_vs_main.csv"
GSR_AUC_C = "si/data/gsr_auc_within_variant_contrasts.csv"
LOSO_MAIN = "figures/data/discrimination/s2_auc.csv"
LOSO_GSR = "figures/data/gsr/loso_auc_gsr.csv"
LOSO_D = "si/data/gsr_loso_auc_paired_vs_main.csv"
GSR_3T = "figures/data/gsr/threeterm_summary.csv"
GSR_3T_D = "si/data/gsr_threeterm_delta_vs_main.csv"
GSR_FOLD = "figures/data/gsr/direction_similarity_by_fold.csv"
GSR_SUMM = "figures/data/gsr/direction_similarity_summary.csv"
GSR_MEMB = "si/data/gsr_set_membership_vs_main.csv"
XREL_FAIR = "figures/data/reproducibility/fair_comparison_summary.csv"
XREL_SUMM = "figures/data/reproducibility/similarity_summary.csv"
XREL_VEC = "figures/data/reproducibility/direction_vectors.csv"
MAIN_AVG = "figures/data/patterns/average_loading.csv"
MAIN_MODELS = "figures/data/patterns/internal_cv_model_patterns.csv"
GSR_ANALYSES = [("main_repro", "no GSR (main analysis)"), ("gsr", "GSR")]
LOSO_MODELS = [("B", "Covariates only"), ("M0", "Mean FC"), ("S_strength", "ROI mean FC"),
               ("M1", "Relative ROI variance"), ("M2", "Edgewise FC"), ("M3", "PCFC")]
FX, FP, RI, RE = ("null_label_shuffle_fixed_setting", "null_label_shuffle_full_protocol", "null_random_isotropic",
                  "null_random_edge_sets")
REF = {FX: "label shuffle, settings fixed", FP: "label shuffle, full protocol", RI: "random patterns",
       RE: "random connection sets"}


def gsr_auc():
    rows = []
    cols = ["validation", "analysis", "model", "statistic", "n", "estimate", "ci_low", "ci_high", "source_file",
            "source_selector"]
    a = read(GSR_AUC)
    for var, lab in GSR_ANALYSES:
        for code, name in CV_MODELS:
            s = one(a, variant=var, model=code, score="covariate_plus")
            rows.append(dict(validation="internal cross-validation", analysis=lab, model=name, statistic="AUC",
                             n=num(s.n), estimate=num(s.AUC), ci_low=num(s.ci_low), ci_high=num(s.ci_high),
                             source_file=GSR_AUC, source_selector=sel(variant=var, model=code, score="covariate_plus")
                             + "; columns n, AUC, ci_low, ci_high"))
    d = read(GSR_AUC_D)
    for code, name in CV_MODELS:
        s = one(d, variant="gsr", model=code, score="covariate_plus")
        rows.append(dict(validation="internal cross-validation", analysis="GSR minus no GSR", model=name,
                         statistic="AUC difference", estimate=num(s.delta), ci_low=num(s.ci_low), ci_high=num(s.ci_high),
                         source_file=GSR_AUC_D, source_selector=sel(variant="gsr", model=code, score="covariate_plus")
                         + "; columns delta, ci_low, ci_high"))
    c = read(GSR_AUC_C)
    for var, lab in GSR_ANALYSES:
        s = one(c, variant=var, score="covariate_plus", model="PCFC_L2", reference="fullFC")
        rows.append(dict(validation="internal cross-validation", analysis=lab, model="PCFC minus Edgewise FC",
                         statistic="AUC difference", estimate=num(s.delta), ci_low=num(s.ci_low), ci_high=num(s.ci_high),
                         source_file=GSR_AUC_C,
                         source_selector=sel(variant=var, score="covariate_plus", model="PCFC_L2", reference="fullFC")
                         + "; columns delta, ci_low, ci_high"))
    for path, lab in ((LOSO_MAIN, "no GSR (main analysis)"), (LOSO_GSR, "GSR")):
        t = read(path)
        for code, name in LOSO_MODELS:
            s = one(t, model=code, score="covariate_plus")
            rows.append(dict(validation="leave-one-site-out", analysis=lab, model=name, statistic="AUC", n=num(s.n),
                             estimate=num(s.AUC), ci_low=num(s.ci_low), ci_high=num(s.ci_high), source_file=path,
                             source_selector=sel(model=code, score="covariate_plus") + "; columns n, AUC, ci_low, ci_high"))
    t = read(LOSO_D)
    for code, name in LOSO_MODELS:
        s = one(t, contrast="GSR - no GSR", model=code)
        rows.append(dict(validation="leave-one-site-out", analysis="GSR minus no GSR", model=name,
                         statistic="AUC difference", n=num(s.n), estimate=num(s.dAUC), ci_low=num(s.ci_low),
                         ci_high=num(s.ci_high), source_file=LOSO_D,
                         source_selector=sel(contrast="GSR - no GSR", model=code) + "; columns n, dAUC, ci_low, ci_high"))
    for var, lab in GSR_ANALYSES:
        con = f"PCFC - Edgewise FC ({var})"
        s = one(t, contrast=con, model="M3-M2")
        rows.append(dict(validation="leave-one-site-out", analysis=lab, model="PCFC minus Edgewise FC",
                         statistic="AUC difference", n=num(s.n), estimate=num(s.dAUC), ci_low=num(s.ci_low),
                         ci_high=num(s.ci_high), source_file=LOSO_D,
                         source_selector=sel(contrast=con, model="M3-M2") + "; columns n, dAUC, ci_low, ci_high"))
    return cols, rows


def gsr_group_differences():
    rows = []
    t = read(GSR_3T)
    for var, lab in GSR_ANALYSES:
        for dn in ("max", "min"):
            for qn in QUANTITIES:
                s = one(t, variant=var, direction=dn, quantity=qn)
                rows.append(dict(analysis=lab, pattern=PATTERN[dn], quantity=qn, n_ASD=num(s.n_ASD), n_TD=num(s.n_TD),
                                 n_undefined=num(s.n_missing_undefined), estimate=num(s.ASD_minus_TD_pooled_sd),
                                 ci_low=num(s.ci95_low_pooled_sd), ci_high=num(s.ci95_high_pooled_sd),
                                 source_file=GSR_3T, source_selector=sel(variant=var, direction=dn, quantity=qn)
                                 + "; columns n_ASD, n_TD, n_missing_undefined, ASD_minus_TD_pooled_sd, "
                                   "ci95_low_pooled_sd, ci95_high_pooled_sd"))
    d = read(GSR_3T_D)
    for dn in ("max", "min"):
        for qn in QUANTITIES:
            s = one(d, variant="gsr", direction=dn, quantity=qn)
            rows.append(dict(analysis="GSR minus no GSR", pattern=PATTERN[dn], quantity=qn, estimate=num(s.delta),
                             ci_low=num(s.ci_low), ci_high=num(s.ci_high), source_file=GSR_3T_D,
                             source_selector=sel(variant="gsr", direction=dn, quantity=qn)
                             + "; columns delta, ci_low, ci_high"))
    cols = ["analysis", "pattern", "quantity", "n_ASD", "n_TD", "n_undefined", "estimate", "ci_low", "ci_high",
            "source_file", "source_selector"]
    return cols, rows


def _main_fit_patterns():
    """Patterns (100 x 2: v_max, v_min) of the 15 internal cross-validation models (repeat 1 to 3, outer fold 0 to 4),
    from the columns v_max_r{rep}_f{fold} and v_min_r{rep}_f{fold} of the region-level table MAIN_MODELS."""
    d = read(MAIN_MODELS)
    out = []
    for r in (1, 2, 3):
        for f in range(5):
            out.append((f"r{r}_f{f}", np.column_stack([d[f"v_max_r{r}_f{f}"].to_numpy(float),
                                                       d[f"v_min_r{r}_f{f}"].to_numpy(float)])))
    return out


def gsr_pattern_similarity():
    rows = []
    cols = ["map", "comparison", "statistic", "model", "n", "value", "reference", "source_file", "source_selector"]
    MAPS = [("v", "max", "v_max", "absr_v_max"), ("v", "min", "v_min", "absr_v_min"),
            ("loading", "max", "a_max", "absr_loading_max"), ("loading", "min", "a_min", "absr_loading_min")]
    f = read(GSR_FOLD)
    s = read(GSR_SUMM)
    for obj, dn, name, col in MAPS:
        g = f[f.variant == "gsr"]
        for i, r in g.iterrows():
            rows.append(dict(map=name, comparison="GSR vs. no GSR, same split", statistic="abs_r", model=r.uid,
                             value=num(r[col]), source_file=GSR_FOLD,
                             source_selector=f"variant=gsr, uid={r.uid}; column {col}"))
        r = one(s, variant="gsr", object=obj, direction=dn)
        for st in ("median", "min", "max"):
            rows.append(dict(map=name, comparison="GSR vs. no GSR, same split", statistic=st, n=num(r.n_folds),
                             value=num(r[f"fold_matched_absr_{st}"]), source_file=GSR_SUMM,
                             source_selector=sel(variant="gsr", object=obj, direction=dn)
                             + f"; columns fold_matched_absr_{st}, n_folds"))
        rows.append(dict(map=name, comparison="GSR vs. no GSR, average patterns", statistic="abs_r",
                         value=num(r.average_absr_vs_main), source_file=GSR_SUMM,
                         source_selector=sel(variant="gsr", object=obj, direction=dn) + "; column average_absr_vs_main"))
        for st in ("median", "min"):
            rows.append(dict(map=name, comparison="no GSR, pairs of different splits", statistic=st,
                             value=num(r[f"main_between_fit_absr_{st}"]), source_file=GSR_SUMM,
                             source_selector=sel(variant="gsr", object=obj, direction=dn)
                             + f"; column main_between_fit_absr_{st}"))
        if obj == "v":
            c = one(read(COMBAT_SIM_SUM), direction=name)
            for st in ("q25", "q75"):
                rows.append(dict(map=name, comparison="no GSR, pairs of different splits", statistic=st,
                                 n=num(c.n_main_pairs), value=num(c[f"main_pairs_{st}"]), source_file=COMBAT_SIM_SUM,
                                 source_selector=f"direction={name}; columns main_pairs_{st}, n_main_pairs "
                                                 "(the same pairs of main-analysis models)"))
    r = one(s, variant="gsr", object="v", direction="max")
    rows.append(dict(map="", comparison="GSR models with the same selected settings as the main model of the split",
                     statistic="count", n=num(r.n_folds), value=count(r.n_folds_same_R_rho_alpha_as_main),
                     source_file=GSR_SUMM,
                     source_selector="variant=gsr (any object/direction); columns n_folds_same_R_rho_alpha_as_main, n_folds"))
    # references from the cross-release comparison (ABIDE I vs. ABIDE II)
    fair = read(XREL_FAIR)
    for dn in ("max", "min"):
        for lev, cmp_ in (("cross_folds", "ABIDE I vs. ABIDE II, pairs of cross-validation models"),
                          ("cross_foldmean", "ABIDE I vs. ABIDE II, average patterns")):
            r = one(fair, method="PCFC-L2", object="v", direction=dn, level=lev, null=FX)
            rows.append(dict(map=PATTERN[dn], comparison=cmp_, statistic="median" if lev == "cross_folds" else "abs_r",
                             n=num(r.n_pairs_observed), value=num(r.observed_median), source_file=XREL_FAIR,
                             source_selector=sel(method="PCFC-L2", object="v", direction=dn, level=lev, null=FX)
                             + "; columns observed_median, n_pairs_observed"))
            for nul in (FX, RI):
                r = one(fair, method="PCFC-L2", object="v", direction=dn, level=lev, null=nul)
                rows.append(dict(map=PATTERN[dn], comparison=cmp_, statistic="reference_q95", reference=REF[nul],
                                 n=num(r.n_null), value=num(r.null_q95), source_file=XREL_FAIR,
                                 source_selector=sel(method="PCFC-L2", object="v", direction=dn, level=lev, null=nul)
                                 + "; columns null_q95, n_null"))
    # assembly membership
    m = read(GSR_MEMB)
    avg = read(MAIN_AVG)
    fits = _main_fit_patterns()
    vec = read(XREL_VEC)
    ssum = read(XREL_SUMM)
    for k, dn in enumerate(("max", "min")):
        pat = PATTERN[dn]
        r = one(m, variant="gsr", direction=dn)
        rows.append(dict(map=pat, comparison="assembly membership, GSR vs. no GSR, average patterns",
                         statistic="ROIs in the same assembly", value=count(r.n_nodes_same_set_as_main), source_file=GSR_MEMB,
                         source_selector=sel(variant="gsr", direction=dn) + "; column n_nodes_same_set_as_main"))
        rows.append(dict(map=pat, comparison="assembly membership, GSR vs. no GSR, average patterns",
                         statistic="share of squared weight in the same assembly (%)",
                         value=num(r.energy_weighted_same_set_pct), source_file=GSR_MEMB,
                         source_selector=sel(variant="gsr", direction=dn) + "; column energy_weighted_same_set_pct"))
        va = avg[f"v_{dn}"].to_numpy(float)
        counts = []
        for _, P in fits:
            v = P[:, k] * (1.0 if float(P[:, k] @ va) >= 0 else -1.0)
            counts.append(int(np.sum(np.sign(v) == np.sign(va))))
        rows.append(dict(map=pat, comparison="assembly membership, single no-GSR model vs. no-GSR average pattern",
                         statistic="ROIs in the same assembly, mean over models (computed)", n=len(counts),
                         value=float(np.mean(counts)), source_file=f"{MAIN_MODELS}; {MAIN_AVG}",
                         source_selector=f"columns v_{dn}_r1_f0 to v_{dn}_r3_f4 (15 models); column v_{dn}; computed: "
                                         "number of ROIs with the same sign as the average pattern after the model "
                                         "is sign-aligned to it, mean over the models"))
        a = vec[f"v_{dn}_ABIDE_I_fold_average"].to_numpy(float)
        b = vec[f"v_{dn}_ABIDE_II_fold_average"].to_numpy(float)
        b = b * (1.0 if float(a @ b) >= 0 else -1.0)
        rows.append(dict(map=pat, comparison="assembly membership, ABIDE I vs. ABIDE II, average patterns",
                         statistic="ROIs in the same assembly (computed)", value=int(np.sum(np.sign(a) == np.sign(b))),
                         source_file=XREL_VEC,
                         source_selector=f"columns v_{dn}_ABIDE_I_fold_average, v_{dn}_ABIDE_II_fold_average; computed: "
                                         "number of ROIs with the same sign after sign alignment"))
        r = one(ssum, method="PCFC-L2", object="set_agreement", direction=dn, level="cross_foldmean", null=RI)
        rows.append(dict(map=pat, comparison="assembly membership, ABIDE I vs. ABIDE II, average patterns",
                         statistic="share of squared weight in the same assembly (fraction)",
                         value=num(r.observed_median), source_file=XREL_SUMM,
                         source_selector=sel(method="PCFC-L2", object="set_agreement", direction=dn,
                                             level="cross_foldmean", null=RI) + "; column observed_median"))
        rows.append(dict(map=pat, comparison="assembly membership, ABIDE I vs. ABIDE II, average patterns",
                         statistic="reference_q95 (fraction)", reference=REF[RI], n=num(r.n_null),
                         value=num(r.null_q95), source_file=XREL_SUMM,
                         source_selector=sel(method="PCFC-L2", object="set_agreement", direction=dn,
                                             level="cross_foldmean", null=RI) + "; columns null_q95, n_null"))
    return cols, rows


# ---------------------------------------------------------------------------------------------------- assemblies
BLOCKS = "figures/data/assemblies/sign_audit/setlevel_hyperhypo_by_cohort.csv"


def assembly_block_delta_fc():
    d = read(BLOCKS)
    part = {"pooled_1392": "all participants", "ABIDE_I": "ABIDE I", "ABIDE_II": "ABIDE II"}
    blk = {"between A-B": "between A and B", "within A": "within A", "within B": "within B"}
    rows = []
    for p in ("pooled_1392", "ABIDE_I", "ABIDE_II"):
        for dn in ("max", "min"):
            for ec in ("between A-B", "within A", "within B"):
                s = one(d, participants=p, direction=dn, edge_class=ec)
                rows.append(dict(participants=part[p], pattern=PATTERN[dn], block=blk[ec], assemblies=s.sets,
                                 n_connections=num(s.n_edges), mean_FC_TD_weighted=num(s.adj_TD_absW),
                                 mean_FC_ASD_weighted=num(s.adj_ASD_absW), delta_FC_weighted=num(s.adj_diff_absW),
                                 delta_FC_unweighted=num(s.adj_diff_simple),
                                 share_connections_lower_in_ASD=num(s.share_edges_lower), source_file=BLOCKS,
                                 source_selector=sel(participants=p, direction=dn, edge_class=ec)
                                 + "; columns sets, n_edges, adj_TD_absW, adj_ASD_absW, adj_diff_absW, "
                                   "adj_diff_simple, share_edges_lower"))
    cols = ["participants", "pattern", "block", "assemblies", "n_connections", "mean_FC_TD_weighted",
            "mean_FC_ASD_weighted", "delta_FC_weighted", "delta_FC_unweighted", "share_connections_lower_in_ASD",
            "source_file", "source_selector"]
    return cols, rows


# ---------------------------------------------------------------------------------------------------- cross-release
TMAP = "figures/data/reproducibility/tmap_summary.csv"
NODE = "figures/data/patterns/itahashi_node_maps_signed_summary.csv"
AGREE = "figures/data/edgewise/agreement/itahashi_between_cohort_agreement_k200.csv"
S200 = "figures/data/schaefer200/p3_similarity_summary.csv"
S200FX = "figures/data/schaefer200/p6_shuffle_cv_fixed_200.csv"
LEVEL = {"cross_foldmean": "average of the cross-validation models", "cross_folds": "pairs of cross-validation models"}
OBJ = {("PCFC-L2", "v", "max"): ("v_max", "abs r"), ("PCFC-L2", "node_loading", "max"): ("a_max", "abs r"),
       ("PCFC-L2", "v", "min"): ("v_min", "abs r"), ("PCFC-L2", "node_loading", "min"): ("a_min", "abs r"),
       ("PCFC-L2", "G_weights", ""): ("PCFC connection weights G", "r"),
       ("Full FC", "full_fc_weight_vector", ""): ("Edgewise FC weight vector", "r"),
       ("Full FC", "top200_edges_jaccard", ""): ("Edgewise FC top-200 connections", "Jaccard index")}


def cross_release_similarity():
    rows = []
    cols = ["atlas", "level", "representation", "measure", "statistic", "reference", "n", "value", "source_file",
            "source_selector"]

    def add(atlas, lev, rep, meas, stat, val, src, selector, ref="", n=None):
        rows.append(dict(atlas=atlas, level=LEVEL[lev], representation=rep, measure=meas, statistic=stat,
                         reference=ref, n=n, value=val, source_file=src, source_selector=selector))

    S100, S2 = "Schaefer-100", "Schaefer-200"
    t = read(TMAP)
    for lev in ("cross_folds",):
        r = one(t, level=lev)
        for st in ("median", "q25", "q75"):
            add(S100, lev, "Delta FC t map", "r", st, num(r[f"observed_{st}"]), TMAP,
                sel(level=lev) + f"; column observed_{st}", n=num(r.n_pairs_observed))
        add(S100, lev, "Delta FC t map", "r", "reference_q95", num(r.null_q95), TMAP,
            sel(level=lev, null=r.null) + "; columns null_q95, n_null", ref="label shuffle, full protocol",
            n=num(r.n_null))
    fair = read(XREL_FAIR)
    fair["direction"] = fair["direction"].fillna("")
    agr = read(AGREE).set_index("weights")
    k = int(agr.loc["foldmean", "k"])
    nd = read(NODE).iloc[0]
    for lev in ("cross_foldmean", "cross_folds"):
        for (meth, obj, dn), (rep, meas) in OBJ.items():
            base = one(fair, method=meth, object=obj, direction=dn, level=lev, null=FP)
            bsel = sel(method=meth, object=obj, direction=dn or "(empty)", level=lev)
            if lev == "cross_foldmean":
                add(S100, lev, rep, meas, "observed", num(base.observed_median), XREL_FAIR,
                    bsel + f", null={FP}; column observed_median (equal in every null row)")
            else:
                for st in ("median", "q25", "q75"):
                    add(S100, lev, rep, meas, st, num(base[f"observed_{st}"]), XREL_FAIR,
                        bsel + f", null={FP}; column observed_{st} (equal in every null row)",
                        n=num(base.n_pairs_observed))
            for nul in (FX, FP, RI, RE):
                m = ((fair.method == meth) & (fair.object == obj) & (fair.direction == dn) & (fair.level == lev)
                     & (fair.null == nul))
                if not m.any():
                    continue
                r = fair[m].iloc[0]
                add(S100, lev, rep, meas, "reference_q95", num(r.null_q95), XREL_FAIR,
                    bsel + f", null={nul}; columns null_q95, n_null", ref=REF[nul], n=num(r.n_null))
                if obj == "top200_edges_jaccard":
                    j = float(r.null_q95)
                    add(S100, lev, rep, "shared connections", "reference_q95, as shared connections (computed)",
                        shared_from_jaccard(k, j), f"{XREL_FAIR}; {AGREE}",
                        bsel + f", null={nul}; column null_q95 = J; k from {AGREE} column k; computed 2kJ/(1+J)",
                        ref=REF[nul])
            if obj == "top200_edges_jaccard" and lev == "cross_foldmean":
                g = agr.loc["foldmean"]
                add(S100, lev, rep, "shared connections", "observed", count(g.n_shared), AGREE,
                    "weights=foldmean; column n_shared")
                add(S100, lev, rep, "shared connections with the same sign", "observed",
                    count(g.n_shared_same_weight_sign), AGREE, "weights=foldmean; column n_shared_same_weight_sign")
        # node map s~ of the edgewise weights
        rep = "node map s~ of the Edgewise FC weights"
        if lev == "cross_foldmean":
            add(S100, lev, rep, "r", "observed", num(nd.r_foldmean), NODE, "single row; column r_foldmean")
            add(S100, lev, rep, "r", "reference_q95", num(nd.null_q95_fixed_setting), NODE,
                "single row; column null_q95_fixed_setting", ref=REF[FX])
            add(S100, lev, rep, "r", "reference_q95", num(nd.null_q95_foldmean_full_protocol), NODE,
                "single row; column null_q95_foldmean_full_protocol", ref=REF[FP])
        else:
            for st, c in (("median", "median_225_pairs"), ("q25", "q25_225_pairs"), ("q75", "q75_225_pairs")):
                add(S100, lev, rep, "r", st, num(nd[c]), NODE, f"single row; column {c}")
            add(S100, lev, rep, "r", "reference_q95", num(nd.null_q95_folds_fixed_setting), NODE,
                "single row; column null_q95_folds_fixed_setting", ref=REF[FX])
            add(S100, lev, rep, "r", "reference_q95", num(nd.null_q95_folds_full_protocol), NODE,
                "single row; column null_q95_folds_full_protocol", ref=REF[FP])
    # 200 ROIs (n = 1,348)
    s2 = read(S200)
    s2["direction"] = s2["direction"].fillna("")
    fx = read(S200FX)
    for lev in ("cross_foldmean", "cross_folds"):
        for (meth, obj, dn), (rep, meas) in OBJ.items():
            m = ((s2.variant == "M3") & (s2.method == meth) & (s2.object == obj) & (s2.direction == dn)
                 & (s2.level == lev))
            if not m.any():
                continue
            g = s2[m]
            base = g.iloc[0]
            bsel = sel(variant="M3", method=meth, object=obj, direction=dn or "(empty)", level=lev)
            if lev == "cross_foldmean":
                add(S2, lev, rep, meas, "observed", num(base.observed_median), S200,
                    bsel + f", null={base.null}; column observed_median")
            else:
                for st in ("median", "q25", "q75"):
                    add(S2, lev, rep, meas, st, num(base[f"observed_{st}"]), S200,
                        bsel + f", null={base.null}; column observed_{st}", n=num(base.n_pairs_observed))
            k2 = int(obj[len("top"):obj.index("_")]) if obj.startswith("top") else None  # list length, e.g. 200
            for _, r in g.iterrows():
                if r.null not in (RI, "null_random_edge_sets_hypergeometric"):
                    continue
                ref = REF[RI] if r.null == RI else REF[RE]
                add(S2, lev, rep, meas, "reference_q95", num(r.null_q95), S200,
                    bsel + f", null={r.null}; columns null_q95, n_null", ref=ref, n=num(r.n_null))
                if k2:
                    j = float(r.null_q95)
                    add(S2, lev, rep, "shared connections", "reference_q95, as shared connections (computed)",
                        shared_from_jaccard(k2, j), S200,
                        bsel + f", null={r.null}; column null_q95 = J; k from the object name; computed 2kJ/(1+J)",
                        ref=ref)
            if k2 and lev == "cross_foldmean":
                j = float(base.observed_median)
                add(S2, lev, rep, "shared connections", "observed, as shared connections (computed)",
                    shared_from_jaccard(k2, j), S200,
                    bsel + f", null={base.null}; column observed_median = J; k from the object name; computed 2kJ/(1+J)")
            if meth == "PCFC-L2" and obj in ("v", "node_loading"):
                nul = ("null_label_shuffle_fixed_setting [all 10x10 shuffle pairs]" if lev == "cross_foldmean"
                       else "null_label_shuffle_fixed_setting")
                r = one(fx, atlas="Schaefer-200", object=obj, direction=dn, level=lev, null=nul)
                add(S2, lev, rep, meas, "reference_q95", num(r.null_q95), S200FX,
                    sel(atlas="Schaefer-200", object=obj, direction=dn, level=lev, null=nul)
                    + "; columns null_q95, n_null", ref=REF[FX], n=num(r.n_null))
    return cols, rows


# ---------------------------------------------------------------------------------------------------- Neurosynth
CAL_FOCUS = "si/data/calibration_focus.csv"
CAL_PROFILE = "si/data/calibration_profile_summary.csv"
CAL_COUNTS = {"n_draw", "n123_P_abs_ge95", "communication_rank_P_abs_in123"}  # counts / ranks in the profile summary


def neurosynth_calibration():
    rows = []
    cols = ["map", "reference", "term", "statistic", "value", "source_file", "source_selector"]
    f = read(CAL_FOCUS)
    for _, r in f[f["map"] == "a_max"].iterrows():
        rows.append(dict(map="a_max", reference="", term=r.term_display, statistic="r_obs", value=num(r.r_obs),
                         source_file=CAL_FOCUS, source_selector=f"map=a_max, term={r.term}; column r_obs"))
        for ref, pre in (("isotropic", "isotropic__"), ("mode-matched", "mode_matched__")):
            for st, c in (("percentile of abs r", "P_abs"), ("percentile of signed r", "P_signed"),
                          ("95th percentile of abs r of the random patterns", "null_absq95")):
                rows.append(dict(map="a_max", reference=ref, term=r.term_display, statistic=st, value=num(r[pre + c]),
                                 source_file=CAL_FOCUS,
                                 source_selector=f"map=a_max, term={r.term}; column {pre}{c}"))
    p = read(CAL_PROFILE)
    for ref, code in (("isotropic", "isotropic"), ("mode-matched", "mode_matched")):
        r = one(p, map="a_max", reference=code)
        for st, c in (("random patterns per reference", "n_draw"),
                      ("terms of 123 at or above the 95th percentile of abs r", "n123_P_abs_ge95"),
                      ("rank of communication among the 123 terms", "communication_rank_P_abs_in123"),
                      ("S_top10 observed", "S_top10_obs"),
                      ("share of random patterns with S_top10 >= observed (fraction)", "frac_S_top10_ge_obs"),
                      ("median S_top10 of the random patterns", "S_top10_null_median"),
                      ("median percentile of abs r over the 123 terms", "median_P_abs_123")):
            rows.append(dict(map="a_max", reference=ref, term="all 123 terms" if c != "communication_rank_P_abs_in123"
                             else "communication", statistic=st, value=(count(r[c]) if c in CAL_COUNTS else num(r[c])), source_file=CAL_PROFILE,
                             source_selector=f"map=a_max, reference={code}; column {c}"))
    return cols, rows


# ---------------------------------------------------------------------------------------------------- neurotransmitter maps
NT = "figures/data/spatial/maps/neurotransmitter_patterns_detail.csv"


def neurotransmitter_pattern_tests():
    d = read(NT)
    rows = []
    kind = {"v_max": "pattern", "v_min": "pattern", "a_max": "Haufe map", "a_min": "Haufe map"}
    for tgt in ("v_max", "v_min", "a_max", "a_min"):
        for i, r in d[d.target == tgt].iterrows():
            rows.append(dict(tested_map=tgt, tested_map_type=kind[tgt], neurotransmitter_map=r["map"], r=num(r.r),
                             P_Moran=num(r.P_Moran), P_FDR=num(r.P_FDR), family=r.family,
                             null_n_abs_r_ge_observed=num(r.n_exceed), null_r_q025=num(r.null_r_q025),
                             null_r_q975=num(r.null_r_q975), source_file=NT,
                             source_selector=f"data row {i + 1} (map={r['map']}, target={tgt}); columns map, r, P_Moran, "
                                             "P_FDR, family, n_exceed, null_r_q025, null_r_q975"))
    cols = ["tested_map", "tested_map_type", "neurotransmitter_map", "r", "P_Moran", "P_FDR", "family",
            "null_n_abs_r_ge_observed", "null_r_q025", "null_r_q975", "source_file", "source_selector"]
    return cols, rows


TABLES = {
    "combat_auc.csv": combat_auc,
    "combat_group_differences.csv": combat_group_differences,
    "combat_pattern_similarity.csv": combat_pattern_similarity,
    "gsr_auc.csv": gsr_auc,
    "gsr_group_differences.csv": gsr_group_differences,
    "gsr_pattern_similarity.csv": gsr_pattern_similarity,
    "assembly_block_delta_fc.csv": assembly_block_delta_fc,
    "cross_release_similarity.csv": cross_release_similarity,
    "neurosynth_calibration.csv": neurosynth_calibration,
    "neurotransmitter_pattern_tests.csv": neurotransmitter_pattern_tests,
}


def build():
    return {name: to_csv_text(*fn()) for name, fn in TABLES.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with the shipped CSVs")
    a = ap.parse_args(argv)
    texts = build()
    if a.check:
        bad = []
        for name, txt in texts.items():
            p = OUT / name
            if not p.exists() or p.read_bytes() != txt.encode("utf-8"):
                bad.append(name)
        for name in bad:
            print(f"DIFFERS: si/results/{name}")
        print(f"checked {len(texts)} tables, {len(bad)} differ")
        return 1 if bad else 0
    for name, txt in texts.items():
        (OUT / name).write_bytes(txt.encode("utf-8"))
        print(f"wrote si/results/{name} ({txt.count(chr(10)) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
