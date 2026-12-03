#!/usr/bin/env python
"""Generate paper/policy_results.tex: the macros the policy sections use.

Every macro here is read from a file in outputs/. Nothing is typed by hand, so
the prose cannot drift from the pipeline. Macro names are prefixed RE (for
"estimates") to keep them distinct from results.tex (R...) and
comparison_results.tex (RC...).

Run after src/estimates.py. Reads:
    outputs/national/puma_model_estimates.csv
    outputs/national/burden_concentration.csv
    outputs/national/us_summary.csv
    outputs/national/state_summary.csv
    outputs/national/model_coefficients.csv
    outputs/national/model_comparison.csv
    outputs/national/reliability.csv
    outputs/national/county_moe_formula_validation.csv
    outputs/national/alabama_county_published_moe.csv
    outputs/tables/county_resolvability.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NAT = ROOT / "outputs" / "national"
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "paper" / "policy_results.tex"

Z90 = 1.6448536269514722


def num(x, dp=2):
    return f"{float(x):,.{dp}f}"


def thousands(x):
    """A household count rounded to the nearest hundred, with separators."""
    return f"{int(round(float(x) / 100.0) * 100):,}"


def millions(x, dp=2):
    return f"{float(x) / 1e6:.{dp}f}"


def main() -> int:
    est = pd.read_csv(NAT / "puma_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    con = pd.read_csv(NAT / "burden_concentration.csv")
    us = pd.read_csv(NAT / "us_summary.csv").iloc[0]
    st = pd.read_csv(NAT / "state_summary.csv", dtype={"state_fips": str})
    coef = pd.read_csv(NAT / "model_coefficients.csv")
    comp = pd.read_csv(NAT / "model_comparison.csv")
    rel = pd.read_csv(NAT / "reliability.csv")
    cmoe = pd.read_csv(NAT / "county_moe_formula_validation.csv")
    alc = pd.read_csv(NAT / "alabama_county_published_moe.csv",
                      dtype={"county_fips": str})
    res = pd.read_csv(TAB / "county_resolvability.csv", dtype={"county_fips": str})

    m: dict[str, str] = {}

    # ---------------------------------------------------------------- national
    m["REUSburden"] = num(us.burden_rate_pct)
    m["REUSburdenmoe"] = num(us.burden_moe)
    m["REUSsevere"] = num(us.severe_burden_rate_pct)
    m["REUSseveremoe"] = num(us.severe_moe)
    m["REUShh"] = millions(us.wgt_measurable)
    m["REUShhall"] = millions(us.wgt_households)

    # Burdened household counts: rate x base, both with replicate-weight MOEs.
    def count_moe(rate, rate_moe, base, base_moe):
        r, rv = rate / 100.0, (rate_moe / Z90 / 100.0) ** 2
        bv = (base_moe / Z90) ** 2
        return r * base, Z90 * np.sqrt(base ** 2 * rv + r ** 2 * bv)

    c, cm = count_moe(us.burden_rate_pct, us.burden_moe,
                      us.wgt_measurable, us.wgt_households_moe)
    m["REUSburdenedHH"] = millions(c)
    m["REUSburdenedHHmoe"] = thousands(cm)
    cs, csm = count_moe(us.severe_burden_rate_pct, us.severe_moe,
                        us.wgt_measurable, us.wgt_households_moe)
    m["REUSsevereHH"] = millions(cs)
    m["REUSsevereHHmoe"] = thousands(csm)

    m["REUSzeroHH"] = thousands(us.zero_income_wgt)
    m["REUSzeroPct"] = num(us.zero_income_pct)

    # ------------------------------------------------------------------ states
    st = st.sort_values("burden_rate_pct").reset_index(drop=True)
    m["REStateLo"] = st.state_name.iloc[0]
    m["REStateLoPct"] = num(st.burden_rate_pct.iloc[0])
    m["REStateLoMoe"] = num(st.burden_moe.iloc[0])
    m["REStateHi"] = st.state_name.iloc[-1]
    m["REStateHiPct"] = num(st.burden_rate_pct.iloc[-1])
    m["REStateHiMoe"] = num(st.burden_moe.iloc[-1])
    m["REStateSpread"] = num(st.burden_rate_pct.iloc[-1] - st.burden_rate_pct.iloc[0], 1)

    nrel = int((st.burden_flag == "reliable").sum())
    m["REStateReliable"] = str(nrel)
    notrel = st.loc[st.burden_flag != "reliable", "state_name"].tolist()
    m["REStateNotReliable"] = (", ".join(notrel) if notrel else "none")
    m["REStateNotReliableN"] = str(len(notrel))

    al = st[st.state_abbr == "AL"].iloc[0]
    m["REALburden"] = num(al.burden_rate_pct)
    m["REALburdenmoe"] = num(al.burden_moe)
    m["REALsevere"] = num(al.severe_burden_rate_pct)
    m["REALseveremoe"] = num(al.severe_moe)
    m["REALrank"] = str(int(st[st.state_abbr == "AL"].index[0]) + 1)
    m["REALnstates"] = str(len(st))
    alc_, alcm = count_moe(al.burden_rate_pct, al.burden_moe,
                           al.wgt_measurable, al.wgt_households_moe)
    m["REALburdenedHH"] = thousands(alc_)
    m["REALburdenedHHmoe"] = thousands(alcm)
    als, alsm = count_moe(al.severe_burden_rate_pct, al.severe_moe,
                          al.wgt_measurable, al.wgt_households_moe)
    m["REALsevereHH"] = thousands(als)
    m["REALsevereHHmoe"] = thousands(alsm)
    m["REALhh"] = thousands(al.wgt_measurable)
    m["REALzeroHH"] = thousands(al.zero_income_wgt)

    # Highest and lowest five states, for the context table.
    rows = []
    for _, r in pd.concat([st.tail(5).iloc[::-1], st.head(5).iloc[::-1]]).iterrows():
        bc, bcm = count_moe(r.burden_rate_pct, r.burden_moe,
                            r.wgt_measurable, r.wgt_households_moe)
        sc, _ = count_moe(r.severe_burden_rate_pct, r.severe_moe,
                          r.wgt_measurable, r.wgt_households_moe)
        rows.append(f"{r.state_name} & {num(r.burden_rate_pct)} $\\pm$ "
                    f"{num(r.burden_moe)} & {thousands(bc)} $\\pm$ "
                    f"{thousands(bcm)} & {num(r.severe_burden_rate_pct)} & "
                    f"{thousands(sc)} \\\\")
    rows.insert(5, r"\midrule")
    m["REStateTable"] = "\n".join(rows)

    # ------------------------------------------------- precision gained by model
    m["REMoeDirectMed"] = num(est.direct_burden_moe.median())
    m["REMoeModelMed"] = num(est.model_burden_moe.median())
    m["REMoeCut"] = num(100 * (1 - est.model_burden_moe.median()
                               / est.direct_burden_moe.median()), 0)
    m["REMoeCutQone"] = num(est.moe_reduction_pct.quantile(0.25), 0)
    m["REMoeCutQthree"] = num(est.moe_reduction_pct.quantile(0.75), 0)
    m["REGamma"] = num(100 * est.burden_weight_on_direct.mean(), 0)
    m["REGammaLo"] = num(100 * est.burden_weight_on_direct.min(), 0)
    m["REGammaHi"] = num(100 * est.burden_weight_on_direct.max(), 0)

    # How many areas reach a usable precision after modelling. A 10-point
    # margin is the width at which a 30-point spread between areas is legible.
    for tag, col in (("Direct", "direct_burden_moe"), ("Model", "model_burden_moe")):
        m[f"REUnder{tag}Ten"] = f"{int((est[col] <= 10).sum()):,}"
        m[f"REUnder{tag}Five"] = f"{int((est[col] <= 5).sum()):,}"
    m["RENpumasEst"] = f"{len(est):,}"

    # The reliability standard the project applies to direct estimates
    # (reliable: MOE <= 5 points and CV <= 0.15; imprecise: MOE > 10 or
    # CV > 0.30), applied to the modelled estimates as well. "Every area has
    # an estimate" is a weaker claim than "every estimate is precise", and the
    # paper must not blur them.
    lab = {"reliable": "Reliable", "use with caution": "Caution",
           "imprecise": "Imprecise"}
    for src, tag in (("direct_burden_flag", "Direct"),
                     ("model_burden_flag", "Model")):
        vc = est[src].value_counts()
        for key, word in lab.items():
            m[f"REFlag{tag}{word}"] = f"{int(vc.get(key, 0)):,}"
    m["REFlagModelCautionPct"] = num(
        100 * (est.model_burden_flag == "use with caution").mean(), 0)
    for src, tag in (("direct_burden_moe", "Direct"),
                     ("model_burden_moe", "Model")):
        m[f"REMoe{tag}Max"] = num(est[src].max())
        m[f"REMoe{tag}Pninety"] = num(est[src].quantile(0.90))

    # ------------------------------------------------------------ concentration
    cb = con[con.outcome == "cost burden"].set_index("group")
    sv = con[con.outcome == "severe burden"].set_index("group")
    m["REConcRef"] = num(cb.reference_pct.iloc[0])
    for tag, g in (("Above", "separably above"), ("Same", "not distinguishable"),
                   ("Below", "separably below")):
        m[f"REConc{tag}N"] = f"{int(cb.loc[g, 'n_pumas']):,}"
        m[f"REConc{tag}HH"] = millions(cb.loc[g, "senior_renter_households"])
        m[f"REConc{tag}Med"] = num(cb.loc[g, "median_rate_pct"])
    m["REConcAboveBurdened"] = millions(cb.loc["separably above",
                                               "households_at_or_above"])
    m["RESevConcRef"] = num(sv.reference_pct.iloc[0])
    m["RESevConcAboveN"] = f"{int(sv.loc['separably above', 'n_pumas']):,}"
    m["RESevConcAboveHH"] = millions(sv.loc["separably above",
                                            "senior_renter_households"])
    m["RESevConcAboveSevere"] = millions(sv.loc["separably above",
                                                "households_at_or_above"])

    # ------------------------------------------------------- ranking separability
    s = est.sort_values("model_burden_pct", ascending=False).reset_index(drop=True)
    lo = s.model_burden_pct - s.model_burden_moe
    hi = s.model_burden_pct + s.model_burden_moe
    for k, word in ((10, "Ten"), (50, "Fifty")):
        i = k - 1
        ov = int(((lo <= hi.iloc[i]) & (hi >= lo.iloc[i])).sum()) - 1
        deep = int(np.max(np.where((lo <= hi.iloc[i]) & (hi >= lo.iloc[i]))[0]) + 1)
        m[f"RERank{word}Overlap"] = f"{ov:,}"
        m[f"RERank{word}Deep"] = f"{deep:,}"
        m[f"RERank{word}Pct"] = num(s.model_burden_pct.iloc[i])
        m[f"RERank{word}Moe"] = num(s.model_burden_moe.iloc[i])
    m["RETopPct"] = num(s.model_burden_pct.iloc[0])
    m["RETopMoe"] = num(s.model_burden_moe.iloc[0])
    m["RETopN"] = str(int(s.n_unweighted.iloc[0]))
    m["RETopState"] = s.state_name.iloc[0]
    m["RETopHH"] = thousands(s.senior_renter_households.iloc[0])
    m["RETopTwentyFiveMedN"] = str(int(s.n_unweighted.head(25).median()))
    m["REMedN"] = str(int(est.n_unweighted.median()))

    # ------------------------------------------------------------------ Alabama
    alp = est[est.state_abbr == "AL"].sort_values("model_burden_pct",
                                                  ascending=False)
    m["REALnpumas"] = str(len(alp))
    m["REALnpumasless"] = str(len(alp) - 1)
    m["REALpumaLo"] = num(alp.model_burden_pct.min())
    m["REALpumaHi"] = num(alp.model_burden_pct.max())
    m["REALMoeDirect"] = num(alp.direct_burden_moe.median())
    m["REALMoeModel"] = num(alp.model_burden_moe.median())
    alo = alp.model_burden_pct - alp.model_burden_moe
    ahi = alp.model_burden_pct + alp.model_burden_moe
    ref = float(cb.reference_pct.iloc[0])
    m["REALAboveN"] = str(int((alo > ref).sum()))
    m["REALBelowN"] = str(int((ahi < ref).sum()))
    m["REALSameN"] = str(int(((alo <= ref) & (ahi >= ref)).sum()))
    # Within Alabama, how many PUMAs cannot be separated from the highest.
    m["REALTopOverlap"] = str(int(((alo <= ahi.iloc[0])
                                   & (ahi >= alo.iloc[0])).sum()) - 1)

    rows = []
    for _, r in alp.iterrows():
        rows.append(
            f"{r.PUMA} & {int(r.n_unweighted)} & "
            f"{thousands(r.senior_renter_households)} & "
            f"{num(r.direct_burden_pct,1)} $\\pm$ {num(r.direct_burden_moe,1)} & "
            f"{num(r.model_burden_pct,1)} $\\pm$ {num(r.model_burden_moe,1)} & "
            f"{thousands(r.model_burdened_households)} $\\pm$ "
            f"{thousands(r.model_burdened_households_moe)} & "
            f"{num(r.model_severe_pct,1)} & "
            f"{num(100*r.burden_weight_on_direct,0)} \\\\")
    m["REALTable"] = "\n".join(rows)

    slim = []
    for _, r in alp.iterrows():
        slim.append(
            f"{r.PUMA} & {int(r.n_unweighted)} & "
            f"{thousands(r.senior_renter_households)} & "
            f"{num(r.direct_burden_pct,1)} $\\pm$ {num(r.direct_burden_moe,1)} & "
            f"{num(r.model_burden_pct,1)} $\\pm$ {num(r.model_burden_moe,1)} & "
            f"{thousands(r.model_burdened_households)} \\\\")
    m["REALTableSlim"] = "\n".join(slim)

    # --------------------------------------------------------------- covariates
    c = coef.set_index("covariate")
    for short, tag in (("density", "Density"), ("income", "Income"),
                       ("ss_share", "SS"), ("living_alone", "Alone")):
        m[f"RECoef{tag}"] = num(c.loc[short, "coefficient"], 3)
        m[f"RECoef{tag}lo"] = num(c.loc[short, "ci_lo"], 3)
        m[f"RECoef{tag}hi"] = num(c.loc[short, "ci_hi"], 3)

    # R-squared of the interpretable model, observed and rescaled. The residual
    # variance comes from the same fit the coefficients do.
    reliability = float(rel.reliability.iloc[0]) if "reliability" in rel else np.nan
    if not np.isfinite(reliability):
        raise ValueError("reliability.csv has no reliability column")
    m["RERelUsed"] = num(reliability, 3)

    ev = pd.read_csv(NAT / "explained_variance.csv").iloc[0]
    m["RERsqObserved"] = num(100 * ev.r2_observed, 0)
    m["RERsqTrue"] = num(100 * ev.r2_true_between_area, 0)
    m["RESigmaResid"] = num(ev.sigma_u_residual)

    # ------------------------------------------------------- what modelling buys
    direct_row = comp[comp.model == "Direct estimate"].iloc[0]
    best_row = comp.loc[comp.mse_vs_truth.idxmin()]
    m["RERmseDirect"] = num(direct_row.rmse_vs_truth)
    m["RERmseModel"] = num(best_row.rmse_vs_truth)
    m["REMsePct"] = num(best_row.mse_vs_direct_pct, 0)
    m["REMseCut"] = num(100 - best_row.mse_vs_direct_pct, 0)
    m["RECoverage"] = num(best_row.coverage_90_pct, 0)

    # ------------------------------------------------------- jurisdictional gap
    m["RECountiesAL"] = str(len(res))
    m["RECountyResolvable"] = str(int(res.directly_resolvable.sum()))
    m["RECountyNot"] = str(int((~res.directly_resolvable).sum()))
    m["RECountyPct"] = num(100 * res.directly_resolvable.mean(), 0)
    small = cmoe[cmoe.base_size == "under 100"].iloc[0]
    m["RECountyMoeSmall"] = num(small.median_moe_exact, 1)
    m["RECountyNsmall"] = f"{int(small.counties):,}"
    big = cmoe[cmoe.base_size == "2,000+"].iloc[0]
    m["RECountyMoeBig"] = num(big.median_moe_exact, 1)
    m["RECountyNbig"] = f"{int(big.counties):,}"
    m["RECountyALimprecise"] = str(int((alc.flag == "imprecise").sum()))
    m["RECountyALn"] = str(len(alc))
    m["RECountyALworst"] = num(alc.burden_moe_approx.max(), 1)

    # ------------------------------- why the Social Security association inverts
    # The claim that Social Security dependent areas are less dense and
    # cheaper is quoted in the discussion, so it is computed here rather than
    # asserted.
    cov = pd.read_csv(NAT / "puma_covariates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    per = pd.read_csv(NAT / "puma_person.csv",
                      dtype={"state_fips": str, "PUMA": str})
    d = cov.merge(per, on=["state_fips", "PUMA"], validate="1:1")
    d["logdens"] = np.log10(d.density_per_sq_mi)
    for col, tag in (("logdens", "Dens"), ("median_gross_rent", "Rent"),
                     ("median_hh_income", "Inc")):
        sub = d[["ss_income_share_pct", col]].dropna()
        r = float(np.corrcoef(sub.ss_income_share_pct, sub[col])[0, 1])
        m[f"RESs{tag}R"] = f"{r:+.2f}"

    # ------------------------------------------------- convergence of the refits
    # Written from the data so that re-running after a refit updates the
    # paper's statement instead of leaving a stale claim in place.
    cmp_path = ROOT / "methodcmp" / "outputs" / "partb_comparison.csv"
    pb = pd.read_csv(cmp_path)
    pb = pb[pb.subset == "all"] if "all" in set(pb.subset) else pb
    # Only the Bayesian fits carry an R-hat; the frequentist base model and
    # the direct estimate have none, so dropna() already excludes them. An
    # earlier version filtered on "M0" and silently dropped two models whose
    # names mention M0's design.
    rh = pb[["model", "rhat_max"]].dropna()
    failing = rh[rh.rhat_max >= 1.01]
    worst = rh.rhat_max.max()
    n_chk = len(rh)
    if failing.empty:
        m["RERefitStatus"] = "converged"
        m["RCRefitNote"] = (
            f"All {n_chk} Bayesian fits meet the pre-specified criterion of "
            f"$\\hat R < 1.01$ on the monitored regression coefficients and "
            f"variance components, the largest being {worst:.3f}. An earlier "
            f"run at shorter chain lengths did not; the figures in "
            f"figures in this appendix come from the refitted chains.")
    else:
        # Internal tags like M0 must never reach the paper; translate them.
        label = {
            "M1  SSD (Kawano et al.), core":
                "the adapted Kawano et al.\\ model on the core covariates",
            "M1f SSD on M0's design":
                "the adapted Kawano et al.\\ model on the selected design",
            "M2  BYM on M0's design":
                "the Besag--York--Molli\\'e effect on the selected design",
            "--  BYM, core":
                "the Besag--York--Molli\\'e effect on the core covariates",
            "--  FH (Bayes), core": "the Bayesian Fay--Herriot model",
            "--  Datta-Mandal, core": "the Datta--Mandal model",
        }
        unknown = [x for x in failing.model if x not in label]
        if unknown:
            raise ValueError("No paper label for: " + "; ".join(unknown))
        names = ", ".join(sorted(label[x] for x in failing.model))
        m["RERefitStatus"] = "outstanding"
        m["RCRefitNote"] = (
            f"{len(failing)} of {n_chk} Bayesian fits do not meet the "
            f"pre-specified criterion of $\\hat R < 1.01$ on the monitored "
            f"regression coefficients and variance components, the largest "
            f"being {worst:.3f}. The affected fits are {names}. Their "
            f"reported figures therefore describe the models as fitted here "
            f"rather than the models themselves. A direct check limits the "
            f"consequence: refitting from a different seed, the area "
            f"predictions agree to within \\RCChainRmsWorst{{}} percentage "
            f"points in root mean square for every affected model, so the "
            f"predictions are reproducible across chains even where the "
            f"hyperparameters have not settled. The half-sample fits behind "
            f"the paired differences were not chain-checked.")

    # ------------------------------------------------------------------- write
    bad = [k for k in m if not k.isalpha()]
    if bad:
        raise ValueError("LaTeX command names may contain letters only; "
                         "offending keys: " + ", ".join(sorted(bad)))

    lines = ["% Generated by make_policy_numbers.py -- do not edit.",
             "% Every value is read from outputs/; see that script for sources.",
             ""]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} with {len(m)} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
