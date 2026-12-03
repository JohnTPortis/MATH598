#!/usr/bin/env python
"""Generate paper/residual_results.tex: macros for the two-measure comparison.

Reads only files written by src/residual.py. Macro names are prefixed RD to
keep them distinct from results.tex (R*), comparison_results.tex (RC*) and
policy_results.tex (RE*).

    outputs/national/residual_headline.csv
    outputs/national/residual_sweep.csv
    outputs/national/residual_agreement.csv
    outputs/national/puma_residual_income.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NAT = ROOT / "outputs" / "national"
OUT = ROOT / "paper" / "residual_results.tex"

DEFINED = "with a defined rent-to-income ratio"
ALL = "all senior renters"


def num(x, dp=2):
    return f"{float(x):,.{dp}f}"


def dollars(x):
    return f"{int(round(float(x) / 100.0) * 100):,}"


def thousands(x):
    return f"{int(round(float(x) / 100.0) * 100):,}"


def millions(x, dp=2):
    return f"{float(x) / 1e6:.{dp}f}"


def main() -> int:
    head = pd.read_csv(NAT / "residual_headline.csv")
    sweep = pd.read_csv(NAT / "residual_sweep.csv")
    agree = pd.read_csv(NAT / "residual_agreement.csv")
    pumas = pd.read_csv(NAT / "puma_residual_income.csv",
                        dtype={"state_fips": str, "PUMA": str})

    m: dict[str, str] = {}

    def pick(pop, needle):
        r = head[(head.population == pop) & head.measure.str.contains(needle)]
        if len(r) != 1:
            raise ValueError(f"{pop} / {needle}: {len(r)} rows, expected 1")
        return r.iloc[0]

    # ------------------------------------------------------------- headline
    b = pick(DEFINED, "cost burdened")
    m["RDBurden"] = num(b.pct)
    m["RDBurdenMoe"] = num(b.moe)
    m["RDBurdenHH"] = millions(b.households)

    for pop, tag in ((DEFINED, "Def"), (ALL, "All")):
        rp = pick(pop, "residual income below")
        ro = pick(pop, "rent exceeds income")
        m[f"RDPoor{tag}"] = num(rp.pct)
        m[f"RDPoor{tag}Moe"] = num(rp.moe)
        m[f"RDPoor{tag}HH"] = millions(rp.households)
        m[f"RDOver{tag}"] = num(ro.pct)
        m[f"RDOver{tag}Moe"] = num(ro.moe)
        m[f"RDOver{tag}HH"] = millions(ro.households)

    # ---------------------------------------------------------------- sweep
    rows = []
    for r in sweep.itertuples():
        mult = ("0 (rent exceeds income)" if r.multiple_of_poverty_threshold == 0
                else f"{r.multiple_of_poverty_threshold:g}$\\times$")
        rows.append(f"{mult} & {dollars(r.median_cutoff_dollars)} & "
                    f"{num(r.pct)} & {num(r.moe)} \\\\")
    m["RDSweepTable"] = "\n".join(rows)
    one = sweep[sweep.multiple_of_poverty_threshold == 1.0].iloc[0]
    m["RDSweepOneCut"] = dollars(one.median_cutoff_dollars)

    # ------------------------------------------------------------ agreement
    def cell(burdened, poor):
        r = agree[(agree.burdened == burdened) & (agree.residual_poor == poor)]
        if len(r) != 1:
            raise ValueError(f"agreement cell {burdened}/{poor}: {len(r)} rows")
        return r.iloc[0]

    tags = {(True, True): "BothYes", (True, False): "BurdenOnly",
            (False, True): "PoorOnly", (False, False): "BothNo"}
    for (bd, pr), tag in tags.items():
        c = cell(bd, pr)
        m[f"RD{tag}"] = num(c.pct_of_households)
        m[f"RD{tag}Moe"] = num(c.moe)
        m[f"RD{tag}HH"] = millions(c.households)
        m[f"RD{tag}Income"] = dollars(c.median_income)
        m[f"RD{tag}Rent"] = dollars(c.median_annual_rent)
        m[f"RD{tag}Resid"] = dollars(c.median_residual)
        m[f"RD{tag}Grpip"] = num(c.median_grpip, 0)

    disagree = float(agree.loc[~agree.agree, "pct_of_households"].sum())
    m["RDDisagree"] = num(disagree)
    m["RDAgree"] = num(100.0 - disagree)
    m["RDDisagreeHH"] = millions(agree.loc[~agree.agree, "households"].sum())

    rows = []
    for bd, pr in [(True, True), (True, False), (False, True), (False, False)]:
        c = cell(bd, pr)
        rows.append(
            f"{'Yes' if bd else 'No'} & {'Yes' if pr else 'No'} & "
            f"{num(c.pct_of_households)} & {num(c.moe)} & "
            f"{dollars(c.median_income)} & {dollars(c.median_annual_rent)} & "
            f"{dollars(c.median_residual)} & {num(c.median_grpip, 0)} \\\\")
    m["RDAgreeTable"] = "\n".join(rows)

    # ----------------------------------------------------------- area level
    # Both measures on the same footing: model-based rates from the same
    # specification. The direct-to-direct correlation is reported too, because
    # the two direct rates share sampling error (the same households drive
    # both numerators), which inflates the association between them.
    mod = pd.read_csv(NAT / "puma_residual_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    est = pd.read_csv(NAT / "puma_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    a = est[["state_fips", "PUMA", "state_abbr", "model_burden_pct",
             "model_burden_moe"]].merge(
        mod.drop(columns=["state_abbr"]), on=["state_fips", "PUMA"],
        validate="1:1")
    m["RDNpumas"] = f"{len(a):,}"
    m["RDPumaRdirect"] = (
        f"{np.corrcoef(a.direct_burden_same_basis, a.direct_residual_poor_pct)[0,1]:+.2f}")
    m["RDPumaR"] = (
        f"{np.corrcoef(a.model_burden_pct, a.model_residual_poor_pct)[0,1]:+.2f}")
    m["RDPumaRho"] = (
        f"{a.model_burden_pct.corr(a.model_residual_poor_pct, method='spearman'):+.2f}")

    a["rb"] = a.model_burden_pct.rank(ascending=False)
    a["rr"] = a.model_residual_poor_pct.rank(ascending=False)
    a["shift"] = (a.rb - a.rr).abs()
    m["RDMedianRankShift"] = f"{int(round(a['shift'].median())):,}"
    n = len(a)
    top = max(1, n // 10)
    overlap = len(set(a.nsmallest(top, "rb").index)
                  & set(a.nsmallest(top, "rr").index))
    m["RDTopDecileN"] = f"{top:,}"
    m["RDTopDecileOverlap"] = f"{overlap:,}"
    m["RDTopDecileOverlapPct"] = num(100.0 * overlap / top, 0)

    a["gap"] = a.model_residual_poor_pct - a.model_burden_pct
    m["RDGapHi"] = num(a.gap.max())
    m["RDGapLo"] = num(a.gap.min())
    m["RDGapMed"] = num(a.gap.median())
    m["RDNpumasGapPos"] = f"{int((a.gap > 0).sum()):,}"

    # How precise each measure is after modelling, so the comparison is not
    # read as sharper than it is.
    m["RDMoeBurden"] = num(a.model_burden_moe.median())
    m["RDMoeResid"] = num(a.model_residual_poor_moe.median())
    flags = mod.model_residual_poor_flag.value_counts()
    m["RDFlagResidReliable"] = f"{int(flags.get('reliable', 0)):,}"
    m["RDFlagResidCaution"] = f"{int(flags.get('use with caution', 0)):,}"
    m["RDFlagResidImprecise"] = f"{int(flags.get('imprecise', 0)):,}"

    # ------------------------------------------------------------- Alabama
    al = a[a.state_abbr == "AL"].copy()
    m["RDALnpumas"] = str(len(al))
    m["RDALburdenLo"] = num(al.model_burden_pct.min())
    m["RDALburdenHi"] = num(al.model_burden_pct.max())
    m["RDALpoorLo"] = num(al.model_residual_poor_pct.min())
    m["RDALpoorHi"] = num(al.model_residual_poor_pct.max())
    m["RDALr"] = f"{np.corrcoef(al.model_burden_pct, al.model_residual_poor_pct)[0,1]:+.2f}"
    al["rb"] = al.model_burden_pct.rank(ascending=False)
    al["rr"] = al.model_residual_poor_pct.rank(ascending=False)
    al["shift"] = (al.rb - al.rr).abs()
    m["RDALMaxRankShift"] = str(int(al["shift"].max()))
    worst = al.loc[al["shift"].idxmax()]
    m["RDALWorstPuma"] = str(worst.PUMA)
    m["RDALWorstBurdenRank"] = str(int(worst.rb))
    m["RDALWorstPoorRank"] = str(int(worst.rr))
    m["RDALWorstBurden"] = num(worst.model_burden_pct)
    m["RDALWorstPoor"] = num(worst.model_residual_poor_pct)

    bad = [k for k in m if not k.isalpha()]
    if bad:
        raise ValueError("LaTeX command names may contain letters only; "
                         "offending keys: " + ", ".join(sorted(bad)))

    lines = ["% Generated by make_residual_numbers.py -- do not edit.",
             "% Sources: outputs/national/residual_*.csv and "
             "puma_residual_income.csv", ""]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} with {len(m)} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
