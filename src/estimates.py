"""Model-based burden estimates for every PUMA: the paper's deliverable.

`models.py` compares estimators and reports coefficients. It never wrote out
the estimates themselves, which is what anyone trying to target a program
would actually use. This module fits the specification that validated best
and writes one row per PUMA: the direct estimate with its margin of error,
the model-based estimate with its own interval, how much weight the model put
on the area's own data, and the implied number of households.

Two outcomes are produced on the same design: cost burden (rent above 30% of
income) and severe burden (above 50%).

Nothing here re-estimates the sampling variances or touches the Alabama
pipeline. It reads the national PUMA table and the covariates, fits, and
writes.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import correlate, models, national
from . import uncertainty as U

log = logging.getLogger(__name__)

OUT_DIR = national.OUT_DIR
ESTIMATES_CSV = OUT_DIR / "puma_model_estimates.csv"
CONCENTRATION_CSV = OUT_DIR / "burden_concentration.csv"
ALABAMA_CSV = OUT_DIR / "alabama_model_estimates.csv"

# The specification with the best held-out error in model_comparison.csv.
SELECTED = "Covariates + pooling + state + similarity"

# Reported coefficients come from the compact model instead: adding state and
# similarity dummies leaves the four covariates explaining only what those
# groupings do not, which is not the association a reader wants quoted.
INTERPRETABLE = "Covariates + pooling"


def _psi(moe: np.ndarray) -> np.ndarray:
    """Sampling variance implied by a 90% margin of error."""
    return (np.asarray(moe, float) / U.Z90) ** 2


def _counts(rate_pct: np.ndarray, rate_moe: np.ndarray,
            households: np.ndarray, hh_moe: np.ndarray) -> tuple:
    """Households at or above the threshold, and its margin of error.

    Delta method on the product of a rate and a total, treating the two as
    independent. The rate dominates: household totals are far better measured
    than the rates applied to them.
    """
    r = np.asarray(rate_pct, float) / 100.0
    r_var = (np.asarray(rate_moe, float) / U.Z90 / 100.0) ** 2
    h = np.asarray(households, float)
    h_var = (np.asarray(hh_moe, float) / U.Z90) ** 2
    count = r * h
    var = h ** 2 * r_var + r ** 2 * h_var
    return count, U.Z90 * np.sqrt(var)


def fit_outcome(df: pd.DataFrame, rate_col: str, moe_col: str,
                spec: str = SELECTED) -> dict:
    """Fit one outcome on the selected design and return the EBLUP."""
    y = df[rate_col].to_numpy(float)
    psi = _psi(df[moe_col])
    if not np.isfinite(y).all() or not np.isfinite(psi).all():
        raise ValueError(f"{rate_col} or {moe_col} has missing values; "
                         "every PUMA must carry an estimate and a margin")
    m = models.candidate_models(y, psi, df, models.CORE_COVARIATES)[spec]
    fit = m["fit"]
    mse = np.asarray(m["mse"], float)
    if (mse < 0).any():
        raise ValueError("Negative EBLUP mean squared error; the fit is wrong")
    return {
        "eblup": np.asarray(m["pred"], float),
        "moe": U.Z90 * np.sqrt(mse),
        "gamma": np.asarray(fit["gamma"], float),
        "sigma_u": float(np.sqrt(fit["sigma2_u"])),
        "synthetic": np.asarray(fit["synthetic"], float),
        "resid": np.asarray(fit["resid"], float),
        "fit": fit,
    }


def build(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per PUMA, both outcomes, direct and model-based."""
    if df is None:
        df = correlate.load()
    df = df.sort_values(["state_fips", "PUMA"]).reset_index(drop=True)

    burden = fit_outcome(df, "burden_rate_pct", "burden_moe")
    severe = fit_outcome(df, "severe_burden_rate_pct", "severe_moe")

    log.info("Fitted '%s' on %d PUMAs", SELECTED, len(df))
    for label, r in (("burden", burden), ("severe burden", severe)):
        log.info("  %-14s sigma_u = %4.2f points, mean weight on the area's "
                 "own estimate = %.0f%%, median MOE %.2f -> %.2f points",
                 label, r["sigma_u"], r["gamma"].mean() * 100,
                 float(np.median(df[("burden_moe" if label == "burden"
                                     else "severe_moe")])),
                 float(np.median(r["moe"])))

    hh = df.wgt_measurable.to_numpy(float)
    hh_moe = df.wgt_households_moe.to_numpy(float)

    d_cnt, d_cnt_moe = _counts(df.burden_rate_pct, df.burden_moe, hh, hh_moe)
    m_cnt, m_cnt_moe = _counts(burden["eblup"], burden["moe"], hh, hh_moe)
    ds_cnt, ds_cnt_moe = _counts(df.severe_burden_rate_pct, df.severe_moe,
                                 hh, hh_moe)
    ms_cnt, ms_cnt_moe = _counts(severe["eblup"], severe["moe"], hh, hh_moe)

    out = pd.DataFrame({
        "state_fips": df.state_fips, "state_abbr": df.state_abbr,
        "state_name": df.state_name, "PUMA": df.PUMA,
        "n_unweighted": df.n_unweighted,
        "senior_renter_households": hh,
        "senior_renter_households_moe": hh_moe,

        "direct_burden_pct": df.burden_rate_pct,
        "direct_burden_moe": df.burden_moe,
        "direct_burden_flag": df.burden_flag,
        "model_burden_pct": burden["eblup"],
        "model_burden_moe": burden["moe"],
        "model_burden_lo": burden["eblup"] - burden["moe"],
        "model_burden_hi": burden["eblup"] + burden["moe"],
        "burden_weight_on_direct": burden["gamma"],
        # The same reliability standard the direct estimates are judged by,
        # applied to the modelled ones. "An estimate exists for every area" is
        # not the same claim as "every estimate is precise".
        "model_burden_flag": U.flag(
            burden["eblup"], burden["moe"],
            burden["moe"] / U.Z90 / np.maximum(burden["eblup"], 1e-9)),
        "moe_reduction_pct": 100.0 * (1.0 - burden["moe"]
                                      / df.burden_moe.to_numpy(float)),

        "direct_severe_pct": df.severe_burden_rate_pct,
        "direct_severe_moe": df.severe_moe,
        "model_severe_pct": severe["eblup"],
        "model_severe_moe": severe["moe"],
        "model_severe_lo": severe["eblup"] - severe["moe"],
        "model_severe_hi": severe["eblup"] + severe["moe"],
        "severe_weight_on_direct": severe["gamma"],

        "direct_burdened_households": d_cnt,
        "direct_burdened_households_moe": d_cnt_moe,
        "model_burdened_households": m_cnt,
        "model_burdened_households_moe": m_cnt_moe,
        "direct_severe_households": ds_cnt,
        "direct_severe_households_moe": ds_cnt_moe,
        "model_severe_households": ms_cnt,
        "model_severe_households_moe": ms_cnt_moe,

        "zero_income_pct": df.zero_income_pct,
        "zero_income_households": df.zero_income_wgt,
    })

    # The interval must bracket the point estimate, and a rate must be a rate.
    if (out.model_burden_lo > out.model_burden_pct).any():
        raise ValueError("Interval does not contain the point estimate")
    for col in ("model_burden_pct", "model_severe_pct"):
        if not out[col].between(0, 100).all():
            raise ValueError(f"{col} outside 0-100; the fit is wrong")
    if (out.model_severe_pct > out.model_burden_pct + 1e-9).any():
        n = int((out.model_severe_pct > out.model_burden_pct + 1e-9).sum())
        log.warning("%d PUMAs have a modelled severe rate above the modelled "
                    "overall rate; the two outcomes are fitted separately and "
                    "are not constrained to nest", n)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(ESTIMATES_CSV, index=False)
    log.info("Wrote %s (%d PUMAs)", ESTIMATES_CSV.name, len(out))

    al = out[out.state_abbr == "AL"].sort_values("model_burden_pct",
                                                 ascending=False)
    al.to_csv(ALABAMA_CSV, index=False)
    log.info("Wrote %s (%d PUMAs)", ALABAMA_CSV.name, len(al))
    return out


def concentration(est: pd.DataFrame, national_rate: float,
                  national_severe: float) -> pd.DataFrame:
    """Which areas are separably above or below the national rate.

    An area counts as above only if its whole interval is above. This is the
    honest form of "where is burden concentrated": the areas that can be
    distinguished from the country as a whole, rather than a ranking whose
    order the data does not support.
    """
    rows = []
    for label, pct, moe, cnt in (
            ("cost burden", "model_burden_pct", "model_burden_moe",
             "model_burdened_households"),
            ("severe burden", "model_severe_pct", "model_severe_moe",
             "model_severe_households")):
        lo = est[pct] - est[moe]
        hi = est[pct] + est[moe]
        # Each outcome is compared against its own national rate, so "above"
        # always means above the country on the same measure.
        ref = national_rate if label == "cost burden" else national_severe
        above, below = lo > ref, hi < ref
        same = ~above & ~below
        for group, mask in (("separably above", above),
                            ("not distinguishable", same),
                            ("separably below", below)):
            rows.append({
                "outcome": label, "reference_pct": ref, "group": group,
                "n_pumas": int(mask.sum()),
                "senior_renter_households":
                    float(est.loc[mask, "senior_renter_households"].sum()),
                "households_at_or_above":
                    float(est.loc[mask, cnt].sum()),
                "median_rate_pct": float(est.loc[mask, pct].median())
                    if mask.any() else float("nan"),
            })
    out = pd.DataFrame(rows)
    out.to_csv(CONCENTRATION_CSV, index=False)
    log.info("Wrote %s", CONCENTRATION_CSV.name)
    return out


def separability(est: pd.DataFrame, top: int = 10) -> dict:
    """How far down the ranking the top areas cannot be told apart.

    Counts the PUMAs whose interval overlaps that of the highest-ranked area,
    and those overlapping the `top`-th. A ranking is only reportable to the
    depth these counts allow.
    """
    s = est.sort_values("model_burden_pct", ascending=False).reset_index(drop=True)
    lo = s.model_burden_pct - s.model_burden_moe
    hi = s.model_burden_pct + s.model_burden_moe
    overlap_first = int(((lo <= hi.iloc[0]) & (hi >= lo.iloc[0])).sum())
    overlap_topn = int(((lo <= hi.iloc[top - 1]) & (hi >= lo.iloc[top - 1])).sum())
    # The lowest rank whose interval still reaches the first-ranked area's.
    reach = int(np.max(np.where((lo <= hi.iloc[0]) & (hi >= lo.iloc[0]))[0]) + 1)
    return {"overlap_with_first": overlap_first,
            f"overlap_with_rank{top}": overlap_topn,
            "deepest_rank_overlapping_first": reach,
            "top_rate": float(s.model_burden_pct.iloc[0]),
            "top_moe": float(s.model_burden_moe.iloc[0])}


def explained_variance(df: pd.DataFrame, reliability: float) -> pd.DataFrame:
    """Share of variation the covariates account for, both ways of counting.

    The observed share divides by the variance of the direct estimates, which
    contains sampling noise, so it understates what the covariates do against
    the true rates. Dividing by the reliability rescales it to the true
    between-area variance and inherits every assumption behind that figure.
    Both are reported; the observed one is the default.
    """
    y = df.burden_rate_pct.to_numpy(float)
    psi = _psi(df.burden_moe)
    rows = []
    for label, shorts in (("covariates only", models.CORE_COVARIATES),):
        X, _ = models.design(df, shorts)
        fit = models.fit_fh(y, X, psi)
        obs = 1.0 - float(np.var(fit["resid"])) / float(np.var(y))
        rows.append({"model": label,
                     "r2_observed": obs,
                     "r2_true_between_area": min(obs / reliability, 1.0),
                     "reliability_used": reliability,
                     "sigma_u_residual": float(np.sqrt(fit["sigma2_u"]))})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "explained_variance.csv", index=False)
    log.info("Variation accounted for by the covariates: %.1f%% of observed, "
             "%.1f%% of the implied true between-area variance",
             100 * rows[0]["r2_observed"], 100 * rows[0]["r2_true_between_area"])
    return out


def build_all() -> dict:
    """Everything this module produces, with the log a reader needs."""
    us = pd.read_csv(OUT_DIR / "us_summary.csv")
    national_rate = float(us.burden_rate_pct.iloc[0])
    national_severe = float(us.severe_burden_rate_pct.iloc[0])

    rel = pd.read_csv(OUT_DIR / "reliability.csv")
    reliability = float(rel.loc[rel.subset == "all areas", "reliability"].iloc[0])

    df = correlate.load().sort_values(["state_fips", "PUMA"]).reset_index(drop=True)
    est = build(df)
    con = concentration(est, national_rate, national_severe)
    sep = separability(est)
    ev = explained_variance(df, reliability)

    log.info("=" * 78)
    log.info("WHERE BURDEN CONCENTRATES (reference: national rate %.2f%%)",
             national_rate)
    log.info("=" * 78)
    for r in con.itertuples():
        log.info("  %-14s %-22s %4d PUMAs, %9.0f senior renter households",
                 r.outcome, r.group, r.n_pumas, r.senior_renter_households)
    log.info("Ranking depth: the highest-ranked PUMA's interval overlaps %d "
             "others, reaching as far down as rank %d",
             sep["overlap_with_first"] - 1, sep["deepest_rank_overlapping_first"])

    med_direct = float(est.direct_burden_moe.median())
    med_model = float(est.model_burden_moe.median())
    log.info("Median margin of error: %.2f points direct -> %.2f points "
             "modelled (%.0f%% narrower)", med_direct, med_model,
             100 * (1 - med_model / med_direct))
    return {"estimates": est, "concentration": con, "separability": sep,
            "explained_variance": ev, "national_rate": national_rate}


# --------------------------------------------------------------------------
# The residual income measure, fitted on the same design.
# --------------------------------------------------------------------------
RESIDUAL_CSV = OUT_DIR / "puma_residual_model_estimates.csv"


def build_residual() -> pd.DataFrame:
    """Model-based residual income poverty rate, same specification as burden.

    Comparing a modelled burden rate against a direct residual poverty rate
    would confound the difference between the measures with the difference
    between a modelled and an unmodelled estimate. Both are fitted here so the
    comparison is like for like, and the direct rates are carried alongside so
    either footing can be used.
    """
    res = pd.read_csv(OUT_DIR / "puma_residual_income.csv",
                      dtype={"state_fips": str, "PUMA": str})
    df = correlate.load().merge(
        res[["state_fips", "PUMA", "residual_poor_pct", "residual_poor_moe",
             "burden_pct", "burden_moe"]].rename(
                 columns={"burden_pct": "direct_burden_same_basis",
                          "burden_moe": "direct_burden_same_basis_moe"}),
        on=["state_fips", "PUMA"], how="left", validate="1:1")
    miss = int(df.residual_poor_pct.isna().sum())
    if miss:
        raise ValueError(f"{miss} PUMAs have no residual income rate")
    df = df.sort_values(["state_fips", "PUMA"]).reset_index(drop=True)

    fit = fit_outcome(df, "residual_poor_pct", "residual_poor_moe")
    log.info("Residual income poverty: sigma_u = %.2f points, mean weight on "
             "the area's own estimate = %.0f%%, median MOE %.2f -> %.2f",
             fit["sigma_u"], fit["gamma"].mean() * 100,
             float(np.median(df.residual_poor_moe)), float(np.median(fit["moe"])))

    out = pd.DataFrame({
        "state_fips": df.state_fips, "state_abbr": df.state_abbr,
        "PUMA": df.PUMA,
        "direct_residual_poor_pct": df.residual_poor_pct,
        "direct_residual_poor_moe": df.residual_poor_moe,
        "model_residual_poor_pct": fit["eblup"],
        "model_residual_poor_moe": fit["moe"],
        "residual_weight_on_direct": fit["gamma"],
        "model_residual_poor_flag": U.flag(
            fit["eblup"], fit["moe"],
            fit["moe"] / U.Z90 / np.maximum(fit["eblup"], 1e-9)),
        "direct_burden_same_basis": df.direct_burden_same_basis,
        "direct_burden_same_basis_moe": df.direct_burden_same_basis_moe,
    })
    out.to_csv(RESIDUAL_CSV, index=False)
    log.info("Wrote %s (%d PUMAs)", RESIDUAL_CSV.name, len(out))
    return out


if __name__ == "__main__":                                      # pragma: no cover
    from .logging_setup import setup_logging
    setup_logging()
    build_all()
    build_residual()
