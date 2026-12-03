"""Per-PUMA summary statistics.

Weighted estimates use WGTP only. WGTP1-WGTP80 are carried through to the
Parquet output untouched -- no variance or standard error is computed here,
by design. The national run computes those; see src/uncertainty.py.
"""

from __future__ import annotations

import logging

import pandas as pd

from . import audit, config

log = logging.getLogger("analyze")


def _weighted_rate(sub: pd.DataFrame, flag: str) -> float:
    """Weighted share of `flag` among records where the flag is defined."""
    valid = sub[sub[flag].notna()]
    denom = valid["WGTP"].sum()
    if denom == 0:
        return float("nan")
    return float((valid[flag] * valid["WGTP"]).sum() / denom * 100)


def puma_summary(target: pd.DataFrame, puma_geo: pd.DataFrame) -> pd.DataFrame:
    """One row per PUMA: sample size, weighted estimate, rates, missingness."""
    rows = []
    for puma, sub in target.groupby("PUMA"):
        measurable = sub[sub["grpip_measurable"]]
        rows.append({
            "PUMA": puma,
            # Unweighted sample size -- the number that decides whether a
            # direct estimate is usable at all.
            "n_unweighted": len(sub),
            "n_measurable": len(measurable),
            # Weighted household estimate.
            "wgt_households": float(sub["WGTP"].sum()),
            "wgt_households_measurable": float(measurable["WGTP"].sum()),
            "burden_rate_pct": _weighted_rate(sub, "burdened"),
            "severe_burden_rate_pct": _weighted_rate(sub, "severely_burdened"),
            "burden_rate_unweighted_pct": (
                float(measurable["burdened"].mean() * 100) if len(measurable) else float("nan")
            ),
            "median_grpip": (
                float(measurable["GRPIP"].median()) if len(measurable) else float("nan")
            ),
            "median_gross_rent_adj": (
                float(sub["GRNTP_adj"].median()) if sub["GRNTP_adj"].notna().any()
                else float("nan")
            ),
            "median_hh_income_adj": (
                float(sub["HINCP_adj"].median()) if sub["HINCP_adj"].notna().any()
                else float("nan")
            ),
        })

    summary = pd.DataFrame(rows)

    # Attach the per-PUMA missing data audit. It recomputes n_target and
    # n_measurable independently, so cross-check them and then drop the
    # duplicates rather than letting the merge create _x/_y columns.
    puma_audit = audit.per_puma_audit(target)
    check = summary.merge(puma_audit[["PUMA", "n_target", "n_measurable"]],
                          on="PUMA", how="left", suffixes=("", "_audit"))
    if check["n_target"].ne(check["n_unweighted"]).any():
        raise ValueError("Per-PUMA audit and summary sample counts disagree.")
    if check["n_measurable_audit"].ne(check["n_measurable"]).any():
        raise ValueError("Per-PUMA audit and summary measurable counts disagree.")

    summary = summary.merge(
        puma_audit.drop(columns=["n_target", "n_measurable"]),
        on="PUMA", how="left")

    # Attach geography.
    summary = summary.merge(
        puma_geo[["PUMA", "n_counties", "county_fips_list",
                  "spans_multiple_counties"]],
        on="PUMA", how="left",
    )

    # Direct-estimate reliability flag. A plotting/reporting annotation, not
    # a model: it marks which PUMAs motivate small area estimation later.
    summary["sample_adequacy"] = pd.cut(
        summary["n_unweighted"],
        bins=[-1, config.MIN_SAMPLE_MARGINAL - 1,
              config.MIN_SAMPLE_RELIABLE - 1, float("inf")],
        labels=[f"n < {config.MIN_SAMPLE_MARGINAL}",
                f"{config.MIN_SAMPLE_MARGINAL} <= n < {config.MIN_SAMPLE_RELIABLE}",
                f"n >= {config.MIN_SAMPLE_RELIABLE}"],
    )

    summary = summary.sort_values("PUMA").reset_index(drop=True)

    n_small = int((summary["n_unweighted"] < config.MIN_SAMPLE_RELIABLE).sum())
    log.info("Per-PUMA summary built for %d PUMAs", len(summary))
    log.info("Sample sizes: min=%d  median=%.0f  max=%d",
             summary["n_unweighted"].min(), summary["n_unweighted"].median(),
             summary["n_unweighted"].max())
    log.info("%d of %d PUMAs fall below the n=%d rule-of-thumb floor for a "
             "reliable direct estimate", n_small, len(summary),
             config.MIN_SAMPLE_RELIABLE)
    return summary


def statewide_estimates(target: pd.DataFrame) -> dict:
    """Statewide headline numbers for the text report."""
    measurable = target[target["grpip_measurable"]]
    total_w = float(target["WGTP"].sum())
    meas_w = float(measurable["WGTP"].sum())

    return {
        "n_unweighted": len(target),
        "n_measurable": len(measurable),
        "wgt_households": total_w,
        "wgt_households_measurable": meas_w,
        "wgt_households_dropped": total_w - meas_w,
        "burden_rate_pct": _weighted_rate(target, "burdened"),
        "severe_burden_rate_pct": _weighted_rate(target, "severely_burdened"),
        "wgt_burdened": float(
            (measurable["burdened"] * measurable["WGTP"]).sum()),
        "wgt_severely_burdened": float(
            (measurable["severely_burdened"] * measurable["WGTP"]).sum()),
        "median_grpip": float(measurable["GRPIP"].median()),
        "median_gross_rent_adj": float(target["GRNTP_adj"].median()),
        "median_hh_income_adj": float(target["HINCP_adj"].median()),
        "n_topcoded": int(measurable["grpip_topcoded"].sum()),
        "wgt_topcoded": float(
            (measurable["grpip_topcoded"] * measurable["WGTP"]).sum()),
    }


def build_output_table(target: pd.DataFrame) -> pd.DataFrame:
    """Assemble the cleaned household-level table for Parquet output.

    One row per senior renter household. Replicate weights are retained
    untouched for later variance estimation.
    """
    flags = audit.present_allocation_flags(target)
    cols = [
        "SERIALNO", "PUMA", "ST", "TEN", "HHT", "NP", "TYPEHUGQ",
        "HHLDRAGEP", "GRPIP", "GRNTP", "GRNTP_adj", "HINCP", "HINCP_adj",
        "ADJINC", "ADJHSG", "ADJINC_factor", "ADJHSG_factor",
        "burdened", "severely_burdened", "grpip_topcoded", "grpip_measurable",
        "cat2_renter_nonpositive_income", "cat3_topcoded_grpip",
        "cat4_any_allocated", "cat5_unexplained_null", "hincp_null",
        "n_counties", "county_fips_list", "spans_multiple_counties",
        "WGTP",
    ]
    cols += flags + [f"alloc_{f}" for f in flags]
    cols += [c for c in config.REPLICATE_WEIGHTS if c in target.columns]

    missing = [c for c in cols if c not in target.columns]
    if missing:
        raise KeyError(f"Output columns missing from the target frame: {missing}")

    out = target[cols].copy()
    n_reps = sum(1 for c in config.REPLICATE_WEIGHTS if c in out.columns)
    log.info("Output table: %d rows x %d columns (%d replicate weights "
             "retained, unused)", len(out), out.shape[1], n_reps)
    return out
