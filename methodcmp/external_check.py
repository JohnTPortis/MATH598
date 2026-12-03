"""Consistency check against published ACS table B25072.

B25072 is age of householder by gross rent as a percentage of household
income, published by county. Our estimates are by PUMA. The two nest only
where a county is exactly the union of whole PUMAs -- which happens for large
counties that several PUMAs tile -- so the check is restricted to those, and
no comparison is attempted anywhere else.

**This is a consistency check, not independent ground truth.** B25072 and PUMS
are built from the same underlying ACS sample, so agreement cannot validate
either one. What it can do is catch a gross error: if a model's county
aggregate sat far outside the published MOE across many counties, something
would be wrong with the model, the crosswalk, or the target definition.

The county-level burden rate is derived from B25072's own cells, exactly as
`src/published.py` already does it, and carries the Census approximation for a
derived proportion's MOE -- an approximation `src/published.py` validates
against B25070's replicate tables.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config, published

log = logging.getLogger("methodcmp.external")

XWALK = config.RAW_DIR / "2020_Census_Tract_to_2020_PUMA.txt"


def county_puma_nesting() -> pd.DataFrame:
    """Which counties are exactly the union of whole PUMAs.

    A PUMA is 'wholly inside' a county when every tract of that PUMA lies in
    that county. A county qualifies when every PUMA intersecting it is wholly
    inside it.
    """
    x = pd.read_csv(XWALK, dtype=str).rename(columns=lambda c: c.strip())
    x.columns = [c.replace("﻿", "") for c in x.columns]
    x["state_fips"] = x["STATEFP"].str.zfill(2)
    x["county_fips"] = x["state_fips"] + x["COUNTYFP"].str.zfill(3)
    x["PUMA"] = x["PUMA5CE"].str.zfill(5)

    # Number of distinct counties each PUMA touches.
    puma_counties = (x.groupby(["state_fips", "PUMA"])["county_fips"]
                     .nunique().rename("n_counties").reset_index())
    whole = puma_counties[puma_counties.n_counties == 1][["state_fips", "PUMA"]]

    pairs = (x[["state_fips", "county_fips", "PUMA"]].drop_duplicates()
             .merge(whole, on=["state_fips", "PUMA"], how="left",
                    indicator=True))
    pairs["puma_whole"] = pairs["_merge"] == "both"
    ok = (pairs.groupby("county_fips")["puma_whole"].all()
          .rename("county_tiled").reset_index())
    out = pairs.drop(columns="_merge").merge(ok, on="county_fips")
    out = out[out.county_tiled].drop(columns=["county_tiled", "puma_whole"])
    log.info("%d counties are exactly the union of whole PUMAs, covering "
             "%d PUMAs", out.county_fips.nunique(), len(out))
    return out.reset_index(drop=True)


def published_counties() -> pd.DataFrame:
    """County senior-renter burden rate and 90% MOE from B25072."""
    pub = published._b25072("0500000US")
    pub["county_fips"] = pub.GEO_ID.str[-5:]
    return pub[["county_fips", "base_households", "burden_pct",
                "burden_moe_approx"]].rename(columns={
                    "burden_pct": "published_pct",
                    "burden_moe_approx": "published_moe"})


def compare(ctx: dict) -> pd.DataFrame:
    """Aggregate each model's PUMA estimates to county and compare."""
    nest = county_puma_nesting()
    pub = published_counties()
    df = ctx["df"]

    # Weight PUMAs by their measurable senior-renter households.
    w = df["wgt_measurable"] if "wgt_measurable" in df else df["n"]
    base = pd.DataFrame({
        "state_fips": df["state_fips"], "PUMA": df["PUMA"],
        "w": np.asarray(w, dtype=float),
    })
    for name, fit in ctx["results"].items():
        base[name] = fit["full"]["pred"]
    base["Direct estimate"] = ctx["y_full"]

    j = nest.merge(base, on=["state_fips", "PUMA"], how="inner")
    models = [c for c in base.columns
              if c not in ("state_fips", "PUMA", "w")]

    rows = []
    for cty, g in j.groupby("county_fips"):
        if g["w"].sum() <= 0:
            continue
        rec = {"county_fips": cty, "n_pumas": len(g),
               "weight": float(g["w"].sum())}
        for m in models:
            rec[m] = float(np.average(g[m], weights=g["w"]))
        rows.append(rec)
    agg = pd.DataFrame(rows).merge(pub, on="county_fips", how="inner")
    agg = agg[agg.base_households > 0].copy()

    out = []
    for m in models:
        d = agg[m] - agg["published_pct"]
        inside = np.abs(d) <= agg["published_moe"]
        out.append({
            "model": m, "n_counties": len(agg),
            "mean_diff_pp": float(d.mean()),
            "mean_abs_diff_pp": float(np.abs(d).mean()),
            "rmse_pp": float(np.sqrt(np.mean(d ** 2))),
            "within_published_moe_pct": 100 * float(inside.mean()),
            "corr": float(np.corrcoef(agg[m], agg["published_pct"])[0, 1]),
        })
    return pd.DataFrame(out), agg
