"""PUMA <-> county crosswalk, and the resolvability classification.

This module exists to document the central limitation of the project: PUMS
identifies PUMAs and never counties. A PUMA is built from whole counties or
whole pieces of one county, with a minimum population of 100,000, so the
mapping is many-to-many in exactly two directions:

  * one PUMA covering several counties  -> those counties are NOT separately
    resolvable from microdata
  * several PUMAs inside one county     -> resolution is finer than county

Only a county that is exactly one whole PUMA is directly resolvable.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger("crosswalk")

# Classification labels, used by both the tables and the choropleth legend.
RESOLVABLE = "1:1 with a PUMA (resolvable)"
SHARED = "Shares a PUMA with other counties (NOT resolvable)"
SUBDIVIDED = "Subdivided into multiple PUMAs (finer than county)"
MIXED = "Mixed: multiple PUMAs, at least one shared (NOT resolvable)"


def build_crosswalk(tract_file: Path, pums_pumas: set[str]) -> pd.DataFrame:
    """Build the Alabama PUMA-county crosswalk from the tract relationship file.

    Tract GEOIDs carry their county FIPS, so collapsing the tract-to-PUMA
    file to unique (county, PUMA) pairs gives an exact crosswalk.
    """
    df = pd.read_csv(
        tract_file,
        dtype={"STATEFP": str, "COUNTYFP": str, "TRACTCE": str, "PUMA5CE": str},
        encoding="utf-8-sig",
    )
    log.info("Tract-to-PUMA relationship file: %d national tract records", len(df))

    al = df[df["STATEFP"] == config.STATE_FIPS].copy()
    if al.empty:
        raise ValueError(
            f"No records for STATEFP={config.STATE_FIPS} in {tract_file}. "
            "The relationship file layout may have changed."
        )
    log.info("Alabama tracts: %d", len(al))

    al["PUMA"] = al["PUMA5CE"].str.zfill(5)
    al["county_fips"] = al["STATEFP"] + al["COUNTYFP"]

    xwalk = (
        al.groupby(["county_fips", "COUNTYFP", "PUMA"], as_index=False)
          .agg(n_tracts=("TRACTCE", "size"))
          .rename(columns={"COUNTYFP": "county_code"})
    )

    _verify_vintage(set(xwalk["PUMA"]), pums_pumas)
    log.info("Crosswalk: %d counties x %d PUMAs -> %d county-PUMA pairs",
             xwalk["county_fips"].nunique(), xwalk["PUMA"].nunique(), len(xwalk))
    return xwalk


def _verify_vintage(xwalk_pumas: set[str], pums_pumas: set[str]) -> None:
    """Confirm the crosswalk PUMA vintage matches the PUMS file.

    2010 and 2020 PUMA definitions differ, and silently mixing them would
    corrupt every geographic result, so a mismatch is fatal.
    """
    log.info("PUMA VINTAGE (crosswalk source): %s Census PUMAs",
             config.CROSSWALK_PUMA_VINTAGE)

    only_xwalk = sorted(xwalk_pumas - pums_pumas)
    only_pums = sorted(pums_pumas - xwalk_pumas)

    if only_xwalk or only_pums:
        raise ValueError(
            "PUMA vintage mismatch between the crosswalk and the PUMS file.\n"
            f"  crosswalk PUMAs: {len(xwalk_pumas)}, PUMS PUMAs: {len(pums_pumas)}\n"
            f"  in crosswalk only: {only_xwalk}\n"
            f"  in PUMS only:      {only_pums}\n"
            "2010 and 2020 PUMA definitions differ. Do not proceed."
        )

    log.info("PUMA VINTAGE CONFIRMED: crosswalk and PUMS agree exactly on "
             "all %d Alabama PUMA codes (%s vintage)",
             len(pums_pumas), config.CROSSWALK_PUMA_VINTAGE)


def classify_counties(xwalk: pd.DataFrame,
                      county_names: pd.DataFrame | None = None) -> pd.DataFrame:
    """Classify every Alabama county by whether PUMS can resolve it.

    Returns one row per county with its PUMA count, the number of counties
    sharing each of its PUMAs, and a resolvability label.
    """
    pumas_per_county = xwalk.groupby("county_fips")["PUMA"].nunique()
    counties_per_puma = xwalk.groupby("PUMA")["county_fips"].nunique()

    rows = []
    for county, grp in xwalk.groupby("county_fips"):
        pumas = sorted(grp["PUMA"])
        n_pumas = pumas_per_county[county]
        shares_any = any(counties_per_puma[p] > 1 for p in pumas)

        if n_pumas == 1 and not shares_any:
            label = RESOLVABLE
        elif n_pumas == 1 and shares_any:
            label = SHARED
        elif n_pumas > 1 and not shares_any:
            label = SUBDIVIDED
        else:
            label = MIXED

        rows.append({
            "county_fips": county,
            "n_pumas": int(n_pumas),
            "pumas": ";".join(pumas),
            "max_counties_in_any_puma": int(max(counties_per_puma[p] for p in pumas)),
            "resolvability": label,
            "directly_resolvable": label in (RESOLVABLE, SUBDIVIDED),
        })

    out = pd.DataFrame(rows).sort_values("county_fips").reset_index(drop=True)

    if county_names is not None:
        out = out.merge(county_names, on="county_fips", how="left")
        missing = out["county_name"].isna().sum()
        if missing:
            log.warning("%d counties had no name match in the shapefile", missing)

    counts = out["resolvability"].value_counts()
    log.info("County resolvability:")
    for label, n in counts.items():
        log.info("  %-52s %2d", label, n)
    return out


def summarize_pumas(xwalk: pd.DataFrame) -> pd.DataFrame:
    """One row per PUMA: how many counties it spans and what that implies."""
    grp = xwalk.groupby("PUMA").agg(
        n_counties=("county_fips", "nunique"),
        county_fips_list=("county_fips", lambda s: ";".join(sorted(set(s)))),
    ).reset_index()
    grp["spans_multiple_counties"] = grp["n_counties"] > 1
    return grp


def resolvability_counts(county_class: pd.DataFrame) -> dict[str, int]:
    """Headline numbers for the text report."""
    vc = county_class["resolvability"].value_counts().to_dict()
    return {
        "total_counties": len(county_class),
        "resolvable_1to1": vc.get(RESOLVABLE, 0),
        "subdivided": vc.get(SUBDIVIDED, 0),
        "shared": vc.get(SHARED, 0),
        "mixed": vc.get(MIXED, 0),
        "not_resolvable": vc.get(SHARED, 0) + vc.get(MIXED, 0),
    }
