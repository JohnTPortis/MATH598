"""Per-PUMA covariates that do not come from PUMS.

Two of them, both requested as tests of whether something outside the housing
data predicts senior renter cost burden:

- **Republican vote share**, from the 2024 county presidential results. PUMAs
  and counties do not nest, so county results are allocated to PUMAs through
  the Census tract-to-PUMA relationship file.
- **Distance to the coast**, from each PUMA's interior point to the nearest
  TIGER coastline, in kilometres.

Both are joined on the same (state_fips, PUMA) key as the PUMS covariates and
written to one CSV. Nothing here is modelled; these are area descriptions.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config, national
from .download import download_file
from .geography import _read_zipped_shapefile

log = logging.getLogger("external")

OUT_DIR = national.OUT_DIR
EXTERNAL_CSV = OUT_DIR / "puma_external.csv"
STATE_EXTERNAL_CSV = OUT_DIR / "state_external.csv"

ELECTION_URL = ("https://raw.githubusercontent.com/tonmcg/"
                "US_County_Level_Election_Results_08-24/master/"
                "2024_US_County_Level_Presidential_Results.csv")
ELECTION_CSV = config.RAW_DIR / "external" / "county_pres_2024.csv"

COASTLINE_URL = ("https://www2.census.gov/geo/tiger/TIGER2023/COASTLINE/"
                 "tl_2023_us_coastline.zip")
COASTLINE_ZIP = config.SHAPEFILE_DIR / "tl_2023_us_coastline.zip"

METRES_PER_KM = 1000.0


def county_to_puma_weights() -> pd.DataFrame:
    """How much of each PUMA sits in each county, by tract count.

    The relationship file lists every tract's PUMA and county, but carries no
    population, so tracts are counted rather than weighted. Census tracts are
    drawn to hold roughly 4,000 people, which makes a tract count a reasonable
    population proxy -- good enough to allocate a county-level rate, but not
    exact, and that is the main limitation of the vote-share covariate.
    """
    path = download_file(config.TRACT_TO_PUMA_URL,
                         config.RAW_DIR / "2020_Census_Tract_to_2020_PUMA.txt")
    rel = pd.read_csv(path, dtype=str)
    rel = rel[~rel.STATEFP.isin(national.EXCLUDED_STATE_FIPS)]
    rel["county_fips"] = rel.STATEFP + rel.COUNTYFP

    w = (rel.groupby(["STATEFP", "PUMA5CE", "county_fips"]).size()
         .rename("tracts").reset_index()
         .rename(columns={"STATEFP": "state_fips", "PUMA5CE": "PUMA"}))
    log.info("County-to-PUMA weights: %d county-PUMA pairs over %d PUMAs",
             len(w), w.groupby(["state_fips", "PUMA"]).ngroups)
    return w


def republican_share(force: bool = False) -> pd.DataFrame:
    """Two-party Republican vote share per PUMA, 2024 presidential."""
    path = download_file(ELECTION_URL, ELECTION_CSV, force=force)
    votes = pd.read_csv(path, dtype={"county_fips": str})
    votes["county_fips"] = votes.county_fips.str.zfill(5)
    two_party = votes.votes_gop + votes.votes_dem
    votes = votes.assign(rep_share=votes.votes_gop / two_party * 100.0)
    votes = votes[["county_fips", "rep_share", "total_votes"]]

    # Alaska reports presidential results by house district, numbered 02001
    # to 02040, not by borough. Three real borough codes (02013, 02016,
    # 02020) fall inside that range, so a plain join silently matches them to
    # unrelated districts. Drop the state rather than carry wrong values; its
    # statewide total is still valid, because summing every district gives
    # the state, and that is what the state-level figure uses.
    AK = "02"
    before = len(votes)
    votes = votes[~votes.county_fips.str.startswith(AK)]
    log.info("Dropped %d Alaska district rows: they are house districts, not "
             "boroughs, and cannot be allocated to PUMAs", before - len(votes))

    w = county_to_puma_weights()
    j = w.merge(votes, on="county_fips", how="left")

    # Counties with no result are reported rather than silently dropped: a
    # vintage mismatch here would quietly bias every PUMA that touches them.
    missing = j[j.rep_share.isna()].county_fips.unique()
    if len(missing):
        log.warning("No 2024 result for %d county code(s), e.g. %s; PUMAs "
                    "touching only these get no vote share",
                    len(missing), sorted(missing)[:5])

    j = j.dropna(subset=["rep_share"])
    j["wt"] = j.tracts
    out = (j.groupby(["state_fips", "PUMA"])
           .apply(lambda g: np.average(g.rep_share, weights=g.wt),
                  include_groups=False)
           .rename("rep_vote_share_pct").reset_index())
    log.info("Republican vote share for %d PUMAs (%.1f%% to %.1f%%)",
             len(out), out.rep_vote_share_pct.min(), out.rep_vote_share_pct.max())
    return out


def _coast_crs_groups() -> dict[str, str]:
    """Which projection to measure distance in, by state."""
    from .national_map import HAWAII_CRS
    return {"02": "EPSG:3338", "15": HAWAII_CRS}


def coast_distance(force: bool = False) -> pd.DataFrame:
    """Kilometres from each PUMA's interior point to the nearest coastline.

    Distance is measured in an equal-area projection appropriate to the
    region -- Conus Albers for the lower 48, and Alaska's and Hawaii's own
    projections for those -- because a single national projection distorts
    distance badly at those latitudes.
    """
    import geopandas as gpd
    import shapely
    from .national_map import PUMA_DIR, PUMA_URL, HAWAII_CRS

    path = download_file(COASTLINE_URL, COASTLINE_ZIP, force=force)
    coast = _read_zipped_shapefile(path)
    log.info("Coastline: %d line features", len(coast))

    states = pd.read_csv(national.STATE_CSV, dtype={"state_fips": str})
    special = _coast_crs_groups()
    groups: dict[str, list[str]] = {}
    for fips in sorted(states.state_fips):
        groups.setdefault(special.get(fips, "EPSG:5070"), []).append(fips)

    out = []
    for crs, fips_list in groups.items():
        line = coast.to_crs(crs)
        tree = shapely.STRtree(line.geometry.values)
        for fips in fips_list:
            gdf = _read_zipped_shapefile(
                download_file(PUMA_URL.format(fips),
                              PUMA_DIR / f"tl_{config.SHAPEFILE_YEAR}_{fips}_puma20.zip")
            ).to_crs(crs)
            # representative_point is inside the polygon even when the shape
            # is concave or split across islands; a centroid need not be.
            pts = gdf.geometry.representative_point().values
            # all_matches=False returns exactly one nearest line per point,
            # so the result stays 1-D; the default pairs them 2-D for ties.
            _, dist = tree.query_nearest(pts, return_distance=True,
                                         all_matches=False)
            dist = np.asarray(dist, dtype=float) / METRES_PER_KM
            out.append(pd.DataFrame({
                "state_fips": gdf.STATEFP20.astype(str).str.zfill(2).values,
                "PUMA": gdf.PUMACE20.astype(str).str.zfill(5).values,
                "coast_distance_km": dist,
            }))

    res = pd.concat(out, ignore_index=True)
    if res.coast_distance_km.isna().any():
        raise ValueError("Coast distance could not be computed for some PUMAs")
    log.info("Coast distance for %d PUMAs (%.1f to %.0f km, median %.0f)",
             len(res), res.coast_distance_km.min(), res.coast_distance_km.max(),
             res.coast_distance_km.median())
    return res


def state_external(puma: pd.DataFrame) -> pd.DataFrame:
    """The same two covariates at state level, for the state map.

    Vote share is recomputed from the county votes rather than averaged up
    from PUMAs, so it is the state's actual two-party share. Coast distance
    has no state-level meaning of its own, so it is the household-weighted
    mean of its PUMAs: how far from the coast a typical resident lives.
    """
    votes = pd.read_csv(ELECTION_CSV, dtype={"county_fips": str})
    votes["state_fips"] = votes.county_fips.str.zfill(5).str[:2]
    votes = votes[~votes.state_fips.isin(national.EXCLUDED_STATE_FIPS)]
    by_state = votes.groupby("state_fips")[["votes_gop", "votes_dem"]].sum()
    rep = (by_state.votes_gop / (by_state.votes_gop + by_state.votes_dem) * 100.0
           ).rename("rep_vote_share_pct").reset_index()

    cov = pd.read_csv(OUT_DIR / "puma_covariates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    j = puma.merge(cov[["state_fips", "PUMA", "households"]],
                   on=["state_fips", "PUMA"], validate="1:1")
    coast = (j.groupby("state_fips")
             .apply(lambda g: np.average(g.coast_distance_km, weights=g.households),
                    include_groups=False)
             .rename("coast_distance_km").reset_index())

    out = coast.merge(rep, on="state_fips", how="left", validate="1:1")
    n = int(out.rep_vote_share_pct.isna().sum())
    if n:
        log.warning("%d state(s) have no 2024 county results", n)
    return out


def build(force: bool = False) -> pd.DataFrame:
    """Both external covariates, per PUMA and per state. Writes both CSVs."""
    rep = republican_share(force=force)
    coast = coast_distance(force=force)

    out = coast.merge(rep, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    n_novote = int(out.rep_vote_share_pct.isna().sum())
    if n_novote:
        log.warning("%d PUMA(s) have no vote share and are excluded from that "
                    "factor's correlation only", n_novote)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = out.sort_values(["state_fips", "PUMA"])
    out.to_csv(EXTERNAL_CSV, index=False)
    state_external(out).to_csv(STATE_EXTERNAL_CSV, index=False)
    log.info("Wrote %s for %d PUMAs and %s", EXTERNAL_CSV.name, len(out),
             STATE_EXTERNAL_CSV.name)
    return out
