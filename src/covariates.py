"""Area-level covariates for every PUMA, from all households.

The burden pipeline filters to senior renter households. These covariates
describe the *whole* PUMA -- every occupied housing unit in it -- so they can
be correlated against the senior burden rate as genuinely external predictors.

Three factors, chosen with the advisor's direction:

- **Population density.** PUMAs are drawn to hold roughly equal population
  (Alabama's range only 93k to 174k), so headcount is nearly constant by
  construction and carries little signal. Density does vary, by orders of
  magnitude, and is computed against TIGER land area.
- **Median household income**, over all occupied units, ADJINC-adjusted.
- **Median householder age**, over all occupied units.

Why area-wide and not senior renters themselves: burden *is* rent divided by
income for those households, so regressing burden on their own income would
recover an identity, not a finding. Area-wide income is a separate quantity
that happens to describe the same place.

No modeling here -- these are descriptive area characteristics only.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, national
from .geography import _read_zipped_shapefile
from .logging_setup import log_filter_step

log = logging.getLogger("covariates")

OUT_DIR = national.OUT_DIR
PUMA_COVARIATES_CSV = OUT_DIR / "puma_covariates.csv"
STATE_COVARIATES_CSV = OUT_DIR / "state_covariates.csv"

# Land area arrives in square metres; this is the exact statute-mile conversion.
SQ_METRES_PER_SQ_MILE = 2_589_988.110336

# NP and HHLDRAGEP are needed on top of what the burden run reads, and no
# replicate weights are needed at all: these are point characteristics of the
# area, never rates carrying a margin of error.
# GRNTP and ADJHSG give median gross rent; VACS marks a vacant unit as for
# rent, which the occupied-only filter would otherwise discard.
USECOLS = ["PUMA", "TYPEHUGQ", "TEN", "NP", "HINCP", "HHLDRAGEP", "ADJINC",
           "WGTP", "GRNTP", "VACS", "ADJHSG", "YRBLT", "MV", "FS"]

# Housing built since this year counts as "recent supply": a revealed measure
# of how much the local stock has actually grown, standing in for a supply
# elasticity index, which exists only at metro level.
NEW_BUILD_SINCE = 2010
# MV codes 1-3 are "moved in within the last 4 years".
RECENT_MOVE_MAX = 3
# A fixed real threshold, in the same 2024 dollars as the adjusted incomes.
LOW_INCOME_CUTOFF = 35_000.0
CHUNK_ROWS = 1_000_000


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Lower weighted quantile: the smallest value whose cumulative weight
    reaches q of the total. NaN if nothing carries weight."""
    if values.size == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    v = values[order]
    cw = np.cumsum(weights[order], dtype=np.float64)
    if cw[-1] <= 0:
        return float("nan")
    return float(v[np.searchsorted(cw, cw[-1] * q, side="left")])


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The weighted median, the q = 0.5 case."""
    return weighted_quantile(values, weights, 0.5)


def _grouped_weighted_median(key: np.ndarray, val: np.ndarray,
                             wgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted median of `val` within each `key`, as (unique keys, medians)."""
    order = np.argsort(key, kind="stable")
    k, v, w = key[order], val[order], wgt[order]
    uniq, starts = np.unique(k, return_index=True)
    bounds = np.append(starts, k.size)
    return uniq, np.array([weighted_median(v[a:b], w[a:b])
                           for a, b in zip(bounds[:-1], bounds[1:])])


def _grouped_quantile(key: np.ndarray, val: np.ndarray, wgt: np.ndarray,
                      q: float) -> tuple[np.ndarray, np.ndarray]:
    """Weighted quantile of `val` within each `key`."""
    order = np.argsort(key, kind="stable")
    k, v, w = key[order], val[order], wgt[order]
    uniq, starts = np.unique(k, return_index=True)
    bounds = np.append(starts, k.size)
    return uniq, np.array([weighted_quantile(v[a:b], w[a:b], q)
                           for a, b in zip(bounds[:-1], bounds[1:])])


def _area_key(state: pd.Series, puma: pd.Series) -> np.ndarray:
    """One integer per PUMA. PUMA codes repeat between states, so the state
    code has to be part of the key."""
    return (state.astype(np.int32) * 100_000 + puma.astype(np.int32)).to_numpy(np.int32)


def load_land_area(fips_list: list[str]) -> pd.DataFrame:
    """Land area per PUMA, from the TIGER PUMA files the map build already caches.

    Uses ALAND only: density against land excludes lakes and coastal water,
    which would otherwise make waterfront PUMAs look artificially empty.
    """
    from .national_map import PUMA_DIR, PUMA_URL
    from .download import download_file

    rows = []
    for fips in fips_list:
        path = PUMA_DIR / f"tl_{config.SHAPEFILE_YEAR}_{fips}_puma20.zip"
        if not path.exists():
            download_file(PUMA_URL.format(fips), path)
        gdf = _read_zipped_shapefile(path)
        need = {"STATEFP20", "PUMACE20", "ALAND20"}
        if not need.issubset(gdf.columns):
            raise KeyError(f"{path.name} is missing {need - set(gdf.columns)}")
        rows.append(pd.DataFrame({
            "state_fips": gdf["STATEFP20"].astype(str).str.zfill(2),
            "PUMA": gdf["PUMACE20"].astype(str).str.zfill(5),
            "land_sq_mi": gdf["ALAND20"].astype("float64") / SQ_METRES_PER_SQ_MILE,
        }))

    area = pd.concat(rows, ignore_index=True)
    area = area[~area.state_fips.isin(national.EXCLUDED_STATE_FIPS)]
    if area.duplicated(["state_fips", "PUMA"]).any():
        raise ValueError("Duplicate PUMA in the TIGER land-area tables")
    if (area.land_sq_mi <= 0).any():
        bad = area.loc[area.land_sq_mi <= 0, ["state_fips", "PUMA"]]
        raise ValueError(f"Non-positive land area for {len(bad)} PUMA(s):\n{bad}")
    log.info("Land area for %d PUMAs across %d states", len(area), area.state_fips.nunique())
    return area


def stream_area_stats(zip_path: Path, logger: logging.Logger) -> pd.DataFrame:
    """One pass over the national housing file, accumulating per-PUMA totals.

    The zip is streamed, never extracted. Sums (population, households) are
    folded in chunk by chunk; the two medians need the values themselves, so
    income, householder age and weight are retained for occupied units only --
    roughly 6.5M rows over four small columns, which fits comfortably.
    """
    sums: list[pd.DataFrame] = []
    vsums: list[pd.DataFrame] = []
    rkeys: list[np.ndarray] = []
    skeys: list[np.ndarray] = []
    sincs: list[np.ndarray] = []
    swgts: list[np.ndarray] = []
    rents: list[np.ndarray] = []
    rwgts: list[np.ndarray] = []
    keys: list[np.ndarray] = []
    incomes: list[np.ndarray] = []
    ages: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    n_all = n_hu = n_occ = n_weighted = 0

    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        if not members:
            raise ValueError(f"No CSV members inside {zip_path}")
        log.info("Reading %d CSV member(s) for area covariates", len(members))

        for member in members:
            with zf.open(member) as fh:
                header = list(pd.read_csv(fh, nrows=0).columns)
            st = national._state_column(header)
            missing = [c for c in USECOLS if c not in header]
            if missing:
                raise KeyError(f"{member} is missing required columns {missing}")

            with zf.open(member) as fh:
                reader = pd.read_csv(
                    fh, usecols=USECOLS + [st], chunksize=CHUNK_ROWS,
                    dtype={st: str, "PUMA": str}, low_memory=False)
                n_member = 0
                for chunk in reader:
                    chunk = chunk.rename(columns={st: "ST"})
                    chunk["ST"] = chunk["ST"].str.zfill(2)
                    chunk["PUMA"] = chunk["PUMA"].str.zfill(5)
                    chunk = chunk[~chunk["ST"].isin(national.EXCLUDED_STATE_FIPS)]
                    n_member += len(chunk)
                    n_all += len(chunk)

                    hu = chunk["TYPEHUGQ"] == config.TYPEHUGQ_HOUSING_UNIT
                    # TEN is set only for occupied units, so it is the occupancy
                    # test the burden pipeline uses; NP > 0 must agree with it.
                    occ = hu & chunk["TEN"].notna() & (chunk["NP"] > 0)
                    n_hu += int(hu.sum())
                    n_occ += int(occ.sum())

                    # Vacancy has to be counted over all housing units: a
                    # vacant unit has no TEN, so the occupied filter drops it.
                    huw = chunk.loc[hu & (chunk["WGTP"] > 0)]
                    if not huw.empty:
                        wh = huw["WGTP"].to_numpy(np.float64)
                        vsums.append(pd.DataFrame({
                            "state_fips": huw["ST"].to_numpy(),
                            "PUMA": huw["PUMA"].to_numpy(),
                            "vacant_for_rent": wh * (huw["VACS"].to_numpy(np.float64) == 1),
                            "housing_units": wh,
                            "new_build": wh * (huw["YRBLT"].to_numpy(np.float64)
                                               >= NEW_BUILD_SINCE),
                        }).groupby(["state_fips", "PUMA"], sort=False).sum())

                    d = chunk.loc[occ]
                    # A zero or negative weight contributes to no estimate.
                    d = d[d["WGTP"] > 0]
                    n_weighted += len(d)
                    if d.empty:
                        continue

                    w = d["WGTP"].to_numpy(np.float64)
                    sums.append(pd.DataFrame({
                        "state_fips": d["ST"].to_numpy(),
                        "PUMA": d["PUMA"].to_numpy(),
                        "population": w * d["NP"].to_numpy(np.float64),
                        "households": w,
                        "hh_65plus": w * (d["HHLDRAGEP"].to_numpy(np.float64)
                                          >= config.SENIOR_AGE_MIN),
                        "renter_occ": w * (d["TEN"].to_numpy(np.float64)
                                           == config.TEN_RENTER),
                        "senior_alone": w * ((d["HHLDRAGEP"].to_numpy(np.float64)
                                              >= config.SENIOR_AGE_MIN)
                                             & (d["NP"].to_numpy(np.float64) == 1)),
                        "low_income": w * ((d["HINCP"].to_numpy(np.float64)
                                            * d["ADJINC"].to_numpy(np.float64) / 1e6)
                                           < LOW_INCOME_CUTOFF),
                        "snap": w * (d["FS"].to_numpy(np.float64) == 1),
                        "renter_recent_move": w * ((d["TEN"].to_numpy(np.float64)
                                                    == config.TEN_RENTER)
                                                   & (d["MV"].to_numpy(np.float64)
                                                      <= RECENT_MOVE_MAX)),
                    }).groupby(["state_fips", "PUMA"], sort=False).sum())

                    keys.append(_area_key(d["ST"], d["PUMA"]))
                    # ADJINC is a 7-digit integer and varies by survey year
                    # inside the 5-year file, so it must be applied per record.
                    adj = d["ADJINC"].to_numpy(np.float64) / 1_000_000.0
                    incomes.append((d["HINCP"].to_numpy(np.float64) * adj).astype(np.float64))
                    ages.append(d["HHLDRAGEP"].to_numpy(np.float64))
                    weights.append(w)

                    # Median gross rent is over renter-occupied units, the
                    # population the published "median gross rent" uses.
                    r = d[(d["TEN"] == config.TEN_RENTER) & d["GRNTP"].notna()]
                    if not r.empty:
                        rkeys.append(_area_key(r["ST"], r["PUMA"]))
                        # ADJHSG, not ADJINC: housing costs have their own factor.
                        hadj = r["ADJHSG"].to_numpy(np.float64) / 1_000_000.0
                        rents.append(r["GRNTP"].to_numpy(np.float64) * hadj)
                        rwgts.append(r["WGTP"].to_numpy(np.float64))

                    # Senior households, owners included: their income relative
                    # to the area's is the "do seniors keep up" measure.
                    s = d[d["HHLDRAGEP"] >= config.SENIOR_AGE_MIN]
                    if not s.empty:
                        skeys.append(_area_key(s["ST"], s["PUMA"]))
                        sadj = s["ADJINC"].to_numpy(np.float64) / 1_000_000.0
                        sincs.append(s["HINCP"].to_numpy(np.float64) * sadj)
                        swgts.append(s["WGTP"].to_numpy(np.float64))
                log.info("  %s: %d records", member, n_member)

    logger.info("=" * 78)
    logger.info("AREA-COVARIATE FILTERING TRAIL (all states, Puerto Rico excluded)")
    logger.info("=" * 78)
    log_filter_step(logger, "housing units only", n_all, n_hu,
                    f"TYPEHUGQ == {config.TYPEHUGQ_HOUSING_UNIT}")
    log_filter_step(logger, "occupied units only", n_hu, n_occ, "TEN not null and NP > 0")
    log_filter_step(logger, "positive housing weight", n_occ, n_weighted, "WGTP > 0")

    totals = pd.concat(sums).groupby(["state_fips", "PUMA"]).sum().reset_index()

    key = np.concatenate(keys)
    inc = np.concatenate(incomes)
    age = np.concatenate(ages)
    wgt = np.concatenate(weights)
    log.info("Retained %s occupied records for the two weighted medians", f"{key.size:,}")

    # Group once by sorting on the key, then slice each PUMA's block.
    order = np.argsort(key, kind="stable")
    key, inc, age, wgt = key[order], inc[order], age[order], wgt[order]
    uniq, starts = np.unique(key, return_index=True)
    bounds = np.append(starts, key.size)

    med = pd.DataFrame({
        "state_fips": [f"{k // 100_000:02d}" for k in uniq],
        "PUMA": [f"{k % 100_000:05d}" for k in uniq],
        "median_hh_income": [
            weighted_median(inc[a:b], wgt[a:b]) for a, b in zip(bounds[:-1], bounds[1:])],
        "median_householder_age": [
            weighted_median(age[a:b], wgt[a:b]) for a, b in zip(bounds[:-1], bounds[1:])],
    })

    # State medians come from the same records, not from the PUMA medians: a
    # state's weighted median is not any function of its parts' medians. The
    # key sorts by state first, so the array is already grouped for this.
    s_key = key // 100_000
    s_uniq, s_starts = np.unique(s_key, return_index=True)
    s_bounds = np.append(s_starts, s_key.size)
    state_med = pd.DataFrame({
        "state_fips": [f"{k:02d}" for k in s_uniq],
        "median_hh_income": [
            weighted_median(inc[a:b], wgt[a:b]) for a, b in zip(s_bounds[:-1], s_bounds[1:])],
        "median_householder_age": [
            weighted_median(age[a:b], wgt[a:b]) for a, b in zip(s_bounds[:-1], s_bounds[1:])],
    })

    # Median gross rent, over renter-occupied units, at both levels.
    rkey = np.concatenate(rkeys)
    rval = np.concatenate(rents)
    rwt = np.concatenate(rwgts)
    ru, rmed = _grouped_weighted_median(rkey, rval, rwt)
    rent = pd.DataFrame({
        "state_fips": [f"{k // 100_000:02d}" for k in ru],
        "PUMA": [f"{k % 100_000:05d}" for k in ru],
        "median_gross_rent": rmed,
    })
    su, smed = _grouped_weighted_median(rkey // 100_000, rval, rwt)
    state_med = state_med.merge(
        pd.DataFrame({"state_fips": [f"{k:02d}" for k in su],
                      "median_gross_rent": smed}),
        on="state_fips", how="outer", validate="1:1")

    # Income spread, from the same records the median came from.
    p20u, p20 = _grouped_quantile(key, inc, wgt, 0.20)
    p80u, p80 = _grouped_quantile(key, inc, wgt, 0.80)
    if not np.array_equal(p20u, p80u):
        raise ValueError("Income percentile groupings disagree")
    spread = pd.DataFrame({
        "state_fips": [f"{k // 100_000:02d}" for k in p20u],
        "PUMA": [f"{k % 100_000:05d}" for k in p20u],
        "income_p20": p20, "income_p80": p80,
    })

    # Median income of senior-headed households, owners included.
    sk = np.concatenate(skeys)
    su2, smedinc = _grouped_weighted_median(sk, np.concatenate(sincs),
                                            np.concatenate(swgts))
    senior_inc = pd.DataFrame({
        "state_fips": [f"{k // 100_000:02d}" for k in su2],
        "PUMA": [f"{k % 100_000:05d}" for k in su2],
        "median_senior_income": smedinc,
    })
    ssu, ssmed = _grouped_weighted_median(sk // 100_000, np.concatenate(sincs),
                                          np.concatenate(swgts))
    state_med = state_med.merge(
        pd.DataFrame({"state_fips": [f"{k:02d}" for k in ssu],
                      "median_senior_income": ssmed}),
        on="state_fips", how="outer", validate="1:1")
    sp20u, sp20 = _grouped_quantile(key // 100_000, inc, wgt, 0.20)
    _, sp80 = _grouped_quantile(key // 100_000, inc, wgt, 0.80)
    state_med = state_med.merge(
        pd.DataFrame({"state_fips": [f"{k:02d}" for k in sp20u],
                      "income_p20": sp20, "income_p80": sp80}),
        on="state_fips", how="outer", validate="1:1")

    vac = pd.concat(vsums).groupby(["state_fips", "PUMA"]).sum().reset_index()

    out = totals.merge(med, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    out = out.merge(vac, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    out = out.merge(rent, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    out = out.merge(spread, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    out = out.merge(senior_inc, on=["state_fips", "PUMA"], how="outer", validate="1:1")
    if out.isna().any().any():
        missing = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Totals, medians, vacancy and rent cover different "
                         f"PUMAs; incomplete columns: {missing}")
    return out, state_med


def build(zip_path: Path, logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-PUMA and per-state area covariates. Writes both CSVs."""
    stats, state_med = stream_area_stats(zip_path, logger)
    area = load_land_area(sorted(stats.state_fips.unique()))

    cov = stats.merge(area, on=["state_fips", "PUMA"], how="outer", indicator=True)
    if (cov._merge != "both").any():
        side = cov.loc[cov._merge != "both", ["state_fips", "PUMA", "_merge"]]
        raise ValueError(f"PUMS PUMAs and TIGER PUMAs disagree:\n{side}")
    cov = cov.drop(columns="_merge")

    cov["density_per_sq_mi"] = cov.population / cov.land_sq_mi
    cov["share_hh_65plus_pct"] = cov.hh_65plus / cov.households * 100.0
    # The literature's standard affordability measure: what a typical rent
    # costs a typical household over a year, as a share of its income.
    cov["rent_income_ratio_pct"] = (cov.median_gross_rent * 12
                                    / cov.median_hh_income * 100.0)
    # Vacancy over the rental stock: units for rent, plus units already rented.
    cov["rental_vacancy_pct"] = (cov.vacant_for_rent
                                 / (cov.renter_occ + cov.vacant_for_rent) * 100.0)
    cov["senior_alone_pct"] = cov.senior_alone / cov.hh_65plus * 100.0
    cov["new_housing_pct"] = cov.new_build / cov.housing_units * 100.0
    cov["low_income_pct"] = cov.low_income / cov.households * 100.0
    cov["snap_pct"] = cov.snap / cov.households * 100.0
    cov["recent_mover_pct"] = cov.renter_recent_move / cov.renter_occ * 100.0
    cov["income_p80_p20"] = cov.income_p80 / cov.income_p20
    cov["senior_income_ratio"] = cov.median_senior_income / cov.median_hh_income
    cov = cov.rename(columns={"hh_65plus": "hh_65plus_wgt"}).sort_values(
        ["state_fips", "PUMA"])

    # States: population-weighted for densities, recomputed from PUMA totals.
    st = cov.groupby("state_fips").agg(
        population=("population", "sum"), households=("households", "sum"),
        hh_65plus=("hh_65plus_wgt", "sum"),
        renter_occ=("renter_occ", "sum"),
        vacant_for_rent=("vacant_for_rent", "sum"),
        senior_alone=("senior_alone", "sum"),
        housing_units=("housing_units", "sum"), new_build=("new_build", "sum"),
        low_income=("low_income", "sum"), snap=("snap", "sum"),
        renter_recent_move=("renter_recent_move", "sum"),
        land_sq_mi=("land_sq_mi", "sum"), n_pumas=("PUMA", "size")).reset_index()
    st["density_per_sq_mi"] = st.population / st.land_sq_mi
    st["share_hh_65plus_pct"] = st.hh_65plus / st.households * 100.0
    st["rental_vacancy_pct"] = (st.vacant_for_rent
                                / (st.renter_occ + st.vacant_for_rent) * 100.0)
    st["senior_alone_pct"] = st.senior_alone / st.hh_65plus * 100.0
    st["new_housing_pct"] = st.new_build / st.housing_units * 100.0
    st["low_income_pct"] = st.low_income / st.households * 100.0
    st["snap_pct"] = st.snap / st.households * 100.0
    st["recent_mover_pct"] = st.renter_recent_move / st.renter_occ * 100.0
    st = st.drop(columns=["hh_65plus", "renter_occ", "vacant_for_rent",
                          "senior_alone", "housing_units", "new_build",
                          "low_income", "snap", "renter_recent_move"]).merge(
        state_med, on="state_fips", how="outer", validate="1:1")
    st["rent_income_ratio_pct"] = (st.median_gross_rent * 12
                                   / st.median_hh_income * 100.0)
    st["income_p80_p20"] = st.income_p80 / st.income_p20
    st["senior_income_ratio"] = st.median_senior_income / st.median_hh_income
    if st.isna().any().any():
        raise ValueError("State totals and state medians cover different states")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cov.drop(columns=["hh_65plus_wgt", "renter_occ", "vacant_for_rent",
                      "senior_alone", "housing_units", "new_build",
                      "low_income", "snap", "renter_recent_move"]
             ).to_csv(PUMA_COVARIATES_CSV, index=False)
    st.to_csv(STATE_COVARIATES_CSV, index=False)

    log.info("Area covariates for %d PUMAs in %d states", len(cov), len(st))
    log.info("  density         %.1f to %s people per sq mi (median %.1f)",
             cov.density_per_sq_mi.min(), f"{cov.density_per_sq_mi.max():,.0f}",
             cov.density_per_sq_mi.median())
    log.info("  median income   $%s to $%s",
             f"{cov.median_hh_income.min():,.0f}", f"{cov.median_hh_income.max():,.0f}")
    log.info("  householder age %.0f to %.0f years",
             cov.median_householder_age.min(), cov.median_householder_age.max())
    log.info("Wrote %s and %s", PUMA_COVARIATES_CSV.name, STATE_COVARIATES_CSV.name)
    crosscheck_alabama(cov, logger)
    return cov, st


def crosscheck_alabama(cov: pd.DataFrame, logger: logging.Logger) -> None:
    """Recompute Alabama's covariates from the Alabama file and require a match.

    The national figures are streamed in chunks out of a 953 MB zip and grouped
    through an integer key; the Alabama file is small enough to check them
    against a plain, whole-table computation. Any disagreement means the
    streaming path is wrong, so this raises rather than warns -- the same
    load-bearing check the burden run applies to its own Alabama numbers.
    """
    path = config.PREEXISTING_PUMS_CSV
    if not path.exists():
        logger.warning("Alabama file %s not present; skipping the covariate "
                       "cross-check", path)
        return

    d = pd.read_csv(path, usecols=["PUMA", "TYPEHUGQ", "TEN", "NP", "HINCP",
                                   "HHLDRAGEP", "ADJINC", "WGTP"],
                    dtype={"PUMA": str}, low_memory=False)
    d = d[(d.TYPEHUGQ == config.TYPEHUGQ_HOUSING_UNIT) & d.TEN.notna()
          & (d.NP > 0) & (d.WGTP > 0)].copy()
    d["inc"] = d.HINCP * d.ADJINC / 1_000_000.0

    ref = d.groupby("PUMA").apply(lambda g: pd.Series({
        "population": (g.WGTP * g.NP).sum(),
        "households": g.WGTP.sum(),
        "median_hh_income": weighted_median(g["inc"].to_numpy(float),
                                            g.WGTP.to_numpy(float)),
        "median_householder_age": weighted_median(g.HHLDRAGEP.to_numpy(float),
                                                  g.WGTP.to_numpy(float)),
    }), include_groups=False).reset_index()

    got = cov[cov.state_fips == config.STATE_FIPS]
    merged = ref.merge(got, on="PUMA", how="outer", suffixes=("_ref", ""),
                       indicator=True, validate="1:1")
    if (merged._merge != "both").any():
        raise ValueError("Alabama PUMAs differ between the national stream and "
                         "the Alabama file")

    for col in ["population", "households", "median_hh_income",
                "median_householder_age"]:
        diff = (merged[f"{col}_ref"] - merged[col]).abs().max()
        if diff > 1e-6:
            worst = merged.loc[(merged[f"{col}_ref"] - merged[col]).abs().idxmax()]
            raise ValueError(
                f"Alabama cross-check failed on {col}: max difference {diff:g} "
                f"at PUMA {worst.PUMA} "
                f"(Alabama file {worst[f'{col}_ref']}, national stream {worst[col]})")

    logger.info("Alabama cross-check passed: %d PUMAs match the Alabama file "
                "exactly on population, households and both medians", len(merged))
