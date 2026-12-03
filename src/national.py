"""State-level housing cost burden for senior renter households, all 50 states
plus DC.

This extends the Alabama pipeline to national scope with the *same*
definitions (renter, householder 65+, housing unit, weighted by WGTP). It
reuses config, download, and logging helpers but changes none of the
Alabama modules.

Every rate carries a replicate-weight (SDR) standard error, 90% margin of
error and reliability flag -- see src/uncertainty.py. No modeling.

Income treatment follows the Census: households reporting no income or a net
loss have no rent-to-income ratio ("not computed"). The primary rates use
households with a computable ratio; the nonpositive-income share is reported
separately over all senior renters; and a sensitivity rate counts
nonpositive-income households paying rent as burdened.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, uncertainty as U
from .download import download_file
from .geography import _read_zipped_shapefile
from .logging_setup import log_filter_step

log = logging.getLogger("national")

# --------------------------------------------------------------------------
# Sources and outputs
# --------------------------------------------------------------------------
NATIONAL_PUMS_URL = (
    "https://www2.census.gov/programs-surveys/acs/data/pums/2024/5-Year/csv_hus.zip"
)
NATIONAL_VINTAGE = "2020-2024 5-Year"
NATIONAL_ZIP = config.RAW_DIR / "national" / "csv_hus.zip"

STATE_SHAPEFILE_URL = (
    "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip"
)
STATE_SHAPEFILE = config.SHAPEFILE_DIR / "cb_2023_us_state_20m.zip"

OUT_DIR = config.OUTPUT_DIR / "national"
STATE_CSV = OUT_DIR / "state_summary.csv"
PUMA_CSV = OUT_DIR / "puma_summary_all_states.csv"

# Puerto Rico is surveyed separately and is excluded by request. It is not in
# csv_hus.zip, but guard anyway so a future file layout can't slip it in.
EXCLUDED_STATE_FIPS = {"72"}

# SERIALNO is read but unused here: the model validation splits the sample
# into two disjoint halves by hashing it, and the split has to be stable.
USECOLS = (["SERIALNO", "PUMA", "TEN", "TYPEHUGQ", "HHLDRAGEP", "GRPIP",
            "HINCP", "GRNTP"] + U.WEIGHT_COLS)
# 81 weight columns make chunks wide; 500k rows keeps each chunk ~200 MB.
CHUNK_ROWS = 500_000
# Replicate weights can be negative, so keep them signed.
WEIGHT_DTYPES = {c: "int32" for c in U.WEIGHT_COLS}

EXTRA_OUTPUTS = {
    "us": OUT_DIR / "us_summary.csv",
    "alabama_pumas": OUT_DIR / "alabama_puma_estimates.csv",
    "sensitivity": OUT_DIR / "income_sensitivity.csv",
}


def fetch(force: bool = False) -> tuple[Path, Path]:
    """Download (or reuse) the national housing file and state boundaries."""
    zip_path = download_file(NATIONAL_PUMS_URL, NATIONAL_ZIP, force=force)
    shp_path = download_file(STATE_SHAPEFILE_URL, STATE_SHAPEFILE, force=force)
    return zip_path, shp_path


def load_state_names(shp_path: Path) -> pd.DataFrame:
    """FIPS code, postal abbreviation, and name for the 50 states + DC."""
    gdf = _read_zipped_shapefile(shp_path)
    names = (gdf[["STATEFP", "STUSPS", "NAME"]]
             .rename(columns={"STATEFP": "state_fips", "STUSPS": "state_abbr",
                              "NAME": "state_name"}))
    names = names[~names.state_fips.isin(EXCLUDED_STATE_FIPS)]
    if len(names) != 51:
        raise ValueError(f"Expected 50 states + DC in {shp_path.name}, "
                         f"found {len(names)}")
    return names.sort_values("state_fips").reset_index(drop=True)


# --------------------------------------------------------------------------
# Loading: stream the CSVs straight out of the zip
# --------------------------------------------------------------------------
def _state_column(header: list[str]) -> str:
    """This vintage calls the state column STATE; older ones call it ST."""
    for candidate in config.COLUMN_ALIASES["ST"]:
        if candidate in header:
            return candidate
    raise KeyError(f"No state column ({config.COLUMN_ALIASES['ST']}) in header")


def load_target(zip_path: Path, logger: logging.Logger
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every housing CSV in the national zip, keeping senior renters.

    The zip is streamed rather than extracted -- unzipped it runs to several
    GB. Each chunk is filtered immediately, and per-state counts at every
    filter step are accumulated so the funnel stays auditable.

    Returns (target households, per-state funnel counts).
    """
    kept: list[pd.DataFrame] = []
    funnel_parts: list[pd.DataFrame] = []

    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        if not members:
            raise ValueError(f"No CSV members inside {zip_path}")
        log.info("National zip holds %d CSV file(s): %s", len(members), members)

        for member in members:
            with zf.open(member) as fh:
                header = list(pd.read_csv(fh, nrows=0).columns)
            st = _state_column(header)
            missing = [c for c in USECOLS if c not in header]
            if missing:
                raise KeyError(f"{member} is missing required columns {missing}")

            with zf.open(member) as fh:
                reader = pd.read_csv(
                    fh, usecols=USECOLS + [st], chunksize=CHUNK_ROWS,
                    dtype={st: str, "PUMA": str, **WEIGHT_DTYPES}, low_memory=False)
                n_member = 0
                for chunk in reader:
                    chunk = chunk.rename(columns={st: "ST"})
                    chunk["ST"] = chunk["ST"].str.zfill(2)
                    chunk["PUMA"] = chunk["PUMA"].str.zfill(5)
                    n_member += len(chunk)

                    hu = chunk["TYPEHUGQ"] == config.TYPEHUGQ_HOUSING_UNIT
                    occupied = hu & chunk["TEN"].notna()
                    renter = occupied & (chunk["TEN"] == config.TEN_RENTER)
                    senior = renter & (chunk["HHLDRAGEP"] >= config.SENIOR_AGE_MIN)

                    funnel_parts.append(pd.DataFrame({
                        "state_fips": chunk["ST"],
                        "all_records": 1,
                        "housing_units": hu.astype(int),
                        "occupied": occupied.astype(int),
                        "renters": renter.astype(int),
                        "senior_renters": senior.astype(int),
                    }).groupby("state_fips").sum())

                    kept.append(chunk.loc[senior])
                log.info("  %s: %d records read", member, n_member)

    funnel = (pd.concat(funnel_parts).groupby("state_fips").sum()
              .reset_index())
    funnel = funnel[~funnel.state_fips.isin(EXCLUDED_STATE_FIPS)]
    target = pd.concat(kept, ignore_index=True)
    target = target[~target["ST"].isin(EXCLUDED_STATE_FIPS)].reset_index(drop=True)

    tot = funnel.drop(columns="state_fips").sum()
    logger.info("=" * 78)
    logger.info("NATIONAL FILTERING TRAIL (all states summed)")
    logger.info("=" * 78)
    steps = [("housing units only", "all_records", "housing_units",
              f"TYPEHUGQ == {config.TYPEHUGQ_HOUSING_UNIT}"),
             ("occupied units only", "housing_units", "occupied", "TEN not null"),
             ("renter households", "occupied", "renters",
              f"TEN == {config.TEN_RENTER}"),
             ("senior householder", "renters", "senior_renters",
              f"HHLDRAGEP >= {config.SENIOR_AGE_MIN}")]
    for name, before, after, rule in steps:
        log_filter_step(logger, name, int(tot[before]), int(tot[after]), rule)

    if len(target) != int(tot["senior_renters"]):
        raise ValueError("Kept rows disagree with the funnel's senior-renter count")
    return target, funnel


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def _summarize(g: pd.DataFrame) -> pd.Series:
    """The same measures the Alabama pipeline reports, for one group."""
    m = g[g["GRPIP"].notna()]
    w_m = m["WGTP"].sum()
    w_all = g["WGTP"].sum()
    zero = g["HINCP"] <= 0
    return pd.Series({
        "n_unweighted": len(g),
        "n_measurable": len(m),
        "wgt_households": w_all,
        # Kept so US-wide rates can be rebuilt exactly from the state table:
        # US rate = sum(rate x wgt_measurable) / sum(wgt_measurable).
        "wgt_measurable": w_m,
        # Burden rates are conditional on a defined ratio, exactly as in
        # analyze._weighted_rate: households with no GRPIP leave numerator
        # and denominator alike.
        "burden_rate_pct": (m["GRPIP"].ge(config.BURDEN_THRESHOLD) * m["WGTP"]).sum()
                           / w_m * 100 if w_m else float("nan"),
        "severe_burden_rate_pct": (m["GRPIP"].ge(config.SEVERE_BURDEN_THRESHOLD)
                                   * m["WGTP"]).sum() / w_m * 100
                                  if w_m else float("nan"),
        "median_grpip": m["GRPIP"].median(),
        "topcoded_n": int((m["GRPIP"] == config.GRPIP_TOPCODE).sum()),
        # Zero-income share is weighted over ALL senior renters, because these
        # households are exactly the ones the burden rates leave out.
        "zero_income_n": int(zero.sum()),
        "zero_income_wgt": g.loc[zero, "WGTP"].sum(),
        "zero_income_pct": g.loc[zero, "WGTP"].sum() / w_all * 100
                           if w_all else float("nan"),
        # Should be 0: null GRPIP not explained by non-positive income.
        "unexplained_null_n": int((g["GRPIP"].isna() & ~zero).sum()),
    })


def uncertainty_table(target: pd.DataFrame, keys: list[str] | None) -> pd.DataFrame:
    """Replicate-weight SEs, MOEs, intervals and flags for every rate, plus
    the income-treatment sensitivity rates, one row per group."""
    g = target
    meas = g["GRPIP"].notna().to_numpy()
    bur = meas & g["GRPIP"].ge(config.BURDEN_THRESHOLD).to_numpy()
    sev = meas & g["GRPIP"].ge(config.SEVERE_BURDEN_THRESHOLD).to_numpy()
    zero = (g["HINCP"] <= 0).to_numpy()
    # "Paying rent": every TEN == 3 household pays cash rent, but require a
    # positive gross rent so the sensitivity rate is exactly as specified.
    zp = zero & (g["GRNTP"] > 0).to_numpy()
    index, T = U.group_totals(g, keys, {
        "all": np.ones(len(g)), "meas": meas, "bur": bur, "sev": sev,
        "zero": zero, "zp": zp})

    r_bur = U.rate(T["bur"], T["meas"])
    r_sev = U.rate(T["sev"], T["meas"])
    r_zero = U.rate(T["zero"], T["all"])
    r_bur_alt = U.rate(T["bur"] + T["zp"], T["meas"] + T["zp"])
    r_sev_alt = U.rate(T["sev"] + T["zp"], T["meas"] + T["zp"])

    cols = {
        "_burden_check": r_bur[:, 0], "_severe_check": r_sev[:, 0],
        "_zero_check": r_zero[:, 0],
        **U.rate_stats("burden", r_bur), **U.rate_stats("severe", r_sev),
        **U.rate_stats("zero_income", r_zero),
        "burden_alt_pct": r_bur_alt[:, 0], **U.rate_stats("burden_alt", r_bur_alt),
        "severe_alt_pct": r_sev_alt[:, 0], **U.rate_stats("severe_alt", r_sev_alt),
        **U.diff_stats("burden_alt_diff", r_bur, r_bur_alt),
        **U.diff_stats("severe_alt_diff", r_sev, r_sev_alt),
        **U.total_stats("wgt_households", T["all"]),
    }
    out = pd.DataFrame(cols, index=index)
    # Unweighted count of the households the sensitivity rate adds back in.
    if keys:
        n_zp = pd.Series(zp, index=g.index).groupby([g[k] for k in keys]).sum()
        out["zero_paying_rent_n"] = n_zp.reindex(out.index).astype(int).to_numpy()
    else:
        out["zero_paying_rent_n"] = int(zp.sum())
    if keys:
        out.index.names = keys
    return out


def _attach_uncertainty(point: pd.DataFrame, unc: pd.DataFrame,
                        on: list[str]) -> pd.DataFrame:
    """Merge the uncertainty columns onto the point estimates, and require
    the two independent computations of every rate to agree."""
    out = point.merge(unc.reset_index(), on=on, how="left", validate="1:1")
    for est, chk in [("burden_rate_pct", "_burden_check"),
                     ("severe_burden_rate_pct", "_severe_check"),
                     ("zero_income_pct", "_zero_check")]:
        gap = (out[est] - out[chk]).abs().max()
        if not gap < 1e-9:
            raise ValueError(f"{est}: point-estimate and replicate paths disagree by {gap}")
    return out.drop(columns=["_burden_check", "_severe_check", "_zero_check"])


def state_summary(target: pd.DataFrame, funnel: pd.DataFrame,
                  names: pd.DataFrame) -> pd.DataFrame:
    rows = [(fips, *_summarize(g)) for fips, g in target.groupby("ST")]
    cols = ["state_fips"] + list(_summarize(target.head(1)).index)
    out = pd.DataFrame(rows, columns=cols)

    out = (names.merge(out, on="state_fips", how="left")
                .merge(funnel, on="state_fips", how="left"))
    if out["n_unweighted"].isna().any():
        missing = out.loc[out["n_unweighted"].isna(), "state_name"].tolist()
        raise ValueError(f"No senior renter records for: {missing}")

    for c in ["n_unweighted", "n_measurable", "topcoded_n", "zero_income_n",
              "unexplained_null_n", "all_records", "housing_units", "occupied",
              "renters", "senior_renters"]:
        out[c] = out[c].astype(int)
    unc = uncertainty_table(target, ["ST"]).rename_axis("state_fips")
    out = _attach_uncertainty(out, unc, ["state_fips"])
    log.info("State summary: %d rows, with replicate-weight SEs", len(out))
    return out


def us_summary(target: pd.DataFrame) -> pd.DataFrame:
    """One row: the national estimates with their uncertainty."""
    point = _summarize(target).to_frame().T.assign(geo="US")
    unc = uncertainty_table(target, None).rename_axis("geo")
    out = _attach_uncertainty(point, unc, ["geo"])
    for c in ["n_unweighted", "n_measurable", "topcoded_n", "zero_income_n",
              "unexplained_null_n"]:
        out[c] = out[c].astype(int)
    return out


def national_totals(target: pd.DataFrame) -> dict:
    return us_summary(target).iloc[0].to_dict()


def puma_summary(target: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Every PUMA in every state. PUMA codes repeat across states, so the key
    is (state_fips, PUMA)."""
    rows = [(st, puma, *_summarize(g))
            for (st, puma), g in target.groupby(["ST", "PUMA"])]
    cols = ["state_fips", "PUMA"] + list(_summarize(target.head(1)).index)
    out = pd.DataFrame(rows, columns=cols)
    out = names[["state_fips", "state_abbr", "state_name"]].merge(
        out, on="state_fips", how="right")
    # _summarize returns a float Series, so counts arrive as floats; cast them
    # back, as state_summary does, or the CSV writes 123.0 for a count.
    for c in ["n_unweighted", "n_measurable", "topcoded_n", "zero_income_n",
              "unexplained_null_n"]:
        out[c] = out[c].astype(int)
    unc = uncertainty_table(target, ["ST", "PUMA"])
    unc.index.names = ["state_fips", "PUMA"]
    out = _attach_uncertainty(out, unc, ["state_fips", "PUMA"])
    log.info("PUMA summary: %d PUMAs across %d states",
             len(out), out.state_fips.nunique())
    return out


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def crosscheck_alabama(states: pd.DataFrame) -> dict:
    """The national run must reproduce the verified Alabama pipeline exactly.

    Alabama's values are recomputed from the Alabama pipeline's own Parquet
    output, not typed in, so this compares two independent code paths over
    two different source files (csv_hal vs csv_hus).
    """
    parquet = config.CLEAN_PARQUET
    if not parquet.exists():
        raise FileNotFoundError(
            f"{parquet} not found -- run run_pipeline.py first; the national "
            "run is verified against it.")
    al = pd.read_parquet(parquet)
    m = al[al["grpip_measurable"]]

    # Standard errors, recomputed here with a plain per-replicate loop over the
    # Parquet's own WGTP1-80 -- independent of uncertainty.py's vectorized path.
    def sdr_se(num: pd.Series, den: pd.Series) -> float:
        full = al.loc[num, "WGTP"].sum() / al.loc[den, "WGTP"].sum() * 100
        reps = np.array([al.loc[num, w].sum() / al.loc[den, w].sum() * 100
                         for w in U.REP_COLS])
        return float(np.sqrt(4 / U.N_REP * ((reps - full) ** 2).sum()))

    meas, everyone = al["grpip_measurable"], pd.Series(True, index=al.index)
    expected = {
        "n_unweighted": len(al),
        "wgt_households": al["WGTP"].sum(),
        "burden_rate_pct": (m["GRPIP"].ge(30) * m["WGTP"]).sum() / m["WGTP"].sum() * 100,
        "severe_burden_rate_pct": (m["GRPIP"].ge(50) * m["WGTP"]).sum() / m["WGTP"].sum() * 100,
        "zero_income_n": int((al["HINCP"] <= 0).sum()),
        "burden_se": sdr_se(meas & al["GRPIP"].ge(30), meas),
        "severe_se": sdr_se(meas & al["GRPIP"].ge(50), meas),
        "zero_income_se": sdr_se(al["HINCP"] <= 0, everyone),
    }
    row = states.loc[states.state_fips == config.STATE_FIPS].iloc[0]
    result = {}
    for k, v in expected.items():
        got = row[k]
        ok = abs(float(got) - float(v)) < 1e-9
        result[k] = (got, v, ok)
        log.info("Alabama cross-check %-24s national=%s  alabama_pipeline=%s  %s",
                 k, got, v, "OK" if ok else "MISMATCH")
    bad = [k for k, (_, _, ok) in result.items() if not ok]
    if bad:
        raise ValueError(
            f"National run disagrees with the verified Alabama pipeline on {bad}. "
            "Do not trust any state figure until this is resolved.")
    return result
