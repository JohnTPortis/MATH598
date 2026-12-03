"""Load, type, and filter the PUMS housing file down to the target population.

Every filter is logged with before/after row counts. Nothing is silently
coerced or filled: values that are N/A in PUMS stay null, and the reason
they are null is what `audit.py` measures.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config
from .logging_setup import log_filter_step

log = logging.getLogger("clean")


class MissingColumnError(RuntimeError):
    """A column the pipeline cannot proceed without is absent."""


def resolve_columns(available: list[str]) -> tuple[dict[str, str], list[str]]:
    """Map canonical column names onto what this vintage actually calls them.

    Returns (canonical -> actual) for required columns and the list of
    optional columns that are present.
    """
    available_set = set(available)
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for canonical in config.REQUIRED_COLUMNS:
        candidates = config.COLUMN_ALIASES.get(canonical, [canonical])
        for cand in candidates:
            if cand in available_set:
                resolved[canonical] = cand
                if cand != canonical:
                    log.warning(
                        "Column '%s' not present in this vintage; using '%s' instead",
                        canonical, cand)
                break
        else:
            missing.append(canonical)

    if missing:
        raise MissingColumnError(
            "Required PUMS columns are absent from this vintage: "
            f"{missing}\nAvailable columns include: {sorted(available)[:40]} ..."
        )

    # Optional: replicate weights and every allocation flag actually present.
    optional = [c for c in config.REPLICATE_WEIGHTS if c in available_set]
    n_missing_reps = 80 - len(optional)
    if n_missing_reps:
        log.warning("%d of the 80 replicate weights are absent", n_missing_reps)

    flags = sorted(c for c in available_set
                   if c.startswith("F") and c not in resolved.values())
    optional += flags
    log.info("Found %d allocation-flag columns (F-prefixed)", len(flags))

    for flag in config.KEY_ALLOCATION_FLAGS:
        if flag not in available_set:
            log.warning(
                "Allocation flag '%s' is NOT present in this vintage -- its "
                "allocation rate cannot be reported. (FHHLDRAGEP is expected "
                "to be absent: householder age is carried on the person "
                "record, so its flag lives in the person file.)", flag)

    return resolved, optional


def load_pums(csv_path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read the PUMS housing file, keeping only the columns we need."""
    header = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig")
    available = [c.strip() for c in header.columns]
    log.info("PUMS file has %d columns", len(available))

    resolved, optional = resolve_columns(available)
    usecols = list(dict.fromkeys(list(resolved.values()) + optional))

    # PUMA/state/SERIALNO must stay strings: PUMA codes are zero-padded and
    # SERIALNO is alphanumeric in recent vintages.
    dtypes = {resolved["PUMA"]: str, resolved["ST"]: str,
              resolved["SERIALNO"]: str}
    dtypes.update({c: str for c in optional if c.startswith("F")})

    df = pd.read_csv(csv_path, usecols=usecols, dtype=dtypes,
                     encoding="utf-8-sig", low_memory=False)
    log.info("Loaded %d PUMS housing records, %d columns", len(df), df.shape[1])

    # Rename to canonical names so no downstream module cares about vintage.
    rename = {v: k for k, v in resolved.items() if v != k}
    if rename:
        df = df.rename(columns=rename)
        log.info("Renamed vintage-specific columns: %s", rename)

    df["PUMA"] = df["PUMA"].str.zfill(5)
    df["ST"] = df["ST"].str.zfill(2)
    return df, resolved


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add adjustment-applied dollars, burden flags, and universe flags.

    ADJHSG and ADJINC are stored as 7-digit integers and divide by 1e6.
    GRPIP is already a ratio and is deliberately left unadjusted.
    """
    df = df.copy()

    df["ADJINC_factor"] = df["ADJINC"] / 1_000_000
    df["ADJHSG_factor"] = df["ADJHSG"] / 1_000_000
    log.info("Adjustment factors: ADJINC %.6f-%.6f, ADJHSG %.6f-%.6f",
             df["ADJINC_factor"].min(), df["ADJINC_factor"].max(),
             df["ADJHSG_factor"].min(), df["ADJHSG_factor"].max())

    # Inflation-adjusted dollars. Nulls stay null.
    df["HINCP_adj"] = df["HINCP"] * df["ADJINC_factor"]
    df["GRNTP_adj"] = df["GRNTP"] * df["ADJHSG_factor"]

    # Universe flags over the FULL file, for the structural-missingness audit.
    df["is_housing_unit"] = df["TYPEHUGQ"] == config.TYPEHUGQ_HOUSING_UNIT
    df["is_group_quarters"] = df["TYPEHUGQ"].isin([2, 3])
    # A vacant unit is a housing unit with no tenure recorded.
    df["is_vacant"] = df["is_housing_unit"] & df["TEN"].isna()
    df["is_occupied"] = df["is_housing_unit"] & df["TEN"].notna()
    df["is_owner"] = df["TEN"].isin([config.TEN_OWN_MORTGAGE, config.TEN_OWN_FREE])
    df["is_renter"] = df["TEN"] == config.TEN_RENTER
    df["is_no_rent_paid"] = df["TEN"] == config.TEN_OCCUPIED_NO_RENT
    df["is_senior"] = df["HHLDRAGEP"] >= config.SENIOR_AGE_MIN

    df["in_target_population"] = (
        df["is_renter"] & df["is_senior"] & df["is_housing_unit"]
    )

    # Burden flags. GRPIP null -> flags null, never False. Conflating "not
    # burdened" with "unmeasurable" is exactly the error this audit exists
    # to prevent.
    grpip = df["GRPIP"]
    df["burdened"] = np.where(grpip.isna(), np.nan,
                              (grpip >= config.BURDEN_THRESHOLD).astype(float))
    df["severely_burdened"] = np.where(
        grpip.isna(), np.nan,
        (grpip >= config.SEVERE_BURDEN_THRESHOLD).astype(float))
    df["grpip_topcoded"] = np.where(grpip.isna(), np.nan,
                                    (grpip == config.GRPIP_TOPCODE).astype(float))
    df["grpip_missing"] = grpip.isna()
    df["hincp_nonpositive"] = df["HINCP"].notna() & (df["HINCP"] <= 0)

    return df


def filter_to_target(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Cut the full file down to senior renter households, logging each step."""
    n0 = len(df)
    logger.info("=" * 78)
    logger.info("FILTERING TRAIL: full PUMS file -> target population")
    logger.info("=" * 78)

    step = df[df["ST"] == config.STATE_FIPS]
    log_filter_step(logger, "state", n0, len(step),
                    f"ST == '{config.STATE_FIPS}' ({config.STATE_NAME})")

    before, step = len(step), step[step["is_housing_unit"]]
    log_filter_step(logger, "housing units only", before, len(step),
                    f"TYPEHUGQ == {config.TYPEHUGQ_HOUSING_UNIT} (drops group quarters)")

    before, step = len(step), step[step["is_occupied"]]
    log_filter_step(logger, "occupied units only", before, len(step),
                    "TEN is not null (drops vacant units)")

    before, step = len(step), step[step["is_renter"]]
    log_filter_step(logger, "renter households", before, len(step),
                    f"TEN == {config.TEN_RENTER} (drops owners and no-rent-paid)")

    before, step = len(step), step[step["is_senior"]]
    log_filter_step(logger, "senior householder", before, len(step),
                    f"HHLDRAGEP >= {config.SENIOR_AGE_MIN}")

    target = step.copy()
    logger.info("-" * 78)
    logger.info("TARGET POPULATION: %d unweighted records (%.3f%% of the "
                "full file's %d records)", len(target), len(target) / n0 * 100, n0)

    # The burden-analysis subset is smaller still: GRPIP must be present.
    n_measurable = int(target["GRPIP"].notna().sum())
    log_filter_step(logger, "GRPIP measurable", len(target), n_measurable,
                    "GRPIP is not null (see missing-data audit category 2)")
    logger.info("=" * 78)

    if target.empty:
        raise ValueError(
            "Target population is empty. Check TEN/HHLDRAGEP/TYPEHUGQ coding "
            "for this vintage before trusting any downstream output."
        )
    return target


def attach_geography(target: pd.DataFrame, puma_summary: pd.DataFrame) -> pd.DataFrame:
    """Attach county-span context to each household record."""
    out = target.merge(
        puma_summary[["PUMA", "n_counties", "county_fips_list",
                      "spans_multiple_counties"]],
        on="PUMA", how="left",
    )
    unmatched = out["n_counties"].isna().sum()
    if unmatched:
        bad = sorted(out.loc[out["n_counties"].isna(), "PUMA"].unique())
        raise ValueError(
            f"{unmatched} household records have PUMAs absent from the "
            f"crosswalk: {bad}. This indicates a PUMA vintage mismatch."
        )
    return out
