"""The missing-data audit. This is the most important output in the project.

Missingness in PUMS is not one thing, and collapsing it into a single null
count destroys the information that matters. Five distinct categories are
reported separately, statewide and per PUMA, as counts and as percentages
of the denominator that is actually relevant to each:

  1. Structurally N/A  -- owners, vacant units, group quarters, occupied
     without payment of rent. GRPIP is undefined for these by design. They
     are correctly excluded and are not a data quality problem.
     Denominator: all records in the file.

  2. Renter households with HINCP <= 0, whose GRPIP is therefore N/A.
     PUMS defines GRPIP only for positive household income, so these
     households are silently dropped from every burden calculation --
     despite being, on the face of it, the most financially vulnerable
     group in the population. Flagged prominently.
     Denominator: the target population (senior renter households).

  3. Top-coded GRPIP == 101, meaning "101 percent or more". These records
     are censored, not measured. They count as burdened, but their actual
     burden is unknown and unbounded above.
     Denominator: target population with a non-null GRPIP.

  4. Allocated (imputed) values, per the F-prefixed allocation flags. A
     flag of 1 means the Census Bureau imputed that value rather than
     collecting it. Reported per key variable.
     Denominator: the target population.

  5. Genuinely unexplained nulls -- anything null that categories 1-4 do
     not account for. Should be near zero; a non-zero count means an
     assumption above is wrong and needs investigation.
     Denominator: the target population.
"""

from __future__ import annotations

import logging

import pandas as pd

from . import config

log = logging.getLogger("audit")

CATEGORY_LABELS = {
    "cat1_structural_na": "1. Structurally N/A (owner/vacant/GQ/no-rent)",
    "cat2_renter_nonpositive_income": "2. Renter, HINCP <= 0, GRPIP N/A",
    "cat3_topcoded_grpip": "3. Top-coded GRPIP == 101 (censored)",
    "cat4_any_allocated": "4. Any key value allocated (imputed)",
    "cat5_unexplained_null": "5. Unexplained null",
}

# Categories drawn per PUMA in the stacked bar chart, in plot order.
PUMA_STACK_COLUMNS = [
    "cat2_renter_nonpositive_income",
    "cat3_topcoded_grpip",
    "cat4_any_allocated",
    "cat5_unexplained_null",
]


def present_allocation_flags(df: pd.DataFrame) -> list[str]:
    """Which of the key allocation flags this vintage actually carries."""
    return [f for f in config.KEY_ALLOCATION_FLAGS if f in df.columns]


def _flag_is_allocated(series: pd.Series) -> pd.Series:
    """Allocation flags are '1' when allocated, '0' when reported.

    They are read as strings so a blank stays distinguishable from a zero.
    """
    return series.fillna("0").astype(str).str.strip().eq("1")


def audit_full_file(full: pd.DataFrame) -> pd.DataFrame:
    """Category 1: structural N/A across the entire Alabama PUMS file."""
    n = len(full)
    rows = [
        ("Total records in file", n),
        ("Group quarters (TYPEHUGQ in 2,3)", int(full["is_group_quarters"].sum())),
        ("Vacant housing units (TEN null)", int(full["is_vacant"].sum())),
        ("Owner-occupied (TEN in 1,2)", int(full["is_owner"].sum())),
        ("Occupied, no rent paid (TEN == 4)", int(full["is_no_rent_paid"].sum())),
        ("Renter-occupied (TEN == 3)", int(full["is_renter"].sum())),
        ("  of which senior (HHLDRAGEP >= 65)",
         int((full["is_renter"] & full["is_senior"]).sum())),
    ]
    out = pd.DataFrame(rows, columns=["category", "count"])
    out["pct_of_file"] = (out["count"] / n * 100).round(3)

    structural = int((full["is_group_quarters"] | full["is_vacant"]
                      | full["is_owner"] | full["is_no_rent_paid"]).sum())
    log.info("Category 1 -- structurally N/A: %d of %d records (%.2f%%) have "
             "no GRPIP by definition", structural, n, structural / n * 100)
    return out


def audit_target_population(target: pd.DataFrame) -> pd.DataFrame:
    """Build per-record audit category flags on the target population."""
    df = target.copy()
    n = len(df)

    # Category 2 -- the headline. Renter households with non-positive income
    # have no defined rent-to-income ratio.
    df["cat2_renter_nonpositive_income"] = (
        df["hincp_nonpositive"] & df["GRPIP"].isna()
    )
    # Income itself missing is a separate, smaller problem worth naming.
    df["hincp_null"] = df["HINCP"].isna()

    # Category 3 -- censored, not measured.
    df["cat3_topcoded_grpip"] = df["GRPIP"].eq(config.GRPIP_TOPCODE)

    # Category 4 -- allocation flags.
    flags = present_allocation_flags(df)
    for flag in flags:
        df[f"alloc_{flag}"] = _flag_is_allocated(df[flag])
    if flags:
        df["cat4_any_allocated"] = df[[f"alloc_{f}" for f in flags]].any(axis=1)
    else:
        df["cat4_any_allocated"] = False
        log.warning("No key allocation flags present; category 4 is all-zero")

    # Category 5 -- null GRPIP that category 2 does not explain.
    df["cat5_unexplained_null"] = (
        df["GRPIP"].isna() & ~df["cat2_renter_nonpositive_income"]
    )

    df["grpip_measurable"] = df["GRPIP"].notna()

    n_cat2 = int(df["cat2_renter_nonpositive_income"].sum())
    n_cat5 = int(df["cat5_unexplained_null"].sum())
    log.info("Category 2 -- senior renters with HINCP <= 0 and no GRPIP: "
             "%d of %d (%.2f%%) DROPPED from all burden calculations",
             n_cat2, n, n_cat2 / n * 100 if n else 0)
    log.info("Category 3 -- top-coded GRPIP == 101: %d of %d (%.2f%%)",
             int(df["cat3_topcoded_grpip"].sum()), n,
             df["cat3_topcoded_grpip"].sum() / n * 100 if n else 0)
    log.info("Category 4 -- at least one key value allocated: %d of %d (%.2f%%)",
             int(df["cat4_any_allocated"].sum()), n,
             df["cat4_any_allocated"].sum() / n * 100 if n else 0)
    if n_cat5:
        log.warning("Category 5 -- %d unexplained null GRPIP values in the "
                    "target population. These are NOT explained by "
                    "non-positive income. Investigate before trusting the "
                    "burden rate.", n_cat5)
    else:
        log.info("Category 5 -- unexplained nulls: 0 (all null GRPIP in the "
                 "target population is explained by HINCP <= 0)")
    return df


def statewide_audit_table(full: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Assemble the statewide audit as a tidy table with honest denominators."""
    n_file = len(full)
    n_target = len(target)
    n_measurable = int(target["grpip_measurable"].sum())

    rows: list[dict] = []

    def add(cat, label, count, denom, denom_label):
        rows.append({
            "category": cat, "measure": label, "count": int(count),
            "denominator": int(denom), "denominator_label": denom_label,
            "pct": round(count / denom * 100, 3) if denom else None,
        })

    structural = int((full["is_group_quarters"] | full["is_vacant"]
                      | full["is_owner"] | full["is_no_rent_paid"]).sum())
    add("1. Structural N/A", "All structurally-N/A records", structural,
        n_file, "all records in file")
    add("1. Structural N/A", "Group quarters", full["is_group_quarters"].sum(),
        n_file, "all records in file")
    add("1. Structural N/A", "Vacant housing units", full["is_vacant"].sum(),
        n_file, "all records in file")
    add("1. Structural N/A", "Owner-occupied", full["is_owner"].sum(),
        n_file, "all records in file")
    add("1. Structural N/A", "Occupied without payment of rent",
        full["is_no_rent_paid"].sum(), n_file, "all records in file")

    add("2. Renter, HINCP <= 0", "Senior renters with HINCP <= 0 and GRPIP N/A",
        target["cat2_renter_nonpositive_income"].sum(), n_target,
        "target population")
    add("2. Renter, HINCP <= 0", "Senior renters with HINCP null",
        target["hincp_null"].sum(), n_target, "target population")
    add("2. Renter, HINCP <= 0", "Weighted households dropped (WGTP)",
        target.loc[target["cat2_renter_nonpositive_income"], "WGTP"].sum(),
        target["WGTP"].sum(), "weighted target population")

    add("3. Top-coded GRPIP", "GRPIP == 101 (101% or more)",
        target["cat3_topcoded_grpip"].sum(), n_measurable,
        "target population with measurable GRPIP")

    for flag in present_allocation_flags(target):
        add("4. Allocated values", f"{flag} allocated",
            target[f"alloc_{flag}"].sum(), n_target, "target population")
    add("4. Allocated values", "Any key variable allocated",
        target["cat4_any_allocated"].sum(), n_target, "target population")
    for flag in config.KEY_ALLOCATION_FLAGS:
        if flag not in target.columns:
            rows.append({
                "category": "4. Allocated values",
                "measure": f"{flag} NOT PRESENT in this vintage",
                "count": None, "denominator": n_target,
                "denominator_label": "target population", "pct": None,
            })

    add("5. Unexplained nulls", "Null GRPIP not explained by HINCP <= 0",
        target["cat5_unexplained_null"].sum(), n_target, "target population")

    add("Reference", "Target population (senior renter households)",
        n_target, n_file, "all records in file")
    add("Reference", "Target population with measurable GRPIP",
        n_measurable, n_target, "target population")

    return pd.DataFrame(rows)


def per_puma_audit(target: pd.DataFrame) -> pd.DataFrame:
    """Every audit category broken out by PUMA, as counts and percentages."""
    flags = present_allocation_flags(target)

    agg = {
        "n_target": ("SERIALNO", "size"),
        "n_measurable": ("grpip_measurable", "sum"),
        "cat2_renter_nonpositive_income": ("cat2_renter_nonpositive_income", "sum"),
        "cat3_topcoded_grpip": ("cat3_topcoded_grpip", "sum"),
        "cat4_any_allocated": ("cat4_any_allocated", "sum"),
        "cat5_unexplained_null": ("cat5_unexplained_null", "sum"),
        "hincp_null": ("hincp_null", "sum"),
    }
    for flag in flags:
        agg[f"alloc_{flag}"] = (f"alloc_{flag}", "sum")

    out = target.groupby("PUMA").agg(**agg).reset_index()

    for col in ["cat2_renter_nonpositive_income", "cat4_any_allocated",
                "cat5_unexplained_null", "hincp_null"] + [f"alloc_{f}" for f in flags]:
        out[f"pct_{col}"] = (out[col] / out["n_target"] * 100).round(2)

    # Top-coding is a property of the measured records, not of the target pop,
    # so this one percentage uses n_measurable while every other pct_ column
    # above uses n_target.
    # A PUMA with no measurable records gets NaN, never a divide-by-zero.
    measurable = out["n_measurable"].astype(float).where(out["n_measurable"] > 0)
    out["pct_cat3_topcoded_grpip"] = (
        out["cat3_topcoded_grpip"] / measurable * 100
    ).round(2)

    for col in ["n_target", "n_measurable", "cat2_renter_nonpositive_income",
                "cat3_topcoded_grpip", "cat4_any_allocated",
                "cat5_unexplained_null", "hincp_null"]:
        out[col] = out[col].astype(int)

    return out
