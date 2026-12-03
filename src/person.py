"""Social Security dependence among seniors, from the PUMS person file.

The Harvard Joint Center reports that low-income households aged 65 and over
draw about 85% of their income from Social Security. That is the stated
mechanism for why senior renters get squeezed when local rents rise: their
incomes do not track local wages. This module measures it per PUMA.

Unlike the other area characteristics, this one is not simply another view of
the urban-rural gradient, which is why it was worth the extra file. Two
measures, both over people aged 65 and over:

- **Aggregate share**: total Social Security income over total personal
  income. One number for the area's seniors as a group.
- **Dependent share**: the percentage of seniors who draw at least 90% of
  their personal income from Social Security.

The person file is streamed out of its zip, never extracted, exactly as the
housing file is. ADJINC is not applied: both measures are ratios of two
amounts on the same record, so the adjustment cancels.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, national
from .download import download_file

log = logging.getLogger("person")

PERSON_PUMS_URL = (
    "https://www2.census.gov/programs-surveys/acs/data/pums/2024/5-Year/csv_pus.zip"
)
PERSON_ZIP = config.RAW_DIR / "national" / "csv_pus.zip"

OUT_DIR = national.OUT_DIR
PUMA_PERSON_CSV = OUT_DIR / "puma_person.csv"
STATE_PERSON_CSV = OUT_DIR / "state_person.csv"

# SSP is Social Security retirement income. SSIP (Supplemental Security
# Income) is a separate, means-tested programme and is deliberately not folded
# in: the JCHS figure this measure is built against refers to Social Security.
USECOLS = ["PUMA", "AGEP", "SSP", "PINCP", "PWGTP"]
CHUNK_ROWS = 1_000_000

# "Mainly Social Security" -- at least this share of personal income.
DEPENDENT_THRESHOLD = 0.90


def stream(zip_path: Path) -> pd.DataFrame:
    """Per-PUMA Social Security measures for people aged 65 and over."""
    parts: list[pd.DataFrame] = []
    n_all = n_senior = n_income = 0

    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        if not members:
            raise ValueError(f"No CSV members inside {zip_path}")
        log.info("Person file holds %d CSV member(s)", len(members))

        for member in members:
            with zf.open(member) as fh:
                header = list(pd.read_csv(fh, nrows=0).columns)
            st = national._state_column(header)
            missing = [c for c in USECOLS if c not in header]
            if missing:
                raise KeyError(f"{member} is missing required columns {missing}")

            with zf.open(member) as fh:
                reader = pd.read_csv(fh, usecols=USECOLS + [st], chunksize=CHUNK_ROWS,
                                     dtype={st: str, "PUMA": str}, low_memory=False)
                n_member = 0
                for chunk in reader:
                    chunk = chunk.rename(columns={st: "ST"})
                    chunk["ST"] = chunk["ST"].str.zfill(2)
                    chunk["PUMA"] = chunk["PUMA"].str.zfill(5)
                    chunk = chunk[~chunk["ST"].isin(national.EXCLUDED_STATE_FIPS)]
                    n_member += len(chunk)
                    n_all += len(chunk)

                    d = chunk[(chunk["AGEP"] >= config.SENIOR_AGE_MIN)
                              & (chunk["PWGTP"] > 0)]
                    n_senior += len(d)
                    # A ratio needs a positive denominator. Seniors with no
                    # personal income are counted in the denominator of the
                    # dependent share but cannot contribute a ratio, so they
                    # are excluded from both and reported.
                    d = d[d["PINCP"] > 0]
                    n_income += len(d)
                    if d.empty:
                        continue

                    w = d["PWGTP"].to_numpy(np.float64)
                    ssp = d["SSP"].fillna(0).to_numpy(np.float64)
                    pincp = d["PINCP"].to_numpy(np.float64)
                    parts.append(pd.DataFrame({
                        "state_fips": d["ST"].to_numpy(),
                        "PUMA": d["PUMA"].to_numpy(),
                        "senior_persons": w,
                        "ss_income": w * ssp,
                        "total_income": w * pincp,
                        "ss_dependent": w * (ssp / pincp >= DEPENDENT_THRESHOLD),
                    }).groupby(["state_fips", "PUMA"], sort=False).sum())
                log.info("  %s: %d records", member, n_member)

    log.info("Person records: %s total, %s aged %d+, %s of those with positive "
             "personal income", f"{n_all:,}", f"{n_senior:,}",
             config.SENIOR_AGE_MIN, f"{n_income:,}")
    return pd.concat(parts).groupby(["state_fips", "PUMA"]).sum().reset_index()


def build(force: bool = False) -> pd.DataFrame:
    """Both measures, per PUMA and per state. Writes both CSVs."""
    path = download_file(PERSON_PUMS_URL, PERSON_ZIP, force=force)
    tot = stream(path)

    def derive(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["ss_income_share_pct"] = d.ss_income / d.total_income * 100.0
        d["ss_dependent_pct"] = d.ss_dependent / d.senior_persons * 100.0
        return d.drop(columns=["ss_income", "total_income", "ss_dependent",
                               "senior_persons"])

    puma = derive(tot).sort_values(["state_fips", "PUMA"])
    state = derive(tot.groupby("state_fips").sum(numeric_only=True).reset_index())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    puma.to_csv(PUMA_PERSON_CSV, index=False)
    state.to_csv(STATE_PERSON_CSV, index=False)
    log.info("Social Security measures for %d PUMAs and %d states", len(puma), len(state))
    log.info("  aggregate share of senior income from Social Security: "
             "%.1f%% to %.1f%% (median %.1f%%)",
             puma.ss_income_share_pct.min(), puma.ss_income_share_pct.max(),
             puma.ss_income_share_pct.median())
    log.info("  seniors drawing %d%%+ of income from it: %.1f%% to %.1f%%",
             int(DEPENDENT_THRESHOLD * 100), puma.ss_dependent_pct.min(),
             puma.ss_dependent_pct.max())
    return puma
