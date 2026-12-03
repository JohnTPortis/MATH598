"""Residual income: what a senior renter household has left after rent.

The 30% rent-to-income threshold is a *ratio*. It says nothing about how many
dollars remain, so it treats a household with $80,000 paying 31% the same as
one with $14,000 paying 31%. This module computes the alternative --- income
after rent, against the official poverty threshold for the household's size
--- and compares the two measures household by household and area by area.

Definitions, stated precisely because the advisor asked:

- Income is `HINCP`, total household income over the past 12 months, adjusted
  to 2024 dollars by `ADJINC`. It is an **annual** figure.
- Rent is `GRNTP`, gross rent including utilities, adjusted by `ADJHSG`. PUMS
  reports it **monthly**, so annual rent is `12 * GRNTP`.
- Residual income is `HINCP_adj - 12 * GRNTP_adj`, in annual 2024 dollars.
- A household is **residual-income poor** when its residual income falls below
  the Census poverty threshold for a household of its size. That is the
  residual income standard: after paying rent, the household cannot reach even
  a poverty standard of living on what is left.

No single arbitrary cut-off carries the argument. Three measures are reported:
rent exceeding income (which needs no justification at all), the
poverty-anchored standard above, and a sweep across multiples of the threshold
so the reader can see how the comparison responds.

One asymmetry matters. Burden is undefined when income is nonpositive, so the
published rate structurally excludes those households. Residual income is
defined for them: if income is zero and rent is positive, rent exceeds income.
The residual measure therefore covers a population the burden rate cannot see.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config, national
from . import uncertainty as U

log = logging.getLogger(__name__)

OUT_DIR = national.OUT_DIR

# Census poverty thresholds for 2024, "no related children under 18" column,
# from the Census Bureau's thresh24.xlsx. Sizes 1 and 2 use the lower
# "householder 65 years and over" rows, which is the relevant case here.
# Source: https://www2.census.gov/programs-surveys/cps/tables/time-series/
#         historical-poverty-thresholds/thresh24.xlsx
POVERTY_2024_SENIOR = {1: 15045, 2: 18961}
POVERTY_2024 = {3: 24537, 4: 32355, 5: 39019, 6: 44879, 7: 51638,
                8: 57753, 9: 69473}
THRESHOLD_YEAR = 2024

# Multiples of the poverty threshold reported as a sensitivity sweep.
SWEEP = (0.0, 0.5, 1.0, 1.5, 2.0)

BURDEN_CUT = 30.0


def poverty_threshold(np_size: np.ndarray) -> np.ndarray:
    """Poverty threshold in 2024 dollars for each household size.

    Sizes above 9 take the 9-or-more threshold, which is how the Census table
    is published.
    """
    size = np.clip(np.asarray(np_size, dtype=float), 1, 9).astype(int)
    out = np.empty(len(size), dtype=float)
    for s in range(1, 10):
        val = POVERTY_2024_SENIOR.get(s, POVERTY_2024.get(s))
        if val is None:
            raise KeyError(f"No poverty threshold for household size {s}")
        out[size == s] = val
    return out


def household_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Per-household residual income and the two classifications.

    Expects adjusted income and rent already present, or the raw columns plus
    the adjustment factors.
    """
    d = df.copy()
    if "HINCP_adj" not in d:
        if "ADJINC" not in d or "ADJHSG" not in d:
            raise ValueError("Need HINCP_adj/GRNTP_adj, or ADJINC and ADJHSG "
                             "to build them")
        d["HINCP_adj"] = d["HINCP"] * (d["ADJINC"] / 1_000_000)
        d["GRNTP_adj"] = d["GRNTP"] * (d["ADJHSG"] / 1_000_000)

    d["annual_rent"] = 12.0 * d["GRNTP_adj"]
    d["residual_income"] = d["HINCP_adj"] - d["annual_rent"]
    d["pov_threshold"] = poverty_threshold(d["NP"].to_numpy())

    # Rent above income. Defined for every household that reports rent,
    # including those the burden rate excludes for nonpositive income.
    d["rent_over_income"] = d["residual_income"] < 0

    # The poverty-anchored residual income standard.
    d["residual_poor"] = d["residual_income"] < d["pov_threshold"]

    # The ratio measure, for comparison. Undefined without positive income.
    d["burdened"] = d["GRPIP"] >= BURDEN_CUT
    d["grpip_defined"] = d["HINCP"] > 0

    return d


def _w(d: pd.DataFrame) -> np.ndarray:
    """Weight matrix: WGTP then the 80 replicates, as columns."""
    return d[U.WEIGHT_COLS].to_numpy(float)


def weighted_share(d: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    """Share of households satisfying `mask`, across all 81 weights."""
    w = _w(d)
    num = w[np.asarray(mask, bool)].sum(axis=0)
    den = w.sum(axis=0)
    return 100.0 * num / den


def headline(d: pd.DataFrame, label: str) -> pd.DataFrame:
    """Both measures with replicate-weight uncertainty, on one population."""
    rows = []
    measures = [("rent exceeds income", d.rent_over_income),
                ("residual income below the poverty threshold", d.residual_poor)]
    # Burden is only meaningful where the ratio exists. Reporting it against a
    # denominator that includes nonpositive-income households would silently
    # deflate it, so it is listed only on that population.
    if bool(d.grpip_defined.all()):
        measures.insert(0, ("cost burdened (rent >= 30% of income)", d.burdened))
    for name, mask in measures:
        r = weighted_share(d, mask.to_numpy())[None, :]
        s = U.rate_stats("x", r)
        rows.append({"population": label, "measure": name,
                     "pct": r[0, 0], "moe": s["x_moe"][0],
                     "flag": s["x_flag"][0],
                     "households": float(_w(d)[mask.to_numpy(bool)][:, 0].sum())})
    return pd.DataFrame(rows)


def sweep_table(d: pd.DataFrame) -> pd.DataFrame:
    """How the residual measure responds to where the line is drawn."""
    rows = []
    for m in SWEEP:
        mask = (d.residual_income < m * d.pov_threshold).to_numpy()
        r = weighted_share(d, mask)[None, :]
        rows.append({"multiple_of_poverty_threshold": m,
                     "median_cutoff_dollars": float(
                         np.median(m * d.pov_threshold)),
                     "pct": r[0, 0],
                     "moe": U.rate_stats("x", r)["x_moe"][0]})
    return pd.DataFrame(rows)


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    """Where the two measures agree and disagree, household by household.

    Restricted to households with a defined rent-to-income ratio, so the two
    measures are compared on exactly the same households.
    """
    c = d[d.grpip_defined].copy()
    w = _w(c)
    tot = w[:, 0].sum()
    rows = []
    for b in (True, False):
        for p in (True, False):
            m = ((c.burdened == b) & (c.residual_poor == p)).to_numpy()
            r = weighted_share(c, m)[None, :]
            sub = c[m]
            rows.append({
                "burdened": b, "residual_poor": p,
                "agree": b == p,
                "pct_of_households": r[0, 0],
                "moe": U.rate_stats("x", r)["x_moe"][0],
                "households": float(w[m][:, 0].sum()),
                "median_income": float(np.nanmedian(sub.HINCP_adj)) if m.any() else np.nan,
                "median_annual_rent": float(np.nanmedian(sub.annual_rent)) if m.any() else np.nan,
                "median_residual": float(np.nanmedian(sub.residual_income)) if m.any() else np.nan,
                "median_grpip": float(np.nanmedian(sub.GRPIP)) if m.any() else np.nan,
                "grpip_missing": int(sub.GRPIP.isna().sum()),
                "median_size": float(np.nanmedian(sub.NP)) if m.any() else np.nan,
            })
    out = pd.DataFrame(rows)
    out["share_of_total_pct"] = 100.0 * out.households / tot
    return out


def puma_rates(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per-area rates for both measures, each with its own SDR uncertainty."""
    frames = []
    for name, col in (("burden", "burdened"),
                      ("residual_poor", "residual_poor"),
                      ("rent_over_income", "rent_over_income")):
        # Burden is only defined where income is positive; the residual
        # measures use every household that reports rent.
        sub = d[d.grpip_defined] if name == "burden" else d
        g = sub.groupby(keys, observed=True)
        num = g.apply(lambda x: pd.Series(
            _w(x)[x[col].to_numpy(bool)].sum(axis=0)), include_groups=False)
        den = g.apply(lambda x: pd.Series(_w(x).sum(axis=0)),
                      include_groups=False)
        r = 100.0 * num.to_numpy() / den.to_numpy()
        stats = U.rate_stats(name, r)
        f = pd.DataFrame({f"{name}_pct": r[:, 0], **stats}, index=num.index)
        f[f"{name}_n"] = g.size()
        frames.append(f)
    out = pd.concat(frames, axis=1).reset_index()
    return out


def alabama() -> dict:
    """Everything above, on the Alabama file. Fast: no streaming needed."""
    p = config.TABLE_DIR / "senior_renter_households.parquet"
    d = household_measures(pd.read_parquet(p))
    log.info("Alabama: %d senior renter households sampled", len(d))
    log.info("  median annual income %.0f, median annual rent %.0f, "
             "median residual %.0f (2024 dollars)",
             np.median(d.HINCP_adj), np.median(d.annual_rent),
             np.median(d.residual_income))
    return {"households": d,
            "headline_all": headline(d, "all senior renters"),
            "headline_defined": headline(d[d.grpip_defined],
                                         "with a defined rent-to-income ratio"),
            "sweep": sweep_table(d[d.grpip_defined]),
            "agreement": agreement(d),
            "pumas": puma_rates(d, ["PUMA"])}


# --------------------------------------------------------------------------
# National pass. Its own stream, so national.py and its load-bearing Alabama
# cross-check are left untouched.
# --------------------------------------------------------------------------
STREAM_COLS = ["PUMA", "TEN", "TYPEHUGQ", "HHLDRAGEP", "GRPIP", "HINCP",
               "GRNTP", "NP", "ADJINC", "ADJHSG"]
CHUNK_ROWS = 400_000

PUMA_CSV = OUT_DIR / "puma_residual_income.csv"
AGREEMENT_CSV = OUT_DIR / "residual_agreement.csv"
HEADLINE_CSV = OUT_DIR / "residual_headline.csv"
SWEEP_CSV = OUT_DIR / "residual_sweep.csv"


def stream_national(zip_path=None) -> pd.DataFrame:
    """Senior renter households nationally, with residual income attached."""
    import zipfile

    zip_path = zip_path or (config.RAW_DIR / "national" / "csv_hus.zip")
    kept = []
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        if not members:
            raise ValueError(f"No CSV members inside {zip_path}")
        log.info("Streaming %d member(s) for residual income", len(members))
        for member in members:
            with zf.open(member) as fh:
                header = list(pd.read_csv(fh, nrows=0).columns)
            st = national._state_column(header)
            missing = [c for c in STREAM_COLS if c not in header]
            if missing:
                raise KeyError(f"{member} is missing {missing}")
            with zf.open(member) as fh:
                reader = pd.read_csv(
                    fh, usecols=STREAM_COLS + [st] + U.WEIGHT_COLS,
                    chunksize=CHUNK_ROWS,
                    dtype={st: str, "PUMA": str,
                           **{c: "int32" for c in U.WEIGHT_COLS}},
                    low_memory=False)
                for chunk in reader:
                    chunk = chunk.rename(columns={st: "state_fips"})
                    chunk["state_fips"] = chunk["state_fips"].str.zfill(2)
                    chunk["PUMA"] = chunk["PUMA"].str.zfill(5)
                    m = ((chunk["TYPEHUGQ"] == config.TYPEHUGQ_HOUSING_UNIT)
                         & chunk["TEN"].notna()
                         & (chunk["TEN"] == config.TEN_RENTER)
                         & (chunk["HHLDRAGEP"] >= config.SENIOR_AGE_MIN)
                         & ~chunk["state_fips"].isin(national.EXCLUDED_STATE_FIPS))
                    sub = chunk[m]
                    if len(sub):
                        kept.append(sub.copy())
            log.info("  %s done, %d senior renter rows so far", member,
                     sum(len(k) for k in kept))
    out = pd.concat(kept, ignore_index=True)
    log.info("National senior renters: %d sampled households", len(out))
    return household_measures(out)


def crosscheck_alabama(nat: pd.DataFrame) -> None:
    """The national stream must reproduce Alabama from the small file."""
    al_small = household_measures(
        pd.read_parquet(config.TABLE_DIR / "senior_renter_households.parquet"))
    al_nat = nat[nat.state_fips == "01"]
    checks = {
        "sampled households": (len(al_small), len(al_nat)),
        "weighted households": (float(al_small.WGTP.sum()),
                                float(al_nat.WGTP.sum())),
        "rent over income (weighted)":
            (float(al_small.loc[al_small.rent_over_income, "WGTP"].sum()),
             float(al_nat.loc[al_nat.rent_over_income, "WGTP"].sum())),
        "residual poor (weighted)":
            (float(al_small.loc[al_small.residual_poor, "WGTP"].sum()),
             float(al_nat.loc[al_nat.residual_poor, "WGTP"].sum())),
    }
    bad = {k: v for k, v in checks.items()
           if not np.isclose(v[0], v[1], rtol=1e-9, atol=1e-6)}
    if bad:
        raise ValueError(f"Alabama cross-check failed for residual income: {bad}")
    log.info("Alabama cross-check passed on %d checks", len(checks))


def build_national() -> dict:
    """Stream, cross-check, and write every residual-income output."""
    nat = stream_national()
    crosscheck_alabama(nat)

    defined = nat[nat.grpip_defined]
    head = pd.concat([headline(nat, "all senior renters"),
                      headline(defined, "with a defined rent-to-income ratio")],
                     ignore_index=True)
    sweep = sweep_table(defined)
    agree = agreement(nat)
    pumas = puma_rates(nat, ["state_fips", "PUMA"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    head.to_csv(HEADLINE_CSV, index=False)
    sweep.to_csv(SWEEP_CSV, index=False)
    agree.to_csv(AGREEMENT_CSV, index=False)
    pumas.to_csv(PUMA_CSV, index=False)

    log.info("=" * 78)
    for r in head.itertuples():
        log.info("  %-46s %5.2f%% +/- %.2f  (%s)", r.measure[:46], r.pct,
                 r.moe, r.population)
    log.info("Disagreement between the two measures:")
    for r in agree.itertuples():
        if not r.agree:
            log.info("  burdened=%-5s residual_poor=%-5s  %5.2f%% of households, "
                     "median income %7.0f, median residual %7.0f",
                     r.burdened, r.residual_poor, r.pct_of_households,
                     r.median_income, r.median_residual)
    rho = pumas[["burden_pct", "residual_poor_pct"]].corr().iloc[0, 1]
    log.info("Across %d PUMAs, r(burden rate, residual-poor rate) = %+.3f",
             len(pumas), rho)
    log.info("Wrote %s, %s, %s, %s", HEADLINE_CSV.name, SWEEP_CSV.name,
             AGREEMENT_CSV.name, PUMA_CSV.name)
    return {"national": nat, "headline": head, "sweep": sweep,
            "agreement": agree, "pumas": pumas, "puma_corr": float(rho)}


if __name__ == "__main__":                                      # pragma: no cover
    from .logging_setup import setup_logging
    setup_logging()
    build_national()
