"""County-level estimates from *published* ACS tables, and a check of their MOEs.

PUMS cannot identify counties, but the Census publishes table B25072 (age of
householder by gross rent as a percentage of household income) for every
county. The senior burden rate and its MOE have to be *derived* from that
table's cells:

    p = (30-34.9% + 35%+) / (total 65+ - not computed)

Its MOE uses the Census approximation for a derived proportion (ACS
"Understanding and Using American Community Survey Data", ch. 8):

    MOE(p) = sqrt(MOE_X^2 - p^2 * MOE_Y^2) / Y      (X a subset of Y)
    falling back to the ratio form, with +, when the radicand is negative.

That formula ignores covariances between cells, so it is checked here against
exact replicate-based MOEs. B25072 is not in the Census Variance Replicate
Tables, but B25070 (the same burden measure for all renters) is, at county
level, with all 80 replicate estimates. Computing the B25070 burden MOE both
ways for every US county shows where the approximation can be trusted.
"""

from __future__ import annotations

import logging
import zipfile

import numpy as np
import pandas as pd

from . import config, uncertainty as U
from .download import download_file

log = logging.getLogger("published")

PUB_DIR = config.RAW_DIR / "published"
B25072_URL = ("https://www2.census.gov/programs-surveys/acs/summary_file/2024/"
              "table-based-SF/data/5YRData/acsdt5y2024-b25072.dat")
B25070_VRT_URL = ("https://www2.census.gov/programs-surveys/acs/replicate_estimates/"
                  "2024/data/5-year/050/B25070.csv.zip")
B25072_FILE = PUB_DIR / "acsdt5y2024-b25072.dat"
B25070_VRT_FILE = PUB_DIR / "B25070_county_vrt_2024_5yr.csv.zip"

OUT_DIR = config.OUTPUT_DIR / "national"
AL_COUNTY_CSV = OUT_DIR / "alabama_county_published_moe.csv"
VALIDATION_CSV = OUT_DIR / "county_moe_formula_validation.csv"
STATE_MOE_CSV = OUT_DIR / "state_moe_pums_vs_published.csv"

# B25072 cells for householders 65 and over
B72_TOTAL, B72_BURDEN, B72_NOT_COMPUTED = 23, (27, 28), 29
# B25070 cells (all renters): 1 total, 7-10 are 30%+, 11 not computed
B70_TOTAL, B70_BURDEN, B70_NOT_COMPUTED = 1, (7, 8, 9, 10), 11

BASE_BINS = [0, 100, 500, 2000, np.inf]
BASE_LABELS = ["under 100", "100-499", "500-1,999", "2,000+"]


def fetch(force: bool = False) -> None:
    download_file(B25072_URL, B25072_FILE, force=force)
    download_file(B25070_VRT_URL, B25070_VRT_FILE, force=force)


def derived_proportion_moe(x, mx, y, my):
    """Census approximation for the MOE of p = x / y, x a subset of y."""
    p = x / y
    rad = mx ** 2 - p ** 2 * my ** 2
    moe = np.where(rad > 0, np.sqrt(np.clip(rad, 0, None)),
                   np.sqrt(mx ** 2 + p ** 2 * my ** 2)) / y
    return p * 100, moe * 100, rad <= 0


def _b25072(geo_prefix: str) -> pd.DataFrame:
    cells = [B72_TOTAL, *B72_BURDEN, B72_NOT_COMPUTED]
    cols = ["GEO_ID"] + [f"B25072_{t}{c:03d}" for c in cells for t in ("E", "M")]
    d = pd.read_csv(B25072_FILE, sep="|", usecols=cols, dtype={"GEO_ID": str})
    d = d[d.GEO_ID.str.startswith(geo_prefix)].copy()
    E = lambda c: d[f"B25072_E{c:03d}"].astype(float)
    M = lambda c: d[f"B25072_M{c:03d}"].astype(float)
    x = sum(E(c) for c in B72_BURDEN)
    mx = np.sqrt(sum(M(c) ** 2 for c in B72_BURDEN))
    y = E(B72_TOTAL) - E(B72_NOT_COMPUTED)
    my = np.sqrt(M(B72_TOTAL) ** 2 + M(B72_NOT_COMPUTED) ** 2)
    p, moe, ratio_form = derived_proportion_moe(x, mx, y, my)
    return pd.DataFrame({"GEO_ID": d.GEO_ID, "base_households": y, "burden_pct": p,
                         "burden_moe_approx": moe, "ratio_form_used": ratio_form})


def alabama_counties(county_names: pd.Series) -> pd.DataFrame:
    """Published 65+ burden rate and derived MOE for all 67 Alabama counties."""
    out = _b25072("0500000US01")
    out.insert(0, "county_fips", out.GEO_ID.str[-5:])
    out.insert(1, "county_name", out.county_fips.map(county_names))
    out["lo"] = np.clip(out.burden_pct - out.burden_moe_approx, 0, 100)
    out["hi"] = np.clip(out.burden_pct + out.burden_moe_approx, 0, 100)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = out.burden_moe_approx / U.Z90 / out.burden_pct
    out["flag"] = U.flag(out.burden_pct.to_numpy(), out.burden_moe_approx.to_numpy(),
                         cv.to_numpy())
    out["base_size"] = pd.cut(out.base_households, BASE_BINS, labels=BASE_LABELS, right=False)
    if len(out) != 67:
        raise ValueError(f"Expected 67 Alabama counties in B25072, found {len(out)}")
    return out.drop(columns="GEO_ID").sort_values("county_fips").reset_index(drop=True)


def validate_formula() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact (replicate) vs approximate MOE of the B25070 burden rate, every US county.

    Returns (per-county comparison, summary by denominator size).
    """
    with zipfile.ZipFile(B25070_VRT_FILE) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), dtype={"GEOID": str}, encoding="latin-1")
    d = d[d.GEOID.notna() & d.ORDER.notna()]
    d["ORDER"] = d.ORDER.astype(int)
    reps = [f"Var_Rep{i}" for i in range(1, U.N_REP + 1)]
    cell = {o: g.set_index("GEOID") for o, g in d.groupby("ORDER")}

    # The table's own MOEs must equal 1.645 x SDR SE of its replicates, or the
    # replicate columns are not what we think they are.
    tot = cell[B70_TOTAL]
    se = np.sqrt(4 / U.N_REP * ((tot[reps].to_numpy(float)
                                 - tot["ESTIMATE"].to_numpy(float)[:, None]) ** 2).sum(1))
    agree = np.nanmedian(tot["MOE"].to_numpy(float) / (U.Z90 * se))
    if not 0.99 < agree < 1.01:
        raise ValueError(f"B25070 published MOEs do not match their replicates ({agree:.3f})")

    X = sum(cell[o]["ESTIMATE"] for o in B70_BURDEN)
    Y = cell[B70_TOTAL]["ESTIMATE"] - cell[B70_NOT_COMPUTED]["ESTIMATE"]
    Xr = sum(cell[o][reps].to_numpy(float) for o in B70_BURDEN)
    Yr = cell[B70_TOTAL][reps].to_numpy(float) - cell[B70_NOT_COMPUTED][reps].to_numpy(float)
    p = (X / Y).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = U.Z90 * np.sqrt(4 / U.N_REP * ((Xr / Yr - p[:, None]) ** 2).sum(1)) * 100
    mX = np.sqrt(sum(cell[o]["MOE"] ** 2 for o in B70_BURDEN))
    mY = np.sqrt(cell[B70_TOTAL]["MOE"] ** 2 + cell[B70_NOT_COMPUTED]["MOE"] ** 2)
    _, approx, _ = derived_proportion_moe(X, mX, Y, mY)

    comp = pd.DataFrame({"county_fips": X.index.str[-5:], "base_households": Y.to_numpy(),
                         "burden_pct": p * 100, "moe_exact": exact,
                         "moe_approx": np.asarray(approx)}).dropna()
    comp = comp[comp.moe_exact > 0]
    comp["approx_over_exact"] = comp.moe_approx / comp.moe_exact
    comp["base_size"] = pd.cut(comp.base_households, BASE_BINS, labels=BASE_LABELS, right=False)
    summary = (comp.groupby("base_size", observed=True)
                   .agg(counties=("approx_over_exact", "size"),
                        median_ratio=("approx_over_exact", "median"),
                        p10_ratio=("approx_over_exact", lambda s: s.quantile(.1)),
                        p90_ratio=("approx_over_exact", lambda s: s.quantile(.9)),
                        median_moe_exact=("moe_exact", "median"),
                        median_moe_approx=("moe_approx", "median"))
                   .reset_index())
    log.info("Derived-proportion MOE formula vs exact replicate MOE, %d US counties: "
             "median ratio %.2f", len(comp), comp.approx_over_exact.median())
    return comp, summary


def states_pums_vs_published(states: pd.DataFrame) -> pd.DataFrame:
    """Sanity check on our replicate SEs: PUMS is a subsample of the ACS, so a
    PUMS MOE should be somewhat larger than the published-table MOE for the
    same state, never wildly different."""
    pub = _b25072("0400000US")
    pub["state_fips"] = pub.GEO_ID.str[-2:]
    out = states[["state_fips", "state_abbr", "n_unweighted", "burden_rate_pct",
                  "burden_moe"]].merge(
        pub[["state_fips", "burden_pct", "burden_moe_approx"]], on="state_fips")
    out = out.rename(columns={"burden_rate_pct": "pums_burden_pct", "burden_moe": "pums_moe",
                              "burden_pct": "published_burden_pct",
                              "burden_moe_approx": "published_moe"})
    out["pums_over_published_moe"] = out.pums_moe / out.published_moe
    out["gap_pts"] = out.pums_burden_pct - out.published_burden_pct
    # Is the gap between the two estimates within their combined uncertainty?
    out["gap_over_combined_moe"] = out.gap_pts / np.sqrt(out.pums_moe ** 2 + out.published_moe ** 2)
    return out


def run(states: pd.DataFrame, county_names: pd.Series) -> dict:
    fetch()
    al = alabama_counties(county_names)
    comp, summary = validate_formula()
    st = states_pums_vs_published(states)
    al.to_csv(AL_COUNTY_CSV, index=False)
    summary.to_csv(VALIDATION_CSV, index=False)
    st.to_csv(STATE_MOE_CSV, index=False)
    for p in (AL_COUNTY_CSV, VALIDATION_CSV, STATE_MOE_CSV):
        log.info("Wrote %s", p)
    return {"al": al, "comparison": comp, "summary": summary, "states": st}
