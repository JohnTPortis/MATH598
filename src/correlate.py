"""Correlation between the senior burden rate and area characteristics.

Descriptive only -- no model is fitted here. The point is to find out whether
these area characteristics carry enough signal to be worth putting in one.

Two things make a naive correlation misleading, and both are handled:

**Attenuation.** The burden rate is itself measured with error, and badly so:
864 of 2,462 PUMAs are flagged imprecise. Random error in y pulls any
correlation toward zero, so the raw r understates the real relationship. With
exact replicate-weight variances in hand the reliability of y can be estimated
directly -- var(true) / var(observed) -- and r divided by its square root. The
corrected value assumes the covariate itself is measured without error, which
is close but not exact: it comes from the full sample rather than the senior
renter subsample, so its error is much smaller, not absent.

**Skew.** Density spans five orders of magnitude, so it enters as log10. A
Pearson r on raw density would be driven almost entirely by Manhattan. The
rank correlation is reported alongside for every factor as a check that no
single transform choice is doing the work.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import national, uncertainty as U

log = logging.getLogger("correlate")

OUT_DIR = national.OUT_DIR
CORRELATION_CSV = OUT_DIR / "burden_covariate_correlations.csv"

N_TERCILES = 3

# The three factors the advisor asked about, plus the senior-share companion to
# median householder age. `log` marks a factor that enters as log10 because its
# raw distribution is multiplicative, not additive.
FACTORS = [
    {"key": "density_per_sq_mi", "short": "density", "label": "Population density",
     "unit": "people per sq mi", "log": True,
     "note": "PUMAs hold roughly equal population by design, so density \u2014 not "
             "headcount \u2014 is where population varies."},
    {"key": "median_hh_income", "short": "income", "label": "Median household income",
     "unit": "2024 dollars", "log": False,
     "note": "All occupied units in the PUMA, not just senior renters, so it is "
             "independent of the burden ratio rather than its denominator."},
    {"key": "median_householder_age", "short": "age", "label": "Median householder age",
     "unit": "years", "log": False,
     "note": "Across all households: how old the area is, not how old the "
             "senior renters in it are."},
    {"key": "share_hh_65plus_pct", "short": "senior_share",
     "label": "Households headed by someone 65+", "unit": "percent", "log": False,
     "note": "A companion to median age, and more directly interpretable."},
    {"key": "rent_income_ratio_pct", "short": "rent_income",
     "label": "Rent as a share of income", "unit": "percent of annual income",
     "log": False,
     "note": "Median gross rent over median household income \u2014 the measure "
             "the literature treats as the standard, since cost burden is "
             "defined as exactly this ratio at the household level."},
    {"key": "rep_vote_share_pct", "short": "politics",
     "label": "Republican vote share", "unit": "percent, 2024 two-party",
     "log": False,
     "note": "2024 county presidential results allocated to PUMAs by tract "
             "count. Alaska reports by house district, so its PUMAs have none."},
    {"key": "coast_distance_km", "short": "coast",
     "label": "Distance to the coast", "unit": "kilometres", "log": False,
     "note": "From each PUMA's interior point to the nearest TIGER coastline, "
             "measured in an equal-area projection."},
    {"key": "rental_vacancy_pct", "short": "vacancy",
     "label": "Rental vacancy rate", "unit": "percent of rental stock",
     "log": False,
     "note": "Units for rent as a share of the whole rental stock: how tight "
             "the local rental market is."},
    {"key": "senior_alone_pct", "short": "living_alone",
     "label": "Seniors living alone", "unit": "percent of 65+ households",
     "log": False,
     "note": "One-person households among those headed by someone 65+ \u2014 "
             "one income carrying a whole rent, rather than two."},
    {"key": "low_income_pct", "short": "low_income",
     "label": "Households under $35,000", "unit": "percent", "log": False,
     "note": "The left tail of the income distribution rather than its median: "
             "burden is about how many households sit low, not where the "
             "middle sits."},
    {"key": "income_p80_p20", "short": "inequality",
     "label": "Income inequality (80/20)", "unit": "ratio", "log": False,
     "note": "The 80th percentile of household income over the 20th. High "
             "inequality means low-income households facing rents set by "
             "high-income demand."},
    {"key": "senior_income_ratio", "short": "senior_income",
     "label": "Senior income vs the area", "unit": "ratio", "log": False,
     "note": "Median income of households headed by 65+, over median income of "
             "all households: whether seniors here keep pace with their "
             "neighbours. Owners are included, so it is not the burden "
             "denominator."},
    {"key": "new_housing_pct", "short": "new_housing",
     "label": "Housing built since 2010", "unit": "percent of units",
     "log": False,
     "note": "How much the local stock has actually grown \u2014 a revealed "
             "stand-in for supply elasticity, which exists only at metro level."},
    {"key": "snap_pct", "short": "snap",
     "label": "Households receiving SNAP", "unit": "percent", "log": False,
     "note": "Safety-net reliance. Stands in for subsidised-housing counts, "
             "which HUD does not serve without an API key."},
    {"key": "ss_income_share_pct", "short": "ss_share",
     "label": "Senior income from Social Security", "unit": "percent of income",
     "log": False,
     "note": "Total Social Security income over total personal income among "
             "people 65+. A composition, not a level: it measures how fixed "
             "senior income is here, not how large."},
    {"key": "ss_dependent_pct", "short": "ss_dependent",
     "label": "Seniors mainly on Social Security", "unit": "percent of 65+",
     "log": False,
     "note": "People 65+ drawing at least 90% of their personal income from "
             "Social Security \u2014 the JCHS mechanism for why senior renters "
             "are squeezed when local rents rise."},
    {"key": "recent_mover_pct", "short": "recent_movers",
     "label": "Renters who moved in recently", "unit": "percent of renters",
     "log": False,
     "note": "Moved within four years. Long-tenured renters pay below-market "
             "rents, which may be why the vacancy rate showed nothing."},
]
FACTOR_BY_SHORT = {f["short"]: f for f in FACTORS}


def load() -> pd.DataFrame:
    """Burden estimates joined to area covariates, one row per PUMA."""
    burden = pd.read_csv(national.PUMA_CSV, dtype={"state_fips": str, "PUMA": str})
    cov = pd.read_csv(
        OUT_DIR / "puma_covariates.csv", dtype={"state_fips": str, "PUMA": str})
    df = burden.merge(cov, on=["state_fips", "PUMA"], how="outer",
                      validate="1:1", indicator=True)
    if (df._merge != "both").any():
        missing = df.loc[df._merge != "both", ["state_fips", "PUMA", "_merge"]]
        raise ValueError(f"Burden table and covariates disagree:\n{missing}")
    df = df.drop(columns="_merge")

    # Covariates from outside PUMS. A PUMA may legitimately lack a vote share
    # (Alaska reports no county results), so a left join, not a strict one --
    # but every PUMA must still have a row.
    # Social Security measures come from the person file, which may not have
    # been built; the factor is then simply missing, not fatal.
    pp = OUT_DIR / "puma_person.csv"
    if pp.exists():
        df = df.merge(pd.read_csv(pp, dtype={"state_fips": str, "PUMA": str}),
                      on=["state_fips", "PUMA"], how="left", validate="1:1")
    else:
        log.warning("%s not found; run the person stage for the Social "
                    "Security factors", pp.name)
        for col in ("ss_income_share_pct", "ss_dependent_pct"):
            df[col] = np.nan

    ext_path = OUT_DIR / "puma_external.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path, dtype={"state_fips": str, "PUMA": str})
        df = df.merge(ext, on=["state_fips", "PUMA"], how="left", validate="1:1")
    else:
        log.warning("%s not found; run the external stage for the vote-share "
                    "and coast-distance factors", ext_path.name)
        for col in ("coast_distance_km", "rep_vote_share_pct"):
            df[col] = np.nan
    return df


def values(df: pd.DataFrame, factor: dict) -> np.ndarray:
    """A factor's values on the scale it is analysed and mapped on."""
    v = df[factor["key"]].to_numpy(float)
    if factor["log"]:
        present = np.isfinite(v)
        if (v[present] <= 0).any():
            raise ValueError(f"{factor['key']} has non-positive values; cannot log")
        out = np.full_like(v, np.nan)
        out[present] = np.log10(v[present])
        return out
    return v


def terciles(v: np.ndarray) -> np.ndarray:
    """Tercile index 0/1/2 by rank, so each bin holds a third of the PUMAs.

    Ranking rather than cutting on value keeps the bins equal even for a
    distribution as skewed as density, and makes the bivariate grid's nine
    cells comparably populated.
    """
    out = np.full(len(v), -1, dtype=int)   # -1 marks a PUMA with no value
    ok = np.isfinite(v)
    if not ok.any():
        return out
    order = sps.rankdata(v[ok], method="average")
    edges = np.quantile(order, [1 / N_TERCILES, 2 / N_TERCILES])
    out[ok] = np.searchsorted(edges, order, side="right")
    return out


def _fisher_ci(r: float, n: int, se_scale: float = 1.0) -> tuple[float, float]:
    """90% interval for a correlation via the Fisher z transform."""
    if n < 5 or not np.isfinite(r) or abs(r) >= 1:
        return float("nan"), float("nan")
    se = se_scale / np.sqrt(n - 3)
    lo, hi = np.arctanh(r) - U.Z90 * se, np.arctanh(r) + U.Z90 * se
    return float(np.tanh(lo)), float(np.tanh(hi))


def reliability(y: np.ndarray, moe: np.ndarray) -> float:
    """Share of the observed variance in y that is real rather than sampling noise.

    Delegates to reliability.components so there is one implementation. That
    function returns the raw ratio; this wrapper additionally returns NaN when
    it is not positive, which would mean the observed spread is no wider than
    sampling error alone predicts.

    Full derivation and assumptions: docs/reliability.md.
    """
    from .reliability import components
    rel = components(y, moe)["reliability"]
    if not np.isfinite(rel) or rel <= 0:
        log.warning("Reliability of the burden rate is <= 0 (%.3f); "
                    "sampling error accounts for its entire spread", rel)
        return float("nan")
    return rel


def _true_variance_share(r: float, rel: float, label: str) -> float:
    """r^2 rescaled to the true between-area variance.

    Not clipped: a value above 100% is not a real share, it is a sign that the
    reliability or the independence assumptions behind it have failed, and
    hiding it would remove the warning.
    """
    if not np.isfinite(rel) or rel <= 0:
        return np.nan
    share = r ** 2 / rel * 100
    if share > 100:
        log.warning("%s: true variance explained is %.1f%%, above 100%%. The "
                    "reliability correction has broken down; see "
                    "docs/reliability.md", label, share)
    return round(share, 2)


def factor_stats(df: pd.DataFrame, factor: dict, y_col: str = "burden_rate_pct",
                 moe_col: str = "burden_moe") -> dict:
    """Pearson, Spearman, and attenuation-corrected r for one factor."""
    keep = df[[factor["key"], y_col, moe_col]].notna().all(axis=1)
    d = df.loc[keep]
    x, y, moe = values(d, factor), d[y_col].to_numpy(float), d[moe_col].to_numpy(float)
    n = len(d)

    r, p = sps.pearsonr(x, y)
    rho, rho_p = sps.spearmanr(x, y)
    r_lo, r_hi = _fisher_ci(r, n)
    # Spearman's z has a slightly wider standard error than Pearson's.
    rho_lo, rho_hi = _fisher_ci(float(rho), n, se_scale=1.03)

    rel = reliability(y, moe)
    corrected = float(np.clip(r / np.sqrt(rel), -1, 1)) if np.isfinite(rel) else float("nan")

    return {
        "factor": factor["short"], "label": factor["label"],
        "scale": "log10" if factor["log"] else "linear", "n_pumas": n,
        "pearson_r": round(float(r), 4),
        "pearson_ci_lo": round(r_lo, 4), "pearson_ci_hi": round(r_hi, 4),
        "pearson_p": float(f"{p:.3g}"),
        "spearman_rho": round(float(rho), 4),
        "spearman_ci_lo": round(rho_lo, 4), "spearman_ci_hi": round(rho_hi, 4),
        "spearman_p": float(f"{rho_p:.3g}"),
        "burden_reliability": round(rel, 4) if np.isfinite(rel) else np.nan,
        "pearson_r_disattenuated": round(corrected, 4) if np.isfinite(corrected) else np.nan,
        # A share of the OBSERVED variance. The direct estimates are noisy,
        # so this is not a share of the true between-area variance; dividing
        # by the reliability gives that, and inherits its assumptions.
        "observed_variance_explained_pct": round(float(r) ** 2 * 100, 2),
        "true_variance_explained_pct": _true_variance_share(float(r), rel,
                                                             factor["label"]),
    }


def build() -> pd.DataFrame:
    """Correlation table for every factor. Writes the CSV and logs a summary."""
    df = load()
    rows = [factor_stats(df, f) for f in FACTORS]
    out = pd.DataFrame(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(CORRELATION_CSV, index=False)

    rel = out.burden_reliability.dropna()
    log.info("=" * 78)
    log.info("BURDEN vs AREA CHARACTERISTICS, %d PUMAs", rows[0]["n_pumas"])
    log.info("=" * 78)
    if not rel.empty:
        log.info("Reliability of the PUMA burden rate: %.3f -- %.0f%% of the spread "
                 "between PUMAs is real, the rest is sampling noise",
                 rel.iloc[0], rel.iloc[0] * 100)
    for r in rows:
        log.info("  %-34s r = %+.3f (90%% CI %+.3f to %+.3f), rho = %+.3f, "
                 "r corrected for noise = %+.3f",
                 r["label"], r["pearson_r"], r["pearson_ci_lo"], r["pearson_ci_hi"],
                 r["spearman_rho"], r["pearson_r_disattenuated"])
    log.info("Wrote %s", CORRELATION_CSV.name)
    return out
