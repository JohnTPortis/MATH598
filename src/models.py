"""Area-level models for the senior renter burden rate, and their comparison.

Approved by the advisor after the covariate exploration. Everything here is
**associational**: these models describe how burden co-varies with area
characteristics, and none of it supports a causal reading.

The estimator is the Fay-Herriot area-level model, which is the natural choice
because the sampling variance of every direct estimate is already known from
the replicate weights:

    y_a = x_a' beta + u_a + e_a,   u_a ~ N(0, sigma_u^2),   e_a ~ N(0, psi_a)

y_a is the direct burden rate, psi_a its known sampling variance, u_a the
area's departure from what the covariates predict. The predictor shrinks each
direct estimate toward the regression line by gamma_a = sigma_u^2 /
(sigma_u^2 + psi_a): a noisy area is pulled further.

**Validating this honestly is the hard part.** Holding out an area does not
work -- without y_a the shrinkage has nothing to shrink, so the comparison
collapses to the regression alone. Instead the sample inside each PUMA is
split into two disjoint halves by hashing the household id. Models are fitted
on half A and scored against half B. Because the two halves' errors are
independent,

    E[(theta_hat - y_B)^2] = E[(theta_hat - theta)^2] + psi_B

so subtracting the known mean psi_B turns a score against a noisy target into
an estimate of error against the truth. The direct estimator falls out of the
same formula with no special case.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd
from scipy import optimize, stats as sps

from . import config, correlate, national, uncertainty as U

log = logging.getLogger("models")

OUT_DIR = national.OUT_DIR
HALF_CSV = OUT_DIR / "puma_half_samples.csv"
CENTROID_CSV = OUT_DIR / "puma_centroids.csv"
COMPARISON_CSV = OUT_DIR / "model_comparison.csv"
COEF_CSV = OUT_DIR / "model_coefficients.csv"

# Covariates, one per group of correlated factors found in the exploration.
# The advisor asked specifically for the Social Security association after
# income and density are accounted for, so those three are the core.
CORE_COVARIATES = ["density", "income", "ss_share", "living_alone"]
VIF_LIMIT = 5.0

# What "similar PUMAs" means, for the similarity-group models. Broader than
# the four model covariates on purpose: the outline describes grouping on rent
# level, income and urbanicity, so the groups should mean "places alike" rather
# than a coarse restatement of the model's own terms.
SIMILARITY_BASIS = ["density", "income", "rent_income", "low_income",
                    "ss_share", "living_alone"]
DEFAULT_N_GROUPS = 12
GROUP_GRID = (4, 6, 8, 12, 16, 24, 32, 51, 64)

N_NEIGHBOURS = 8          # for the spatial weights used by Moran's I
N_PERMUTATIONS = 999
RNG_SEED = 20261012


# --------------------------------------------------------------------------
# Two independent estimates per PUMA
# --------------------------------------------------------------------------
def _half_of(serial: pd.Series) -> np.ndarray:
    """Stable 0/1 split of households, from a hash of the household id.

    Hashing rather than alternating rows: the file is sorted geographically and
    the ACS draws a systematic sample, so adjacent records are not exchangeable
    and an odd/even split could leave the halves correlated.
    """
    return np.array([int(hashlib.md5(str(s).encode()).hexdigest(), 16) & 1
                     for s in serial], dtype=np.int8)


def half_sample_estimates(force: bool = False) -> pd.DataFrame:
    """Burden rate and its sampling variance per PUMA, computed twice over
    disjoint halves of the households."""
    if HALF_CSV.exists() and not force:
        log.info("Half-sample estimates already built (%s)", HALF_CSV.name)
        return pd.read_csv(HALF_CSV, dtype={"state_fips": str, "PUMA": str})

    target, _ = national.load_target(national.NATIONAL_ZIP, log)
    half = _half_of(target["SERIALNO"])
    log.info("Split %s senior renter households into halves of %s and %s",
             f"{len(target):,}", f"{(half == 0).sum():,}", f"{(half == 1).sum():,}")

    out = None
    for h in (0, 1):
        g = target.loc[half == h]
        meas = g["GRPIP"].notna().to_numpy()
        bur = meas & g["GRPIP"].ge(config.BURDEN_THRESHOLD).to_numpy()
        index, T = U.group_totals(g, ["ST", "PUMA"],
                                  {"meas": meas, "bur": bur})
        r = U.rate(T["bur"], T["meas"])
        se = U._sdr_se(r)
        frame = pd.DataFrame({
            "state_fips": [i[0] for i in index], "PUMA": [i[1] for i in index],
            f"y{h}": r[:, 0], f"psi{h}": se ** 2,
        })
        counts = (g.groupby(["ST", "PUMA"]).size()
                  .rename(f"n{h}").reset_index()
                  .rename(columns={"ST": "state_fips"}))
        frame = frame.merge(counts, on=["state_fips", "PUMA"], validate="1:1")
        out = frame if out is None else out.merge(
            frame, on=["state_fips", "PUMA"], how="outer", validate="1:1")

    # An area needs a usable estimate in both halves to be scored.
    before = len(out)
    out = out[np.isfinite(out.y0) & np.isfinite(out.y1)
              & (out.psi0 > 0) & (out.psi1 > 0)].copy()
    log.info("Half-sample estimates for %d PUMAs (%d dropped for an unusable "
             "half)", len(out), before - len(out))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(HALF_CSV, index=False)
    return out


def puma_centroids(force: bool = False) -> pd.DataFrame:
    """Each PUMA's interior point in longitude and latitude.

    Geographic coordinates, not a projection: the neighbour search runs on the
    sphere so Alaska and Hawaii need no special handling.
    """
    if CENTROID_CSV.exists() and not force:
        return pd.read_csv(CENTROID_CSV, dtype={"state_fips": str, "PUMA": str})

    from .download import download_file
    from .geography import _read_zipped_shapefile
    from .national_map import PUMA_DIR, PUMA_URL

    states = pd.read_csv(national.STATE_CSV, dtype={"state_fips": str})
    rows = []
    for fips in sorted(states.state_fips):
        gdf = _read_zipped_shapefile(download_file(
            PUMA_URL.format(fips),
            PUMA_DIR / f"tl_{config.SHAPEFILE_YEAR}_{fips}_puma20.zip")).to_crs("EPSG:4326")
        pts = gdf.geometry.representative_point()
        rows.append(pd.DataFrame({
            "state_fips": gdf.STATEFP20.astype(str).str.zfill(2).values,
            "PUMA": gdf.PUMACE20.astype(str).str.zfill(5).values,
            "lon": pts.x.values, "lat": pts.y.values,
        }))
    out = pd.concat(rows, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(CENTROID_CSV, index=False)
    log.info("Centroids for %d PUMAs", len(out))
    return out


# --------------------------------------------------------------------------
# Fay-Herriot
# --------------------------------------------------------------------------
def fit_fh(y: np.ndarray, X: np.ndarray, psi: np.ndarray) -> dict:
    """Fit y = X beta + u + e with Var(u) = sigma_u^2 and Var(e) = psi known.

    sigma_u^2 is estimated by REML, which corrects the downward bias that
    maximum likelihood has when beta is estimated alongside it. The search runs
    on log sigma_u^2 so the variance cannot go negative.
    """
    n, p = X.shape

    def neg2_reml(log_s2: float) -> float:
        s2 = np.exp(log_s2)
        V = s2 + psi
        Vi = 1.0 / V
        XtVi = X.T * Vi
        A = XtVi @ X
        beta = np.linalg.solve(A, XtVi @ y)
        r = y - X @ beta
        return float(np.sum(np.log(V)) + np.linalg.slogdet(A)[1] + r @ (Vi * r))

    # Bounds span from "no area effect at all" to "area effect dwarfs sampling".
    res = optimize.minimize_scalar(neg2_reml, bounds=(-12.0, np.log(np.var(y) * 10)),
                                   method="bounded")
    s2 = float(np.exp(res.x))

    V = s2 + psi
    Vi = 1.0 / V
    XtVi = X.T * Vi
    A = XtVi @ X
    Ainv = np.linalg.inv(A)
    beta = Ainv @ (XtVi @ y)
    resid = y - X @ beta

    # Asymptotic REML variance of sigma_u^2, needed for the g3 term below.
    var_s2 = 2.0 / np.sum(Vi ** 2)

    gamma = s2 / V
    synthetic = X @ beta
    eblup = gamma * y + (1.0 - gamma) * synthetic

    # Prasad-Rao mean squared error of the EBLUP: sampling error that survives
    # shrinkage, uncertainty in beta, and uncertainty in sigma_u^2.
    g1 = gamma * psi
    g2 = (1.0 - gamma) ** 2 * np.einsum("ij,jk,ik->i", X, Ainv, X)
    g3 = (psi ** 2) / (V ** 3) * var_s2
    mse = g1 + g2 + 2.0 * g3

    return {
        "sigma2_u": s2, "beta": beta, "beta_se": np.sqrt(np.diag(Ainv)),
        "gamma": gamma, "synthetic": synthetic, "eblup": eblup,
        "mse": mse, "resid": resid, "V": V, "converged": bool(res.success),
        "neg2_reml": float(res.fun), "n": n, "p": p,
    }


def vif(X: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Variance inflation factor per covariate, excluding the intercept."""
    rows = []
    for j in range(1, X.shape[1]):
        others = np.delete(X, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, X[:, j], rcond=None)
        resid = X[:, j] - others @ beta
        r2 = 1.0 - resid.var() / X[:, j].var()
        rows.append({"covariate": names[j], "vif": 1.0 / (1.0 - r2)})
    return pd.DataFrame(rows)


def design(df: pd.DataFrame, shorts: list[str],
           standardise: bool = True) -> tuple[np.ndarray, list[str]]:
    """Intercept plus one column per covariate, on its analysis scale.

    Standardising makes the coefficients comparable with one another: each is
    the change in burden, in percentage points, per one standard deviation of
    its covariate.
    """
    cols, names = [np.ones(len(df))], ["intercept"]
    for s in shorts:
        v = correlate.values(df, correlate.FACTOR_BY_SHORT[s])
        if standardise:
            v = (v - np.nanmean(v)) / np.nanstd(v)
        cols.append(v)
        names.append(s)
    return np.column_stack(cols), names


def similarity_groups(df: pd.DataFrame, k: int,
                      basis: list[str] | None = None) -> np.ndarray:
    """Cluster PUMAs into k groups of similar places, by k-means.

    Clustering uses only covariates, never the burden rate, so grouping leaks
    nothing about the outcome being predicted. Columns are standardised first
    so no single covariate dominates the distance purely through its units.
    """
    from scipy.cluster.vq import kmeans2
    basis = basis or SIMILARITY_BASIS
    Z = np.column_stack([correlate.values(df, correlate.FACTOR_BY_SHORT[s])
                         for s in basis])
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    _, labels = kmeans2(Z, k, minit="++", seed=RNG_SEED, missing="warn")
    return labels


def _group_dummies(labels) -> np.ndarray:
    """Indicator columns for a grouping, first level dropped."""
    d = pd.get_dummies(pd.Series(np.asarray(labels)).astype(str),
                       drop_first=True, dtype=float)
    return d.to_numpy()


def _state_dummies(state_fips: pd.Series) -> np.ndarray:
    """Indicator columns for states, first level dropped for identifiability."""
    return _group_dummies(np.asarray(state_fips))


def candidate_models(y: np.ndarray, psi: np.ndarray, df: pd.DataFrame,
                     shorts: list[str],
                     n_groups: int = DEFAULT_N_GROUPS) -> dict[str, dict]:
    """The models being compared, each giving a prediction and its own MSE.

    Covariates and pooling are separated deliberately, so the comparison can
    show whether they are complementary rather than alternatives.
    """
    X, names = design(df, shorts)
    X1 = np.ones((len(y), 1))
    out: dict[str, dict] = {}

    # The direct estimate: no model at all, and its error is simply psi.
    out["Direct estimate"] = {"pred": y.copy(), "mse": psi.copy(), "fit": None}

    # Covariates with complete pooling (gamma = 0): the synthetic predictor.
    # Its error carries the area effect in full, because nothing shrinks
    # toward the area's own data.
    f_cov = fit_fh(y, X, psi)
    Ainv = np.linalg.inv((X.T * (1.0 / f_cov["V"])) @ X)
    out["Covariates only"] = {
        "pred": f_cov["synthetic"],
        "mse": np.einsum("ij,jk,ik->i", X, Ainv, X) + f_cov["sigma2_u"],
        "fit": f_cov, "names": names,
    }

    # Pooling with no covariates: shrink every area toward one overall mean.
    f_pool = fit_fh(y, X1, psi)
    out["Pooling only"] = {"pred": f_pool["eblup"], "mse": f_pool["mse"],
                           "fit": f_pool, "names": ["intercept"]}

    # Both.
    out["Covariates + pooling"] = {"pred": f_cov["eblup"], "mse": f_cov["mse"],
                                   "fit": f_cov, "names": names}

    # Both, plus state effects: borrowing within a state as well as overall.
    S = _state_dummies(df.state_fips)
    f_state = fit_fh(y, np.column_stack([X, S]), psi)
    out["Covariates + pooling + state"] = {
        "pred": f_state["eblup"], "mse": f_state["mse"], "fit": f_state,
        "names": names + ["state effects"],
    }

    # Grouping by similarity rather than by location.
    G = _group_dummies(similarity_groups(df, n_groups))

    # Similarity instead of covariates: does "which kind of place is this"
    # carry the signal on its own, without the covariates entering linearly?
    f_simonly = fit_fh(y, np.column_stack([X1, G]), psi)
    out["Similarity pooling only"] = {
        "pred": f_simonly["eblup"], "mse": f_simonly["mse"], "fit": f_simonly,
        "names": ["intercept", "similarity groups"],
    }

    # Similarity alongside the covariates: the outline's M3.
    f_sim = fit_fh(y, np.column_stack([X, G]), psi)
    out["Covariates + pooling + similarity"] = {
        "pred": f_sim["eblup"], "mse": f_sim["mse"], "fit": f_sim,
        "names": names + ["similarity groups"],
    }

    # Both groupings at once: where you are, and what kind of place it is.
    f_both = fit_fh(y, np.column_stack([X, S, G]), psi)
    out["Covariates + pooling + state + similarity"] = {
        "pred": f_both["eblup"], "mse": f_both["mse"], "fit": f_both,
        "names": names + ["state effects", "similarity groups"],
    }
    return out


def calibrate_psi(yA: np.ndarray, pA: np.ndarray, yB: np.ndarray,
                  pB: np.ndarray) -> float:
    """Scale factor putting the half-sample variances on the right footing.

    The replicate weights are built for the full sample. Applied to a random
    half they do not capture the variance added by the split, so psi computed
    on a half understates that half's true variance. The two halves give a
    direct check, because for independent halves of the same area

        E[(yA - yB)^2] = psi_A + psi_B

    exactly. The ratio of the observed left side to the stated right side is
    the factor by which psi is understated, and both halves are scaled by it.
    """
    k = float(np.mean((yA - yB) ** 2) / np.mean(pA + pB))
    log.info("Half-sample variance calibration: observed (yA-yB)^2 is %.2fx the "
             "stated psi_A + psi_B, so both are scaled by that", k)
    return k


def shrinkage_diagnostic(yA: np.ndarray, pA: np.ndarray, yB: np.ndarray,
                         pB: np.ndarray, synthetic: np.ndarray,
                         reml_s2: float) -> pd.DataFrame:
    """Held-out error as the shrinkage weight is varied.

    The EBLUP's weight on an area's own data is gamma = sigma_u^2 / (sigma_u^2
    + psi), so sigma_u^2 sets how hard each area is pulled toward the model.
    Sweeping it against held-out error shows whether REML's estimate is the
    weight that actually predicts best. It need not be: REML assumes the
    model, and attributes to sigma_u^2 anything psi fails to account for.
    """
    grid = np.unique(np.concatenate([np.linspace(0, 60, 25), [reml_s2]]))
    rows = []
    for s2 in grid:
        g = s2 / (s2 + pA)
        pred = g * yA + (1.0 - g) * synthetic
        rows.append({"sigma2_u": s2, "mean_gamma": float(g.mean()),
                     "mse_vs_truth": float(np.mean((pred - yB) ** 2) - np.mean(pB)),
                     "is_reml": bool(np.isclose(s2, reml_s2))})
    return pd.DataFrame(rows)


def tune_groups(h: pd.DataFrame, shorts: list[str], yA: np.ndarray,
                pA: np.ndarray, yB: np.ndarray, pB: np.ndarray,
                grid: tuple[int, ...] = GROUP_GRID) -> pd.DataFrame:
    """Held-out error as the number of similarity groups is varied.

    Choosing the group count by held-out error is mildly optimistic -- the
    winning count was picked knowing the answer -- so the whole curve is
    reported rather than only its minimum, and it should be read as an upper
    bound on what this family can do.
    """
    X, _ = design(h, shorts)
    X1 = np.ones((len(yA), 1))
    rows = []
    for k in grid:
        G = _group_dummies(similarity_groups(h, k))
        for label, M in [("similarity only", np.column_stack([X1, G])),
                         ("covariates + similarity", np.column_stack([X, G]))]:
            f = fit_fh(yA, M, pA)
            s = score(f["eblup"], f["mse"], yB, pB)
            rows.append({"n_groups": k, "model": label,
                         "rmse_vs_truth": s["rmse_vs_truth"],
                         "mse_vs_truth": s["mse_vs_truth"],
                         "coverage_90_pct": s["coverage_90_pct"]})
    return pd.DataFrame(rows)


def score(pred: np.ndarray, model_mse: np.ndarray, y_test: np.ndarray,
          psi_test: np.ndarray) -> dict:
    """Error against the truth, from a score against a noisy held-out estimate.

    The held-out estimate carries its own sampling error, so the raw squared
    error overstates the model's error by exactly psi_test on average.
    Subtracting it leaves an estimate of error against the true rate.
    """
    raw = float(np.mean((pred - y_test) ** 2))
    corrected = raw - float(np.mean(psi_test))
    half = U.Z90 * np.sqrt(np.maximum(model_mse, 0) + psi_test)
    return {
        "mse_vs_noisy": raw,
        "mse_vs_truth": corrected,
        "rmse_vs_truth": float(np.sqrt(max(corrected, 0.0))),
        "coverage_90_pct": float(np.mean(np.abs(pred - y_test) <= half) * 100),
        "mean_interval_width": float(np.mean(2 * half)),
    }


# --------------------------------------------------------------------------
# Spatial structure in the residuals
# --------------------------------------------------------------------------
def _neighbour_weights(lon: np.ndarray, lat: np.ndarray,
                       k: int = N_NEIGHBOURS) -> tuple[np.ndarray, np.ndarray]:
    """Row-standardised k-nearest-neighbour weights on the sphere.

    Points are mapped to the unit sphere first, so chordal distance ranks
    neighbours identically to great-circle distance and Alaska and Hawaii need
    no special treatment.
    """
    from scipy.spatial import cKDTree
    rlon, rlat = np.radians(lon), np.radians(lat)
    xyz = np.column_stack([np.cos(rlat) * np.cos(rlon),
                           np.cos(rlat) * np.sin(rlon),
                           np.sin(rlat)])
    tree = cKDTree(xyz)
    dist, idx = tree.query(xyz, k=k + 1)
    # Column 0 is meant to be the point itself, at distance zero. Two areas
    # sharing a centroid would break that and silently drop a real neighbour
    # while keeping the duplicate, so check rather than assume.
    if not np.allclose(dist[:, 0], 0.0):
        bad = int((~np.isclose(dist[:, 0], 0.0)).sum())
        raise ValueError(f"{bad} point(s) are not their own nearest neighbour; "
                         "duplicate coordinates would corrupt the weights")
    return idx[:, 1:], np.full((len(lon), k), 1.0 / k)


def moran_i(values: np.ndarray, lon: np.ndarray, lat: np.ndarray,
            k: int = N_NEIGHBOURS, n_perm: int = N_PERMUTATIONS) -> dict:
    """Moran's I with a permutation p-value.

    Positive I means nearby areas have similar residuals -- structure the
    covariates have not captured and a spatial term could.
    """
    idx, w = _neighbour_weights(lon, lat, k)
    z = values - values.mean()
    denom = float(np.sum(z ** 2))

    def stat(zz: np.ndarray) -> float:
        lag = np.sum(w * zz[idx], axis=1)
        return float(len(zz) / np.sum(w) * np.sum(zz * lag) / denom)

    observed = stat(z)
    rng = np.random.default_rng(RNG_SEED)
    null = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
    # One-sided: the question is whether residuals cluster, not whether they
    # alternate.
    p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return {"morans_i": observed, "expected_i": -1.0 / (len(z) - 1),
            "p_value": float(p), "n_permutations": n_perm, "k_neighbours": k}


# --------------------------------------------------------------------------
# The advisor's question: what happens to Social Security once adjusted
# --------------------------------------------------------------------------
def ss_adjustment(df: pd.DataFrame, y: np.ndarray, psi: np.ndarray) -> pd.DataFrame:
    """The Social Security coefficient as income and density are added.

    Covariates are standardised, so each coefficient is the change in burden
    in percentage points per one standard deviation. The question is whether
    the negative association survives adjustment or was the urban-rural
    gradient all along -- an associational question, not a causal one.
    """
    steps = [("Social Security alone", ["ss_share"]),
             ("+ area income", ["ss_share", "income"]),
             ("+ population density", ["ss_share", "income", "density"]),
             ("+ seniors living alone", CORE_COVARIATES)]
    rows = []
    for label, shorts in steps:
        X, names = design(df, shorts)
        f = fit_fh(y, X, psi)
        j = names.index("ss_share")
        b, se = f["beta"][j], f["beta_se"][j]
        rows.append({
            "model": label, "covariates": ", ".join(shorts),
            "ss_coefficient": b, "ss_se": se,
            "ss_ci_lo": b - U.Z90 * se, "ss_ci_hi": b + U.Z90 * se,
            "sigma2_u": f["sigma2_u"],
        })
    return pd.DataFrame(rows)


def build() -> dict:
    """Fit, validate and diagnose the candidate models. Writes the tables."""
    df = correlate.load()
    shorts = CORE_COVARIATES

    y = df.burden_rate_pct.to_numpy(float)
    psi = (df.burden_moe.to_numpy(float) / U.Z90) ** 2

    # 1. Are the chosen covariates distinct enough to enter together?
    X, names = design(df, shorts)
    v = vif(X, names)
    log.info("=" * 78)
    log.info("COVARIATE SET: %s", ", ".join(shorts))
    log.info("=" * 78)
    for r in v.itertuples():
        log.info("  VIF %-14s %5.2f%s", r.covariate, r.vif,
                 "   ABOVE LIMIT" if r.vif > VIF_LIMIT else "")
    if (v.vif > VIF_LIMIT).any():
        raise ValueError(f"Covariates too collinear to enter together:\n{v}")

    # 2. The advisor's question.
    ss = ss_adjustment(df, y, psi)
    log.info("Social Security coefficient as adjustments are added "
             "(points of burden per SD):")
    for r in ss.itertuples():
        log.info("  %-24s %+6.3f  (90%% %+.3f to %+.3f)",
                 r.model, r.ss_coefficient, r.ss_ci_lo, r.ss_ci_hi)

    # 3. Full-sample fit, for the reported coefficients.
    full = candidate_models(y, psi, df, shorts)
    f = full["Covariates + pooling"]["fit"]
    coef = pd.DataFrame({
        "covariate": full["Covariates + pooling"]["names"],
        "coefficient": f["beta"], "se": f["beta_se"],
        "ci_lo": f["beta"] - U.Z90 * f["beta_se"],
        "ci_hi": f["beta"] + U.Z90 * f["beta_se"],
    })
    log.info("Fitted model (points of burden per SD of each covariate):")
    for r in coef.itertuples():
        log.info("  %-14s %+7.3f  (90%% %+.3f to %+.3f)",
                 r.covariate, r.coefficient, r.ci_lo, r.ci_hi)
    log.info("  sigma_u = %.2f points, mean shrinkage toward the model = %.0f%%",
             np.sqrt(f["sigma2_u"]), (1 - f["gamma"].mean()) * 100)

    # 4. Spatial structure in what the covariates leave behind.
    cent = puma_centroids()
    j = df.merge(cent, on=["state_fips", "PUMA"], how="left", validate="1:1")
    if j[["lon", "lat"]].isna().any().any():
        raise ValueError("Some PUMAs have no centroid; cannot test for spatial structure")
    spatial = {
        "direct estimate": moran_i(y, j.lon.to_numpy(), j.lat.to_numpy()),
        "covariate residual": moran_i(f["resid"], j.lon.to_numpy(), j.lat.to_numpy()),
    }
    log.info("Spatial clustering (Moran's I, %d nearest neighbours):", N_NEIGHBOURS)
    for k, m in spatial.items():
        log.info("  %-20s I = %+.3f (expected %+.4f), p = %.3f",
                 k, m["morans_i"], m["expected_i"], m["p_value"])

    # 5. Held-out validation on disjoint half-samples.
    halves = half_sample_estimates()
    h = df.merge(halves, on=["state_fips", "PUMA"], how="inner", validate="1:1")
    log.info("Validation on %d PUMAs with a usable estimate in both halves", len(h))
    yA = np.array(h.y0, float); pA = np.array(h.psi0, float)
    yB = np.array(h.y1, float); pB = np.array(h.psi1, float)
    psi_scale = calibrate_psi(yA, pA, yB, pB)
    pA, pB = pA * psi_scale, pB * psi_scale

    rows = []
    for name, m in candidate_models(yA, pA, h, shorts).items():
        s = score(m["pred"], m["mse"], yB, pB)
        s["model"] = name
        rows.append(s)
    comp = pd.DataFrame(rows)[["model", "rmse_vs_truth", "mse_vs_truth",
                               "coverage_90_pct", "mean_interval_width"]]
    direct = comp.loc[comp.model == "Direct estimate", "mse_vs_truth"].iloc[0]
    comp["mse_vs_direct_pct"] = comp.mse_vs_truth / direct * 100

    log.info("Held-out comparison, fitted on half A and scored against half B:")
    log.info("  %-30s %8s %9s %9s", "model", "RMSE", "vs direct", "coverage")
    for r in comp.itertuples():
        log.info("  %-30s %8.2f %8.0f%% %8.0f%%", r.model, r.rmse_vs_truth,
                 r.mse_vs_direct_pct, r.coverage_90_pct)

    # 6. How many similarity groups, and do they help at all?
    tuned = tune_groups(h, shorts, yA, pA, yB, pB)
    log.info("Similarity groups, held-out RMSE by group count:")
    for label, grp in tuned.groupby("model"):
        best_k = grp.loc[grp.mse_vs_truth.idxmin()]
        log.info("  %-24s best at %2d groups: RMSE %.2f  (range %.2f to %.2f)",
                 label, int(best_k.n_groups), best_k.rmse_vs_truth,
                 grp.rmse_vs_truth.min(), grp.rmse_vs_truth.max())
    tuned.to_csv(OUT_DIR / "similarity_tuning.csv", index=False)

    # 7. Is REML's shrinkage the weight that actually predicts best?
    m = candidate_models(yA, pA, h, shorts)["Covariates + pooling"]
    shrink = shrinkage_diagnostic(yA, pA, yB, pB, m["fit"]["synthetic"],
                                  m["fit"]["sigma2_u"])
    best = shrink.loc[shrink.mse_vs_truth.idxmin()]
    reml = shrink.loc[shrink.is_reml].iloc[0]
    log.info("Shrinkage calibration:")
    log.info("  REML         sigma_u^2 %5.1f (gamma %.2f) -> held-out MSE %.2f",
             reml.sigma2_u, reml.mean_gamma, reml.mse_vs_truth)
    log.info("  held-out best sigma_u^2 %5.1f (gamma %.2f) -> held-out MSE %.2f",
             best.sigma2_u, best.mean_gamma, best.mse_vs_truth)
    # sigma_u^2 = 0 gives gamma = 0, so the area's own estimate is ignored
    # entirely and the prediction is purely synthetic. That is COMPLETE
    # pooling; labelling it "no pooling" had the direction backwards.
    log.info("  complete pooling sigma_u^2 0.0 (gamma 0.00, synthetic only) "
             "-> held-out MSE %.2f",
             shrink.loc[shrink.sigma2_u == 0, "mse_vs_truth"].iloc[0])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shrink.to_csv(OUT_DIR / "shrinkage_calibration.csv", index=False)
    comp.to_csv(COMPARISON_CSV, index=False)
    coef.to_csv(COEF_CSV, index=False)
    ss.to_csv(OUT_DIR / "ss_adjustment.csv", index=False)
    pd.DataFrame([{"series": k, **m} for k, m in spatial.items()]).to_csv(
        OUT_DIR / "spatial_diagnostics.csv", index=False)
    v.to_csv(OUT_DIR / "covariate_vif.csv", index=False)
    log.info("Wrote model_comparison.csv, model_coefficients.csv, "
             "ss_adjustment.csv, spatial_diagnostics.csv, covariate_vif.csv")
    return {"comparison": comp, "coefficients": coef, "ss": ss,
            "spatial": spatial, "vif": v, "fit": f, "shrinkage": shrink,
            "psi_calibration": psi_scale, "similarity_tuning": tuned}
