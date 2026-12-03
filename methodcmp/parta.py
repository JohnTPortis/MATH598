"""Part A: which validation score can be trusted?

The truth has to be known, so this is simulated. Three features of the real
problem are kept, because each one is what the question turns on:

1. **Finite populations and sampling without replacement.** This is not
   decoration. Dong & Li's correction exists because splitting *one realised
   sample* leaves `b_i = E(y_B - theta | S)` non-zero, so the two halves share
   the realised sampling error. A superpopulation simulation, where each
   household is an independent draw, destroys exactly that structure and puts
   you in their Remark 1 instead -- where our score is already the right
   estimator and theirs has nothing to correct. Getting this wrong would have
   made the whole comparison vacuous.

2. **Real per-area sample sizes**, from the national senior-renter extract, so
   the small-sample quartile is as thin as it really is.

3. **Real spatial structure**, from the true PUMA adjacency graph, with the
   between-area variance calibrated to the reliability-implied true variance.

**One simplification, and its cost.** The simulation is unweighted, with each
area's sample size replaced by an effective sample size
`n_eff = n / (1 + CV_w^2)` computed from the real WGTP distribution
(CV = 1.121, so n_eff is about n/2.25). This reproduces the *variance* of the
weighted Hajek estimator to first order but not its exact distribution, and it
means the simulation cannot speak to anything driven by the weights' skew
specifically. It buys exact nested-hypergeometric sampling, which is what makes
500 replicates affordable at 2460 areas. Labelled as ours, not theirs.

`psi` is computed as `p(1-p)/n` with no finite-population correction, which is
what the real pipeline's SDR variances effectively do; the simulation's
sampling fraction is 10%, so this overstates `psi` slightly, in the same
direction and for the same reason as in the real data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import SEED, scores

log = logging.getLogger("methodcmp.parta")

SAMPLING_FRACTION = 0.10
WEIGHT_CV = 1.121          # measured from outputs/tables/*.parquet WGTP
GAMMAS = (0.0, 0.25, 0.50, 0.75)


# --------------------------------------------------------------------------
# Generating process
# --------------------------------------------------------------------------
def make_truth(X: np.ndarray, Q, target_var: float, rng,
               covariate_share: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """True area rates, in percentage points, from the real covariates.

    Calibrated to the real data rather than invented. The total between-area
    variance is set to `target_var`, the reliability-implied true variance of
    39.63 from outputs/national/reliability.csv. Half of it is given to the
    real covariates, which is close to what the fitted models actually
    explain, and the residual half is split evenly between a spatially
    correlated component and an independent one -- the BYM structure, and
    roughly the real split, since Moran's I is 0.299 for the direct estimates
    and 0.158 for the covariate residuals.

    Returns the truth and the beta that generated it.
    """
    Qd = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)
    n = Qd.shape[0]
    Cov = np.linalg.inv(Qd + np.ones((n, n)) / n)
    Cov = Cov - Cov @ np.ones((n, 1)) @ np.ones((1, n)) @ Cov / Cov.sum()
    L = np.linalg.cholesky(Cov + 1e-10 * np.eye(n))

    spatial = L @ rng.standard_normal(n)
    spatial /= spatial.std()
    indep = rng.standard_normal(n)
    indep /= indep.std()
    resid_var = target_var * (1.0 - covariate_share)
    u = (np.sqrt(resid_var / 2.0) * spatial
         + np.sqrt(resid_var / 2.0) * indep)

    # Give the covariates their share of the variance, with a random but
    # fixed direction in covariate space.
    Xc = X[:, 1:] if np.allclose(X[:, 0], 1.0) else X
    b = rng.standard_normal(Xc.shape[1])
    signal = Xc @ b
    sd = signal.std()
    if sd <= 0:
        raise RuntimeError("Covariates carry no variation")
    signal = signal / sd * np.sqrt(target_var * covariate_share)

    theta = 55.0 + signal + u
    return np.clip(theta, 2.0, 98.0), b


def draw_sample(theta: np.ndarray, n_eff: np.ndarray, N: np.ndarray,
                rng, balanced: bool) -> dict:
    """One realised sample per area, then split into halves.

    Exact nested hypergeometrics: the area's population holds K successes out
    of N, the sample draws n of them without replacement, and the split draws
    nA of the sample's successes without replacement again. `balanced` splits
    the sample exactly in half, which is what the stratified rule achieves;
    otherwise the half size is binomial, which is what a free hash gives.
    """
    K = np.rint(N * theta / 100.0).astype(np.int64)
    k = rng.hypergeometric(K, N - K, n_eff)

    if balanced:
        nA = n_eff // 2
    else:
        nA = rng.binomial(n_eff, 0.5)
    nA = np.clip(nA, 1, n_eff - 1)
    nB = n_eff - nA

    kA = rng.hypergeometric(k, n_eff - k, nA)
    kB = k - kA

    yA = 100.0 * kA / nA
    yB = 100.0 * kB / nB
    # Matching the pipeline: no finite-population correction.
    psiA = yA * (100.0 - yA) / nA
    psiB = yB * (100.0 - yB) / nB
    # Guard against a degenerate half, exactly as half_sample_estimates does.
    psiA = np.maximum(psiA, 1e-6)
    psiB = np.maximum(psiB, 1e-6)
    return {"yA": yA, "yB": yB, "psiA": psiA, "psiB": psiB,
            "nA": nA, "nB": nB}


# --------------------------------------------------------------------------
# Fast frequentist models, spanning the shrinkage axis
# --------------------------------------------------------------------------
def _fit_fh_reml(y, X, psi):
    from scipy import optimize

    def neg2(ls2):
        s2 = np.exp(ls2)
        V = s2 + psi
        Vi = 1.0 / V
        XtVi = X.T * Vi
        A = XtVi @ X
        beta = np.linalg.solve(A, XtVi @ y)
        r = y - X @ beta
        return float(np.sum(np.log(V)) + np.linalg.slogdet(A)[1] + r @ (Vi * r))

    res = optimize.minimize_scalar(
        neg2, bounds=(-12.0, np.log(max(np.var(y) * 10, 1e-3))),
        method="bounded")
    s2 = float(np.exp(res.x))
    V = s2 + psi
    Vi = 1.0 / V
    XtVi = X.T * Vi
    beta = np.linalg.solve(XtVi @ X, XtVi @ y)
    return s2, beta


def predict_all(y_train, psi_train, X, gammas=GAMMAS) -> dict:
    """Each model's prediction for every area, fitted on the training half.

    The models deliberately span the shrinkage axis, because that is the axis
    the two scores are predicted to disagree on: `c_i` grows with gamma, and
    our score keeps a `-2(E c_1 - E c_2)` term that theirs removes.
    """
    out = {}
    out["direct"] = y_train.copy()
    s2, beta = _fit_fh_reml(y_train, X, psi_train)
    synth = X @ beta
    out["synthetic"] = synth
    g_reml = s2 / (s2 + psi_train)
    out["eblup_reml"] = g_reml * y_train + (1 - g_reml) * synth
    for g in gammas:
        out[f"gamma_{g:.2f}"] = g * y_train + (1 - g) * synth
    return out


# --------------------------------------------------------------------------
# One replicate
# --------------------------------------------------------------------------
def one_replicate(theta, n_eff, N, X, rng, balanced: bool) -> dict:
    s = draw_sample(theta, n_eff, N, rng, balanced)
    predA = predict_all(s["yB"], s["psiB"], X)   # fitted on B, predicts A
    predB = predict_all(s["yA"], s["psiA"], X)   # fitted on A, predicts B

    rows = {}
    for name in predA:
        mA, mB = predA[name], predB[name]
        # Oracle training MSE: the model is fitted on half the sample, so the
        # target is MSE_A in their notation, averaged over both directions.
        true_mse = 0.5 * (np.mean((mA - theta) ** 2)
                          + np.mean((mB - theta) ** 2))
        dl = scores.dongli_score_k2(s["yA"], s["yB"], mA, mB)
        psi_bar = 0.5 * (s["psiA"].mean() + s["psiB"].mean())
        rows[name] = {
            "true_mse": true_mse,
            "naive": float(dl["naive"].mean()),
            "ours": float(dl["naive"].mean() - psi_bar),
            "dongli": float(dl["adjusted"].mean()),
            "dongli_unb": float(dl["adjusted_unb"].mean()),
            "mean_v": float(dl["v"].mean()),
            "mean_2c": float(2 * dl["c"].mean()),
        }
    return rows


def run(areas: pd.DataFrame, Q, X: np.ndarray, *, n_reps: int = 500,
        target_var: float = 39.63, seed: int = SEED,
        balanced: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Repeat the whole sampling-and-scoring cycle and collect every score.

    Returns the per-replicate scores and the per-area sample sizes used, so
    the caller can break results down by sample-size quartile.
    """
    rng = np.random.default_rng(seed)
    n = len(areas)

    # Effective sample sizes, and a population that is 1/f times as large.
    n_eff = np.maximum(
        np.rint(areas["n"].to_numpy() / (1.0 + WEIGHT_CV ** 2)), 8
    ).astype(np.int64)
    N = np.rint(n_eff / SAMPLING_FRACTION).astype(np.int64)

    theta, _ = make_truth(X, Q, target_var, rng)

    log.info("Part A: %d areas, %d reps, balanced=%s, true var %.1f, "
             "n_eff median %d", n, n_reps, balanced, theta.var(),
             int(np.median(n_eff)))

    recs = []
    for r in range(n_reps):
        for name, vals in one_replicate(theta, n_eff, N, X, rng,
                                        balanced).items():
            recs.append({"rep": r, "model": name, **vals})
    return pd.DataFrame(recs), n_eff


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
SCORE_NAMES = ("naive", "ours", "dongli", "dongli_unb")


def score_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Bias of each score against the oracle training MSE, per model."""
    rows = []
    for model, g in df.groupby("model"):
        for s in SCORE_NAMES:
            d = g[s] - g["true_mse"]
            rows.append({
                "model": model, "score": s,
                "bias": d.mean(),
                "bias_se": d.std(ddof=1) / np.sqrt(len(d)),
                "rel_bias_pct": 100 * d.mean() / g["true_mse"].mean(),
                "true_mse": g["true_mse"].mean(),
            })
    return pd.DataFrame(rows)


def difference_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Bias of each score's model-to-model DIFFERENCE, which is the quantity
    Theorem 2 is actually about, and the one model selection depends on."""
    models = sorted(df.model.unique())
    wide = {s: df.pivot(index="rep", columns="model", values=s)
            for s in SCORE_NAMES}
    truth = df.pivot(index="rep", columns="model", values="true_mse")
    rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            td = truth[m1] - truth[m2]
            for s in SCORE_NAMES:
                sd = wide[s][m1] - wide[s][m2]
                err = sd - td
                rows.append({
                    "m1": m1, "m2": m2, "score": s,
                    "true_diff": td.mean(),
                    "bias": err.mean(),
                    "bias_se": err.std(ddof=1) / np.sqrt(len(err)),
                    # Does the score pick the model that is truly better?
                    "pick_correct_pct": 100 * float(
                        np.mean(np.sign(sd) == np.sign(td))),
                })
    return pd.DataFrame(rows)
