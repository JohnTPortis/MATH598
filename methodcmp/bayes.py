"""Bayesian area-level models: Fay-Herriot, BYM, Datta-Mandal, and the SSD
model of Kawano, Parker & Li (2025).

All four share the data model

    y ~ N(theta, D),   theta = X beta + u,   D = diag(d_1..d_n)

and differ only in the prior on u:

    FH   u = v1                      v1 ~ N(0, s1^2 I)
    BYM  u = v1 + v2                 v2 ~ N(0, s2^2 Q^-)
    DM   u = delta * v1              delta_i ~ Bern(p),  p ~ Beta(a,b)
    SSD  u = delta * (v1 + v2)       logit(p) = psi1 + psi2, both BYM

The SSD sampler follows the paper's Sections 3-4: priors IG(5,5) on the random
effect variances, IG(5,10) on the logit variances, beta ~ N(0, 100^2 I), data
scaled to zero mean and unit variance before fitting, the ICAR precision scaled
by the geometric mean of its marginal variances, and Polya-Gamma data
augmentation (Polson et al. 2013) for the selection probabilities.

Two places where this implementation makes a choice the paper leaves open, both
recorded because they are mine and not theirs:

- The sum-to-zero constraints on v1 and v2 are imposed exactly, by projecting
  each unconstrained Gaussian draw, rather than by centring it afterwards.
- The IG shape for the spatial variance conditions on rank(Q) = n-1 rather
  than the paper's posterior exponent of n/2. The ICAR precision is
  rank-deficient by one under the sum-to-zero constraint, so n-1 is the
  correct count; at n = 2460 the two differ by one part in 4920 anyway.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular

log = logging.getLogger("methodcmp.bayes")

# Each model is given the prior its own authors specify, as reported in
# Kawano et al. Section 5.1 (p. 15). Using SSD's priors for all four would
# have handicapped the comparison set rather than reproducing it.
#
#   FH   improper  pi(beta, sigma^2) ~ 1
#   DM   improper  pi(beta) ~ 1,  sigma_DM^2 ~ IG(3, 2 * mean(d))
#   BYM  improper  pi(beta) ~ 1,  sigma1^2, sigma2^2 ~ IG(c, c), c = 5e-5
#   SSD  beta ~ N(0, 100^2 I), sigma1^2, sigma2^2 ~ IG(5,5),
#        s1^2, s2^2 ~ IG(5,10), fitted on standardised (y, D)
#
# An improper pi(sigma^2) ~ 1 is the IG limit with shape -1 and scale 0; an
# improper pi(beta) ~ 1 is the Gaussian limit with infinite prior variance.
PRIORS = {
    "fh":  {"beta_sd": np.inf, "ig_re": (-1.0, 0.0), "scale_data": False},
    "dm":  {"beta_sd": np.inf, "ig_re": "dm",        "scale_data": False},
    "bym": {"beta_sd": np.inf, "ig_re": (5e-5, 5e-5), "scale_data": False},
    "ssd": {"beta_sd": 100.0,  "ig_re": (5.0, 5.0),  "scale_data": True,
            "ig_logit": (5.0, 10.0)},
}
DM_BETA_AB = (1.0, 1.0)     # Beta prior on p for the Datta-Mandal model
PG_TERMS = 200              # truncation of the Polya-Gamma series


# --------------------------------------------------------------------------
# Polya-Gamma sampling
# --------------------------------------------------------------------------
def rpolyagamma(c: np.ndarray, rng: np.random.Generator,
                terms: int = PG_TERMS) -> np.ndarray:
    """Draw PG(1, c) elementwise, by the truncated sum-of-gammas series.

        omega = (1/(2 pi^2)) sum_{k=1}^inf  g_k / ((k-1/2)^2 + c^2/(4 pi^2))

    with g_k ~ Exp(1). The series is truncated at `terms` and the discarded
    tail is replaced by its exact mean, which keeps the draw's first moment
    right instead of biasing it down.
    """
    c = np.asarray(c, dtype=float)
    a = (c ** 2) / (4.0 * np.pi ** 2)
    k = np.arange(1, terms + 1, dtype=float)
    denom = (k[None, :] - 0.5) ** 2 + a[:, None]
    g = rng.standard_exponential(size=denom.shape)
    partial = np.sum(g / denom, axis=1) / (2.0 * np.pi ** 2)

    # Exact mean of the omitted tail. The whole series has the closed form
    #   sum_{k>=1} 1/((k-1/2)^2 + a) = pi tanh(pi sqrt(a)) / (2 sqrt(a)),
    # with limit pi^2/2 at a = 0, so the tail is that minus the part drawn.
    total = np.where(a > 1e-12,
                     np.pi * np.tanh(np.pi * np.sqrt(np.maximum(a, 1e-300)))
                     / (2.0 * np.sqrt(np.maximum(a, 1e-300))),
                     np.pi ** 2 / 2.0)
    drawn_den = np.sum(1.0 / denom, axis=1)
    tail = np.maximum(total - drawn_den, 0.0) / (2.0 * np.pi ** 2)
    return partial + tail


def pg_mean(c: np.ndarray) -> np.ndarray:
    """E[PG(1,c)] = tanh(c/2) / (2c), with the c -> 0 limit of 1/4."""
    c = np.asarray(c, dtype=float)
    out = np.full_like(c, 0.25)
    nz = np.abs(c) > 1e-8
    out[nz] = np.tanh(c[nz] / 2.0) / (2.0 * c[nz])
    return out


# --------------------------------------------------------------------------
# Gaussian draws
# --------------------------------------------------------------------------
def _draw_normal_precision(prec_diag: np.ndarray, Q: sparse.spmatrix | None,
                           q_scale: float, b: np.ndarray,
                           rng: np.random.Generator,
                           sum_to_zero: bool) -> np.ndarray:
    """Draw x ~ N(P^-1 b, P^-1) with P = diag(prec_diag) + Q/q_scale.

    If `sum_to_zero`, the draw is conditioned exactly on 1'x = 0 using
    x -> x - P^-1 1 (1' P^-1 1)^-1 1'x.
    """
    n = len(prec_diag)
    if Q is None:
        var = 1.0 / prec_diag
        x = var * b + np.sqrt(var) * rng.standard_normal(n)
        if sum_to_zero:
            # P^-1 is diagonal here, so the correction is closed form.
            x = x - var * (x.sum() / var.sum())
        return x

    P = Q.toarray() / q_scale
    P[np.diag_indices(n)] += prec_diag
    c, low = cho_factor(P, lower=True)
    mean = cho_solve((c, low), b)
    z = rng.standard_normal(n)
    # L' x = z  gives  x ~ N(0, P^-1)  when P = L L'.
    x = mean + solve_triangular(c, z, lower=low, trans="T")
    if sum_to_zero:
        ones = np.ones(n)
        Pinv1 = cho_solve((c, low), ones)
        x = x - Pinv1 * (x.sum() / Pinv1.sum())
    return x


def _draw_beta(y_minus_u: np.ndarray, X: np.ndarray, d: np.ndarray,
               rng: np.random.Generator, beta_sd: float) -> np.ndarray:
    """beta | rest ~ N, from y - u = X beta + e with e ~ N(0, D).

    `beta_sd = inf` is the improper flat prior the FH, DM and BYM models use.
    """
    p = X.shape[1]
    XtDi = X.T / d
    A = XtDi @ X
    if np.isfinite(beta_sd):
        A = A + np.eye(p) / beta_sd ** 2
    c, low = cho_factor(A, lower=True)
    mean = cho_solve((c, low), XtDi @ y_minus_u)
    z = rng.standard_normal(p)
    return mean + solve_triangular(c, z, lower=low, trans="T")


def _draw_ig(shape0: float, scale0: float, n_eff: float,
             quad: float, rng: np.random.Generator) -> float:
    """IG(shape0 + n_eff/2, scale0 + quad/2) via the Gamma reciprocal."""
    return float(1.0 / rng.gamma(shape0 + n_eff / 2.0,
                                 1.0 / (scale0 + quad / 2.0)))


# --------------------------------------------------------------------------
# The sampler
# --------------------------------------------------------------------------
def fit(y: np.ndarray, X: np.ndarray, d: np.ndarray, *,
        model: str, Q: sparse.spmatrix | None = None,
        n_iter: int = 4000, burn: int = 1500, seed: int = 20261012,
        thin: int = 1) -> dict:
    """Fit one of 'fh', 'bym', 'dm', 'ssd' and return posterior summaries.

    `y` and `d` are on the original scale; both are standardised internally as
    the paper recommends, and the draws are mapped back before summarising.
    """
    model = model.lower()
    if model not in {"fh", "bym", "dm", "ssd"}:
        raise ValueError(f"Unknown model {model!r}")
    spatial = model in {"bym", "ssd"}
    selects = model in {"dm", "ssd"}
    if spatial and Q is None:
        raise ValueError(f"model {model!r} needs the ICAR precision Q")

    n, p = X.shape
    if len(y) != n or len(d) != n:
        raise ValueError("y, X and d disagree on the number of areas")
    if np.any(d <= 0):
        raise ValueError("Non-positive sampling variance")

    prior = PRIORS[model]
    beta_sd = prior["beta_sd"]
    ig_logit = prior.get("ig_logit", (5.0, 10.0))

    # Only SSD is fitted on standardised data; that is a recommendation its
    # authors make for SSD specifically (Section 3.1), and the other three
    # models' priors are stated on the original scale.
    if prior["scale_data"]:
        mu, sd = float(np.mean(y)), float(np.std(y))
        if sd <= 0:
            raise ValueError("y has zero variance")
    else:
        mu, sd = 0.0, 1.0
    ys = (y - mu) / sd
    ds = d / sd ** 2

    # Datta-Mandal's prior is itself scaled by the mean sampling variance.
    ig_re = prior["ig_re"]
    if ig_re == "dm":
        ig_re = (3.0, 2.0 * float(np.mean(ds)))

    # v1 is drawn for every area, including unselected ones, where its full
    # conditional is just the prior. That data augmentation leaves the
    # posterior for theta unchanged and keeps the update vectorised, so the
    # variance draw conditions on all n.
    n_re1 = n

    rng = np.random.default_rng(seed)

    # --- initial values -------------------------------------------------
    beta = np.linalg.lstsq(X, ys, rcond=None)[0]
    v1 = np.zeros(n)
    v2 = np.zeros(n)
    delta = np.ones(n)
    s2_1 = s2_2 = max(float(np.var(ys)) * 0.5, 1e-6)
    sl_1, sl_2 = 1.0, 1.0
    psi1 = np.zeros(n)
    psi2 = np.zeros(n)
    p_dm = 0.5

    keep_theta, keep_pbar, keep_trace = [], [], []
    t0 = time.time()

    for it in range(n_iter):
        w = v1 + (v2 if spatial else 0.0)
        u = delta * w if selects else w

        # --- beta -------------------------------------------------------
        beta = _draw_beta(ys - u, X, ds, rng, beta_sd)
        resid = ys - X @ beta

        # --- v1 ---------------------------------------------------------
        # resid = delta*(v1 + v2) + e  ->  v1 sees precision delta^2/d
        dsel = delta if selects else np.ones(n)
        r1 = resid - dsel * (v2 if spatial else 0.0)
        prec1 = dsel ** 2 / ds + 1.0 / s2_1
        b1 = dsel * r1 / ds
        v1 = _draw_normal_precision(prec1, None, 1.0, b1, rng,
                                    sum_to_zero=spatial)

        # --- v2 ---------------------------------------------------------
        if spatial:
            r2 = resid - dsel * v1
            prec2 = dsel ** 2 / ds
            b2 = dsel * r2 / ds
            v2 = _draw_normal_precision(prec2, Q, s2_2, b2, rng,
                                        sum_to_zero=True)

        # --- variances --------------------------------------------------
        s2_1 = _draw_ig(ig_re[0], ig_re[1], n_re1, float(v1 @ v1), rng)
        if spatial:
            s2_2 = _draw_ig(ig_re[0], ig_re[1], n - 1,
                            float(v2 @ (Q @ v2)), rng)

        # --- selection indicators --------------------------------------
        if selects:
            w = v1 + (v2 if spatial else 0.0)
            pi = _sigmoid(psi1 + psi2) if model == "ssd" else np.full(n, p_dm)
            # log density with and without the random effect
            lp1 = -0.5 * (resid - w) ** 2 / ds
            lp0 = -0.5 * resid ** 2 / ds
            # posterior selection probability, Eq. (1) of the paper
            logit_post = np.log(np.clip(pi, 1e-12, 1 - 1e-12)) \
                - np.log(np.clip(1 - pi, 1e-12, 1 - 1e-12)) + lp1 - lp0
            pbar = _sigmoid(logit_post)
            delta = (rng.random(n) < pbar).astype(float)
        else:
            pbar = np.ones(n)

        # --- selection probabilities ------------------------------------
        if model == "dm":
            a, b = DM_BETA_AB
            p_dm = float(rng.beta(a + delta.sum(), b + n - delta.sum()))
        elif model == "ssd":
            eta = psi1 + psi2
            omega = rpolyagamma(eta, rng)
            omega = np.maximum(omega, 1e-10)
            kappa = delta - 0.5
            z = kappa / omega
            psi1 = _draw_normal_precision(omega + 1.0 / sl_1, None, 1.0,
                                          omega * (z - psi2), rng,
                                          sum_to_zero=False)
            psi2 = _draw_normal_precision(omega, Q, sl_2,
                                          omega * (z - psi1), rng,
                                          sum_to_zero=True)
            sl_1 = _draw_ig(ig_logit[0], ig_logit[1], n,
                            float(psi1 @ psi1), rng)
            sl_2 = _draw_ig(ig_logit[0], ig_logit[1], n - 1,
                            float(psi2 @ (Q @ psi2)), rng)

        # --- store ------------------------------------------------------
        if it >= burn and (it - burn) % thin == 0:
            w = v1 + (v2 if spatial else 0.0)
            u = delta * w if selects else w
            keep_theta.append(X @ beta + u)
            keep_pbar.append(pbar.copy())
            keep_trace.append(np.concatenate([
                beta[:min(p, 5)],
                [s2_1, s2_2 if spatial else np.nan,
                 sl_1 if model == "ssd" else np.nan,
                 sl_2 if model == "ssd" else np.nan],
            ]))

    theta = np.array(keep_theta)            # (draws, n), scaled units
    if len(theta) == 0:
        raise RuntimeError("No posterior draws kept; check n_iter > burn")
    theta_orig = theta * sd + mu            # back to percentage points

    trace = np.array(keep_trace)
    out = {
        "model": model,
        "pred": theta_orig.mean(axis=0),
        "post_sd": theta_orig.std(axis=0, ddof=1),
        "mse": theta_orig.var(axis=0, ddof=1),
        "q05": np.quantile(theta_orig, 0.05, axis=0),
        "q95": np.quantile(theta_orig, 0.95, axis=0),
        "q025": np.quantile(theta_orig, 0.025, axis=0),
        "q975": np.quantile(theta_orig, 0.975, axis=0),
        "select_prob": np.array(keep_pbar).mean(axis=0),
        "draws": len(theta),
        "runtime_s": time.time() - t0,
        "trace": trace,
        "scale": (mu, sd),
    }
    log.info("%s: %d areas, %d kept draws, %.1f s", model, n, len(theta),
             out["runtime_s"])
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


# --------------------------------------------------------------------------
# Convergence
# --------------------------------------------------------------------------
def gelman_rubin(chains: list[np.ndarray]) -> np.ndarray:
    """Split-chain R-hat for each column of a list of (draws, k) arrays."""
    m = len(chains)
    if m < 2:
        raise ValueError("R-hat needs at least two chains")
    nmin = min(c.shape[0] for c in chains)
    Z = np.stack([c[:nmin] for c in chains])          # (m, n, k)
    ok = np.all(np.isfinite(Z), axis=(0, 1))
    rhat = np.full(Z.shape[2], np.nan)
    if not ok.any():
        return rhat
    Zo = Z[:, :, ok]
    nn = Zo.shape[1]
    means = Zo.mean(axis=1)
    W = Zo.var(axis=1, ddof=1).mean(axis=0)
    B = means.var(axis=0, ddof=1) * nn
    var_hat = ((nn - 1) / nn) * W + B / nn
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat[ok] = np.sqrt(np.where(W > 0, var_hat / W, np.nan))
    return rhat


def ess(x: np.ndarray, max_lag: int = 200) -> float:
    """Effective sample size of a single chain by the initial-positive rule."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or np.std(x) == 0:
        return float("nan")
    xc = x - x.mean()
    denom = float(xc @ xc)
    s = 0.0
    for lag in range(1, min(max_lag, n - 1)):
        r = float(xc[:-lag] @ xc[lag:]) / denom
        if r <= 0:
            break
        s += r
    return float(n / (1.0 + 2.0 * s))
