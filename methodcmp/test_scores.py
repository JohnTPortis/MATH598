"""Checks on the score algebra. Run with:  python -m methodcmp.test_scores

Getting this right took three attempts, and the first two were my errors, not
the paper's. Recorded because the conclusion changed each time.

**Attempt 1** asserted that a single adjusted score is unbiased for a model's
MSE. Theorem 2 makes no such claim. Its conclusion, Eq. (14), is about the
*difference* of two models' scores, and the paper says plainly that `v_i` "is
a constant across models", so it only ever has to cancel.

**Attempt 2** measured `v_hat` against the unconditional sampling variance and
found a factor of two. Wrong target. Eqs. (7) and (10) define `v_i` and `c_i`
*conditional on the realised sample S*. Against those, both estimators are
exactly unbiased -- `test_vhat_chat_unbiased_given_S` below gets ratios of
1.0000, and corr(yA, yB | S) = -1 exactly, because complementary halves of a
fixed sample sum to a constant.

**What the decomposition then implies about our own score.** Theorem 1, Eq. (6):

    bias(naive) = E( v_i + b_i^2 - 2 c_i - 2 b_i d_i )

with b_i = E(yB - theta | S), d_i = E(model_A - theta | S). Because
E(b_i) = 0, the variance decomposition gives E(v_i) + E(b_i^2) = var(yB) = psi,
the unconditional half-sample variance. So subtracting psi -- which is what
our score does -- removes exactly `v_i + b_i^2` on average, leaving

    bias(ours)   = E( -2 c_i - 2 b_i d_i )
    bias(theirs) = E(  b_i^2 - 2 b_i d_i )

and in a *difference* between two models the `b_i^2` cancels for theirs,
leaving their Eq. (15) remainder, while ours keeps `-2 (E c_1 - E c_2)`.

That residual term has a direction, not just a magnitude. `c_i^M` is the
covariance between the held-out direct estimate and the model trained on the
other half, which for a shrinkage estimator grows with gamma: a model that
tracks its area's own data more closely has a more negative `c_i`. So **our
score should be biased against models that track the direct estimates, and
theirs should not be.** That is a concrete, falsifiable prediction, and it is
what Part A measures on real models rather than on toys.
"""

from __future__ import annotations

import numpy as np

from . import scores


def test_k2_closed_form_matches_general():
    """v = (yA-yB)^2/4 and c = (yA-yB)(mA-mB)/4 must equal Eqs. (11)-(12)."""
    rng = np.random.default_rng(7)
    n = 500
    yA, yB = rng.normal(50, 9, n), rng.normal(50, 9, n)
    mA, mB = rng.normal(50, 4, n), rng.normal(50, 4, n)

    gen = scores.dongli_score_areas(np.vstack([yA, yB]), np.vstack([mA, mB]))
    k2 = scores.dongli_score_k2(yA, yB, mA, mB)
    for key in ("naive", "v", "c", "adjusted"):
        err = np.max(np.abs(gen[key] - k2[key]))
        assert err < 1e-12, f"{key} differs by {err:.3e}"
        print(f"  {key:9s} max |general - closed form| = {err:.2e}")


def test_vhat_chat_unbiased_given_S():
    """Eqs. (11)-(12) against Eqs. (7) and (10), conditional on one sample.

    One realised sample is fixed and only the split varies, which is the
    conditioning their definitions use.
    """
    rng = np.random.default_rng(31)
    n_pop, n_per, reps = 4000, 120, 40000
    pop = (rng.random(n_pop) < 0.55).astype(float)
    theta = pop.mean()
    samp = pop[rng.permutation(n_pop)[:n_per]]
    a, gm = 0.6, 0.5

    yA = np.empty(reps); yB = np.empty(reps)
    mA = np.empty(reps); ch = np.empty(reps)
    for r in range(reps):
        h = rng.permutation(n_per) < n_per // 2
        yA[r], yB[r] = samp[h].mean(), samp[~h].mean()
        mA[r] = a * yB[r] + (1 - a) * gm
        mB = a * yA[r] + (1 - a) * gm
        ch[r] = (yA[r] - yB[r]) * (mA[r] - mB) / 4

    v_i = yB.var()
    c_i = np.cov(mA, yA)[0, 1]
    rv = ((yA - yB) ** 2 / 4).mean() / v_i
    rc = ch.mean() / c_i
    print(f"  b = mean(S) - theta  = {samp.mean() - theta:+.5f}  (non-zero)")
    print(f"  v_hat / v_i          = {rv:.4f}")
    print(f"  c_hat / c_i          = {rc:.4f}")
    print(f"  corr(yA, yB | S)     = {np.corrcoef(yA, yB)[0, 1]:+.4f}")
    assert abs(rv - 1.0) < 0.02, f"v_hat biased for v_i: ratio {rv:.4f}"
    assert abs(rc - 1.0) < 0.02, f"c_hat biased for c_i: ratio {rc:.4f}"


def test_v_plus_b_squared_equals_psi():
    """E(v_i) + E(b_i^2) = psi, the identity that says what our score removes.

    This is why subtracting the unconditional half-sample variance is not an
    arbitrary choice: it removes `v_i + b_i^2` exactly, on average.
    """
    rng = np.random.default_rng(41)
    n_pop, n_per, outer, inner = 3000, 100, 600, 60
    pop = (rng.random(n_pop) < 0.5).astype(float)
    theta = pop.mean()

    vs, bs, yBs = [], [], []
    for _ in range(outer):
        samp = pop[rng.permutation(n_pop)[:n_per]]
        yb = np.empty(inner)
        for j in range(inner):
            h = rng.permutation(n_per) < n_per // 2
            yb[j] = samp[~h].mean()
        vs.append(yb.var())
        bs.append(samp.mean() - theta)
        yBs.extend(yb)

    lhs = float(np.mean(vs) + np.mean(np.square(bs)))
    psi = float(np.var(yBs))
    print(f"  E(v) + E(b^2) = {lhs:.6e}")
    print(f"  var(yB)       = {psi:.6e}")
    print(f"  ratio         = {lhs / psi:.4f}")
    assert abs(lhs / psi - 1.0) < 0.05, f"identity fails: {lhs / psi:.4f}"


def test_theorem1_decomposition():
    """Theorem 1, Eq. (6), verified numerically on a finite population."""
    rng = np.random.default_rng(53)
    n_pop, n_per, outer, inner = 3000, 120, 500, 80
    pop = (rng.random(n_pop) < 0.6).astype(float)
    theta = pop.mean()
    a, gm = 0.5, 0.5

    naive, true_err, comps = [], [], []
    for _ in range(outer):
        samp = pop[rng.permutation(n_pop)[:n_per]]
        yA = np.empty(inner); yB = np.empty(inner); mA = np.empty(inner)
        for j in range(inner):
            h = rng.permutation(n_per) < n_per // 2
            yA[j], yB[j] = samp[h].mean(), samp[~h].mean()
            mA[j] = a * yA[j] + (1 - a) * gm      # fitted on A
        naive.append(np.mean((mA - yB) ** 2))
        true_err.append(np.mean((mA - theta) ** 2))
        v = yB.var(); b = yB.mean() - theta
        d = mA.mean() - theta; c = np.cov(mA, yB)[0, 1]
        comps.append(v + b ** 2 - 2 * c - 2 * b * d)

    lhs = float(np.mean(naive) - np.mean(true_err))
    rhs = float(np.mean(comps))
    print(f"  E[naive] - E[true MSE_A]       = {lhs:+.6e}")
    print(f"  E(v + b^2 - 2c - 2bd)          = {rhs:+.6e}")
    print(f"  ratio                          = {lhs / rhs:.4f}")
    assert abs(lhs / rhs - 1.0) < 0.10, f"Eq. (6) fails: {lhs / rhs:.4f}"


if __name__ == "__main__":
    for fn in (test_k2_closed_form_matches_general,
               test_vhat_chat_unbiased_given_S,
               test_v_plus_b_squared_equals_psi,
               test_theorem1_decomposition):
        print(f"\n{fn.__name__}")
        fn()
    print("\nAll score tests passed.")
