"""Generate paper/comparison_results.tex from the method-comparison outputs.

Separate from `make_paper_numbers.py` on purpose: that script owns the
original pipeline's numbers and is not touched here. This one reads only
`methodcmp/outputs/` and `methodcmp/outputs/partb_ctx.pkl`, so the model
comparison in the paper is regenerated from the committed results rather than
typed in by hand.

    python make_comparison_numbers.py
"""

from __future__ import annotations

import pathlib
import pickle
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
OUT_DIR = ROOT / "methodcmp" / "outputs"
OUT = ROOT / "paper" / "comparison_results.tex"

BASE = "M0  covariates+pooling+state+similarity"

# Labels used in the paper. Internal tags like "M0" never appear there.
LABEL = {
    "Direct estimate": "Direct estimate",
    BASE: "Covariates $+$ pooling $+$ state $+$ similarity",
    "M1  SSD (Kawano et al.), core": "Spatially selected and dependent",
    "M1f SSD on M0's design": "Spatially selected and dependent, full design",
    "M2  BYM on M0's design": "Besag--York--Molli\\'e spatial effect",
    "--  FH (Bayes), core": "Fay--Herriot, Bayesian",
    "--  BYM, core": "Besag--York--Molli\\'e, core covariates",
    "--  Datta-Mandal, core": "Datta--Mandal spike and slab",
}
ORDER = [
    "Direct estimate", BASE,
    "M2  BYM on M0's design", "--  BYM, core",
    "M1f SSD on M0's design", "M1  SSD (Kawano et al.), core",
    "--  FH (Bayes), core", "--  Datta-Mandal, core",
]


def _f(v, d=2):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) \
        else f"{v:.{d}f}"


def build() -> dict:
    tab = pd.read_csv(OUT_DIR / "partb_comparison.csv")
    paired = pd.read_csv(OUT_DIR / "partb_paired.csv")
    ext = pd.read_csv(OUT_DIR / "partb_external.csv")
    stress = pd.read_csv(OUT_DIR / "partb_stress.csv")
    kf = pd.read_csv(OUT_DIR / "parta_kfold_summary.csv")
    rob = pd.read_csv(OUT_DIR / "robustness_summary.csv")

    allr = tab[tab.subset == "all"].set_index("model")
    q1r = tab[tab.subset == "Q1"].set_index("model")
    p_all = paired[paired.subset == "all"].set_index("model")
    p_q1 = paired[paired.subset == "Q1"].set_index("model")
    e = ext.set_index("model")
    s = stress.set_index("model")

    m = {}

    # ---- headline scale ------------------------------------------------
    m["CNareas"] = f"{int(allr.loc[BASE, 'n_areas']):,}"
    m["CNqone"] = f"{int(q1r.loc[BASE, 'n_areas']):,}"
    m["CNqonemedian"] = f"{int(q1r.loc[BASE, 'median_sample'])}"
    m["CDirectRMSE"] = _f(allr.loc["Direct estimate", "rmse_vs_truth"])
    m["CDirectMSE"] = _f(allr.loc["Direct estimate", "mse_vs_truth"])
    m["CBaseRMSE"] = _f(allr.loc[BASE, "rmse_vs_truth"])
    m["CBaseMSE"] = _f(allr.loc[BASE, "mse_vs_truth"])
    m["CBaseRMSEqone"] = _f(q1r.loc[BASE, "rmse_vs_truth"])

    # The same model as scored by the original pipeline, which scores one
    # direction only. Read from its output so the two tables cannot drift.
    pipe = pd.read_csv(ROOT / "outputs" / "national" / "model_comparison.csv")
    m["CBaseRMSEpipeline"] = _f(float(
        pipe.loc[pipe.model == "Covariates + pooling + state + similarity",
                 "rmse_vs_truth"].iloc[0]))

    # ---- paired differences --------------------------------------------
    for tag, key in [("Bym", "M2  BYM on M0's design"),
                     ("Ssd", "M1  SSD (Kawano et al.), core"),
                     ("Ssdfull", "M1f SSD on M0's design"),
                     # A reference point, not a pre-specified candidate, but it
                     # posts the lowest held-out figure so the paper addresses
                     # it explicitly rather than leaving a reader to notice.
                     ("Bymcore", "--  BYM, core")]:
        r = p_all.loc[key]
        m[f"CD{tag}"] = _f(r["mean_diff"])
        m[f"CD{tag}lo"] = _f(r["lo90"])
        m[f"CD{tag}hi"] = _f(r["hi90"])
        m[f"CD{tag}RMSE"] = _f(allr.loc[key, "rmse_vs_truth"])
        q = p_q1.loc[key]
        m[f"CD{tag}qone"] = _f(q["mean_diff"])
        m[f"CD{tag}qonelo"] = _f(q["lo90"])
        m[f"CD{tag}qonehi"] = _f(q["hi90"])
    m["CTq"] = _f(p_all.loc["M2  BYM on M0's design", "threshold_tq"], 0)

    # ---- the threshold's power, computed from the fits ------------------
    # partb_ctx.pkl holds the fitted models and is gitignored, so it can be
    # left over from an unrelated run. A --quick smoke test once left a
    # 148-area context here while the CSVs were restored from git, and the
    # macros below were silently recomputed from it: RCMeanPostVar went
    # 21.10 -> 45.33 and RCMoranStateShare to an impossible 129%. Check the
    # pickle describes the same areas the committed results do, and refuse to
    # write anything if it does not.
    ctx = pickle.load(open(OUT_DIR / "partb_ctx.pkl", "rb"))
    n_expected = int(tab.n_areas.max())
    n_pickle = len(ctx["y_full"])
    if n_pickle != n_expected:
        raise SystemExit(
            f"partb_ctx.pkl covers {n_pickle} areas but the committed results "
            f"in partb_comparison.csv cover {n_expected}. The pickle is from a "
            f"different run, and {','.join(['RCDirectGap','RCMeanPostVar','RCMoranContig*','RCPair*'])} "
            f"would be wrong. Re-run `python -m methodcmp.run --part b` to "
            f"rebuild it, or restore the matching pickle, before regenerating.")
    from methodcmp import scores
    from methodcmp.partb import per_area_errors
    base_e = per_area_errors(ctx["results"][BASE], ctx)
    direct = {"fA": {"pred": ctx["yA"], "var": ctx["psiA"]},
              "fB": {"pred": ctx["yB"], "var": ctx["psiB"]}}
    d_e = per_area_errors(direct, ctx)
    m["CDirectGap"] = _f(float(np.mean(d_e["err"] - base_e["err"])))
    m["CTqDirect"] = _f(scores.threshold(
        ctx["psi_full"], d_e["model_var"], base_e["model_var"]), 0)
    m["CMeanPsi"] = _f(float(ctx["psi_full"].mean()))
    m["CMeanPostVar"] = _f(float(base_e["model_var"].mean()))
    m["CTqRatio"] = _f(float(p_all.loc["M2  BYM on M0's design", "threshold_tq"]
                             / allr.loc[BASE, "mse_vs_truth"]), 0)

    # ---- convergence -----------------------------------------------------
    for tag, key in [("Ssd", "M1  SSD (Kawano et al.), core"),
                     ("Ssdfull", "M1f SSD on M0's design"),
                     ("Bym", "M2  BYM on M0's design"),
                     ("Bymcore", "--  BYM, core")]:
        m[f"CRhat{tag}"] = _f(allr.loc[key, "rhat_max"], 3)

    # ---- chain agreement on the area predictions -------------------------
    cc_path = OUT_DIR / "partb_chain_check.csv"
    if cc_path.exists():
        cc = pd.read_csv(cc_path).set_index("model")
        for tag, key in [("Ssd", "M1  SSD (Kawano et al.), core"),
                         ("Bym", "M2  BYM on M0's design")]:
            m[f"CChainCorr{tag}"] = _f(cc.loc[key, "pred_corr"], 4)
            m[f"CChainRms{tag}"] = _f(cc.loc[key, "pred_rms_diff_pp"], 2)
        m["CChainRmsWorst"] = _f(cc["pred_rms_diff_pp"].max(), 2)
        m["CChainCorrWorst"] = _f(cc["pred_corr"].min(), 4)

    # ---- external and stress --------------------------------------------
    m["CExtN"] = f"{int(e.loc[BASE, 'n_counties'])}"
    for tag, key in [("Direct", "Direct estimate"), ("Base", BASE),
                     ("Bym", "M2  BYM on M0's design")]:
        m[f"CExt{tag}"] = _f(e.loc[key, "within_published_moe_pct"], 0)
        m[f"CExt{tag}abs"] = _f(e.loc[key, "mean_abs_diff_pp"])
        m[f"CStress{tag}"] = _f(s.loc[key, "rmse_vs_full_sample"])

    # ---- Part A ----------------------------------------------------------
    g = (kf.groupby(["K", "score"])
         .agg(bias=("bias", lambda x: np.mean(np.abs(x))),
              pick=("pick_correct_pct", "mean")).reset_index())
    g2 = g[g.K == 2].set_index("score")
    m["CAoursBias"] = _f(g2.loc["ours", "bias"], 1)
    m["CAoursPick"] = _f(g2.loc["ours", "pick"], 1)
    m["CAdlBias"] = _f(g2.loc["dongli", "bias"], 1)
    m["CAdlPick"] = _f(g2.loc["dongli", "pick"], 1)
    ind = rob[rob.scenario == "independent"].set_index("score")
    m["CAindepOurs"] = _f(ind.loc["ours_hh", "mean_abs_bias"], 2)
    m["CAindepOursPick"] = _f(ind.loc["ours_hh", "pick_correct_pct"], 1)
    m["CAindepDl"] = _f(ind.loc["dongli", "mean_abs_bias"], 2)
    m["CAindepDlPick"] = _f(ind.loc["dongli", "pick_correct_pct"], 1)
    cl = rob[(rob.scenario == "clustered_icc30") & (rob.rule == "ssu")
             & (rob.K == 2)].set_index("score")
    m["CAclustOurs"] = _f(cl.loc["ours_hh", "mean_abs_bias"], 1)
    m["CAclustOursPick"] = _f(cl.loc["ours_hh", "pick_correct_pct"], 1)

    # ---- Moran's I -------------------------------------------------------
    sp = pd.read_csv(OUT_DIR / "partb_spatial.csv").set_index("series")
    m["CMoranDirect"] = _f(sp.loc["direct estimate", "morans_i"], 3)
    m["CMoranBase"] = _f(sp.loc[f"{BASE} residual", "morans_i"], 3)
    m["CMoranBaseP"] = _f(sp.loc[f"{BASE} residual", "p_value"], 3)
    m["CMoranFH"] = _f(sp.loc["--  FH (Bayes), core residual", "morans_i"], 3)
    m["CMoranFHP"] = _f(sp.loc["--  FH (Bayes), core residual", "p_value"], 3)
    m["CMoranDM"] = _f(sp.loc["--  Datta-Mandal, core residual", "morans_i"], 3)

    # Contiguity-graph recomputation and the state-mean check, both needed
    # because the paper states the sensitivity rather than one number.
    import scipy.sparse as spa
    A = spa.csr_matrix(ctx["adj"]["A"])
    nA = A.shape[0]

    def moran_adj(v, n_perm=999, seed=20261012):
        z = v - v.mean()
        den = float(z @ z)
        W = float(A.sum())
        f = lambda zz: nA / W * float(zz @ (A @ zz)) / den   # noqa: E731
        obs = f(z)
        rng = np.random.default_rng(seed)
        null = np.array([f(rng.permutation(z)) for _ in range(n_perm)])
        return obs, (np.sum(null >= obs) + 1) / (n_perm + 1)

    y = ctx["y_full"]
    i_d, _ = moran_adj(y)
    i_b, p_b = moran_adj(y - ctx["results"][BASE]["full"]["pred"])
    i_f, _ = moran_adj(y - ctx["results"]["--  FH (Bayes), core"]["full"]["pred"])
    m["CMoranContigDirect"] = _f(i_d, 3)
    m["CMoranContigBase"] = _f(i_b, 3)
    m["CMoranContigBaseP"] = _f(p_b, 3)
    m["CMoranContigFH"] = _f(i_f, 3)

    st = ctx["df"]["state_fips"].to_numpy()
    mu = pd.Series(y).groupby(st).transform("mean").to_numpy()
    from src import models as M
    lon = ctx["df"]["lon"].to_numpy()
    lat = ctx["df"]["lat"].to_numpy()
    r_de = M.moran_i(y - mu, lon, lat)
    m["CMoranStateDemeaned"] = _f(r_de["morans_i"], 3)
    m["CMoranStateShare"] = _f(
        100 * (1 - r_de["morans_i"] / sp.loc["direct estimate", "morans_i"]), 0)

    # ---- income-treatment sensitivity (national) -------------------------
    inc = pd.read_csv(ROOT / "outputs" / "national" / "income_sensitivity.csv")
    us = inc[inc.level == "US"].iloc[0]
    m["CZeroPct"] = _f(us["zero_income_pct"])
    m["CZeroMoe"] = _f(us["zero_income_moe"])
    m["CBurdenAlt"] = _f(us["burden_alt_pct"])
    m["CBurdenAltMoe"] = _f(us["burden_alt_moe"])
    m["CAltDiff"] = _f(us["burden_alt_diff_pts"])
    m["CAltDiffMoe"] = _f(us["burden_alt_diff_moe"])
    m["CSevereAlt"] = _f(us["severe_alt_pct"])
    m["CSevereAltDiff"] = _f(us["severe_alt_diff_pts"])
    m["CSevereAltDiffMoe"] = _f(us["severe_alt_diff_moe"])

    # ---- full covariate correlation table --------------------------------
    cor = pd.read_csv(ROOT / "outputs" / "national"
                      / "burden_covariate_correlations.csv")
    cor = cor.reindex(cor.pearson_r.abs().sort_values(ascending=False).index)
    m["CNcovariates"] = str(len(cor))
    def _lab(x):
        return (str(x).replace("&", r"\&").replace("$", r"\$")
                .replace("%", r"\%").replace("_", r"\_"))

    m["CCorrTable"] = "\n".join(
        f"{_lab(r.label)} & {r.pearson_r:+.3f} & "
        f"[{r.pearson_ci_lo:+.3f}, {r.pearson_ci_hi:+.3f}] & "
        f"{r.pearson_r_disattenuated:+.3f} & "
        f"{r.observed_variance_explained_pct:.1f} & "
        f"{r.true_variance_explained_pct:.1f}" + r" \\"
        for r in cor.itertuples())
    inc_r = cor[cor.factor == "income"].iloc[0]
    m["CRincome"] = _f(inc_r["pearson_r"], 3)
    m["CRincomelo"] = _f(inc_r["pearson_ci_lo"], 3)
    m["CRincomehi"] = _f(inc_r["pearson_ci_hi"], 3)
    low = cor[cor.factor == "low_income"].iloc[0]
    m["CRlowincome"] = _f(low["pearson_r"], 3)

    # ---- pairwise correlation among the strongest covariates -------------
    PAIR = [("density_per_sq_mi", "Population density (log$_{10}$)"),
            ("rent_income_ratio_pct", "Rent as a share of income"),
            ("low_income_pct", "Households under \\$35,000"),
            ("rep_vote_share_pct", "Republican vote share"),
            ("median_hh_income", "Median household income"),
            ("ss_income_share_pct", "Senior income from Social Security")]
    d = ctx["df"]
    Xp = d[[c for c, _ in PAIR]].copy()
    Xp["density_per_sq_mi"] = np.log10(Xp["density_per_sq_mi"].clip(lower=1e-6))
    C = Xp.corr()
    labels = [lab for _, lab in PAIR]
    rows = []
    for i, (c, lab) in enumerate(PAIR):
        cells = []
        for j, (c2, _) in enumerate(PAIR):
            cells.append("1" if i == j else
                         (f"{C.iloc[i, j]:+.2f}" if j < i else ""))
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    m["CPairTable"] = "\n".join(rows)
    m["CPairHead"] = " & ".join(f"({chr(97+i)})" for i in range(len(PAIR)))
    m["CPairKey"] = ", ".join(f"({chr(97+i)}) {lab}"
                              for i, lab in enumerate(labels))
    for tag, a, b in [("DensVote", "density_per_sq_mi", "rep_vote_share_pct"),
                      ("DensRent", "density_per_sq_mi",
                       "rent_income_ratio_pct"),
                      ("IncLow", "median_hh_income", "low_income_pct"),
                      ("IncSs", "median_hh_income", "ss_income_share_pct")]:
        m[f"CPair{tag}"] = _f(C.loc[a, b], 2)

    # ---- reliability sensitivity -----------------------------------------
    rel = pd.read_csv(ROOT / "outputs" / "national"
                      / "reliability_sensitivity.csv")
    m["CRelTable"] = "\n".join(
        f"{r.psi_inflated_by_pct:.0f}\\% & {r.reliability:.3f} & "
        f"{r.r_0_363_becomes:+.3f}" + r" \\" for r in rel.itertuples())

    # ---- covariate construction table, parsed from the methods note ------
    # Parsed rather than retyped so the paper and docs/methods_note.md cannot
    # disagree about how a covariate is built.
    md = (ROOT / "docs" / "methods_note.md").read_text().splitlines()
    start = next(i for i, l in enumerate(md)
                 if l.startswith("| Characteristic | Column"))
    cov_rows = []
    for line in md[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) == 3:
            cov_rows.append(cells)
    if len(cov_rows) != len(cor):
        raise ValueError(f"methods_note lists {len(cov_rows)} covariates but "
                         f"the correlations file has {len(cor)}")

    def _esc(x):
        return (x.replace("\\", "").replace("&", r"\&")
                 .replace("$", r"\$").replace("%", r"\%")
                 .replace("_", r"\_").replace("`", r"\texttt{", 1))

    def _col(c):
        return r"\texttt{" + c.strip("`").replace("_", r"\_") + "}"

    def _txt(x):
        # `CODE` in the note becomes \texttt{CODE} here, before underscores
        # are escaped, so that code spans survive the escaping intact.
        x = re.sub(r"`([^`]+)`",
                   lambda mm: "\\texttt{" + mm.group(1).replace("_", "\\_")
                   + "}", x)
        parts = re.split(r"(\\texttt\{[^}]*\})", x)
        out = []
        for i, part in enumerate(parts):
            if i % 2:
                out.append(part)
            else:
                out.append(part.replace("&", "\\&").replace("$", "\\$")
                           .replace("%", "\\%").replace("_", "\\_")
                           .replace("x 12", "$\\times$ 12"))
        return "".join(out)

    m["CCovTable"] = "\n".join(
        f"{_txt(lab)} & {_col(col)} & {_txt(con)}" + r" \\"
        for lab, col, con in cov_rows)

    # ---- how many estimators the paper actually evaluates -----------------
    # Table 1 (selection stage, from the original pipeline) and Table 2 (this
    # comparison) overlap on two rows: the direct estimate and the selected
    # specification. Counted here so the abstract cannot drift from the tables.
    t1 = pd.read_csv(ROOT / "outputs" / "national" / "model_comparison.csv")
    n_sel = len(t1)
    n_new = len(allr) - 2
    m["CNspecs"] = str(n_sel)
    m["CNextra"] = str(n_new)
    m["CNestimators"] = str(n_sel + n_new)

    # ---- tables ----------------------------------------------------------
    rows = []
    for k in ORDER:
        if k not in allr.index:
            continue
        r = allr.loc[k]
        d = _f(p_all.loc[k, "mean_diff"]) if k in p_all.index else "--"
        ci = (f"[{_f(p_all.loc[k, 'lo90'])}, {_f(p_all.loc[k, 'hi90'])}]"
              if k in p_all.index else "--")
        rh = _f(r["rhat_max"], 3)
        rows.append(f"{LABEL[k]} & {_f(r['rmse_vs_truth'])} & "
                    f"{_f(q1r.loc[k, 'rmse_vs_truth'])} & {d} & {ci} & "
                    f"{_f(r['coverage_90'], 1)} & {rh} \\\\")
    m["CModelTable"] = "\n".join(rows)

    return m


def main() -> None:
    m = build()
    lines = ["% GENERATED by make_comparison_numbers.py -- do not edit by hand.",
             "% Rerun after `python -m methodcmp.run`.", ""]
    bad = [k for k in m if not k.isalpha()]
    if bad:
        raise ValueError(
            "LaTeX command names may contain letters only; offending keys: "
            + ", ".join(sorted(bad)))
    lines += [f"\\newcommand{{\\R{k}}}{{{v}}}" for k, v in m.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(m)} macros)")


if __name__ == "__main__":
    main()
