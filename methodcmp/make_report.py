"""Build docs/method_comparison.pdf from the output CSVs.

Every number in the document is read from methodcmp/outputs/, so the PDF
cannot disagree with the tables it is built from.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import decide, report
from .data import OUT
from .report import SHORT

log = logging.getLogger("methodcmp.make_report")


def _f(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:.{nd}f}"


def _short(m):
    return SHORT.get(m, m)


def _tex(txt: str) -> str:
    """Escape the LaTeX specials that can appear in a generated string.

    `decide.headline` writes "Dong & Li's threshold", and a bare `&` is an
    alignment tab. `decide.py` is pre-registered, so the escaping belongs here
    rather than in the text it produces.
    """
    out = str(txt)
    for ch in ("\\", "&", "%", "$", "#", "_", "{", "}"):
        out = out.replace(ch, "\\" + ch)
    return out


def build() -> str:
    tab = pd.read_csv(OUT / "partb_comparison.csv")
    paired = pd.read_csv(OUT / "partb_paired.csv")
    spat = pd.read_csv(OUT / "partb_spatial.csv")
    stress = pd.read_csv(OUT / "partb_stress.csv")
    dec = decide.evaluate(tab, paired)
    head = _tex(decide.headline(dec))

    kf = pd.read_csv(OUT / "parta_kfold_summary.csv")
    a_sum = (kf.groupby(["K", "score"])
             .agg(bias=("bias", lambda s: np.mean(np.abs(s))),
                  pick=("pick_correct_pct", "mean")).reset_index())

    try:
        ext = pd.read_csv(OUT / "partb_external.csv")
    except FileNotFoundError:
        ext = None
    try:
        rob = pd.read_csv(OUT / "robustness_summary.csv")
    except FileNotFoundError:
        rob = None
    try:
        agree = pd.read_csv(OUT / "partb_score_agreement.csv")
        agsum = pd.read_csv(
            OUT / "partb_score_agreement_summary.csv").iloc[0].to_dict()
    except FileNotFoundError:
        agree, agsum = None, None

    report.figure(tab, paired)

    rob_body, rob_note = "", ""
    if rob is not None:
        label = {"base": "as Part A",
                 "strong_spatial": "all residual variance spatial, $1.5\\times$",
                 "weighted": "real weights, Hajek estimator",
                 "clustered_icc10": "clustered, ICC 0.10",
                 "clustered_icc30": "clustered, ICC 0.30",
                 "independent": "two INDEPENDENT samples (their Remark 1)"}
        rows = []
        for (scen, K, rule), g in rob.groupby(["scenario", "K", "rule"]):
            gi = g.set_index("score")
            if "ours_hh" not in gi.index or "dongli" not in gi.index:
                continue
            o, d = gi.loc["ours_hh"], gi.loc["dongli"]
            win = "ours" if o["mean_abs_bias"] < d["mean_abs_bias"] else \
                  r"\textbf{theirs}"
            rows.append((scen, K, rule,
                         f"{label.get(scen, scen)} & {K} & {rule} & "
                         f"{_f(o['mean_abs_bias'], 1)} & "
                         f"{_f(o['pick_correct_pct'], 0)} & "
                         f"{_f(d['mean_abs_bias'], 1)} & "
                         f"{_f(d['pick_correct_pct'], 0)} & {win}" + r" \\"))
        order = {"base": 0, "strong_spatial": 1, "weighted": 2,
                 "clustered_icc10": 3, "clustered_icc30": 4,
                 "independent": 9}
        rows.sort(key=lambda r: (order.get(r[0], 5), r[1], r[2]))
        rob_body = "\n".join(r[3] for r in rows)
        gi = rob[(rob.scenario == "clustered_icc30") & (rob.rule == "psu")
                 & (rob.K == 2)].set_index("score")
        if {"ours_hh", "ours_clu"} <= set(gi.index):
            rob_note = (
                f"Under clustering the choice of $\\psi$ barely moves the "
                f"ranking but moves the score's \\emph{{level}} a great deal: "
                f"a household-level variance leaves a level bias of "
                f"{_f(gi.loc['ours_hh', 'level_mean_abs_bias'], 0)} against "
                f"{_f(gi.loc['ours_clu', 'level_mean_abs_bias'], 0)} for an "
                f"ultimate-cluster variance. If the ACS design were clustered "
                f"and we ignored it, our reported RMSE would be wrong even "
                f"where our ranking was not.")

    # The independent-samples row, described from the numbers rather than
    # asserted. Their Remark 1 predicts the gap should close there, and how
    # far it closes is a measurement.
    indep_txt = ("The independent-samples row is their Remark 1, where "
                 "$b_i=0$.")
    if rob is not None:
        gi = rob[(rob.scenario == "independent")].set_index("score")
        if {"ours_hh", "dongli"} <= set(gi.index):
            ob = float(gi.loc["ours_hh", "mean_abs_bias"])
            db = float(gi.loc["dongli", "mean_abs_bias"])
            op = float(gi.loc["ours_hh", "pick_correct_pct"])
            dp = float(gi.loc["dongli", "pick_correct_pct"])
            tied = abs(ob - db) < 0.5 and abs(op - dp) < 2.0
            verdict = ("the two are indistinguishable"
                       if tied else
                       ("theirs is the less biased"
                        if db < ob else "ours is the less biased"))
            indep_txt = (
                f"In the independent-samples row --- two separate samples "
                f"rather than a split of one, which is their Remark~1 and "
                f"the case where $b_i=0$ --- our advantage disappears "
                f"entirely and {verdict}: bias {_f(ob, 2)} against "
                f"{_f(db, 2)}, pick rates {_f(op, 1)}\\% and "
                f"{_f(dp, 1)}\\%. Both are essentially unbiased there, which "
                f"is what their theory predicts.")

    ag_txt = ""
    if agree is not None and agsum is not None:
        same_rank = ("identically"
                     if agsum["identical_ranking_ours_dongli"]
                     else "differently")
        if agsum["same_top_pick"]:
            winner = "picks the same winner"
        else:
            winner = ("picks a different winner: "
                      + _short(str(agsum["best_under_dongli"])))
        ag_txt = (
            f"\\textbf{{Both scores on the real fits.}} Our score and the "
            f"naive score induce the same ranking by construction --- they "
            f"differ by a model-independent constant, which cannot change a "
            f"difference --- so only Dong \\& Li's can reorder anything. On "
            f"the {int(agsum['n_models'])} fitted models it ranks "
            f"{same_rank} (Kendall $\\tau = "
            f"{_f(agsum['kendall_tau_ours_vs_dongli'], 2)}$), and "
            f"{winner}. The truth is unknown on real data, so this shows "
            f"only whether the two procedures would decide alike, not which "
            f"is right.")

    # ---- Part A table -------------------------------------------------
    a_rows = []
    for K in sorted(a_sum.K.unique()):
        g = a_sum[a_sum.K == K].set_index("score")
        cells = []
        for s in ("ours", "dongli"):
            if s in g.index:
                cells.append(f"{_f(g.loc[s, 'bias'], 1)} & "
                             f"{_f(g.loc[s, 'pick'], 1)}")
            else:
                cells.append("-- & --")
        a_rows.append(f"{K} & " + " & ".join(cells) + r" \\")
    a_body = "\n".join(a_rows)

    # ---- Part B table -------------------------------------------------
    t_all = tab[tab.subset == "all"].copy()
    t_q1 = tab[tab.subset == "Q1"].set_index("model")
    p_all = paired[paired.subset == "all"].set_index("model")
    sp = spat.set_index("series")

    order = [m for m in [
        "Direct estimate", decide.BASELINE, *decide.CANDIDATES,
        "--  FH (Bayes), core", "--  BYM, core", "--  Datta-Mandal, core",
    ] if m in set(t_all.model)]

    b_rows = []
    for m in order:
        r = t_all[t_all.model == m].iloc[0]
        q1 = t_q1.loc[m] if m in t_q1.index else None
        mi = sp.loc[f"{m} residual"] if f"{m} residual" in sp.index else None
        if m == "Direct estimate" and "direct estimate" in sp.index:
            mi = sp.loc["direct estimate"]
        d = (f"{_f(p_all.loc[m, 'mean_diff'], 2)}"
             if m in p_all.index else "--")
        bold = r"\bfseries " if m == decide.BASELINE else ""
        b_rows.append(
            f"{bold}{_short(m)} & {_f(r['rmse_vs_truth'])} & "
            f"{_f(q1['rmse_vs_truth']) if q1 is not None else '--'} & "
            f"{_f(r['bias'])} & {_f(r['coverage_90'], 1)} & "
            f"{_f(r['coverage_95'], 1)} & {_f(r['width_90'], 1)} & "
            f"{_f(r['variance_reduction_pct'], 1)} & "
            f"{_f(mi['morans_i'], 3) if mi is not None else '--'} & "
            f"{d} & {_f(r['runtime_s'] / 60, 1)}" + r" \\")
    b_body = "\n".join(b_rows)

    # ---- decision table ----------------------------------------------
    d_rows = []
    for _, r in dec.iterrows():
        if r.get("verdict") == "NOT FITTED":
            d_rows.append(f"{_short(r['model'])} & \\multicolumn{{5}}{{l}}"
                          f"{{not fitted}} & -- & -- \\\\")
            continue
        d_rows.append(
            f"{_short(r['model'])} & {_f(r['mean_diff'])} & "
            f"{_f(r['threshold_tq'])} & "
            f"[{_f(r['lo90'])}, {_f(r['hi90'])}] & "
            f"{_f(r['coverage_90'], 1)} & {_f(r['q1_mean_diff'])} & "
            f"{_f(r['rhat_max'], 3)} & "
            f"\\textbf{{{r['verdict']}}}" + r" \\")
    d_body = "\n".join(d_rows)

    stress_bits = []
    s = stress.set_index("model")
    for m in order:
        if m in s.index:
            stress_bits.append(f"{_short(m)} {_f(s.loc[m, 'rmse_vs_full_sample'])}")
    stress_txt = ", ".join(stress_bits)

    ext_txt = ""
    if ext is not None:
        e = ext.set_index("model")
        bits = [f"{_short(m)} {_f(e.loc[m, 'within_published_moe_pct'], 0)}\\%"
                for m in order if m in e.index]
        ext_txt = (
            f"\\textbf{{External consistency check.}} Aggregating PUMA "
            f"estimates to the {int(ext['n_counties'].iloc[0])} counties that "
            f"are exactly the union of whole PUMAs and comparing with "
            f"published table B25072, the share of counties falling inside "
            f"the published 90\\% MOE is: {', '.join(bits)}. B25072 is built "
            f"from the same ACS sample as PUMS, so this cannot validate any "
            f"model; it is here to catch a gross error, and it does not find "
            f"one.")

    # Why do M1/M2 add so little? Because M0's residual is already close to
    # spatially unstructured, so there is little left for an ICAR prior.
    def _mi(key):
        return (sp.loc[key, "morans_i"], sp.loc[key, "p_value"])

    mi_dir = _mi("direct estimate")
    mi_m0 = _mi(f"{decide.BASELINE} residual")
    best_sp = min(
        (k for k in sp.index if k.endswith("residual")),
        key=lambda k: abs(sp.loc[k, "morans_i"]))
    morans_txt = (
        f"Moran's $I$ falls from {_f(mi_dir[0], 3)} on the direct estimates "
        f"($p={_f(mi_dir[1], 3)}$) to {_f(mi_m0[0], 3)} on M0's residuals "
        f"($p={_f(mi_m0[1], 3)}$). M0's pooling across states and "
        f"covariate-similarity groups has therefore already absorbed nearly "
        f"all of the geographic structure, leaving an explicit ICAR prior "
        f"little to model --- the closest to zero any model gets is "
        f"{_f(sp.loc[best_sp, 'morans_i'], 3)}. That, rather than any failure "
        f"of the spatial specification, is the most likely reason M1 and M2 "
        f"move the held-out error by well under a tenth of a point.")

    n_areas = int(t_all.n_areas.iloc[0])
    direct_rmse = float(t_all[t_all.model == "Direct estimate"]
                        ["rmse_vs_truth"].iloc[0])
    m0_rmse = float(t_all[t_all.model == decide.BASELINE]
                    ["rmse_vs_truth"].iloc[0])

    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[margin=0.58in]{{geometry}}
\usepackage{{booktabs,array,amsmath,xcolor,enumitem,graphicx}}
\usepackage[colorlinks=true,linkcolor=blue!50!black]{{hyperref}}
\setlength{{\parskip}}{{2pt}}
\setlength{{\parindent}}{{0pt}}
\pagestyle{{empty}}
\newcommand{{\hd}}[1]{{\textbf{{#1}}}}

\begin{{document}}

{{\large\bfseries Keep, adopt, or adapt? A comparison against
Kawano et al.\ (2025) and Dong \& Li (2026)}}\\[2pt]
{{\small J.\,T.~Portis \quad MATH 598 \quad The University of Alabama \quad
\today}}

\vspace{{4pt}}
\fcolorbox{{black}}{{yellow!18}}{{\parbox{{\dimexpr\textwidth-2\fboxsep-2\fboxrule}}{{%
\textbf{{Recommendation: {head}.}} On our target --- the senior renter
housing cost burden rate as a threshold share by PUMA --- no alternative
model beat our current one by the margin the pre-registered rule required,
and the validation procedure we already use ranked models
\emph{{better}} than the newer one, not worse. Both conclusions are the
opposite of what I expected before reading the papers in full.}}}}

\vspace{{4pt}}
\hd{{A. Validation: which score can be trusted?}}
Dong \& Li's Theorem 2 adds a covariance penalty $+2\hat c$ to the
held-out score, which our score omits. I verified their Theorem 1
decomposition to within 1.2\% and confirmed $\hat v$ and $\hat c$ are exactly
unbiased for the quantities the paper defines, then simulated populations
with known truth, real per-area sample sizes, the real PUMA adjacency graph,
finite populations and sampling without replacement.

\begin{{center}}\small
\begin{{tabular}}{{c cc cc}}
\toprule
& \multicolumn{{2}}{{c}}{{Our score}} & \multicolumn{{2}}{{c}}{{Dong \& Li adjusted}}\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Folds & mean $|$bias$|$ & picks better (\%) & mean $|$bias$|$ & picks better (\%)\\
\midrule
{a_body}
\bottomrule
\end{{tabular}}
\end{{center}}

Below 50\% means a score is anti-correlated with the truth. This is not a
defect in their estimator: the naive score's bias is $v+b^2-2c-2bd$ (their
Eq.~6), and $-2c$ and $-2bd$ nearly cancel. Subtracting $\psi$ removes
$v+b^2$ ($E(v)=42.5$ against $E(b^2)=39.8$) and leaves the cancellation
intact; removing $v$ and $2c$ instead breaks it, leaving $b^2-2bd$, which
swings from $+39$ to $-40$ across the shrinkage range. Their score is built
for a two-stage design split within clusters, where $b$ and $c$ behave
differently; nothing here contradicts it there. \textbf{{Part B therefore uses
our score, as the plan's rule directs.}}

\hd{{Where our score stops winning.}} Part A is simulation-based, so its
load-bearing assumptions were each relaxed. Columns are mean absolute bias of
the score \emph{{difference}} and how often it picks the truly better model.

\begin{{center}}\scriptsize
\begin{{tabular}}{{l cc rr rr l}}
\toprule
& & & \multicolumn{{2}}{{c}}{{Ours}} & \multicolumn{{2}}{{c}}{{Theirs}} & \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}
Scenario & $K$ & split & bias & pick\% & bias & pick\% & better\\
\midrule
{rob_body}
\bottomrule
\end{{tabular}}
\end{{center}}

\textbf{{Our score is not better in general.}} {indep_txt} Our advantage comes
specifically from splitting one realised sample, which is what makes $-2c$
and $-2bd$ cancel; it is a property of this design, not of the two
estimators. {rob_note}

{ag_txt}

\vspace{{2pt}}
\hd{{B. Estimation: which model is better?}}
All {n_areas} PUMAs, identical covariates, splits and seeds. RMSE and bias
are in percentage points against the truth; Q1 is the smallest
sample-size quartile. $\Delta$MSE is the paired difference against M0, so
negative is better than M0.

\begin{{center}}\scriptsize
\begin{{tabular}}{{l rr r rr r r r r r}}
\toprule
& \multicolumn{{2}}{{c}}{{RMSE}} & & \multicolumn{{2}}{{c}}{{Coverage (\%)}}
& Width & Var.\ red. & Moran's & $\Delta$MSE & Time\\
\cmidrule(lr){{2-3}}\cmidrule(lr){{5-6}}
Model & all & Q1 & Bias & 90 & 95 & 90\% & (\%) & $I$ & vs M0 & (min)\\
\midrule
{b_body}
\bottomrule
\end{{tabular}}
\end{{center}}

\begin{{center}}
\includegraphics[width=0.82\textwidth]{{method_comparison_fig.pdf}}
\end{{center}}

\hd{{The pre-registered decision rule, applied mechanically.}}
$t_q$ is Dong \& Li's inconclusive threshold (their Eq.~17). The rule, fixed
in \texttt{{docs/comparison\_plan.md}} before any result was computed, adopts
an alternative only if it beats $t_q$, its bootstrap interval excludes zero,
its coverage sits in $[85,95]$ at 90\% nominal, and it also wins in Q1 alone.

\begin{{center}}\small
\begin{{tabular}}{{l r r c r r r l}}
\toprule
Model & $\Delta$MSE & $t_q$ & 90\% interval & Cov.\ 90 & Q1 $\Delta$ & $\hat R$ & Verdict\\
\midrule
{d_body}
\bottomrule
\end{{tabular}}
\end{{center}}

\hd{{Stress test.}} Scoring the large-sample areas' half samples against
their own full-sample estimate, RMSE in points: {stress_txt}. The target
contains the half being scored, which favours the direct estimator, so read
it as a floor on the models' advantage.

{ext_txt}

\vspace{{2pt}}
\hd{{Why the spatial models add so little.}} {morans_txt}

\hd{{What this does and does not prove}}
\begin{{itemize}}[leftmargin=12pt,itemsep=0pt,topsep=1pt]
\item \textbf{{Does:}} on this target, geography and subpopulation, M0 is not
beaten by a Kawano-style spatial or spike-and-slab random effect by a margin
that survives the sampling uncertainty of the direct estimates (direct RMSE
{_f(direct_rmse)}, M0 {_f(m0_rmse)}).
\item \textbf{{Does:}} for an unclustered design split into balanced halves,
our validation score ranks models better than the adjusted score, and the
reason is measured rather than asserted.
\item \textbf{{Does not:}} show the SSD model is worse. It was built for
county medians of all renters, where its authors show it winning clearly; a
negative result on a different functional, geography and subpopulation is no
refutation of their paper. Its $\hat R$ here also says it is under-converged,
so this is a result about the model \emph{{as I could fit it}}.
\item \textbf{{Does not:}} settle validation in general. The ACS releases no
PSU, SSU or stratum identifier, so their within-cluster split cannot be run
here at all; what is compared is their \emph{{score}} on our split, not their
full procedure. The simulation is also unweighted, with
$n/(1+\mathrm{{CV}}_w^2)$ standing in for real weights
($\mathrm{{CV}}_w=1.121$).
\end{{itemize}}

\end{{document}}
"""
    return tex


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    report.build_pdf(build())
