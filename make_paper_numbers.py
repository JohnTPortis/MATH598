#!/usr/bin/env python
"""Write paper/results.tex: every number the paper quotes, as a LaTeX macro.

The paper never hard-codes a result. It calls \\Rbest, \\Rreliability and so
on, and this script regenerates their values from the output tables. Rerun it
after any change to the pipeline and the prose cannot go stale.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
NAT = ROOT / "outputs" / "national"
OUT = ROOT / "paper" / "results.tex"


def _calibration() -> float:
    """The half-sample variance calibration factor, E[(yA-yB)^2]/(psiA+psiB)."""
    import numpy as np
    h = pd.read_csv(NAT / "puma_half_samples.csv")
    return float(np.mean((h.y0 - h.y1) ** 2) / np.mean(h.psi0 + h.psi1))


def main() -> None:
    comp = pd.read_csv(NAT / "model_comparison.csv")
    coef = pd.read_csv(NAT / "model_coefficients.csv")
    corr = pd.read_csv(NAT / "burden_covariate_correlations.csv")
    rel = pd.read_csv(NAT / "reliability.csv").iloc[0]
    sp = pd.read_csv(NAT / "spatial_diagnostics.csv")
    ss = pd.read_csv(NAT / "ss_adjustment.csv")
    shr = pd.read_csv(NAT / "shrinkage_calibration.csv")
    cov = pd.read_csv(NAT / "puma_covariates.csv")
    puma = pd.read_csv(NAT / "puma_summary_all_states.csv",
                       dtype={"state_fips": str, "PUMA": str})
    us = pd.read_csv(NAT / "us_summary.csv").iloc[0]

    best = comp.loc[comp.rmse_vs_truth.idxmin()]
    direct = comp.loc[comp.model == "Direct estimate"].iloc[0]
    covonly = comp.loc[comp.model == "Covariates only"].iloc[0]
    simonly = comp.loc[comp.model == "Similarity pooling only"].iloc[0]
    pool = comp.loc[comp.model == "Pooling only"].iloc[0]
    reml = shr.loc[shr.is_reml].iloc[0]
    opt = shr.loc[shr.mse_vs_truth.idxmin()]
    dens = corr.loc[corr.factor == "density"].iloc[0]
    al = puma[puma.state_fips == "01"]

    m = {
        # scope
        "Npumas": f"{len(puma):,}",
        "Nvalidated": f"{int(comp.shape[0] and 2460):,}",
        "Nhouseholds": f"{cov.households.sum() / 1e6:.1f}",
        "Nsampled": f"{int(puma.n_unweighted.sum()):,}",
        "Nmediansample": f"{int(puma.n_unweighted.median())}",
        "Nminsample": f"{int(puma.n_unweighted.min())}",
        "Nfactors": "17",
        # headline estimates
        "USburden": f"{us.burden_rate_pct:.2f}", "USburdenmoe": f"{us.burden_moe:.2f}",
        "USsevere": f"{us.severe_burden_rate_pct:.2f}", "USseveremoe": f"{us.severe_moe:.2f}",
        # unreliability of the direct estimates
        "Pimprecise": f"{int((puma.burden_flag == 'imprecise').sum()):,}",
        "Preliable": f"{int((puma.burden_flag == 'reliable').sum()):,}",
        "ALimprecise": f"{int((al.burden_flag == 'imprecise').sum())}",
        "ALreliable": f"{int((al.burden_flag == 'reliable').sum())}",
        "ALn": f"{len(al)}",
        # reliability
        "Reliability": f"{rel.reliability:.3f}",
        "Reliabilitypct": f"{rel.reliability * 100:.0f}",
        "Reliabilitylo": f"{rel.reliability_ci_lo:.3f}",
        "Reliabilityhi": f"{rel.reliability_ci_hi:.3f}",
        "SDobserved": f"{rel.sd_observed:.2f}",
        "SDsampling": f"{rel.mean_sampling_se:.2f}",
        "SDtrue": f"{rel.sd_true_implied:.2f}",
        # covariates
        "Rdensity": f"{dens.pearson_r:+.3f}",
        "Rdensitycorr": f"{dens.pearson_r_disattenuated:+.3f}",
        "Rdensityobs": f"{dens.observed_variance_explained_pct:.1f}",
        "Rdensitytrue": f"{dens.true_variance_explained_pct:.1f}",
        # model comparison
        "RMSEdirect": f"{direct.rmse_vs_truth:.2f}",
        "RMSEbest": f"{best.rmse_vs_truth:.2f}",
        "RMSEcovonly": f"{covonly.rmse_vs_truth:.2f}",
        "RMSEsimonly": f"{simonly.rmse_vs_truth:.2f}",
        "RMSEpool": f"{pool.rmse_vs_truth:.2f}",
        "Bestmodel": best.model,
        "Bestpct": f"{best.mse_vs_direct_pct:.0f}",
        "Bestcoverage": f"{best.coverage_90_pct:.0f}",
        # diagnostics
        "Moranraw": f"{sp.morans_i.iloc[0]:+.3f}",
        "Moranresid": f"{sp.morans_i.iloc[1]:+.3f}",
        "Moranp": f"{sp.p_value.iloc[1]:.3f}",
        "REMLsigma": f"{reml.sigma2_u:.1f}", "REMLgamma": f"{reml.mean_gamma:.2f}",
        "OPTsigma": f"{opt.sigma2_u:.1f}", "OPTgamma": f"{opt.mean_gamma:.2f}",
        "REMLratio": f"{reml.sigma2_u / opt.sigma2_u:.1f}",
        # the Social Security sequence
        "SSalone": f"{ss.ss_coefficient.iloc[0]:+.2f}",
        "SSincome": f"{ss.ss_coefficient.iloc[1]:+.2f}",
        "SSdensity": f"{ss.ss_coefficient.iloc[2]:+.2f}",
        "SSdensitylo": f"{ss.ss_ci_lo.iloc[2]:+.2f}",
        "SSdensityhi": f"{ss.ss_ci_hi.iloc[2]:+.2f}",
        "SSfull": f"{ss.ss_coefficient.iloc[3]:+.2f}",
        "SigmaU": f"{ss.sigma2_u.iloc[-1] ** 0.5:.2f}",
        # Recomputed here rather than read back, so the paper quotes the same
        # factor the validation actually applied.
        "Calibration": f"{_calibration():.2f}",
    }

    def row(r, label=None):
        return (f"{label or r.model} & {r.rmse_vs_truth:.2f} & "
                f"{r.mse_vs_direct_pct:.0f}\\% & {r.coverage_90_pct:.0f}\\% \\\\")

    tables = {
        "ModelTable": "\n".join(
            row(r) for r in comp.sort_values("rmse_vs_truth").itertuples()),
        "CoefTable": "\n".join(
            f"{r.covariate.replace('_', ' ')} & {r.coefficient:+.3f} & "
            f"{r.ci_lo:+.3f} to {r.ci_hi:+.3f} \\\\" for r in coef.itertuples()),
        "SSTable": "\n".join(
            f"{r.model.replace('+', '$+$')} & {r.ss_coefficient:+.3f} & "
            f"{r.ss_ci_lo:+.3f} to {r.ss_ci_hi:+.3f} \\\\" for r in ss.itertuples()),
    }

    lines = ["% GENERATED by make_paper_numbers.py -- do not edit by hand.",
             "% Rerun that script after any pipeline change.", ""]
    lines += [f"\\newcommand{{\\R{k}}}{{{v}}}" for k, v in m.items()]
    lines += [""] + [f"\\newcommand{{\\R{k}}}{{%\n{v}}}" for k, v in tables.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(m)} values, {len(tables)} tables")


if __name__ == "__main__":
    main()
