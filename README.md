# Housing cost burden among senior renter households

Code behind the MATH 598 project report (`paper/main.pdf`). It downloads ACS
PUMS microdata, estimates senior renter cost burden for every Public Use
Microdata Area in the country with a Fay–Herriot model, and generates every
number the paper quotes.

John Portis · <jtportis@crimson.ua.edu>

## What you need

- **No API key.** Every source is a public anonymous HTTPS download. Nothing
  here needs a login or a token.
- An internet connection on the first run. Downloads are cached under
  `data/raw/`, so reruns are offline.
- About 25 GB of free disk. The national housing file is 953 MB and the person
  file 2.27 GB; both are streamed in chunks and never extracted, because
  unzipped they are 4.25 GB and 10.45 GB.

```
conda env create -f environment.yml
conda activate math598-hcb
```

## How to run

In this order. Each stage reads what the ones before it wrote.

```
python run_pipeline.py        # Alabama microdata -> parquet, missing-data audit, PUMA/county crosswalk
python run_national.py        # 50 states + DC: state and PUMA rates with replicate-weight margins
python run_factors.py         # the area characteristics
python run_models.py          # reliability, Fay–Herriot fits, held-out comparison
python -m src.estimates       # the deliverable: per-PUMA estimates, both outcomes
python -m src.residual        # the residual income measure
python -m src.paper_figures   # the paper's two figures
python -m methodcmp.run       # the estimator comparison of Appendix C (hours)
```

`methodcmp.run` also writes `methodcmp/outputs/partb_ctx.pkl`, the fitted
models themselves. That file is too run-specific to commit, and
`make_comparison_numbers.py` needs it for a handful of Appendix C figures, so
regenerating `paper/comparison_results.tex` requires the full run above. The
generator checks the pickle covers the same areas as the committed results and
refuses to write anything if it does not, rather than quietly producing wrong
numbers from someone else's run.

Then regenerate the paper's numbers:

```
python make_paper_numbers.py       # -> paper/results.tex             (\R*  macros)
python make_comparison_numbers.py  # -> paper/comparison_results.tex  (\RC* macros)
python make_policy_numbers.py      # -> paper/policy_results.tex      (\RE* macros)
python make_residual_numbers.py    # -> paper/residual_results.tex    (\RD* macros)
```

**No number is typed into `paper/main.tex`.** Every figure in the prose is a
macro from those four files, each generated from `outputs/`, so the paper
cannot go stale when the pipeline is re-run.

## Reading the results without running anything

`outputs/` is committed, so any number in the paper can be checked directly.

| File | What it holds |
|---|---|
| `outputs/national/puma_model_estimates.csv` | the deliverable: one row per PUMA, direct and model-based estimates with margins and reliability flags |
| `outputs/national/puma_summary_all_states.csv` | direct PUMA estimates with replicate-weight margins |
| `outputs/national/state_summary.csv`, `us_summary.csv` | state and national rates |
| `outputs/national/residual_*.csv` | the second outcome and the two-measure comparison |
| `outputs/national/model_comparison.csv`, `model_coefficients.csv` | the held-out comparison and the fitted coefficients |
| `methodcmp/outputs/partb_*.csv` | Appendix C |

## Layout

```
src/        pipeline stages: download, clean, audit, national stream,
            covariates, reliability, models, estimates, residual, figures
methodcmp/  the estimator comparison reported in Appendix C
paper/      main.tex, references.bib and the four generated macro files
outputs/    the results every number in the paper comes from
```

## Notes on the data

- ACS PUMS **2020–2024 5-year**, 2020 PUMA definitions, Puerto Rico excluded.
- This vintage names the state column `STATE`, not `ST`; `src/config.py`
  handles both through an alias map.
- `ADJHSG` and `ADJINC` are stored as 7-digit integers and are divided by
  1,000,000 before use. `HINCP` is annual income but `GRNTP` is *monthly*
  rent, so annual rent is `12 × GRNTP`.
- Standard errors use successive difference replication over the 80 replicate
  weights, and every rate carries a 90% margin of error.
- **The Alabama cross-checks are load-bearing.** `run_national.py` and
  `src/residual.py` each recompute Alabama from the national stream and raise
  unless it reproduces the Alabama pipeline's parquet exactly, so run
  `run_pipeline.py` first.
- Every association reported is descriptive. Nothing here supports a causal
  reading.
