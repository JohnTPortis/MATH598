# Methods note: housing cost burden among senior renter households

*MATH 598. The canonical reference for definitions, weights, exclusions, how
uncertainty is measured, how the area characteristics are built, and how the
models are fitted and validated. Results live in the other documents; this one
says what was done and why.*

## Document map

| Document | Contents |
|---|---|
| This note | Definitions, sources, construction, conventions |
| `estimates_and_uncertainty.md` | National, state and PUMA estimates with MOEs; income sensitivity; the county MOE check |
| `area_factors.md` | The 17 area characteristics and how each correlates with burden |
| `reliability.md` | How the reliability of 0.524 was derived, its assumptions and sensitivity |
| `model_comparison.md` | The candidate models, their held-out comparison and diagnostics |
| `model_outline.md` | The original written model proposal |

## Data

American Community Survey Public Use Microdata Sample (ACS PUMS), 2020–2024
5-year file. Three sources are read, none ever extracted from its zip:

| File | Size | Used for |
|---|---|---|
| `csv_hal.zip` | 70 MB | The Alabama pipeline |
| `csv_hus.zip` | 953 MB (4.25 GB unzipped) | National housing records (7,733,940) and all area characteristics |
| `csv_pus.zip` | 2.27 GB (10.45 GB unzipped) | Person records (16,095,728) for the Social Security measures |

Estimates cover the 50 states and DC; Puerto Rico is excluded. Geography is
the 2020 PUMA definitions throughout, and the crosswalk vintage matches.

Two covariates come from outside PUMS: 2024 county presidential results, and
the TIGER 2023 national coastline.

## Who is counted

A **senior renter household** is an occupied housing unit meeting all three
conditions:

| Condition | PUMS rule |
|---|---|
| A housing unit, not group quarters | `TYPEHUGQ = 1` |
| Rented for cash rent | `TEN = 3` |
| Householder aged 65 or older | `HHLDRAGEP >= 65` |

Excluded: group quarters, vacant units, owner-occupied units (`TEN` = 1 or 2),
and units occupied without payment of rent (`TEN` = 4).

## Burden measure

Burden is gross rent as a percentage of household income (`GRPIP`), as computed
by the Census Bureau. Gross rent is contract rent plus utilities and fuels.

- **Cost burdened:** `GRPIP >= 30`
- **Severely burdened:** `GRPIP >= 50`

`GRPIP` is top-coded at 101 ("101 percent or more"). Top-coded households count
as both burdened and severely burdened; their true ratio is unknown.

## Households with no income

The ACS Subject Definitions state that "units occupied by households that
reported no income or a net loss comprise the category 'Not computed.'" These
households have no rent-to-income ratio. Three quantities are reported:

1. **Primary rate.** Burdened households divided by senior renter households
   *with a computable ratio*.
2. **Nonpositive-income share.** Households reporting income of $0 or less,
   divided by *all* senior renter households. Reported alongside the primary
   rate, not folded into it.
3. **Sensitivity rate.** Treats nonpositive-income households paying rent as
   burdened (and as severely burdened). Numerator and denominator both add
   those households. All 5,744 sampled nonpositive-income households pay a
   positive gross rent.

Three households nationally have no ratio despite positive income. They are
excluded from every rate.

## Weights

Point estimates use the housing weight `WGTP`. Every rate is a ratio of
weighted totals. Person-level measures use `PWGTP`. Area characteristics are
weighted the same way; none is an unweighted count of records.

## Uncertainty of the direct estimates

Standard errors use the successive difference replicate (SDR) method with the
80 housing replicate weights, following the Census *2020–2024 ACS PUMS Accuracy
of the Data*:

$$SE(\hat X) = \sqrt{\frac{4}{80}\sum_{r=1}^{80}(\hat X_r - \hat X)^2}$$

Each replicate estimate $\hat X_r$ repeats the full calculation with `WGTPr`,
numerator and denominator alike. The 90% margin of error is $1.645 \times SE$.
Intervals are clipped to [0, 100]. The difference between the primary and
sensitivity rates is computed replicate by replicate, so its SE accounts for
the correlation between the two rates.

**Reliability flag.** Each rate is flagged as follows:

| Flag | Rule |
|---|---|
| Imprecise | MOE over 10 points, or coefficient of variation over 30% |
| Use with caution | MOE over 5 points, or CV over 15% |
| Reliable | Otherwise |

Estimates of exactly 0% or 100% are marked imprecise, because SDR standard
errors are not valid there. The points rule catches rates near 50% that CV
alone would pass. The CV rule catches small shares that a points rule would
pass. These cut-offs are a working convention, not a Census standard.

**Two limits on these standard errors:**

- Per the Census accuracy document, they exclude error from imputed values, so
  they are a lower bound on total error. Imputation is heavy here: 46% of
  household incomes among Alabama senior renters are allocated.
- PUMS is a subsample of the full ACS, so its MOEs run larger than those in
  published tables. At the state level the median ratio is 1.34.

## Area characteristics

17 characteristics of each PUMA, used as candidate covariates. Two principles
govern all of them.

**Computed over all households, never over senior renters.** Burden *is* rent
divided by income for senior renter households, so a covariate built from that
same subpopulation would recover an identity rather than a relationship. Every
characteristic below describes the whole PUMA — all 129.2 million occupied
housing units nationally — or, for the Social Security measures, all people
aged 65 and over including owners.

**Density, not population.** PUMAs are drawn to hold roughly equal population,
so headcount is nearly constant by construction and carries no signal. Density
against TIGER land area does vary, over five orders of magnitude.

| Characteristic | Column | Construction |
|---|---|---|
| Population density | `density_per_sq_mi` | People per square mile, against TIGER `ALAND`. Enters as log10: it spans five orders of magnitude. |
| Median household income | `median_hh_income` | Median household income over all occupied units, ADJINC-adjusted. |
| Median householder age | `median_householder_age` | Median householder age over all occupied units. |
| Households headed by someone 65+ | `share_hh_65plus_pct` | Share of households headed by someone 65 or older. |
| Rent as a share of income | `rent_income_ratio_pct` | Median gross rent x 12 over median household income. The literature's standard area-level affordability measure. |
| Republican vote share | `rep_vote_share_pct` | 2024 county presidential results, two-party Republican share, allocated to PUMAs by tract count. |
| Distance to the coast | `coast_distance_km` | Kilometres from the PUMA's interior point to the nearest TIGER coastline, in an equal-area projection. |
| Rental vacancy rate | `rental_vacancy_pct` | Units for rent over the whole rental stock (rented plus vacant-for-rent). |
| Seniors living alone | `senior_alone_pct` | One-person households among those headed by someone 65 or older. |
| Households under $35,000 | `low_income_pct` | Share of households under $35,000 in 2024 dollars. |
| Income inequality (80/20) | `income_p80_p20` | 80th percentile of household income over the 20th. |
| Senior income vs the area | `senior_income_ratio` | Median income of households headed by 65+, over median income of all households. |
| Housing built since 2010 | `new_housing_pct` | Share of units built since 2010. A revealed stand-in for supply elasticity, not the construct itself. |
| Households receiving SNAP | `snap_pct` | Share of households receiving SNAP. Stands in for subsidised-housing counts, which HUD does not serve programmatically. |
| Senior income from Social Security | `ss_income_share_pct` | Total Social Security income over total personal income among people 65+, from the person file. |
| Seniors mainly on Social Security | `ss_dependent_pct` | Share of people 65+ drawing at least 90% of personal income from Social Security. |
| Renters who moved in recently | `recent_mover_pct` | Share of renter households that moved in within four years. |

Medians and percentiles are weighted. Income is ADJINC-adjusted and rent
ADJHSG-adjusted, each applied per record because the adjustment factor varies
by survey year inside a 5-year file. Ratios of two amounts on the same record
need no adjustment, because it cancels.

### Covariates from outside PUMS

**Republican vote share.** 2024 county presidential results, two-party share.
Counties and PUMAs do not nest, so county results are allocated through the
Census tract-to-PUMA relationship file, weighted by tract count. The file
carries no population; tracts are drawn to hold roughly 4,000 people, which
makes a tract count a reasonable proxy but not an exact one. This is the main
limitation of that covariate.

Two states have no PUMA-level vote share, 30 PUMAs in total:

- **Alaska** reports by house district (codes 02001–02040), not borough. Three
  real borough codes fall inside that range, so a plain join silently matched
  them to unrelated districts. The state is dropped from the PUMA allocation
  rather than carrying wrong values. Its statewide total remains valid, because
  summing every district gives the state, and the state map uses it.
- **Connecticut** reports by the 2022 planning regions (09110–09190) while the
  2020 relationship file uses the old counties (09001–09015). The code sets do
  not intersect at all, so unlike Alaska nothing was wrong, only absent.

**Distance to the coast.** From each PUMA's interior point — not its centroid,
which can fall outside a concave or island shape — to the nearest TIGER
coastline, measured in an equal-area projection chosen per region: Conus Albers
for the lower 48, and Alaska's and Hawaii's own projections for those.

**What could not be obtained.** HUD's Picture of Subsidized Households is not
fetchable: the endpoints return HTTP 202 with an empty body and the HUD API
requires a key, which this project avoids by design. SNAP receipt stands in.
Published supply-elasticity indices (Saiz, WRLURI) exist only at metro level
and have no PUMA crosswalk here; the share of units built since 2010 stands in
and is a poor substitute, correlating *positively* with burden because supply
responds where demand is high.

## Reliability, and correcting correlations for noise

The direct estimates are noisy, so the spread between PUMAs is wider than the
spread of the underlying rates. With sampling error independent of the true
rate, variances add, and

    reliability = 1 - mean(psi) / Var(y) = 0.524

The observed SD between PUMAs is 8.69 points, the mean
sampling SE 6.00, implying a true SD of
6.30. **About half the apparent variation between PUMAs is
real.**

Random error in the outcome attenuates every correlation toward zero, so each
is reported raw and divided by the square root of the reliability. Full
derivation, the six assumptions this rests on, the bootstrap interval
(0.500 to 0.547) and the sensitivity
analysis are in `reliability.md`.

**An R-squared is a share of the observed variance** unless stated otherwise.
Dividing by the reliability rescales it to the true between-area variance and
inherits every one of those assumptions, so both are reported and the observed
figure is the default.

## Area-level models

Fay-Herriot, chosen because the sampling variance of every direct estimate is
already known from the replicate weights:

    y_a = x_a' beta + u_a + e_a,   u_a ~ N(0, sigma_u^2),   e_a ~ N(0, psi_a)

beta is estimated by generalised least squares weighted by the inverse of
`sigma_u^2 + psi_a`, and `sigma_u^2` by REML. The predictor is a weighted
average of each area's direct estimate and the regression line, with weight
`gamma_a = sigma_u^2 / (sigma_u^2 + psi_a)`. Mean squared error follows the
Prasad-Rao decomposition.

**Covariate selection.** One measure per group of correlated factors, chosen so
the advisor's question — what happens to the Social Security association once
income and density are accounted for — could be answered. All standardised, so
a coefficient is points of burden per standard deviation. All VIFs under 2.8.

**Similarity groups.** k-means on six standardised covariates, using covariates
only and never the burden rate, so grouping leaks nothing about the outcome.
The headline comparison fixes the group count at 12 rather than the tuned
optimum, so it is not flattered against the state model; the tuning curve is
reported separately.

**Interpretation is associational throughout.** No result here supports a
causal reading, and the Social Security coefficient in particular is not
separately identified from income and density.

## Validation

Holding out whole areas does not work for a shrinkage estimator: without an
area's own estimate there is nothing for `gamma_a` to weight, and the
comparison silently collapses to the covariate-only model.

Instead the households in each PUMA are split into two disjoint halves by
hashing `SERIALNO` — hashing rather than alternating rows, because the file is
sorted geographically and the ACS samples systematically, so adjacent records
are not exchangeable. Models are fitted on half A and scored against half B.
Because the halves are independent,

    E[(theta_hat - y_B)^2] = E[(theta_hat - theta)^2] + psi_B

so subtracting the known mean `psi_B` converts a score against a noisy target
into an estimate of error against the truth. The direct estimator falls out of
the same identity with no special case.

**One calibration is applied.** Replicate weights are built for the full
sample; on a random half they do not capture the variance the split adds. The
halves check this themselves, since `E[(y_A - y_B)^2] = psi_A + psi_B` exactly:
the observed left side is 1.18x the stated right side, so both are scaled by
that factor. Without it every model scored worse and the shrinkage was badly
over-weighted.

**Spatial diagnostics.** Moran's I on eight nearest neighbours on the sphere,
with a permutation p-value. Clustering falls from +0.299 in
the direct estimates to +0.158 in the covariate residuals
(p = 0.001), so structure remains for a spatial term to use.

Validation is run on half-samples, which roughly doubles `psi`, so every model
would do better at full sample size. The ranking is fair; the absolute figures
are pessimistic. Best model: 3.94 points typical error
against 9.02 for the direct estimate.

## Checks on the calculation

Each of these stops the run if it fails:

- **Alabama cross-check, burden.** The national run recomputes Alabama from
  `csv_hus` and must match the Alabama pipeline's Parquet to 1e-9 on sample
  size, weighted households, both burden rates, the zero-income count, and the
  standard errors of all three rates.
- **Alabama cross-check, covariates.** The covariate stage recomputes Alabama's
  39 PUMAs from the small Alabama file and must match the national stream
  exactly on population, households, median income and median householder age.
  Negative-tested: it fails on a $1 discrepancy.
- **Two independent computations** of every rate must agree to 1e-9.
- **The PUMA table must add back up** to every state.
- **PUMA boundaries and figures must match 1:1**, in both map builds.
- **Independent reproduction.** The SDR code reproduces a separate
  per-replicate loop over the Alabama pipeline's own replicate weights exactly.
- **Agreement with published tables.** For all 51 states, the gap between the
  PUMS burden rate and published ACS table B25072 is within the two estimates'
  combined margin of error. The largest gap is 0.82 of it.
