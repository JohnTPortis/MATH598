"""Assemble the area-level inputs, reading the existing pipeline's outputs.

Reads only; writes nothing outside methodcmp/outputs. The national pipeline
must have been run first, which it has -- these files are committed outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import models as M

log = logging.getLogger("methodcmp.data")

ROOT = Path(__file__).resolve().parent.parent
NAT = ROOT / "outputs" / "national"
OUT = Path(__file__).resolve().parent / "outputs"

KEY = ["state_fips", "PUMA"]
DTY = {"state_fips": str, "PUMA": str}


def load_areas() -> pd.DataFrame:
    """Half-sample estimates, covariates and centroids for every PUMA."""
    half = pd.read_csv(NAT / "puma_half_samples.csv", dtype=DTY)
    cov = pd.read_csv(NAT / "puma_covariates.csv", dtype=DTY)
    cen = pd.read_csv(NAT / "puma_centroids.csv", dtype=DTY)
    full = pd.read_csv(NAT / "puma_summary_all_states.csv", dtype=DTY)
    per = pd.read_csv(NAT / "puma_person.csv", dtype=DTY)
    ext = pd.read_csv(NAT / "puma_external.csv", dtype=DTY)

    df = (half
          .merge(cov, on=KEY, how="inner", validate="1:1")
          .merge(cen, on=KEY, how="inner", validate="1:1")
          .merge(per, on=KEY, how="left", validate="1:1")
          .merge(ext, on=KEY, how="left", validate="1:1")
          .merge(full[KEY + ["burden_rate_pct", "burden_se", "n_measurable",
                             "wgt_measurable", "state_abbr"]],
                 on=KEY, how="inner", validate="1:1"))

    # Sampling variance of the FULL-sample direct estimate, which the
    # area-level models take as known. src.models derives it the same way.
    df["n"] = df["n0"] + df["n1"]
    df = df.sort_values(KEY).reset_index(drop=True)
    log.info("Loaded %d areas with half samples, covariates and centroids",
             len(df))
    return df


def full_sample_psi(df: pd.DataFrame, k: float | None = None) -> np.ndarray:
    """Full-sample sampling variance, straight from the pipeline's own SDR.

    **The half-sample calibration factor k must NOT be applied here.** k = 1.18
    exists because the replicate weights are built for the full sample and so
    miss the variance a random half adds; on the full sample they are doing
    exactly the job they were built for. Applying k anyway inflated this by
    17%, which biased every full-sample fit toward more shrinkage. `k` is
    accepted and ignored so that a caller passing it cannot silently
    reintroduce the error.

    Cross-checked against the halves: two halves each with variance about
    2*psi_full give E[(yA-yB)^2] = psi_A + psi_B, so (psi_0 + psi_1)/4 should
    recover psi_full, and it does -- mean ratio 0.988, median 0.976 against
    the SDR values. `derived_full_sample_psi` keeps that check available.
    """
    return (df["burden_se"].to_numpy() ** 2).astype(float)


def derived_full_sample_psi(df: pd.DataFrame) -> np.ndarray:
    """psi_full implied by the two halves, for cross-checking the SDR value."""
    return (df["psi0"].to_numpy() + df["psi1"].to_numpy()) / 4.0


def design_matrix(df: pd.DataFrame, which: str) -> tuple[np.ndarray, list[str]]:
    """The covariate matrix. `core` is the four-covariate set; `full` adds the
    state and similarity-group dummies, which is M0's mean structure."""
    X, names = M.design(df, M.CORE_COVARIATES)
    if which == "core":
        return X, names
    if which != "full":
        raise ValueError(which)
    S = M._state_dummies(df.state_fips)
    G = M._group_dummies(M.similarity_groups(df, M.DEFAULT_N_GROUPS))
    return (np.column_stack([X, S, G]),
            names + ["state effects", "similarity groups"])


def size_quartiles(n: np.ndarray) -> np.ndarray:
    """Label areas Q1..Q4 by sample size, Q1 being the smallest."""
    q = np.quantile(n, [0.25, 0.50, 0.75])
    return np.array([f"Q{1 + int(np.searchsorted(q, v, side='right'))}"
                     for v in n])


def toy_areas(df: pd.DataFrame, n_areas: int, seed: int) -> pd.DataFrame:
    """A representative subset for the quick pass, spread across sizes."""
    rng = np.random.default_rng(seed)
    lab = size_quartiles(df["n"].to_numpy())
    take = []
    per = n_areas // 4
    for q in ("Q1", "Q2", "Q3", "Q4"):
        idx = np.flatnonzero(lab == q)
        take.append(rng.choice(idx, size=min(per, len(idx)), replace=False))
    return df.iloc[np.sort(np.concatenate(take))].reset_index(drop=True)


def attempt_log(record: dict) -> None:
    """Append one attempted model or specification, success or failure."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "attempt_log.csv"
    row = pd.DataFrame([record])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
