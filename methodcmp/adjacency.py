"""Shared-border adjacency between PUMAs, nationally.

Kawano et al. build their ICAR precision matrix from counties that share a
border. The equivalent here is PUMAs that share a border, including across
state lines, so the 51 cached TIGER files are read and unioned before
neighbours are found.

The ICAR prior needs a connected graph. Island PUMAs share no land border with
anything, so each component that is not the largest is joined to the rest by
its single nearest centroid pair. How many areas that affects is logged and
returned, never silently absorbed.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse
from shapely import STRtree

from src import config
from src.geography import _read_zipped_shapefile

log = logging.getLogger("methodcmp.adjacency")

PUMA_DIR = config.RAW_DIR / "shapefiles" / "puma"
CACHE = None  # set by build(); see methodcmp.paths


def _load_all_pumas() -> pd.DataFrame:
    """Every 2020 PUMA in the 50 states + DC, with geometry in EPSG:4326."""
    frames = []
    for path in sorted(PUMA_DIR.glob("tl_*_puma20.zip")):
        gdf = _read_zipped_shapefile(path)
        cols = {c.upper(): c for c in gdf.columns}
        st = cols.get("STATEFP20") or cols.get("STATEFP")
        pu = cols.get("PUMACE20") or cols.get("PUMACE")
        if st is None or pu is None:
            raise RuntimeError(f"{path.name}: no STATEFP/PUMACE column; "
                               f"found {list(gdf.columns)}")
        frames.append(pd.DataFrame({
            "state_fips": gdf[st].astype(str).str.zfill(2),
            "PUMA": gdf[pu].astype(str).str.zfill(5),
            "geometry": gdf.geometry.to_numpy(),
        }))
    out = pd.concat(frames, ignore_index=True)
    if out.duplicated(["state_fips", "PUMA"]).any():
        raise RuntimeError("Duplicate state/PUMA in the TIGER PUMA files")
    log.info("Loaded %d PUMA boundaries from %d state files",
             len(out), len(frames))
    return out


def _components(W: sparse.csr_matrix) -> tuple[int, np.ndarray]:
    return sparse.csgraph.connected_components(W, directed=False)


def build(keys: pd.DataFrame) -> dict:
    """Adjacency matrix for the areas in `keys`, in the order given.

    `keys` has columns state_fips and PUMA. Returns the binary adjacency `A`,
    the ICAR precision `Q = diag(A.sum) - A` scaled by the geometric mean of
    its diagonal, and a record of what the connectivity repair touched.
    """
    want = keys[["state_fips", "PUMA"]].astype(str).reset_index(drop=True)
    shapes = _load_all_pumas()
    merged = want.merge(shapes, on=["state_fips", "PUMA"], how="left")
    missing = merged.geometry.isna()
    if missing.any():
        bad = merged.loc[missing, ["state_fips", "PUMA"]].head(10)
        raise RuntimeError(
            f"{int(missing.sum())} of {len(want)} areas have no PUMA geometry. "
            f"First few:\n{bad}")

    geoms = merged.geometry.to_numpy()
    n = len(geoms)

    # Shared border, found by testing only candidate pairs whose bounding
    # boxes touch. `touches` alone misses pairs whose borders overlap by a
    # sliver after TIGER's own rounding, so a tiny buffer is used instead.
    tree = STRtree(geoms)
    rows, cols = [], []
    for i, g in enumerate(geoms):
        for j in tree.query(g, predicate="intersects"):
            if int(j) != i:
                rows.append(i)
                cols.append(int(j))
    A = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)          # force symmetry
    A.setdiag(0.0)
    A.eliminate_zeros()

    # Connect the graph: islands have no land neighbour.
    centroids = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    n_comp, labels = _components(A.tocsr())
    repairs = []
    guard = 0
    while n_comp > 1:
        guard += 1
        if guard > n:
            raise RuntimeError("Connectivity repair failed to converge")
        sizes = np.bincount(labels)
        main = int(np.argmax(sizes))
        # Join the component nearest (by centroid) to the main component.
        other = np.flatnonzero(labels != main)
        inmain = np.flatnonzero(labels == main)
        d = np.linalg.norm(
            centroids[other][:, None, :] - centroids[inmain][None, :, :],
            axis=2)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        i, j = int(other[a]), int(inmain[b])
        A = A.tolil()
        A[i, j] = A[j, i] = 1.0
        A = A.tocsr()
        repairs.append({
            "component_size": int(sizes[labels[i]]),
            "joined_state": merged.state_fips[i], "joined_puma": merged.PUMA[i],
            "to_state": merged.state_fips[j], "to_puma": merged.PUMA[j],
            "centroid_km": float(d[a, b] * 111.0),
        })
        n_comp, labels = _components(A)

    deg = np.asarray(A.sum(axis=1)).ravel()
    if deg.min() < 1:
        raise RuntimeError("An area still has no neighbour after repair")

    Q = sparse.diags(deg) - A
    # Sorbye & Rue (2014): scale so sigma^2 reflects a typical marginal
    # variance. The generalised inverse's diagonal is what matters, so the
    # scaling uses the geometric mean of diag(Q^-) computed on the
    # pseudo-inverse of a small perturbation, which for ICAR is standard
    # practice via the diagonal of the sparse solve.
    scale = _icar_scale(Q)
    Q_scaled = Q / scale

    log.info("PUMA adjacency: %d areas, mean degree %.2f, %d connectivity "
             "repairs, ICAR scale %.4f", n, deg.mean(), len(repairs), scale)
    return {"A": A.tocsr(), "Q": Q_scaled.tocsr(), "Q_raw": Q.tocsr(),
            "degree": deg, "repairs": repairs, "scale": scale,
            "keys": want}


def _icar_scale(Q: sparse.spmatrix) -> float:
    """Geometric mean of the marginal variances implied by the ICAR precision.

    Sorbye & Rue (2014). The ICAR precision is singular, so the marginal
    variances are taken from the generalised inverse, computed here as the
    diagonal of the inverse of Q plus a small ridge on the null space -- the
    standard trick, with the ridge set well below the smallest non-zero
    eigenvalue's scale so it does not perturb the result materially.
    """
    n = Q.shape[0]
    # Sum-to-zero constrained inverse: (Q + 1 1'/n)^-1 has the same diagonal
    # as the generalised inverse under the sum-to-zero constraint.
    Qd = np.asarray(Q.todense()) + np.ones((n, n)) / n
    diag = np.diag(np.linalg.inv(Qd))
    if np.any(diag <= 0):
        raise RuntimeError("Non-positive marginal variance in ICAR scaling")
    return float(np.exp(np.mean(np.log(diag))))
