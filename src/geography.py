"""Loading Alabama PUMA and county boundaries for the choropleths."""

from __future__ import annotations

import logging

import geopandas as gpd

from . import config

log = logging.getLogger("geography")

# Equal-area projection appropriate for Alabama, so the maps are not
# distorted by plotting raw lat/lon.
MAP_CRS = "EPSG:5070"  # NAD83 / Conus Albers


def _read_zipped_shapefile(path) -> gpd.GeoDataFrame:
    """Read a zipped shapefile in a way that survives spaces in the path.

    This project's directory contains a space ("MATH 598"), and the
    `zip://` URI form mangles those. A plain path works with the pyogrio
    engine; `/vsizip/` is the GDAL fallback. Both take the path literally.
    """
    attempts = [str(path), f"/vsizip/{path}", f"zip://{path}"]
    errors = []
    for target in attempts:
        try:
            return gpd.read_file(target)
        except Exception as exc:
            errors.append(f"  {target!r} -> {type(exc).__name__}: {exc}")
    raise RuntimeError(
        f"Could not read the zipped shapefile at {path}. Tried:\n"
        + "\n".join(errors)
    )


def load_puma_boundaries(puma_zip) -> gpd.GeoDataFrame:
    """Alabama 2020 PUMAs, keyed on a zero-padded 5-digit PUMA code."""
    gdf = _read_zipped_shapefile(puma_zip)
    code_col = _first_present(gdf, ["PUMACE20", "PUMACE10", "PUMACE"])
    name_col = _first_present(gdf, ["NAMELSAD20", "NAMELSAD10", "NAMELSAD"],
                              required=False)

    if code_col != "PUMACE20":
        log.warning("PUMA shapefile uses '%s' rather than the expected 2020 "
                    "field 'PUMACE20' -- confirm the PUMA vintage", code_col)

    gdf = gdf.rename(columns={code_col: "PUMA"})
    gdf["PUMA"] = gdf["PUMA"].astype(str).str.zfill(5)
    keep = ["PUMA", "geometry"] + ([name_col] if name_col else [])
    gdf = gdf[keep].to_crs(MAP_CRS)
    if name_col:
        gdf = gdf.rename(columns={name_col: "puma_name"})
    log.info("Loaded %d Alabama PUMA polygons (field '%s')", len(gdf), code_col)
    return gdf


def load_county_boundaries(county_zip) -> gpd.GeoDataFrame:
    """Alabama counties, keyed on 5-digit state+county FIPS."""
    gdf = _read_zipped_shapefile(county_zip)
    state_col = _first_present(gdf, ["STATEFP", "STATEFP20", "STATE"])
    geoid_col = _first_present(gdf, ["GEOID", "GEOID20"])
    name_col = _first_present(gdf, ["NAME", "NAMELSAD"])

    gdf = gdf[gdf[state_col].astype(str).str.zfill(2) == config.STATE_FIPS].copy()
    if gdf.empty:
        raise ValueError(
            f"No counties with {state_col}=={config.STATE_FIPS} in the county "
            "shapefile -- check the download."
        )

    gdf["county_fips"] = gdf[geoid_col].astype(str).str.zfill(5)
    gdf = gdf.rename(columns={name_col: "county_name"})
    gdf = gdf[["county_fips", "county_name", "geometry"]].to_crs(MAP_CRS)
    log.info("Loaded %d Alabama county polygons", len(gdf))
    if len(gdf) != 67:
        log.warning("Expected 67 Alabama counties, found %d", len(gdf))
    return gdf


def _first_present(gdf, candidates: list[str], required: bool = True):
    for c in candidates:
        if c in gdf.columns:
            return c
    if required:
        raise KeyError(
            f"None of {candidates} found in shapefile. Columns: "
            f"{sorted(gdf.columns)}"
        )
    return None
