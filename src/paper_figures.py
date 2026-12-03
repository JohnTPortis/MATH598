"""Static figures for the paper: the national maps and the Alabama zoom.

Two figures, each answering one question.

Figure 1 is the national picture on both measures and the difference between
them. The first two panels carry magnitude, so each is a single-hue sequential
ramp --- blue for cost burden, orange for residual income poverty, the second
sequential context taking the next hue rather than a second blue. The third
panel carries polarity, which measure says an area is worse, so it is a
diverging blue-to-red ramp with a neutral grey midpoint.

Figure 2 zooms to Alabama on the same two measures.

Ramps are interpolated in OKLab so lightness rises monotonically along each
one. Hue is held at the palette anchor, so a step is a lighter or darker
version of the same colour rather than a drift toward another hue.
"""

from __future__ import annotations

import logging

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from . import config, national

log = logging.getLogger(__name__)

mpl.use("Agg")

FIG_DIR = config.OUTPUT_DIR / "figures"
PUMA_DIR = config.SHAPEFILE_DIR / "puma"

# Palette anchors. Blue is the default sequential hue; orange is the next
# categorical slot, used when a second sequential context shares the figure.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
RED = "#e34948"
GREY = "#f0efec"
INK = "#0b0b0b"
INK2 = "#52514e"
NODATA = "#e4e3df"

ALBERS = "EPSG:5070"
AK_CRS = "EPSG:3338"
HI_CRS = ("+proj=aea +lat_1=8 +lat_2=18 +lat_0=13 +lon_0=-157 "
          "+x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs")
LOWER48_EXCLUDE = {"02", "15"}

SIMPLIFY_M = 2000


# --------------------------------------------------------------------------
# Colour: OKLab interpolation, so lightness is monotone by construction.
# --------------------------------------------------------------------------
def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _hex_to_oklab(h: str) -> np.ndarray:
    r, g, b = (int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lr, lg, lb = _srgb_to_linear([r, g, b])
    l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb
    m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb
    s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb
    l_, m_, s_ = np.cbrt([l, m, s])
    return np.array([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_])


def _oklab_to_hex(lab: np.ndarray) -> str:
    L, a, b = lab
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = (v ** 3 for v in (l_, m_, s_))
    lr = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    lb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    r, g, bb = _linear_to_srgb([lr, lg, lb])
    return "#{:02x}{:02x}{:02x}".format(*(int(round(v * 255)) for v in (r, g, bb)))


def sequential(anchor: str, n: int = 256, l_hi: float = 0.96,
               l_lo: float = 0.34) -> LinearSegmentedColormap:
    """One-hue ramp from near-surface light to dark, at the anchor's hue."""
    lab = _hex_to_oklab(anchor)
    chroma = np.hypot(lab[1], lab[2])
    ang = np.arctan2(lab[2], lab[1])
    out = []
    for t in np.linspace(0, 1, n):
        L = l_hi + (l_lo - l_hi) * t
        # Chroma rises off the pale end so the lightest step recedes toward
        # the page rather than reading as a washed-out hue.
        c = chroma * (0.22 + 0.78 * t)
        out.append(_oklab_to_hex(np.array([L, c * np.cos(ang), c * np.sin(ang)])))
    return LinearSegmentedColormap.from_list(f"seq_{anchor}", out, N=n)


def diverging(lo: str, hi: str, n: int = 256) -> LinearSegmentedColormap:
    """Two poles through a neutral grey midpoint, equal steps per arm."""
    half = n // 2
    left = sequential(lo, half)(np.linspace(1, 0, half))
    right = sequential(hi, half)(np.linspace(0, 1, half))
    mid = np.array(mpl.colors.to_rgba(GREY))[None, :]
    return LinearSegmentedColormap.from_list(
        "div", np.vstack([left, mid, right]), N=n)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def puma_geometry(fips: list[str] | None = None) -> gpd.GeoDataFrame:
    """Every PUMA polygon, keyed by state FIPS and PUMA code."""
    files = sorted(PUMA_DIR.glob("tl_2023_*_puma20.zip"))
    if not files:
        raise FileNotFoundError(f"No cached PUMA shapefiles in {PUMA_DIR}")
    parts = []
    for f in files:
        code = f.stem.split("_")[2]
        if fips is not None and code not in fips:
            continue
        g = gpd.read_file(f)[["STATEFP20", "PUMACE20", "geometry"]]
        parts.append(g)
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    return gdf.rename(columns={"STATEFP20": "state_fips", "PUMACE20": "PUMA"})


def load_values() -> pd.DataFrame:
    """Both measures per PUMA, each on the same footing.

    Both are model-based estimates from the same specification. Mapping a
    modelled rate against a direct one would confound the difference between
    the measures with the difference between a modelled and an unmodelled
    estimate.
    """
    est = pd.read_csv(national.OUT_DIR / "puma_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    res = pd.read_csv(national.OUT_DIR / "puma_residual_model_estimates.csv",
                      dtype={"state_fips": str, "PUMA": str})
    df = est[["state_fips", "PUMA", "state_abbr", "model_burden_pct",
              "model_burden_moe", "senior_renter_households"]].merge(
        res[["state_fips", "PUMA", "model_residual_poor_pct",
             "model_residual_poor_moe", "direct_residual_poor_pct",
             "direct_burden_same_basis"]],
        on=["state_fips", "PUMA"], how="left", validate="1:1")
    df = df.rename(columns={"model_residual_poor_pct": "residual_poor_pct",
                            "model_residual_poor_moe": "residual_poor_moe"})
    df["gap"] = df.residual_poor_pct - df.model_burden_pct
    return df


def _panel(ax, gdf, column, cmap, norm, title):
    """One map panel: filled PUMAs, hairline borders, no axis furniture."""
    missing = gdf[gdf[column].isna()]
    if len(missing):
        missing.plot(ax=ax, color=NODATA, linewidth=0)
    gdf.dropna(subset=[column]).plot(
        ax=ax, column=column, cmap=cmap, norm=norm,
        linewidth=0.04, edgecolor="#ffffff")
    ax.set_axis_off()
    ax.set_title(title, fontsize=8, color=INK, loc="left", pad=9)


# Hawaii's PUMA file reaches to the northwestern islands, nearly 2,400 km of
# mostly empty ocean, which shrinks the populated islands to specks in a small
# inset. Clip to the main group.
HI_CLIP = (-160.4, 18.8, -154.7, 22.4)


def _inset(fig, parent, gdf, column, cmap, norm, fips, crs, rect, clip=None):
    """Alaska or Hawaii, projected on its own, drawn inside the parent axes."""
    sub = gdf[gdf.state_fips == fips]
    if sub.empty:
        return
    if clip is not None:
        pts = sub.geometry.representative_point()
        x0, y0, x1, y1 = clip
        sub = sub[(pts.x.between(x0, x1)) & (pts.y.between(y0, y1))]
        if sub.empty:
            return
    ax = fig.add_axes(rect)
    sub.to_crs(crs).plot(ax=ax, column=column, cmap=cmap, norm=norm,
                         linewidth=0.04, edgecolor="#ffffff",
                         missing_kwds={"color": NODATA, "linewidth": 0})
    ax.set_axis_off()


def _colorbar(fig, rect, cmap, norm, label, ticks=None):
    cax = fig.add_axes(rect)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm,
                                   orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2, colors=INK2, pad=1.5)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.set_label(label, fontsize=6.5, color=INK2, labelpad=2)
    return cb


# --------------------------------------------------------------------------
# Figure 1: the national picture on both measures, and their difference.
# --------------------------------------------------------------------------
def figure_national(dpi: int = 400) -> dict:
    """Three panels in a row: each measure, then where they disagree."""
    vals = load_values()
    geom = puma_geometry()
    g = geom.merge(vals, on=["state_fips", "PUMA"], how="left", validate="1:1")
    unmatched = int(g.model_burden_pct.isna().sum())
    if unmatched > 5:
        raise ValueError(f"{unmatched} PUMA polygons have no estimate; the "
                         "crosswalk is wrong")

    lower = g[~g.state_fips.isin(LOWER48_EXCLUDE)].to_crs(ALBERS)
    lower["geometry"] = lower.geometry.simplify(SIMPLIFY_M)

    seq_b, seq_o = sequential(BLUE), sequential(ORANGE)
    div = diverging(BLUE, RED)

    # One scale across both rate panels, so a given depth of colour means the
    # same share of households in each and the panels can be read against
    # each other. That comparison is the point of the figure.
    both = np.r_[vals.model_burden_pct, vals.residual_poor_pct]
    lo = float(np.nanpercentile(both, 2))
    hi = float(np.nanpercentile(both, 98))
    nrm = Normalize(vmin=lo, vmax=hi)
    gmax = float(np.nanpercentile(np.abs(vals.gap), 98))
    dnrm = TwoSlopeNorm(vmin=-gmax, vcenter=0.0, vmax=gmax)

    fig = plt.figure(figsize=(7.1, 2.55), dpi=dpi)
    fig.patch.set_facecolor("white")

    specs = [
        (0.005, "model_burden_pct", seq_b, nrm, "(a) Cost burden",
         "rent at or above 30% of income", "% of households"),
        (0.337, "residual_poor_pct", seq_o, nrm, "(b) Residual income poverty",
         "left with less than the poverty threshold", "% of households"),
        (0.669, "gap", div, dnrm, "(c) Difference, (b) minus (a)",
         "red: residual poverty higher; blue: cost burden higher",
         "percentage points"),
    ]
    for x, col, cmap, norm, title, sub, cblab in specs:
        ax = fig.add_axes([x, 0.20, 0.326, 0.70])
        _panel(ax, lower, col, cmap, norm, title)
        ax.text(0, 0.995, sub, transform=ax.transAxes, fontsize=5.8,
                color=INK2, va="bottom")
        _inset(fig, ax, g, col, cmap, norm, "02", AK_CRS,
               [x + 0.012, 0.215, 0.072, 0.145])
        _inset(fig, ax, g, col, cmap, norm, "15", HI_CRS,
               [x + 0.097, 0.222, 0.052, 0.080], clip=HI_CLIP)
        _colorbar(fig, [x + 0.055, 0.145, 0.215, 0.030], cmap, norm, cblab)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_national_measures.{ext}",
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Wrote fig_national_measures.pdf/.png")
    return {"n_pumas": len(g), "scale_lo": lo, "scale_hi": hi, "gap_max": gmax}


# --------------------------------------------------------------------------
# Figure 2: Alabama on both measures.
# --------------------------------------------------------------------------
def figure_alabama(highlight: str = "01404", dpi: int = 400) -> dict:
    """Alabama on both measures, on one shared scale, with one area called out."""
    vals = load_values()
    geom = puma_geometry(["01"])
    g = geom.merge(vals, on=["state_fips", "PUMA"], how="left", validate="1:1")
    g = g.to_crs("EPSG:6355")
    g["geometry"] = g.geometry.simplify(400)

    seq_b, seq_o = sequential(BLUE), sequential(ORANGE)
    lo = float(min(g.model_burden_pct.min(), g.residual_poor_pct.min()))
    hi = float(max(g.model_burden_pct.max(), g.residual_poor_pct.max()))
    nrm = Normalize(vmin=lo, vmax=hi)

    fig = plt.figure(figsize=(3.45, 3.25), dpi=dpi)
    fig.patch.set_facecolor("white")
    out = {}
    for i, (col, cmap, title) in enumerate([
            ("model_burden_pct", seq_b, "(a) Cost burden"),
            ("residual_poor_pct", seq_o, "(b) Residual income poverty")]):
        x = 0.02 + i * 0.49
        ax = fig.add_axes([x, 0.20, 0.47, 0.72])
        _panel(ax, g, col, cmap, nrm, title)
        hl = g[g.PUMA == highlight]
        if len(hl):
            hl.boundary.plot(ax=ax, color=INK, linewidth=0.9)
            c = hl.geometry.iloc[0].representative_point()
            out[col] = float(hl[col].iloc[0])
            ax.annotate(f"{hl[col].iloc[0]:.0f}%", xy=(c.x, c.y),
                        xytext=(14, 16), textcoords="offset points",
                        fontsize=6, color=INK, ha="left",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=INK),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec=INK, lw=0.4))
        _colorbar(fig, [x + 0.07, 0.135, 0.33, 0.028], cmap, nrm, "")
    fig.text(0.5, 0.055, f"% of senior renter households; shared scale. "
             f"Outlined: PUMA {highlight}.",
             fontsize=5.8, color=INK2, ha="center")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_alabama_measures.{ext}",
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Wrote fig_alabama_measures.pdf/.png")
    return {"lo": lo, "hi": hi, **out}


def build() -> dict:
    return {"national": figure_national(), "alabama": figure_alabama()}


if __name__ == "__main__":                                      # pragma: no cover
    from .logging_setup import setup_logging
    setup_logging()
    build()
