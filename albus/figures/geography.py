r"""Coastlines and rivers of the maps."""

__all__ = [
    "add_geography",
]

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.ticker import MaxNLocator

from albus.figures.style import GRID


def _ticks(
    low: float,
    high: float,
) -> np.ndarray:
    r"""Choose about 4 round coordinates inside a range, away from its ends.

    Arguments:
        low  : Lower end of the range [°].
        high : Upper end of the range [°].

    Returns:
        ticks : Coordinates of the ticks [°].
    """
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(low, high)

    # A tick on an end would write its label over the neighbouring panel
    margin = 0.02 * (high - low)

    return ticks[(ticks > low + margin) & (ticks < high - margin)]


def add_geography(
    ax: plt.Axes,
    extent: tuple[float, float, float, float],
    latitudes: bool = True,
    longitudes: bool = True,
) -> None:
    r"""Zoom a map on a region and draw its coastlines, rivers, coordinates and a light grid.

    Arguments:
        ax         : Cartopy axes to draw on.
        extent     : Limits of the region (lon_min, lon_max, lat_min, lat_max) [°].
        latitudes  : Whether to show the latitudes.
        longitudes : Whether to show the longitudes.

    Example:
        >>> ax = plt.axes(projection=ccrs.PlateCarree())
        >>> add_geography(ax, (27.5, 42.0, 40.5, 47.5))
    """
    lon_min, lon_max, lat_min, lat_max = extent

    # The smaller the region, the finer the contours (the rivers are too sparse on the coarsest)
    span = max(lon_max - lon_min, lat_max - lat_min)
    scale = "10m" if span <= 30 else "50m" if span <= 100 else "110m"

    if span >= 359:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())

    features = [cfeature.COASTLINE] + ([cfeature.RIVERS] if scale != "110m" else [])
    for feature in features:
        ax.add_feature(feature.with_scale(scale), edgecolor="black", linewidth=0.5, zorder=3)

    # Only the rectangular projections have their coordinates on their axes
    grid = dict(**GRID, zorder=2)
    if isinstance(ax.projection, ccrs.PlateCarree):
        xticks, yticks = _ticks(lon_min, lon_max), _ticks(lat_min, lat_max)
        ax.set_xticks(xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(yticks, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.gridlines(xlocs=xticks, ylocs=yticks, **grid)
    else:
        ax.gridlines(**grid)

    ax.tick_params(labelleft=latitudes, labelbottom=longitudes)
