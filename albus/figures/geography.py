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


def _ticks(
    low: float,
    high: float,
) -> np.ndarray:
    r"""Choose about 4 round coordinates inside a range.

    Arguments:
        low  : Lower end of the range [°].
        high : Upper end of the range [°].

    Returns:
        ticks : Coordinates of the ticks [°].
    """
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(low, high)

    return ticks[(ticks >= low) & (ticks <= high)]


def add_geography(
    ax: plt.Axes,
    extent: tuple[float, float, float, float],
    latitudes: bool = True,
    longitudes: bool = True,
) -> None:
    r"""Zoom a cartopy map on a region and draw its coastlines, its rivers and its coordinates.

    Arguments:
        ax         : Cartopy axes to draw on.
        extent     : Longitudes and latitudes of the region (lon_min, lon_max, lat_min, lat_max) [°].
        latitudes  : Whether to show the latitudes.
        longitudes : Whether to show the longitudes.

    Example:
        >>> ax = plt.axes(projection=ccrs.PlateCarree())
        >>> add_geography(ax, (27.5, 42.0, 40.5, 47.5))
    """
    lon_min, lon_max, lat_min, lat_max = extent

    # The finer the region, the finer the contours of Natural Earth (rivers are too sparse on the coarsest)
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
    if isinstance(ax.projection, ccrs.PlateCarree):
        ax.set_xticks(_ticks(lon_min, lon_max), crs=ccrs.PlateCarree())
        ax.set_yticks(_ticks(lat_min, lat_max), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())

    ax.tick_params(labelleft=latitudes, labelbottom=longitudes)
