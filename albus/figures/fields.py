r"""Fields on a map or on a vertical section, one panel per variable."""

__all__ = [
    "color_limits",
    "panel_height",
    "plot_field",
    "plot_fields",
    "set_depth",
]

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np

from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Colormap
from torch import Tensor

from albus.figures.geography import add_geography
from albus.figures.style import LAND
from albus.figures.variables import METRICS, describe, title
from albus.tools import to_numpy

# fmt: off
#
_DEPTH_TICKS = [1, 10, 100, 1000]
# fmt: on


def color_limits(
    field: Tensor | np.ndarray,
    positive: bool = False,
    signed: bool = False,
    quantile: float = 0.02,
) -> tuple[float, float]:
    r"""Choose the limits of the colors of a field at its quantiles, to keep the contrast, ignoring NaNs.

    Arguments:
        field    : Field, NaN where undefined (e.g. on land).
        positive : Whether the field is positive (e.g. a skill), the lower limit being then 0.
        signed   : Whether the field has a meaningful zero, the limits being then symmetric.
        quantile : Lower quantile, the upper one being its complement.

    Returns:
        limits : Lower and upper limits of the colors.

    Example:
        >>> color_limits(torch.linspace(0, 1, 101))
        (0.02, 0.98)
        >>> color_limits(torch.linspace(-1, 3, 101), signed=True)
        (-2.92, 2.92)
    """
    field = to_numpy(field)
    field = field[np.isfinite(field)]
    assert field.size > 0, "ERROR - The field has no finite value."

    low, high = (float(q) for q in np.nanquantile(field, [quantile, 1 - quantile]))
    if positive:
        return 0.0, high
    if signed:
        return -max(abs(low), abs(high)), max(abs(low), abs(high))

    return low, high


def set_depth(
    ax: plt.Axes,
    depth: np.ndarray,
) -> None:
    r"""Set the depth on a logarithmic y axis, the surface on top, a level at 0 m sitting on the top edge.

    Arguments:
        ax    : Axes to format.
        depth : Depth of each level (Z,) [m].
    """
    top, bottom = depth[depth > 0].min(), depth.max()
    ax.set_yscale("log", nonpositive="clip")
    ax.set_ylim(bottom, top)

    # Powers of ten inside the range, else its ends
    ticks = [t for t in _DEPTH_TICKS if top <= t <= bottom] or [top, bottom]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks([], minor=True)


def panel_height(
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    projection: ccrs.Projection | None,
    width: float,
) -> float:
    r"""Choose the height of a panel from its width, so that a map keeps its geographic aspect.

    Arguments:
        x          : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y          : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        projection : Cartopy projection for maps, None for sections.
        width      : Width of the panel [in].

    Returns:
        height : Height of the panel, with room for its title and coordinates [in].
    """
    if projection is None:
        return 0.7 * width + 0.5

    x, y = to_numpy(x), to_numpy(y)
    aspect = 0.6
    if isinstance(projection, ccrs.PlateCarree) and x.max() > x.min():
        aspect = float((y.max() - y.min()) / (x.max() - x.min()))

    return float(width * aspect + 0.5)


def plot_field(
    ax: plt.Axes,
    field: Tensor | np.ndarray,
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    cmap: Colormap | str,
    limits: tuple[float, float],
    vertical: bool = False,
    left: bool = True,
    bottom: bool = True,
) -> QuadMesh:
    r"""Plot a field on a map (cartopy axes) or on a plane, the land (NaN) being gray.

    Arguments:
        ax       : Axes to draw on, with a cartopy projection for a map.
        field    : Field to plot (A, B), NaN where undefined.
        x        : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y        : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        cmap     : Colormap of the field.
        limits   : Lower and upper limits of the colors.
        vertical : Whether `y` is a depth [m], shown on a logarithmic axis, the surface on top.
        left     : Whether to show the coordinates on the left.
        bottom   : Whether to show the coordinates below.

    Returns:
        mesh : Image of the field, whose values can be updated with `mesh.set_array`.

    Example:
        >>> fig, ax = plt.subplots()
        >>> mesh = plot_field(ax, field, lon, lat, "viridis", (0.0, 1.0))
    """
    field, x, y = to_numpy(field), to_numpy(x), to_numpy(y)
    options = dict(cmap=cmap, vmin=limits[0], vmax=limits[1], shading="auto", rasterized=True)
    ax.set_facecolor(LAND)

    if isinstance(ax, GeoAxes):
        mesh = ax.pcolormesh(
            x, y, np.ma.masked_invalid(field), transform=ccrs.PlateCarree(), **options
        )
        add_geography(ax, (x.min(), x.max(), y.min(), y.max()), latitudes=left, longitudes=bottom)
    else:
        mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(field), **options)
        ax.tick_params(labelleft=left, labelbottom=bottom)
        if vertical:
            set_depth(ax, y)
            ax.set_ylabel(r"Depth $[\mathrm{m}]$" if left else "")

    return mesh


def plot_fields(
    fields: dict[str, Tensor | np.ndarray],
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    rows: list[str] | None = None,
    metric: str | None = None,
    signed: bool = False,
    projection: ccrs.Projection | None = None,
    vertical: bool = False,
    ncols: int = 3,
    xlabel: str | None = None,
) -> plt.Figure:
    r"""Plot a field per variable, each with its colormap and a colorbar, on maps or sections.

    Arguments:
        fields     : Field of each variable, by its translated name, (A, B) or (R, A, B) to compare R
                     rows (e.g. truth, forecast and error) with the same colors, NaN where undefined.
        x          : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y          : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        rows       : Name of each of the R rows, e.g. ["Ground Truth", "Forecast"].
        metric     : Metric shown ("skill", "spread" or "ratio"), colored as such, None for the values.
        signed     : Whether the fields are signed (e.g. errors), shown with a diverging colormap centered on 0.
        projection : Cartopy projection for maps, None for sections, e.g. `ccrs.PlateCarree()`.
        vertical   : Whether `y` is a depth [m], shown on a logarithmic axis, the surface on top.
        ncols      : Number of columns when there is a single row, wrapping the variables.
        xlabel     : Label of the horizontal axis of the sections.

    Returns:
        fig : Figure of the panels, 3 columns wide for a single row.

    Example:
        >>> fields = {"temperature": t, "oxygen": o}  # (Y, X) each
        >>> fig = plot_fields(fields, lon, lat, projection=ccrs.PlateCarree())
    """
    assert metric is None or metric in METRICS, f"ERROR - Unknown metric '{metric}'."
    stacks = {name: to_numpy(field) for name, field in fields.items()}
    assert all(f.ndim in (2, 3) for f in stacks.values()), (
        "ERROR - Every field must be (A, B) or (R, A, B)."
    )
    stacks = {name: field[None] if field.ndim == 2 else field for name, field in stacks.items()}
    count = {field.shape[0] for field in stacks.values()}
    assert len(count) == 1, f"ERROR - Every field must have the same number of rows, got {count}."

    n, r = len(stacks), count.pop()
    assert rows is None or len(rows) == r, f"ERROR - Expected {r} row names, got {rows}."

    # A single row wraps its variables, several rows keep one column per variable
    nrows, ncols = (-(-n // ncols), min(n, ncols)) if r == 1 else (r, n)
    fig = plt.figure(figsize=(3.8 * ncols, panel_height(x, y, projection, 3.8) * nrows + 0.7))

    for i, (name, stack) in enumerate(stacks.items()):
        if metric is None:
            variable = describe(name)
            cmap = "RdBu_r" if signed else variable.cmap
            limits = color_limits(stack, signed=signed or variable.signed)
        else:
            cmap = METRICS[metric][0]
            limits = (0.0, 2.0) if metric == "ratio" else color_limits(stack, positive=True)

        column, meshes, panels = i % ncols, [], []
        for k in range(r):
            row = k if r > 1 else i // ncols
            ax = fig.add_subplot(nrows, ncols, row * ncols + column + 1, projection=projection)
            first, last = column == 0 or r == 1, row == nrows - 1 or r == 1
            meshes.append(plot_field(ax, stack[k], x, y, cmap, limits, vertical, first, last))
            panels.append(ax)

            if k == 0 or r == 1:
                ax.set_title(title(name, unit=metric != "ratio"), fontweight="bold")
            if column == 0 and rows is not None:
                ax.set_ylabel(rows[k], fontweight="bold")
            if xlabel is not None and last and projection is None:
                ax.set_xlabel(xlabel)

        fig.colorbar(meshes[0], ax=panels, location="bottom", aspect=25, shrink=0.9)

    if metric is not None:
        fig.supxlabel(METRICS[metric][1], fontsize=11, fontweight="bold")

    return fig
