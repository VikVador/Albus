r"""Fields on a map or on a vertical section, one panel per variable."""

__all__ = [
    "color_limits",
    "colorbar_ticks",
    "fit_height",
    "masked",
    "panel_height",
    "plot_field",
    "plot_fields",
    "plot_frames",
    "power_of_ten",
    "set_depth",
    "set_frame",
]

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import torch

from cartopy.mpl.geoaxes import GeoAxes
from collections.abc import Callable
from matplotlib.axis import Axis
from matplotlib.collections import QuadMesh
from matplotlib.colors import Colormap, ListedColormap, LogNorm, Normalize
from matplotlib.contour import ContourSet
from matplotlib.ticker import (
    FormatStrFormatter,
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
)
from torch import Tensor

from albus.figures.geography import add_geography
from albus.figures.style import GRID, MISSING, WIDTH
from albus.figures.variables import ERROR, METRICS, describe, title
from albus.tools import apply_mask, to_numpy

# fmt: off
#
# ----- Ticks of the depth on a logarithmic axis [m]
#
_DEPTH_TICKS = [1, 10, 100, 1000]
# fmt: on


def masked(
    field: Tensor | np.ndarray,
    mask: Tensor | np.ndarray | None,
) -> np.ndarray:
    r"""Set a field to NaN where its mask is zero, e.g. on land.

    Arguments:
        field : Field, of any shape.
        mask  : Mask broadcastable with the field, zero where undefined, or None.

    Returns:
        field : Masked field, in float32.

    Example:
        >>> masked(torch.ones(3), torch.tensor([1, 0, 1]))
        array([ 1., nan,  1.], dtype=float32)
    """
    field = torch.as_tensor(field, dtype=torch.float32)
    mask = None if mask is None else torch.as_tensor(mask, device=field.device)

    return to_numpy(apply_mask(field, mask))


def color_limits(
    field: Tensor | np.ndarray,
    positive: bool = False,
    signed: bool = False,
    log: bool = False,
    quantile: float = 0.02,
) -> tuple[float, float]:
    r"""Choose the limits of the colors of a field at its quantiles, ignoring NaNs.

    Arguments:
        field    : Field, NaN where undefined (e.g. on land).
        positive : Whether the field is positive (e.g. a skill), the lower limit being then 0.
        signed   : Whether the field has a meaningful zero, the limits being then symmetric.
        log      : Whether the colors are logarithmic, only the positive values then counting.
        quantile : Lower quantile, the upper one being its complement.

    Returns:
        limits : Lower and upper limits of the colors.

    Example:
        >>> color_limits(torch.arange(101.0))
        (2.0, 98.0)
        >>> color_limits(torch.arange(-50.0, 151.0), signed=True)
        (-146.0, 146.0)
    """
    field = to_numpy(field)
    field = field[np.isfinite(field) & ((field > 0) if log else True)]
    assert field.size > 0, f"ERROR - The field has no finite{' positive' if log else ''} value."

    low, high = (float(q) for q in np.quantile(field, [quantile, 1 - quantile]))
    if log:
        return low, high
    if positive:
        return 0.0, high
    if signed:
        return -max(abs(low), abs(high)), max(abs(low), abs(high))

    return low, high


def set_depth(
    ax: plt.Axes,
    depth: np.ndarray,
) -> None:
    r"""Set the depth on a logarithmic y axis, the surface on top, a level at 0 m on the top edge.

    Arguments:
        ax    : Axes to format.
        depth : Depth of each level, (Z,) or (A, B) [m].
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


def set_frame(
    meshes: list[QuadMesh],
    fields: list[Tensor | np.ndarray],
    k: int,
) -> None:
    r"""Show a frame of several fields on their meshes, the colors and the panels being kept.

    Arguments:
        meshes : Mesh of each field, as returned by `plot_field`.
        fields : Values of each field (K, A, B), NaN where undefined.
        k      : Frame to show, from 0 to K - 1.

    Example:
        >>> mesh = plot_field(ax, oxygen[0], lon, lat, "viridis", color_limits(oxygen))
        >>> animate(fig, lambda k: set_frame([mesh], [oxygen], k), len(oxygen), "oxygen.gif")
    """
    frames = len(fields[0])
    assert 0 <= k < frames, f"ERROR - The frame must be in [0, {frames - 1}], got {k}."
    for mesh, field in zip(meshes, fields, strict=True):
        mesh.set_array(np.ma.masked_invalid(to_numpy(field[k])))


def _plot_contours(
    ax: plt.Axes,
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    values: list[float],
    color: str,
) -> ContourSet:
    r"""Plot the isolines of a field, each cut where its value is written.

    Arguments:
        ax     : Axes to draw on, with a cartopy projection for a map.
        field  : Field (A, B), NaN where undefined.
        x      : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y      : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        values : Values of the isolines, e.g. [62.5].
        color  : Color of the isolines and of their labels.

    Returns:
        lines : Isolines, removed with their labels by `lines.remove`.
    """
    options = dict(levels=sorted(values), colors=color, linewidths=1)
    if isinstance(ax, GeoAxes):
        options["transform"] = ccrs.PlateCarree()
    lines = ax.contour(x, y, np.ma.masked_invalid(field), **options)
    ax.clabel(lines, fmt="%g", fontsize=plt.rcParams["font.size"] - 2, inline=True)

    return lines


def plot_field(
    ax: plt.Axes,
    field: Tensor | np.ndarray,
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    cmap: Colormap | str,
    limits: tuple[float, float],
    mask: Tensor | np.ndarray | None = None,
    vertical: bool = False,
    left: bool = True,
    bottom: bool = True,
    contours: list[float] | None = None,
    contours_color: str = "white",
    log: bool = False,
) -> QuadMesh:
    r"""Plot a field on a map or a plane, white outside the domain, gray where data is missing.

    Arguments:
        ax             : Axes to draw on, with a cartopy projection for a map.
        field          : Field to plot (A, B), NaN where undefined.
        x              : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y              : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        cmap           : Colormap of the field.
        limits         : Lower and upper limits of the colors.
        mask           : Mask of the domain (A, B), zero outside it, or None to use the NaNs.
        vertical       : Whether `y` is a depth [m], on a logarithmic axis, the surface on top.
        left           : Whether to show the coordinates on the left.
        bottom         : Whether to show the coordinates below.
        contours       : Values of the isolines, each labeled with its value, e.g. [62.5].
        contours_color : Color of the isolines and of their labels.
        log            : Whether the colors are logarithmic, e.g. for the chlorophyll.

    Returns:
        mesh : Image of the field, whose values can be updated with `mesh.set_array`.

    Example:
        >>> fig, ax = plt.subplots()
        >>> mesh = plot_field(ax, field, lon, lat, "viridis", (0.0, 1.0))
    """
    field, x, y = np.ma.masked_invalid(masked(field, mask)), to_numpy(x), to_numpy(y)
    geo = isinstance(ax, GeoAxes)
    transform = {"transform": ccrs.PlateCarree()} if geo else {}
    domain = ~field.mask if mask is None else to_numpy(mask) != 0

    norm = (LogNorm if log else Normalize)(*limits)
    options = dict(shading="auto", rasterized=True, **transform)
    mesh = ax.pcolormesh(x, y, field, cmap=cmap, norm=norm, **options)

    # The domain is gray below the field, so that its NaNs are gray and the rest stays white
    if mask is not None:
        gray = np.ma.masked_equal(domain, False).astype(np.float32)
        ax.pcolormesh(x, y, gray, cmap=ListedColormap([MISSING]), zorder=0.9, **options)

    if contours:
        _plot_contours(ax, field, x, y, contours, contours_color)

    if geo:
        add_geography(ax, (x.min(), x.max(), y.min(), y.max()), latitudes=left, longitudes=bottom)
    else:
        # A full frame, a light grid, and the edge of the domain in black, as the coasts of a map
        ax.spines[["top", "right"]].set_visible(True)
        ax.contour(x, y, domain, levels=[0.5], colors="black", linewidths=0.5)
        ax.grid(**GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.tick_params(labelleft=left, labelbottom=bottom)
        if vertical:
            set_depth(ax, y)
            ax.set_ylabel(r"Depth $[\mathrm{m}]$" if left else "")

    return mesh


def plot_fields(
    fields: dict[str, Tensor | np.ndarray],
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    mask: Tensor | np.ndarray | None = None,
    rows: list[str] | None = None,
    metric: str | None = None,
    signed: bool = False,
    projection: ccrs.Projection | None = None,
    vertical: bool = False,
    ncols: int = 3,
    xlabel: str | None = None,
    contours: dict[str, list[float]] | None = None,
    contours_color: str = "white",
    log: list[str] | None = None,
) -> plt.Figure:
    r"""Plot a field per variable, each with its colormap and a colorbar, on maps or sections.

    Arguments:
        fields         : Field of each variable, by name, (A, B) or (R, A, B) to compare R rows.
        x              : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y              : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        mask           : Mask of the domain (A, B), zero outside it, or None to use the NaNs.
        rows           : Name of each of the R rows, e.g. ["Ground Truth", "Forecast"].
        metric         : Metric shown, a key of METRICS, or None for the values of the variables.
        signed         : Whether the fields are signed (e.g. errors), with a diverging colormap.
        projection     : Cartopy projection for maps, None for sections, e.g. `ccrs.PlateCarree()`.
        vertical       : Whether `y` is a depth [m], on a logarithmic axis, the surface on top.
        ncols          : Number of columns when there is a single row, wrapping the variables.
        xlabel         : Label of the horizontal axis of the sections.
        contours       : Values of the isolines of some variables, e.g. {"oxygen": [62.5]}.
        contours_color : Color of the isolines and of their labels.
        log            : Names of the variables with logarithmic colors, e.g. ["chlorophyll"].

    Returns:
        fig : Figure of the panels, `ncols` columns wide for a single row.

    Example:
        >>> fields = {"temperature": t, "oxygen": o}  # (Y, X) each
        >>> fig = plot_fields(fields, lon, lat, mask=mask[0], projection=ccrs.PlateCarree())
    """
    fig, _ = plot_frames(
        {name: field[None] for name, field in fields.items()},
        x,
        y,
        mask=mask,
        rows=rows,
        metric=metric,
        signed=signed,
        projection=projection,
        vertical=vertical,
        ncols=ncols,
        xlabel=xlabel,
        contours=contours,
        contours_color=contours_color,
        log=log,
    )

    return fig


def plot_frames(
    fields: dict[str, Tensor | np.ndarray],
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    mask: Tensor | np.ndarray | None = None,
    rows: list[str] | None = None,
    metric: str | None = None,
    signed: bool = False,
    projection: ccrs.Projection | None = None,
    vertical: bool = False,
    ncols: int = 3,
    xlabel: str | None = None,
    contours: dict[str, list[float]] | None = None,
    contours_color: str = "white",
    log: list[str] | None = None,
) -> tuple[plt.Figure, Callable[[int], None]]:
    r"""Plot the fields of `plot_fields` frame by frame, the colors being shared by every frame.

    Arguments:
        fields         : Frames of each variable, by name, (K, A, B) or (K, R, A, B) for R rows.
        x              : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y              : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        mask           : Mask of the domain (A, B), zero outside it, or None to use the NaNs.
        rows           : Name of each of the R rows, e.g. ["Ground Truth", "Forecast"].
        metric         : Metric shown, a key of METRICS, or None for the values of the variables.
        signed         : Whether the fields are signed (e.g. errors), with a diverging colormap.
        projection     : Cartopy projection for maps, None for sections, e.g. `ccrs.PlateCarree()`.
        vertical       : Whether `y` is a depth [m], on a logarithmic axis, the surface on top.
        ncols          : Number of columns when there is a single row, wrapping the variables.
        xlabel         : Label of the horizontal axis of the sections.
        contours       : Values of the isolines of some variables, e.g. {"oxygen": [62.5]}.
        contours_color : Color of the isolines and of their labels.
        log            : Names of the variables with logarithmic colors, e.g. ["chlorophyll"].

    Returns:
        fig    : Figure at the first frame, laid out as by `plot_fields`.
        update : Function showing the frame `k` (from 0) on `fig`, to give to `animate`.

    Example:
        >>> fields = {"temperature": t, "oxygen": o}  # (K, Y, X) each
        >>> fig, update = plot_frames(fields, lon, lat, projection=ccrs.PlateCarree())
        >>> animate(fig, update, len(t), "fields.gif")
    """
    assert metric is None or metric in METRICS, f"ERROR - Unknown metric '{metric}'."
    x, y, contours, log = to_numpy(x), to_numpy(y), contours or {}, log or []
    assert set(contours) <= set(fields), (
        f"ERROR - The contours must name plotted variables, got {list(contours)}."
    )
    assert set(log) <= set(fields), (
        f"ERROR - The log colors must name plotted variables, got {log}."
    )
    stacks = {name: masked(field, mask) for name, field in fields.items()}
    assert all(f.ndim in (3, 4) for f in stacks.values()), (
        "ERROR - Every frame of a field must be (A, B) or (R, A, B)."
    )
    stacks = {name: f[:, None] if f.ndim == 3 else f for name, f in stacks.items()}
    counts = {field.shape[:2] for field in stacks.values()}
    assert len(counts) == 1, (
        f"ERROR - Every field must have the same number of frames and rows, got {counts}."
    )

    n, (_, r) = len(stacks), counts.pop()
    assert rows is None or len(rows) == r, f"ERROR - Expected {r} row names, got {rows}."

    # A single row wraps its variables, several rows keep one column per variable
    nrows, ncols = (-(-n // ncols), min(n, ncols)) if r == 1 else (r, n)
    # The same width for any number of columns, so that the text keeps its size in a page
    height = (panel_height(x, y, projection, WIDTH / ncols) + 0.12) * nrows + 0.7
    fig = plt.figure(figsize=(WIDTH, height))
    fig.get_layout_engine().set(h_pad=0.1)
    meshes, panels, isolines = [], [], []

    # The colors span the 2 and 98 % quantiles of every frame and row, from 0 for a metric, and
    # from 0 to 2 for a ratio
    for i, (name, stack) in enumerate(stacks.items()):
        if metric is None:
            variable = describe(name)
            cmap = ERROR if signed else variable.cmap
            limits = color_limits(stack, signed=signed or variable.signed, log=name in log)
        else:
            cmap = METRICS[metric][0]
            limits = (
                (0.0, 2.0)
                if metric == "ratio"
                else color_limits(stack, positive=True, log=name in log)
            )

        # Very small or large values are written in a multiple of the unit, e.g. [10^-3 m]
        power = 0 if name in log or metric == "ratio" else power_of_ten(np.array(limits))
        column, axes = i % ncols, []
        for j in range(r):
            row = j if r > 1 else i // ncols
            ax = fig.add_subplot(nrows, ncols, row * ncols + column + 1, projection=projection)
            # The coordinates only on the first column and on the last row
            first, last = column == 0, row == nrows - 1
            mesh = plot_field(
                ax,
                stack[0, j],
                x,
                y,
                cmap,
                limits,
                mask=mask,
                vertical=vertical,
                left=first,
                bottom=last,
                log=name in log,
            )
            axes.append(ax)
            meshes.append(mesh)
            panels.append(stack[:, j])
            if name in contours:
                isolines.append((ax, stack[:, j], contours[name]))

            if j == 0:
                ax.set_title(title(name, metric != "ratio", power), fontweight="bold")
            # The name of the row, above the depth on a section
            if column == 0 and rows is not None:
                ax.set_ylabel(f"{rows[j]}\nDepth $[\\mathrm{{m}}]$" if vertical else rows[j])
            if xlabel is not None and last and projection is None:
                ax.set_xlabel(xlabel)

        # The pad is a fraction of the height of the panels above, hence divided by their number
        bar = fig.colorbar(
            mesh, ax=axes, location="bottom", aspect=30, shrink=1.0, pad=0.05 / len(axes)
        )
        colorbar_ticks(bar.ax.xaxis, power, log=name in log)

    if metric is not None:
        fig.supxlabel(METRICS[metric][1], fontweight="bold")

    lines = []

    def update(k: int) -> None:
        r"""Show a frame on the figure.

        Arguments:
            k : Frame, from 0 to K - 1.
        """
        set_frame(meshes, panels, k)
        # The values of a mesh can be replaced, but the isolines have to be drawn again
        while lines:
            lines.pop().remove()
        for ax, field, values in isolines:
            lines.append(_plot_contours(ax, field[k], x, y, values, contours_color))

    update(0)
    if projection is not None:
        fit_height(fig, nrows)

    return fig, update


def power_of_ten(
    values: Tensor | np.ndarray,
) -> int:
    r"""Choose the power of ten of a unit, 0 unless the values are very small or very large.

    Arguments:
        values : Values, of any shape, NaN where undefined.

    Returns:
        power : Power of ten of the smallest positive magnitude, e.g. -4 for 0.00048 written 4.8.

    Example:
        >>> power_of_ten(np.array([0.0012, 0.03]))
        -3
    """
    values = np.abs(to_numpy(values))
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0 or 0.1 <= positive.max() < 1000:
        return 0

    return int(np.floor(np.log10(positive.min())))


def colorbar_ticks(
    axis: Axis,
    power: int = 0,
    log: bool = False,
    nbins: int = 6,
) -> None:
    r"""Place and write the ticks of a colorbar, so that they never overlap.

    Arguments:
        axis  : Axis of the colorbar holding its values, e.g. `bar.ax.xaxis` when horizontal.
        power : Power of ten of the unit, dividing the ticks, e.g. -3 to write 0.002 as 2.
        log   : Whether the colorbar has a logarithmic scale, its ticks being then written in full.
        nbins : Largest number of ticks on a linear scale.

    Example:
        >>> colorbar_ticks(bar.ax.xaxis, power=-3)
    """
    if log:
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.set_minor_formatter(NullFormatter())
    else:
        # Round steps, and the minus sign of matplotlib rather than a hyphen
        axis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v / 10**power:g}".replace("-", "\N{MINUS SIGN}"))
        )


def fit_height(
    fig: plt.Figure,
    nrows: int,
) -> None:
    r"""Fit the height of a figure of maps to their aspect, removing the space between the rows.

    Arguments:
        fig   : Figure whose first axes is a map, laid out with constrained layout.
        nrows : Number of rows of maps.

    Example:
        >>> fit_height(fig, nrows=3)
    """
    # The constrained layout moves a little at each draw, so the height is fitted until it settles
    ax, settled = fig.axes[0], 0
    for _ in range(12):
        fig.draw_without_rendering()
        cell, used = ax.get_position(original=True), ax.get_position()
        height = fig.get_figheight()
        # A map too short for its cell leaves empty space, a map too narrow needs more height
        missing = (used.height * cell.width / used.width - cell.height) * height
        settled = settled + 1 if abs(missing) < 0.005 else 0
        if settled == 2:
            break
        fig.set_figheight(height + nrows * missing)
