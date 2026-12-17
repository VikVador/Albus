r"""Ensemble forecast against the ground truth, one frame per lead time."""

__all__ = [
    "plot_ensemble",
]

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import torch

from collections.abc import Callable
from torch import Tensor

from albus.figures.fields import (
    color_limits,
    colorbar_ticks,
    fit_height,
    masked,
    panel_height,
    plot_field,
    power_of_ten,
)
from albus.figures.style import WIDTH
from albus.figures.variables import ERROR, describe, title
from albus.tools import to_numpy


def plot_ensemble(
    truth: Tensor | np.ndarray,
    members: Tensor | np.ndarray,
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    variable: str,
    mask: Tensor | np.ndarray | None = None,
    projection: ccrs.Projection | None = None,
    vertical: bool = False,
    ncols: int = 4,
    xlabel: str | None = None,
    titles: tuple[str, str] = ("Ground Truth", "Ensemble Mean"),
    difference: bool = False,
) -> tuple[plt.Figure, Callable[[int], None]]:
    r"""Plot the ground truth and the mean of an ensemble forecast above a row of its members.

    Arguments:
        truth      : Ground truth of each lead time (K, A, B), NaN where undefined.
        members    : Members of each lead time (K, M, A, B), the first `ncols` being shown.
        x          : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y          : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        variable   : Translated name of the variable, e.g. "temperature".
        mask       : Mask of the domain (A, B), zero outside it, or None to use the NaNs.
        projection : Cartopy projection for maps, None for sections.
        vertical   : Whether `y` is a depth [m], shown on a logarithmic axis, the surface on top.
        ncols      : Number of panels per row, at least 3 (4 with the difference and its colorbar).
        xlabel     : Label of the horizontal axis of the sections.
        titles     : Titles of the ground truth and of the mean, e.g. ("Simulation", "Mean").
        difference : Whether to show the relative difference (truth - mean) / truth [%].

    Returns:
        fig    : Figure at the first lead time, written next to the title of the ground truth.
        update : Function showing the lead time `k` (from 0) on `fig`, to give to `animate`.

    Example:
        >>> projection = ccrs.PlateCarree()
        >>> fig, update = plot_ensemble(truth, members, lon, lat, "oxygen", projection=projection)
        >>> animate(fig, update, len(truth), "ensemble.gif")
    """
    assert ncols >= (4 if difference else 3), (
        f"ERROR - ncols must be at least {4 if difference else 3}, got {ncols}."
    )
    truth, members = torch.as_tensor(masked(truth, mask)), torch.as_tensor(masked(members, mask))
    assert members.ndim == 4, f"ERROR - members must have 4 axes (K, M, A, B), got {members.ndim}."

    info = describe(variable)
    assert not (difference and info.signed), (
        f"ERROR - The relative difference is undefined for a signed variable, got '{variable}'."
    )
    limits = color_limits(truth, signed=info.signed)
    mean = members.nanmean(dim=1)
    panels = {titles[0]: truth, titles[1]: mean}
    panels |= {f"Member {m + 1}": members[:, m] for m in range(min(ncols, members.shape[1]))}

    # The ground truth and the mean on top, a single row of members below, and a single colorbar
    nrows = 2
    fig = plt.figure(figsize=(WIDTH, panel_height(x, y, projection, WIDTH / ncols) * nrows + 0.8))
    # Room between the rows, so that the titles of the members stand apart from the panels above
    fig.get_layout_engine().set(h_pad=0.1, hspace=0.04)
    meshes, axes = [], []

    for i, (name, field) in enumerate(panels.items()):
        row, column = (0, i) if i < 2 else (1, i - 2)
        ax = fig.add_subplot(nrows, ncols, row * ncols + column + 1, projection=projection)
        mesh = plot_field(
            ax,
            field[0],
            x,
            y,
            info.cmap,
            limits,
            mask=mask,
            vertical=vertical,
            left=column == 0,
            bottom=row == 1,
        )
        meshes.append(mesh)
        axes.append(ax)
        # Every panel but the ground truth, whose title also gives the lead time
        if i > 0:
            ax.set_title(name)
        if xlabel is not None and row == 1 and projection is None:
            ax.set_xlabel(xlabel)

    clock = axes[0].set_title("")
    bar = fig.colorbar(meshes[0], ax=axes, location="bottom", aspect=60, shrink=1.0)
    power = power_of_ten(np.array(limits))
    bar.set_label(title(variable, power=power), fontweight="bold")
    colorbar_ticks(bar.ax.xaxis, power)
    fields = list(panels.values())

    if difference:
        relative = 100 * (truth - mean) / truth
        ax = fig.add_subplot(nrows, ncols, 3, projection=projection)
        mesh = plot_field(
            ax,
            relative[0],
            x,
            y,
            ERROR,
            color_limits(relative, signed=True),
            mask=mask,
            vertical=vertical,
            left=False,
            bottom=False,
        )
        ax.set_title("Relative Difference")
        # The colorbar sits in the empty place on the right, out of the layout, as tall as a panel
        cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])
        cax.set_in_layout(False)
        side = fig.colorbar(mesh, cax=cax)
        side.set_label(r"$[\%]$", rotation=270, va="bottom")
        colorbar_ticks(side.ax.yaxis)
        meshes.append(mesh)
        fields.append(relative)

    def update(k: int) -> None:
        r"""Show a lead time on the figure.

        Arguments:
            k : Lead time, from 0 to K - 1.
        """
        assert 0 <= k < len(truth), (
            f"ERROR - The lead time must be in [0, {len(truth) - 1}], got {k}."
        )
        for mesh, field in zip(meshes, fields, strict=True):
            mesh.set_array(np.ma.masked_invalid(to_numpy(field[k])))
        clock.set_text(f"{titles[0]} $(t + {k + 1})$")

    update(0)
    if projection is not None:
        fit_height(fig, nrows)

    return fig, update
