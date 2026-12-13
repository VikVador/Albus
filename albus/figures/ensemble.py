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

from albus.figures.fields import color_limits, panel_height, plot_field
from albus.figures.variables import describe, title
from albus.metrics import root_mean_square_error
from albus.tools import to_numpy

# fmt: off
#
_TEXT = dict(va="top", color="white", fontsize=8, fontweight="bold", bbox=dict(facecolor="black", edgecolor="none", pad=1), zorder=4)
# fmt: on


def _corner(
    ax: plt.Axes,
    right: bool,
) -> plt.Annotation:
    r"""Write an empty text, to fill, in the upper left or upper right corner of a panel.

    Arguments:
        ax    : Axes to write on.
        right : Whether the corner is the upper right one, else the upper left one.

    Returns:
        text : Text of the corner.
    """
    return ax.annotate(
        "",
        xy=(float(right), 1),
        xytext=(-2 if right else 2, -2),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="right" if right else "left",
        **_TEXT,
    )


def plot_ensemble(
    truth: Tensor | np.ndarray,
    members: Tensor | np.ndarray,
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    variable: str,
    projection: ccrs.Projection | None = None,
    vertical: bool = False,
    ncols: int = 4,
) -> tuple[plt.Figure, Callable[[int], None]]:
    r"""Plot the ground truth, the mean and the median of an ensemble forecast, and its members.

    Arguments:
        truth      : Ground truth of each lead time (K, A, B), NaN where undefined.
        members    : Members of each lead time (K, M, A, B).
        x          : Horizontal coordinates, (B,) or (A, B), e.g. longitudes [°].
        y          : Vertical coordinates, (A,) or (A, B), e.g. latitudes [°] or depths [m].
        variable   : Translated name of the variable, e.g. "temperature".
        projection : Cartopy projection for maps, None for sections.
        vertical   : Whether `y` is a depth [m], shown on a logarithmic axis, the surface on top.
        ncols      : Number of members per row.

    Returns:
        fig    : Figure at the first lead time, with the skill of the mean and median in their corner.
        update : Function showing the lead time `k` (from 0) on `fig`, to give to `animate`.

    Example:
        >>> fig, update = plot_ensemble(truth, members, lon, lat, "temperature", ccrs.PlateCarree())
        >>> animate(fig, update, len(truth), "ensemble.gif")
    """
    assert ncols >= 3, f"ERROR - ncols must be at least 3, got {ncols}."
    truth, members = torch.as_tensor(truth), torch.as_tensor(members)
    assert members.ndim == 4, f"ERROR - members must have 4 axes (K, M, A, B), got {members.ndim}."

    # The skill of the mean and of the median against the ground truth, at each lead time
    stats = {
        "Ensemble Mean": members.nanmean(dim=1),
        "Ensemble Median": members.nanquantile(0.5, dim=1),
    }
    skills = [root_mean_square_error(truth, s, dims="K A B", reduce="A B") for s in stats.values()]

    info = describe(variable)
    limits = color_limits(truth, signed=info.signed)
    panels = {"Ground Truth": truth, **stats}
    panels |= {f"Member {m + 1}": members[:, m] for m in range(members.shape[1])}

    # The ground truth, the mean and the median on top, then the members, with a single colorbar
    nrows = 1 + -(-members.shape[1] // ncols)
    fig = plt.figure(figsize=(3.6 * ncols, panel_height(x, y, projection, 3.6) * nrows + 0.8))
    meshes, counters, values = [], [], []

    for i, (name, fields) in enumerate(panels.items()):
        row, column = (0, i) if i < 3 else (1 + (i - 3) // ncols, (i - 3) % ncols)
        ax = fig.add_subplot(nrows, ncols, row * ncols + column + 1, projection=projection)
        meshes.append(
            plot_field(
                ax, fields[0], x, y, info.cmap, limits, vertical, column == 0, row == nrows - 1
            )
        )

        if i < 3:
            ax.set_title(name, fontweight="bold")
        counters.append(_corner(ax, right=False))
        if i in (1, 2):
            values.append(_corner(ax, right=True))

    fig.colorbar(
        meshes[0], ax=fig.axes, location="bottom", aspect=40, shrink=0.8, label=title(variable)
    )
    fields = list(panels.values())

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

        worst = max(skills, key=lambda s: s[k])
        for text, skill in zip(values, skills, strict=True):
            text.set_text(f"Skill = {skill[k]:.4f}")
            text.set_color("red" if skill is worst else "white")

        for counter in counters:
            counter.set_text(f"+{k + 1}")

    update(0)

    return fig, update
