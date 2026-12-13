r"""Scores against the lead time: curves of the models, and cards of the metrics per variable."""

__all__ = [
    "plot_cards",
    "plot_curves",
    "plot_scores",
]

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.collections import QuadMesh
from matplotlib.lines import Line2D
from torch import Tensor

from albus.figures.fields import color_limits, set_depth
from albus.figures.style import GROUPS, LAND, MODELS
from albus.figures.variables import METRICS, title
from albus.tools import to_numpy

# fmt: off
#
_LINE  = dict(linewidth=1.5, marker="o", markersize=3)
_MARKS = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, linestyle="none", color="black", markeredgewidth=1, clip_on=False)
# fmt: on


def _color(
    name: str,
    index: int,
) -> str:
    r"""Choose the color of a model, its own if it is a baseline, else the one of its position.

    Arguments:
        name  : Name of the model, e.g. "persistence".
        index : Position of the model among the models.

    Returns:
        color : Color of the model.
    """
    return MODELS.get(name, GROUPS[index % len(GROUPS)])


def plot_curves(
    ax: plt.Axes,
    curves: dict[str, Tensor | np.ndarray],
    x: Tensor | np.ndarray | None = None,
    log: bool = False,
    colors: dict[str, str] | None = None,
) -> list[Line2D]:
    r"""Plot a curve per model against an ordered variable, the first model being drawn on top.

    Arguments:
        ax     : Axes to draw on.
        curves : Values (K,) of each model, by its name, the baselines ("persistence", "climatology",
                 "reconstruction") having their own colors.
        x      : Abscissa (K,), e.g. the lead times or the wavenumbers, None for 1, 2, ..., K.
        log    : Whether both axes are logarithmic, e.g. for a power spectrum.
        colors : Color of each model, by its name, None for the default ones.

    Returns:
        lines : Line of each model.

    Example:
        >>> fig, ax = plt.subplots()
        >>> lines = plot_curves(ax, {"forecast": skill, "persistence": baseline})
    """
    lines = []
    for i, (name, values) in enumerate(curves.items()):
        values = to_numpy(values)
        abscissa = np.arange(1, len(values) + 1) if x is None else to_numpy(x)
        color = _color(name, i) if colors is None else colors[name]
        lines.append(
            ax.plot(abscissa, values, color=color, zorder=len(curves) - i, label=name, **_LINE)[0]
        )

    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")

    return lines


def _break(
    top: plt.Axes,
    bottom: plt.Axes,
) -> None:
    r"""Join two axes stacked vertically by a break of their y axis, drawn as // on both sides.

    Arguments:
        top    : Upper axes.
        bottom : Lower axes.
    """
    top.spines.bottom.set_visible(False)
    bottom.spines.top.set_visible(False)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    top.plot([0, 1], [0, 0], transform=top.transAxes, **_MARKS)
    bottom.plot([0, 1], [1, 1], transform=bottom.transAxes, **_MARKS)


def plot_scores(
    scores: dict[str, dict[str, Tensor | np.ndarray]],
    layers: list[str] | None = None,
    metric: str = "skill",
    ncols: int = 4,
) -> plt.Figure:
    r"""Plot the score of each variable against the lead time, the models being compared on each panel.

    Arguments:
        scores : Score (K,) or (K, L) of each model, by its name, for each variable, by its translated
                 name, L being the number of layers (e.g. 0-200 m and below).
        layers : Name of each of the L layers, stacked from the surface and joined by breaks of the y axis.
        metric : Metric shown ("skill", "spread" or "ratio"), written below the figure.
        ncols  : Number of panels per row.

    Returns:
        fig : Figure with a panel per variable and a legend above.

    Example:
        >>> scores = {"temperature": {"forecast": f, "persistence": p}}  # (K,) each
        >>> fig = plot_scores(scores)
    """
    assert len(scores) > 0, "ERROR - There is no score to plot."
    assert metric in METRICS, f"ERROR - Unknown metric '{metric}'."
    n, depth = len(scores), len(layers or [None])
    shapes = {to_numpy(v).shape[1:] for curves in scores.values() for v in curves.values()}
    assert shapes <= {()} | ({(depth,)} if layers else set()), (
        f"ERROR - Every score must be (K,) or (K, {depth}) for the layers {layers}, got {shapes}."
    )

    # Each model keeps its color on every panel, in the order of their first appearance
    models = list(dict.fromkeys(m for curves in scores.values() for m in curves))
    colors = {m: _color(m, j) for j, m in enumerate(models)}
    ncols = min(n, ncols)
    nrows = -(-n // ncols)
    fig = plt.figure(figsize=(3.4 * ncols, (1.5 + 0.7 * depth) * nrows + 0.8))
    grid = fig.add_gridspec(nrows, ncols)

    for i, (name, curves) in enumerate(scores.items()):
        cell = grid[i // ncols, i % ncols].subgridspec(depth, 1, hspace=0.1)
        panels = [fig.add_subplot(cell[0])]
        panels += [fig.add_subplot(cell[k], sharex=panels[0]) for k in range(1, depth)]

        for k, ax in enumerate(panels):
            values = {
                model: to_numpy(v) if v.ndim == 1 else to_numpy(v)[:, k]
                for model, v in curves.items()
            }
            lines = plot_curves(ax, values, colors=colors)
            ax.set_ylim(bottom=0)
            ax.set_xticks(lines[0].get_xdata())
            if layers is not None and i % ncols == 0:
                ax.set_ylabel(layers[k], fontweight="bold")
            if k > 0:
                _break(panels[k - 1], ax)

        panels[0].set_title(title(name), fontweight="bold")
        if i + ncols >= n:
            panels[-1].set_xlabel("Lead Time $[\\mathrm{days}]$")

    handles = [Line2D([], [], color=colors[m], **_LINE) for m in models]
    fig.legend(
        handles, [m.capitalize() for m in models], loc="outside upper center", ncols=len(models)
    )
    fig.supxlabel(METRICS[metric][1], fontsize=11, fontweight="bold")

    return fig


def _plot_card(
    ax: plt.Axes,
    values: np.ndarray,
    cmap: str,
    limits: tuple[float, float],
    depth: np.ndarray | None,
) -> QuadMesh:
    r"""Plot a score against the lead time, as a band of numbers or as a field of the depth.

    Arguments:
        ax     : Axes to draw on.
        values : Score of each lead time (K,), or of each lead time and level (K, Z).
        cmap   : Colormap of the score.
        limits : Lower and upper limits of the colors.
        depth  : Depth of each level (Z,) [m], None for a score (K,).

    Returns:
        mesh : Image of the score, for the colorbar.
    """
    days = np.arange(1, len(values) + 1)
    ax.set_facecolor(LAND)
    options = dict(cmap=cmap, vmin=limits[0], vmax=limits[1], rasterized=True)

    if values.ndim == 1:
        mesh = ax.pcolormesh(np.arange(len(values) + 1) + 0.5, [0, 1], values[None], **options)
        ax.set_yticks([])
        for day, value in zip(days, values, strict=True):
            if np.isfinite(value):
                ax.text(day, 0.5, f"{value:.2g}", ha="center", va="center", fontsize=7)
    else:
        mesh = ax.pcolormesh(days, depth, values.T, shading="nearest", **options)
        set_depth(ax, depth)

    ax.set_xticks(days)

    return mesh


def plot_cards(
    cards: dict[tuple[str, str], dict[str, Tensor | np.ndarray]],
    depth: Tensor | np.ndarray | None = None,
) -> plt.Figure:
    r"""Plot the metrics of the variables against the lead time (and the depth), one column per metric.

    Arguments:
        cards : Score (K,) or (K, Z) of each variable, by its translated name, for each column, by its
                (model, metric) with the metric "skill", "spread" or "ratio", e.g. ("forecast", "skill")
                and ("reconstruction", "skill"). Columns of the same metric share their colors.
        depth : Depth of each level (Z,) [m], required for the scores (K, Z).

    Returns:
        fig : Figure with a row per variable (a band of numbers for a score (K,)) and a column per metric, NaN in gray.

    Example:
        >>> cards = {("forecast", "skill"): {"temperature": s}, ("forecast", "ratio"): {"temperature": r}}
        >>> fig = plot_cards(cards, depth)  # s and r with shape (K, Z)
    """
    assert len(cards) > 0, "ERROR - There is no score to plot."
    assert all(metric in METRICS for _, metric in cards), "ERROR - Unknown metric in the columns."
    names = list(next(iter(cards.values())))
    assert all(set(scores) == set(names) for scores in cards.values()), (
        "ERROR - Every column must hold the same variables."
    )
    cards = {
        key: {name: to_numpy(v) for name, v in scores.items()} for key, scores in cards.items()
    }
    heights = [0.35 if cards[next(iter(cards))][name].ndim == 1 else 1.05 for name in names]
    depth = None if depth is None else to_numpy(depth)
    assert depth is not None or all(
        v.ndim == 1 for scores in cards.values() for v in scores.values()
    ), "ERROR - The depth is required for the scores (K, Z)."

    # The colors of a variable are shared by the columns of the same metric
    limits = {}
    for (_, metric), scores in cards.items():
        for name, values in scores.items():
            old = limits.get((name, metric), (0.0, 0.0))
            new = (0.0, 2.0) if metric == "ratio" else color_limits(values, positive=True)
            limits[(name, metric)] = (0.0, max(old[1], new[1]))

    fig = plt.figure(figsize=(4.5 * len(cards), sum(heights) + 0.3 * len(names) + 1.2))
    for c, (subfig, ((model, metric), scores)) in enumerate(
        zip(fig.subfigures(1, len(cards), squeeze=False)[0], cards.items(), strict=True)
    ):
        panels = subfig.subplots(
            len(names), 1, sharex=True, gridspec_kw={"height_ratios": heights}, squeeze=False
        )[:, 0]

        for ax, name in zip(panels, names, strict=True):
            mesh = _plot_card(ax, scores[name], METRICS[metric][0], limits[(name, metric)], depth)
            subfig.colorbar(
                mesh, ax=ax, location="right", aspect=10 if scores[name].ndim == 1 else 20
            )
            if c == 0:
                ax.set_ylabel(
                    title(name).replace(" $", "\n$"),
                    rotation=0,
                    ha="right",
                    va="center",
                    fontweight="bold",
                )
            if scores[name].ndim > 1 and c > 0:
                ax.tick_params(labelleft=False)

        panels[-1].set_xlabel("Lead Time $[\\mathrm{days}]$")
        prefix = "" if model == next(iter(cards))[0] else f"{model.capitalize()} "
        subfig.suptitle(f"{prefix}{METRICS[metric][1]}", fontweight="bold")

    return fig
