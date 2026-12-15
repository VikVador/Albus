r"""Scores against the lead time: curves of the models, and cards of the metrics per variable."""

__all__ = [
    "plot_cards",
    "plot_curves",
    "plot_scores",
]

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.collections import QuadMesh
from matplotlib.colors import Colormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator
from torch import Tensor

from albus.figures.fields import color_limits, set_depth
from albus.figures.style import GRID, GROUPS, MISSING, MODELS, WIDTH
from albus.figures.variables import METRICS, describe, title
from albus.tools import to_numpy

# fmt: off
#
# ----- A curve is a line with dots, a constant (e.g. a climatology) a dashed line across a panel,
# ----- and the curves beyond the 4 colors repeat them with other dashes
#
_LINE     = dict(linewidth=1.5, marker="o", markersize=3)
_CONSTANT = dict(linestyle="--", marker="")
_DASHES   = ["-", ":", "-."]
#
# ----- Label of the lead time, in days
#
_LEAD_TIME = "Lead Time $[\\mathrm{days}]$"
# fmt: on


def _style(
    name: str,
    index: int,
    constant: bool = False,
) -> dict:
    r"""Choose the line of a curve: the color of a baseline, else a color and dashes by position.

    Arguments:
        name     : Name of the curve, e.g. "persistence".
        index    : Position of the curve among the curves.
        constant : Whether the curve is a constant, drawn as a dashed line without dots.

    Returns:
        style : Options of the line, e.g. its color, dashes and marker.
    """
    color = MODELS.get(name, GROUPS[index % len(GROUPS)])
    dashes = _DASHES[index // len(GROUPS) % len(_DASHES)]

    return _LINE | {"color": color, "linestyle": dashes} | (_CONSTANT if constant else {})


def plot_curves(
    ax: plt.Axes,
    curves: dict[str, Tensor | np.ndarray | float],
    x: Tensor | np.ndarray | None = None,
    log: bool = False,
    styles: dict[str, dict] | None = None,
) -> list[Line2D]:
    r"""Plot a curve per model against an ordered variable, the first model being drawn on top.

    Arguments:
        ax     : Axes to draw on.
        curves : Values (K,) of each model, by name, or a constant drawn as a dashed line.
        x      : Abscissa (K,), e.g. the lead times or the wavenumbers, None for 1, 2, ..., K.
        log    : Whether both axes are logarithmic, e.g. for a power spectrum.
        styles : Options of the line of some models, by name, e.g. {"forecast": {"marker": "s"}}.

    Returns:
        lines : Line of each model.

    Example:
        >>> fig, ax = plt.subplots()
        >>> lines = plot_curves(ax, {"forecast": skill, "climatology": 0.8})
    """
    lines, styles = [], styles or {}
    for i, (name, values) in enumerate(curves.items()):
        values = to_numpy(values)
        style = _style(name, i, values.ndim == 0) | styles.get(name, {})
        options = dict(zorder=len(curves) - i, label=name[0].upper() + name[1:], **style)
        if values.ndim == 0:
            lines.append(ax.axhline(float(values), **options))
        else:
            abscissa = np.arange(1, len(values) + 1) if x is None else to_numpy(x)
            lines.append(ax.plot(abscissa, values, **options)[0])

    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        # The abscissa written in full, e.g. 10 and 100 km, as the depths
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.grid(**GRID)

    return lines


def plot_scores(
    scores: dict[str, dict[str, Tensor | np.ndarray | float]],
    metric: str = "skill",
    ncols: int = 3,
    styles: dict[str, dict] | None = None,
) -> plt.Figure:
    r"""Plot the score of each variable against the lead time, one panel per variable.

    Arguments:
        scores : Score (K,) or constant of each curve, by name, for each variable, by name.
        metric : Metric shown, a key of METRICS, written below the figure.
        ncols  : Number of panels per row.
        styles : Options of the line of some curves, by name, e.g. {"forecast": {"marker": "s"}}.

    Returns:
        fig : Figure with a panel per variable, sharing the lead time, and a legend above.

    Example:
        >>> scores = {"temperature": {"forecast": f, "persistence": p, "climatology": 0.8}}
        >>> fig = plot_scores(scores)
    """
    assert len(scores) > 0, "ERROR - There is no score to plot."
    assert metric in METRICS, f"ERROR - Unknown metric '{metric}'."
    scores = {n: {m: to_numpy(v) for m, v in curves.items()} for n, curves in scores.items()}
    assert all(v.ndim <= 1 for curves in scores.values() for v in curves.values()), (
        "ERROR - Every score must be (K,) or a constant, e.g. averaged over a layer beforehand."
    )
    lengths = {len(v) for curves in scores.values() for v in curves.values() if v.ndim == 1}
    assert len(lengths) <= 1, "ERROR - Every score (K,) must have the same lead times."

    # Each curve keeps its line on every panel, in the order of their first appearance
    models = list(dict.fromkeys(m for curves in scores.values() for m in curves))
    order, styles = {m: j for j, m in enumerate(models)}, styles or {}
    days = np.arange(1, lengths.pop() + 1) if lengths else None
    n = len(scores)
    ncols = min(n, ncols)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(WIDTH, 2.6 * nrows + 1.0), sharex=True, squeeze=False
    )
    # Room between the rows, so that a title does not touch the lead times above
    fig.get_layout_engine().set(h_pad=0.1, hspace=0.06)

    handles = {}
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for i, (ax, (name, curves)) in enumerate(zip(axes.flat, scores.items(), strict=False)):
        lines = plot_curves(
            ax,
            curves,
            styles={
                m: _style(m, order[m], v.ndim == 0) | styles.get(m, {}) for m, v in curves.items()
            },
        )
        for line in lines:
            handles.setdefault(line.get_label(), line)
        # From zero, with some room above the highest curve
        ax.set_ylim(0, 1.05 * max(np.nanmax(v) for v in curves.values()))
        if days is not None:
            ax.set_xticks(days)
        ax.set_title(title(name), fontweight="bold")
        # The lead time only on the last row, even above an empty slot
        if i // ncols == nrows - 1:
            ax.set_xlabel(_LEAD_TIME)
        else:
            ax.tick_params(labelbottom=False)

    # At most 4 curves per row of the legend, so that it stays within the figure
    labels = [m[0].upper() + m[1:] for m in models]
    fig.legend(
        [handles[m] for m in labels], labels, loc="outside upper center", ncols=min(len(models), 4)
    )
    fig.supxlabel(METRICS[metric][1], fontweight="bold")

    return fig


def _plot_card(
    ax: plt.Axes,
    values: np.ndarray,
    cmap: Colormap | str,
    limits: tuple[float, float],
    depth: np.ndarray | None,
    power: int = 0,
) -> QuadMesh:
    r"""Plot a score against the lead time, as a band of numbers or as a field of the depth.

    Arguments:
        ax     : Axes to draw on.
        values : Score of each lead time (K,), or of each lead time and level (K, Z).
        cmap   : Colormap of the score.
        limits : Lower and upper limits of the colors.
        depth  : Depth of each level (Z,) [m], None for a score (K,).
        power  : Power of ten dividing the numbers written, e.g. -4 to write 1.3 for 0.00013.

    Returns:
        mesh : Image of the score, for the colorbar.
    """
    days, small = np.arange(1, len(values) + 1), plt.rcParams["font.size"] - 2
    ax.set_facecolor(MISSING)
    ax.spines[["top", "right"]].set_visible(True)
    options = dict(cmap=cmap, vmin=limits[0], vmax=limits[1], rasterized=True)

    if values.ndim == 1:
        mesh = ax.pcolormesh(np.arange(len(values) + 1) + 0.5, [0, 1], values[None], **options)
        ax.set_yticks([])
        for day, value in zip(days, values, strict=True):
            if np.isfinite(value):
                # White on the dark cells, black on the light ones
                red, green, blue, _ = mesh.cmap(mesh.norm(value))
                dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
                color = "white" if dark else "black"
                text = f"{value / 10**power:.2g}"
                ax.text(day, 0.5, text, ha="center", va="center", fontsize=small, color=color)
    else:
        mesh = ax.pcolormesh(days, depth, values.T, shading="nearest", **options)
        set_depth(ax, depth)

    ax.set_xticks(days)

    return mesh


def _label(
    name: str,
    power: int,
) -> str:
    r"""Write the name of a variable above its unit, scaled by a power of ten if any.

    Arguments:
        name  : Translated name of the variable, e.g. "sea_surface_height".
        power : Power of ten of the numbers, e.g. -3 for a unit of [10^-3 m].

    Returns:
        label : Name and unit on two lines.
    """
    if power == 0:
        return title(name).replace(" $", "\n$")

    variable = describe(name)
    return f"{variable.label}\n$[10^{{{power}}}\\,\\mathrm{{{variable.unit}}}]$"


def _power(
    values: np.ndarray,
) -> int:
    r"""Choose the power of ten of the numbers of a score, 0 unless they are very small or large.

    Arguments:
        values : Values of the score, of any shape.

    Returns:
        power : Power of ten of the smallest positive value, e.g. -4 for 0.00048 written 4.8.
    """
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0 or 0.01 <= positive.max() < 1000:
        return 0

    return int(np.floor(np.log10(positive.min())))


def plot_cards(
    cards: dict[tuple[str, str], dict[str, Tensor | np.ndarray]],
    depth: Tensor | np.ndarray | None = None,
) -> plt.Figure:
    r"""Plot the metrics of the variables against the lead time (and depth), one column per metric.

    Arguments:
        cards : Score (K,) or (K, Z) of each variable, by name, for each (model, metric) column.
        depth : Depth of each level (Z,) [m], required for the scores (K, Z).

    Returns:
        fig : Figure with a row per variable and a column per metric, NaN in gray.

    Example:
        >>> cards = {("forecast", "skill"): {"oxygen": s}, ("forecast", "ratio"): {"oxygen": r}}
        >>> fig = plot_cards(cards, depth)  # s and r with shape (K, Z)
    """
    assert len(cards) > 0, "ERROR - There is no score to plot."
    assert all(metric in METRICS for _, metric in cards), "ERROR - Unknown metric in the columns."
    (first_model, _), first = next(iter(cards.items()))
    names = list(first)
    assert all(set(scores) == set(names) for scores in cards.values()), (
        "ERROR - Every column must hold the same variables."
    )
    cards = {
        key: {name: to_numpy(v) for name, v in scores.items()} for key, scores in cards.items()
    }
    heights = [0.35 if np.ndim(first[name]) == 1 else 1.05 for name in names]
    depth = None if depth is None else to_numpy(depth)
    assert depth is not None or all(
        v.ndim == 1 for scores in cards.values() for v in scores.values()
    ), "ERROR - The depth is required for the scores (K, Z)."

    # The colors of a variable start at 0 and are shared by the columns of the same metric
    highs = {}
    for (_, metric), scores in cards.items():
        for name, values in scores.items():
            high = 2.0 if metric == "ratio" else color_limits(values, positive=True)[1]
            highs[(name, metric)] = max(highs.get((name, metric), 0.0), high)

    # A very small or large score is written in a multiple of its unit, e.g. [10^-3 m], shared by
    # the columns of the variable, the ratio having no unit
    powers = {
        name: _power(
            np.concatenate(
                [v[name].ravel() for (_, m), v in cards.items() if m != "ratio"] or [[]]
            )
        )
        for name in names
    }

    # The first column also holds the names of the variables, so it is wider
    widths = [1.4] + [1.0] * (len(cards) - 1)
    fig = plt.figure(figsize=(WIDTH, sum(heights) + 0.3 * len(names) + 1.2))
    subfigs = fig.subfigures(1, len(cards), squeeze=False, width_ratios=widths)[0]
    for c, (subfig, ((model, metric), scores)) in enumerate(
        zip(subfigs, cards.items(), strict=True)
    ):
        panels = subfig.subplots(
            len(names), 1, sharex=True, gridspec_kw={"height_ratios": heights}, squeeze=False
        )[:, 0]

        for ax, name in zip(panels, names, strict=True):
            power = 0 if metric == "ratio" else powers[name]
            limits = (0.0, highs[(name, metric)])
            mesh = _plot_card(ax, scores[name], METRICS[metric][0], limits, depth, power)
            bar = subfig.colorbar(
                mesh, ax=ax, location="right", aspect=10 if scores[name].ndim == 1 else 20
            )
            # Few ticks, written in the multiple of the unit of the variable
            bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=3 if scores[name].ndim == 1 else 5))
            if power != 0:
                bar.ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda v, _, p=power: f"{v / 10**p:g}")
                )
            if c == 0:
                ax.set_ylabel(
                    _label(name, powers[name]),
                    rotation=0,
                    ha="right",
                    va="center",
                    fontweight="bold",
                )
            if scores[name].ndim > 1 and c > 0:
                ax.tick_params(labelleft=False)

        panels[-1].set_xlabel(_LEAD_TIME)
        subfig.align_ylabels(panels)
        # The model is named only when it differs from the first column
        prefix = "" if model == first_model else f"{model[0].upper() + model[1:]} "
        subfig.suptitle(f"{prefix}{METRICS[metric][1]}", fontweight="bold")

    return fig
