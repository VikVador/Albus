r"""Style, colors and saving of the figures."""

__all__ = [
    "GRID",
    "GROUPS",
    "MISSING",
    "MODELS",
    "WIDTH",
    "save",
    "set_style",
]

import matplotlib.pyplot as plt

from pathlib import Path

# fmt: off
#
# ----- Colorblind-safe colors, light gray for the missing data inside a domain (outside it stays
# ----- white) and one color per baseline of a forecast
#
GROUPS  = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
MISSING = "lightgray"
MODELS  = {
    "persistence"    : "#808080",
    "climatology"    : "#000000",
    "reconstruction" : "#CC79A7",
}
#
# ----- A very light grid on every panel, and one width for every figure, so that the text keeps
# ----- its size once the figures are put in a page [in]
#
GRID  = dict(color="black", linewidth=0.5, alpha=0.1)
WIDTH = 11.4
# fmt: on


def set_style(
    fontsize: float = 10.0,
) -> None:
    r"""Set the style of every figure: sizes, mathematics in Computer Modern, no frame nor grid.

    Arguments:
        fontsize : Size of the text [pt], titles, ticks and legends following it.

    Example:
        >>> set_style(fontsize=11)
    """
    plt.rcParams.update({
        "font.size": fontsize,
        "mathtext.fontset": "cm",
        "axes.titlesize": fontsize + 0.5,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "figure.titlesize": fontsize + 1,
        "figure.labelsize": fontsize + 1,
        "legend.frameon": False,
        "axes.titlepad": 8,
        "axes.labelpad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 110,
        "figure.constrained_layout.use": True,
        "svg.hashsalt": "albus",
    })


def save(
    fig: plt.Figure,
    path: str | Path,
) -> None:
    r"""Save a figure as a PDF and as a PNG with the same name, then close it.

    Arguments:
        fig  : Figure to save.
        path : Path of the figure, its suffix being replaced by `.pdf` and `.png`.

    Example:
        >>> save(fig, "figures/skill.pdf")  # figures/skill.pdf and figures/skill.png
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=256)
    plt.close(fig)
