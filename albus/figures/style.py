r"""Style, colours and saving of the figures."""

__all__ = [
    "GROUPS",
    "LAND",
    "MODELS",
    "MUTED",
    "save",
    "set_style",
]

import matplotlib.pyplot as plt

from pathlib import Path

# fmt: off
#
# ----- Colourblind-safe colours, grey for a reference and one colour per baseline of a forecast
#
GROUPS = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
MUTED  = "#9a9a9a"
LAND   = "lightgray"
MODELS = {
    "persistence"    : "#808080",
    "climatology"    : "#000000",
    "reconstruction" : "#009E73",
}
# fmt: on


def set_style() -> None:
    r"""Set the style of every figure: sizes, mathematics in Computer Modern, no frame nor grid."""
    plt.rcParams.update({
        "font.size": 10,
        "mathtext.fontset": "cm",
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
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
