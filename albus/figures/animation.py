r"""Animations: a collection of figures, or a figure updated frame by frame, saved as a GIF."""

__all__ = [
    "animate",
    "gif",
    "render",
]

import matplotlib.pyplot as plt
import numpy as np

from collections.abc import Callable, Sequence
from matplotlib.colors import to_rgb
from pathlib import Path
from PIL import Image

from albus.figures.style import MISSING

# fmt: off
#
# ----- Colors kept exact in the palette of a GIF: white, black and the missing data
#
_EXACT   = [(255, 255, 255), (0, 0, 0), tuple(round(255 * c) for c in to_rgb(MISSING))]
#
# ----- Number of frames the palette is learned on, and stride of their pixels
#
_SAMPLES = 16
_STRIDE  = 2
#
# ----- Number of drawings for the constrained layout to settle before it is frozen
#
_SETTLE  = 3
# fmt: on


def render(
    fig: plt.Figure,
) -> np.ndarray:
    r"""Render a figure as an RGB image.

    Arguments:
        fig : Figure to render.

    Returns:
        image : Pixels of the figure (H, W, 3), in uint8.
    """
    fig.canvas.draw()

    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _palette(
    images: list[np.ndarray],
) -> tuple[Image.Image, list[int]]:
    r"""Build the palette of 256 colors shared by the frames, keeping some colors exact.

    Arguments:
        images : Frames (H, W, 3), in uint8.

    Returns:
        palette : Image holding the palette, to quantize the frames.
        colors  : Colors of the palette, as a flat list of red, green and blue values.
    """
    # The palette is learned on frames spread over the animation, the last one included
    chosen = np.unique(
        np.linspace(0, len(images) - 1, min(len(images), _SAMPLES)).round().astype(int)
    )
    mosaic = Image.fromarray(
        np.concatenate([images[i][::_STRIDE, ::_STRIDE] for i in chosen], axis=0)
    )

    adaptive = 256 - len(_EXACT)
    learned = mosaic.quantize(colors=adaptive, dither=Image.Dither.NONE)
    learned = learned.getpalette()[: 3 * adaptive]
    colors = [c for color in _EXACT for c in color] + learned

    palette = Image.new("P", (1, 1))
    palette.putpalette(colors)

    return palette, colors


def gif(
    frames: Sequence[plt.Figure | np.ndarray],
    path: str | Path,
    duration: float = 0.5,
) -> None:
    r"""Save a collection of figures, or of images, as a looping GIF, one frame each.

    Arguments:
        frames   : Figures, or images (H, W, 3) in uint8, all of the same size in pixels.
        path     : Path to the output `.gif` file.
        duration : Time between two frames [s], with a resolution of 10 ms.

    Example:
        >>> gif([fig_day_1, fig_day_2, fig_day_3], "forecast.gif", duration=0.3)
    """
    images = [frame if isinstance(frame, np.ndarray) else render(frame) for frame in frames]
    assert len(images) > 0, "ERROR - There is no frame to save."
    assert all(image.dtype == np.uint8 for image in images), (
        "ERROR - Every frame must be in uint8."
    )
    assert len({image.shape for image in images}) == 1, (
        "ERROR - Every frame must have the same size."
    )

    palette, colors = _palette(images)

    # The exact colors are set after the quantization, which would merge them with their neighbors
    pictures = []
    for image in images:
        indices = np.array(
            Image.fromarray(image).quantize(palette=palette, dither=Image.Dither.NONE)
        )
        for i, color in enumerate(_EXACT):
            indices[(image == color).all(axis=-1)] = i

        picture = Image.fromarray(indices, mode="P")
        picture.putpalette(colors)
        pictures.append(picture)

    # Identical consecutive frames are merged by Pillow, their durations being added
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pictures[0].save(
        path, save_all=True, append_images=pictures[1:], duration=round(1000 * duration), loop=0
    )


def animate(
    fig: plt.Figure,
    update: Callable[[int], None],
    frames: int,
    path: str | Path,
    duration: float = 0.5,
) -> None:
    r"""Animate a figure, updated frame by frame, and save it as a looping GIF, then close it.

    Arguments:
        fig      : Figure to animate.
        update   : Function updating the figure for the frame `k`, e.g. with `mesh.set_array`.
        frames   : Number of frames.
        path     : Path to the output `.gif` file.
        duration : Time between two frames [s].

    Example:
        >>> fig, ax = plt.subplots()
        >>> mesh = plot_field(ax, fields[0], lon, lat, "viridis", (0.0, 1.0))
        >>> animate(fig, lambda k: mesh.set_array(fields[k]), len(fields), "field.gif")
    """
    try:
        # The layout is settled on the first frame, then frozen, so that the panels never move
        if frames > 0 and fig.get_layout_engine() is not None:
            update(0)
            for _ in range(_SETTLE):
                fig.canvas.draw()
            fig.set_layout_engine("none")

        images = []
        for k in range(frames):
            update(k)
            images.append(render(fig))
    finally:
        plt.close(fig)

    gif(images, path, duration)
