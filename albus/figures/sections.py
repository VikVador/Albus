r"""Sections of a field along a named axis."""

__all__ = [
    "take",
]

from torch import Tensor

from albus.tools import axes, nanmean


def take(
    x: Tensor,
    dims: str,
    axis: str,
    index: int | None = None,
) -> Tensor:
    r"""Take a section of a tensor along a named axis, or its mean along that axis.

    Arguments:
        x     : Input tensor.
        dims  : Space-separated axis names describing the shape of `x`, e.g. "C Z Y X".
        axis  : Name of the axis to cut, e.g. "Z".
        index : Position of the section along `axis`, or None for the mean along `axis`, ignoring NaNs.

    Returns:
        Tensor without the axis `axis`, i.e. with the axes `drop(dims, axis)`.

    Example:
        >>> x = torch.randn(5, 48, 256, 576)  # (C, Z, Y, X)
        >>> take(x, "C Z Y X", "Z", 0).shape  # surface
        torch.Size([5, 256, 576])
        >>> take(x, "C Z Y X", "X", 100).shape  # vertical section
        torch.Size([5, 48, 256])
        >>> take(x, "C Z Y X", "Y").shape  # mean along the latitudes
        torch.Size([5, 48, 576])
    """
    (position,) = axes(dims, axis)
    if index is None:
        return nanmean(x, (position,))

    size = x.shape[position]
    assert -size <= index < size, (
        f"ERROR - Index {index} is out of range for axis '{axis}' of size {size}."
    )

    return x.select(position, index)
