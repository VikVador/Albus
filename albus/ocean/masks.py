r"""Masks selecting a part of an ocean domain: a layer of depth, or a range of bathymetry."""

__all__ = [
    "bathymetry",
    "mask_columns",
    "mask_layer",
]

import torch

from torch import Tensor


def _levels(
    depth: Tensor,
    mask: Tensor,
) -> Tensor:
    r"""Shape the depth of each level so that it broadcasts with a mask (Z, ...).

    Arguments:
        depth : Depth of each level (Z,) [m].
        mask  : Mask of the domain (Z, ...).

    Returns:
        depth : Depth of each level (Z, 1, ..., 1) [m].
    """
    depth = torch.as_tensor(depth, dtype=torch.float32, device=mask.device)
    assert depth.ndim == 1 and len(depth) == mask.shape[0], (
        f"ERROR - The depth must be (Z,) with Z = {mask.shape[0]}, got {tuple(depth.shape)}."
    )

    return depth.reshape(-1, *[1] * (mask.ndim - 1))


def bathymetry(
    mask: Tensor,
    depth: Tensor,
) -> Tensor:
    r"""Compute the depth of the deepest wet level of each water column.

    Arguments:
        mask  : Mask of the domain (Z, ...), zero on land, e.g. (Z, Y, X) or a section (Z, X).
        depth : Depth of each level (Z,) [m].

    Returns:
        bathymetry : Depth of the deepest wet level of each column (...), 0 on land [m].

    Example:
        >>> mask = torch.tensor([[1, 1], [1, 0], [0, 0]])  # (Z, X)
        >>> bathymetry(mask, torch.tensor([5.0, 50.0, 500.0]))
        tensor([50.,  5.])
    """
    mask = torch.as_tensor(mask) != 0

    return (mask * _levels(depth, mask)).amax(dim=0)


def mask_layer(
    mask: Tensor,
    depth: Tensor,
    top: float,
    bottom: float,
) -> Tensor:
    r"""Select the wet points between two depths, e.g. from 0 to 150 m.

    Arguments:
        mask   : Mask of the domain (Z, ...), zero on land.
        depth  : Depth of each level (Z,) [m].
        top    : Upper depth of the layer, included [m].
        bottom : Lower depth of the layer, included [m].

    Returns:
        mask : Mask of the layer (Z, ...), zero outside it, to give to the metrics.

    Example:
        >>> layer = mask_layer(mask, depth, 0, 150)  # (Z, Y, X)
        >>> rmse = root_mean_square_error(x, y, "K Z Y X", "Z Y X", mask=layer)
    """
    assert top < bottom, f"ERROR - The top must be above the bottom, got {top} and {bottom}."
    mask = torch.as_tensor(mask) != 0
    levels = _levels(depth, mask)

    return mask & (levels >= top) & (levels <= bottom)


def mask_columns(
    mask: Tensor,
    depth: Tensor,
    shallowest: float = 0.0,
    deepest: float = float("inf"),
) -> Tensor:
    r"""Select the water columns whose bathymetry is in a range, e.g. the shelf or the basin.

    Arguments:
        mask       : Mask of the domain (Z, ...), zero on land.
        depth      : Depth of each level (Z,) [m].
        shallowest : Smallest bathymetry of the columns kept, included [m].
        deepest    : Largest bathymetry of the columns kept, excluded [m].

    Returns:
        mask : Mask of the columns (Z, ...), zero elsewhere, to give to the metrics.

    Example:
        >>> shelf = mask_columns(mask, depth, deepest=200)  # (Z, Y, X)
        >>> basin = mask_columns(mask, depth, shallowest=200)
        >>> rmse = root_mean_square_error(x, y, "K Y X", "Y X", mask=shelf[0])  # At the surface
    """
    assert shallowest < deepest, (
        f"ERROR - The range of bathymetry is empty, got {shallowest} and {deepest}."
    )
    mask = torch.as_tensor(mask) != 0
    floor = bathymetry(mask, depth)

    return mask & (floor >= shallowest) & (floor < deepest)
