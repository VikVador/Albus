r"""Tests for albus.ocean.masks."""

import pytest
import torch

from albus.ocean.masks import bathymetry, mask_columns, mask_layer


@pytest.fixture
def basin() -> dict:
    r"""A section (Z, X) of 4 levels: land, a shelf of 2 levels and a deep column of 4 levels."""
    mask = torch.tensor([[0, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 1]])
    depth = torch.tensor([10.0, 100.0, 300.0, 1000.0])

    return dict(mask=mask, depth=depth)


def test_bathymetry_deepest_wet_level(basin: dict) -> None:
    r"""Gives the depth of the deepest wet level of each column, 0 on land."""
    assert torch.equal(
        bathymetry(basin["mask"], basin["depth"]), torch.tensor([0.0, 100.0, 1000.0])
    )


def test_mask_layer_keeps_wet_points_between_depths(basin: dict) -> None:
    r"""Keeps the wet points between two depths, both included, in every column."""
    layer = mask_layer(basin["mask"], basin["depth"], 0, 100)
    assert torch.equal(layer, torch.tensor([[0, 1, 1], [0, 1, 1], [0, 0, 0], [0, 0, 0]]).bool())
    with pytest.raises(AssertionError, match="top"):
        mask_layer(basin["mask"], basin["depth"], 100, 0)


def test_mask_columns_shelf_and_deep_basin(basin: dict) -> None:
    r"""Splits the columns at a bathymetry, the shelf and the basin covering the domain once."""
    shelf = mask_columns(basin["mask"], basin["depth"], deepest=200)
    deep = mask_columns(basin["mask"], basin["depth"], shallowest=200)
    assert torch.equal(shelf[0], torch.tensor([False, True, False]))
    assert torch.equal(deep[0], torch.tensor([False, False, True]))
    assert torch.equal(shelf | deep, basin["mask"].bool())
    assert not (shelf & deep).any()


def test_masks_on_a_volume() -> None:
    r"""Broadcasts the depth on a volume (Z, Y, X), and rejects a depth of the wrong length."""
    mask = torch.ones(3, 2, 4)
    mask[2, 0] = 0
    depth = torch.tensor([5.0, 50.0, 500.0])
    assert torch.equal(bathymetry(mask, depth), torch.tensor([[50.0] * 4, [500.0] * 4]))
    shelf = mask_columns(mask, depth, deepest=200)
    assert shelf[:2, 0].all() and not shelf[2, 0].any() and not shelf[:, 1].any()
    with pytest.raises(AssertionError, match="depth"):
        bathymetry(mask, torch.ones(4))
