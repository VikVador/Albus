r"""Tests for albus.figures."""

import cartopy.crs as ccrs
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from pathlib import Path
from PIL import Image

matplotlib.use("Agg")

from albus.figures import *


def meshes_of(fig: plt.Figure) -> list:
    r"""Meshes of the panels of a figure, in order, without those of the colorbars."""
    return [
        ax.collections[0] for ax in fig.axes if ax.collections and ax.get_label() != "<colorbar>"
    ]


@pytest.fixture
def sea() -> dict:
    r"""Fields of 3 variables on a small sea (Z, Y, X) with land (NaN) and a vertical axis."""
    torch.manual_seed(0)
    lon, lat, depth = (
        torch.linspace(28, 40, 24),
        torch.linspace(41, 46, 12),
        torch.logspace(0, 3, 10),
    )
    mask = torch.ones(10, 12, 24)
    mask[:, :3, :6] = torch.nan
    names = ["temperature", "oxygen", "velocity_x"]
    fields = {name: torch.randn(10, 12, 24) * mask for name in names}

    return dict(lon=lon, lat=lat, depth=depth, fields=fields)


def test_take_surface_and_section() -> None:
    r"""Takes the surface along Z and a vertical section along X, leaving the other axes."""
    x = torch.randn(5, 48, 16, 32)
    assert take(x, "C Z Y X", "Z", 0).shape == (5, 16, 32)
    assert torch.equal(take(x, "C Z Y X", "X", 3), x[..., 3])


def test_take_mean_ignores_nan() -> None:
    r"""Averages along the axis when no index is given, ignoring NaNs."""
    x = torch.tensor([[1.0, torch.nan], [3.0, 5.0]])
    assert torch.allclose(take(x, "Y X", "X"), torch.tensor([1.0, 4.0]))


def test_take_out_of_range() -> None:
    r"""Raises an explicit error for an index out of range."""
    with pytest.raises(AssertionError, match="out of range"):
        take(torch.zeros(3, 4), "Y X", "X", 4)


def test_color_limits_modes() -> None:
    r"""Gives quantile limits, a null lower limit for a positive field and symmetric ones for a signed field."""
    x = torch.linspace(-1, 3, 1001)
    assert color_limits(x) == pytest.approx((-0.92, 2.92), abs=1e-3)
    assert color_limits(x, positive=True)[0] == 0.0
    low, high = color_limits(x, signed=True)
    assert low == -high


def test_color_limits_ignore_nan() -> None:
    r"""Ignores the land (NaN) and rejects a field without any value."""
    assert color_limits(torch.tensor([0.0, torch.nan, 1.0]), quantile=0.0) == (0.0, 1.0)
    with pytest.raises(AssertionError, match="no finite value"):
        color_limits(torch.full((3,), torch.nan))


def test_describe_and_title() -> None:
    r"""Describes a known variable, and gives a generic description to an unknown one."""
    assert describe("oxygen").label == "Oxygen"
    assert describe("my_tracer").label == "My tracer"
    assert title("temperature") == "Temperature $[\\mathrm{^\\circ C}]$"
    assert title("my_tracer") == "My tracer"
    assert title("salinity", unit=False).endswith("$[-]$")


def test_plot_field_masks_land(sea: dict) -> None:
    r"""Masks the land and returns the mesh to update."""
    fig, ax = plt.subplots()
    field = sea["fields"]["temperature"][0]
    mesh = plot_field(ax, field, sea["lon"], sea["lat"], "viridis", (-1.0, 1.0))
    assert mesh.get_array().mask.sum() == 3 * 6
    plt.close(fig)


def test_plot_fields_one_panel_per_variable(sea: dict) -> None:
    r"""Draws a panel and a colorbar per variable, with their titles."""
    fields = {name: f[0] for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"])
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == [title(name) for name in fields]
    assert len(fig.axes) == 2 * len(fields)
    plt.close(fig)


def test_plot_fields_rows_share_colors(sea: dict) -> None:
    r"""Compares rows with the same colors, one colorbar per variable, rows named on the left."""
    fields = {name: torch.stack([f[0], f[0] * 2]) for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"], rows=["Truth", "Forecast"])
    images = meshes_of(fig)
    assert len(images) == 2 * len(fields)
    assert images[0].get_clim() == images[1].get_clim()
    assert fig.axes[0].get_ylabel() == "Truth"
    plt.close(fig)


def test_plot_fields_vertical_section(sea: dict) -> None:
    r"""Draws a section with a logarithmic depth axis, the surface on top."""
    fields = {name: f[:, 5] for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["depth"], vertical=True, xlabel="Longitude")
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert ax.get_ylim()[0] > ax.get_ylim()[1]
    plt.close(fig)


def test_plot_fields_metric_and_errors(sea: dict) -> None:
    r"""Shows a metric with its colormap and label, and rejects an unknown metric or inconsistent rows."""
    fields = {name: f[0].abs() for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"], metric="skill")
    assert "Skill" in fig._supxlabel.get_text()
    plt.close(fig)
    with pytest.raises(AssertionError, match="Unknown metric"):
        plot_fields(fields, sea["lon"], sea["lat"], metric="mse")
    with pytest.raises(AssertionError, match="row names"):
        plot_fields({"temperature": torch.ones(2, 12, 24)}, sea["lon"], sea["lat"], rows=["a"])


@pytest.mark.integration
def test_plot_fields_map_with_geography(sea: dict) -> None:
    r"""Draws maps on cartopy axes, with coastlines (needs the Natural Earth data)."""
    fields = {name: f[0] for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"], projection=ccrs.PlateCarree())
    fig.canvas.draw()
    assert fig.axes[0].get_xlabel() == ""
    plt.close(fig)


def test_plot_curves_colors_and_order() -> None:
    r"""Gives baselines their own colors and draws the first model on top."""
    fig, ax = plt.subplots()
    lines = plot_curves(ax, {"forecast": torch.rand(5), "persistence": torch.rand(5)})
    assert lines[1].get_color() == MODELS["persistence"]
    assert lines[0].get_zorder() > lines[1].get_zorder()
    plt.close(fig)


def test_plot_scores_layers() -> None:
    r"""Stacks one axis per layer, joined by breaks, for each variable."""
    scores = {
        name: {"forecast": torch.rand(10, 2), "climatology": torch.rand(10, 2)}
        for name in ("temperature", "oxygen")
    }
    fig = plot_scores(scores, layers=["0-200 m", "> 200 m"], ncols=2)
    assert len([ax for ax in fig.axes if ax.get_title() or ax.get_ylabel() or ax.lines]) == 4
    plt.close(fig)


def test_plot_scores_without_layers() -> None:
    r"""Draws a single panel per variable for scores of shape (K,)."""
    scores = {"temperature": {"forecast": torch.rand(7)}}
    fig = plot_scores(scores)
    assert len(fig.axes) == 1
    plt.close(fig)


def test_plot_cards_bands_and_fields() -> None:
    r"""Draws a column per (model, metric), bands for the surface and fields of the depth."""
    depth = torch.logspace(0, 3, 12)
    cards = {
        ("forecast", "skill"): {"ssh": torch.rand(10), "temperature": torch.rand(10, 12)},
        ("forecast", "ratio"): {"ssh": torch.rand(10) * 2, "temperature": torch.rand(10, 12) * 2},
        ("reconstruction", "skill"): {"ssh": torch.rand(10), "temperature": torch.rand(10, 12)},
    }
    fig = plot_cards(cards, depth)
    meshes = meshes_of(fig)
    assert len(meshes) == 6
    # The two columns of skill share their colors for a variable
    assert meshes[0].get_clim() == meshes[4].get_clim()
    plt.close(fig)


def test_plot_ensemble_updates(sea: dict) -> None:
    r"""Shows the truth, the mean, the median and the members, updated at each lead time."""
    truth = torch.randn(4, 12, 24)
    members = truth[:, None] + 0.1 * torch.randn(4, 5, 12, 24)
    fig, update = plot_ensemble(truth, members, sea["lon"], sea["lat"], "temperature")
    meshes = meshes_of(fig)
    assert len(meshes) == 3 + 5
    first = meshes[0].get_array().copy()
    update(2)
    assert not np.allclose(first, meshes[0].get_array())
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "+3" in texts and any(t.startswith("Skill = ") for t in texts)
    plt.close(fig)


def test_gif_keeps_exact_colors_and_frames(tmp_path: Path) -> None:
    r"""Saves the frames of a GIF and keeps pure red, black and white exact."""
    frames = [np.full((20, 30, 3), 128, dtype=np.uint8) for _ in range(3)]
    for k, frame in enumerate(frames):
        frame[:5, :5] = (255, 0, 0)
        frame[5:10, :5] = (0, 0, 0)
        frame[10:, k * 5 : k * 5 + 5] = (255, 255, 255)

    path = tmp_path / "a" / "x.gif"
    gif(frames, path, duration=0.2)
    image = Image.open(path)
    assert image.n_frames == 3 and image.info["duration"] == 200
    image.seek(2)
    pixels = np.asarray(image.convert("RGB"))
    assert tuple(pixels[0, 0]) == (255, 0, 0) and tuple(pixels[6, 0]) == (0, 0, 0)
    assert tuple(pixels[12, 11]) == (255, 255, 255)


def test_gif_accepts_figures_and_rejects_sizes(tmp_path: Path) -> None:
    r"""Renders figures as frames, and rejects frames of different sizes."""
    figures = [plt.figure(figsize=(2, 1)) for _ in range(2)]
    for k, fig in enumerate(figures):
        fig.text(0.1 + 0.4 * k, 0.5, "day")
    gif(figures, tmp_path / "f.gif")
    assert Image.open(tmp_path / "f.gif").n_frames == 2
    with pytest.raises(AssertionError, match="same size"):
        gif([np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8)], tmp_path / "g.gif")
    plt.close("all")


def test_animate_updates_each_frame(tmp_path: Path) -> None:
    r"""Calls the update for each frame and saves a GIF with as many frames."""
    fig, ax = plt.subplots(figsize=(2, 2))
    mesh = ax.pcolormesh(np.zeros((4, 4)), vmin=0, vmax=1)
    seen = []
    animate(
        fig,
        lambda k: (seen.append(k), mesh.set_array(np.full((4, 4), k / 4))),
        4,
        tmp_path / "m.gif",
    )
    assert seen == [0, 1, 2, 3]
    assert Image.open(tmp_path / "m.gif").n_frames == 4


def test_save_writes_pdf_and_png(tmp_path: Path) -> None:
    r"""Writes the same figure as a PDF and a PNG, then closes it."""
    fig, ax = plt.subplots()
    ax.plot([0, 1])
    save(fig, tmp_path / "out" / "fig.pdf")
    assert (tmp_path / "out" / "fig.pdf").exists() and (tmp_path / "out" / "fig.png").exists()
    assert not plt.fignum_exists(fig.number)
