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


def test_gif_follows_colormaps_changing_along_the_animation(tmp_path: Path) -> None:
    r"""Keeps the colors of every frame close to the original, even when the colormap changes."""
    rng = np.random.default_rng(0)
    cmaps = ["viridis", "magma", "Blues", "Greens", "coolwarm", "cividis"]
    frames = []
    for name in cmaps * 4:
        fig, ax = plt.subplots(figsize=(2, 2))
        ax.pcolormesh(rng.random((8, 8)), cmap=name)
        frames.append(render(fig))
        plt.close(fig)

    gif(frames, tmp_path / "c.gif")
    image = Image.open(tmp_path / "c.gif")
    image.seek(image.n_frames - 1)
    error = np.abs(np.asarray(image.convert("RGB")).astype(float) - frames[-1].astype(float))
    assert error.mean() < 6.0


def test_gif_keeps_the_land_color(tmp_path: Path) -> None:
    r"""Keeps the color of the land exact, as it is shared by every map."""
    land = tuple(round(255 * c) for c in matplotlib.colors.to_rgb(LAND))
    frames = [np.full((20, 30, 3), 100 + 40 * k, dtype=np.uint8) for k in range(2)]
    for frame in frames:
        frame[:4, :4] = land

    gif(frames, tmp_path / "l.gif")
    assert tuple(np.asarray(Image.open(tmp_path / "l.gif").convert("RGB"))[0, 0]) == land


def test_gif_identical_frames_keep_their_duration(tmp_path: Path) -> None:
    r"""Merges identical consecutive frames, summing their durations, and rounds the duration to 10 ms."""
    frames = [np.full((10, 10, 3), 7, dtype=np.uint8)] * 4
    gif(frames, tmp_path / "i.gif", duration=0.25)
    image = Image.open(tmp_path / "i.gif")
    assert image.n_frames == 1 and image.info["duration"] == 1000


def test_gif_rejects_other_types(tmp_path: Path) -> None:
    r"""Raises an explicit error for frames which are not in uint8."""
    with pytest.raises(AssertionError, match="uint8"):
        gif([np.zeros((4, 4, 3), dtype=np.float32)], tmp_path / "f.gif")


def test_animate_closes_the_figure_on_error(tmp_path: Path) -> None:
    r"""Closes the figure even if the update fails."""
    fig = plt.figure()

    def update(k: int) -> None:
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        animate(fig, update, 2, tmp_path / "e.gif")
    assert not plt.fignum_exists(fig.number)


def test_plot_ensemble_marks_the_worst_skill_in_red(sea: dict) -> None:
    r"""Writes in red the skill of the mean or of the median, whichever is the worst."""
    truth = torch.randn(3, 12, 24)
    members = truth[:, None] + torch.randn(3, 4, 12, 24)
    fig, _ = plot_ensemble(truth, members, sea["lon"], sea["lat"], "temperature")
    skills = [t for ax in fig.axes for t in ax.texts if t.get_text().startswith("Skill = ")]
    assert sorted(t.get_color() for t in skills) == ["red", "white"]
    plt.close(fig)


def test_plot_ensemble_single_member(sea: dict) -> None:
    r"""Draws the truth, the mean, the median and the only member."""
    truth = torch.randn(2, 12, 24)
    fig, update = plot_ensemble(truth, truth[:, None], sea["lon"], sea["lat"], "salinity")
    assert len(meshes_of(fig)) == 4
    update(1)
    plt.close(fig)


def test_plot_fields_signed_and_ratio_limits(sea: dict) -> None:
    r"""Centers signed fields on zero with a diverging colormap, and gives the ratio the limits (0, 2)."""
    fields = {"temperature": sea["fields"]["temperature"][0] + 5.0}
    fig = plot_fields(fields, sea["lon"], sea["lat"], signed=True)
    low, high = meshes_of(fig)[0].get_clim()
    assert low == -high and meshes_of(fig)[0].get_cmap().name == "RdBu_r"
    plt.close(fig)

    fig = plot_fields(fields, sea["lon"], sea["lat"], metric="ratio")
    assert meshes_of(fig)[0].get_clim() == (0.0, 2.0)
    plt.close(fig)


def test_plot_cards_single_column_and_errors() -> None:
    r"""Draws a single column, and explains what is missing or unknown."""
    fig = plot_cards({("forecast", "skill"): {"temperature": torch.rand(5)}})
    assert len(meshes_of(fig)) == 1
    plt.close(fig)
    with pytest.raises(AssertionError, match="depth is required"):
        plot_cards({("forecast", "skill"): {"temperature": torch.rand(5, 4)}})
    with pytest.raises(AssertionError, match="Unknown metric"):
        plot_cards({("forecast", "mse"): {"temperature": torch.rand(5)}})


def test_plot_scores_colors_and_layers() -> None:
    r"""Keeps the color of a model on every panel, and rejects scores which do not match the layers."""
    scores = {
        "temperature": {"forecast": torch.rand(5), "persistence": torch.rand(5)},
        "oxygen": {"persistence": torch.rand(5), "forecast": torch.rand(5)},
    }
    fig = plot_scores(scores, ncols=2)
    colors = [[line.get_color() for line in ax.lines] for ax in fig.axes if ax.lines]
    assert colors[0] == colors[1][::-1]
    plt.close(fig)
    with pytest.raises(AssertionError, match="layers"):
        plot_scores({"temperature": {"forecast": torch.rand(5, 3)}}, layers=["a", "b"])


def test_plot_ensemble_needs_three_columns(sea: dict) -> None:
    r"""Rejects fewer than 3 columns, which would stack the median on the members."""
    truth = torch.randn(2, 12, 24)
    with pytest.raises(AssertionError, match="at least 3"):
        plot_ensemble(truth, truth[:, None], sea["lon"], sea["lat"], "salinity", ncols=2)


def test_set_depth_from_the_surface_and_few_levels() -> None:
    r"""Puts a level at 0 m on the top edge, and labels the ends when no power of ten is in the range."""
    fig, ax = plt.subplots()
    set_depth(ax, np.array([0.0, 5.0, 50.0, 500.0]))
    assert ax.get_ylim() == (500.0, 5.0)
    set_depth(ax, np.array([2.0, 3.0, 4.0, 5.0]))
    assert list(ax.get_yticks()) == [2.0, 5.0]
    plt.close(fig)


def test_color_limits_ignore_infinite_values() -> None:
    r"""Ignores infinite values, like NaNs."""
    low, high = color_limits(torch.tensor([0.0, 1.0, 2.0, float("inf")]), quantile=0.0)
    assert (low, high) == (0.0, 2.0)
