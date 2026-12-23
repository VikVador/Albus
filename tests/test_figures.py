r"""Tests for albus.figures."""

import cartopy.crs as ccrs
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from cartopy.mpl.feature_artist import FeatureArtist
from cartopy.mpl.gridliner import Gridliner
from matplotlib.collections import QuadMesh
from pathlib import Path
from PIL import Image

matplotlib.use("Agg")

from albus.figures import *


def meshes_of(fig: plt.Figure) -> list[QuadMesh]:
    r"""Get the meshes of the panels of a figure, in order, without those of the colorbars.

    Arguments:
        fig : Figure of panels.

    Returns:
        meshes : First mesh of each panel.
    """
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
    r"""Gives quantile limits, from 0 for a positive field and symmetric for a signed field."""
    x = torch.linspace(-1, 3, 1001)
    assert color_limits(x) == pytest.approx((-0.92, 2.92), abs=1e-3)
    assert color_limits(x, positive=True)[0] == 0.0
    low, high = color_limits(x, signed=True)
    assert low == -high


def test_color_limits_ignore_nan() -> None:
    r"""Ignores the land (NaN) and infinite values, and rejects a field without any value."""
    assert color_limits(torch.tensor([0.0, torch.nan, 1.0]), quantile=0.0) == (0.0, 1.0)
    assert color_limits(torch.tensor([0.0, 1.0, 2.0, torch.inf]), quantile=0.0) == (0.0, 2.0)
    with pytest.raises(AssertionError, match="no finite value"):
        color_limits(torch.full((3,), torch.nan))


def test_describe_and_title() -> None:
    r"""Describes a known variable, and asks to describe an unknown one first."""
    assert describe("oxygen").label == "Oxygen"
    with pytest.raises(KeyError, match="Unknown variable .*my_tracer"):
        describe("my_tracer")
    assert title("temperature") == "Temperature $[\\mathrm{^\\circ C}]$"
    assert title("salinity", unit=False).endswith("$[-]$")
    assert title("sea_surface_height", power=-3) == "Sea Surface Height $[10^{-3}\\,\\mathrm{m}]$"


def test_plot_field_masks_land(sea: dict) -> None:
    r"""Masks the land and returns the mesh to update."""
    fig, ax = plt.subplots()
    field = sea["fields"]["temperature"][0]
    mesh = plot_field(ax, field, sea["lon"], sea["lat"], "viridis", (-1.0, 1.0))
    assert mesh.get_array().mask.sum() == 3 * 6
    plt.close(fig)


def test_masked_sets_nan_where_zero() -> None:
    r"""Sets NaN where the mask is zero, broadcasting it, and keeps the field without mask."""
    field = torch.ones(2, 3, 4)
    mask = torch.ones(3, 4)
    mask[0, 0] = 0
    out = masked(field, mask)
    assert out.dtype == np.float32 and np.isnan(out[:, 0, 0]).all()
    assert np.isnan(out).sum() == 2
    assert np.array_equal(masked(np.ones(3), None), np.ones(3))


def test_plot_fields_applies_the_mask(sea: dict) -> None:
    r"""Masks the fields itself when given a mask, also in the limits of the colors."""
    field = torch.zeros(12, 24)
    field[:, :6] = 100.0
    mask = torch.ones(12, 24)
    mask[:, :6] = 0
    fig = plot_fields({"temperature": field}, sea["lon"], sea["lat"], mask=mask)
    mesh = meshes_of(fig)[0]
    assert mesh.get_array().mask.sum() == 12 * 6
    assert mesh.get_clim()[1] < 100.0
    plt.close(fig)


def test_plot_ensemble_applies_the_mask(sea: dict) -> None:
    r"""Masks the truth, the mean and the only member when given a mask."""
    truth = torch.randn(2, 12, 24)
    mask = torch.ones(12, 24)
    mask[:2] = 0
    fig, update = plot_ensemble(
        truth, truth[:, None], sea["lon"], sea["lat"], "salinity", mask=mask
    )
    assert len(meshes_of(fig)) == 3
    assert all(m.get_array().mask.sum() == 2 * 24 for m in meshes_of(fig))
    update(1)
    plt.close(fig)


def test_plot_field_gray_domain_white_outside(sea: dict) -> None:
    r"""Draws the domain in gray below the field, so that only its missing data is gray."""
    fig, ax = plt.subplots()
    field = torch.randn(12, 24)
    field[5, 10] = torch.nan
    mask = torch.ones(12, 24)
    mask[:, :6] = 0
    mesh = plot_field(ax, field, sea["lon"], sea["lat"], "viridis", (-1.0, 1.0), mask=mask)
    domain = ax.collections[1]
    assert ax.collections[0] is mesh and domain.get_zorder() < mesh.get_zorder()
    assert domain.get_array().mask.sum() == 12 * 6
    assert mesh.get_array().mask.sum() == 12 * 6 + 1
    assert matplotlib.colors.same_color(ax.get_facecolor(), "white")
    plt.close(fig)


def test_plot_fields_shares_the_coordinates(sea: dict) -> None:
    r"""Shows the coordinates only on the first column and on the last row."""
    fields = {name: f[:, 5] for name, f in sea["fields"].items()}
    fields["salinity"] = fields["temperature"]
    fields["nitrate"] = fields["oxygen"]
    fig = plot_fields(fields, sea["lon"], sea["depth"], vertical=True, ncols=3, xlabel="Longitude")
    panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    left = [ax.yaxis.get_tick_params()["labelleft"] for ax in panels]
    bottom = [ax.get_xlabel() == "Longitude" for ax in panels]
    assert left == [True, False, False, True, False]
    assert bottom == [False, False, False, True, True]
    plt.close(fig)


def test_new_variable_is_described_first(sea: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Plots a new variable once it is described, with its label, unit and colormap."""
    field = {"tracer": sea["fields"]["temperature"][0]}
    with pytest.raises(KeyError, match="describe it first"):
        plot_fields(field, sea["lon"], sea["lat"])
    monkeypatch.setitem(VARIABLES, "tracer", Variable("Tracer", r"mol\,m^{-3}", "magma"))
    fig = plot_fields(field, sea["lon"], sea["lat"])
    assert fig.axes[0].get_title() == r"Tracer $[\mathrm{mol\,m^{-3}}]$"
    assert meshes_of(fig)[0].get_cmap().name == "magma"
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


def test_plot_fields_contours_with_labels(sea: dict) -> None:
    r"""Draws the isolines asked for a variable, on every row, labeled with their value."""
    fields = {name: torch.stack([f[:, 5]] * 2) for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["depth"], contours={"oxygen": [0.5]}, vertical=True)
    labels = [
        [t.get_text() for t in ax.texts] for ax in fig.axes if ax.get_label() != "<colorbar>"
    ]
    assert all(labels[i] == [] for i in (0, 1, 4, 5))
    assert all(labels[i] and set(labels[i]) == {"0.5"} for i in (2, 3))
    plt.close(fig)
    with pytest.raises(AssertionError, match="contours"):
        plot_fields(fields, sea["lon"], sea["depth"], contours={"salinity": [35.0]})


def test_plot_fields_log_colors(sea: dict) -> None:
    r"""Uses logarithmic colors for the variables asked, from the positive quantiles."""
    fields = {name: f[0].abs() + 1e-3 for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"], log=["oxygen"])
    norms = [type(mesh.norm).__name__ for mesh in meshes_of(fig)]
    assert norms == ["Normalize", "LogNorm", "Normalize"]
    assert meshes_of(fig)[1].norm.vmin > 0
    plt.close(fig)
    with pytest.raises(AssertionError, match="log colors"):
        plot_fields(fields, sea["lon"], sea["lat"], log=["salinity"])


def test_plot_fields_metric_and_errors(sea: dict) -> None:
    r"""Shows a metric with its colormap and label, rejects an unknown metric or uneven rows."""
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
    assert any(isinstance(c, FeatureArtist) for c in fig.axes[0].get_children())
    plt.close(fig)


def test_plot_fields_same_width_any_columns(sea: dict) -> None:
    r"""Keeps the width of the figure for 3 or 4 columns, so that the text keeps its size."""
    fields = {name: f[0] for name, f in sea["fields"].items()}
    three = plot_fields(fields, sea["lon"], sea["lat"])
    four = plot_fields({**fields, "salinity": fields["oxygen"]}, sea["lon"], sea["lat"], ncols=4)
    assert three.get_figwidth() == four.get_figwidth()
    plt.close("all")


@pytest.mark.integration
def test_plot_fields_maps_fill_their_rows(sea: dict) -> None:
    r"""Fits the height of rows of maps to their aspect, leaving no space (needs Natural Earth)."""
    fields = {name: torch.stack([f[0]] * 3) for name, f in sea["fields"].items()}
    fig = plot_fields(
        fields, sea["lon"], sea["lat"], rows=["a", "b", "c"], projection=ccrs.PlateCarree()
    )
    fig.draw_without_rendering()
    cell, used = fig.axes[0].get_position(original=True), fig.axes[0].get_position()
    assert used.height == pytest.approx(cell.height, rel=0.02)
    assert used.width == pytest.approx(cell.width, rel=0.02)
    plt.close(fig)


@pytest.mark.integration
def test_add_geography_ticks_inside_and_grid() -> None:
    r"""Keeps the ticks away from the ends of the region, with a light grid (Natural Earth)."""
    fig = plt.figure()
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    add_geography(ax, (28.0, 34.0, 44.0, 47.0))
    assert list(ax.get_xticks()) == [30.0, 32.0]
    assert list(ax.get_yticks()) == [45.0, 46.0]
    assert sum(isinstance(a, Gridliner) for a in ax.artists) == 1
    plt.close(fig)


def test_plot_curves_colors_and_order() -> None:
    r"""Gives baselines their own colors and draws the first model on top."""
    fig, ax = plt.subplots()
    lines = plot_curves(ax, {"forecast": torch.rand(5), "persistence": torch.rand(5)})
    assert lines[1].get_color() == MODELS["persistence"]
    assert lines[0].get_zorder() > lines[1].get_zorder()
    plt.close(fig)


def test_plot_scores_shares_the_lead_time() -> None:
    r"""Draws a panel per variable sharing the lead time, written only on the last row."""
    scores = {name: {"forecast": torch.rand(7)} for name in ("temperature", "oxygen", "salinity")}
    fig = plot_scores(scores, ncols=2)
    panels = [ax for ax in fig.axes if ax.get_visible()]
    assert len(panels) == 3
    assert [ax.get_xlabel() != "" for ax in panels] == [False, False, True]
    assert panels[0].get_shared_x_axes().joined(panels[0], panels[2])
    plt.close(fig)


def test_plot_cards_bands_and_fields() -> None:
    r"""Draws a column per (model, metric), bands for the surface and fields of the depth."""
    depth = torch.logspace(0, 3, 12)
    cards = {
        ("forecast", "skill"): {
            "sea_surface_height": torch.rand(10),
            "temperature": torch.rand(10, 12),
        },
        ("forecast", "ratio"): {
            "sea_surface_height": torch.rand(10) * 2,
            "temperature": torch.rand(10, 12) * 2,
        },
        ("reconstruction", "skill"): {
            "sea_surface_height": torch.rand(10),
            "temperature": torch.rand(10, 12),
        },
    }
    fig = plot_cards(cards, depth)
    meshes = meshes_of(fig)
    assert len(meshes) == 6
    # The two columns of skill share their colors for a variable
    assert meshes[0].get_clim() == meshes[4].get_clim()
    plt.close(fig)


def test_plot_ensemble_updates(sea: dict) -> None:
    r"""Shows the truth, the mean and a single row of members, the lead time in the first title."""
    truth = torch.randn(4, 12, 24)
    members = truth[:, None] + 0.1 * torch.randn(4, 5, 12, 24)
    fig, update = plot_ensemble(
        truth, members, sea["lon"], sea["lat"], "temperature", titles=("Reference", "Mean")
    )
    meshes = meshes_of(fig)
    assert len(meshes) == 2 + 4
    first = meshes[0].get_array().copy()
    update(2)
    assert not np.allclose(first, meshes[0].get_array())
    assert fig.axes[0].get_title() == "Reference $(t + 3)$"
    assert fig.axes[1].get_title() == "Mean" and fig.axes[2].get_title() == "Member 1"
    assert not any(ax.texts for ax in fig.axes)
    plt.close(fig)


def test_plot_frames_share_colors(sea: dict) -> None:
    r"""Keeps the colors of every frame, the unit included, and replaces the values of each row."""
    # The second frame is 100 times larger, hence outside the colors of the first one alone
    truth = 1e-3 * torch.rand(12, 24)
    fields = {"sea_surface_height": torch.stack([truth, 100 * truth])[:, None].repeat(1, 2, 1, 1)}
    fig, update = plot_frames(fields, sea["lon"], sea["lat"], rows=["Truth", "Forecast"])
    limits = color_limits(fields["sea_surface_height"], signed=True)
    meshes, text = meshes_of(fig), fig.axes[0].get_title()
    assert len(meshes) == 2
    for k in range(2):
        update(k)
        assert all(mesh.get_clim() == limits for mesh in meshes)
        assert all(np.allclose(mesh.get_array(), 100**k * truth) for mesh in meshes)
    assert fig.axes[0].get_title() == text
    with pytest.raises(AssertionError, match=r"must be in \[0, 1\]"):
        update(2)
    plt.close(fig)


def test_plot_frames_applies_the_mask(sea: dict) -> None:
    r"""Leaves the land empty on every frame."""
    mask = torch.ones(12, 24)
    mask[:3, :6] = 0
    fields = {"temperature": torch.randn(3, 12, 24)}
    fig, update = plot_frames(fields, sea["lon"], sea["lat"], mask=mask)
    update(2)
    assert np.array_equal(meshes_of(fig)[0].get_array().mask, mask.numpy() == 0)
    plt.close(fig)


def test_plot_frames_redraws_the_isolines(sea: dict) -> None:
    r"""Moves the isolines with the fields, without keeping those of the other frames."""
    slope = sea["lon"].expand(10, 24)
    fields = {"oxygen": torch.stack([slope, slope - 3.0, slope - 100.0])}
    fig, update = plot_frames(
        fields, sea["lon"], sea["depth"], vertical=True, contours={"oxygen": [32.0]}
    )
    ax = fig.axes[0]
    count = len(ax.collections)
    for k, position in enumerate([32.0, 35.0]):
        update(k)
        assert len(ax.collections) == count and len(ax.texts) == 1
        lines = [c for c in ax.collections if list(getattr(c, "levels", [])) == [32.0]]
        assert len(lines) == 1
        assert np.allclose(lines[0].get_paths()[0].vertices[:, 0], position, atol=1e-3)
    plt.close(fig)


@pytest.mark.integration
def test_plot_frames_animates_maps(sea: dict, tmp_path: Path) -> None:
    r"""Saves maps with isolines as a GIF with a frame per day, all of the same size."""
    fields = {
        "oxygen": sea["fields"]["oxygen"][:3] * torch.tensor([1.0, 10.0, 100.0])[:, None, None]
    }
    fig, update = plot_frames(
        fields, sea["lon"], sea["lat"], projection=ccrs.PlateCarree(), contours={"oxygen": [0.5]}
    )
    animate(fig, update, 3, tmp_path / "maps.gif")
    assert Image.open(tmp_path / "maps.gif").n_frames == 3


def test_gif_keeps_exact_colors_and_frames(tmp_path: Path) -> None:
    r"""Saves the frames of a GIF and keeps the gray of missing data, black and white exact."""
    frames = [np.full((20, 30, 3), 128, dtype=np.uint8) for _ in range(3)]
    for k, frame in enumerate(frames):
        frame[:5, :5] = (211, 211, 211)
        frame[5:10, :5] = (0, 0, 0)
        frame[10:, k * 5 : k * 5 + 5] = (255, 255, 255)

    path = tmp_path / "a" / "x.gif"
    gif(frames, path, duration=0.2)
    image = Image.open(path)
    assert image.n_frames == 3 and image.info["duration"] == 200
    image.seek(2)
    pixels = np.asarray(image.convert("RGB"))
    assert tuple(pixels[0, 0]) == (211, 211, 211) and tuple(pixels[6, 0]) == (0, 0, 0)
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
    # The first frame is shown once more to settle the layout
    assert seen[-4:] == [0, 1, 2, 3]
    assert Image.open(tmp_path / "m.gif").n_frames == 4


def test_animate_freezes_the_layout(sea: dict, tmp_path: Path) -> None:
    r"""Keeps every panel at the same place from one frame to the next."""
    truth = torch.randn(4, 12, 24)
    members = truth[:, None] + torch.randn(4, 4, 12, 24)
    fig, update = plot_ensemble(truth, members, sea["lon"], sea["lat"], "temperature")
    boxes = []

    def step(k: int) -> None:
        boxes.append(tuple(fig.axes[0].get_position().bounds))
        update(k)

    animate(fig, step, 4, tmp_path / "e.gif")
    assert len(set(boxes[1:])) == 1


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
    land = tuple(round(255 * c) for c in matplotlib.colors.to_rgb(MISSING))
    frames = [np.full((20, 30, 3), 100 + 40 * k, dtype=np.uint8) for k in range(2)]
    for frame in frames:
        frame[:4, :4] = land

    gif(frames, tmp_path / "l.gif")
    assert tuple(np.asarray(Image.open(tmp_path / "l.gif").convert("RGB"))[0, 0]) == land


def test_gif_identical_frames_keep_their_duration(tmp_path: Path) -> None:
    r"""Merges identical consecutive frames, summing their durations, rounded to 10 ms."""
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


def test_plot_ensemble_section_xlabel(sea: dict) -> None:
    r"""Writes the label of the horizontal axis below the last row of a section."""
    truth = torch.randn(2, 10, 24)
    fig, _ = plot_ensemble(
        truth, truth[:, None], sea["lon"], sea["depth"], "salinity", vertical=True, xlabel="Lon"
    )
    labels = [ax.get_xlabel() for ax in fig.axes if ax.get_label() != "<colorbar>"]
    assert labels == ["", "", "Lon"]
    plt.close(fig)


def test_plot_ensemble_relative_difference(sea: dict) -> None:
    r"""Shows the relative difference to the mean [%] next to it, with its own signed colorbar."""
    truth = torch.rand(3, 12, 24) + 1.0
    members = truth[:, None] * 1.1 * torch.ones(3, 2, 1, 1)
    fig, update = plot_ensemble(
        truth, members, sea["lon"], sea["lat"], "temperature", difference=True
    )
    difference = meshes_of(fig)[-1]
    assert np.allclose(difference.get_array().compressed(), -10.0, atol=1e-3)
    low, high = difference.get_clim()
    assert low == -high and difference.get_cmap().name == "RdBu_r"
    update(2)
    plt.close(fig)
    with pytest.raises(AssertionError, match="at least 4"):
        plot_ensemble(
            truth, members, sea["lon"], sea["lat"], "temperature", ncols=3, difference=True
        )
    with pytest.raises(AssertionError, match="signed variable"):
        plot_ensemble(truth, members, sea["lon"], sea["lat"], "velocity_x", difference=True)


def test_plot_fields_signed_and_ratio_limits(sea: dict) -> None:
    r"""Centers signed fields on zero with a diverging colormap, and gives the ratio (0, 2)."""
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


def test_plot_scores_colors_and_shapes() -> None:
    r"""Keeps the color of a curve on every panel, and rejects scores which are not (K,)."""
    scores = {
        "temperature": {"forecast": torch.rand(5), "persistence": torch.rand(5)},
        "oxygen": {"persistence": torch.rand(5), "forecast": torch.rand(5)},
    }
    fig = plot_scores(scores, ncols=2)
    colors = [[line.get_color() for line in ax.lines] for ax in fig.axes if ax.lines]
    assert colors[0] == colors[1][::-1]
    plt.close(fig)
    with pytest.raises(AssertionError, match="layer"):
        plot_scores({"temperature": {"forecast": torch.rand(5, 3)}})


def test_plot_ensemble_needs_three_columns(sea: dict) -> None:
    r"""Rejects fewer than 3 columns, which would leave no room beside the mean."""
    truth = torch.randn(2, 12, 24)
    with pytest.raises(AssertionError, match="at least 3"):
        plot_ensemble(truth, truth[:, None], sea["lon"], sea["lat"], "salinity", ncols=2)


def test_set_depth_from_the_surface_and_few_levels() -> None:
    r"""Puts a level at 0 m on the top edge, and labels the ends when no power of ten is inside."""
    fig, ax = plt.subplots()
    set_depth(ax, np.array([0.0, 5.0, 50.0, 500.0]))
    assert ax.get_ylim() == (500.0, 5.0)
    set_depth(ax, np.array([2.0, 3.0, 4.0, 5.0]))
    assert list(ax.get_yticks()) == [2.0, 5.0]
    plt.close(fig)


def test_plot_cards_small_numbers_as_power_of_ten() -> None:
    r"""Writes very small scores in a multiple of their unit, given once next to the variable."""
    cards = {
        ("forecast", "skill"): {"sea_surface_height": torch.linspace(1e-4, 3e-4, 5)},
        ("forecast", "ratio"): {"sea_surface_height": torch.linspace(0.5, 1.5, 5)},
    }
    fig = plot_cards(cards)
    numbers = [t.get_text() for t in fig.axes[0].texts]
    assert numbers[0] == "1" and numbers[-1] == "3"
    assert fig.axes[0].get_ylabel() == "Sea Surface Height\n$[10^{-4}\\,\\mathrm{m}]$"
    # The ratio has no unit, so it keeps its numbers
    assert [t.get_text() for t in fig.axes[2].texts][0] == "0.5"
    plt.close(fig)


def test_plot_curves_draws_a_light_grid() -> None:
    r"""Draws the same light grid as the maps on every curve panel."""
    fig, ax = plt.subplots()
    plot_curves(ax, {"forecast": torch.rand(5)})
    assert all(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_xgridlines()[0].get_alpha() == GRID["alpha"]
    plt.close(fig)


def test_plot_scores_constant_and_many_curves() -> None:
    r"""Draws a constant as a dashed line, repeats the 4 colors with dots, and wraps the legend."""
    curves = {f"model {i}": torch.rand(5) for i in range(5)} | {"climatology": 0.5}
    fig = plot_scores({"temperature": curves, "oxygen": curves}, ncols=2)
    lines = fig.axes[0].lines
    assert lines[-1].get_linestyle() == "--" and lines[-1].get_marker() in ("", "None")
    assert lines[4].get_color() == lines[0].get_color() and lines[4].get_linestyle() == ":"
    legend = fig.legends[0]
    assert len(legend.get_texts()) == 6 and legend._ncols == 4
    plt.close(fig)
    fig = plot_scores({"temperature": {"climatology": 0.5, "persistence": 0.7}})
    assert len(fig.axes[0].lines) == 2
    plt.close(fig)


def test_plot_scores_custom_styles() -> None:
    r"""Changes the line of a curve on every panel, its legend included."""
    scores = {name: {"forecast": torch.rand(5)} for name in ("temperature", "oxygen")}
    fig = plot_scores(scores, styles={"forecast": {"marker": "s"}})
    assert all(ax.lines[0].get_marker() == "s" for ax in fig.axes)
    assert fig.legends[0].legend_handles[0].get_marker() == "s"
    plt.close(fig)


def test_set_style_scales_every_text() -> None:
    r"""Enlarges every text by the same number of points, then restores the default sizes."""
    set_style(fontsize=11)
    assert plt.rcParams["font.size"] == 11 and plt.rcParams["xtick.labelsize"] == 10
    set_style()
    assert plt.rcParams["font.size"] == 10 and plt.rcParams["axes.titlesize"] == 10.5


def test_plot_field_section_draws_the_edge_of_the_domain(sea: dict) -> None:
    r"""Draws the edge of the domain of a section in black, as the coasts of a map."""
    fig, ax = plt.subplots()
    mask = torch.ones(10, 24)
    mask[6:, :4] = 0
    plot_field(
        ax, torch.randn(10, 24), sea["lon"], sea["depth"], "viridis", (0.0, 1.0), mask, True
    )
    edges = [c for c in ax.collections if hasattr(c, "levels")]
    assert len(edges) == 1 and matplotlib.colors.same_color(edges[0].get_edgecolor()[0], "black")
    plt.close(fig)


@pytest.mark.integration
def test_plot_fields_colorbars_as_wide_as_maps(sea: dict) -> None:
    r"""Draws the colorbars as wide as their maps, small values in a multiple of their unit."""
    fields = {name: 1e-3 * f[0].abs() for name, f in sea["fields"].items()}
    fig = plot_fields(fields, sea["lon"], sea["lat"], projection=ccrs.PlateCarree(), ncols=2)
    fig.draw_without_rendering()
    maps = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    bars = [ax for ax in fig.axes if ax.get_label() == "<colorbar>"]
    for ax, bar in zip(maps, bars, strict=True):
        assert abs(ax.get_position().width - bar.get_position().width) * fig.get_figwidth() < 0.01
        assert "10^{-" in ax.get_title()
        assert all(
            float(t.get_text().replace("\N{MINUS SIGN}", "-")) == 0
            or abs(float(t.get_text().replace("\N{MINUS SIGN}", "-"))) >= 0.1
            for t in bar.xaxis.get_ticklabels()
            if t.get_text()
        )
    plt.close(fig)


def test_power_of_ten_only_for_small_or_large_values() -> None:
    r"""Gives the power of the smallest magnitude for small or large values, else 0."""
    assert power_of_ten(np.array([0.0012, -0.03, np.nan])) == -3
    assert power_of_ten(np.array([2500.0, 8000.0])) == 3
    assert power_of_ten(np.array([0.2, 35.0])) == 0
    assert power_of_ten(np.array([0.0, np.nan])) == 0


def test_colorbar_ticks_log_written_in_full() -> None:
    r"""Writes the ticks of a logarithmic colorbar in full, without a power of ten."""
    fig, ax = plt.subplots()
    mesh = ax.pcolormesh(np.logspace(-1, 1, 16).reshape(4, 4), norm=matplotlib.colors.LogNorm())
    bar = fig.colorbar(mesh, location="bottom")
    colorbar_ticks(bar.ax.xaxis, log=True)
    fig.draw_without_rendering()
    labels = [t.get_text() for t in bar.ax.xaxis.get_ticklabels() if t.get_text()]
    assert "1" in labels and all("10^" not in label for label in labels)
    plt.close(fig)
