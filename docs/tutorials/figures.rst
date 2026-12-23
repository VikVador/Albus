Figures
=======

The module :mod:`albus.figures` draws the diagnostics of a model: fields on maps and sections, scores against the lead time, and animations of fields and of ensemble forecasts. Every figure has the same width and the same text size, so that figures put side by side in a paper or a report look alike, whatever their number of rows and columns.

The figures below show 10 days of July 2021 of a NEMO simulation of the Black Sea, with its land-sea mask. The ensemble forecasts are synthetic: smooth random perturbations of the simulation, made only to illustrate the functions.

Style and variables
-------------------

Importing :mod:`albus.figures` sets the style of every figure: sizes, mathematics in Computer Modern, no frame nor grid by default. :func:`~albus.figures.set_style` changes the size of every text at once, and :func:`~albus.figures.save` writes a figure as a PDF and a PNG.

.. code-block:: python

   import albus.figures as F

   F.set_style(fontsize=11)            # every text one point larger
   F.save(fig, "figures/skill.pdf")    # figures/skill.pdf and figures/skill.png

Each variable has a name, a unit and a colormap in :data:`~albus.figures.VARIABLES`, and each metric a colormap in :data:`~albus.figures.METRICS`. A variable that is not described raises an error: describe it once, and every figure uses it.

.. code-block:: python

   import matplotlib

   F.VARIABLES["ice"] = F.Variable("Sea Ice Fraction", "-", matplotlib.colormaps["Blues"], False)

.. figure:: ../images/figures-catalog.png
   :width: 100%

   **The variables already described.** Each variable with its label, its unit and its colormap; signed variables (e.g. currents) use a colormap centered on zero.

.. figure:: ../images/figures-metrics.png
   :width: 100%

   **The metrics and the errors.** Light for a perfect score (a null skill or spread, a spread-skill ratio of 1), darker away from it; signed errors are white at zero.

Maps and sections
-----------------

:func:`~albus.figures.plot_fields` draws one panel per variable, each with its colormap and its colorbar, limited to the 2% and 98% quantiles. The mask leaves the land white, and a NaN inside the domain (e.g. under clouds) is gray. Very small or very large values are written in a multiple of their unit, e.g. [10⁻³ m], as on the score cards.

.. code-block:: python

   import cartopy.crs as ccrs

   fields = {"temperature": t, "salinity": s, "chlorophyll": c, "oxygen": o, "sea_surface_height": h}
   fig = F.plot_fields(fields, lon, lat, mask=mask, projection=ccrs.PlateCarree())

.. figure:: ../images/figures-maps.png
   :width: 100%

   **Surface fields of the Black Sea on 1 July 2021.** One panel per variable, wrapped over 3 columns.

Fields of shape (R, Y, X) are compared on R rows that share their colors, e.g. the simulation, the forecast and a baseline.

.. code-block:: python

   rows = {name: torch.stack([truth[name], forecast[name], persistence[name]]) for name in names}
   fig = F.plot_fields(rows, lon, lat, mask=mask, rows=["Simulation", "Forecast (+9)", "Persistence"], projection=ccrs.PlateCarree())

.. figure:: ../images/figures-rows.png
   :width: 100%

   **The simulation, a forecast at 9 days and the persistence.** Each column shares its colors, so that the rows compare directly.

Signed fields, such as errors or increments, are centered on zero with a diverging colormap.

.. code-block:: python

   errors = {name: forecast[name] - truth[name] for name in names}
   fig = F.plot_fields(errors, lon, lat, mask=mask, signed=True, projection=ccrs.PlateCarree())

.. figure:: ../images/figures-errors.png
   :width: 100%

   **Errors of a forecast at 9 days.** Red where the forecast is too high, blue where it is too low.

Without a projection, the fields are vertical sections, the depth on a logarithmic axis with the surface on top. Isolines of chosen values are drawn and labeled, e.g. hypoxia (62.5 mmol m⁻³) and the bottom of the oxic layer (20 mmol m⁻³). The functions of :mod:`~albus.figures.sections` take a section, or a mean, out of a volume.

.. code-block:: python

   # Along the row 82 of the grid (43 °N), the simulation above the forecast
   sections = {name: torch.stack([F.take(truth[name], "Z Y X", "Y", 82), F.take(forecast[name], "Z Y X", "Y", 82)]) for name in names}
   fig = F.plot_fields(sections, lon, depth, mask=mask[:, 82], rows=["Simulation", "Forecast (+9)"], vertical=True, xlabel=r"Longitude $[^\circ\mathrm{E}]$", contours={"oxygen": [20.0, 62.5]})

.. figure:: ../images/figures-sections.png
   :width: 100%

   **Section along 43 °N, simulation against forecast.** The white isolines of oxygen mark hypoxia and the bottom of the oxic layer; the edge of the domain is drawn in black.

With `metric`, the fields are maps of a score, colored as such: from zero for the skill and the spread, from 0 to 2 for the spread-skill ratio.

.. code-block:: python

   from albus.metrics import skill

   fields = {name: skill(truth[name], members[name], "N Y X", "N", "") for name in names}
   fig = F.plot_fields(fields, lon, lat, mask=mask, metric="skill", projection=ccrs.PlateCarree())

.. figure:: ../images/figures-metric.png
   :width: 100%

   **Skill of the ensemble at 9 days.** The lower, the better, as the arrow next to the name of the metric says.

Scores against the lead time
----------------------------

:func:`~albus.figures.plot_scores` draws one panel per variable, the curves sharing the lead time and their colors on every panel. The scores are computed beforehand, for instance over a region with the masks of :mod:`albus.ocean.masks`; a constant, such as a climatology, is a dashed line.

.. code-block:: python

   from albus.ocean import mask_columns

   shelf = mask_columns(mask, depth, deepest=200)  # water columns shallower than 200 m
   scores = {name: {"forecast (shelf)": s, "forecast (deep basin)": d, "persistence (shelf)": p} for name in names}
   fig = F.plot_scores(scores, metric="skill")

.. figure:: ../images/figures-scores.png
   :width: 100%

   **Skill of a forecast against the lead time, over the shelf and the deep basin.** One panel per surface variable, with the persistence of the shelf as a baseline.

:func:`~albus.figures.plot_cards` gathers the metrics of every variable in a single figure: a band of numbers for a score of the surface, a field of the lead time and the depth for a score in 3D. Very small scores are written in a multiple of their unit, e.g. [10⁻³ m].

.. code-block:: python

   cards = {("forecast", "skill"): skills, ("forecast", "spread"): spreads, ("forecast", "ratio"): ratios}
   fig = F.plot_cards(cards, depth)

.. figure:: ../images/figures-cards.png
   :width: 100%

   **Skill, spread and spread-skill ratio of every variable.** The surface variables as bands, the others against the depth.

:func:`~albus.figures.plot_curves` draws curves on any axes, for instance power spectra on logarithmic axes.

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, ax = plt.subplots()
   F.plot_curves(ax, {"simulation": p, "ensemble mean": q, "member 1": r}, wavenumbers, log=True)

.. figure:: ../images/figures-spectra.png
   :width: 100%

   **Power spectra of the simulation, the ensemble mean and a member at 9 days.** From the large scales (left) to the small ones (right).

Animations
----------

:func:`~albus.figures.plot_ensemble` shows the simulation and the mean of an ensemble above a row of its members, and optionally their relative difference. :func:`~albus.figures.animate` turns any figure updated frame by frame into a GIF.

.. code-block:: python

   fig, update = F.plot_ensemble(truth, members, lon, lat, "temperature", mask=mask, projection=ccrs.PlateCarree(), titles=("Simulation", "Ensemble Mean"), difference=True)
   F.animate(fig, update, len(truth), "ensemble.gif")

.. figure:: ../images/figures-ensemble.gif
   :width: 100%

   **An ensemble forecast of the sea surface temperature of the Black Sea, day after day.** The simulation and the ensemble mean above four members, with the same colors; the lead time is written next to the simulation, and the relative difference (simulation − mean) / simulation is in %.

:func:`~albus.figures.plot_frames` does the same for the figures of :func:`~albus.figures.plot_fields`, with the same options: the fields only gain a leading axis for the frames, (K, Y, X) or (K, R, Y, X). The colors and the units are chosen once over every frame, so that a color means the same value from the first day to the last, and the isolines follow the fields.

.. code-block:: python

   frames = {name: torch.stack([truth[name], mean[name]], dim=1) for name in names}  # (K, 2, Y, X)
   fig, update = F.plot_frames(frames, lon, lat, mask=mask, rows=["Simulation", "Ensemble Mean"], projection=ccrs.PlateCarree())
   F.animate(fig, update, 10, "fields.gif")

.. figure:: ../images/figures-frames.gif
   :width: 100%

   **The surface of the Black Sea, from 1 to 10 July 2021.** One column per variable, with the same colors for the simulation and the mean of the ensemble, and on every day.

Any other figure becomes an animation once a function updates it for each frame, e.g. the values of a mesh drawn by :func:`~albus.figures.plot_field`. The layout is frozen after the first frame, so that the panels never move.

.. code-block:: python

   fig, ax = plt.subplots(figsize=(F.WIDTH, 4.0))
   mesh = F.plot_field(ax, oxygen[0], lon, depth, F.describe("oxygen").cmap, F.color_limits(oxygen), mask=mask[:, 82], vertical=True)
   F.animate(fig, lambda k: mesh.set_array(oxygen[k]), len(oxygen), "oxygen.gif")

.. figure:: ../images/figures-animate.gif
   :width: 100%

   **Simulated oxygen of the Black Sea along 43 °N, from 1 to 10 July 2021.** The oxygenated surface layer above the anoxic deep waters, the depth on a logarithmic axis; the edge of the domain is drawn in black.
