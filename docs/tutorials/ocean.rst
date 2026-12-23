Ocean
=====

The module :mod:`albus.ocean` holds the metrics specific to the ocean. The examples use the :doc:`sample data <../tutorials>`.

Hypoxia
-------

Hypoxia is a lack of oxygen, below a threshold (about 63 mmol m⁻³). The function :func:`~albus.ocean.oxygen.hypoxia` turns the truth and the forecast into hypoxic or not at each point, then scores the forecast as a classifier over the axes in `reduce`.

* The **accuracy** is the fraction of points classified right, and the **balanced accuracy** the mean of the accuracies on the hypoxic and on the non-hypoxic points, which matters when hypoxia is rare.
* The **precision** is the fraction of the predicted hypoxic points that are truly hypoxic, the **recall** the fraction of the truly hypoxic points that are predicted, and the **F1** score their harmonic mean.

The two thresholds apply to the truth and to the forecast. With `thresholds_curve`, the threshold of the forecast is swept to build the receiver operating characteristic (ROC) and precision-recall curves, with the area under each.

.. code-block:: python

   from albus.ocean.oxygen import hypoxia

   # The sample never goes below 63 mmol/m³ (its minimum is about 191 mmol/m³),
   # so a threshold within its range is used to illustrate the scores.
   out = hypoxia(
       x=truth.unsqueeze(1),
       y=forecast,
       dims="T N C Y X",
       reduce="N Y X",
       thresholds=[287.0, 287.0],
       thresholds_curve=torch.linspace(190.0, 380.0, 20).tolist(),
       mask=mask,
   )

   out["f1"].shape       # (T, C) = (7, 2)
   out["roc_tpr"].shape  # (thresholds, T, C) = (20, 7, 2)

.. figure:: ../images/hypoxia-scores.svg
   :width: 100%

   **Detection scores of hypoxia.** Each score over the members and the ocean, against the lead time, one line per depth, for a threshold of 287 mmol m⁻³.

.. figure:: ../images/hypoxia-curves.svg
   :width: 80%

   **ROC and precision-recall curves on the last day.** Each point is one of the 20 thresholds swept over the forecast, one line per depth, with the area under each curve in the legend. On the left, the gray diagonal is a random classifier.

Masks
-----

Scores are often computed over a part of the ocean only: a layer of depth, or the water columns of the shelf. The functions of :mod:`albus.ocean.masks` build these masks from the land-sea mask (Z, Y, X) and the depth of each level, to give to the argument `mask` of any metric.

* :func:`~albus.ocean.masks.bathymetry` is the depth of the deepest wet level of each column, 0 on land.
* :func:`~albus.ocean.masks.mask_layer` keeps the levels between two depths, e.g. the upper 150 m.
* :func:`~albus.ocean.masks.mask_columns` keeps the columns whose bathymetry is in a range, e.g. the shelf (shallower than 200 m) or the coasts (shallower than 80 m).

The sample data has no depth axis, so this example assumes a truth `x` and a forecast `y` of shape (T, Z, Y, X).

.. code-block:: python

   from albus.metrics import root_mean_square_error
   from albus.ocean import mask_columns, mask_layer

   upper = mask_layer(mask, depth, 0, 150)                # (Z, Y, X), the upper 150 m
   shelf = mask_columns(mask, depth, deepest=200)         # (Z, Y, X), the shelf
   basin = mask_columns(mask, depth, shallowest=200)      # (Z, Y, X), the deep basin

   rmse = root_mean_square_error(x, y, "T Z Y X", "Z Y X", mask=upper)          # (T,)
   rmse = root_mean_square_error(x, y, "T Y X", "Y X", mask=shelf[0])           # (T,), at the surface
