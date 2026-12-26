Migration guide: v1 to v2
==========================

.. warning::
   The v2 API is currently a beta, experimental API. It is not yet production
   ready and may change without prior notice. Keep existing v1 pipelines until
   you have validated a v2 migration for your workload.

This guide explains the main differences between the stable v1 API and the
experimental v2 API. It is intended for users who already have a v1 forecasting
pipeline and want to evaluate v2 without losing their existing workflow.

For the complete API references, see the :doc:`v1 API <api>` and
:doc:`v2 API <api_v2>` documentation.


At a glance
-----------

The v2 pipeline separates data handling, model logic, and workflow
orchestration. ``TimeSeries`` is the standardised data container that goes into
the pipeline, and forecasts come back out as a ``TimeSeries`` too.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Concern
     - v1
     - v2
   * - Data container
     - :class:`~pytorch_forecasting.data.timeseries.TimeSeriesDataSet`
     - :class:`~pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries`,
       a data frame plus its schema. It is the input to ``fit()`` and
       ``predict()`` and the output of ``predict()``.
   * - Preprocessing and batching
     - Handled by ``TimeSeriesDataSet``
     - A Lightning ``DataModule``
   * - Model
     - A Lightning model usually created with ``.from_dataset()``
     - A data-agnostic Lightning model created from DataModule metadata
   * - High-level workflow
     - ``Trainer.fit(model, train_dataloader, ...)``
     - A v2 Forecaster's ``fit()`` and ``predict()`` methods
   * - Lower-level workflow
     - ``Trainer.fit(model, train_dataloader, ...)``
     - ``Trainer.fit(model, datamodule=datamodule)`` with a model built from
       the DataModule metadata
   * - Configuration
     - Dataset and model arguments are commonly coupled
     - A Forecaster combines a configured DataModule, a Lightning ``Trainer``,
       and the model parameters


What stays the same
-------------------

* Both APIs use PyTorch and Lightning. Custom Lightning trainers and
  dataloaders remain available through the v2 model-layer workflow.
* The existing metrics and normalizers remain available. v2 models use the
  same metrics package while the v2 interface is being developed.
* The forecasting concepts are unchanged: targets, groups, known and unknown
  variables, encoder windows, prediction windows, and covariates still need to
  be specified.
* v1 and v2 can be installed from the same ``pytorch-forecasting`` release.
  They use different classes and should be migrated incrementally rather than
  mixed in one model pipeline.


What changes
------------

* ``TimeSeriesDataSet`` is replaced by ``TimeSeries``, a standardised data
  container. It holds the data frame and describes the column roles: time,
  target, group, ``num``, ``cat``, ``known``, ``unknown``, and ``static``. It
  does not normalize, scale, split, or batch anything; that work belongs to the
  DataModule.
* v2 models do not receive a v1 dataset. They receive metadata produced by the
  DataModule and operate on dictionaries of tensors.
* For models with a v2 Forecaster, a model-specific class such as
  ``TFTForecaster`` connects the model parameters with a DataModule and a
  Lightning ``Trainer`` behind ``fit()`` and ``predict()``. This replaces the
  earlier v2 Package-wrapper API.
* ``Forecaster.predict()`` returns a ``TimeSeries``, so downstream code reads
  the forecast from the same container type that went in. Use ``to_pandas()``
  when you need a data frame.
* v2 model and Forecaster class names are not always the same as v1 names. Check
  the :doc:`v2 model overview <models_v2>` before choosing a replacement.
* By default, ``Forecaster.fit()`` saves the best model checkpoint alongside
  the model configuration, DataModule configuration, and metadata artifacts.
  The saved DataModule configuration contains constructor arguments. It does
  not contain the fitted target normalizer or feature scalers. Loading a
  Forecaster from these artifacts does not restore those fitted transforms,
  so its predictions can differ from those of the original fitted Forecaster.
  Do not assume that a v1 checkpoint can be loaded by a v2 class (or vice versa).


The Forecaster API
------------------

A Forecaster is the high-level entry point for a model. Each supported
architecture has one: ``TFTForecaster``, ``DLinearForecaster``,
``NHiTSForecaster``, and so on. It takes three things in the constructor:

* a DataModule with no data attached, which holds the sequence lengths,
  scalers, encoders, batch size, and split proportions;
* a Lightning ``Trainer``;
* the model parameters, passed directly to the Forecaster. There is no separate
  model configuration dictionary.

Then ``fit()`` and ``predict()`` work on ``TimeSeries``:

.. code-block:: python

   from lightning.pytorch import Trainer
   from pytorch_forecasting.data.data_module import (
       EncoderDecoderTimeSeriesDataModule,
   )
   from pytorch_forecasting.metrics import MAE
   from pytorch_forecasting.models.temporal_fusion_transformer import (
       TFTForecaster,
   )

   forecaster = TFTForecaster(
       datamodule=EncoderDecoderTimeSeriesDataModule(
           max_encoder_length=30,
           max_prediction_length=6,
           batch_size=64,
       ),
       trainer=Trainer(max_epochs=10),
       loss=MAE(),
       hidden_size=32,
   )

   forecaster.fit(train_series)
   predictions = forecaster.predict(new_series)  # returns a TimeSeries

``fit()`` attaches the data to the DataModule, builds the model from the
DataModule metadata, trains it, and keeps the fitted transforms for later
prediction. ``predict()`` reuses those transforms, runs inference, and returns a
``TimeSeries`` with one row per forecast step. Its frame holds ``_series``,
``_time_idx``, and the target columns. Extra outputs requested through
``return_info`` are stored in the ``info`` dict, not in the frame, except
``"y"``, which adds one ``<target>_actual`` column per target. If a fitted
global target normalizer is used, these columns contain normalized targets;
inverse-transform them before comparing them with original-scale values.

The Forecaster also accepts ``ckpt_path``. A Forecaster loaded that way can call
``predict()`` without fitting again.

If you need control over the training loop, skip the Forecaster and use the
model layer: build the ``TimeSeries``, then the DataModule, then the model with
``metadata=datamodule.metadata``, and call ``Trainer.fit(model, datamodule=...)``
yourself. Both routes are shown below.


Migration steps
---------------

1. Keep the v1 pipeline working
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Do not replace a production v1 pipeline before testing the new pipeline on the
same data, split, metrics, and forecast horizon. v1 remains the stable API;
the :doc:`v1 tutorials <tutorials>` and :doc:`v1 API <api>` continue to apply.

2. Describe the data with ``TimeSeries``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The v1 dataset combined data description, preprocessing, windowing, and
dataloaders. ``TimeSeries`` only describes the data, so pass only the columns
the model needs. Every column other than the time, group, weight, and target
columns is treated as a feature, even if it is absent from ``num`` and ``cat``.
Encode string categorical features as integers before passing them to
``TimeSeries``. The ``EncoderDecoderTimeSeriesDataModule`` does not
automatically encode those columns. Split by series before fitting the encoder
so that held-out categories do not enter its vocabulary. This example assumes
at least four series with at least 36 observations each, no missing
``series_type`` values, and that validation and prediction contain only
categories seen in training.

.. code-block:: python

   from sklearn.model_selection import train_test_split
   from sklearn.preprocessing import LabelEncoder

   from pytorch_forecasting.data.timeseries import TimeSeries

   train_ids, validation_ids = train_test_split(
       data["series_id"].unique(), test_size=0.25, random_state=0
   )
   train_data = data.loc[data["series_id"].isin(train_ids)]
   validation_data = data.loc[data["series_id"].isin(validation_ids)]
   series_type_encoder = LabelEncoder().fit(train_data["series_type"])


   def to_v2_timeseries(frame):
       columns = [
           "time_idx", "y", "series_id", "known_value", "unknown_value", "series_type"
       ]
       encoded = (
           frame[columns]
           .assign(series_type=series_type_encoder.transform(frame["series_type"]))
           .sort_values(["series_id", "time_idx"])
           .reset_index(drop=True)
       )
       return TimeSeries(
           data=encoded,
           time="time_idx",
           target="y",
           group=["series_id"],
           num=["known_value", "unknown_value"],
           cat=["series_type"],
           known=["known_value"],
           unknown=["unknown_value"],
           static=["series_type"],
       )


   v2_train = to_v2_timeseries(train_data)
   v2_validation = to_v2_timeseries(validation_data)

The equivalent v1 declaration would normally put these roles and the sequence
configuration in one ``TimeSeriesDataSet`` call:

.. code-block:: python

   from pytorch_forecasting import TimeSeriesDataSet

   v1_dataset = TimeSeriesDataSet(
       train_data,
       time_idx="time_idx",
       target="y",
       group_ids=["series_id"],
       time_varying_known_reals=["known_value"],
       time_varying_unknown_reals=["unknown_value"],
       static_categoricals=["series_type"],
       max_encoder_length=30,
       max_prediction_length=6,
   )

The v2 names are intentionally shorter, but they are not a mechanical rename
for every v1 dataset option. Review the :doc:`v2 data documentation <data_v2>`
for the supported ``TimeSeries`` and DataModule parameters.

Column roles are split across two kinds of v2 arguments: ``num`` and ``cat``
declare a column's data type, while ``known``, ``unknown``, and ``static``
describe when that column is available. For example, the v1 declarations above
map as follows:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - v1 argument
     - v2 argument
   * - ``time_idx``
     - ``time``
   * - ``target``
     - ``target``
   * - ``group_ids``
     - ``group``
   * - ``time_varying_known_reals``
     - ``num`` and ``known``
   * - ``time_varying_unknown_reals``
     - ``num`` and ``unknown``
   * - ``time_varying_known_categoricals``
     - ``cat`` and ``known``
   * - ``time_varying_unknown_categoricals``
     - ``cat`` and ``unknown``
   * - ``static_reals`` and ``static_categoricals``
     - ``num`` or ``cat``, plus ``static``
   * - ``max_encoder_length`` and ``max_prediction_length``
     - DataModule arguments

The same column can appear in both a type list and a temporal-role list.
``TimeSeries`` only describes the columns; sequence construction,
preprocessing, and batching happen in the DataModule.

3. Move preprocessing and batching to the DataModule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a DataModule using the training ``TimeSeries``. Since the split was made
before encoding, set ``train_val_test_split=(1.0, 0.0, 0.0)`` to use all the
training series and keep validation separate. This DataModule honors the
configured proportions when it receives at least three series. It also
configures sequence lengths, target normalizers, feature scalers, and batch
loading:

.. code-block:: python

   from pytorch_forecasting.data.data_module import (
       EncoderDecoderTimeSeriesDataModule,
   )

   datamodule = EncoderDecoderTimeSeriesDataModule(
       time_series=v2_train,
       train_val_test_split=(1.0, 0.0, 0.0),
       max_encoder_length=30,
       max_prediction_length=6,
       batch_size=64,
   )

When the DataModule manages the split, it randomly splits whole series, with
defaults of ``(0.7, 0.15, 0.15)`` for training, validation, and testing. Use
``torch.manual_seed(...)`` before fitting or calling setup for reproducible
splits. With one series, the DataModule reuses it for all three splits;
reserve a separate time period to evaluate on unseen data. With two series,
validation and test use the same held-out series. With three to six series,
the default validation split is empty because its size is rounded down. An
empty validation loader means there is no ``val_loss`` for the default
Forecaster checkpoint callback to monitor, so fitting with checkpointing
enabled can fail.

Unlike v1, the DataModule is also the source of the metadata needed to
initialize a v2 model. The exact DataModule must match the input structure
expected by the model; see the compatibility information in
:doc:`v2 models <models_v2>`.

4. Fit with a Forecaster
~~~~~~~~~~~~~~~~~~~~~~~~

The Forecaster handles the DataModule setup, model initialization, training, and
the transforms that prediction needs. Configure a data-less DataModule and a
Lightning ``Trainer`` on the Forecaster, then pass ``TimeSeries`` objects to
``fit()`` and ``predict()``. This example runs validation separately after
fitting. With no validation during training, use ``save_ckpt=False`` and a
Trainer with checkpointing disabled. The fit then saves neither a checkpoint nor
the Forecaster configuration artifacts. For the additional prediction call,
``prediction_data`` is a separate DataFrame with the same columns and enough
observations for both the encoder and forecast windows.

.. code-block:: python

   from lightning.pytorch import Trainer
   from pytorch_forecasting.data.data_module import (
       EncoderDecoderTimeSeriesDataModule,
   )
   from pytorch_forecasting.metrics import MAE, SMAPE
   from pytorch_forecasting.models.temporal_fusion_transformer import (
       TFTForecaster,
   )

   forecaster = TFTForecaster(
       datamodule=EncoderDecoderTimeSeriesDataModule(
           train_val_test_split=(1.0, 0.0, 0.0),
           max_encoder_length=30,
           max_prediction_length=6,
           batch_size=64,
       ),
       trainer=Trainer(max_epochs=10, accelerator="auto", enable_checkpointing=False),
       loss=MAE(),
       logging_metrics=[MAE(), SMAPE()],
       hidden_size=32,
       attention_head_size=1,
       dropout=0.1,
   )

   forecaster.fit(v2_train, save_ckpt=False)
   validation_predictions = forecaster.predict(v2_validation)
   predictions = forecaster.predict(to_v2_timeseries(prediction_data))

``validation_predictions`` and ``predictions`` are ``TimeSeries`` objects. Each
row is one forecast step, but the labels are positional, not the source values:
``_series`` is the index of the series in the input ``TimeSeries`` and
``_time_idx`` is the row position within that series. A series with a 30-step
encoder and a 6-step horizon therefore has forecast rows at ``_time_idx`` 30 to
35. Overlapping windows can produce duplicate positions: for example, a
37-observation series yields windows at positions 30–35 and 31–36, so positions
31–35 appear twice. Metrics over joined rows will weight those duplicate
positions more heavily. To join forecasts to the source data, map ``_series``
through the group order of the input data and take the row at ``_time_idx``.
For ``validation_predictions`` and ``v2_validation``:

.. code-block:: python

   forecast = validation_predictions.to_pandas()
   groups = v2_validation.data.groupby(v2_validation.group[0])
   group_ids = list(groups.groups)
   forecast["series_id"] = forecast["_series"].map(dict(enumerate(group_ids)))
   forecast["time_idx"] = [
       groups.get_group(group_ids[series]).iloc[position]["time_idx"]
       for series, position in zip(forecast["_series"], forecast["_time_idx"])
   ]

The Forecaster creates a data-attached DataModule when fitting and retains the
fitted preprocessing for prediction. Its ``fit()`` and ``predict()`` methods
accept ``TimeSeries`` objects, not a DataModule or DataLoader.

5. Use the model layer directly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the model layer when you need full control over the Lightning workflow. In
that case, construct the DataModule first and pass its metadata to the v2 model:

.. code-block:: python

   from lightning.pytorch import Trainer
   from pytorch_forecasting.metrics import MAE, SMAPE
   from pytorch_forecasting.models.temporal_fusion_transformer._tft_v2 import TFT

   model = TFT(
       loss=MAE(),
       logging_metrics=[MAE(), SMAPE()],
       hidden_size=32,
       attention_head_size=1,
       dropout=0.1,
       metadata=datamodule.metadata,
   )

   Trainer(max_epochs=10, accelerator="auto", enable_checkpointing=False).fit(
       model, datamodule=datamodule
   )

6. Validate before switching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the v1 and v2 pipelines using the same:

* training and validation rows;
* encoder and prediction lengths;
* target scaling and categorical encodings;
* loss and evaluation metrics; and
* random seeds and trainer settings.

The output containers are not guaranteed to have the same structure. A
Forecaster returns a v2 ``TimeSeries`` for point or quantile predictions and a
dictionary in raw mode; direct model-layer prediction also returns a dictionary.
Adapt downstream code rather than assuming that v1's ``output`` or decoded
prediction fields are present.

When the DataModule normalizes the target, ``Forecaster.predict()`` returns
forecasts on the normalized scale. Apply the inverse of the fitted target
transform before comparing them with v1 forecasts or actual values on the
original scale.


Tutorials
---------

The v2 notebooks cover both routes on the same synthetic data:

* :doc:`v2 training and inference vignette <tutorials/ptf_V2_example>` builds a
  ``TimeSeries`` and trains TFT twice: once through ``TFTForecaster`` with
  ``fit()`` and ``predict()``, and once through the model and DataModule
  directly. The Forecaster route is the shorter of the two.
* :doc:`TSLib vignette <tutorials/tslib_v2_example>` uses the low-level route
  with ``TslibDataModule`` and a TimeXer model, for architectures that expect
  that input layout.
* The full list is in :doc:`v2 tutorials <tutorials_v2>`.

Use the Forecaster vignette as the quickstart and the low-level one as the
reference when you need a custom training loop, callbacks, or preprocessing.


Common replacements
-------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - v1 workflow
     - v2 workflow
   * - ``TimeSeriesDataSet``
     - ``TimeSeries`` plus a compatible DataModule
   * - ``TimeSeriesDataSet.from_dataset(...)``
     - Build the appropriate ``TimeSeries`` and DataModule split explicitly
   * - ``dataset.to_dataloader(...)``
     - Lightning calls setup in ``Trainer.fit()`` and ``Trainer.predict()``.
       When accessing loaders directly, call ``datamodule.setup("fit")``
       before ``train_dataloader()`` or ``val_dataloader()``. For prediction,
       use ``predict_module = datamodule.with_data(prediction_series)`` on the
       fitted DataModule to carry over its training transforms. Call
       ``predict_module.setup("predict")`` before
       ``predict_module.predict_dataloader()``.
   * - ``Model.from_dataset(dataset, ...)``
     - Instantiate the v2 model with ``metadata=datamodule.metadata``
   * - ``Trainer.fit(model, train_dataloaders=..., ...)``
     - ``Trainer.fit(model, datamodule=datamodule)`` or a model's Forecaster
       ``fit(series)`` (where available)
   * - ``model.predict(dataloader, ...)``
     - A model's Forecaster ``predict(series)`` method (where available), or
       the model-layer model's ``predict(dataloader, ...)`` method
   * - Dataset parameters saved manually
     - Forecaster checkpointing saves model and DataModule configurations
       and metadata, without the fitted preprocessing state


New and migrated models
------------------------

The v2 model catalogue includes implementations for TFT, DLinear, Samformer,
TIDE, TimeXer, TSMixer, xLSTMTime, DecoderMLP, SOFTS, SCINet, PatchTST,
FreTS, ModernTCN, UniTS, and NHiTS. Forecaster support and DataModule
compatibility vary by model and can change during the beta period; check the
generated :doc:`v2 model overview <model_list>` and the individual
:doc:`model layer <m_layer_v2>` and :doc:`Forecaster <pkg_v2>` references.

Having a v2 model with a similar name does not imply v1 checkpoint or output
compatibility. Treat each model as a new implementation and validate it against
your use case.


Migration checklist
-------------------

* [ ] Keep the current v1 environment and checkpoint available.
* [ ] Identify the v2 model and compatible DataModule.
* [ ] Translate the v1 dataset column roles into a ``TimeSeries``.
* [ ] Select and encode input features before ``TimeSeries``; configure scaling,
      splitting, and batching in the DataModule.
* [ ] Choose a Forecaster for convenience or the model layer for custom
      Lightning control.
* [ ] Compare forecasts and metrics on an identical validation slice.
* [ ] Save and test v2 configuration artifacts with any v2 checkpoint.
* [ ] Keep v1 as the production fallback until v2 behavior is validated.


Further reading
---------------

* :doc:`API v2 overview <api_v2>`
* :doc:`v2 data documentation <data_v2>`
* :doc:`v2 models documentation <models_v2>`
* :doc:`Forecaster reference <pkg_v2>`
* :doc:`v2 training and inference vignette <tutorials/ptf_V2_example>`
* :doc:`TSLib vignette <tutorials/tslib_v2_example>`
* `v2 development issue <https://github.com/sktime/pytorch-forecasting/issues/1736>`_
