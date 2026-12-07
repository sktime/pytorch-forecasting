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

The biggest change in v2 is the separation of data preparation, model logic,
and workflow orchestration:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Concern
     - v1
     - v2
   * - Raw data
     - :class:`~pytorch_forecasting.data.timeseries.TimeSeriesDataSet`
     - :class:`~pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries`
       (D1 layer)
   * - Preprocessing and batching
     - Handled by ``TimeSeriesDataSet``
     - A Lightning ``DataModule`` (D2 layer)
   * - Model
     - A Lightning model usually created with ``.from_dataset()``
     - A data-agnostic Lightning model created from D2 metadata (M layer)
   * - High-level workflow
     - ``Trainer.fit(model, train_dataloader, ...)``
     - A v2 Forecaster's ``fit()`` and ``predict()`` methods (P layer), or the
       Lightning workflow directly
   * - Configuration
     - Dataset and model arguments are commonly coupled
     - A Forecaster combines model settings with a configured DataModule and
       Lightning ``Trainer``


What stays the same
-------------------

* Both APIs use PyTorch and Lightning. Custom Lightning trainers and
  dataloaders remain available through the v2 M-layer workflow.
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

* ``TimeSeriesDataSet`` is replaced by a lightweight v2 ``TimeSeries`` D1
  dataset plus a D2 ``DataModule``. The D1 dataset ingests the tabular data and
  records metadata; the D2 module handles normalization, scaling, splitting,
  and dataloaders.
* v2 models do not receive a v1 dataset. They receive metadata produced by the
  D2 module and operate on dictionaries of tensors.
* For models migrated to the v2 Forecaster API, a model-specific Forecaster
  connects model settings, a D2 DataModule, and a Lightning ``Trainer`` behind
  ``fit()`` and ``predict()`` methods. This replaces the earlier v2
  Package-wrapper API.
* v2 model and Forecaster class names are not always the same as v1 names. Check
  the :doc:`v2 model overview <models_v2>` before choosing a replacement.
* By default, ``Forecaster.fit()`` saves the best model checkpoint alongside
  the model configuration, DataModule configuration, and metadata artifacts.
  The saved DataModule configuration contains constructor arguments. It does
  not contain the fitted target normalizer or feature scalers. Loading a
  Forecaster from these artifacts does not restore those fitted transforms,
  so its predictions can differ from those of the original fitted Forecaster.
  Do not assume that a v1 checkpoint can be loaded by a v2 class (or vice versa).


Migration steps
---------------

1. Keep the v1 pipeline working
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Do not replace a production v1 pipeline before testing the new pipeline on the
same data, split, metrics, and forecast horizon. v1 remains the stable API;
the :doc:`v1 tutorials <tutorials>` and :doc:`v1 API <api>` continue to apply.

2. Describe the data with the v2 D1 layer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The v1 dataset combines data description, preprocessing, windowing, and
dataloaders. In v2, pass only the columns the model needs: ``TimeSeries``
includes every column other than the time, group, weight, and target columns
as a feature, even if it is absent from ``num`` and ``cat``. Encode string
categorical features as integers before passing them to ``TimeSeries``.
The ``EncoderDecoderTimeSeriesDataModule`` does not automatically encode
those columns. Split by series before fitting the encoder so that held-out
categories do not enter its vocabulary. This example assumes at least four
series with at least 36 observations each, no missing ``series_type`` values,
and that validation and prediction contain only categories seen in training.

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
       encoded = frame[columns].assign(
           series_type=series_type_encoder.transform(frame["series_type"])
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
for the supported D1 and D2 parameters.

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
     - D2 DataModule arguments

The same column can appear in both a type list and a temporal-role list. The
v2 D1 layer only describes the columns; sequence construction, preprocessing,
and batching remain D2 responsibilities.

3. Move preprocessing and loaders to D2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a DataModule using the D1 training dataset. Since the split was made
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

When D2 manages the split, it randomly splits whole series, with defaults of
``(0.7, 0.15, 0.15)`` for training, validation, and testing. Use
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

4. Choose the Forecaster or M-layer workflow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The P layer provides model-specific Forecasters with ``fit()`` and
``predict()`` methods. Configure a data-less D2 DataModule and Lightning
Trainer on the Forecaster; pass D1 datasets to ``fit()`` and ``predict()``.
This example runs validation separately after fitting. With no validation
during training, use ``save_ckpt=False`` and a Trainer with checkpointing
disabled. The fit saves neither a checkpoint nor the Forecaster configuration
artifacts. For the additional prediction call, ``prediction_data`` is a
separate DataFrame with the same columns and enough observations for both the
encoder and forecast windows.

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

The Forecaster creates a data-attached D2 DataModule when fitting and retains
the fitted preprocessing for prediction. Its ``fit()`` and ``predict()``
methods accept D1 ``TimeSeries`` objects, not a DataModule or DataLoader.

Use the M layer directly when you need full control over the Lightning
workflow. In that case, construct the DataModule first and pass its metadata to
the v2 model:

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

5. Validate before switching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the v1 and v2 pipelines using the same:

* training and validation rows;
* encoder and prediction lengths;
* target scaling and categorical encodings;
* loss and evaluation metrics; and
* random seeds and trainer settings.

The output containers are not guaranteed to have the same structure. A
Forecaster returns a v2 ``TimeSeries`` for point or quantile predictions and a
dictionary in raw mode; direct M-layer prediction also returns a dictionary.
Adapt downstream code rather than assuming that v1's ``output`` or decoded
prediction fields are present.

When D2 normalizes the target, ``Forecaster.predict()`` returns forecasts on
the normalized scale. Apply the inverse of the fitted target transform before
comparing them with v1 forecasts or actual values on the original scale.


Common replacements
-------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - v1 workflow
     - v2 workflow
   * - ``TimeSeriesDataSet``
     - ``TimeSeries`` plus a compatible D2 ``DataModule``
   * - ``TimeSeriesDataSet.from_dataset(...)``
     - Build the appropriate D1 data and D2 split/configuration explicitly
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
       ``fit(dataset)`` (where available)
   * - ``model.predict(dataloader, ...)``
     - A model's Forecaster ``predict(dataset)`` method (where available), or
       the M-layer model's ``predict(dataloader, ...)`` method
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
:doc:`M layer <m_layer_v2>` and :doc:`P layer <pkg_v2>` references.

Having a v2 model with a similar name does not imply v1 checkpoint or output
compatibility. Treat each model as a new implementation and validate it against
your use case.


Migration checklist
-------------------

* [ ] Keep the current v1 environment and checkpoint available.
* [ ] Identify the v2 model and compatible D2 DataModule.
* [ ] Translate the v1 dataset column roles into a D1 ``TimeSeries``.
* [ ] Select and encode input features before D1; configure scaling, splitting,
      and batching in D2.
* [ ] Choose the P layer for convenience or the M layer for custom Lightning
      control.
* [ ] Compare forecasts and metrics on an identical validation slice.
* [ ] Save and test v2 configuration artifacts with any v2 checkpoint.
* [ ] Keep v1 as the production fallback until v2 behavior is validated.


Further reading
---------------

* :doc:`API v2 overview <api_v2>`
* :doc:`v2 data documentation <data_v2>`
* :doc:`v2 models documentation <models_v2>`
* :doc:`v2 training tutorial <tutorials/ptf_V2_example>`
* `v2 development issue <https://github.com/sktime/pytorch-forecasting/issues/1736>`_
