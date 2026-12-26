Forecaster (P) Layer v2
========================

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. currentmodule:: pytorch_forecasting

The Forecaster is the high-level entry point of the v2 pipeline. It connects a
Lightning ``DataModule``, a model, and a ``Trainer`` behind ``fit()`` and
``predict()``. :class:`~pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries`
is the data container in both directions: ``fit()`` and ``predict()`` take one,
and ``predict()`` returns one.

Each supported model has its own Forecaster, such as ``TFTForecaster``,
``DLinearForecaster``, or ``NHiTSForecaster``. The Forecaster exposes the model
parameters directly, so there is no separate configuration dictionary to build.

What you configure
------------------

* ``datamodule``: a DataModule without data. It carries the sequence lengths,
  scalers, categorical encoders, batch size, and split proportions.
* ``trainer``: the Lightning ``Trainer`` used for training and prediction.
* Model parameters: the same arguments the underlying model takes, for example
  ``loss``, ``logging_metrics``, ``hidden_size``, or ``dropout``.
* ``ckpt_path``: optional. When given, the model is loaded from that checkpoint
  at construction time.

The lifecycle
-------------

``fit(data, save_ckpt=True, ckpt_dir="checkpoints", ...)`` attaches ``data`` to
the DataModule, builds the model from ``datamodule.metadata``, trains it, and
keeps the fitted preprocessing for prediction. With ``save_ckpt=True`` it saves
the best checkpoint plus the model and DataModule configurations and the
metadata, and returns the checkpoint path.

``predict(data, mode="prediction", return_info=None, ...)`` applies the
transforms fitted during ``fit`` and runs inference. For ``mode="prediction"``
and ``mode="quantiles"`` it returns a ``TimeSeries`` with one row per forecast
step. The frame holds ``_series``, ``_time_idx``, and one column per output:
``mode="prediction"`` names them after the targets, while ``mode="quantiles"``
names them ``y0``, ``y1``, and so on, whatever the target is called. Extra
outputs requested through ``return_info`` go to the ``info`` dict, except
``"y"``, which adds one ``<target>_actual`` column per target. For
``mode="raw"`` it returns the model's dictionary. With a fitted global target
normalizer, values are in normalizer space. With ``EncoderNormalizer``, encoder
history is normalized but decoder targets remain in original units, so
``return_info=["y"]`` may return original-unit values rather than
normalizer-space values; do not inverse-transform those values.

The returned ``TimeSeries`` can be converted with ``to_pandas()`` for
downstream work. It cannot be passed straight back to ``predict()``: its
metadata is marked as a prediction and it carries no input features, which
``predict()`` rejects.

Code example
------------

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
            max_encoder_length=30,
            max_prediction_length=6,
            batch_size=64,
        ),
        trainer=Trainer(max_epochs=10, accelerator="auto"),
        loss=MAE(),
        logging_metrics=[MAE(), SMAPE()],
        hidden_size=32,
        attention_head_size=1,
        dropout=0.1,
    )

    ckpt_path = forecaster.fit(train_series)

    predictions = forecaster.predict(
        validation_series,
        return_info=["y"],
    )
    predictions.to_pandas()

``train_series`` and ``validation_series`` are
:class:`~pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries` objects.
The returned ``predictions`` is a ``TimeSeries`` as well. Passing ``"y"`` in
``return_info`` adds one ``<target>_actual`` column per target so that forecasts
and observed values sit in the same frame.

Loading a saved Forecaster
--------------------------

Point ``ckpt_path`` at a saved checkpoint to rebuild the model without fitting
again:

.. code-block:: python

    fitted = forecaster.datamodule_  # kept from the training run
    loaded = TFTForecaster(
        ckpt_path=ckpt_path,
        datamodule=fitted,
    )
    predictions = loaded.predict(test_series)

The DataModule configuration and metadata are read from the files saved next to
the checkpoint, but those files hold constructor arguments only: the fitted
target normalizer and feature scalers are not among them. Pass the fitted
DataModule from the training run, which ``fit()`` keeps in
``forecaster.datamodule_``. The original data-less DataModule stays unfitted, so
passing it leaves the inputs unscaled. A supplied DataModule takes precedence
over the saved configuration.

Low-level alternative
---------------------

The Forecaster is optional. If you need control over the training loop, use the
model layer directly: build the DataModule with data, pass its metadata to the
model, and call ``Trainer.fit(model, datamodule=datamodule)`` yourself. The
:doc:`migration guide <migration-v1-v2>` and the
:doc:`v2 training vignette <tutorials/ptf_V2_example>` show both routes.

All Forecasters inherit from :py:class:`~pytorch_forecasting.models.base._base_forecaster.BaseForecaster`:

.. autoclass:: pytorch_forecasting.models.base._base_forecaster.BaseForecaster
   :noindex:
   :members: fit, predict

API Reference
-------------

See the detailed API documentation for the available V2 Forecaster classes below:

.. currentmodule:: pytorch_forecasting

.. autosummary::
   :toctree: api

   models.temporal_fusion_transformer._tft_forecaster_v2.TFTForecaster
   models.dlinear._dlinear_forecaster_v2.DLinearForecaster
   models.samformer._samformer_forecaster_v2.SamformerForecaster
   models.tide._tide_dsipts._tide_forecaster_v2.TIDEForecaster
   models.timexer._timexer_forecaster_v2.TimeXerForecaster
   models.tsmixer._tsmixer_forecaster_v2.TSMixerForecaster
   models.xlstm._xlstm_forecaster_v2.xLSTMTimeForecaster
   models.mlp._decodermlp_forecaster_v2.DecoderMLPForecaster
   models.softs._softs_forecaster_v2.SOFTSForecaster
   models.scinet._scinet_forecaster_v2.SCINetForecaster
   models.patch_tst._patch_tst_forecaster_v2.PatchTSTForecaster
   models.frets._frets_forecaster_v2.FreTSForecaster
   models.modern_tcn._modern_tcn_forecaster_v2.ModernTCNForecaster
   models.units._units_forecaster_v2.UniTSForecaster
   models.nhits._nhits_forecaster_v2.NHiTSForecaster
