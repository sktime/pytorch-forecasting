Models v2
==========

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. _models-v2:

.. currentmodule:: pytorch_forecasting

The forecasting models in the V2 ecosystem are designed with a strict emphasis on modularity and separation of concerns. The architecture decouples algorithmic logic from data processing, ensuring that models act as pure, data-agnostic PyTorch Lightning instances.

Architecture
------------

The v2 workflow connects four components:

* **TimeSeries** holds the data and identifies the time, target, group and
  feature columns. Point and quantile forecasts are also returned as a
  ``TimeSeries``. Use ``forecasts.to_pandas()`` to access them as a pandas DataFrame.
* **DataModule** prepares the data and creates the data loaders. Calling
  ``module.with_data(data)`` returns a new DataModule with the same configuration
  and the supplied ``TimeSeries``. The original module is unchanged.
* **The M Layer (Model)** implements the neural network and the Lightning
  training, validation, testing and prediction steps. See
  :doc:`M Layer v2 Documentation <m_layer_v2>`.
* **Forecaster** connects the model and DataModule to a Lightning trainer.
  Use ``fit`` to train the model and ``predict`` to generate forecasts.
  With ``mode="raw"``, ``predict`` returns a dictionary of model outputs.

See :doc:`Data v2 <data_v2>` and the :doc:`v2 Tutorials <tutorials_v2>`
for more details.


Usage
------

Given a training ``TimeSeries`` named ``train_data`` and a ``TimeSeries`` named
``prediction_data`` with the same columns, the minimal workflow is:

.. code-block:: python

    from lightning.pytorch import Trainer
    from pytorch_forecasting.models.temporal_fusion_transformer import TFTForecaster

    forecaster = TFTForecaster()
    forecaster.fit(train_data, trainer=Trainer(max_epochs=1), save_ckpt=False)
    forecasts = forecaster.predict(prediction_data)

Here is a complete example of the V2 workflow using the Temporal Fusion Transformer (TFT):

1. Create a ``TimeSeries`` from a pandas DataFrame. In this example, the day
   of the week is known in advance. Reserve the last 40 observations for
   prediction and evaluation.

.. code-block:: python

    import pandas as pd
    from pytorch_forecasting.data.timeseries import TimeSeries

    data_df = pd.DataFrame({"time_idx": range(200), "series_id": "A"})
    data_df["day"] = data_df["time_idx"] % 7
    data_df["y"] = 10.0 + data_df["day"] + 0.1 * data_df["time_idx"]

    def make_series(frame):
        return TimeSeries(
            data=frame,
            time="time_idx",
            target="y",
            group=["series_id"],
            num=["day"],
            known=["day"],
        )

    train_data = make_series(data_df.iloc[:-40].copy())
    prediction_data = make_series(data_df.iloc[-40:].copy())

2. Configure the encoder and prediction lengths, then fit the forecaster.
   Each prediction uses the previous 14 observations to forecast the next step.

.. code-block:: python

    from lightning.pytorch import Trainer
    from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
    from pytorch_forecasting.models.temporal_fusion_transformer import TFTForecaster

    module = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=14,
        max_prediction_length=1,
        batch_size=32,
    )
    forecaster = TFTForecaster(hidden_size=16, datamodule=module)
    forecaster.fit(train_data, trainer=Trainer(max_epochs=1), save_ckpt=False)

3. Generate rolling one-step forecasts and inspect the results. The first
   14 observations in ``prediction_data`` provide the initial history.

.. code-block:: python

    forecasts = forecaster.predict(prediction_data)
    forecast_df = forecasts.to_pandas()
    print(forecast_df.head())

Alternatively, to control the Lightning training loop directly, attach the
training data to a new DataModule and use its metadata to initialize the
M layer. This replaces the forecaster's ``fit`` call.

.. code-block:: python

    from pytorch_forecasting.metrics import MAE

    train_module = module.with_data(train_data)
    train_module.setup("fit")
    model = TFTForecaster.get_cls()(metadata=train_module.metadata, loss=MAE())
    trainer = Trainer(max_epochs=1)
    trainer.fit(model, datamodule=train_module)


Details and available models
-------------------------------

See the API documentation for further details on M layer and P layer and the list of the models:

.. toctree::
    :maxdepth: 2

    M Layer <m_layer_v2>
    P Layer <pkg_v2>
