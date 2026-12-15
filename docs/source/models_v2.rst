Models v2
==========

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. _models:

.. currentmodule:: pytorch_forecasting

The forecasting models in the V2 ecosystem are designed with a strict emphasis on modularity and separation of concerns. The architecture decouples algorithmic logic from data processing, ensuring that models act as pure, data-agnostic PyTorch Lightning instances.

Architecture
------------
The v2 models in ``pytorch-forecasting`` are separated into two distinct sub-layers:

* **The M Layer (Model):** The core ``torch`` neural network implementation, inheriting from PyTorch Lightning's ``LightningModule``. Designed for experienced developers, this layer allows you to bypass the Forecaster to build fully custom training, testing, and prediction pipelines.
    * **Learn more:** :doc:`M Layer v2 Documentation <m_layer_v2>`
    * **Examples:** :doc:`v2 Tutorials <tutorials_v2>` (covers both custom pipelines and P Layer usage).

* **The P Layer (Forecaster):** The high-level, ``sklearn``-like interface. Each model has its own Forecaster, for example ``TFTForecaster`` or ``NHiTSForecaster``. It wraps the M Layer to enable fast training, prediction, and checkpointing without writing boilerplate PyTorch code. Pass a :py:class:`~pytorch_forecasting.data.timeseries.TimeSeries` object to ``forecaster.fit()`` and ``forecaster.predict()``; the DataModule and Trainer are configured on the Forecaster.
    * **Learn more:** :doc:`P Layer Documentation <pkg_v2>`
    * **Examples:** :doc:`v2 Training and Inference Walkthrough </tutorials/ptf_V2_example>`.


Usage
------

The Forecaster is the shortest route. Configure a data-less DataModule and a Trainer on the Forecaster, pass the model parameters, and then call ``fit()`` and ``predict()`` with ``TimeSeries`` objects. See :doc:`Forecaster documentation <pkg_v2>` for more info.

Here is a complete example of the V2 workflow using the Temporal Fusion Transformer (TFT):

``TimeSeries`` converts features to tensors on access, so any string column named
in ``cat`` (or ``static``) must be integer-encoded first. See the
:doc:`migration guide <migration-v1-v2>` for an encoding example.

1. Using a :doc:`Forecaster <pkg_v2>`:

.. code-block:: python

    from lightning.pytorch import Trainer
    from pytorch_forecasting.data.timeseries import TimeSeries
    from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
    from pytorch_forecasting.metrics import MAE, SMAPE
    from pytorch_forecasting.models.temporal_fusion_transformer import TFTForecaster

    # 1. Create the TimeSeries data container
    # This takes the raw pandas DataFrame and describes its columns
    dataset = TimeSeries(
        data=data_df,
        time="time_idx",
        target="y",
        group=["series_id"],
        num=["x", "future_known_feature", "static_feature"],
        cat=["category", "static_feature_cat"],
        known=["future_known_feature"],
        unknown=["x", "category"],
        static=["static_feature", "static_feature_cat"],
    )

    # 2. Configure the DataModule without data
    forecaster = TFTForecaster(
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=30,
            max_prediction_length=1,
            batch_size=32,
        ),
        trainer=Trainer(max_epochs=5, accelerator="auto"),
        loss=MAE(),
        logging_metrics=[MAE(), SMAPE()],
        optimizer="adam",
        optimizer_params={"lr": 1e-3},
        hidden_size=64,
        attention_head_size=4,
        dropout=0.1,
    )

    # 3. Fit and predict; both take a TimeSeries
    forecaster.fit(dataset)
    preds = forecaster.predict(dataset, return_info=["y"])
    preds.to_pandas()


2. Without the Forecaster, using :py:class:`~data.data_module.EncoderDecoderTimeSeriesDataModule` and Lightning's trainer directly. You can use your own implementations of the DataModule and trainer for this workflow.

.. code-block:: python

    from pytorch_forecasting.data.timeseries import TimeSeries
    from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
    from pytorch_forecasting.metrics import MAE, SMAPE
    from pytorch_forecasting.models.temporal_fusion_transformer._tft_v2 import TFT
    from lightning.pytorch import Trainer

    # create the `TimeSeries` data container
    dataset = TimeSeries(
        data=data_df,
        time="time_idx",
        target="y",
        group=["series_id"],
        num=["x", "future_known_feature", "static_feature"],
        cat=["category", "static_feature_cat"],
        known=["future_known_feature"],
        unknown=["x", "category"],
        static=["static_feature", "static_feature_cat"],
    )

    # create the `data_module` that handles the dataloaders and preprocessing
    data_module = EncoderDecoderTimeSeriesDataModule(
        time_series=dataset,
        max_encoder_length=30,
        max_prediction_length=1,
        batch_size=32,
    )

    # Initialise the Model
    model = TFT(
        loss=MAE(),
        logging_metrics=[MAE(), SMAPE()],
        optimizer="adam",
        optimizer_params={"lr": 1e-3},
        lr_scheduler="reduce_lr_on_plateau",
        lr_scheduler_params={"mode": "min", "factor": 0.1, "patience": 10},
        hidden_size=64,
        num_layers=2,
        attention_head_size=4,
        dropout=0.1,
        metadata=data_module.metadata,  # pass the metadata from the datamodule to the model
        # to initialise important params like `encoder_cont` etc
    )

    # Train the model
    trainer = Trainer(
        max_epochs=5,
        accelerator="auto",
        devices=1,
        enable_progress_bar=True,
        log_every_n_steps=10,
    )

    trainer.fit(model, data_module)


Details and available models
-------------------------------

See the API documentation for further details on M layer and P layer and the list of the models:

.. toctree::
    :maxdepth: 2

    M Layer <m_layer_v2>
    P Layer <pkg_v2>
