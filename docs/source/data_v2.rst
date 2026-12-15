Data v2
=======

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. currentmodule:: pytorch_forecasting

Loading and managing time series data for deep learning can be complex, especially when handling varying sequence lengths, multiple covariates, and categorical encodings.

In API-v2, the data pipeline uses one shared container and one processing layer to maintain "separation of responsibilities".

- :class:`~pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries` is the standardised data container: a data frame plus its schema.
- A **DataModule** performs the preprocessing and the data loading.


TimeSeries: the data container
------------------------------

``TimeSeries`` accepts raw tabular data (e.g., pandas DataFrames), describes the column roles such as ``time``, ``target``, ``group``, ``num``, ``cat``, ``known``, ``unknown``, and ``static``, and turns the data into ``torch`` tensors for the pipeline. It is the input to ``fit()`` and ``predict()`` and the output of ``predict()``.

String columns among the features, including ``cat`` and ``static`` ones, must be integer-encoded before constructing ``TimeSeries``: it converts features to tensors on access, so object columns fail. See the :doc:`migration guide <migration-v1-v2>` for an encoding example.

Unlike the v1 dataset, ``TimeSeries`` does not handle preprocessing, splitting, or batching, keeping it lightweight and highly modular.

.. autoclass:: pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries
   :noindex:
   :members: __init__


DataModule
----------

The DataModule works on ``TimeSeries`` and is implemented as a PyTorch Lightning ``LightningDataModule``. This layer is responsible for the heavier lifting:

* **Preprocessing:** Applying normalizers and encoders to the data.
* **Batching:** Creating and managing the ``train_dataloader``, ``val_dataloader``, and ``test_dataloader``.
* **Model Initialization Metadata:** Dynamically collecting necessary architectural information (such as the number of categorical variables, embedding sizes, and vocabulary states) required to properly instantiate the Forecasting models in the Model Layer.


**Model Compatibility**

Because different forecasting architectures require specific input shapes and structures (e.g., standard sequential batches vs. complex encoder-decoder structures), there are several different types of DataModules available in API-v2.

Each model is optimally designed to be compatible with one or more specific DataModules. You can easily verify which DataModule pairs correctly with your chosen model by checking the compatibility overview table in the **:doc:`v2 Models <models_v2>`** documentation.

.. autoclass:: pytorch_forecasting.data.data_module._tslib_data_module.TslibDataModule
   :noindex:
   :members: __init__


API Reference
-------------

See the detailed API documentation for the V2 data classes below:

.. currentmodule:: pytorch_forecasting

.. autosummary::
   :toctree: api

   data.encoders.EncoderNormalizer
   data.encoders.GroupNormalizer
   data.encoders.MultiNormalizer
   data.encoders.NaNLabelEncoder
   data.encoders.TorchNormalizer
   data.samplers.TimeSynchronizedBatchSampler
   data.samplers.GroupedSampler
   data.timeseries._timeseries_v2.TimeSeries
   data.data_module._encoder_decoder_data_module.EncoderDecoderTimeSeriesDataModule
   data.data_module._tslib_data_module.TslibDataModule
