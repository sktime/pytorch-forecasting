Data v2
=======

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. currentmodule:: pytorch_forecasting

Loading and managing time series data for deep learning can be complex, especially when handling varying sequence lengths, multiple covariates, and categorical encodings.

In API-v2, the data pipeline follows a strict two-layer architecture: **TimeSeries** and **DataModule** to maintain "separation of responsibilities".

- **TimeSeries:** A data container that holds tabular time series data together with its schema and metadata.
- **DataModule:** Handles preprocessing, batching, dataloader creation, and the collection of model initialization metadata.

TimeSeries: Data Container
--------------------------

The :py:class:`~data.timeseries._timeseries_v2.TimeSeries` class is the standard input and output data structure in API v2. It stores time series data together with information describing its structure, including time, target, group, and variable roles.

It can be initialized from tabular data such as a pandas DataFrame. An optional future-data DataFrame can also be provided for variables known beyond the historical observation period.

Unlike a conventional preprocessing layer, ``TimeSeries`` primarily acts as a data container. It does not perform the full preprocessing and batching workflow handled by the DataModule.

The same data structure is used for forecast output. A prediction result represented as a ``TimeSeries`` can be converted into a pandas DataFrame using ``to_pandas()``:

.. code-block:: python

    predictions_df = predictions.to_pandas()

.. autoclass:: pytorch_forecasting.data.timeseries._timeseries_v2.TimeSeries
   :noindex:
   :members: __init__


DataModule Layer
----------------

The DataModule layer sits on top of ``TimeSeries`` and is implemented as a PyTorch Lightning ``LightningDataModule``. This layer is responsible for the heavier lifting:

* **Preprocessing:** Applying normalizers and encoders to the data.
* **Batching:** Creating and managing the ``train_dataloader``, ``val_dataloader``, and ``test_dataloader``.
* **Model Initialization Metadata:** Dynamically collecting necessary architectural information (such as the number of categorical variables, embedding sizes, and vocabulary states) required to properly instantiate the Forecasting models in the Model Layer.

**Reusing a DataModule Configuration**

The ``with_data()`` method makes it possible to attach a different ``TimeSeries`` object while retaining the existing DataModule configuration.

It returns a new DataModule instance of the same class with the same configuration. The original DataModule is not modified. For ``EncoderDecoderTimeSeriesDataModule``, the new ``TimeSeries`` must have the same schema (otherwise a ``ValueError`` is raised), and the returned instance retains the fitted normalizer and scalers.

For example:

.. code-block:: python

    new_datamodule = datamodule.with_data(new_time_series)

This is useful when applying an already configured data pipeline to another dataset without rebuilding the configuration.

**Model Compatibility**

Because different forecasting architectures require specific input shapes and structures (e.g., standard sequential batches vs. complex encoder-decoder structures), there are several different types of DataModules available in API-v2.

Each model is optimally designed to be compatible with one or more specific DataModules. You can easily verify which DataModule pairs correctly with your chosen model by checking the compatibility overview table in the **:doc:`v2 Models <m_layer_v2>`** documentation.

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
