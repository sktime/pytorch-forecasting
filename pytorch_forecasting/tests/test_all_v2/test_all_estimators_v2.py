"""Automated tests based on the skbase test suite template."""

import os
from pathlib import Path
import shutil

from lightning import Trainer
import numpy as np
import pandas as pd
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.tests.test_all_estimators import (
    EstimatorFixtureGenerator,
    EstimatorPackageConfig,
)
from pytorch_forecasting.tests.test_all_v2._test_integration import _integration
from pytorch_forecasting.tests.test_all_v2.utils import _setup_forecaster_and_data

# whether to test only estimators from modules that are changed w.r.t. main
# default is False, can be set to True by pytest --only_changed_modules True flag
ONLY_CHANGED_MODULES = False


class TestAllPtForecastersV2(EstimatorPackageConfig, EstimatorFixtureGenerator):
    """Generic tests for all objects in the mini package."""

    object_type_filter = "forecaster_pytorch_v2"

    def test_class_has_doctest_example(self, object_class):
        """Check that the class has a docstring, with doctest example in it."""
        docstring = object_class.__doc__

        assert docstring is not None, f"{object_class.__name__} has no docstring"
        msg = f"{object_class.__name__} docstring has no doctest example"
        assert ">>>" in docstring, msg

    def test_doctest_examples(self, object_class):
        """Runs doctests for estimator class."""
        from skbase.utils.doctest_run import run_doctest

        run_doctest(object_class, name=f"class {object_class.__name__}")

    def test_pkg_has_doctest_example(self, object_pkg):
        """Check that the package has a docstring, with doctest example in it."""
        docstring = object_pkg.__doc__

        assert docstring is not None, f"{object_pkg.__name__} has no docstring"
        msg = f"{object_pkg.__name__} docstring has no doctest example"
        assert ">>>" in docstring, msg

    def test_pkg_doctest_examples(self, object_pkg):
        """Runs doctests for the estimator package class."""
        from skbase.utils.doctest_run import run_doctest

        run_doctest(object_pkg, name=f"class {object_pkg.__name__}")

    def test_integration(
        self,
        object_forecaster,
        trainer_kwargs,
        tmp_path,
    ):
        forecaster, test_data, dm_cfg = _setup_forecaster_and_data(
            object_forecaster, trainer_kwargs, tmp_path
        )

        _integration(forecaster, test_data, dm_cfg)

        shutil.rmtree(tmp_path, ignore_errors=True)

    def test_minimal_vignette(self, object_forecaster, tmp_path):
        """Test minimal fit and predict vignette with all default parameters."""
        frame = pd.DataFrame(
            {
                "group": np.repeat(np.arange(10), 40),
                "time": np.tile(np.arange(40), 10),
                "target": 100.0 + np.tile(np.arange(40, dtype=float), 10),
                "feature": np.tile(np.arange(40, dtype=float), 10),
            }
        )
        data = TimeSeries(
            frame,
            time="time",
            target="target",
            group=["group"],
            num=["feature"],
        )

        forecaster = object_forecaster()
        trainer = Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            logger=False,
            default_root_dir=str(tmp_path),
        )
        forecaster.fit(data, trainer=trainer, save_ckpt=False)
        predictions = forecaster.predict(data)

        assert isinstance(predictions, TimeSeries)
        assert predictions.metadata.is_prediction
        assert len(predictions.to_pandas()) > 0
        shutil.rmtree(tmp_path, ignore_errors=True)

    def test_checkpointing(self, object_forecaster, trainer_kwargs, tmp_path):
        """Test that the forecaster can save a checkpoint and reload from it."""
        forecaster, test_data, _ = _setup_forecaster_and_data(
            object_forecaster, trainer_kwargs, tmp_path
        )

        ckpt_dir = Path(tmp_path) / "checkpoints"
        best_model_path = forecaster.fit(
            test_data["train"],
            save_ckpt=True,
            ckpt_dir=ckpt_dir,
            ckpt_kwargs={"monitor": "train_loss_epoch"},
        )

        assert best_model_path is not None
        assert os.path.exists(best_model_path)

        dm_cfg_path = Path(best_model_path).parent / "model_cfg.pkl"
        assert (
            dm_cfg_path.exists()
        ), "datamodule_cfg.pkl was not saved alongside checkpoint"

        forecaster_loaded = object_forecaster(ckpt_path=best_model_path)

        predictions = forecaster_loaded.predict(test_data["predict"], mode="prediction")

        assert isinstance(predictions, TimeSeries)
        shutil.rmtree(tmp_path, ignore_errors=True)

    def test_predict_modes(self, object_forecaster, trainer_kwargs, tmp_path):
        """Test different prediction modes and return_info."""
        forecaster, test_data, _ = _setup_forecaster_and_data(
            object_forecaster, trainer_kwargs, tmp_path
        )

        forecaster.fit(test_data["train"], save_ckpt=False)
        predict_data = test_data["predict"]

        # mode="raw"
        raw_out = forecaster.predict(predict_data, mode="raw")
        raw_pred_tensor = raw_out["prediction"]
        assert any(isinstance(v, torch.Tensor) for v in raw_out.values())
        assert (
            raw_pred_tensor.ndim == 3
        ), f"Prediction must be 3D, got {raw_pred_tensor.ndim}D"

        n_windows, pred_len = raw_pred_tensor.shape[:2]

        for mode in ("quantiles", "prediction"):
            out = forecaster.predict(predict_data, mode=mode)
            assert isinstance(out, TimeSeries), f"{mode}: got {type(out)}"
            assert out.metadata.is_prediction
            df = out.to_pandas()
            assert len(df) == n_windows * pred_len, (
                f"{mode}: expected {n_windows} windows * {pred_len} steps rows, "
                f"got {len(df)}"
            )
            group, time = predict_data._group, predict_data._time
            assert set(group + [time]) <= set(df.columns), list(df.columns)
            first_window = df.iloc[:pred_len]
            assert len(first_window[group].drop_duplicates()) == 1
            assert (first_window[time].diff().dropna() == 1).all()

        return_info_keys = ["index", "x"]
        info_out = forecaster.predict(
            predict_data, mode="prediction", return_info=return_info_keys
        )

        for key in return_info_keys:
            assert key in info_out.info, f"Requested key '{key}' missing from output"

        assert info_out.info["index"] is not None
        assert isinstance(info_out.info["x"], dict)

        shutil.rmtree(tmp_path, ignore_errors=True)

    def test_forecaster_linkage(self, object_forecaster, object_class):
        """Test that the forecaster is linked correctly."""

        # check naming convention
        class_name = object_class.__name__

        expected_names = {class_name + "Forecaster"}

        if class_name.endswith("_v2"):
            expected_names.add(class_name[:-3] + "Forecaster")

        msg = (
            f"Forecaster class '{object_forecaster.__name__}' does not "
            f"follow the expected naming convention for estimator '{class_name}'. "
            f"Expected one of: {sorted(expected_names)}."
        )

        assert object_forecaster.__name__ in expected_names, msg
