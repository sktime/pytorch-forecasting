"""Tests for SOFTS v2 model."""

import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
from pytorch_forecasting.metrics import MAE, MultiLoss, QuantileLoss
from pytorch_forecasting.models.softs._softs_v2 import SOFTS


def _make_multivariate_datamodule():
    np.random.seed(42)
    rows = []
    for series_idx in range(2):
        for t in range(30):
            rows.append(
                {
                    "series": f"s{series_idx}",
                    "time_idx": t,
                    "y1": float(t) * 10.0 + 50.0 + series_idx,
                    "y2": float(t) * 5.0 - 20.0 + series_idx,
                    "x1": float(t) * 2.0 + 1.0,
                }
            )
    df = pd.DataFrame(rows)
    ts = TimeSeries(
        df,
        time="time_idx",
        group="series",
        target=["y1", "y2"],
        num=["x1"],
        known=["x1"],
    )
    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=ts,
        max_encoder_length=8,
        max_prediction_length=2,
        batch_size=4,
    )
    dm.setup()
    return dm


def test_softs_multivariate_forward_rescales_list_target_scale():
    """SOFTS.forward must rescale list-formatted per-target scales, not return None."""
    dm = _make_multivariate_datamodule()
    x, _ = next(iter(dm.train_dataloader()))
    assert isinstance(x["target_scale"], list)

    model = SOFTS(
        loss=MultiLoss([MAE(), MAE()]),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata=dm.metadata,
    )

    with torch.no_grad():
        out = model(x)["prediction"]

    assert out is not None
    assert out.shape == (dm.batch_size, 2, 2)
    assert torch.isfinite(out).all()


def test_softs_transform_output_preserves_per_target_scaling():
    """Each target slice must be scaled by its own entry in target_scale."""
    model = SOFTS(
        loss=MultiLoss([MAE(), MAE()]),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata={"max_encoder_length": 4, "max_prediction_length": 2, "target": 2},
    )

    y_hat = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )  # (B=2, P=2, T=2)

    # Per-target scales for batch items 0 and 1
    target_scale = [torch.tensor([10.0, 100.0]), torch.tensor([2.0, 3.0])]
    out = model.transform_output(y_hat, target_scale)

    expected = torch.tensor(
        [
            [[10.0, 4.0], [30.0, 8.0]],
            [[500.0, 18.0], [700.0, 24.0]],
        ]
    )
    assert torch.allclose(out, expected)


def test_softs_transform_output_multivariate_quantiles():
    """Per-target list scale must broadcast over prediction length and quantiles."""
    model = SOFTS(
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata={"max_encoder_length": 4, "max_prediction_length": 2, "target": 2},
    )

    y_hat = torch.ones(2, 2, 2, 3)  # (B=2, P=2, T=2, Q=3)
    target_scale = [torch.tensor([10.0, 100.0]), torch.tensor([2.0, 3.0])]
    out = model.transform_output(y_hat, target_scale)

    assert out.shape == (2, 2, 2, 3)
    assert torch.allclose(out[0, :, 0, :], torch.full((2, 3), 10.0))
    assert torch.allclose(out[0, :, 1, :], torch.full((2, 3), 2.0))
    assert torch.allclose(out[1, :, 0, :], torch.full((2, 3), 100.0))
    assert torch.allclose(out[1, :, 1, :], torch.full((2, 3), 3.0))


def test_softs_transform_output_dict_and_invalid_types():
    """Dict target_scale applies scale/center; unsupported types raise."""
    model = SOFTS(
        loss=MAE(),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata={"max_encoder_length": 4, "max_prediction_length": 2, "target": 1},
    )

    y_hat = torch.ones(2, 3, 1)
    out = model.transform_output(
        y_hat,
        {
            "center": torch.tensor([1.0, 2.0]),
            "scale": torch.tensor([5.0, 10.0]),
        },
    )
    assert torch.allclose(
        out.squeeze(-1), torch.tensor([[6.0, 6.0, 6.0], [12.0, 12.0, 12.0]])
    )

    with pytest.raises(TypeError, match="target_scale"):
        model.transform_output(y_hat, "invalid_scale")


def test_softs_multivariate_multiloss_quantile_resolution():
    """MultiLoss quantile count must reflect inner quantiles, not target count."""
    dm = _make_multivariate_datamodule()
    x, _ = next(iter(dm.train_dataloader()))

    q_loss = QuantileLoss(quantiles=[0.1, 0.5, 0.9])
    model = SOFTS(
        loss=MultiLoss([q_loss, q_loss]),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata=dm.metadata,
    )

    assert model.n_quantiles == 3
    with torch.no_grad():
        out = model(x)["prediction"]
    assert out is not None
    assert out.shape == (dm.batch_size, 2, 2, 3)


def test_softs_transform_output_broadcast_and_additive_center():
    """Scalar per-target list scales, additive centers, and (B, T) centers align."""
    model = SOFTS(
        loss=MultiLoss([MAE(), MAE()]),
        hidden_size=8,
        d_core=8,
        d_ff=16,
        n_layers=1,
        use_revin=False,
        metadata={"max_encoder_length": 4, "max_prediction_length": 2, "target": 2},
    )

    # 1. Additive center on list y_hat: y * scale + center (not y * (scale + center))
    y_list = [torch.full((2, 3), 2.0), torch.full((2, 3), 4.0)]
    out_list = model.transform_output(
        y_list,
        {
            "scale": [torch.tensor([3.0]), torch.tensor([5.0])],
            "center": [torch.tensor([10.0]), torch.tensor([-1.0])],
        },
    )
    assert torch.allclose(out_list[0], torch.full((2, 3), 16.0))
    assert torch.allclose(out_list[1], torch.full((2, 3), 19.0))

    # 2. (B, T) scale and (B, T) center on (B, P, T) tensor
    y_hat = torch.ones(2, 3, 2)
    out_bt = model.transform_output(
        y_hat,
        {
            "scale": torch.tensor([[2.0, 10.0], [3.0, 20.0]]),
            "center": torch.tensor([[1.0, -5.0], [2.0, -10.0]]),
        },
    )
    expected = torch.tensor(
        [
            [[3.0, 5.0], [3.0, 5.0], [3.0, 5.0]],
            [[5.0, 10.0], [5.0, 10.0], [5.0, 10.0]],
        ]
    )
    assert torch.allclose(out_bt, expected)

    # 3. Scalar per-target list scales [(1,), (1,)] on (B, P, T)
    out_scalar_list = model.transform_output(
        torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
        [torch.tensor([10.0]), torch.tensor([100.0])],
    )
    assert torch.allclose(
        out_scalar_list, torch.tensor([[[10.0, 200.0], [30.0, 400.0]]])
    )

    # 4. Univariate (B,) scale when B == Q must scale batch axis, not quantiles
    y_bq = torch.ones(3, 2, 1, 3)
    out_bq = model.transform_output(y_bq, torch.tensor([10.0, 20.0, 30.0]))
    for b_idx, val in enumerate((10.0, 20.0, 30.0)):
        assert torch.allclose(out_bq[b_idx], torch.full((2, 1, 3), val))

    # 5. List predictions when B == P must scale batch axis, not prediction length
    y_list_bp = [torch.ones(3, 3), torch.ones(3, 3)]
    out_bp = model.transform_output(y_list_bp, torch.tensor([10.0, 20.0, 30.0]))
    for b_idx, val in enumerate((10.0, 20.0, 30.0)):
        assert torch.allclose(out_bp[0][b_idx], torch.full((3,), val))
        assert torch.allclose(out_bp[1][b_idx], torch.full((3,), val))

    # 6. 0D per-target list scales when T == Q must scale target axis, not quantiles
    y_tq = torch.ones(1, 3, 2, 2)
    out_tq = model.transform_output(y_tq, [torch.tensor(10.0), torch.tensor(20.0)])
    assert torch.allclose(out_tq[:, :, 0, :], torch.full((1, 3, 2), 10.0))
    assert torch.allclose(out_tq[:, :, 1, :], torch.full((1, 3, 2), 20.0))
