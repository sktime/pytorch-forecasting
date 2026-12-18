import pytest
import torch

from pytorch_forecasting.layers._attention._full_attention import FullAttention


@pytest.mark.parametrize(
    ("scale", "expected"),
    [(1.0, 0.8808), (None, 0.7311)],
)
def test_finfo_mask_honors_scale(scale, expected):
    queries = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    keys = torch.tensor([[[[0.0, 0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0, 0.0]]]])
    values = torch.tensor([[[[0.0]], [[1.0]]]])
    attention = FullAttention(
        mask_flag=False,
        scale=scale,
        attention_dropout=0.0,
        use_finfo_mask=True,
    )

    output, _ = attention(queries, keys, values, attn_mask=None)

    assert output.item() == pytest.approx(expected, abs=1e-4)
