"""Tests for reductions with broadcastable masks."""

import torch

from pytorch_forecasting.utils import masked_op


def test_masked_mean_with_shared_feature_mask():
    """A shared feature mask must count all selected features in each row."""
    values = torch.tensor([[1.0, 10.0, 3.0], [2.0, 20.0, 6.0]])
    mask = torch.tensor([True, False, True])
    torch.testing.assert_close(
        masked_op(values, dim=1, mask=mask), torch.tensor([2.0, 4.0])
    )


def test_masked_mean_with_singleton_dimension():
    """Each valid time step contributes once per feature after broadcasting."""
    values = torch.arange(12.0).reshape(2, 3, 2)
    mask = torch.tensor([[[True], [False], [True]], [[False], [True], [True]]])
    expected = masked_op(values, dim=-1, mask=mask.expand_as(values))
    torch.testing.assert_close(
        masked_op(values, dim=-1, mask=mask), expected, equal_nan=True
    )
