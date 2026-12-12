"""Tests for concat_sequences in pytorch_forecasting.utils._utils."""

import pytest
import torch
from torch.nn.utils import rnn

from pytorch_forecasting.utils._utils import concat_sequences


def test_concat_sequences_packed():
    """Verify concat_sequences concatenates PackedSequence inputs properly."""
    x1 = torch.tensor([[[1.0], [2.0], [0.0]], [[3.0], [0.0], [0.0]]])
    l1 = torch.tensor([2, 1])
    x2 = torch.tensor([[[4.0], [5.0], [6.0]]])
    l2 = torch.tensor([3])

    p1 = rnn.pack_padded_sequence(x1, l1, batch_first=True, enforce_sorted=False)
    p2 = rnn.pack_padded_sequence(x2, l2, batch_first=True, enforce_sorted=False)

    out = concat_sequences([p1, p2])
    assert isinstance(out, rnn.PackedSequence)

    unpacked, lengths = rnn.pad_packed_sequence(out, batch_first=True)
    assert lengths.tolist() == [2, 1, 3]
    assert torch.equal(unpacked[0, :2], x1[0, :2])
    assert torch.equal(unpacked[1, :1], x1[1, :1])
    assert torch.equal(unpacked[2, :3], x2[0, :3])


def test_concat_sequences_tensors():
    """Verify concat_sequences concatenates tensor inputs along batch dim."""
    x1 = torch.randn(2, 4, 3)
    x2 = torch.randn(3, 4, 3)
    out = concat_sequences([x1, x2])
    assert out.shape == (5, 4, 3)
    assert torch.equal(out[:2], x1)
    assert torch.equal(out[2:], x2)


def test_concat_sequences_nested_tuple():
    """Verify concat_sequences handles nested tuples of sequences."""
    x1 = (torch.randn(2, 3), torch.randn(2, 4))
    x2 = (torch.randn(3, 3), torch.randn(3, 4))
    out = concat_sequences([x1, x2])
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert out[0].shape == (5, 3)
    assert out[1].shape == (5, 4)


def test_concat_sequences_unsupported_type():
    """Verify concat_sequences raises ValueError for unsupported types."""
    with pytest.raises(ValueError, match="Unsupported sequence type"):
        concat_sequences(["unsupported"])
