import math

import torch

from pytorch_forecasting.layers._embeddings._positional_embedding import (
    PositionalEmbedding,
)


def test_positional_embedding_supports_odd_d_model():
    max_len = 12
    embedding = PositionalEmbedding(d_model=9, max_len=max_len)

    output = embedding(torch.empty(1, max_len, 9))

    assert output.shape == (1, max_len, 9)


def test_positional_embedding_even_d_model_matches_old_formula():
    d_model = 8
    max_len = 12
    position = torch.arange(0, max_len).float().unsqueeze(1)
    div_term = (
        torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
    ).exp()
    expected = torch.zeros(max_len, d_model).float()
    expected[:, 0::2] = torch.sin(position * div_term)
    expected[:, 1::2] = torch.cos(position * div_term)
    expected = expected.unsqueeze(0)

    embedding = PositionalEmbedding(d_model=d_model, max_len=max_len)
    output = embedding(torch.empty(1, max_len, d_model))

    assert torch.equal(output, expected)
