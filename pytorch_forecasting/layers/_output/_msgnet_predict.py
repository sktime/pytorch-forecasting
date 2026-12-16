"""Prediction head used by MSGNet."""

import torch
import torch.nn as nn


class Predict(nn.Module):
    """Project each output channel from context length to prediction length."""

    def __init__(
        self,
        individual: bool,
        c_out: int,
        seq_len: int,
        pred_len: int,
        dropout: float,
    ):
        super().__init__()
        self.individual = individual
        self.c_out = c_out
        if individual:
            self.seq2pred = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(c_out)]
            )
            self.dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(c_out)])
        else:
            self.seq2pred = nn.Linear(seq_len, pred_len)
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.individual:
            return self.dropout(self.seq2pred(x))
        return torch.stack(
            [self.dropout[i](self.seq2pred[i](x[:, i, :])) for i in range(self.c_out)],
            dim=1,
        )
