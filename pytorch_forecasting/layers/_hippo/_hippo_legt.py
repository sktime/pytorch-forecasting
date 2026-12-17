"""HiPPO-LegT projection onto Legendre polynomials."""

import numpy as np
from scipy import signal, special as ss
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hippo_legendre_transition(order: int):
    """Translated Legendre (LegT) HiPPO matrices.

    Parameters
    ----------
    order: int
        Order of the HiPPO projection.

    Returns
    -------
    tuple of np.ndarray
        The continuous-time ``(A, B)`` matrices of the LegT HiPPO operator,
        of shapes ``(order, order)`` and ``(order, 1)``.
    """
    poly_idx = np.arange(order, dtype=np.float64)
    poly_scale = (2 * poly_idx + 1)[:, None]
    col_idx, row_idx = np.meshgrid(poly_idx, poly_idx)
    leg_a = np.where(col_idx < row_idx, -1, (-1.0) ** (row_idx - col_idx + 1))
    leg_a = leg_a * poly_scale
    leg_b = (-1.0) ** poly_idx[:, None] * poly_scale
    return leg_a, leg_b


class HiPPOLegT(nn.Module):
    """HiPPO-LegT projection of a sequence onto Legendre polynomials.

    The module unrolls the discretized linear dynamics over the input
    sequence and returns the per-step Legendre coefficients.

    Parameters
    ----------
    order: int
        Order of the HiPPO projection (number of Legendre polynomials).
    dt: float, default=1.0
        Discretization step size. Should be roughly inverse to the length
        of the input sequence.
    discretization: str, default="bilinear"
        Discretization method passed to
        :func:`scipy.signal.cont2discrete`.
    """

    def __init__(
        self,
        order: int,
        dt: float = 1.0,
        discretization: str = "bilinear",
    ):
        super().__init__()
        self.order = order
        leg_a, leg_b = _hippo_legendre_transition(order)
        proj_c = np.ones((1, order))
        proj_d = np.zeros((1,))
        leg_a, leg_b, _, _, _ = signal.cont2discrete(
            (leg_a, leg_b, proj_c, proj_d), dt=dt, method=discretization
        )
        leg_b = leg_b.squeeze(-1)

        self.register_buffer("hippo_a", torch.as_tensor(leg_a, dtype=torch.float32))
        self.register_buffer("hippo_b", torch.as_tensor(leg_b, dtype=torch.float32))
        steps = np.arange(0.0, 1.0, dt)
        eval_matrix = ss.eval_legendre(np.arange(order)[:, None], 1 - 2 * steps).T
        self.register_buffer(
            "eval_matrix",
            torch.as_tensor(np.ascontiguousarray(eval_matrix), dtype=torch.float32),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project the input sequence onto Legendre polynomials.

        Parameters
        ----------
        inputs: torch.Tensor
            Input of shape ``(..., seq_len)`` where the last dimension
            is the time dimension.

        Returns
        -------
        torch.Tensor
            Legendre coefficients of shape ``(seq_len, ..., order)``.
        """
        hippo_a = self.hippo_a.to(dtype=inputs.dtype)
        hippo_b = self.hippo_b.to(dtype=inputs.dtype)
        state = torch.zeros(
            inputs.shape[:-1] + (self.order,),
            device=inputs.device,
            dtype=inputs.dtype,
        )
        states = []
        for step in inputs.movedim(-1, 0):
            step = step.unsqueeze(-1)
            state = F.linear(state, hippo_a) + step @ hippo_b.unsqueeze(0)
            states.append(state)
        return torch.stack(states, dim=0)

    def reconstruct(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Reconstruct the signal from Legendre coefficients.

        Parameters
        ----------
        coeffs: torch.Tensor
            Legendre coefficients of shape ``(..., order)``.

        Returns
        -------
        torch.Tensor
            Reconstructed signal of shape ``(..., eval_len)``.
        """
        eval_matrix = self.eval_matrix.to(dtype=coeffs.dtype)
        return (eval_matrix @ coeffs.unsqueeze(-1)).squeeze(-1)
