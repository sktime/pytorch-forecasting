"""1D spectral convolution in the Fourier domain."""

import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    """1D Fourier layer: FFT, linear transform, inverse FFT.

    The layer transforms the input into the frequency domain, applies a
    learnable complex linear transform to the lowest ``modes`` frequency
    components and transforms the result back to the time domain.

    Parameters
    ----------
    in_channels: int
        Number of input channels.
    out_channels: int
        Number of output channels.
    modes: int
        Number of lowest Fourier modes the transform is applied to.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1 / (in_channels * out_channels)
        self.weights_real = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes)
        )
        self.weights_imag = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes)
        )

    def _compl_mul1d(
        self,
        order: str,
        inputs: torch.Tensor,
        weights_real: torch.Tensor,
        weights_imag: torch.Tensor,
    ) -> torch.Tensor:
        return torch.complex(
            torch.einsum(order, inputs.real, weights_real)
            - torch.einsum(order, inputs.imag, weights_imag),
            torch.einsum(order, inputs.real, weights_imag)
            + torch.einsum(order, inputs.imag, weights_real),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frequency-domain filtering.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(batch_size, channels, features, seq_len)``.

        Returns
        -------
        torch.Tensor
            Filtered output of the same shape as the input when
            ``in_channels == out_channels``.
        """
        seq_len = x.size(-1)
        x_ft = torch.fft.rfft(x, dim=-1)
        n_modes = min(self.modes, x_ft.size(-1))
        out_ft = torch.zeros(
            x.shape[0],
            x.shape[1],
            self.out_channels,
            x_ft.size(-1),
            device=x.device,
            dtype=torch.cfloat,
        )
        out_ft[..., :n_modes] = self._compl_mul1d(
            "bjix,iox->bjox",
            x_ft[..., :n_modes],
            self.weights_real[..., :n_modes],
            self.weights_imag[..., :n_modes],
        )
        return torch.fft.irfft(out_ft, n=seq_len, dim=-1)
