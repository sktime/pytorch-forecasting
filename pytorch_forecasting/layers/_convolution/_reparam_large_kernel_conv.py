"""
Reparameterizable Large Kernel Convolution.
"""

import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F

# Analytical FLOP crossover where O(N log N) depthwise FFT linear convolution
# outperforms PyTorch's per-channel spatial loop on CPU.
_FFT_MIN_KERNEL_SIZE = 15


def _next_smooth_fft_len(n: int) -> int:
    """Return a fast FFT length >= n with prime factors in {2, 3, 5}.

    Prefers pure 2^a * 5^b (radix-4/5) lengths when within 1.1x of the
    smallest 2^a * 3^b * 5^c length, avoiding slower radix-3 passes in pocketfft.
    """
    if n <= 1:
        return 1
    best_any = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best_any:
        p35 = p5
        while p35 < best_any:
            val = p35
            while val < n:
                val <<= 1
            if val < best_any:
                best_any = val
            p35 *= 3
        p5 *= 5

    best_25 = best_any
    p5 = 1
    limit = int(best_any * 1.1) + 1
    while p5 <= limit:
        val = p5
        while val < n:
            val <<= 1
        if val < best_25:
            best_25 = val
        p5 *= 5
    return best_25


class ReparamLargeKernelConv(nn.Module):
    """
    Reparameterizable Large Kernel Convolution.

    This layer uses a large kernel (kernel_size) and
    a small kernel in parallel,then adds their outputs.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int
        Large kernel size.
    stride : int
        Stride.
    groups : int
        Number of groups.
    small_kernel_size : int
        Small kernel size.
    """

    def __init__(
        self, in_channels, out_channels, kernel_size, stride, groups, small_kernel_size
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.small_kernel_size = small_kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.groups = groups

        padding = kernel_size // 2
        self.lkb_origin = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        )

        self.small_conv = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=small_kernel_size,
                stride=stride,
                padding=small_kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        )

    def _can_use_fft(self, x: torch.Tensor) -> bool:
        return (
            not torch.jit.is_tracing()
            and not torch.onnx.is_in_onnx_export()
            and self.stride == 1
            and self.groups == self.in_channels == self.out_channels
            and self.groups > 1
            and self.kernel_size >= _FFT_MIN_KERNEL_SIZE
            and self.small_kernel_size <= self.kernel_size
            and self.kernel_size % 2 == 1
            and self.small_kernel_size % 2 == 1
            and x.dim() == 3
            and x.size(1) == self.in_channels
            and x.size(-1) > 0
            and x.dtype in (torch.float32, torch.float64)
            and self.lkb_origin[0].weight.dtype == x.dtype
            and self.lkb_origin[0].padding_mode == "zeros"
            and self.small_conv[0].padding_mode == "zeros"
            and not self.lkb_origin._forward_hooks
            and not self.lkb_origin._forward_pre_hooks
            and not self.lkb_origin[0]._forward_hooks
            and not self.lkb_origin[0]._forward_pre_hooks
            and not self.small_conv._forward_hooks
            and not self.small_conv._forward_pre_hooks
            and not self.small_conv[0]._forward_hooks
            and not self.small_conv[0]._forward_pre_hooks
        )

    def _forward_fft(self, x: torch.Tensor) -> torch.Tensor:
        """Exact depthwise linear convolution via FFT, sharing one rfft(x).

        Explicitly zero-pads ``x`` and each centered odd kernel to
        ``l_fft >= N + K - 1`` so circular convolution has zero wraparound and
        matches ``F.conv1d(x, w, padding=K // 2)`` for any ``N`` (including ``N < K``).
        In eval mode with tracked BatchNorm statistics, folds both BN affine
        transforms into the kernel spectra and runs a single ``irfft``.
        """
        seq_len = x.size(-1)
        l_fft = _next_smooth_fft_len(
            seq_len + max(self.kernel_size, self.small_kernel_size) - 1
        )
        pad_big = self.kernel_size // 2
        pad_sm = self.small_kernel_size // 2

        w_big = self.lkb_origin[0].weight.squeeze(1)
        w_sm = self.small_conv[0].weight.squeeze(1)
        bn_big = self.lkb_origin[1]
        bn_sm = self.small_conv[1]

        x_f = torch.fft.rfft(F.pad(x, (0, l_fft - seq_len)), n=l_fft, dim=-1)

        if (
            not self.training
            and not bn_big.training
            and not bn_sm.training
            and bn_big.track_running_stats
            and bn_sm.track_running_stats
            and bn_big.running_var is not None
            and bn_sm.running_var is not None
        ):
            s_big = (
                bn_big.weight * torch.rsqrt(bn_big.running_var + bn_big.eps)
                if bn_big.affine
                else torch.rsqrt(bn_big.running_var + bn_big.eps)
            )
            s_sm = (
                bn_sm.weight * torch.rsqrt(bn_sm.running_var + bn_sm.eps)
                if bn_sm.affine
                else torch.rsqrt(bn_sm.running_var + bn_sm.eps)
            )
            w_big_s = w_big * s_big.to(w_big.dtype).unsqueeze(1)
            w_sm_s = w_sm * s_sm.to(w_sm.dtype).unsqueeze(1)
            w_big_c = torch.roll(
                F.pad(w_big_s, (0, l_fft - self.kernel_size)),
                shifts=-pad_big,
                dims=-1,
            )
            w_sm_c = torch.roll(
                F.pad(w_sm_s, (0, l_fft - self.small_kernel_size)),
                shifts=-pad_sm,
                dims=-1,
            )
            w_f = torch.fft.rfft(w_big_c, n=l_fft, dim=-1).conj()
            w_f = w_f + torch.fft.rfft(w_sm_c, n=l_fft, dim=-1).conj()

            y = torch.fft.irfft(x_f * w_f, n=l_fft, dim=-1)[..., :seq_len]
            b_eff = -s_big * bn_big.running_mean - s_sm * bn_sm.running_mean
            if bn_big.affine:
                b_eff = b_eff + bn_big.bias
            if bn_sm.affine:
                b_eff = b_eff + bn_sm.bias
            if not torch.is_grad_enabled():
                y.add_(b_eff.to(y.dtype).unsqueeze(0).unsqueeze(-1))
            else:
                y = y + b_eff.to(y.dtype).unsqueeze(0).unsqueeze(-1)
            return y

        w_big_c = torch.roll(
            F.pad(w_big, (0, l_fft - self.kernel_size)), shifts=-pad_big, dims=-1
        )
        w_sm_c = torch.roll(
            F.pad(w_sm, (0, l_fft - self.small_kernel_size)), shifts=-pad_sm, dims=-1
        )
        w_big_f = torch.fft.rfft(w_big_c, n=l_fft, dim=-1).conj()
        w_sm_f = torch.fft.rfft(w_sm_c, n=l_fft, dim=-1).conj()

        y_big = torch.fft.irfft(x_f * w_big_f, n=l_fft, dim=-1)[..., :seq_len]
        y_sm = torch.fft.irfft(x_f * w_sm_f, n=l_fft, dim=-1)[..., :seq_len]

        return bn_big(y_big) + bn_sm(y_sm)

    def forward(self, x):
        if self._can_use_fft(x):
            return self._forward_fft(x)
        return self.lkb_origin(x) + self.small_conv(x)
