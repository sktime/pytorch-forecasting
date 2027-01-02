"""
Moving Average Filter Block
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MovingAvg(nn.Module):
    """
    Moving Average block for smoothing and trend extraction from time series data.

    A moving average is a smoothing technique that creates a series of averages from
    different subsets of a time series.

    For example: Given a time series ``x = [x_1, x_2, ..., x_n]``, the moving average
    with a kernel size of `k` calculates the average of each subset of `k` consecutive
    elements, resulting in a new series of averages.

    Parameters
    ----------
    kernel_size : int
        Size of the moving average kernel.
    stride : int
        Stride for the moving average operation, typically set to 1.
    """

    _PREFIX_SUM_KERNEL_THRESHOLD = 32

    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        if kernel_size % 2 == 0:
            self.padding_left = kernel_size // 2 - 1
            self.padding_right = kernel_size // 2
        else:
            self.padding_left = kernel_size // 2
            self.padding_right = kernel_size // 2
        self.avg = nn.AvgPool1d(kernel_size, stride=stride, padding=0)

    def _pad_replicate(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, n_channels = x.shape
        pl = self.padding_left
        pr = self.padding_right
        if not torch.is_grad_enabled():
            padded = torch.empty(
                (batch_size, seq_len + pl + pr, n_channels),
                dtype=x.dtype,
                device=x.device,
            )
            if pl > 0:
                padded[:, :pl, :] = x[:, :1, :]
            padded[:, pl : pl + seq_len, :] = x
            if pr > 0:
                padded[:, pl + seq_len :, :] = x[:, -1:, :]
            return padded
        front = x[:, :1, :].expand(batch_size, pl, n_channels)
        end = x[:, -1:, :].expand(batch_size, pr, n_channels)
        return torch.cat((front, x, end), dim=1)

    def _forward_prefix_sum(self, x_padded: torch.Tensor) -> torch.Tensor | None:
        k = self.kernel_size
        stride = self.stride
        p_t = x_padded.transpose(1, 2).contiguous()
        work_dtype = (
            torch.float64
            if p_t.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else p_t.dtype
        )
        if p_t.dtype != work_dtype:
            p_t = p_t.to(work_dtype)

        l_in = p_t.size(-1)
        l_out = (l_in - k) // stride + 1
        no_grad = not torch.is_grad_enabled()

        cs = torch.cumsum(p_t, dim=-1)
        # If any input element is NaN/Inf or the running sum overflows, cs[..., -1]
        # is guaranteed non-finite; fall back to AvgPool1d so non-finite values
        # remain strictly local to their windows.
        if not bool(torch.isfinite(cs[..., -1]).all()):
            return None

        cs_p = F.pad(cs, (1, 0))
        win = (
            cs_p[..., k : k + l_out * stride : stride]
            - cs_p[..., 0 : l_out * stride : stride]
        )
        out = win.mul_(1.0 / k) if no_grad else win * (1.0 / k)

        if out.dtype != x_padded.dtype:
            out = out.to(x_padded.dtype)
        return out.transpose(1, 2)

    def forward(self, x):
        if self.kernel_size % 2 == 0:
            self.padding_left = self.kernel_size // 2 - 1
            self.padding_right = self.kernel_size // 2
        else:
            self.padding_left = self.kernel_size // 2
            self.padding_right = self.kernel_size // 2

        seq_len = x.size(1)
        if seq_len == 0:
            return x.clone()

        if self.kernel_size <= 1:
            if self.stride == 1:
                return x.clone()
            return x[:, :: self.stride, :].clone()

        x_padded = self._pad_replicate(x)
        can_bypass_avg = (
            type(self.avg) is nn.AvgPool1d
            and not self.avg._forward_hooks
            and not self.avg._forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
        )

        if (
            can_bypass_avg
            and x_padded.is_floating_point()
            and self.kernel_size > self._PREFIX_SUM_KERNEL_THRESHOLD
            and x_padded.size(1) >= self.kernel_size
        ):
            prefix_out = self._forward_prefix_sum(x_padded)
            if prefix_out is not None:
                return prefix_out

        x_transposed = x_padded.permute(0, 2, 1)
        if can_bypass_avg:
            x_smoothed = F.avg_pool1d(
                x_transposed, kernel_size=self.kernel_size, stride=self.stride
            )
        else:
            x_smoothed = self.avg(x_transposed)
        x_out = x_smoothed.permute(0, 2, 1)
        return x_out
