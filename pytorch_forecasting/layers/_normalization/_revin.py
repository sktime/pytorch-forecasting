"""
Reverse Instance Normalization (RevIN) layer.
---------------------------------------------
"""

import math

import torch
import torch.nn as nn


def _prod_dims(shape: torch.Size, dims: tuple[int, ...]) -> int:
    n_elem = 1
    for d in dims:
        n_elem *= shape[d]
    return n_elem


def _centered_rms_to_stdev_and_inv_std(
    centered: torch.Tensor,
    dim2reduce: tuple[int, ...],
    n_elem: int,
    eps: float,
    orig_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached stdev (in orig_dtype) and reciprocal stdev without overflow.

    Scaling ``vector_norm`` by ``1 / sqrt(n_elem)`` before computing
    ``hypot(rms, sqrt(eps))`` avoids squaring ``norm`` into overflow for inputs
    near the float32 dynamic range (e.g. ``1e18..1e19``).
    """
    with torch.no_grad():
        inv_sqrt_n = 1.0 / math.sqrt(n_elem)
        sqrt_eps = math.sqrt(eps)
        rms = torch.linalg.vector_norm(centered, dim=dim2reduce, keepdim=True)
        rms.mul_(inv_sqrt_n)
        if not bool(torch.isfinite(rms).all()):
            tiny = torch.finfo(centered.dtype).tiny
            scale = centered.abs().amax(dim=dim2reduce, keepdim=True).clamp_min(tiny)
            rms = torch.linalg.vector_norm(
                centered / scale, dim=dim2reduce, keepdim=True
            )
            rms.mul_(inv_sqrt_n).mul_(scale)
        stdev = torch.hypot(rms, rms.new_tensor(sqrt_eps))
        if orig_dtype in (torch.float16, torch.bfloat16):
            stdev_out = stdev.to(orig_dtype)
        else:
            stdev_out = stdev
        inv_std = stdev.reciprocal()
    return stdev_out, inv_std


def _var_to_stdev_and_inv_std(
    var: torch.Tensor, eps: float, orig_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached stdev (in orig_dtype) and reciprocal stdev from variance."""
    with torch.no_grad():
        var_eps = var.detach() + eps
        stdev = torch.sqrt(var_eps)
        if orig_dtype in (torch.float16, torch.bfloat16):
            stdev_out = stdev.to(orig_dtype)
        else:
            stdev_out = stdev
        inv_std = torch.rsqrt(var_eps)
    return stdev_out, inv_std


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True, subtract_last=False):
        """
        Reverse Instance Normalization (RevIN) layer.

        Parameters
        ----------
        num_features : int
            Number of input features.
        eps : float, optional
            A small value added to the denominator for numerical stability (default: 1e-5).
        affine : bool, optional
            If True, the layer will have learnable affine parameters (default: True).
        subtract_last: bool, optional
            If True, the last feature will be subtracted from the mean (default: False).
        """  # noqa: E501
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last

        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == "norm":
            if (
                type(self)._get_statistics is RevIN._get_statistics
                and type(self)._normalize is RevIN._normalize
            ):
                return self._forward_norm(x)
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        """Initialize learnable parameters if affine is True."""
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        """Fused single-pass normalization preserving exact RevIN semantics."""
        dim2reduce = tuple(range(1, x.ndim - 1))
        no_grad = not torch.is_grad_enabled()
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x

        if self.subtract_last:
            last = work[:, -1, :].unsqueeze(1)
            if no_grad:
                last = last.detach()
            self.last = last.to(x.dtype) if low_prec else last
            center_w = self.last.to(work.dtype) if low_prec else last
            xc = work - center_w
            if dim2reduce:
                n_elem = _prod_dims(x.shape, dim2reduce)
                if n_elem > 0 and not low_prec and len(dim2reduce) == 1:
                    xc_cent = xc - xc.mean(dim=dim2reduce, keepdim=True)
                    self.stdev, inv_std = _centered_rms_to_stdev_and_inv_std(
                        xc_cent, dim2reduce, n_elem, self.eps, x.dtype
                    )
                else:
                    var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype
                    )
            else:
                var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
                self.stdev, inv_std = _var_to_stdev_and_inv_std(var, self.eps, x.dtype)
        else:
            mean = work.mean(dim=dim2reduce, keepdim=True).detach()
            self.mean = mean.to(x.dtype) if low_prec else mean
            center_w = self.mean.to(work.dtype) if low_prec else mean
            xc = work - center_w
            if dim2reduce:
                n_elem = _prod_dims(x.shape, dim2reduce)
                if n_elem > 0 and not low_prec:
                    self.stdev, inv_std = _centered_rms_to_stdev_and_inv_std(
                        xc, dim2reduce, n_elem, self.eps, x.dtype
                    )
                else:
                    var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype
                    )
            else:
                var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
                self.stdev, inv_std = _var_to_stdev_and_inv_std(var, self.eps, x.dtype)

        out_dtype = torch.promote_types(x.dtype, self.stdev.dtype)
        if self.affine:
            out_dtype = torch.promote_types(
                out_dtype,
                torch.promote_types(self.affine_weight.dtype, self.affine_bias.dtype),
            )
            w = self.affine_weight.to(work.dtype)
            b = self.affine_bias.to(work.dtype)
            scale = inv_std * w
            out = xc.mul_(scale).add_(b) if no_grad else xc * scale + b
        else:
            out = xc.mul_(inv_std) if no_grad else xc * inv_std

        return out.to(out_dtype) if out.dtype != out_dtype else out

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        no_grad = not torch.is_grad_enabled()
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x
        if self.subtract_last:
            last = work[:, -1, :].unsqueeze(1)
            if no_grad:
                last = last.detach()
            self.last = last.to(x.dtype) if low_prec else last
        else:
            mean = work.mean(dim=dim2reduce, keepdim=True).detach()
            self.mean = mean.to(x.dtype) if low_prec else mean

        if dim2reduce:
            n_elem = _prod_dims(x.shape, dim2reduce)
            if n_elem > 0 and not low_prec:
                if self.subtract_last:
                    if len(dim2reduce) == 1:
                        xc = work - self.last
                        xc_cent = xc - xc.mean(dim=dim2reduce, keepdim=True)
                        self.stdev, _ = _centered_rms_to_stdev_and_inv_std(
                            xc_cent, dim2reduce, n_elem, self.eps, x.dtype
                        )
                    else:
                        var = torch.var(
                            work, dim=dim2reduce, keepdim=True, unbiased=False
                        )
                        self.stdev, _ = _var_to_stdev_and_inv_std(
                            var, self.eps, x.dtype
                        )
                else:
                    xc = work - self.mean
                    self.stdev, _ = _centered_rms_to_stdev_and_inv_std(
                        xc, dim2reduce, n_elem, self.eps, x.dtype
                    )
                return
            var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
            self.stdev, _ = _var_to_stdev_and_inv_std(var, self.eps, x.dtype)
            return

        var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
        self.stdev, _ = _var_to_stdev_and_inv_std(var, self.eps, x.dtype)

    def _normalize(self, x):
        no_grad = not torch.is_grad_enabled()
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x
        center = self.last if self.subtract_last else self.mean
        center_w = center.to(work.dtype)
        xc = work - center_w
        if low_prec:
            inv_std = torch.rsqrt(self.stdev.to(work.dtype).square())
        else:
            inv_std = self.stdev.to(work.dtype).reciprocal()
        out_dtype = torch.promote_types(x.dtype, self.stdev.dtype)
        if self.affine:
            out_dtype = torch.promote_types(
                out_dtype,
                torch.promote_types(self.affine_weight.dtype, self.affine_bias.dtype),
            )
            w = self.affine_weight.to(work.dtype)
            b = self.affine_bias.to(work.dtype)
            scale = inv_std * w
            out = xc.mul_(scale).add_(b) if no_grad else xc * scale + b
        else:
            out = xc.mul_(inv_std) if no_grad else xc * inv_std
        return out.to(out_dtype) if out.dtype != out_dtype else out

    def _denormalize(self, x):
        no_grad = not torch.is_grad_enabled()
        center = self.last if self.subtract_last else self.mean
        out_dtype = torch.promote_types(
            x.dtype, torch.promote_types(self.stdev.dtype, center.dtype)
        )
        if self.affine:
            out_dtype = torch.promote_types(
                out_dtype,
                torch.promote_types(self.affine_weight.dtype, self.affine_bias.dtype),
            )
        low_prec = out_dtype in (torch.float16, torch.bfloat16)
        work_dtype = torch.float32 if low_prec else out_dtype
        work = x.to(work_dtype)
        center_w = center.to(work_dtype)
        stdev_w = self.stdev.to(work_dtype)
        if self.affine:
            w = self.affine_weight.to(work_dtype)
            b = self.affine_bias.to(work_dtype)
            scale = stdev_w / (w + self.eps * self.eps)
            if no_grad:
                out = work.sub(b).mul_(scale).add_(center_w)
            else:
                out = (work - b) * scale + center_w
        else:
            if no_grad:
                out = work.mul(stdev_w).add_(center_w)
            else:
                out = work * stdev_w + center_w
        return out.to(out_dtype) if out.dtype != out_dtype else out
