"""
Reverse Instance Normalization (RevIN) layer.
---------------------------------------------
"""

import torch
import torch.nn as nn


def _prod_dims(shape: torch.Size, dims: tuple[int, ...]) -> int:
    n_elem = 1
    for d in dims:
        n_elem *= shape[d]
    return n_elem


def _var_to_stdev_and_inv_std(
    var: torch.Tensor, eps: float, orig_dtype: torch.dtype, no_grad: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached stdev (in orig_dtype) and reciprocal stdev (in var.dtype)."""
    var_det = var.detach()
    var_eps = var_det.add_(eps) if no_grad else var_det + eps
    stdev = torch.sqrt(var_eps)
    if orig_dtype in (torch.float16, torch.bfloat16):
        stdev_out = stdev.to(orig_dtype)
    else:
        stdev_out = stdev
    inv_std = var_eps.rsqrt_() if no_grad else torch.rsqrt(var_eps)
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

    def _compute_var(
        self, centered: torch.Tensor, dim2reduce: tuple[int, ...], n_elem: int
    ) -> torch.Tensor:
        if not torch.is_grad_enabled():
            norm = torch.linalg.vector_norm(centered, dim=dim2reduce, keepdim=True)
            return norm.square_().div_(n_elem)
        return centered.square().mean(dim=dim2reduce, keepdim=True)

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
            xc = work - last
            if dim2reduce:
                n_elem = _prod_dims(x.shape, dim2reduce)
                if n_elem > 0:
                    if len(dim2reduce) == 1:
                        x_cent = xc - xc.mean(dim=dim2reduce, keepdim=True)
                        var = self._compute_var(x_cent, dim2reduce, n_elem)
                    else:
                        var = torch.var(
                            work, dim=dim2reduce, keepdim=True, unbiased=False
                        )
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype, no_grad
                    )
                else:
                    var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype, no_grad
                    )
            else:
                var = torch.zeros_like(xc)
                self.stdev, inv_std = _var_to_stdev_and_inv_std(
                    var, self.eps, x.dtype, no_grad
                )
        else:
            mean = work.mean(dim=dim2reduce, keepdim=True).detach()
            self.mean = mean.to(x.dtype) if low_prec else mean
            xc = work - mean
            if dim2reduce:
                n_elem = _prod_dims(x.shape, dim2reduce)
                if n_elem > 0:
                    var = self._compute_var(xc, dim2reduce, n_elem)
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype, no_grad
                    )
                else:
                    var = torch.var(xc, dim=dim2reduce, keepdim=True, unbiased=False)
                    self.stdev, inv_std = _var_to_stdev_and_inv_std(
                        var, self.eps, x.dtype, no_grad
                    )
            else:
                var = torch.zeros_like(xc)
                self.stdev, inv_std = _var_to_stdev_and_inv_std(
                    var, self.eps, x.dtype, no_grad
                )

        if self.affine:
            w = self.affine_weight.to(work.dtype) if low_prec else self.affine_weight
            b = self.affine_bias.to(work.dtype) if low_prec else self.affine_bias
            scale = inv_std * w
            out = xc.mul_(scale).add_(b) if no_grad else xc * scale + b
        else:
            out = xc.mul_(inv_std) if no_grad else xc * inv_std

        return out.to(x.dtype) if low_prec else out

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x
        if self.subtract_last:
            last = work[:, -1, :].unsqueeze(1).detach()
            self.last = last.to(x.dtype) if low_prec else last
        else:
            mean = work.mean(dim=dim2reduce, keepdim=True).detach()
            self.mean = mean.to(x.dtype) if low_prec else mean

        if dim2reduce:
            n_elem = _prod_dims(x.shape, dim2reduce)
            if n_elem > 0:
                if self.subtract_last:
                    if len(dim2reduce) == 1:
                        center_w = self.last.to(work.dtype) if low_prec else self.last
                        x_cent = work - center_w
                        x_cent = x_cent - x_cent.mean(dim=dim2reduce, keepdim=True)
                        var = self._compute_var(x_cent, dim2reduce, n_elem)
                    else:
                        var = torch.var(
                            work, dim=dim2reduce, keepdim=True, unbiased=False
                        )
                else:
                    center_w = self.mean.to(work.dtype) if low_prec else self.mean
                    var = self._compute_var(work - center_w, dim2reduce, n_elem)
                self.stdev, _ = _var_to_stdev_and_inv_std(
                    var, self.eps, x.dtype, not torch.is_grad_enabled()
                )
                return

        var = torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False)
        self.stdev = torch.sqrt(var + self.eps).detach()

    def _normalize(self, x):
        no_grad = not torch.is_grad_enabled()
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x
        center = self.last if self.subtract_last else self.mean
        center_w = center.to(work.dtype) if low_prec else center
        xc = work - center_w
        if low_prec:
            inv_std = torch.rsqrt(self.stdev.to(work.dtype).square_())
        else:
            inv_std = self.stdev.reciprocal()
        if self.affine:
            w = self.affine_weight.to(work.dtype) if low_prec else self.affine_weight
            b = self.affine_bias.to(work.dtype) if low_prec else self.affine_bias
            scale = inv_std * w
            out = xc.mul_(scale).add_(b) if no_grad else xc * scale + b
        else:
            out = xc.mul_(inv_std) if no_grad else xc * inv_std
        return out.to(x.dtype) if low_prec else out

    def _denormalize(self, x):
        no_grad = not torch.is_grad_enabled()
        low_prec = x.dtype in (torch.float16, torch.bfloat16)
        work = x.float() if low_prec else x
        center = self.last if self.subtract_last else self.mean
        center_w = center.to(work.dtype) if low_prec else center
        stdev_w = self.stdev.to(work.dtype) if low_prec else self.stdev
        if self.affine:
            w = self.affine_weight.to(work.dtype) if low_prec else self.affine_weight
            b = self.affine_bias.to(work.dtype) if low_prec else self.affine_bias
            scale = stdev_w / (w + self.eps * self.eps)
            offset = center_w - b * scale
        else:
            scale = stdev_w
            offset = center_w
        if no_grad:
            out = work.mul(scale).add_(offset)
        else:
            out = work * scale + offset
        return out.to(x.dtype) if low_prec else out
