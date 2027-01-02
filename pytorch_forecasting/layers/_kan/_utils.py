"""
Utility functions for KAN (Kolmogorov Arnold Network) Layer.
Contains B-spline computations, curve transformations, and grid manipulation functions.
"""

import torch


def b_batch(x, grid, k=0):
    """
    Evaluate x on B-spline bases

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of inputs, shape (number of splines, number of samples).
    grid : torch.Tensor
        2D tensor of grids, shape (number of splines, number of grid points).
    k : int
        The piecewise polynomial order of splines.
    extend : bool
        If True, k points are extended on both ends. If False, no extension
        (zero boundary condition). Default: True.

    Returns
    -------
    spline values : torch.Tensor
        3D tensor of shape (batch, in_dim, G+k), where G is the number of
        grid intervals and k is the spline order.

    Examples
    --------
    The following is an example from the original `pykan` library, adapted here
    for illustration within the PyTorch Forecasting integration.

    Install the `pykan` package first:
    pip install pykan
    Then use:

    >>> from pytorch_forecasting.layers._kan._utils import b_batch
    >>> import torch
    >>> x = torch.rand(100, 2)
    >>> grid = torch.linspace(-1, 1, steps=11)[None, :].expand(2, 11)
    >>> b_batch(x, grid, k=3).shape
    torch.Size([100, 2, 7])
    """

    x_u = x.unsqueeze(dim=2)
    g_u = grid.unsqueeze(dim=0)
    out_dtype = torch.promote_types(x_u.dtype, g_u.dtype)
    work_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )
    x_w = x_u.to(work_dtype)
    g_w = g_u.to(work_dtype)

    val = ((x_w >= g_w[:, :, :-1]) & (x_w < g_w[:, :, 1:])).to(work_dtype)
    if k == 0:
        return val.to(out_dtype)

    n_pts = grid.size(1)
    no_grad = not torch.is_grad_enabled()
    min_abs = torch.finfo(work_dtype).tiny * 2.0
    for p in range(1, k + 1):
        g_l = g_w[:, :, : n_pts - 1 - p]
        g_r = g_w[:, :, p + 1 :]
        d_l = g_w[:, :, p : n_pts - 1] - g_l
        d_r = g_r - g_w[:, :, 1 : n_pts - p]

        # Safe reciprocals on small (1, in_dim, n_pts) tensors avoid NaNs/overflows
        # and eliminate full-size (batch, in_dim, n_pts) nan_to_num copies.
        nz_l = d_l.abs() > min_abs
        inv_l = torch.where(nz_l, torch.where(nz_l, d_l, 1.0).reciprocal(), 0.0)
        nz_r = d_r.abs() > min_abs
        inv_r = torch.where(nz_r, torch.where(nz_r, d_r, 1.0).reciprocal(), 0.0)

        if no_grad:
            v_l = val[:, :, :-1] * (x_w - g_l)
            v_l.mul_(inv_l)
            v_r = val[:, :, 1:] * (g_r - x_w)
            v_r.mul_(inv_r)
            v_l.add_(v_r)
            val = v_l
        else:
            val = (x_w - g_l) * inv_l * val[:, :, :-1] + (g_r - x_w) * inv_r * val[
                :, :, 1:
            ]

    return val.to(out_dtype) if work_dtype != out_dtype else val


def coef2curve(x_eval, grid, coef, k):
    """
    Converting B-spline coefficients to B-spline curves. Evaluate x on B-spline curves
    (summing up b_batch results over B-spline basis).

    Parameters
    ----------
    x_eval : torch.Tensor
        2D tensor of shape (batch, in_dim).
    grid : torch.Tensor
        2D tensor of shape (in_dim, G+2k). G: the number of grid intervals;
        k: spline order.
    coef : torch.Tensor
        3D tensor of shape (in_dim, out_dim, G+k).
    k : int
        The piecewise polynomial order of splines.

    Returns
    -------
    y_eval : torch.Tensor
        3D tensor of shape (batch, in_dim, out_dim).
    """

    b_splines = b_batch(x_eval, grid, k=k)
    coef_t = coef.to(b_splines)
    y_eval = torch.bmm(b_splines.transpose(0, 1), coef_t.transpose(1, 2)).transpose(
        0, 1
    )

    return y_eval


def curve2coef(x_eval, y_eval, grid, k):
    """
    Estimate spline coefficients via batched least squares.

    Parameters
    ----------
    x_eval : torch.Tensor
        2D tensor of shape (batch, in_dim).
    y_eval : torch.Tensor
        3D tensor of shape (batch, in_dim, out_dim).
    grid : torch.Tensor
        2D tensor of shape (in_dim, grid + 2 * k).
    k : int
        Spline order.
    lamb : float
        Regularized least square lambda.

    Returns
    -------
    coef : torch.Tensor
        3D tensor of shape (in_dim, out_dim, G + k).
    """
    mat = b_batch(x_eval, grid, k).transpose(0, 1)  # (in_dim, batch, n_coef)
    rhs = y_eval.permute(1, 0, 2).to(mat)  # (in_dim, batch, out_dim)

    # Factor A^T A once per input dimension instead of expanding across out_dim
    # (reduces factorizations from in_dim * out_dim to in_dim), with condition
    # and backward-residual certification falling back to lstsq on rank-deficient
    # or underdetermined slices.
    if (
        mat.dtype in (torch.float32, torch.float64)
        and mat.size(1) >= mat.size(2)
        and mat.size(2) > 0
    ):
        at = mat.transpose(-1, -2)
        ata = torch.bmm(at, mat)
        atb = torch.bmm(at, rhs)
        chol, info = torch.linalg.cholesky_ex(ata)
        tol = 1e-6 if mat.dtype == torch.float32 else 1e-12
        res_tol = 1e-4 if mat.dtype == torch.float32 else 1e-10
        if bool((info == 0).all()):
            ata_diag = ata.diagonal(dim1=-2, dim2=-1)
            chol_diag = chol.diagonal(dim1=-2, dim2=-1)
            if bool(((ata_diag > 0) & (chol_diag.pow(2) > tol * ata_diag)).all()):
                coef_chol = torch.cholesky_solve(atb, chol)
                resid = (torch.bmm(mat, coef_chol) - rhs).abs().amax(dim=(-2, -1))
                rhs_scale = rhs.abs().amax(dim=(-2, -1)).clamp_min(1.0)
                if bool((resid <= res_tol * rhs_scale).all()):
                    return coef_chol.transpose(1, 2)

    coef = torch.linalg.lstsq(mat, rhs).solution.transpose(1, 2)
    return coef


def extend_grid(grid, k_extend=0):
    """
    Extend a grid tensor by padding both ends with equal spacing.

    Parameters
    ----------
    grid : torch.Tensor
        Grid of shape (in_dim, grid_points).
    k_extend : int
        Number of points to extend on both ends.

    Returns
    -------
    grid : torch.Tensor
        Extended grid of shape (in_dim, grid_points + 2 * k_extend).
    """
    if k_extend <= 0:
        return grid

    h = (grid[:, [-1]] - grid[:, [0]]) / (grid.shape[1] - 1)
    steps = torch.arange(k_extend, 0, -1, device=grid.device, dtype=grid.dtype)[None, :]
    left = grid[:, [0]] - h * steps
    right = grid[:, [-1]] + h * steps.flip(1)
    return torch.cat([left, grid, right], dim=1)


def sparse_mask(in_dim, out_dim):
    """
    Generate a sparse connection mask between input and output units.

    Parameters
    ----------
    in_dim : int
        Number of input units.
    out_dim : int
        Number of output units.

    Returns
    -------
    mask : torch.Tensor
        Sparse binary mask of shape (in_dim, out_dim).
    """
    in_coord = torch.arange(in_dim) * 1 / in_dim + 1 / (2 * in_dim)
    out_coord = torch.arange(out_dim) * 1 / out_dim + 1 / (2 * out_dim)

    dist_mat = torch.abs(out_coord[:, None] - in_coord[None, :])
    in_nearest = torch.argmin(dist_mat, dim=0)
    in_connection = torch.stack([torch.arange(in_dim), in_nearest]).permute(1, 0)
    out_nearest = torch.argmin(dist_mat, dim=1)
    out_connection = torch.stack([out_nearest, torch.arange(out_dim)]).permute(1, 0)
    all_connection = torch.cat([in_connection, out_connection], dim=0)
    mask = torch.zeros(in_dim, out_dim)
    mask[all_connection[:, 0], all_connection[:, 1]] = 1.0

    return mask
