import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_forecasting.layers._recurrent._mlstm.cell import mLSTMCell

_SCAN_CHUNK_SIZE = 16


def _normalize_norm_state(n: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if n.dtype in (torch.float16, torch.bfloat16):
        n_f = n.float()
        return (n_f / (torch.linalg.vector_norm(n_f, dim=-1, keepdim=True) + eps)).to(
            n.dtype
        )
    return n / (torch.linalg.vector_norm(n, dim=-1, keepdim=True) + eps)


def _parallel_chunk_scan(
    f: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    c0: torch.Tensor,
    n0: torch.Tensor,
    chunk_size: int = _SCAN_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute c_t = f_t * c_{t-1} + u_t and n_t = f_t * n_{t-1} + w_t across T.

    Uses a two-level parallel-chunk prefix scan:
    1. Run a ``chunk_size``-step recurrence across all ``B * M`` chunks in parallel
       (reducing sequential depth and autograd chain length by ``M``x while keeping
       memory traffic O(B*T*H)).
    2. Combine the ``M`` chunk summaries with an exact Hillis-Steele prefix scan
       (O(log M) steps) and propagate inter-chunk carries using intra-chunk
       cumulative forget products.
    """
    batch_size, seq_len, hidden_size = f.shape
    no_grad = not torch.is_grad_enabled()

    if seq_len == 0:
        empty = f.new_empty((batch_size, 0, hidden_size))
        return empty, empty

    c_dtype = torch.promote_types(torch.promote_types(u.dtype, f.dtype), c0.dtype)
    n_dtype = torch.promote_types(torch.promote_types(w.dtype, f.dtype), n0.dtype)
    u_c = u if u.dtype == c_dtype else u.to(c_dtype)
    f_c = f if f.dtype == c_dtype else f.to(c_dtype)
    c0_c = c0 if c0.dtype == c_dtype else c0.to(c_dtype)
    w_n = w if w.dtype == n_dtype else w.to(n_dtype)
    f_n = f if f.dtype == n_dtype else f.to(n_dtype)
    n0_n = n0 if n0.dtype == n_dtype else n0.to(n_dtype)

    if seq_len <= chunk_size:
        cs = torch.empty(
            (batch_size, seq_len, hidden_size), dtype=c_dtype, device=u_c.device
        )
        ns = torch.empty(
            (batch_size, seq_len, hidden_size), dtype=n_dtype, device=w_n.device
        )
        c_cur = c0_c.clone() if no_grad else c0_c
        n_cur = n0_n.clone() if no_grad else n0_n
        for t in range(seq_len):
            fc_t = f_c[:, t]
            fn_t = fc_t if f_n is f_c else f_n[:, t]
            if no_grad:
                c_cur.mul_(fc_t).add_(u_c[:, t])
                n_cur.mul_(fn_t).add_(w_n[:, t])
            else:
                c_cur = torch.addcmul(u_c[:, t], fc_t, c_cur)
                n_cur = torch.addcmul(w_n[:, t], fn_t, n_cur)
            cs[:, t] = c_cur
            ns[:, t] = n_cur
        return cs, ns

    pad = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad:
        fp_c = F.pad(f_c, (0, 0, 0, pad, 0, 0), value=1.0)
        fp_n = fp_c if f_n is f_c else F.pad(f_n, (0, 0, 0, pad, 0, 0), value=1.0)
        up = F.pad(u_c, (0, 0, 0, pad, 0, 0), value=0.0)
        wp = F.pad(w_n, (0, 0, 0, pad, 0, 0), value=0.0)
    else:
        fp_c, fp_n, up, wp = f_c, f_n, u_c, w_n

    num_chunks = fp_c.size(1) // chunk_size
    fb_c = fp_c.view(batch_size, num_chunks, chunk_size, hidden_size)
    fb_n = (
        fb_c
        if fp_n is fp_c
        else fp_n.view(batch_size, num_chunks, chunk_size, hidden_size)
    )
    ub = up.view(batch_size, num_chunks, chunk_size, hidden_size)
    wb = wp.view(batch_size, num_chunks, chunk_size, hidden_size)

    c_loc = torch.empty_like(ub)
    n_loc = torch.empty_like(wb)
    c_cur = ub.new_zeros((batch_size, num_chunks, hidden_size))
    n_cur = wb.new_zeros((batch_size, num_chunks, hidden_size))
    c_cur[:, 0] = c0_c
    n_cur[:, 0] = n0_n
    for j in range(chunk_size):
        fjc = fb_c[:, :, j]
        fjn = fjc if fb_n is fb_c else fb_n[:, :, j]
        if no_grad:
            c_cur.mul_(fjc).add_(ub[:, :, j])
            n_cur.mul_(fjn).add_(wb[:, :, j])
        else:
            c_cur = torch.addcmul(ub[:, :, j], fjc, c_cur)
            n_cur = torch.addcmul(wb[:, :, j], fjn, n_cur)
        c_loc[:, :, j] = c_cur
        n_loc[:, :, j] = n_cur

    # Compute prefix products and inter-chunk scan in at least float32 to avoid
    # float16/bfloat16 underflow in cumulative forget-gate products.
    scan_c_dtype = torch.promote_types(c_dtype, torch.float32)
    scan_n_dtype = torch.promote_types(n_dtype, torch.float32)
    c_wide = scan_c_dtype != c_dtype
    n_wide = scan_n_dtype != n_dtype

    fb_scan = fb_c.to(scan_c_dtype) if c_wide else fb_c
    fb_scan_n = fb_scan if fb_n is fb_c else (fb_n.to(scan_n_dtype) if n_wide else fb_n)
    c_loc_scan = c_loc.to(scan_c_dtype) if c_wide else c_loc
    n_loc_scan = n_loc.to(scan_n_dtype) if n_wide else n_loc

    p_in = torch.cumprod(fb_scan[:, 1:], dim=2)
    p_in_n = p_in if fb_scan_n is fb_scan else torch.cumprod(fb_scan_n[:, 1:], dim=2)
    a_blk = torch.cat(
        [fb_scan.new_ones((batch_size, 1, hidden_size)), p_in[:, :, -1]], dim=1
    )
    a_blk_n = (
        a_blk
        if fb_scan_n is fb_scan
        else torch.cat(
            [fb_scan_n.new_ones((batch_size, 1, hidden_size)), p_in_n[:, :, -1]], dim=1
        )
    )
    c_blk = c_loc_scan[:, :, -1]
    n_blk = n_loc_scan[:, :, -1]

    stride = 1
    while stride < num_chunks:
        a_cur = a_blk[:, stride:]
        c_blk = torch.cat(
            [c_blk[:, :stride], c_blk[:, stride:] + a_cur * c_blk[:, :-stride]], dim=1
        )
        a_cur_n = a_cur if a_blk_n is a_blk else a_blk_n[:, stride:]
        n_blk = torch.cat(
            [n_blk[:, :stride], n_blk[:, stride:] + a_cur_n * n_blk[:, :-stride]],
            dim=1,
        )
        if stride * 2 < num_chunks:
            a_blk = torch.cat([a_blk[:, :stride], a_cur * a_blk[:, :-stride]], dim=1)
            if a_blk_n is not a_blk:
                a_blk_n = torch.cat(
                    [a_blk_n[:, :stride], a_cur_n * a_blk_n[:, :-stride]], dim=1
                )
        stride *= 2

    if no_grad and not c_wide:
        c_loc_scan[:, 1:].addcmul_(p_in, c_blk[:, :-1].unsqueeze(2))
    else:
        c_loc_scan = torch.cat(
            [c_loc_scan[:, :1], c_loc_scan[:, 1:] + p_in * c_blk[:, :-1].unsqueeze(2)],
            dim=1,
        )
    if no_grad and not n_wide:
        n_loc_scan[:, 1:].addcmul_(p_in_n, n_blk[:, :-1].unsqueeze(2))
    else:
        n_loc_scan = torch.cat(
            [
                n_loc_scan[:, :1],
                n_loc_scan[:, 1:] + p_in_n * n_blk[:, :-1].unsqueeze(2),
            ],
            dim=1,
        )

    if c_wide:
        c_loc_scan = c_loc_scan.to(c_dtype)
    if n_wide:
        n_loc_scan = n_loc_scan.to(n_dtype)

    cs = c_loc_scan.reshape(batch_size, num_chunks * chunk_size, hidden_size)[
        :, :seq_len
    ]
    ns = n_loc_scan.reshape(batch_size, num_chunks * chunk_size, hidden_size)[
        :, :seq_len
    ]
    return cs, ns


class mLSTMLayer(nn.Module):
    """Implements a mLSTM (Matrix LSTM) layer.

    This class stacks multiple mLSTM cells to form a deep recurrent layer.
    It supports residual connections, layer normalization, and dropout.

    Parameters
    ----------
    input_size : int
        The number of features in the input.
    hidden_size : int
        The number of features in the hidden state.
    num_layers : int
        The number of mLSTM layers to stack.
    dropout : float, optional
        Dropout probability applied to the inputs and intermediate layers,
        by default 0.2.
    layer_norm : bool, optional
        Whether to use layer normalization in each mLSTM cell, by default True.
    residual_conn : bool, optional
        Whether to enable residual connections between layers, by default True.

    Attributes
    ----------
    cells : nn.ModuleList
        A list containing all mLSTM cells in the layer.
    dropout : nn.Dropout
        Dropout layer applied between layers.

    """

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        dropout=0.2,
        layer_norm=True,
        residual_conn=True,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layer_norm = layer_norm
        self.residual_conn = residual_conn
        self.dropout = nn.Dropout(dropout)

        self.cells = nn.ModuleList(
            [
                mLSTMCell(
                    input_size if i == 0 else hidden_size,
                    hidden_size,
                    dropout,
                    layer_norm,
                )
                for i in range(num_layers)
            ]
        )

    def forward(self, x, h=None, c=None, n=None):
        """Forward pass through the mLSTM layer.

        Parameters
        ----------
        x : torch.Tensor
            The number of features in the input.
        h : torch.Tensor, optional
            Initial hidden states for all layers
            If None, initialized to zeros, by default None.
        c : torch.Tensor, optional
            Initial cell states for all layers
            If None, initialized to zeros, by default None.
        n : torch.Tensor, optional
            Initial normalized states for all layers
            If None, initialized to zeros, by default None.

        Returns
        -------
        tuple
            output : torch.Tensor
                Final output tensor from the last layer
            (h, c, n) : tuple of torch.Tensor
                Final hidden, cell, and normalized states for all layers:
                - h : torch.Tensor
                - c : torch.Tensor
                - n : torch.Tensor
        """

        x = x.transpose(0, 1).contiguous()
        batch_size, seq_len, _ = x.size()

        if h is None or c is None or n is None:
            h, c, n = self.init_hidden(batch_size, device=x.device, dtype=x.dtype)
        else:
            h = h.to(device=x.device, dtype=x.dtype)
            c = c.to(device=x.device, dtype=x.dtype)
            n = n.to(device=x.device, dtype=x.dtype)

        if seq_len == 0:
            return x.new_empty((0, batch_size, self.hidden_size)), (h, c, n)

        layer_input = x
        inv_sqrt_h = 1.0 / math.sqrt(self.hidden_size)
        next_hidden_states = []
        next_cell_states = []
        next_norm_states = []

        for i, cell in enumerate(self.cells):
            x_d = cell.dropout(layer_input)
            k = cell.Wk(x_d) * inv_sqrt_h
            v = cell.Wv(x_d)
            i_gate = cell.Wi(x_d)
            f_gate = cell.Wf(x_d)
            o_gate = cell.Wo(x_d)

            if cell.layer_norm:
                k = cell.ln_k(k)
                v = cell.ln_v(v)
                i_gate = cell.ln_i(i_gate)
                f_gate = cell.ln_f(f_gate)
                o_gate = cell.ln_o(o_gate)

            i_act = torch.sigmoid(i_gate)
            f_act = torch.sigmoid(f_gate)
            o_act = torch.sigmoid(o_gate)

            # Eliminate O(B*H^2) outer product: sum_d (k_d * v_j) == (sum_d k_d) * v_j
            acc_dtype = torch.promote_types(k.dtype, torch.float32)
            k_sum = k.sum(dim=-1, keepdim=True, dtype=acc_dtype)
            u = ((k_sum * v.to(acc_dtype)) * i_act.to(acc_dtype)).to(
                torch.promote_types(v.dtype, c[i].dtype)
            )
            w = i_act * k

            cs, ns = _parallel_chunk_scan(f_act, u, w, c[i], n[i])
            normalized_n = _normalize_norm_state(ns, eps=1e-8)
            out = o_act * torch.tanh(cs * normalized_n)

            if self.residual_conn and i > 0:
                out = out + layer_input

            layer_input = out
            next_hidden_states.append(out[:, -1])
            next_cell_states.append(cs[:, -1])
            next_norm_states.append(ns[:, -1])

        h = torch.stack(next_hidden_states)
        c = torch.stack(next_cell_states)
        n = torch.stack(next_norm_states)

        output = layer_input.transpose(0, 1).contiguous()

        return output, (h, c, n)

    def init_hidden(self, batch_size, device=None, dtype=None):
        """
        Initialize hidden, cell, and normalization states for all layers.
        """
        ref = self.cells[0].Wk.weight
        if device is None:
            device = ref.device
        if dtype is None:
            dtype = ref.dtype
        hidden_states, cell_states, norm_states = zip(
            *[
                self.cells[i].init_hidden(batch_size, device=device, dtype=dtype)
                for i in range(self.num_layers)
            ]
        )

        return (
            torch.stack(hidden_states),
            torch.stack(cell_states),
            torch.stack(norm_states),
        )
