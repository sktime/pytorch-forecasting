"""Core FreTS frequency-domain MLP layer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_autocast_active() -> bool:
    try:
        return torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")
    except TypeError:
        return torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()


class FreTSCore(nn.Module):
    """Core FreTS algorithm.

    Frequency-domain MLP for time series forecasting.
    Applies FFT along time and optionally channel dimensions,
    learns patterns via diagonal complex MLPs, then decodes
    with a fully-connected layer.

    Parameters
    ----------
    context_length : int
        Length of the encoder input sequence.
    prediction_length : int
        Number of future steps to predict.
    n_channels : int
        Number of input channels (continuous features).
    embed_size : int, default=128
        Dimension of the token embedding.
    hidden_size : int, default=256
        Hidden size of the FC output head.
    channel_independence : bool, default=True
        If False, apply cross-channel frequency mixing before
        temporal frequency mixing.
    sparsity_threshold : float, default=0.01
        Soft-shrinkage threshold applied to frequency coefficients
        to promote sparsity.
    scale : float, default=0.02
        Initialisation scale for complex MLP weight parameters.
    """

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        n_channels: int,
        embed_size: int = 128,
        hidden_size: int = 256,
        channel_independence: bool = True,
        sparsity_threshold: float = 0.01,
        scale: float = 0.02,
    ):
        super().__init__()

        self.context_length = context_length
        self.prediction_length = prediction_length
        self.n_channels = n_channels
        self.embed_size = embed_size
        self.channel_independence = channel_independence
        self.sparsity_threshold = sparsity_threshold

        self.embeddings = nn.Parameter(torch.randn(1, embed_size))

        self.r1 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.i1 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.rb1 = nn.Parameter(scale * torch.randn(embed_size))
        self.ib1 = nn.Parameter(scale * torch.randn(embed_size))

        self.r2 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.i2 = nn.Parameter(scale * torch.randn(embed_size, embed_size))
        self.rb2 = nn.Parameter(scale * torch.randn(embed_size))
        self.ib2 = nn.Parameter(scale * torch.randn(embed_size))

        self.fc = nn.Sequential(
            nn.Linear(context_length * embed_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, prediction_length),
        )

    def _token_emb(self, x: torch.Tensor) -> torch.Tensor:
        """Expand each scalar time step into embed_size dimensions.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, T, N)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, T, embed_size)``.
        """
        x = x.permute(0, 2, 1).unsqueeze(3)
        return x * self.embeddings

    def _fre_mlp_real_imag(
        self,
        ur: torch.Tensor,
        ui: torch.Tensor,
        er: torch.Tensor,
        ei: torch.Tensor,
        rb: torch.Tensor,
        ib: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the diagonal complex MLP directly to real/imaginary parts.

        Because ``softshrink(relu(z), lambd) == relu(z - lambd)`` for any
        ``lambd > 0`` (and ``relu(z)`` otherwise), folding ``-lambd`` into the
        bias removes an entire elementwise pass over the 4D spectrum tensors.
        """
        lambd = self.sparsity_threshold
        rb_eff = rb - lambd if lambd > 0 else rb
        ib_eff = ib - lambd if lambd > 0 else ib

        if not torch.is_grad_enabled():
            o_re = torch.addcmul(rb_eff, ur, er)
            o_re.addcmul_(ui, -ei).clamp_min_(0.0)
            o_im = torch.addcmul(ib_eff, ui, er)
            o_im.addcmul_(ur, ei).clamp_min_(0.0)
            return o_re, o_im

        o_re = F.relu(torch.addcmul(rb_eff, ur, er) - ui * ei)
        o_im = F.relu(torch.addcmul(ib_eff, ui, er) + ur * ei)
        return o_re, o_im

    def _fre_mlp(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        i: torch.Tensor,
        rb: torch.Tensor,
        ib: torch.Tensor,
    ) -> torch.Tensor:
        """Diagonal complex-valued MLP in the frequency domain.

        The ``"bijd,dd->bijd"`` contraction repeats ``d`` on both operands and on
        the output, so it is an element-wise multiplication by ``diag(r)`` rather
        than a dense matrix product: only the diagonal of ``r`` and ``i`` takes
        part in the computation. This mirrors the reference FreTS implementation
        (https://github.com/aikunyi/FreTS) and is kept as-is so that results stay
        comparable with the paper.

        Parameters
        ----------
        x : torch.Tensor
            Complex tensor of shape ``(B, nd, dim//2+1, embed_size)``.
        r : torch.Tensor
            Real weight matrix of shape ``(embed_size, embed_size)``. Only its
            diagonal is used, see the note above.
        i : torch.Tensor
            Imaginary weight matrix of shape ``(embed_size, embed_size)``. Only
            its diagonal is used, see the note above.
        rb : torch.Tensor
            Real bias of shape ``(embed_size,)``.
        ib : torch.Tensor
            Imaginary bias of shape ``(embed_size,)``.

        Returns
        -------
        torch.Tensor
            Complex tensor of the same shape as ``x``.
        """
        r_d = r.diagonal()
        i_d = i.diagonal()
        lambd = self.sparsity_threshold
        rb_eff = rb - lambd if lambd > 0 else rb
        ib_eff = ib - lambd if lambd > 0 else ib

        if not torch.is_grad_enabled():
            xr, xi = torch.view_as_real(x).unbind(dim=-1)
            o_re = torch.addcmul(rb_eff, xr, r_d)
            o_re.addcmul_(xi, -i_d).clamp_min_(0.0)
            o_im = torch.addcmul(ib_eff, xi, r_d)
            o_im.addcmul_(xr, i_d).clamp_min_(0.0)
            return torch.complex(o_re, o_im)

        xr = x.real
        xi = x.imag
        o_re = F.relu(torch.addcmul(rb_eff, xr, r_d) - xi * i_d)
        o_im = F.relu(torch.addcmul(ib_eff, xi, r_d) + xr * i_d)
        return torch.complex(o_re, o_im)

    def _mlp_temporal_real_imag_from_rank1(
        self, u: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run temporal frequency MLP on rank-1 token embeddings ``u * embeddings``.

        Exploits linearity of ``rfft`` along time:
        ``rfft(u * e) == rfft(u) * e``, running a 3D FFT on ``(B, N, T)``
        instead of a 4D FFT on ``(B, N, T, embed_size)``.
        """
        fft_dtype = torch.promote_types(u.dtype, self.embeddings.dtype)
        if u.dtype != fft_dtype:
            u = u.to(fft_dtype)
        u_f = torch.fft.rfft(u, dim=2, norm="ortho")
        ur = u_f.real.unsqueeze(-1)
        ui = u_f.imag.unsqueeze(-1)
        e = self.embeddings
        er = e * self.r2.diagonal()
        ei = e * self.i2.diagonal()
        return self._fre_mlp_real_imag(ur, ui, er, ei, self.rb2, self.ib2)

    def _mlp_temporal(self, x: torch.Tensor) -> torch.Tensor:
        """Frequency temporal learner: FFT along the time dimension.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, N, T, embed_size)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, T, embed_size)``.
        """
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self._fre_mlp(x, self.r2, self.i2, self.rb2, self.ib2)
        return torch.fft.irfft(y, n=self.context_length, dim=2, norm="ortho")

    def _mlp_channel(self, x: torch.Tensor) -> torch.Tensor:
        """Frequency channel learner: FFT along the channel dimension.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, N, T, embed_size)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, T, embed_size)``.
        """
        x = x.permute(0, 2, 1, 3)
        x = torch.fft.rfft(x, dim=2, norm="ortho")
        y = self._fre_mlp(x, self.r1, self.i1, self.rb1, self.ib1)
        x = torch.fft.irfft(y, n=self.n_channels, dim=2, norm="ortho")
        return x.permute(0, 2, 1, 3)

    def _mlp_channel_from_rank1(self, u: torch.Tensor) -> torch.Tensor:
        """Run channel frequency MLP directly on unexpanded ``(B, N, T)`` series."""
        fft_dtype = torch.promote_types(u.dtype, self.embeddings.dtype)
        if u.dtype != fft_dtype:
            u = u.to(fft_dtype)
        u_t = u.transpose(1, 2)  # (B, T, N)
        u_f = torch.fft.rfft(u_t, dim=2, norm="ortho")
        ur = u_f.real.unsqueeze(-1)
        ui = u_f.imag.unsqueeze(-1)
        e = self.embeddings
        er = e * self.r1.diagonal()
        ei = e * self.i1.diagonal()
        o_re, o_im = self._fre_mlp_real_imag(ur, ui, er, ei, self.rb1, self.ib1)
        y = torch.complex(o_re, o_im)
        x = torch.fft.irfft(y, n=u.size(1), dim=2, norm="ortho")
        return x.permute(0, 2, 1, 3)

    def _project_temporal_freq_to_fc(
        self, o_re: torch.Tensor, o_im: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        """Fuse temporal ``irfft`` + rank-1 bias addition + ``fc[0]`` via Parseval.

        For small ``B * N < H``, transforming ``H * D`` weight rows costs more
        than transforming ``B * N * D`` output rows, so dispatch directly to
        the time-domain ``irfft`` + ``fc`` head in that regime.
        """
        B, N, _, D = o_re.shape
        T = self.context_length
        fc0 = self.fc[0]
        H = fc0.out_features

        if B * N < H:
            y = torch.fft.irfft(torch.complex(o_re, o_im), n=T, dim=2, norm="ortho")
            out = y + u.unsqueeze(-1) * self.embeddings.to(y.dtype)
            return self.fc(out.reshape(B * N, T * D)).view(B, N, -1).permute(0, 2, 1)

        no_grad = not torch.is_grad_enabled()
        autocast_active = _is_autocast_active()

        w1_td = fc0.weight.view(H, T, D)
        w1_f = torch.fft.rfft(w1_td, dim=1, norm="ortho")
        if T % 2 == 0:
            w1_f[:, 1:-1, :] *= 2.0
        else:
            w1_f[:, 1:, :] *= 2.0

        o_re_2d = o_re.reshape(B * N, -1)
        o_im_2d = o_im.reshape(B * N, -1)
        w_re_t = w1_f.real.reshape(H, -1).t()
        w_im_t = w1_f.imag.reshape(H, -1).t()
        if not autocast_active and w_re_t.dtype != o_re.dtype:
            w_re_t = w_re_t.to(o_re.dtype)
            w_im_t = w_im_t.to(o_im.dtype)

        # Project rank-1 bias u * e directly: sum_d e[d] * W1[h, t, d]
        e = self.embeddings.to(w1_td.dtype)
        w1_bd = (e @ w1_td.reshape(H * T, D).t()).view(H, T).t()
        u_2d = u.reshape(B * N, T)
        if not autocast_active and u_2d.dtype != w1_bd.dtype:
            u_2d = u_2d.to(w1_bd.dtype)

        if no_grad and not autocast_active:
            h = torch.mm(o_re_2d, w_re_t)
            h.addmm_(o_im_2d, w_im_t)
            h.addmm_(u_2d, w1_bd)
            h.add_(fc0.bias)
        else:
            h = torch.mm(o_re_2d, w_re_t)
            h = torch.addmm(h, o_im_2d, w_im_t)
            h = torch.addmm(h, u_2d, w1_bd)
            h = h + fc0.bias

        out = self.fc[2](self.fc[1](h))
        return out.view(B, N, -1).permute(0, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the FreTS core.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, T, N)``.

        Returns
        -------
        torch.Tensor
            Forecast of shape ``(B, prediction_length, N)``.
        """
        u = x.transpose(1, 2)  # (B, N, T)

        if not self.channel_independence:
            x_ch = self._mlp_channel_from_rank1(u)
            x_f = torch.fft.rfft(x_ch, dim=2, norm="ortho")
            o_re, o_im = self._fre_mlp_real_imag(
                x_f.real,
                x_f.imag,
                self.r2.diagonal(),
                self.i2.diagonal(),
                self.rb2,
                self.ib2,
            )
        else:
            o_re, o_im = self._mlp_temporal_real_imag_from_rank1(u)

        return self._project_temporal_freq_to_fc(o_re, o_im, u)
