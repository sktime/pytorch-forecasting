from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_MAX_FLAT_TABLE_NUMEL = 262_144


class embedding_cat_variables(nn.Module):
    # at the moment cat_past and cat_fut together
    def __init__(self, seq_len: int, lag: int, d_model: int, emb_dims: list, device):
        """Class for embedding categorical variables, adding 3 positional variables during forward

        Parameters
        ----------
        seq_len: int
            length of the sequence (sum of past and future steps)
        lag: int
            number of future step to be predicted
        d_model: int
            dimension of all variables after they are embedded
        emb_dims: list
            size of the dictionary for embedding. One dimension for each categorical variable
        device : torch.device
        """  # noqa: E501
        super().__init__()
        self.seq_len = seq_len
        self.lag = lag
        self.device = device
        self.cat_embeds = emb_dims + [seq_len, lag + 1, 2]  #
        self.cat_n_embd = nn.ModuleList(
            [nn.Embedding(emb_dim, d_model) for emb_dim in self.cat_embeds]
        )

        offsets = []
        acc = 0
        for emb_dim in self.cat_embeds:
            offsets.append(acc)
            acc += emb_dim
        self._total_rows = acc
        self._offsets_list = offsets
        self._device_cache: dict[str, tuple[torch.device, torch.Tensor]] = {}

    def _get_cached_tensor(
        self, name: str, target_device: torch.device
    ) -> torch.Tensor:
        cached = self._device_cache.get(name)
        if cached is not None and cached[0] == target_device:
            return cached[1]
        with torch.inference_mode(False), torch.no_grad():
            if name == "_offsets":
                tensor = torch.tensor(
                    self._offsets_list, dtype=torch.long, device=target_device
                )
            else:
                seq_len = self.seq_len
                lag = self.lag
                offsets = self._offsets_list
                pos_seq = torch.arange(
                    0, seq_len, dtype=torch.long, device=target_device
                )
                pos_fut = torch.cat(
                    (
                        torch.zeros(
                            seq_len - lag, dtype=torch.long, device=target_device
                        ),
                        torch.arange(
                            1, lag + 1, dtype=torch.long, device=target_device
                        ),
                    )
                )
                is_fut = torch.cat(
                    (
                        torch.zeros(
                            seq_len - lag, dtype=torch.long, device=target_device
                        ),
                        torch.ones(lag, dtype=torch.long, device=target_device),
                    )
                )
                if name == "_pos_seq":
                    tensor = pos_seq
                elif name == "_pos_fut":
                    tensor = pos_fut
                elif name == "_is_fut":
                    tensor = is_fut
                else:
                    tensor = torch.stack(
                        (
                            pos_seq + offsets[-3],
                            pos_fut + offsets[-2],
                            is_fut + offsets[-1],
                        ),
                        dim=-1,
                    )
        self._device_cache[name] = (target_device, tensor)
        return tensor

    def _prepare_user_indices(
        self, x: torch.Tensor, target_device: torch.device
    ) -> torch.Tensor:
        num_vars = x.size(2)
        total_layers = len(self.cat_n_embd)
        if num_vars > total_layers:
            raise ValueError(
                f"Expected at most {total_layers} variables, got {num_vars}."
            )
        x_long = x.to(device=target_device, dtype=torch.long)
        if num_vars == 0:
            return x_long
        offsets = self._get_cached_tensor("_offsets", target_device)[:num_vars]
        limits = x_long.new_tensor(self.cat_embeds[:num_vars], device=target_device)
        invalid = (x_long < 0) | (x_long >= limits)
        if bool(invalid.any()):
            raise IndexError("Categorical index out of range for embedding table.")
        return x_long + offsets

    def forward(self, x: torch.Tensor | int, device: torch.device) -> torch.Tensor:
        """All components of x are concatenated with 3 new variables for data augmentation, in the order:

        - pos_seq: assign at each step its time-position
        - pos_fut: assign at each step its future position. 0 if it is a past step
        - is_fut: explicit for each step if it is a future(1) or past one(0)

        Parameters
        ----------
            x: torch.Tensor
                `[bs, seq_len, num_vars]`

        Returns
        ------
            torch.Tensor:
                `[bs, seq_len, num_vars+3, n_embd]`
        """  # noqa: E501
        target_device = (
            device if device is not None else self.cat_n_embd[0].weight.device
        )
        pos_indices = self._get_cached_tensor("_pos_indices", target_device)

        if isinstance(x, int):
            if len(self.cat_n_embd) != 3:
                raise ValueError(
                    "Integer batch size is only supported when emb_dims is empty "
                    f"(expected 3 positional embeddings, got {len(self.cat_n_embd)})."
                )
            B = x
            indices = pos_indices.unsqueeze(0).expand(B, -1, -1)
        else:
            B, _, num_vars = x.shape
            total_vars = num_vars + 3
            indices = torch.empty(
                (B, self.seq_len, total_vars), dtype=torch.long, device=target_device
            )
            if num_vars > 0:
                indices[:, :, :num_vars] = self._prepare_user_indices(x, target_device)
            indices[:, :, num_vars:] = pos_indices

        return self._lookup_embeddings(indices, target_device, has_trailing_pos=True)

    def _lookup_embeddings(
        self,
        indices: torch.Tensor,
        target_device: torch.device,
        *,
        has_trailing_pos: bool = False,
    ) -> torch.Tensor:
        layers = self.cat_n_embd
        d_model = layers[0].embedding_dim
        dtype = layers[0].weight.dtype
        num_vars = indices.size(2)

        if self._total_rows * d_model <= _MAX_FLAT_TABLE_NUMEL:
            weight = torch.cat([layer.weight for layer in layers], dim=0)
            return F.embedding(indices, weight)

        out = torch.empty(
            (indices.size(0), indices.size(1), num_vars, d_model),
            dtype=dtype,
            device=target_device,
        )
        offsets = self._get_cached_tensor("_offsets", target_device)
        if num_vars == len(layers):
            for idx in range(num_vars):
                out[:, :, idx] = layers[idx](indices[:, :, idx] - offsets[idx])
        elif has_trailing_pos:
            num_user = num_vars - 3
            for idx in range(num_user):
                out[:, :, idx] = layers[idx](indices[:, :, idx] - offsets[idx])
            for j in range(3):
                out_idx = num_user + j
                layer_idx = -3 + j
                out[:, :, out_idx] = layers[layer_idx](
                    indices[:, :, out_idx] - offsets[layer_idx]
                )
        else:
            for idx in range(num_vars):
                out[:, :, idx] = layers[idx](indices[:, :, idx] - offsets[idx])
        return out

    def get_pos_seq(self, bs):
        return (
            self._get_cached_tensor("_pos_seq", self.cat_n_embd[0].weight.device)
            .unsqueeze(0)
            .unsqueeze(2)
            .expand(bs, -1, -1)
        )

    def get_pos_fut(self, bs):
        return (
            self._get_cached_tensor("_pos_fut", self.cat_n_embd[0].weight.device)
            .unsqueeze(0)
            .unsqueeze(2)
            .expand(bs, -1, -1)
        )

    def get_is_fut(self, bs):
        return (
            self._get_cached_tensor("_is_fut", self.cat_n_embd[0].weight.device)
            .unsqueeze(0)
            .unsqueeze(2)
            .expand(bs, -1, -1)
        )

    def get_cat_n_embd(self, cat_vars):
        shifted = self._prepare_user_indices(cat_vars, cat_vars.device)
        return self._lookup_embeddings(shifted, cat_vars.device)
