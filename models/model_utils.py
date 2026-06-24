import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Iterable, Tuple, Optional, Mapping

def key_to_string(func):
    def inner(cls, *args):
        return func(cls, str(args[0]), *args[1:])

    return inner


def iterator_key_to_int(func):
    def _key_to_int(iter):
        for el in iter:
            if len(el) == 1:
                out = int(el[0])
            else:
                out = (int(el[0]),) + el[1:]
            yield out

    def inner(cls):
        return _key_to_int(func(cls))

    return inner


class ModuleIntDict(nn.ModuleDict):
    def __init__(self, modules: Optional[Mapping[int, nn.Module]] = None) -> None:
        super().__init__(modules)  # type: ignore[arg-type]

    @key_to_string
    def __getitem__(self, key: int) -> nn.Module:
        return super().__getitem__(key)

    @key_to_string
    def __setitem__(self, key: int, module: nn.Module) -> None:
        return super().__setitem__(key, module)  # type: ignore[index]

    @key_to_string
    def __delitem__(self, key: int) -> None:
        return super().__delitem__(key)  # type: ignore[arg-type]

    @iterator_key_to_int
    def keys(self) -> Iterable[int]:
        return super().keys()

    @iterator_key_to_int
    def items(self) -> Iterable[Tuple[int, nn.Module]]:
        return super().items()

def convert_to_onehot(
    labels: torch.Tensor, num_classes: int, channel_dim: int = 1
) -> torch.Tensor:
    out = F.one_hot(labels.long(), num_classes)
    out = out.unsqueeze(channel_dim).transpose(channel_dim, out.dim())
    return out.squeeze(-1)


def zero_module(module: nn.Module):
    for p in module.parameters():
        p.detach().zero_()
    return module


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(device=t.device)
    t = t * 1000  # [0, 1] -> [0, 1000]
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding  # (b, dim)