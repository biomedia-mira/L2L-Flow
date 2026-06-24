import torch
import torch.nn as nn
import torch.nn.functional as F    

def gauss_sampler(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return mu + sigma * torch.randn_like(sigma, dtype=torch.float32)


class TemperatureScaling(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, logits):
        return logits / self.temperature


class ConvUnit(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int = None, dim:int = 2, kernel_size: int = 3
    ) -> None:
        super().__init__()

        if dim == 2:
            conv_fn = nn.Conv2d
            norm = nn.InstanceNorm2d
        else:
            conv_fn = nn.Conv3d
            norm = nn.InstanceNorm3d
            #norm = nn.BatchNorm3d


        if not out_channels:
            out_channels = in_channels

        if kernel_size == 1:
            padding = 0
        elif kernel_size == 3:
            padding = 1
        elif kernel_size == 5:
            padding = 3
        else:
            raise ValueError(
                f"Only kernel sizes 1, 3, and 5 are supported. You tried to use {kernel_size}."
            )

        self._op = nn.Sequential(
            conv_fn(
                in_channels, out_channels, kernel_size=kernel_size, padding=padding
            ),
            norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        return self._op(x)     


class ConvSequence(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        dim: int = 2,
        kernel_size: int = 3,
        emb_channels: int = None
    ) -> None:
        super().__init__()
        first_conv = ConvUnit(in_channels, out_channels, dim=dim, kernel_size=kernel_size)
        convs = [first_conv] + [ConvUnit(out_channels, dim=dim) for _ in range(depth - 1)]
        self._op = nn.Sequential(*convs)
        if emb_channels is not None:
            self.emb_layers = nn.Sequential(
                    nn.ReLU(),
                    nn.Linear(emb_channels, 2 * in_channels),
                )

    def forward(self, x: torch.Tensor, emb: torch.Tensor = None):
        if emb is not None:
            emb_out = self.emb_layers(emb).type(x.dtype)
            while len(emb_out.shape) < len(x.shape):
                emb_out = emb_out[..., None]
            scale, shift = emb_out.chunk(2, dim=1)
            x = x * (1 + scale) + shift

        return self._op(x)
    

class ConvSequenceWithPermanentDropout(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        dim:int = 2,
        kernel_size: int = 3,
        dropout_prob: int = 0.5,
    ) -> None:
        super().__init__()
        ops = [
            ConvUnit(in_channels, out_channels, dim=dim, kernel_size=kernel_size),
            PermanentDropout(dropout_prob=dropout_prob),
        ]
        for _ in range(depth - 1):
            ops.append(ConvUnit(out_channels, dim=dim))
            ops.append(PermanentDropout(dropout_prob=dropout_prob))
        self._op = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor):
        return self._op(x)
    

class MuSigmaBlock(nn.Module):
    def __init__(self, in_channels: int, zdim: int, dim: int = 2) -> None:
        super().__init__()

        if dim == 2:
            conv_fn = nn.Conv2d
        else:
            conv_fn = nn.Conv3d
        self._conv_mu = conv_fn(in_channels, zdim, kernel_size=1)
        self._conv_sigma = nn.Sequential(
            conv_fn(in_channels, zdim, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor):
        return [self._conv_mu(x), self._conv_sigma(x)]


class PermanentDropout(nn.Module):
    def __init__(self, dropout_prob=0.5):
        super(PermanentDropout, self).__init__()
        self.dropout_prob = dropout_prob

    def forward(self, x):
        if self.dropout_prob == 0:
            return x
        else:
            # Apply dropout during both training and evaluation
            return F.dropout(x, p=self.dropout_prob, training=True)
