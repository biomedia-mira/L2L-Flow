import torch
import torch.nn as nn
import torch.nn.functional as F

from models.network_blocks import *
from models.model_utils import ModuleIntDict, timestep_embedding
from models.custom_types import OutputDictType
from typing import List


class UNetEncoder(nn.Module):
    def __init__(
        self,
        total_levels: int,
        input_channels: int = 3,
        n0: int = 32,
        dim: int = 2,
        channel_mult: List[int] = [1,2,4,6],
        permanent_dropout: float = None,
    ):
        super(UNetEncoder, self).__init__()



        def conv_sequence(
            in_channels: int,
            out_channels: int,
            depth: int,
            dim: int,
            kernel_size: int = 3,
        ):
            return ConvSequence(
                in_channels=in_channels,
                out_channels=out_channels,
                depth=depth,
                kernel_size=kernel_size,
                dim=dim,
                emb_channels=n0 *4
            )


        self.total_levels = total_levels


        self.num_channels = {
            k: n0 * v for k, v in enumerate(channel_mult[:3] + [channel_mult[3]] * (total_levels - 3))
        }

        # Create downsampling layer
        if dim == 2:
            downsample = nn.AvgPool2d
        else:
            downsample = nn.AvgPool3d

        self.downsample = downsample(
            kernel_size=2, stride=2, padding=0, ceil_mode=True
        )

        # Create layers of main downstream path
        self.down_blocks = ModuleIntDict(
            {
                0: conv_sequence(
                    in_channels=input_channels,
                    out_channels=self.num_channels[0],
                    depth=3,
                    dim=dim
                )
            }
        )
        for k in range(1, total_levels):
            self.down_blocks[k] = conv_sequence(
                in_channels=self.num_channels[k - 1],
                out_channels=self.num_channels[k],
                depth=3,
                dim=dim
            )

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor = None,
        context_emb: torch.Tensor = None
    ) -> OutputDictType:
        # Going all the way down on the encoding path
        down_activations = {0: self.down_blocks[0](x)}
        if context_emb is not None:
            down_activations[0] =  down_activations[0] + context_emb

        for k in range(1, self.total_levels):
            down_sampled = self.downsample(down_activations[k - 1])
            down_activations[k] = self.down_blocks[k](down_sampled, emb)

        return down_activations


class UNetDecoder(nn.Module):
    def __init__(
        self,
        total_levels: int,
        n0: int = 32,
        dim: int = 2,
        channel_mult: List[int] = [1,2,4,6],
        permanent_dropout: float = None,
    ):
        super(UNetDecoder, self).__init__()


        def conv_sequence(
            in_channels: int,
            out_channels: int,
            depth: int,
            dim: int,
            kernel_size: int = 3,
            emb_channels: int = n0 * 4
        ):
            return ConvSequence(
                in_channels=in_channels,
                out_channels=out_channels,
                depth=depth,
                kernel_size=kernel_size,
                dim=dim,
                emb_channels=emb_channels
            )



        self.total_levels = total_levels
        if dim == 2:
            self.upsample = "bilinear"
        else:
            self.upsample = "trilinear"

        self.num_channels = {
            k: n0 * v for k, v in enumerate(channel_mult[:3] + [channel_mult[3]] * (total_levels - 3))
        }
        # Create layers of main upstream path
        self.up_blocks = ModuleIntDict()

        for k in reversed(range(self.total_levels -1)):
            self.up_blocks[k] = conv_sequence(
                in_channels=self.num_channels[k + 1] + self.num_channels[k],
                out_channels=self.num_channels[k],
                depth=3,
                dim=dim
            )

    def forward(
        self,
        features: OutputDictType,
        emb: torch.Tensor = None
    ) -> torch.Tensor:
        
        intermediate = features[self.total_levels - 1]
        for k in reversed(range(self.total_levels - 1)):
            intermediate = F.interpolate(
                intermediate,
                mode=self.upsample,
                scale_factor=2,
                align_corners=True,
            )
            intermediate = torch.cat([features[k], intermediate], axis=1)
            intermediate = self.up_blocks[k](intermediate, emb)

        return intermediate


class SegmentationHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_classes: int, dim: int = 2):
        super().__init__()

        self.fcomb = ConvSequence(
            in_channels=in_channels,
            out_channels=out_channels,
            depth=3,
            kernel_size=1,
            dim=dim,
            emb_channels=None
        )

        if dim == 2:
            conv_fn = nn.Conv2d
        else:
            conv_fn = nn.Conv3d

        self.final_prediction_layer = conv_fn(
            in_channels=out_channels,
            out_channels=num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        fcomb = self.fcomb(x)
        return self.final_prediction_layer(fcomb)


class UNetBase(nn.Module):
    def __init__(
        self,
        total_levels: int,
        input_channels: int = 3,
        n0: int = 32,
        dim: int = 2,
        channel_mult: List[int] = [1,2,4,6],
        permanent_dropout: float = None,
    ):
        super().__init__()

        self.total_levels = total_levels


        self.encoder = UNetEncoder(
            total_levels=total_levels,
            input_channels=input_channels,
            n0=n0,
            dim=dim,
            channel_mult=channel_mult,
            permanent_dropout=permanent_dropout,
        )
        self.decoder = UNetDecoder(
            total_levels=total_levels,
            n0=n0,
            dim=dim,
            channel_mult=channel_mult,
            permanent_dropout=permanent_dropout,
        )


    def forward(self, x, emb=None, context_emb=None):
        enc_features = self.encoder(x, emb, context_emb)
        return self.decoder(enc_features, emb)


class UNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        total_levels: int = 7,
        input_channels: int = 1,
        n0: int = 32,
        dim:int = 2,
        channel_mult: List[int] = [1,2,4,6],
        drop_last: bool = False,
        multi_label: bool = False,
        permanent_dropout: float = None,
        flow: bool= False
    ):
        super().__init__()

        self.unet_base = UNetBase(
            total_levels=total_levels,
            input_channels=input_channels,
            n0=n0,
            dim=dim,
            channel_mult=channel_mult,
            permanent_dropout=permanent_dropout,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=n0, out_channels=n0, num_classes=num_classes, dim=dim,
        )

        emb_channels = n0 * 4
        self.time_embed = nn.Sequential(
            nn.Linear(n0, emb_channels),
            nn.ReLU(inplace=True),
            nn.Linear(emb_channels, emb_channels),
        )

        self.label_embed = nn.Sequential(
            nn.Conv3d(1, n0, 1),  # NOTE: change me, hard coded input channels
            nn.InstanceNorm3d(n0),
            nn.ReLU(inplace=True),
            nn.Conv3d(n0, n0, 1),
        )

        self.n0 = n0
        self.drop_last = drop_last
        self.multi_label = multi_label
        self.num_classes = num_classes
        self.flow = flow

    def forward(self, data: dict):
        out = dict()
        train = self.training
        x = data["batch"]["x"]
        emb = None
        if "t" in data:
            t = data["t"]
            emb = self.time_embed(timestep_embedding(t, self.n0))


        context = None


        if "context" in data:
            context = data["context"]

        if context is not None:
            drop = None
            if train:
                drop = torch.rand(context.shape[0], 1, 1, 1, 1, device=context.device) > 0.1
            context_emb = self.label_embed(context if drop is None else context * drop)  # v
        else:
            context_emb = None
        

        unet_base = self.unet_base(x, emb, context_emb)

        if self.drop_last:
            

            out["features"] = unet_base
            return out
        else:
            out["pred"] = self.segmentation_head(unet_base)
            return out


if __name__ == "__main__":
    m = UNet(2,7,1,dim=3).to(0)
    x = torch.rand(2,1,128,128,128).to(0)
    print(m(x).shape)
