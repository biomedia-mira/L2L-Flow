import torch
import torch.nn as nn
from models.unet import ResBlock
import torch.nn.functional as F
from models.model_utils import zero_module


class ImageEncoder(nn.Module):

    def __init__(self, in_channels=1,  model_channels=2, channel_mult=[1,2,4], num_res_blocks=1, dropout=0.1, base_net=None, down_scales=[None,None]):
        super().__init__()
        self.model_channels = model_channels
        self.in_channels = 1
        ch = int(channel_mult[0] * model_channels)
        emb_channels = model_channels * 4

        ch = input_ch = int(channel_mult[0] * model_channels)
        self.stem = nn.Conv3d(self.in_channels, ch, 3, padding=1)
        self.encoder_blocks = nn.ModuleList([])
        encoder_ch = [ch]
        res = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):

                layers = []
                out_ch = int(mult * model_channels)
                layers.append(ResBlock(ch, out_ch, emb_channels, dropout))
                ch = out_ch

                self.encoder_blocks.append(nn.Sequential(*layers))
                encoder_ch.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                self.encoder_blocks.append(
                    ResBlock(ch, out_ch, emb_channels, dropout, down=True, down_scale=down_scales[level])
                )
                ch = out_ch
                encoder_ch.append(ch)
                res *= 2  # downsampling factor


            self.middle_block = ResBlock(ch, emb_channels=emb_channels, dropout=dropout)



        last_ch = model_channels * channel_mult[-1]
        self.head = nn.Sequential(
            nn.InstanceNorm3d(last_ch),
            nn.ReLU(),
            zero_module(nn.Conv3d(last_ch, 1, 3, padding=1)),
        )
        self.base_net = base_net

    
    def forward(self, data):
        x = data["batch"]["x"]
        hs = []
        h = self.stem(x)
        res = h.shape[-1]
        for i, block in enumerate(self.encoder_blocks):
            # checks if the next block downsamples the input
            if isinstance(block, ResBlock) and block.updown:
                res //= 2
            h = block((h))

            if i % 2 == 0 and (i < len(self.encoder_blocks) - 1):
                hs.append(h)

        h = self.middle_block((h))

        out = dict()
        out["pred"] = self.head(h)
        out["feat"] = hs

        return out
    

if __name__ == "__main__":
    model = ImageEncoder(model_channels=16).to(0)
    x = torch.randn(1,1,192,192,192).to(0)
    out = model({"batch": {"x": x}})
    print(out["pred"].shape)



