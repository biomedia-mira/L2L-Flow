"""
Code adapted from https://github.com/m-qiang/CardiacFlow
"""


import torch.nn as nn
import torch


class ConvBlock(nn.Module):
    """
    3D convolutional block

    Args:
    - dim_in: dim of input channels
    - dim_out: dim of output channels
    - K: kernel size

    Input:
    - x: input features
    - t_emb: time embedding
    """
    def __init__(self, dim_in, dim_out, K=3, stride=1, drop_rate=0.0):
        super(ConvBlock, self).__init__()

        self.conv = nn.Conv3d(
            in_channels=dim_in, out_channels=dim_out,
            kernel_size=K, stride=stride, padding=K//2)
        self.norm = nn.InstanceNorm3d(dim_in, affine=False)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(drop_rate)
    
    def forward(self, x):
        # norm -> activation -> dropout -> conv -> norm
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.conv(x)
        return x
    


class Encoder(nn.Module):
    """
    3D convolutional encoder

    Args:
    - dim_in: dim of input channels
    - dim_hid: dim of hidden channels
    - K: kernel size

    Inputs:
    - x: input volume (B,C_in,L,W,H)

    Returns:
    - x: output volume (B,C_out,L_z,W_z,H_z)
    """
    def __init__(
        self,
        scale=4,
        dim_in=4,
        dim_hid=[16,8,4],
        K=3,
        drop_rate=0.0
    ):
        super(Encoder, self).__init__()
        self.scale = scale

        if scale == 4:
            strides = [1,1,2,2]
        elif scale == 2:
            strides = [1,1,2,1]

        self.conv1 = ConvBlock(dim_in=dim_in, dim_out=dim_hid[0], K=K, stride=strides[0], drop_rate=drop_rate)
        self.conv2 = ConvBlock(dim_in=dim_hid[0], dim_out=dim_hid[0], K=K, stride=strides[1], drop_rate=drop_rate)
        self.conv3 = ConvBlock(dim_in=dim_hid[0], dim_out=dim_hid[1], K=K, stride=strides[2], drop_rate=drop_rate)
        self.conv4 = ConvBlock(dim_in=dim_hid[1], dim_out=dim_hid[2], K=K, stride=strides[3], drop_rate=drop_rate)


    def forward(self, x):
        
        # encode
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        return x

    
        
class Decoder(nn.Module):
    """
    3D convolutional decoder

    Args:
    - dim_out: dim of output channels
    - dim_hid: dim of hidden channels
    - K: kernel size

    Inputs:
    - x: input volume (B,C_in,L_z,W_z,H_z)

    Returns:
    - x: output volume (B,C_out,L,W,H)
    """
    def __init__(
        self,
        scale=4,
        dim_out=4,
        dim_hid=[4,8,16],
        K=3,
        drop_rate=0.0
    ):
        super(Decoder, self).__init__()

        self.scale = scale

        if scale == 4:
            hid_dims_in = [0,1,2,2]
            hid_dims_out = [1,2,2]
        elif scale == 2:
            hid_dims_in = [0,1,1,2]
            hid_dims_out = [1,1,2]


        # convolutional decoder
        self.deconv4 = ConvBlock(dim_in=dim_hid[hid_dims_in[0]], dim_out=dim_hid[hid_dims_out[0]], K=K, stride=1, drop_rate=drop_rate)
        self.deconv3 = ConvBlock(dim_in=dim_hid[hid_dims_in[1]], dim_out=dim_hid[hid_dims_out[1]], K=K, stride=1, drop_rate=drop_rate)
        self.deconv2 = ConvBlock(dim_in=dim_hid[hid_dims_in[2]], dim_out=dim_hid[ hid_dims_out[2]], K=K, stride=1, drop_rate=drop_rate)
        self.deconv1 = ConvBlock(dim_in=dim_hid[hid_dims_in[3]], dim_out=dim_out, K=K, stride=1, drop_rate=drop_rate)

    
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        self.scale = scale

    def forward(self, x):

        if self.scale == 4:   
            x = self.deconv4(x)
            x = self.up(x)
            x = self.deconv3(x)
            x = self.up(x)
            x = self.deconv2(x)
            x = self.deconv1(x)

        elif self.scale == 2:
            x = self.deconv4(x)
            x = self.deconv3(x)
            x = self.up(x)
            x = self.deconv2(x)
            x = self.deconv1(x)

        

        return x

class AutoEncoder(nn.Module):

    def __init__(self, scale=4, class_dim=2, dim_hid=[16, 8, 2]):
        super().__init__()
        self.scale = scale
        self.encoder = Encoder(scale=scale, dim_in=class_dim, dim_hid=dim_hid)
        self.decoder = Decoder(scale=scale, dim_out=class_dim, dim_hid=dim_hid[::-1])

    def forward(self, data, enc=False):
        z = self.encoder(data["batch"]["x"])

        out = {}
        if enc:
            out["z"] = z
            return out


        dec = self.decoder(z)
        out["pred"] = dec
        if "y" in data["batch"]:
             y = torch.nn.functional.one_hot(data["batch"]["y"].long(), num_classes=4).permute(0,4,1,2,3).float()
             out["loss"]= torch.nn.MSELoss()(out["pred"], y)
        return out
    


if __name__ == "__main__":

    scale = 2
    class_dim = 4
    dim_hid = [16,8,4]
    model = AutoEncoder(scale=scale, class_dim=class_dim, dim_hid=dim_hid).to(0)
    x = torch.randn(1,class_dim,192,192,192).to(0)
    out = model({"batch": {"x":x}}, enc=False)
    print(out["pred"].shape)

        
