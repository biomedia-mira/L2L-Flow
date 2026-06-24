import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image, make_grid
from models.label_autoencoder import AutoEncoder

class L2LFlow(nn.Module):
    def __init__(self, num_classes, img_encoder, flow_ssn, label_autoencoder=None):
        super().__init__()
        self.num_classes = num_classes
        self.img_encoder = img_encoder
        self.flow_ssn = flow_ssn
        self.label_autoencoder = label_autoencoder
        self.flow_type = self.flow_ssn.flow_type

        if isinstance(self.label_autoencoder, AutoEncoder):
            self.label_encoder = self.label_autoencoder.encoder
            self.label_decoder = self.label_autoencoder.decoder

    def reset_autoencoder(self, autoencoder):
        print("Resetting decoder")
        self.label_encoder = autoencoder.encoder
        self.label_decoder = autoencoder.decoder

    def forward(self, data):
        x = data["batch"]["x"]

        out_encode = self.img_encoder({"batch": {"x": x}})
        x_low_res = out_encode["pred"]
        num_classes = self.num_classes

        flow_inputs = dict()
        if "y" in data["batch"]:
            y = data["batch"]["y"]

            self.label_encoder.eval()
            with torch.no_grad():
                latent_target = self.label_encoder(torch.nn.functional.one_hot(y.long(), num_classes=num_classes).permute(0,4,1,2,3).float())
 
            flow_inputs["batch"] = {"x": x_low_res, "y": latent_target}
            out_flow = self.flow_ssn(flow_inputs)
                
        else:
            flow_inputs["batch"] = {"x": x_low_res}
            flow_inputs["num_samples"] = data["num_samples"]
            out_flow = self.flow_ssn(flow_inputs)
            flow_probs = out_flow["samples"].flatten(0,1)
            out_flow["samples"] = self.label_decoder(flow_probs).unsqueeze(1)
            out_flow["pred"] = out_flow["samples"][-1]

        return out_flow
