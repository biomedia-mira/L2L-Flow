"""""
Code adapted from https://github.com/biomedia-mira/flow-ssn

"""


import torch
from typing import List, Tuple, Dict
import torch
import torch.nn as nn
import numpy as np
import math
import torch.distributions as td
import torch.nn.functional as F

from models.phiseg_unet import UNet

from torch.amp import autocast


class SSN(UNet):

    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        total_levels: int = 7,
        n0: int = 32,
        dim: int = 2,
        rank: int = 10,
        mc_samples = 10,
        epsilon = 1e-5,
        label_ssn = False):
        
        super().__init__(
            num_classes=num_classes,
            total_levels=total_levels,
            n0=n0,
            input_channels=input_channels,
            dim=dim,
            drop_last=True
        )

        self.rank = rank
        if dim == 3:
            if label_ssn:
                n0 = num_classes
            self.mean = nn.Conv3d(n0, num_classes, 1)
            self.log_cov_diag = self.zero_module(nn.Conv3d(n0, num_classes, 1))
            self.cov_factor = nn.Conv3d(n0, num_classes * rank, 1)
        else:
            self.mean = nn.Conv2d(n0, num_classes, 1)
            self.log_cov_diag = self.zero_module(nn.Conv2d(n0, num_classes, 1))
            self.cov_factor = nn.Conv2d(n0, num_classes * rank, 1)

        self.num_classes = num_classes
        self.mc_samples = mc_samples
        self.epsilon = epsilon
        self.label_ssn = label_ssn

    
    def zero_module(self, module):
        """
        Zero out the parameters of a module and return it.
        """
        for p in module.parameters():
            p.detach().zero_()
        return module
    

    def loss(self, logit_sample, target):
        
        if len(target.shape) == 5:
            b_d, b_w, b_h = target.shape[1], target.shape[2], target.shape[3]
            permute_dims = (0,1,3,4,5,2)
            sum_dims = (-3, -2, -1)
            size = b_d * b_w * b_h
        else:
            b_w, b_h = target.shape[1], target.shape[2]
            permute_dims = (0,1,3,4,2)
            sum_dims = (-2, -1)
            size = b_w * b_h

    
        logit_sample = logit_sample.permute(permute_dims)

        log_prob = td.OneHotCategorical(logits=logit_sample).log_prob(target)

        log_prob = log_prob.sum(dim=sum_dims)    # per pixel

        log_prob = torch.logsumexp(log_prob, dim=0) - math.log(self.mc_samples)

        loss = -torch.mean(log_prob) / (size)

        return loss


    def forward(self, data:Dict):

        out = dict()
 
        if "num_samples" in data:
            num_samples = data["num_samples"]
        else:
            num_samples = self.mc_samples
        
        if self.label_ssn:
            logits = data["template"]
        else:
            logits = super().forward(data)["features"]
            

        batch_size = logits.shape[0]
        event_shape = (self.num_classes,) + logits.shape[2:]

        mean = self.mean(logits)


        cov_diag = torch.nn.Softplus(np.log(2))(self.log_cov_diag(logits)) + self.epsilon

        mean = mean.reshape((batch_size, -1))
        cov_diag = cov_diag.reshape((batch_size, -1))

        cov_factor = self.cov_factor(logits)
        cov_factor = cov_factor.reshape((batch_size, self.rank, self.num_classes, -1))
        cov_factor = cov_factor.flatten(2, 3)
        cov_factor = cov_factor.transpose(1, 2)

        with autocast(device_type="cuda", enabled=False):
            try:
                base_distribution = td.LowRankMultivariateNormal(loc=mean.to(torch.float32), cov_factor=cov_factor.to(torch.float32), cov_diag=cov_diag.to(torch.float32))
            except:
                print("Matrix became non invertible so using gaussian dist")
                base_distribution = td.Normal(loc=mean, scale=cov_diag.sqrt())

        
        samples = base_distribution.rsample(torch.Size([num_samples]))


        samples = samples.reshape(num_samples, batch_size, self.num_classes, *event_shape[1:])#.bfloat16()

        mean = mean.reshape((batch_size,) + event_shape)

        out["pred"] = mean
        out["samples"] = samples
        out["diag"] = cov_diag
        out["factor"] = cov_factor

        if len(data["batch"]) == 2:

            y = data["batch"]["y"].long()

            target = torch.nn.functional.one_hot(y, num_classes=self.num_classes)

            loss = self.loss(samples, target)

            out["loss"] = loss


        out["base_logits"] = mean
        out["logits"] = samples
        out["samples"] = nn.Softmax(dim=2)(out["samples"])

        return out