"""""
Code adapted from https://github.com/biomedia-mira/flow-ssn

"""

from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.distributions as dist
from models.solvers import ode_solve

from torch.cuda.amp import autocast

import os

class ContinuousFlowSSN(nn.Module):
    def __init__(
        self,
        flow_net: nn.Module,
        base_net: Optional[nn.Module] = None,
        num_classes: int = 2,
        pretrain_base: bool = False,
        cond_base: bool = False,
        cond_flow: bool = False,
        base_std: float = 1.0,
        alpha: float = 1.0,
        target_sigma: float = 0.0,
        label_flow: bool = False,
        high_low: bool = False,
        flow_type: str = "categorical"
    ):
        super().__init__()
        self.flow_net = flow_net
        self.base_net = base_net
        self.num_classes = num_classes
        self.cond_base = cond_base
        self.cond_flow = cond_flow
        self.pretrain_base = pretrain_base
        self.base_std = base_std  # learns diag cov of base dist if 0, else fixed
        self.eval_T = 8
        self.alpha = alpha
        self.target_sigma = target_sigma
        self.noise_schedule = lambda t: t / (self.alpha - (self.alpha - 1) * t)
        self.high_low = high_low
        self.label_flow = label_flow
        self.flow_type = flow_type


    def forward(
        self,
        inputs: Dict[bool, torch.Tensor],
        mc_samples: int = 1,
        ode_kwargs: Optional[Dict[str, Any]] = None,
    ):
        
        if "num_samples" in inputs:
            mc_samples = inputs["num_samples"]
        else:
            mc_samples= mc_samples
        x = inputs["batch"]["x"]
       
        if self.high_low:
            x_low_res = inputs["batch"]["x_low_res"]
            batch_size, _, d, h, w = x_low_res.shape
        else:
            batch_size, _, d, h, w = x.shape

        condition = self.maybe_expand(inputs["condition"], mc_samples) if "condition" in inputs else None
            
        base_logits, base_dist = self.get_base_dist(inputs)
        sample_shape = torch.Size(
            [mc_samples] if self.cond_base else [mc_samples, batch_size]
        )


        # (m*b, k, d, h, w)
        u = base_dist.rsample(sample_shape).reshape(mc_samples * batch_size, -1, d, h, w)

        # (m*b, c, d , h, w)
        context = self.maybe_expand(x, mc_samples) if self.cond_flow else None

        condition = None

        loss, logits, pred, probs, std = *(None,) * 4, 0.0

        if "y" in inputs["batch"]:  # training


            y = inputs["batch"]["y"]
            if self.flow_type == "categorical" or len(y.shape) != 5:
                # (b, d, h, w, k)
                y_oh = torch.nn.functional.one_hot(inputs["batch"]["y"].long(), num_classes=self.num_classes)
                # (b, k, d, h, w)
                y = y_oh.float().permute(0, 4, 1, 2, 3)  # * 2 - 1  # [-1, 1]

            # (m*b, k, d, h, w)
            y = self.maybe_expand(y, mc_samples)
            # (m*b)
            t = self.maybe_expand(
                torch.zeros(batch_size, device=y.device).uniform_(0, 1), mc_samples
            )
            t = self.noise_schedule(t)
            # (m*b, k, d, h, w)
            y_t = self.interpolant(u, y, t)

            if self.flow_type == "categorical":
                loss, std, logits = self.logit_pred_loss(y_oh, y_t, t, condition, context, mc_samples)
            else:
                loss, std, logits = self.velocity_pred_loss(y - u, y_t, t, context, mc_samples)
        else:  # test

            if ode_kwargs is None:
                ode_kwargs = {"method": "euler"}
                if self.alpha > 1:
                    ode_kwargs["t"] = self.noise_schedule(
                        torch.linspace(0.0, 1.0, steps=self.eval_T).to(u.device)
                    )
                else:
                    ode_kwargs["t"] = torch.tensor([0.0, 1.0]).to(u.device)
                    ode_kwargs["options"] = dict(step_size=1.0 / self.eval_T)
            # (m*b, k, d, h, w)
            y_hat = ode_solve(
                self.flow_net, u, context, condition, field=self.flow_type, **ode_kwargs
            )

            if self.flow_type == "categorical":
                # shifts to min of 0
                probs = y_hat - y_hat.min(dim=1, keepdim=True).values  # type: ignore
                probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)  # renorm
            else:
                probs = y_hat

            # (m, b, k, d, h, w)
            probs = probs.reshape(mc_samples, batch_size, -1, d, h, w)
            pred = probs[-1, ...,]

        return dict(loss=loss, logits=logits, base_logits=base_logits, u=u, pred=pred, samples=probs, std=std)

    def get_base_dist(self, inputs: Dict= None):
        if not self.cond_base:
            loc, scale = self.base_loc, self.base_scale
        else:
            assert self.base_net is not None
            # (b, k, d, h, w), (b, k, d, h, w)
            if self.pretrain_base:
                loc = self.base_net(inputs["batch"][0])
            else:
                base_pred = self.base_net(inputs)["pred"]
                if base_pred.shape[1] == 4 and self.num_classes==2:
                    loc, log_scale = base_pred.chunk(2, dim=1)
                else:
                    loc = base_pred

            if self.base_std:
                scale = self.base_std  # will broadcast
            else:
                scale = torch.exp(log_scale.clamp(min=np.log(1e-5)))

        return loc, dist.Normal(loc, scale)

    def interpolant(self, u: torch.Tensor, y: torch.Tensor, t: torch.Tensor):
        # (m*b, k, d, h, w)
        t = t.reshape(-1, *([1] * (u.ndim - 1)))  # for spatial broadcasting
        if self.target_sigma > 0:
            target_noise = self.target_sigma * torch.randn_like(u)
        else:
            target_noise = 0
        y_t = (1 - t) * u + t * y + target_noise
        return y_t

    def logit_pred_loss(
        self,
        y: torch.Tensor,
        y_t: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        mc_samples: int = 1,
    ):
        
        inputs = {}
        inputs["batch"] = {"x": y_t, "y": y}
        inputs["t"] = t
        inputs["training"] = True
        inputs["condition"] = condition
        inputs["context"] =  context

        std = 0
        # (m*b, k, d, h, w)
        logits = self.flow_net(inputs)["pred"]

        # (m, b, d, h, w, k)
        logits = logits.reshape(mc_samples, -1, *logits.shape[1:]).permute(
            0, 1, 3, 4, 5, 2
        )

        # (m, b, d, h, w), broadcasting y to m
        log_py_n = dist.OneHotCategorical(logits=logits).log_prob(y)

        # (m, b)
        log_prob = log_py_n.mean(dim=(-3, -2, -1))

        if mc_samples > 1:
            std = log_prob.exp().std(dim=0).mean()
            log_prob = torch.logsumexp(log_prob, dim=0) - np.log(mc_samples)

        loss = -torch.mean(log_prob)  # / (d * h * w)
        return loss, std, logits

    def maybe_expand(self, x: torch.Tensor, mc_samples: int = 1):
        # (m*b, ...) <- (b, ...)
        return (
            x[None, ...].expand(mc_samples, *x.shape).reshape(-1, *x.shape[1:])
            if mc_samples > 1
            else x
        )

    def velocity_pred_loss(
        self,
        v: torch.Tensor,
        y_t: torch.Tensor,
        t: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mc_samples: int = 1,
    ):
        std = 0
        # (m*b, k, d, h, w)
        velocity = self.flow_net({"batch": {"x": y_t,}, "t": t})["pred"]

        loss = torch.mean((velocity - v) ** 2)
        return loss, std, velocity
