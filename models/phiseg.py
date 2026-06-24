"""""
Code adapted from https://github.com/annawundram/glaucoma-diagnosis-pipeline

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from models.custom_types import SamplerType, OutputDictType
from models.model_utils import ModuleIntDict
from models.network_blocks import *
from models.base import AbstractPrior, AbstractPosterior, AbstractLikelihood, AbstractHierarchicalProbabilisticSegmentationModel
from models.losses import *
from models.model_utils import convert_to_onehot



class PHISegEncoder(nn.Module):
    """Generic encoder that can be used for PhISeg prior and posterior."""

    def __init__(
        self,
        total_levels: int,
        latent_levels: int,
        zdim: int,
        input_channels: int = 3,  # changed input channels
        n0: int = 32,
        dim: int = 2,
        conv_fn: nn.Module = nn.Conv2d,
        downsample: nn.Module = nn.AvgPool2d,
        upsample: str = "upsample"
    ) -> None:
        super().__init__()
        self.total_levels = total_levels
        self.latent_levels = latent_levels
        self.lk_offset = total_levels - latent_levels

        # increase num_channels until the 4th level, then use n0*6 channels
        num_channels = {
            k: n0 * v for k, v in enumerate([1, 2, 4] + [6] * (total_levels - 3))
        }

        self.upsample_mode = upsample

        # Create upsampling and downsampling layers (those can be reused)
        self.downsample = downsample(
            kernel_size=2, stride=2, padding=0, ceil_mode=True
        )

        # Create layers of main downstream path
        self.down_blocks = ModuleIntDict(
            {
                0: ConvSequence(
                    in_channels=input_channels, out_channels=num_channels[0], depth=3, dim=dim
                )
            }
        )
        for k in range(1, total_levels):
            self.down_blocks[k] = ConvSequence(
                in_channels=num_channels[k - 1],
                out_channels=num_channels[k],
                depth=3,
                dim=dim
            )

        # Create layers for feeding back latent variables to the hierarchy level above
        self.up_blocks = ModuleIntDict()
        for k in range(total_levels - latent_levels, total_levels - 1):
            self.up_blocks[k] = ConvSequence(
                in_channels=zdim,
                out_channels=n0 * zdim,
                depth=2,
                dim=dim
            )

        # Create layers after concat and before mu sampling
        self.sample_merge_blocks = ModuleIntDict(
            {
                k: ConvSequence(
                    in_channels=num_channels[k] + n0 * zdim,
                    out_channels=num_channels[k],
                    depth=2,
                    dim=dim
                )
                for k in range(total_levels - latent_levels, total_levels)
            }
        )

        # Create all mu and sigma prediction layers
        self.mu_sigma = ModuleIntDict(
            {
                k: MuSigmaBlock(in_channels=num_channels[k], zdim=zdim, dim=dim)
                for k in range(total_levels - latent_levels, total_levels)
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        sampler: SamplerType,
        override_samples: Optional[OutputDictType] = None,
    ) -> tuple[OutputDictType, OutputDictType, OutputDictType]:
        # Going all the way down on the encoding path
        down_activations = {0: self.down_blocks[0](x)}
        for k in range(1, self.total_levels):
            down_sampled = self.downsample(down_activations[k - 1])
            down_activations[k] = self.down_blocks[k](down_sampled)

        # Going back up (switching to indexing by latent level)
        mus, sigmas = {}, {}
        samples: OutputDictType = {}  # Explicit type definition to make mypy happy
        for l in reversed(range(self.latent_levels)):
            k = l + self.lk_offset
            # on the lowest level
            if l == self.latent_levels - 1:
                mus[l], sigmas[l] = self.mu_sigma[k](down_activations[k])
            # on all other levels
            else:
                if override_samples is not None:
                    sample_upsampled = F.interpolate(
                        override_samples[l + 1],
                        mode=self.upsample_mode,
                        scale_factor=2,
                        align_corners=True,
                    )
                else:
                    sample_upsampled = F.interpolate(
                        samples[l + 1],
                        mode=self.upsample_mode,
                        scale_factor=2,
                        align_corners=True,
                    )
                intermediate = self.up_blocks[k](sample_upsampled)
                intermediate = torch.cat([intermediate, down_activations[k]], dim=1)
                intermediate = self.sample_merge_blocks[k](intermediate)
                mus[l], sigmas[l] = self.mu_sigma[k](intermediate)

            # Generate samples
            samples[l] = sampler(mus[l], sigmas[l])

        # for k in mus:
        #     print(mus[k].shape)
        # print(2/0)

        return mus, sigmas, samples


class PHISegPrior(AbstractPrior):
    def __init__(
        self,
        sampler: SamplerType,
        total_levels: int,
        latent_levels: int,
        zdim: int,
        n0: int = 32,
        input_channels: int = 3,
        dim: int = 2,
        conv_fn: nn.Module = nn.Conv2d,
        downsample: nn.Module = nn.AvgPool2d,
        upsample: str = "bilinear"
    ) -> None:
        super().__init__()

        self.sampler: SamplerType = sampler
        self.encoder = PHISegEncoder(
            total_levels=total_levels,
            latent_levels=latent_levels,
            zdim=zdim,
            input_channels=input_channels,  # changed input channels
            n0=n0,
            dim=dim,
            conv_fn=conv_fn,
            downsample=downsample,
            upsample=upsample
        )

    def forward(
        self,
        x: torch.Tensor,
        posterior_samples: Optional[OutputDictType] = None,
    ) -> tuple[OutputDictType, OutputDictType, OutputDictType]:
        # While training use posterior samples, when generating set to None
        # which will cause prior samples to be used
        return self.encoder(x, sampler=self.sampler, override_samples=posterior_samples)


class PHISegPosterior(AbstractPosterior):
    def __init__(
        self,
        sampler: SamplerType,
        total_levels: int,
        latent_levels: int,
        zdim: int,
        num_classes: int,
        n0: int = 32,
        input_channels: int = 3,
        dim: int = 2,
        conv_fn: nn.Module = nn.Conv2d,
        downsample: nn.Module = nn.AvgPool2d,
        upsample: str = "bilinear"
        
    ) -> None:
        super().__init__()

        self.sampler: SamplerType = sampler
        self.encoder = PHISegEncoder(
            total_levels=total_levels,
            latent_levels=latent_levels,
            zdim=zdim,
            input_channels=num_classes + input_channels,  # changed from 1 to 3 as rgb
            n0=n0,
            dim=dim,
            conv_fn=conv_fn,
            downsample=downsample,
            upsample=upsample
        )
        self.num_classes = num_classes

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[OutputDictType, OutputDictType, OutputDictType]:
        y_onehot = convert_to_onehot(
            y.to(torch.float32),
            num_classes=self.num_classes,
        )
        xy = torch.cat([x, torch.add(y_onehot, -0.5)], dim=1)
        return self.encoder(xy, sampler=self.sampler, override_samples=None)


class PHISegLikelihood(AbstractLikelihood):
    def __init__(
        self,
        total_levels: int,
        latent_levels: int,
        zdim: int,
        num_classes: int,
        n0: int = 32,
        dim: int = 2,
        conv_fn: nn.Module = nn.Conv2d,
        upsample: str = "bilinear"
    ) -> None:
        super().__init__()

        self.total_levels = total_levels
        self.latent_levels = latent_levels
        self.lk_offset = total_levels - latent_levels
        self.num_classes = num_classes
        self.dim = dim
        self.upsample = upsample

        # Use the same rule as for the encoder
        num_channels = {
            k: n0 * v for k, v in enumerate([1, 2, 4] + [6] * (total_levels - 3))
        }

        # Create layers post processing the samples
        self.post_sample_blocks = ModuleIntDict()
        for l in range(latent_levels):
            self.post_sample_blocks[l] = nn.Sequential(
                ConvSequence(
                    in_channels=zdim,
                    out_channels=num_channels[l + self.lk_offset],
                    depth=2,
                    dim=dim
                ),
                self._make_increase_resolution_block(
                    times=self.lk_offset,
                    in_channels=num_channels[l + self.lk_offset],
                    out_channels=num_channels[l],
                ),  # l above because after upsampling it will be lk_offset levels higher
            )

        # Create post concat convs
        # Note: Since, resolution has been increase by lk_offset we now should index
        # num_channels directly with 'l' instead of 'l+self.lk_offset' because l and
        # k now refer to the same resolution level.
        self.post_concat_blocks = ModuleIntDict()
        for l in range(latent_levels - 1):
            in_channels = num_channels[l] + num_channels[l + 1]
            self.post_concat_blocks[l] = ConvSequence(
                in_channels=in_channels,
                out_channels=num_channels[l],
                depth=2,
                dim=dim
            )

        # Create final prediction layers
        self.final_prediction_layers = ModuleIntDict()
        for l in range(latent_levels):
            self.final_prediction_layers[l] = conv_fn(
                in_channels=num_channels[l],
                out_channels=num_classes,
                kernel_size=1,
            )

    def _make_increase_resolution_block(
        self, times: int, in_channels: int, out_channels: int
    ):
        module_list: list[nn.Module] = []
        for i in range(times):
            module_list.append(
                nn.Upsample(mode=self.upsample, scale_factor=2, align_corners=True)
            )
            if i != 0:
                in_channels = out_channels
            module_list.append(
                ConvSequence(
                    in_channels=in_channels, out_channels=out_channels, depth=1, dim=self.dim
                )
            )
        return nn.Sequential(*module_list)

    def forward(self, samples: OutputDictType, x=None) -> OutputDictType:  # type: ignore[override]
        # Input x is just a dummy here. TODO: Remove this when refactoring

        # Path converting the samples to activations scaled up by (total_levels - latent_levels)
        # such that the highest latent level output has the original image resolution
        post_sample_activations = {
            l: self.post_sample_blocks[l](samples[l]) for l in range(self.latent_levels)
        }

        # Upsample and merge the lower resolution levels with the higher levels
        post_concat_activations = {
            self.latent_levels - 1: post_sample_activations[self.latent_levels - 1]
        }
        for l in reversed(range(1, self.latent_levels)):
            upsampled = F.interpolate(
                post_concat_activations[l],
                mode=self.upsample,
                scale_factor=2,
                align_corners=True,
            )
            concat = torch.cat(
                [upsampled, post_sample_activations[l - 1]], dim=1
            )  # Concatenate with the level above
            post_concat_activations[l - 1] = self.post_concat_blocks[l - 1](concat)

        # Final 1x1 Convs to get segmention masks at each level
        seg_logits = {
            l: self.final_prediction_layers[l](post_concat_activations[l])
            for l in range(self.latent_levels)
        }

        # Make sure everything is the right size before resizing everything to input dimensions
        for l in range(self.latent_levels):
            assert [*seg_logits[l].shape[1:4]] == [
                self.num_classes,
                samples[self.latent_levels - 1].shape[2]
                * 2 ** (self.latent_levels - l + self.lk_offset - 1),
                samples[self.latent_levels - 1].shape[3]
                * 2 ** (self.latent_levels - l + self.lk_offset - 1),
            ], f"Shape mismatch in likelhood network at level {l}."

        # Resize to final size
        seg_logits_resized = {0: seg_logits[0]}
        for l in range(1, self.latent_levels):
            seg_logits_resized[l] = torch.nn.functional.interpolate(
                seg_logits[l], scale_factor=2**l, mode="nearest"
            )

        return seg_logits_resized
    

class PHISeg(AbstractHierarchicalProbabilisticSegmentationModel):
    """
    The actual PHISeg is now just defined by the network architecture and
    the losses
    """

    latent_levels: int
    total_levels: int

    def __init__(
        self,
        total_levels: int=7,
        latent_levels: int=5,
        zdim: int=2,
        num_classes: int=2,
        beta: float = 1.0,
        input_channels: int=1,  # TODO: Make input channels variable,
        dim: int = 2
    ) -> None:
        super().__init__()

        # Make all arguments to init accessible via self.hparams (e.g.
        # self.hparams.total_levels) and save hyperparameters to checkpoint
        # and potentially logger

        sampler: SamplerType = gauss_sampler

        # Could access these vars via self.hparams but make member of self for less clutter
        self.latent_levels = latent_levels
        self.total_levels = total_levels
        self.num_classes = num_classes
        self.beta = beta

        if dim == 2:
            conv_fn = nn.Conv2d
            downsample = nn.AvgPool2d
            upsample = "bilinear"
        else:
            conv_fn = nn.Conv3d
            downsample = nn.AvgPool3d
            upsample = "trilinear"

        self.prior = PHISegPrior(
            sampler=sampler,
            total_levels=total_levels,
            latent_levels=latent_levels,
            zdim=zdim,
            input_channels=input_channels,
            dim=dim,
            conv_fn=conv_fn,
            downsample=downsample,
            upsample=upsample
        )
        self.posterior = PHISegPosterior(
            sampler=sampler,
            total_levels=total_levels,
            latent_levels=latent_levels,
            zdim=zdim,
            num_classes=num_classes,
            input_channels=input_channels,
            dim=dim,
            conv_fn=conv_fn,
            downsample=downsample,
            upsample=upsample
        )
        self.likelihood = PHISegLikelihood(
            total_levels=total_levels,
            latent_levels=latent_levels,
            zdim=zdim,
            num_classes=num_classes,
            dim=dim,
            conv_fn=conv_fn,
            upsample=upsample
        )

        kl_weight_dict = {l: 4.0**l for l in range(latent_levels)}
        recon_weight_dict = {l: 1.0 for l in range(latent_levels)}



        self.kl_loss = HierarchicalKLLoss(
            KL_divergence=KL_two_gauss_with_diag_cov, weight_dict=kl_weight_dict
        )

        self.recon_loss = HierarchicalReconstructionLoss(
            reconstruction_loss=multinoulli_loss, weight_dict=recon_weight_dict
        )

    
    def loss(self, prior_mus: torch.Tensor, prior_sigmas:torch.Tensor, posterior_mus:torch.Tensor, posterior_sigmas:torch.Tensor, y:torch.Tensor, y_hat:torch.Tensor, beta:float = 1.0):
        kl_loss = self.kl_loss(prior_mus, prior_sigmas, posterior_mus, posterior_sigmas)
        recon_loss = self.recon_loss(y_hat, y)

        return beta *  kl_loss + recon_loss

    
    def forward(self, data: dict, N: int=10) -> torch.Tensor:  # type: ignore[override]
        # For now the default behaviour is just a single forward pass, i.e. single sample
        # through the prior network likelihood network logic.

        x = data["batch"]["x"]
        out = dict()

        if len(data["batch"].keys()) == 2:
            y = data["batch"]["y"].squeeze(1).long()
            posterior_mus, posterior_sigmas, posterior_samples = self.posterior(x, y)
            prior_mus, prior_sigmas, _ = self.prior(x, posterior_samples=posterior_samples)
            y_hat = self.reconstruct_from_z(posterior_samples)
            loss = self.loss(prior_mus, prior_sigmas, posterior_mus, posterior_sigmas, y, y_hat)
            out["pred"] = y_hat
            out["loss"] = loss
            
        else:
            N = data["num_samples"]
            y_pred_samples = []
            y_pred_mean = None

            micro_size = N

            for i in range(N//micro_size):
                mean, samples = self.predict_output_samples(x, N=micro_size)
                if y_pred_mean is None:
                    y_pred_mean = mean
                y_pred_samples.append(samples)

            y_pred_samples = torch.cat(y_pred_samples, dim=1)
  
            if len(y_pred_samples.shape) == 5:
                y_pred_samples = y_pred_samples.permute(1,0,2,3,4)
            else:
                y_pred_samples = y_pred_samples.permute(1,0,2,3,4,5)
            out["samples"] = y_pred_samples
            out["pred"] = y_pred_mean
        
        return out



    