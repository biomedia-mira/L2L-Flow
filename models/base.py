from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import overload, Optional

from models.custom_types import SamplerType, OutputDictType

# The following contains some prototypes for priors, posteriors, and likelihoods
# The idea is to capture the general expected form of those components
# somewhere.


class AbstractPrior(ABC, nn.Module):
    sampler: SamplerType

    @abstractmethod
    def forward(
        self, x: torch.Tensor
    ) -> tuple[OutputDictType, OutputDictType, OutputDictType]: ...


class AbstractPosterior(ABC, nn.Module):
    sampler: SamplerType

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[OutputDictType, OutputDictType, OutputDictType]: ...


class AbstractLikelihood(ABC, nn.Module):
    @overload
    @abstractmethod
    def forward(self, z: OutputDictType) -> OutputDictType: ...

    # Methods like the probabilistic U-Net have a "skip connection", i.e.
    # the x gets forwarded directly to the likelihood
    @abstractmethod
    def forward(self, z: OutputDictType, x: torch.Tensor = None) -> OutputDictType: ...


class AbstractHierarchicalProbabilisticModel(ABC, nn.Module):
    """
    This is the base class for all conditional hierarchical models. This
    can be extended also for other use cases then segmentation.
    """

    prior: AbstractPrior
    posterior: AbstractPosterior
    likelihood: AbstractLikelihood

    # hierarchical_kl_loss: HierarchicalKLLoss
    # hierarchical_recon_loss: HierarchicalReconstructionLoss

    total_levels: int
    latent_levels: int
    num_classes: int

    @abstractmethod
    def _aggregate_levels(self, level_outputs: OutputDictType) -> OutputDictType: ...

    def reconstruct_from_z(
        self, z: OutputDictType, x: Optional[torch.Tensor] = None
    ) -> OutputDictType:
        level_outputs = self.likelihood(z, x)
        return self._aggregate_levels(level_outputs)
    

    def predict_output_samples(self, x: torch.Tensor, N: int = 1) -> torch.Tensor:
        bs = x.shape[0]
        xb = torch.vstack([x for _ in range(N)])
        _, _, z_samples = self.prior(xb)
        agg_samples = self.reconstruct_from_z(z_samples, xb)
        yb_hat_samples = agg_samples[0]
        yb_hat_samples = yb_hat_samples.view([N, bs] + [*yb_hat_samples.shape][1:]).transpose(0, 1)
        mu, _, _ = self.prior(x)
        agg_mu = self.reconstruct_from_z(mu, x)
        yb_hat_mu = agg_mu[0]

        return yb_hat_mu, yb_hat_samples



    def predict_output_samples_old(self, x: torch.Tensor, N: int = 1) -> torch.Tensor:
        bs = x.shape[0]
        xb = torch.vstack([x for _ in range(N)])
        _, _, z = self.prior(xb)
        agg = self.reconstruct_from_z(z, xb)
        #delete these three lines under to use the prior when sampling.
        #------------------------------------------------------------
        # yb = torch.vstack([y for _ in range(N)])
        # posterior_mus, posterior_sigmas, z = self.posterior(xb, yb)
        # agg = self.reconstruct_from_z(z)
        #------------------------------------------------------------
        yb_hat = agg[0]
        yb_hat = yb_hat.view([N, bs] + [*yb_hat.shape][1:])
        return yb_hat.transpose(0, 1)  # B x N x spatial_dims

    def predict(self, x: torch.Tensor, N: int = 1) -> torch.Tensor:
        return torch.mean(self.predict_output_samples(x, N), dim=1)

    def posterior_samples(
        self, x: torch.Tensor, y: torch.Tensor, N: int = 1
    ) -> OutputDictType:
        bs = x.shape[0]
        xb = torch.vstack([x for _ in range(N)])
        yb = torch.vstack([y for _ in range(N)])
        _, _, z = self.posterior(xb, yb)

        return {l: zl.view([N, bs] + [*zl.shape][1:]) for l, zl in z.items()}

    def posterior_outputs(
        self, x: torch.Tensor, y: torch.Tensor, N: int = 1
    ) -> torch.Tensor:
        bs = x.shape[0]
        xb = torch.vstack([x for _ in range(N)])
        yb = torch.vstack([y for _ in range(N)])
        _, _, z = self.posterior(xb, yb)
        agg = self.reconstruct_from_z(z)
        yb_hat = agg[0]
        yb_hat = yb_hat.view([N, bs] + [*yb_hat.shape][1:])
        return yb_hat.transpose(0, 1)  # B x N x spatial_dims

    def output_level_predictions(self, x: torch.Tensor):
        _, _, z = self.prior(x)
        return self.likelihood(z)

    @staticmethod
    def samples_to_list(yb: torch.Tensor) -> list[torch.Tensor]:
        return [yb[i] for i in range(yb.shape[0])]
    

class AbstractHierarchicalProbabilisticSegmentationModel(
    AbstractHierarchicalProbabilisticModel
):
    """
    This is the base class for all hierarchical probabilistic segmentation models such as
    the probabilistic U-Net and PHIseg
    """

    def _aggregate_levels(
        self,
        level_outputs: OutputDictType,
    ) -> OutputDictType:
        assert list(level_outputs.keys()) == list(range(self.latent_levels))

        combined_outputs = {
            self.latent_levels - 1: level_outputs[self.latent_levels - 1]
        }

        for l in reversed(range(self.latent_levels - 1)):
            combined_outputs[l] = combined_outputs[l + 1] + level_outputs[l]

        return combined_outputs

