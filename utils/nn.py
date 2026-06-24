import random
import torch
import torch.nn as nn
import numpy as np


def seed_all(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def count_params(module: nn.Module | nn.ModuleList):
    if isinstance(module, nn.Module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    elif isinstance(module, nn.ModuleList):
        num_params = 0.0
        for m in module:
            num_params += sum(p.numel() for p in m.parameters() if p.requires_grad)
        return num_params
    else:
        raise NotImplementedError