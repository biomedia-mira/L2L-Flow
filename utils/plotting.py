import torch
from torchvision.utils import make_grid, save_image
from torchvision.transforms.functional  import to_pil_image
from PIL import Image

def min_max_normalize(x):
    return (x - torch.min(x)) / (torch.max(x) - torch.min(x))

def vis_validation_slice(x, ys, mean, samples, f_name, config):
   
    determ = config["model"]["name"] == "unet" or config["model"]["name"] == "label_decoder" or config["model"]["name"] == "label_autoencoder"

    slice_id = config["train"]["eval_slice_id"]

    if config["model"]["name"] == "unet":
        n_row = 2
    else:
        n_row = 4

    slices = []
    slices.append(min_max_normalize(x)[slice_id,...].unsqueeze(0))

    if determ :
        if config["model"]["name"] == "unet":
            slices.append(ys[0, slice_id,...].unsqueeze(0))
            slices.append(torch.zeros_like(mean[slice_id,...].unsqueeze(0)))
            slices.append(mean[slice_id,...].unsqueeze(0))
        else:
            for y in ys:
                slices.append(y[slice_id,...].unsqueeze(0))
            slices.append(torch.zeros_like(mean[0,slice_id,...].unsqueeze(0)))
            for m in mean:
                 slices.append(m[slice_id,...].unsqueeze(0))
    else:
        for y in ys:
            slices.append(y[slice_id,...].unsqueeze(0))

        slices.append(mean[slice_id,...].unsqueeze(0))

        for sample in samples:
            slices.append(sample[slice_id,...].unsqueeze(0))



    grid = torch.stack(slices, dim=0)
    num_classes = len(torch.unique(grid[1:,...])) - 1
    grid[1:,...] /= num_classes
    grid_image = make_grid(grid, nrow=n_row, padding=0)
    save_image(grid_image, f_name)


