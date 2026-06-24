import os
import torch
import torchio as tio
from torch.utils.data import Dataset
import numpy as np


class MutliResDataset(Dataset):

    def __init__(self, data_dir, split, res="high"):
        super().__init__()
        self.data_dir = os.path.join(data_dir, split)
        self.data_ids = sorted(os.listdir(self.data_dir))
        self.split = split
        self.res = res

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, index):
        id_dir = os.path.join(self.data_dir, self.data_ids[index])

        if self.res == "low":
            img_f = "image_low_res.npy"
            seg_f = "seg_low_res.npy"
        else:
            img_f = "image.npy"
            seg_f = "seg.npy"

        
        x = torch.from_numpy(np.load(os.path.join(id_dir, f"{img_f}")))
        y = torch.from_numpy(np.load(os.path.join(id_dir, f"{seg_f}")))

        if self.split == "Train":
            transforms = (
                tio.RandomAffine(scales=(0.7,1.4), degrees=(30.0), image_interpolation="bspline", p=0.2),
                tio.RandomBlur(std=(0.5,1.0), p=0.2),
                tio.RandomNoise(mean=0.0, std=1.0, p=0.1),
                tio.RescaleIntensity(out_min_max=(-1, 1))
            )
        else:
            transforms = (tio.RescaleIntensity(out_min_max=(-1, 1)),)


        transforms = tio.Compose(transforms)

        subject = tio.Subject(
            x = tio.ScalarImage(tensor=x),
            y = tio.LabelMap(tensor=y),
        )

        transformed_subject = transforms(subject)

        data = {"x": transformed_subject["x"]["data"], "y": transformed_subject["y"]["data"]}

        if self.res != "multi":
            return data

        reproduced_transforms = transformed_subject.get_composed_history()

        if "image_low_res.npy" in os.listdir(id_dir):
            x_low_res = torch.from_numpy(np.load(os.path.join(id_dir, "image_low_res.npy")))
            y_low_res = torch.from_numpy(np.load(os.path.join(id_dir, "seg_low_res.npy")))

            subject_low_res = tio.Subject(
                x = tio.ScalarImage(tensor=x_low_res),
                y = tio.LabelMap(tensor=y_low_res),
            )

            transformed_subject_low_res = reproduced_transforms(subject_low_res)
            x_low_res = transformed_subject_low_res["x"]["data"]
            y_low_res = transformed_subject_low_res["y"]["data"]

        
        else:
            x_low_res = None
            y_low_res = None

        
        
        if x_low_res is not None:
            data["x_low_res"] = x_low_res
            data["y_low_res"] = y_low_res

        return data


    
