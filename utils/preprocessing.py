import numpy as np
import SimpleITK as sitk
import os
from pathlib import Path
import json
import torch.nn.functional as F
import torch


def calc_intensity_stats(data_dir, preprocessing_f):

    print("Calculating Stats...")
    intensities = []
    spacings = {"x" : [], "y": [], "z": []}
    stats = {}
    for d in os.listdir(data_dir):
        print(d)
        image = sitk.ReadImage(os.path.join(data_dir, d, "image.nii.gz"))
        spacing = image.GetSpacing()
        spacings["x"].append(spacing[0])
        spacings["y"].append(spacing[1])
        spacings["z"].append(spacing[2])
        image_arr = sitk.GetArrayFromImage(image)
        mask = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(data_dir, d, "segs", "seg_001.nii.gz")))
        foreground_voxels = image_arr[mask>0]
        intensities = np.concatenate((intensities, foreground_voxels))

        print(spacing[0], spacing[1], spacing[2], foreground_voxels.mean(), foreground_voxels.min(), foreground_voxels.max(), foreground_voxels.std())

    stats["intensity"] = {}
    stats["spacing"] = {}
    stats["intensity"]["mean"] = np.mean(intensities)
    stats["intensity"]["min"] = np.min(intensities)
    stats["intensity"]["max"] = np.max(intensities)
    stats["intensity"]["std"] = np.std(intensities)
    stats["intensity"]["0_5"], stats["intensity"]["median"], stats["intensity"]["99_5"] = np.percentile(intensities, np.array((0.5, 50.0, 99.5)))
    stats["spacing"]["x"], stats["spacing"]["y"], stats["spacing"]["z"] = (np.median(spacings["x"]), np.median(spacings["y"]), np.median(spacings["z"]))

    with open(preprocessing_f, "w+") as f:
        json.dump(stats, f, indent=4)


def resample(image, out_spacing=(1.0, 1.0, 1.0), out_size=None, is_label=False, pad_value=0):

    original_spacing = np.array(image.GetSpacing())
    original_size = np.array(image.GetSize())

    if out_size is None:
        out_size = np.round(np.array(original_size * original_spacing / np.array(out_spacing))).astype(int)
    else:
        out_size = np.array(out_size)

    original_direction = np.array(image.GetDirection()).reshape(len(original_spacing),-1)
    original_center = (np.array(original_size, dtype=float) - 1.0) / 2.0 * original_spacing


    out_center = (np.array(out_size, dtype=float) - 1.0) / 2.0 * np.array(out_spacing)

    original_center = np.matmul(original_direction, original_center)
    out_center = np.matmul(original_direction, out_center)
    out_origin = np.array(image.GetOrigin()) + (original_center - out_center)

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size.tolist())
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(out_origin.tolist())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(pad_value)

    if is_label:
        resample.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resample.SetInterpolator(sitk.sitkBSpline)

    return resample.Execute(image)


def ct_normalization(image, stats, channel=None):

    if channel is None:
        intensity_stats = stats["intensity"]
    else:
        intensity_stats = stats["intensity"][channel]
    lower_bound = intensity_stats["0_5"]
    upper_bound = intensity_stats["99_5"]

    normalized_image = np.clip(image, a_min=lower_bound, a_max=upper_bound )

    normalized_image -= intensity_stats["mean"]
    normalized_image /= max(intensity_stats["std"], 1e-8)
    return normalized_image


def z_score_normalization(image):
    image = image.astype(np.float32)
    eps = 1e-8
    mean = image.mean()
    std = image.std()
    image -= mean
    image /= (max(std, eps))

    return image


def extract_roi_curvas(seg, crop_size):
 
    crop_size = tuple([min(crop_size[i], seg.shape[i]) for i in range(len(crop_size))])

    D, H, W = seg.shape

    # Find FG voxel bounding box
    fg = np.argwhere(seg > 0)


    zmin, ymin, xmin = fg.min(axis=0)
    zmax, ymax, xmax = fg.max(axis=0)


    needed = np.array([zmax - zmin + 1, ymax - ymin + 1, xmax - xmin + 1])
    if np.any(needed > crop_size):
        raise ValueError(
            f"Foreground bounding box {tuple(needed)} exceeds crop size {crop_size}"
        )

    # Center the crop around FG bounding box
    fg_center = np.array([(zmin + zmax) // 2,
                          (ymin + ymax) // 2,
                          (xmin + xmax) // 2])

    start = fg_center - np.array(crop_size) // 2

    # Clamp to volume boundaries
    start = np.maximum(start, 0)
    start = np.minimum(start, np.array([D, H, W]) - np.array(crop_size))

    z0, y0, x0 = start
    z1, y1, x1 = start + np.array(crop_size)

    cropped = seg[z0:z1, y0:y1, x0:x1]
    return cropped, (z0, y0, x0), (z1, y1, x1)

def crop_and_pad(vol, c1, c2, ub):

    z1, y1, x1 = c1
    z2, y2, x2 = c2

    crop = vol[z1:z2, y1:y2, x1:x2]

    if crop.shape[0] < ub:
        crop = np.pad(crop, pad_width=((0,ub-vol.shape[0]), (0,0), (0,0)), mode="constant", constant_values=0)

    if crop.shape[1] < ub:
        crop = np.pad(crop, pad_width=((0,0), (0,ub-vol.shape[1]), (0,0)), mode="constant", constant_values=0)

    if crop.shape[2] < ub:
        crop = np.pad(crop, pad_width=((0,0), (0,0), (0,ub-vol.shape[2])), mode="constant", constant_values=0)
    
    return crop

def save_vol(vol, dir, f_name, sitk_info, save_mode):

    if save_mode == "numpy":
        np.save(os.path.join(dir, f"{f_name}.npy"), vol)
    else:
        num_items = 1 if "image" in f_name else 3
        for l in range(num_items):
            curr_vol = sitk.GetImageFromArray(vol[l])
            curr_vol.SetDirection(sitk_info.GetDirection())
            curr_vol.SetOrigin(sitk_info.GetOrigin())
            curr_vol.SetSpacing(sitk_info.GetSpacing())
            sitk.WriteImage(curr_vol, os.path.join(dir, f"{f_name}_{l:03d}.nii.gz"))



def preprocess_data(data_dir, out_dir_name="processed", splits_f = "", preprocessing_f = "", multi_res=False, downsample_factor=1, save_mode="numpy"):
    processed_dir = os.path.join(out_dir_name)
    if not os.path.exists(preprocessing_f):
        calc_intensity_stats(os.path.join(data_dir, "Train"), preprocessing_f)

    with open(preprocessing_f) as f:
        stats = json.load(f)

    with open(os.path.join(splits_f)) as f:
        splits = json.load(f)

    median_spacing = (stats["spacing"]["x"], stats["spacing"]["y"], stats["spacing"]["z"])
    if "Curvas" in data_dir:
        median_spacing = tuple(m * 2 for m in median_spacing)

    print(median_spacing)
    patch_size = (192, 192, 192)

    print("Processing...")
    #Assumes in the original data dir that train/val data are in Train and test data is in Test
    for split in ["Train", "Val", "Test"]:
        if split == "Test":
            continue
        print(split)
        for d in splits[split]:
            # if d != "UKCHLL102":
            #     continue
            os.makedirs(os.path.join(processed_dir, split, d), exist_ok=True)
            print(d)
            if split == "Test":
                split_dir = os.path.join(data_dir, "Test")
            else:
                split_dir = os.path.join(data_dir, "Train")

            segs_arr = []
            for i in range(len(os.listdir(os.path.join(split_dir, d, "segs")))):
                seg = resample(sitk.ReadImage(os.path.join(split_dir, d, "segs", f"seg_{i:03d}.nii.gz")), out_spacing=median_spacing, is_label=True)
                seg_arr = sitk.GetArrayFromImage(seg).astype(np.uint8)
                segs_arr.append(seg_arr)



            mask = segs_arr[1]
         
            _, c1, c2 = extract_roi_curvas(mask, patch_size)

        
            image = sitk.ReadImage(os.path.join(split_dir, d, "image.nii.gz"))
            print(image.GetSpacing())
            resampled_image = resample(image, out_spacing=median_spacing)
            image_arr = sitk.GetArrayFromImage(resampled_image)
            image_arr = ct_normalization(image_arr, stats)
            #image_arr = z_score_normalization(image_arr)
            image_crop_arr = np.expand_dims(crop_and_pad(image_arr, c1, c2, patch_size[0]).astype(np.float32), axis=0)


            segs_crop_arr = []
            for seg in segs_arr:
                segs_crop_arr.append(crop_and_pad(seg, c1, c2, patch_size[0]).astype(np.uint8))

            segs_crop_arr = np.stack(segs_crop_arr, axis=0)

            #Check if any voxels got cut off
            try:
                a = segs_crop_arr.copy()
                b = np.stack(segs_arr, axis=0)
                print("Voxel_diff:", b.sum() - a.sum())
            except Exception as e:
                pass

            if downsample_factor > 1:
    
                image_crop_arr_low_res = F.interpolate(torch.from_numpy(image_crop_arr).float().unsqueeze(0), scale_factor=1/downsample_factor, mode="trilinear", align_corners=False)[0].numpy().astype(np.float32)
                segs_crop_arr_low_res = F.interpolate(torch.from_numpy(segs_crop_arr).float().unsqueeze(1), scale_factor=1/downsample_factor, mode="nearest")[:,0,...].numpy().astype(np.uint8)

                if multi_res:
                    save_vol(image_crop_arr_low_res, os.path.join(processed_dir, split, d), "image_low_res", image, save_mode)
                    save_vol(segs_crop_arr_low_res, os.path.join(processed_dir, split, d), "seg_low_res", image, save_mode)
                else:
                    image_crop_arr = image_crop_arr_low_res
                    segs_crop_arr = segs_crop_arr_low_res

            save_vol(image_crop_arr, os.path.join(processed_dir, split, d), "image", resampled_image, save_mode)
            save_vol(segs_crop_arr, os.path.join(processed_dir, split, d), "seg", resampled_image, save_mode)
                
                 


if __name__ == "__main__":
    dat_type = "Curvas"
    out_dir_name = f"data/{dat_type}"
    preprocessing_f = f"data/{dat_type}/preprocessing_info.json"
    data_dir = f"data/{dat_type}/raw_all"
    splits_f = f"data/{dat_type}/splits.json"
    preprocess_data(data_dir=data_dir, out_dir_name=out_dir_name, splits_f=splits_f, preprocessing_f=preprocessing_f, multi_res=True, downsample_factor=4, save_mode="numpy")
