import torch
from train import get_model, read_config
from utils.metrics import energy_distance, dice_score, hungarian_matched_iou
from models.flow_ssn import ContinuousFlowSSN
from dataloading.multi_res_dataset import MutliResDataset
from torch.utils.data.dataloader import DataLoader
from utils.nn import *
from models.l2l_flow import L2LFlow
import time


if __name__ == "__main__":

    exp_name = "l2l_flow_2x"
    data_type = "curvas"
    folds = [1]
    num_eval_samples = 16
    sample_batch_size = 4
    num_classes = 4

    split = "Val"

    class_dice_scores = {i:np.array([]) for i in range(1, num_classes)}
    class_ged_scores = {i:np.array([]) for i in range(1, num_classes)}
    class_diversity_scores = {i:np.array([]) for i in range(1, num_classes)}
    class_hmiou_scores = {i:np.array([]) for i in range(1, num_classes)}
    time_scores = np.array([])
    

    for f in folds:
        
        print(f"Fold {f}")
        config_file = f"exps/{data_type}/{exp_name}_fold_{f}/config.json"
        model_path = f"exps/{data_type}/{exp_name}_fold_{f}/saved_models/checkpoint_ged.pt"


        config = read_config(config_file)

        seeds = [8]

        data_dir = f"data/Curvas/curvas_cross_val_data/fold_{f}"

        model = get_model(config)
        model.load_state_dict(torch.load(model_path, weights_only=True), strict=False)

        print("Loaded model")

        if isinstance(model, ContinuousFlowSSN):
            model.eval_T = 8
        elif isinstance(model, L2LFlow):
            model.flow_ssn.eval_T = 8

        model.to(0)
        model.eval()

        ds = MutliResDataset(data_dir, split=split, res="multi")
        dl = DataLoader(ds, batch_size=config["train"]["val_batch_size"], num_workers=4, shuffle=False, drop_last=False)

        for s in seeds:
            seed_all(s)

            running_time = 0.0
            running_class_dice_scores = {i:0 for i in range(1, num_classes)}
            running_class_ged_scores = {i:0 for i in range(1, num_classes)}
            running_class_diversity_scores = {i:0 for i in range(1, num_classes)}
            running_class_hmiou_scores = {i:0 for i in range(1, num_classes)}

            for i, batch in enumerate(dl):
                inputs = {}

                for k in batch:
                    batch[k] = batch[k].to(0)

                x = batch["x"]
                y = batch["y"].clone()

                inputs["num_samples"] = sample_batch_size

                inputs["batch"] = {"x": x}
                if isinstance(model, L2LFlow):
                    inputs["batch"]["x_low_res"] = batch["x_low_res"]
                samples = []

                start = time.perf_counter()

                for k in range(num_eval_samples // sample_batch_size):
                    with torch.no_grad():
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(inputs)
     
                        samples.append(out["samples"])


                end = time.perf_counter()

                running_time += (end - start)

                samples = torch.vstack(samples)


                pred = samples.argmax(dim=2)

                for c in range(1, num_classes):

                    pred_c = pred.clone()
                    y_c = y.clone()

                    pred_c[pred_c != c] = 0
                    pred_c[pred_c == c] = 1
                    y_c[y_c != c] = 0
                    y_c[y_c == c] = 1
                    pred_c = nn.functional.one_hot(pred_c, 2).float()
                    gt_c = nn.functional.one_hot(y_c.permute(1,0,2,3,4).long(), 2).float()

                    samples_c = samples.clone().mean(0).argmax(dim=1)
                    samples_c [samples_c != c] = 0
                    samples_c[samples_c == c] = 1
                    pred_fused_c = nn.functional.one_hot(samples_c, 2).float()
                    gt_fused_c = nn.functional.one_hot(torch.sum(gt_c.long(), dim=0).argmax(dim=-1), 2).float()


                    running_class_dice_scores[c] += dice_score(pred_fused_c, gt_fused_c, filter_bg=list(range(1, 2))).item()
                    running_class_hmiou_scores[c] += hungarian_matched_iou(pred_c, gt_c, filter_bg=list(range(1, 2))).item()
                    class_ged, class_div = energy_distance(pred_c, gt_c, filter_bg=list(range(1, 2)))

                    running_class_ged_scores[c] += class_ged.item()
                    running_class_diversity_scores[c] += class_div.item()

                    del pred_c
                    del gt_c
                    del pred_fused_c
                    del samples_c

                del samples
                del pred



            time_scores = np.append(time_scores, running_time / len(ds))
            for c in range(1, num_classes):
                class_dice_scores[c] = np.append(class_dice_scores[c], running_class_dice_scores[c] / len(ds))
                class_hmiou_scores[c] = np.append(class_hmiou_scores[c], running_class_hmiou_scores[c] / len(ds))
                class_ged_scores[c] = np.append(class_ged_scores[c], running_class_ged_scores[c] / len(ds))
                class_diversity_scores[c] = np.append(class_diversity_scores[c], running_class_diversity_scores[c] / len(ds))


        
    if isinstance(model, ContinuousFlowSSN):
        print(f"T = {model.eval_T}")


    print(exp_name)
    print(f"{split} times: {time_scores.mean()} +- {time_scores.std()}")

    for c in range(1, num_classes):
        print(f"Class {c}")
        print(f"{split} dice: {class_dice_scores[c].mean()} +- {class_dice_scores[c].std()}")
        print(f"{split} hmiou: {class_hmiou_scores[c].mean()} +- {class_hmiou_scores[c].std()}")
        print(f"{split} ged: {class_ged_scores[c].mean()} +- {class_ged_scores[c].std()}")
        print(f"{split} diversity: {class_diversity_scores[c].mean()} +- {class_diversity_scores[c].std()}")
