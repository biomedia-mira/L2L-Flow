
from models.unet import UNetModel
from models.phiseg_unet import UNet
from models.ssn import SSN
from models.phiseg import PHISeg
from models.flow_ssn import ContinuousFlowSSN
from dataloading.multi_res_dataset import MutliResDataset
from torch.utils.data.dataloader import DataLoader
import torch
import torch.nn as nn
from tqdm import tqdm
import json
import os
from typing import Callable, List, Tuple, Dict
from torch.amp import autocast, GradScaler 
import argparse
import shutil
import wandb
import torch.nn.functional as F
from utils.metrics import energy_distance, dice_score, hungarian_matched_iou, filter_valid_vals
from utils.plotting import vis_validation_slice
from utils.ema import EMA
from utils.nn import *
from torch.optim.lr_scheduler import LambdaLR
from models.l2l_flow import L2LFlow
from models.image_encoder import ImageEncoder
from models.label_autoencoder import AutoEncoder
from models.MoSE.MoSE import MoSE


def read_config(config_file):
    with open(config_file) as json_file:
        config = json.load(json_file)

    return config

def get_model(config):
    name = config["model"]["name"]
    kwargs = config["model"]["args"]
    config["train"]["determ"] = False

    if name == "unet":
        model = UNetModel(**kwargs)
        config["train"]["determ"] = True
    elif name == "label_autoencoder":
        model =  AutoEncoder(**kwargs)
        config["train"]["determ"] = True
    elif name == "ssn":
        model = SSN(**kwargs)
    elif name == "phiseg":
        model = PHISeg(**kwargs)
    elif name == "flow_ssn":
        base_net = UNetModel(**config["model"]["args"]["base_net_args"])
        flow_net = UNetModel(**config["model"]["args"]["flow_net_args"])

        model = ContinuousFlowSSN(flow_net, base_net, **config["model"]["args"]["model_args"])
    elif name == "l2l-flow":
        base_net = UNetModel(**config["model"]["args"]["flow_args"]["base_net_args"])
        flow_net = UNetModel(**config["model"]["args"]["flow_args"]["flow_net_args"])
        flow_ssn = ContinuousFlowSSN(flow_net, base_net, **config["model"]["args"]["flow_args"]["model_args"])

        img_encoder = ImageEncoder(**config["model"]["args"]["encoder_args"])
        label_autoencoder = AutoEncoder(scale=config["model"]["args"]["autoencoder_args"]["scale"], class_dim=config["model"]["args"]["flow_args"]["model_args"]["num_classes"], dim_hid=config["model"]["args"]["autoencoder_args"]["dim_hid"])
        label_autoencoder.load_state_dict(torch.load(config["model"]["args"]["autoencoder_args"]["pretrain_path"], weights_only=True), strict=False)

        model = L2LFlow(num_classes=config["model"]["args"]["flow_args"]["model_args"]["num_classes"],img_encoder=img_encoder, flow_ssn=flow_ssn, label_autoencoder=label_autoencoder)
    elif name == "mose":
        model = MoSE(**kwargs)

    return model


def get_optim(config, model):
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config["train"]["optim"]["lr"], weight_decay=config["train"]["optim"]["weight_decay"])
    return opt

def get_dataloaders(config):

    if "data_res" in config["train"]:
        data_res = config["train"]["data_res"]
    else:
        data_res = "high"

    train_ds = MutliResDataset(os.path.join(config["data_dir"]), split="Train", res=data_res)
    val_ds = MutliResDataset(os.path.join(config["data_dir"]), split="Val", res=data_res)

    train_dl = DataLoader(train_ds, batch_size=config["train"]["train_batch_size"], num_workers=4, shuffle=True, drop_last=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=config["train"]["val_batch_size"], num_workers=4, shuffle=False, drop_last=False)

    dataloaders = {}
    dataloaders["train"] = train_dl
    dataloaders["val"] = val_dl

    return dataloaders


def fuse_labels(x, num_classes=2):
    x_oh = F.one_hot(x.long(), num_classes)
    fused = x_oh.sum(dim=0).argmax(dim=-1)
    return fused

def eval_batch(samples: torch.Tensor, mean: torch.Tensor, y: torch.Tensor, config: Dict):
    metrics = {}
    num_classes = len(torch.unique(y))


    determ = config["train"]["determ"]
    pred = nn.functional.one_hot(samples.argmax(dim=2), num_classes).float()
    gt = nn.functional.one_hot(y.permute(1,0,2,3,4).long(), num_classes).float()

    metrics["ged"], metrics["diversity"] = energy_distance(pred, gt, filter_bg=list(range(1, num_classes)))
    metrics["hmiou"] = hungarian_matched_iou(pred, gt, filter_bg=list(range(1, num_classes)))

    if determ:
        if config["model"]["name"] == "label_decoder" or config["model"]["name"] == "label_autoencoder":
            pred = nn.functional.one_hot(mean.argmax(dim=2).permute(1,0,2,3,4).long(), num_classes).float()
        else:
            pred = nn.functional.one_hot(mean.argmax(dim=1).long(), num_classes).float()
            gt = gt[0,...]

        metrics["dice"] = dice_score(pred, gt, filter_bg=list(range(1, num_classes)))
    else:
        pred_fused = nn.functional.one_hot(samples.mean(0).argmax(dim=1), num_classes).float()
        gt_fused = nn.functional.one_hot(torch.sum(gt.long(), dim=0).argmax(dim=-1), num_classes).float()
        metrics["dice"] = dice_score(pred_fused, gt_fused, filter_bg=list(range(1, num_classes)))
    return metrics


def run_epoch(epoch: int, config: Dict, model:nn.Module, dataloader: DataLoader, opt:torch.optim.Optimizer = None, scheduler:torch.optim.lr_scheduler.LRScheduler = None, ema:EMA = None, subset: str = "train"):
    keys = ["loss", "hmiou", "dice", "ged", "diversity"]
    num_vis_slices = config["train"]["num_vis_slices"]

    metrics = {k: 0.0 for k in keys}  # accumulated metrics
    counts = {k: 0.0 for k in keys}  # non-nan value counters

    training = opt is not None
    loader = tqdm(dataloader, total=len(dataloader))
    accumulation_steps = config["train"]["accumulation_steps"]
    sample_batch_size = config["train"]["sample_batch_size"]
    num_eval_samples = config["train"]["num_eval_samples"]
    num_classes = config["train"]["num_classes"] if "num_classes" in config["train"] else 2
    inputs = {}

    if not training:
        dir_name = os.path.join(config["exp_dir"], "val", f"epoch_{epoch:04d}")
        os.makedirs(dir_name)

    if opt is not None:
        opt.zero_grad()

    for i, batch in enumerate(loader):

        for k in batch:
            batch[k] = batch[k].to(0)

        x = batch["x"]
        y = batch["y"].clone()

        if "y_low_res" in batch:
            y_low_res = batch["y_low_res"].clone()

        if config["model"]["name"] == "unet":       
            batch["y"] = batch["y"][:,1,...].to(0)
        else:
            choice = torch.randint(0, y.shape[1], (1,)).item()

            if config["model"]["name"] == "label_autoencoder":
                batch["x"] = torch.nn.functional.one_hot(y[:,choice,...].long(), num_classes=num_classes).permute(0,4,1,2,3).float().to(0)
                batch["y"] = y[:,choice,...].to(0)
            else:
                # MoSE trains by using the full set of observations during training
                if config["model"]["name"] != "mose":
                    batch["y"] = batch["y"][:,choice,...]

                if "y_low_res" in batch:
                    batch["y_low_res"] = batch["y_low_res"][:,choice,...]


        bs = batch["x"].shape[0]

        inputs["batch"] = batch
        inputs["num_samples"] = config["train"]["num_train_samples"]
        stats = {}

        model.train(training)

        #cast_type = torch.float32 if isinstance(model, SSN) else torch.bfloat16

        cast_type = torch.bfloat16

        with torch.set_grad_enabled(training):
            with torch.autocast("cuda", dtype=cast_type):
                out = model(inputs)
                out["loss"] = out["loss"] / accumulation_steps
                loss = out["loss"]

        if training:

            steps_per_epoch =  len(dataloader.dataset) / config["train"]["train_batch_size"] / config["train"]["accumulation_steps"]

            loss.backward()

            if (i + 1) % accumulation_steps == 0:
                step = int(((steps_per_epoch * epoch) + int((i+1) / accumulation_steps)) -1)
                stats["norm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                if scheduler is not None:
                    scheduler.step()
                    stats["lr"] = scheduler.get_last_lr()[0]
                else:
                    stats["lr"] = opt.param_groups[0]["lr"]

                wandb.log(stats, step=step)
                if ema is not None:
                    ema.update()

        else:
            with torch.no_grad():
                samples = []
                inputs["num_samples"] = sample_batch_size

                inputs["batch"] = {"x": batch["x"]}

                if config["train"]["determ"]:
                    samples = torch.zeros(1, 1, 2, x.shape[2], x.shape[3], x.shape[4]).to(0)
                    if isinstance(model, AutoEncoder):
                        y_in = y
                        mean = []
                        for j in range(y.shape[1]):
                            inputs["batch"]["x"] = torch.nn.functional.one_hot(y_in[:,j,...].long(), num_classes=num_classes).permute(0,4,1,2,3).float().to(0)
                            mean.append(model(inputs)["pred"])
                        mean = torch.vstack(mean).unsqueeze(0)
                    else:
                        mean = out["pred"]
                else:
                    for k in range(num_eval_samples // sample_batch_size):
                        with torch.autocast("cuda", dtype=cast_type):
                            out = model(inputs)
                        samples.append(out["samples"])

                    samples = torch.vstack(samples)
                    mean = samples[-1,...]

                batch_metrics = eval_batch(samples, mean, y, config)
                    

                for k, v in batch_metrics.items():
                    valid_vals = filter_valid_vals(v)
                    metrics[k] += valid_vals.sum().item()
                    counts[k] += valid_vals.numel()

                if i < num_vis_slices:
                    f_name = os.path.join(dir_name, f"slice_{i:03d}.png")
                    if isinstance(model, AutoEncoder):
                        mean = mean.argmax(dim=2)[0]
                    else:
                        samples = samples[:,0,...].argmax(dim=1)
                        mean = mean.argmax(dim=1)[0]
                        
                    vis_validation_slice(x[0][0], y[0], mean, samples, f_name, config) #90 for full res, 32 for low res

        
        counts["loss"] += bs
        metrics["loss"] += (loss.detach() * accumulation_steps) * bs
        metrics_desc = ""
        for k, v in metrics.items():
            if counts[k] > 0:
                m = v / counts[k]
                metrics_desc += f", {k}: {m:.4f}" if m != 0.0 else ""
                
        loader.set_description(
                f"{'train' if subset=='train' else 'valid'}"
                + metrics_desc,
                refresh=True)



    return {
        k: v / counts[k]
        for k, v in metrics.items()
        if (counts[k] > 0 and v / counts[k] != 0.0)  # filters out metrics not updated
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-config", type=str)
    parser.add_argument('--test', default=False, action='store_true', help='Bool type')
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')

    with open(args.config) as json_file:
        config = json.load(json_file)

    seed_all(config["train"]["seed"])

    model = get_model(config).to(0)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")

    dataloaders = get_dataloaders(config)

    opt = get_optim(config, model)


    num_epochs = config["train"]["num_epochs"]
    warmup_steps = config["train"]["lr_warmup"] if "lr_warmup" in config["train"] else 0
    final_lr_ratio = config["train"]["final_lr_ratio"] if "final_lr_ratio" in config["train"] else 1.0
    use_warmup = warmup_steps > 0
    use_decay = final_lr_ratio != 1

    # Compute gamma for exponential decay (after warmup)
    total_steps = num_epochs * len(dataloaders["train"].dataset) / config["train"]["train_batch_size"] / config["train"]["accumulation_steps"]
    decay_steps = total_steps - warmup_steps
    gamma = final_lr_ratio ** (1 / decay_steps)  # So that lr decays to base_lr * final_lr_ratio

    # Learning rate schedule function
    def lr_lambda(step):
        if use_warmup and step < warmup_steps:
            return (step + 1) / warmup_steps
        elif use_decay:
            decay_step = step - warmup_steps if use_warmup else step
            return gamma ** decay_step
        else:
            return 1.0  # Fixed LR

    # Create LambdaLR scheduler
    scheduler = LambdaLR(opt, lr_lambda=lr_lambda)

    print(f"Total steps: {total_steps}")

    ema = EMA(model.parameters(), rate=config["train"]["ema_rate"]) if config["train"]["ema_rate"] > 0 else None

    wandb.init(project="stochseg", name=config["exp_name"], config=config)


    exp_name = config["exp_name"]
    exp_dir = os.path.join("exps", config["dataset"], config["exp_name"])
    config["exp_dir"] = exp_dir
    val_dir = os.path.join(exp_dir, "val")
    test_dir = os.path.join(exp_dir, "test")
    save_model_dir = os.path.join(exp_dir, "saved_models")

    metric_keys = ["dice", "hmiou", "ged", "diversity"]


    print(f"Experiment: {exp_name}")


    if not args.test:

        os.makedirs(val_dir)
        os.makedirs(save_model_dir)

        shutil.copyfile(args.config, os.path.join(exp_dir, "config.json"))

        best_scores = {}
        best_scores["dice"] = {"score": 0.0, "epoch": 0}
        best_scores["hmiou"] = {"score": 0.0, "epoch": 0}
        best_scores["ged"] = {"score": 10.0, "epoch": 0}
        best_scores["diversity"] = {"score": 0.0, "epoch": 0}

       
        val_freq = config["train"]["val_freq"]

        checkpoint_thresh = 0

        if "checkpoint_thresh" in config["train"]:
            checkpoint_thresh = config["train"]["checkpoint_thresh"]


        print("Starting Training")

        for i in range(num_epochs):
            step = int(((i+1) * ((len(dataloaders["train"].dataset) / config["train"]["train_batch_size"] / config["train"]["accumulation_steps"]))) - 1)
            model.train()
            metrics = run_epoch(i, config, model, dataloaders["train"], ema=ema, opt=opt, scheduler=scheduler, subset="train")
            wandb.log({"train_" + k: v for k, v in metrics.items()}, step=step)
            print(f"Epoch {i}")

            if (i + 1) % val_freq == 0  and i > 0:
                print("Validating")
                torch.cuda.empty_cache()
                with torch.no_grad():
                    model.eval()
                    if ema is not None:
                        ema.apply()
                    metrics = run_epoch(i, config, model,  dataloaders["val"], subset="val")
                    wandb.log({"valid_" + k: v for k, v in metrics.items()}, step=step)

                    for m in metric_keys:
                        if m in metrics:
                            better = (metrics[m] < best_scores[m]["score"] if m == "ged" else metrics[m] > best_scores[m]["score"]) and ((i + 1) >= checkpoint_thresh)
                            if better:
                                print(f"New best {m} {metrics[m]:.4f} obtained at epoch {i}")
                                best_scores[m]["score"] = metrics[m]
                                best_scores[m]["epoch"] = i
                                best_scores[m]["other_scores"] = dict()
                                for o_m in [k for k in metric_keys if k != m]:
                                    if o_m in metrics:
                                        best_scores[m]["other_scores"][o_m] = metrics[o_m]
                                torch.save(model.state_dict(), os.path.join(save_model_dir, f"checkpoint_{m}.pt"))

                    #torch.save(model.state_dict(), os.path.join(save_model_dir, f"epoch_{i}.pt"))
                    if ema is not None:
                        ema.restore()


        torch.save(model.state_dict(), os.path.join(save_model_dir, f"model_last.pt"))
        for m in best_scores:
            if m == "diversity":
                continue
            print(f"Best {m} of {best_scores[m]['score']:.4f} achieved at epoch {best_scores[m]['epoch']}")
            for o_m in best_scores[m]["other_scores"]:
                print(f"{o_m} at this checkpoint:  {best_scores[m]['other_scores'][o_m]:.4f}")
            print()
            with open(os.path.join(exp_dir, "log.txt"), "a+") as f:
                f.write(f"Best {m} of {best_scores[m]['score']:.4f} achieved at epoch {best_scores[m]['epoch']}\n")
                for o_m in best_scores[m]["other_scores"]:
                    f.write(f"{o_m} at this checkpoint:  {best_scores[m]['other_scores'][o_m]:.4f}\n")
                f.write("\n")
                

