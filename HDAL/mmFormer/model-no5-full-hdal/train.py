# coding=utf-8
import argparse
import csv
import json
import logging
import os
import random
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import mmformer
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from data.transforms import *
from predict import AverageMeter, test_softmax
from utils import criterions
from utils.hdal_loss import HDALLoss
from utils.lr_scheduler import LR_Scheduler, MultiEpochsDataLoader
from utils.parser import setup


MASKS = [
    [False, False, False, True], [False, True, False, False],
    [False, False, True, False], [True, False, False, False],
    [False, True, False, True], [False, True, True, False],
    [True, False, True, False], [False, False, True, True],
    [True, False, False, True], [True, True, False, False],
    [True, True, True, False], [True, False, True, True],
    [True, True, False, True], [False, True, True, True],
    [True, True, True, True],
]
MASK_NAMES = [
    "t2", "t1c", "t1", "flair",
    "t1cet2", "t1cet1", "flairt1", "t1t2", "flairt2", "flairt1ce",
    "flairt1cet1", "flairt1t2", "flairt1cet2", "t1cet1t2",
    "flairt1cet1t2",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-batch_size", "--batch_size", default=1, type=int)
    parser.add_argument("--datapath", default="../BraTS2018_Processed", type=str)
    parser.add_argument("--dataname", default="BRATS2018", type=str)
    parser.add_argument("--savepath", default="./output_v5", type=str)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--init_model", default=None, type=str)
    parser.add_argument("--lr", default=5e-5, type=float)
    parser.add_argument("--hdal_lr", default=2e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--num_epochs", default=260, type=int)
    parser.add_argument("--iter_per_epoch", default=0, type=int)
    parser.add_argument("--region_fusion_start_epoch", default=0, type=int)
    parser.add_argument("--ale_warmup_epochs", default=30, type=int)
    parser.add_argument("--min_epochs", default=50, type=int)
    parser.add_argument("--convergence_patience", default=12, type=int)
    parser.add_argument("--convergence_min_delta", default=1e-3, type=float)
    parser.add_argument("--extra_epochs_after_converged", default=30, type=int)
    parser.add_argument("--grad_clip", default=5.0, type=float)
    parser.add_argument("--hdal_grad_clip", default=1.0, type=float)
    parser.add_argument("--log_interval", default=10, type=int)
    parser.add_argument("--plot_every", default=5, type=int)
    parser.add_argument("--save_every", default=10, type=int)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--seed", default=1024, type=int)
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def aux_loss(pred, target_onehot, num_cls):
    return (
        criterions.softmax_weighted_loss(pred, target_onehot, num_cls=num_cls)
        + criterions.dice_loss(pred, target_onehot, num_cls=num_cls)
    )


def safe_float(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().float().mean().item()
    try:
        return float(value)
    except Exception:
        return float("nan")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ConvergenceMonitor:
    def __init__(self, min_epochs, patience, min_delta, extra_epochs):
        self.min_epochs = min_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.extra_epochs = extra_epochs
        self.best = float("inf")
        self.best_epoch = 0
        self.no_improve = 0
        self.converged_epoch = None
        self.stop_epoch = None

    def update(self, epoch_number, objective):
        improved = objective < self.best - self.min_delta
        if improved:
            self.best = objective
            self.best_epoch = epoch_number
            self.no_improve = 0
            if self.converged_epoch is not None:
                self.stop_epoch = epoch_number + self.extra_epochs
        else:
            self.no_improve += 1

        if (
            self.converged_epoch is None
            and epoch_number >= self.min_epochs
            and self.no_improve >= self.patience
        ):
            self.converged_epoch = epoch_number
            self.stop_epoch = epoch_number + self.extra_epochs
        return improved

    @property
    def should_stop(self):
        return self.stop_epoch is not None


def plot_training_curves(savepath):
    savepath = Path(savepath)
    step_csv = savepath / "training_steps.csv"
    epoch_csv = savepath / "training_epochs.csv"
    if not step_csv.exists() or not epoch_csv.exists():
        return

    steps = pd.read_csv(step_csv)
    epochs = pd.read_csv(epoch_csv)
    if steps.empty or epochs.empty:
        return

    def save_plot(fig, name):
        fig.tight_layout()
        fig.savefig(savepath / name, dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for col in ["loss_total", "loss_fuse", "loss_sep", "loss_prm"]:
        if col in steps:
            ax.plot(steps["step"], steps[col], label=col)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, "curve_loss_steps.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    for col in ["lambda_ce", "lambda_dice", "lambda_boundary"]:
        if col in steps:
            ax.plot(steps["step"], steps[col], label=col)
    ax.set_xlabel("step")
    ax.set_ylabel("ALE lambda")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    save_plot(fig, "curve_hdal_lambdas.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    for col in ["sigma_cls1", "sigma_cls2", "sigma_cls3", "precision_cls1", "precision_cls2", "precision_cls3"]:
        if col in steps:
            ax.plot(steps["step"], steps[col], label=col)
    ax.set_xlabel("step")
    ax.set_ylabel("sigma / precision")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    save_plot(fig, "curve_hdal_sigma_precision.png")

    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax1.plot(epochs["epoch"], epochs["epoch_loss"], label="epoch_loss", color="tab:blue")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("epoch loss")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(epochs["epoch"], epochs["lr"], label="lr", color="tab:orange")
    ax2.plot(epochs["epoch"], epochs["hdal_lr"], label="hdal_lr", color="tab:green")
    ax2.set_ylabel("learning rate")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2)
    save_plot(fig, "curve_epoch_loss_lr.png")


def infer_num_cls(dataname):
    if dataname in ["BRATS2021", "BRATS2020", "BRATS2018"]:
        return 4
    if dataname == "BRATS2015":
        return 5
    raise ValueError(f"Unsupported dataset: {dataname}")


def build_loaders(args, num_cls):
    if args.dataname in ["BRATS2020", "BRATS2015"]:
        train_file, test_file = "train.txt", "test.txt"
    else:
        train_file, test_file = "train3.txt", "test3.txt"

    args.train_transforms = (
        "Compose([RandCrop3D((128,128,128)), RandomRotion(10), "
        "RandomIntensityChange((0.1,0.1)), RandomFlip(0), "
        "NumpyType((np.float32, np.int64)),])"
    )
    args.test_transforms = "Compose([NumpyType((np.float32, np.int64)),])"

    train_set = Brats_loadall_nii(
        transforms=args.train_transforms,
        root=args.datapath,
        num_cls=num_cls,
        train_file=train_file,
    )
    test_set = Brats_loadall_test_nii(
        transforms=args.test_transforms,
        root=args.datapath,
        test_file=test_file,
    )
    train_loader = MultiEpochsDataLoader(
        dataset=train_set,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=True,
        shuffle=True,
        worker_init_fn=init_fn,
    )
    test_loader = MultiEpochsDataLoader(
        dataset=test_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    return train_loader, test_loader


def load_checkpoint(path, model, hdal_loss=None, optimizer=None, load_optimizer=False):
    ckpt = torch.load(path, map_location="cuda")
    model.load_state_dict(ckpt["state_dict"])
    if hdal_loss is not None and "hdal_loss" in ckpt:
        hdal_loss.load_state_dict(ckpt["hdal_loss"], strict=False)
    if load_optimizer and optimizer is not None and "optim_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optim_dict"])
    return ckpt


def save_checkpoint(path, epoch, model, optimizer, hdal_loss, args, monitor):
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optim_dict": optimizer.state_dict(),
            "hdal_loss": hdal_loss.state_dict(),
            "args": vars(args),
            "convergence": {
                "best": monitor.best,
                "best_epoch": monitor.best_epoch,
                "no_improve": monitor.no_improve,
                "converged_epoch": monitor.converged_epoch,
                "stop_epoch": monitor.stop_epoch,
            },
        },
        path,
    )


def evaluate_all_masks(test_loader, model, args):
    dice_meter = AverageMeter()
    list_d_w, list_d_c, list_d_e = [], [], []
    list_h_w, list_h_c, list_h_e = [], [], []

    logging.info("########### test set evaluation ###########")
    for i, mask in enumerate(MASKS):
        logging.info("Mask: %s", MASK_NAMES[i])
        dice, hd95 = test_softmax(test_loader, model, dataname=args.dataname, feature_mask=mask)
        dice = np.array(dice)
        hd95 = np.array(hd95)
        list_d_w.append(float(dice[0]))
        list_d_c.append(float(dice[1]))
        list_d_e.append(float(dice[2]))
        list_h_w.append(float(hd95[0]))
        list_h_c.append(float(hd95[1]))
        list_h_e.append(float(hd95[2]))
        dice_meter.update(dice)
        logging.info(
            "  Dice Whole=%.4f Core=%.4f Enh=%.4f | HD95 Whole=%.4f Core=%.4f Enh=%.4f",
            dice[0], dice[1], dice[2], hd95[0], hd95[1], hd95[2],
        )

    df = pd.DataFrame(
        {
            "Mask": MASK_NAMES,
            "Dice_Whole": list_d_w,
            "Dice_Core": list_d_c,
            "Dice_Enh": list_d_e,
            "HD95_Whole": list_h_w,
            "HD95_Core": list_h_c,
            "HD95_Enh": list_h_e,
        }
    )
    out_csv = Path(args.savepath) / "test_results.csv"
    df.to_csv(out_csv, index=False)
    logging.info("CSV saved: %s", out_csv)

    for tag, cols, ylabel in [
        ("dice", ["Dice_Whole", "Dice_Core", "Dice_Enh"], "Dice Score"),
        ("hd95", ["HD95_Whole", "HD95_Core", "HD95_Enh"], "HD95 (mm)"),
    ]:
        fig, ax = plt.subplots(figsize=(15, 8))
        x = np.arange(len(MASK_NAMES))
        width = 0.25
        ax.bar(x - width, df[cols[0]], width, label="Whole Tumor")
        ax.bar(x, df[cols[1]], width, label="Tumor Core")
        ax.bar(x + width, df[cols[2]], width, label="Enhancing Tumor")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(MASK_NAMES, rotation=45, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(loc="best")
        if tag == "dice":
            ax.set_ylim(0, 1.05)
        fig.tight_layout()
        fig.savefig(Path(args.savepath) / f"result_{tag}.png", dpi=180)
        plt.close(fig)

    logging.info(
        "Average Dice: Whole=%.4f Core=%.4f Enh=%.4f",
        dice_meter.avg[0], dice_meter.avg[1], dice_meter.avg[2],
    )


def main():
    args = parse_args()
    os.makedirs(args.savepath, exist_ok=True)
    setup(args, "training")
    set_seed(args.seed)
    logging.info("Args: %s", json.dumps(vars(args), indent=2, sort_keys=True))

    num_cls = infer_num_cls(args.dataname)
    model = mmformer.Model(num_cls=num_cls)
    model = torch.nn.DataParallel(model).cuda()
    hdal_loss = HDALLoss(
        region_channels=range(1, num_cls),
        include_boundary=True,
        use_ale=True,
        boundary_weight=1.0,
        tau=1.0,
        ale_warmup_epochs=args.ale_warmup_epochs,
    ).cuda()

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)
    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": hdal_loss.parameters(), "lr": args.hdal_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        amsgrad=True,
    )
    writer = SummaryWriter(os.path.join(args.savepath, "summary"))

    start_epoch = 0
    loaded_convergence = None
    if args.resume:
        logging.info("Loading resume checkpoint: %s", args.resume)
        ckpt = load_checkpoint(args.resume, model, hdal_loss, optimizer, load_optimizer=True)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        loaded_convergence = ckpt.get("convergence")
    elif args.init_model:
        logging.info("Initializing from checkpoint without optimizer: %s", args.init_model)
        load_checkpoint(args.init_model, model, hdal_loss, optimizer, load_optimizer=False)

    train_loader, test_loader = build_loaders(args, num_cls)
    full_iter_per_epoch = len(train_loader)
    iter_per_epoch = full_iter_per_epoch if args.iter_per_epoch <= 0 else min(args.iter_per_epoch, full_iter_per_epoch)
    logging.info("Trainable parameters: %d", count_parameters(model) + count_parameters(hdal_loss))
    logging.info("Iterations per epoch: %d (loader length=%d)", iter_per_epoch, full_iter_per_epoch)

    train_iter = iter(train_loader)
    monitor = ConvergenceMonitor(
        args.min_epochs,
        args.convergence_patience,
        args.convergence_min_delta,
        args.extra_epochs_after_converged,
    )
    if loaded_convergence:
        monitor.best = float(loaded_convergence.get("best", monitor.best))
        monitor.best_epoch = int(loaded_convergence.get("best_epoch", monitor.best_epoch))
        monitor.no_improve = int(loaded_convergence.get("no_improve", monitor.no_improve))
        monitor.converged_epoch = loaded_convergence.get("converged_epoch")
        monitor.stop_epoch = loaded_convergence.get("stop_epoch")
        if monitor.converged_epoch is not None and monitor.best_epoch:
            monitor.stop_epoch = max(
                int(monitor.stop_epoch or 0),
                monitor.best_epoch + monitor.extra_epochs,
            )
    bad_steps = 0
    start_time = time.time()

    logging.info("############# training #############")
    for epoch in range(start_epoch, args.num_epochs):
        epoch_number = epoch + 1
        step_lr = lr_schedule(optimizer, epoch)
        optimizer.param_groups[1]["lr"] = min(args.hdal_lr, step_lr)
        writer.add_scalar("lr/model", step_lr, global_step=epoch_number)
        writer.add_scalar("lr/hdal", optimizer.param_groups[1]["lr"], global_step=epoch_number)

        t0 = time.time()
        running = {"loss": 0.0, "fuse": 0.0, "sep": 0.0, "prm": 0.0}
        valid_steps = 0
        last_info = None

        model.train()
        hdal_loss.train()
        for i in range(iter_per_epoch):
            global_step = epoch * iter_per_epoch + i + 1
            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                data = next(train_iter)

            x, target, mask = data[:3]
            x = x.cuda(non_blocking=True)
            target = target.float().cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)

            model.module.is_training = True
            fuse_pred, sep_preds, prm_preds = model(x, mask)
            fuse_loss, hdal_info = hdal_loss(fuse_pred, target, epoch=epoch)

            sep_loss = torch.zeros(1, device="cuda")
            for sp in sep_preds:
                sep_loss = sep_loss + aux_loss(sp, target, num_cls)

            prm_loss = torch.zeros(1, device="cuda")
            for pp in prm_preds:
                prm_loss = prm_loss + aux_loss(pp, target, num_cls)

            if epoch < args.region_fusion_start_epoch:
                loss = sep_loss + 0.125 * prm_loss
            else:
                loss = fuse_loss + sep_loss + 0.125 * prm_loss

            if not torch.isfinite(loss):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                logging.error("Non-finite loss at epoch=%d iter=%d; skipped step.", epoch_number, i + 1)
                if bad_steps >= 5:
                    raise RuntimeError("Too many non-finite loss steps; stopping to protect the run.")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            model_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            hdal_grad_norm = torch.nn.utils.clip_grad_norm_(hdal_loss.parameters(), max_norm=args.hdal_grad_clip)
            optimizer.step()

            valid_steps += 1
            running["loss"] += loss.item()
            running["fuse"] += fuse_loss.item()
            running["sep"] += sep_loss.item()
            running["prm"] += prm_loss.item()
            last_info = hdal_info

            writer.add_scalar("loss/total", loss.item(), global_step)
            writer.add_scalar("loss/fuse", fuse_loss.item(), global_step)
            writer.add_scalar("loss/sep", sep_loss.item(), global_step)
            writer.add_scalar("loss/prm", prm_loss.item(), global_step)
            for key, value in hdal_info.items():
                if key.startswith("hdal/") and key not in ["hdal/sigma", "hdal/precision"]:
                    writer.add_scalar(key, safe_float(value), global_step)
            for idx, channel in enumerate(range(1, num_cls)):
                writer.add_scalar(f"hdal/sigma_cls{channel}", hdal_info["hdal/sigma"][idx].item(), global_step)
                writer.add_scalar(f"hdal/precision_cls{channel}", hdal_info["hdal/precision"][idx].item(), global_step)

            if (i + 1) % args.log_interval == 0 or i + 1 == iter_per_epoch:
                row = {
                    "epoch": epoch_number,
                    "iter": i + 1,
                    "step": global_step,
                    "lr": step_lr,
                    "hdal_lr": optimizer.param_groups[1]["lr"],
                    "loss_total": loss.item(),
                    "loss_fuse": fuse_loss.item(),
                    "loss_sep": sep_loss.item(),
                    "loss_prm": prm_loss.item(),
                    "grad_model": safe_float(model_grad_norm),
                    "grad_hdal": safe_float(hdal_grad_norm),
                    "lambda_ce": safe_float(hdal_info.get("hdal/lambda_ce")),
                    "lambda_dice": safe_float(hdal_info.get("hdal/lambda_dice")),
                    "lambda_boundary": safe_float(hdal_info.get("hdal/lambda_boundary")),
                    "sigma_cls1": hdal_info["hdal/sigma"][0].item(),
                    "sigma_cls2": hdal_info["hdal/sigma"][1].item(),
                    "sigma_cls3": hdal_info["hdal/sigma"][2].item(),
                    "precision_cls1": hdal_info["hdal/precision"][0].item(),
                    "precision_cls2": hdal_info["hdal/precision"][1].item(),
                    "precision_cls3": hdal_info["hdal/precision"][2].item(),
                    "hdal_ce": safe_float(hdal_info.get("hdal/ce")),
                    "hdal_dice": safe_float(hdal_info.get("hdal/dice")),
                    "hdal_boundary": safe_float(hdal_info.get("hdal/boundary")),
                    "hdal_ce_filtered": safe_float(hdal_info.get("hdal/ce_filtered")),
                    "hdal_dice_filtered": safe_float(hdal_info.get("hdal/dice_filtered")),
                    "hdal_boundary_filtered": safe_float(hdal_info.get("hdal/boundary_filtered")),
                }
                append_csv(Path(args.savepath) / "training_steps.csv", row)
                logging.info(
                    "Epoch [%d/%d] Iter [%d/%d] Loss %.4f "
                    "(fuse=%.4f sep=%.4f prm=%.4f) "
                    "lambda=(ce %.3f dice %.3f boundary %.3f) sigma=%s",
                    epoch_number,
                    args.num_epochs,
                    i + 1,
                    iter_per_epoch,
                    loss.item(),
                    fuse_loss.item(),
                    sep_loss.item(),
                    prm_loss.item(),
                    row["lambda_ce"],
                    row["lambda_dice"],
                    row["lambda_boundary"],
                    np.array([row["sigma_cls1"], row["sigma_cls2"], row["sigma_cls3"]]).round(3),
                )

        if valid_steps == 0:
            raise RuntimeError("No valid optimization step was completed in this epoch.")

        epoch_loss = running["loss"] / valid_steps
        improved = monitor.update(epoch_number, epoch_loss)
        epoch_row = {
            "epoch": epoch_number,
            "epoch_loss": epoch_loss,
            "epoch_fuse": running["fuse"] / valid_steps,
            "epoch_sep": running["sep"] / valid_steps,
            "epoch_prm": running["prm"] / valid_steps,
            "lr": step_lr,
            "hdal_lr": optimizer.param_groups[1]["lr"],
            "time_sec": time.time() - t0,
            "best_loss": monitor.best,
            "best_epoch": monitor.best_epoch,
            "no_improve": monitor.no_improve,
            "converged_epoch": monitor.converged_epoch or "",
            "stop_epoch": monitor.stop_epoch or "",
            "improved": int(improved),
        }
        if last_info is not None:
            for idx, channel in enumerate(range(1, num_cls)):
                epoch_row[f"sigma_cls{channel}"] = last_info["hdal/sigma"][idx].item()
                epoch_row[f"precision_cls{channel}"] = last_info["hdal/precision"][idx].item()
            for key in ["ce", "dice", "boundary", "ce_filtered", "dice_filtered", "boundary_filtered", "lambda_ce", "lambda_dice", "lambda_boundary"]:
                epoch_row[key] = safe_float(last_info.get(f"hdal/{key}"))
        append_csv(Path(args.savepath) / "training_epochs.csv", epoch_row)

        logging.info(
            "Epoch %d done in %.1fs | epoch_loss=%.5f | best=%.5f @%d | no_improve=%d | stop_epoch=%s",
            epoch_number,
            epoch_row["time_sec"],
            epoch_loss,
            monitor.best,
            monitor.best_epoch,
            monitor.no_improve,
            monitor.stop_epoch,
        )

        save_checkpoint(Path(args.savepath) / "model_last.pth", epoch, model, optimizer, hdal_loss, args, monitor)
        if improved:
            save_checkpoint(Path(args.savepath) / "model_best_loss.pth", epoch, model, optimizer, hdal_loss, args, monitor)
        if epoch_number % args.save_every == 0 or monitor.stop_epoch == epoch_number:
            save_checkpoint(Path(args.savepath) / f"model_{epoch_number}.pth", epoch, model, optimizer, hdal_loss, args, monitor)
        if epoch_number % args.plot_every == 0:
            plot_training_curves(args.savepath)

        if monitor.converged_epoch == epoch_number:
            logging.info(
                "Convergence detected at epoch %d; will continue for %d extra epochs and stop at epoch %d.",
                epoch_number,
                args.extra_epochs_after_converged,
                monitor.stop_epoch,
            )
        if monitor.should_stop and epoch_number >= monitor.stop_epoch:
            logging.info("Stopping after convergence tail at epoch %d.", epoch_number)
            break

    plot_training_curves(args.savepath)
    logging.info("Total training time: %.4f h", (time.time() - start_time) / 3600.0)

    if not args.skip_test:
        model.eval()
        with torch.no_grad():
            evaluate_all_masks(test_loader, model, args)
    writer.close()
    logging.info("Done.")


if __name__ == "__main__":
    main()
