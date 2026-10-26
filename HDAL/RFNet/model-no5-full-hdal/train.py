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

import models
from data.transforms import *                   
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from predict import AverageMeter, test_softmax
from utils import criterions
from utils.hdal_loss import HDALLoss
from utils.lr_scheduler import LR_Scheduler, MultiEpochsDataLoader
from utils.parser import setup


parser = argparse.ArgumentParser()
parser.add_argument("-batch_size", "--batch_size", default=1, type=int)
parser.add_argument("--datapath", default="../data/BraTS2021_process", type=str)
parser.add_argument("--dataname", default="BRATS2020", type=str)
parser.add_argument("--savepath", default="./output_2021_RFNet_v5_0", type=str)
parser.add_argument("--resume", default=None, type=str)
parser.add_argument("--train_resume", default=None, type=str)
parser.add_argument("--pretrain", default=None, type=str)
parser.add_argument("--lr", default=1e-4, type=float)
parser.add_argument("--weight_decay", default=1e-4, type=float)
parser.add_argument("--num_epochs", default=300, type=int)
parser.add_argument("--iter_per_epoch", default=150, type=int)
parser.add_argument("--region_fusion_start_epoch", default=100, type=int)
parser.add_argument("--seed", default=1024, type=int)
parser.add_argument("--ale_warmup_epochs", default=30, type=int)
parser.add_argument("--ale_tau", default=1.0, type=float)
parser.add_argument("--boundary_weight", default=1.0, type=float)
parser.add_argument("--grad_clip", default=12.0, type=float)
parser.add_argument("--convergence_window", default=8, type=int)
parser.add_argument("--convergence_min_delta", default=0.002, type=float)
parser.add_argument("--post_convergence_epochs", default=30, type=int)
parser.add_argument("--disable_auto_stop", action="store_true")
parser.add_argument("--best_buffer_epochs", default=30, type=int)
parser.add_argument("--manual_stop_epoch", default=None, type=int)
parser.add_argument("--num_workers", default=4, type=int)
parser.add_argument("--skip_final_test", action="store_true")

args = parser.parse_args()
setup(args, "training")

args.train_transforms = (
    "Compose([RandCrop3D((80,80,80)), RandomRotion(10), "
    "RandomIntensityChange((0.1,0.1)), RandomFlip(0), "
    "NumpyType((np.float32, np.int64)),])"
)
args.test_transforms = "Compose([NumpyType((np.float32, np.int64)),])"

ckpts = args.savepath
os.makedirs(ckpts, exist_ok=True)
metrics_dir = os.path.join(ckpts, "metrics")
curves_dir = os.path.join(ckpts, "curves")
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(curves_dir, exist_ok=True)
writer = SummaryWriter(os.path.join(args.savepath, "summary"))

masks = [[False, False, False, True], [False, True, False, False], [False, False, True, False],
         [True, False, False, False],
         [False, True, False, True], [False, True, True, False], [True, False, True, False],
         [False, False, True, True], [True, False, False, True], [True, True, False, False],
         [True, True, True, False], [True, False, True, True], [True, True, False, True],
         [False, True, True, True], [True, True, True, True]]
mask_name = ["t2", "t1c", "t1", "flair",
             "t1cet2", "t1cet1", "flairt1", "t1t2", "flairt2", "flairt1ce",
             "flairt1cet1", "flairt1t2", "flairt1cet2", "t1cet1t2",
             "flairt1cet1t2"]

ITER_FIELDS = [
    "epoch", "iter", "step", "loss_total", "loss_fuse", "loss_sep", "loss_prm",
    "grad_norm", "lr", "sigma_wt", "sigma_tc", "sigma_et",
    "lambda_ce", "lambda_dice", "lambda_boundary",
    "ce_full", "dice_full", "boundary_full",
    "ce_filtered", "dice_filtered", "boundary_filtered",
    "ce_wt_base", "ce_tc_base", "ce_et_base",
    "dice_wt_base", "dice_tc_base", "dice_et_base",
    "boundary_wt_base", "boundary_tc_base", "boundary_et_base",
]

EPOCH_FIELDS = [
    "epoch", "epoch_loss", "epoch_fuse_loss", "moving_avg_loss",
    "best_epoch_loss", "best_epoch", "lr", "epoch_time_sec",
    "sigma_wt", "sigma_tc", "sigma_et",
    "lambda_ce", "lambda_dice", "lambda_boundary",
]


def append_csv(path, fields, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer_obj = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer_obj.writeheader()
        writer_obj.writerow({k: row.get(k, "") for k in fields})


def load_epoch_history(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "epoch": int(float(row["epoch"])),
                    "epoch_loss": float(row["epoch_loss"]),
                    "best_epoch_loss": float(row["best_epoch_loss"]),
                    "best_epoch": int(float(row["best_epoch"])) if row.get("best_epoch") else None,
                })
            except Exception:
                continue
    return rows


def plot_curves(epoch_csv, iter_csv):
    try:
        if os.path.exists(epoch_csv):
            df = pd.read_csv(epoch_csv)
            if not df.empty:
                plt.figure(figsize=(10, 5))
                plt.plot(df["epoch"], df["epoch_loss"], label="epoch loss")
                plt.plot(df["epoch"], df["moving_avg_loss"], label="moving avg")
                plt.plot(df["epoch"], df["best_epoch_loss"], label="best")
                plt.xlabel("epoch")
                plt.ylabel("loss")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(curves_dir, "epoch_loss.png"), dpi=160)
                plt.close()

                plt.figure(figsize=(10, 5))
                for c in ["sigma_wt", "sigma_tc", "sigma_et"]:
                    if c in df:
                        plt.plot(df["epoch"], df[c], label=c)
                plt.xlabel("epoch")
                plt.ylabel("sigma")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(curves_dir, "subregion_sigma.png"), dpi=160)
                plt.close()

                plt.figure(figsize=(10, 5))
                for c in ["lambda_ce", "lambda_dice", "lambda_boundary"]:
                    if c in df:
                        plt.plot(df["epoch"], df[c], label=c)
                plt.xlabel("epoch")
                plt.ylabel("ALE lambda")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(curves_dir, "ale_lambdas.png"), dpi=160)
                plt.close()

        if os.path.exists(iter_csv):
            idf = pd.read_csv(iter_csv)
            if not idf.empty:
                sample = idf.tail(min(len(idf), 2500))
                plt.figure(figsize=(12, 5))
                for c in ["loss_total", "loss_fuse", "loss_sep", "loss_prm"]:
                    if c in sample:
                        plt.plot(sample["step"], sample[c], label=c, alpha=0.85)
                plt.xlabel("step")
                plt.ylabel("loss")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(curves_dir, "loss_components.png"), dpi=160)
                plt.close()

                plt.figure(figsize=(12, 5))
                if "grad_norm" in sample:
                    plt.plot(sample["step"], sample["grad_norm"], label="grad norm")
                if "lr" in sample:
                    plt.plot(sample["step"], sample["lr"], label="lr")
                plt.xlabel("step")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(curves_dir, "grad_lr.png"), dpi=160)
                plt.close()
    except Exception as exc:
        logging.info("curve plotting failed: %s", exc)


def make_hdal_regions(prob, target, num_cls):
    if num_cls == 4:
        wt_prob = prob[:, 1] + prob[:, 2] + prob[:, 3]
        tc_prob = prob[:, 1] + prob[:, 3]
        et_prob = prob[:, 3]
        wt_target = target[:, 1] + target[:, 2] + target[:, 3]
        tc_target = target[:, 1] + target[:, 3]
        et_target = target[:, 3]
    elif num_cls == 5:
        wt_prob = prob[:, 1] + prob[:, 2] + prob[:, 3] + prob[:, 4]
        tc_prob = prob[:, 1] + prob[:, 3] + prob[:, 4]
        et_prob = prob[:, 4]
        wt_target = target[:, 1] + target[:, 2] + target[:, 3] + target[:, 4]
        tc_target = target[:, 1] + target[:, 3] + target[:, 4]
        et_target = target[:, 4]
    else:
        raise ValueError(f"unsupported num_cls={num_cls}")
    regions_prob = torch.stack([wt_prob, tc_prob, et_prob], dim=1).clamp(1e-7, 1.0 - 1e-7)
    regions_target = torch.stack([wt_target, tc_target, et_target], dim=1).clamp(0, 1)
    return regions_prob, regions_target


def build_loaders(num_cls):
    if args.dataname in ["BRATS2020", "BRATS2015"]:
        train_file = "train.txt"
        test_file = "test.txt"
    elif args.dataname == "BRATS2018":
        train_file = "train3.txt"
        test_file = "test3.txt"
    else:
        raise ValueError(f"unsupported dataname={args.dataname}")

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
        num_workers=args.num_workers,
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


def build_model_and_loss(num_cls):
    model = models.Model(num_cls=num_cls)
    model = torch.nn.DataParallel(model).cuda()
    hdal_loss = HDALLoss(
        boundary_weight=args.boundary_weight,
        tau=args.ale_tau,
        ale_warmup_epochs=args.ale_warmup_epochs,
    ).cuda()
    params = [
        {"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": hdal_loss.parameters(), "lr": args.lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.Adam(params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)
    return model, hdal_loss, optimizer


def move_optimizer_state_to_cuda(optimizer):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.cuda()


def set_training_flag(model, value):
    if hasattr(model, "module"):
        model.module.is_training = value
    else:
        model.is_training = value


def save_checkpoint(epoch, model, optimizer, hdal_loss):
    state = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optim_dict": optimizer.state_dict(),
        "hdal_loss": hdal_loss.state_dict(),
    }
    torch.save(state, os.path.join(ckpts, "model_last.pth"))
    if (epoch + 1) % 50 == 0 or epoch >= (args.num_epochs - 10):
        torch.save(state, os.path.join(ckpts, f"model_{epoch + 1}.pth"))


def run_evaluation(test_loader, model):
    results = []
    test_score = AverageMeter()
    with torch.no_grad():
        logging.info("########### Start Final Evaluation ###########")
        for i, mask in enumerate(masks):
            name = mask_name[i]
            logging.info("Testing Scenario [%d/15]: %s", i + 1, name)
            scores = test_softmax(test_loader, model, dataname=args.dataname,
                                  feature_mask=mask, mask_name=name)
            test_score.update(scores)
            row = {
                "mask": name,
                "dice_whole": float(scores[0]),
                "dice_core": float(scores[1]),
                "dice_enhancing": float(scores[2]),
                "dice_enhancing_postpro": float(scores[3]),
                "hd95_whole": float(scores[4]),
                "hd95_core": float(scores[5]),
                "hd95_enhancing": float(scores[6]),
                "hd95_enhancing_postpro": float(scores[7]),
            }
            results.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(metrics_dir, f"results_{name}.csv"), index=False)

    avg = np.mean([[r["dice_whole"], r["dice_core"], r["dice_enhancing"],
                    r["dice_enhancing_postpro"], r["hd95_whole"], r["hd95_core"],
                    r["hd95_enhancing"], r["hd95_enhancing_postpro"]] for r in results], axis=0)
    results.append({
        "mask": "AVERAGE",
        "dice_whole": float(avg[0]),
        "dice_core": float(avg[1]),
        "dice_enhancing": float(avg[2]),
        "dice_enhancing_postpro": float(avg[3]),
        "hd95_whole": float(avg[4]),
        "hd95_core": float(avg[5]),
        "hd95_enhancing": float(avg[6]),
        "hd95_enhancing_postpro": float(avg[7]),
    })
    summary_path = os.path.join(metrics_dir, "summary.csv")
    pd.DataFrame(results).to_csv(summary_path, index=False, float_format="%.4f")
    pd.DataFrame(results[:-1]).to_csv(os.path.join(ckpts, "15_scenarios_result.csv"), index=False)
    logging.info("summary saved to: %s", summary_path)


def main():
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    if args.dataname in ["BRATS2020", "BRATS2018"]:
        num_cls = 4
    elif args.dataname == "BRATS2015":
        num_cls = 5
    else:
        raise ValueError(f"unsupported dataname={args.dataname}")

    logging.info(str(args))
    logging.info("RFNet v5 scratch policy: pretrain=%s train_resume=%s resume=%s",
                 args.pretrain, args.train_resume, args.resume)

    model, hdal_loss, optimizer = build_model_and_loss(num_cls)
    train_loader, test_loader = build_loaders(num_cls)
    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        if "hdal_loss" in checkpoint:
            hdal_loss.load_state_dict(checkpoint["hdal_loss"])
        run_evaluation(test_loader, model)
        return

    epoch_csv = os.path.join(metrics_dir, "epoch_metrics.csv")
    iter_csv = os.path.join(metrics_dir, "iteration_metrics.csv")
    start_epoch = 0
    history_rows = load_epoch_history(epoch_csv)
    epoch_losses = [row["epoch_loss"] for row in history_rows]
    post_fusion_start_epoch = args.region_fusion_start_epoch + 1
    best_candidates = [
        row for row in history_rows
        if row["epoch"] >= post_fusion_start_epoch
    ]
    if best_candidates:
        best_row = min(best_candidates, key=lambda row: row["epoch_loss"])
        best_epoch_loss = best_row["epoch_loss"]
        best_epoch = best_row["epoch"]
    else:
        best_epoch_loss = float("inf")
        best_epoch = 0

    if args.train_resume is not None:
        checkpoint = torch.load(args.train_resume, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optim_dict"])
        move_optimizer_state_to_cuda(optimizer)
        if "hdal_loss" in checkpoint:
            hdal_loss.load_state_dict(checkpoint["hdal_loss"])
        start_epoch = int(checkpoint["epoch"]) + 1
        logging.info("train resume epoch: %d", start_epoch)

    start = time.time()
    train_iter = iter(train_loader)
    logging.info("############# Training Start (RFNet v5 HDAL) ############")

    for epoch in range(start_epoch, args.num_epochs):
        step_lr = lr_schedule(optimizer, epoch)
        for group in optimizer.param_groups:
            group["lr"] = step_lr
        writer.add_scalar("lr", step_lr, global_step=epoch + 1)
        hdal_loss.train()
        model.train()
        set_training_flag(model, True)

        epoch_total = 0.0
        epoch_fuse = 0.0
        last_info = {}
        b = time.time()

        for i in range(args.iter_per_epoch):
            step = (i + 1) + epoch * args.iter_per_epoch
            try:
                data = next(train_iter)
            except Exception:
                train_iter = iter(train_loader)
                data = next(train_iter)

            x, target, mask = data[:3]
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)

            fuse_pred, sep_preds, prm_preds = model(x, mask)
            region_prob, region_target = make_hdal_regions(fuse_pred, target, num_cls)
            fuse_total_loss, hdal_info = hdal_loss(region_prob, region_target, epoch=epoch)

            sep_loss = x.new_tensor(0.0)
            for sep_pred in sep_preds:
                sep_loss = sep_loss + criterions.softmax_weighted_loss(sep_pred, target, num_cls=num_cls)
                sep_loss = sep_loss + criterions.dice_loss(sep_pred, target, num_cls=num_cls)

            prm_loss = x.new_tensor(0.0)
            for prm_pred in prm_preds:
                prm_loss = prm_loss + criterions.softmax_weighted_loss(prm_pred, target, num_cls=num_cls)
                prm_loss = prm_loss + criterions.dice_loss(prm_pred, target, num_cls=num_cls)

            if epoch < args.region_fusion_start_epoch:
                loss = fuse_total_loss * 0.0 + sep_loss + prm_loss
            else:
                loss = fuse_total_loss + sep_loss + prm_loss

            if not torch.isfinite(loss):
                logging.info("non-finite loss at epoch %d iter %d, skipped", epoch + 1, i + 1)
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(hdal_loss.parameters()),
                max_norm=args.grad_clip,
            )
            if not torch.isfinite(grad_norm):
                logging.info("non-finite grad at epoch %d iter %d, skipped", epoch + 1, i + 1)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()

            epoch_total += float(loss.detach().cpu())
            epoch_fuse += float(fuse_total_loss.detach().cpu())
            last_info = {k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                         for k, v in hdal_info.items()}

            writer.add_scalar("loss/total", loss.item(), global_step=step)
            writer.add_scalar("loss/fuse_hdal", fuse_total_loss.item(), global_step=step)
            writer.add_scalar("loss/sep", sep_loss.item(), global_step=step)
            writer.add_scalar("loss/prm", prm_loss.item(), global_step=step)
            writer.add_scalar("grad_norm", float(grad_norm.detach().cpu()), global_step=step)
            for key, value in last_info.items():
                writer.add_scalar(f"hdal/{key}", value, global_step=step)

            row = {
                "epoch": epoch + 1,
                "iter": i + 1,
                "step": step,
                "loss_total": loss.item(),
                "loss_fuse": fuse_total_loss.item(),
                "loss_sep": sep_loss.item(),
                "loss_prm": prm_loss.item(),
                "grad_norm": float(grad_norm.detach().cpu()),
                "lr": step_lr,
            }
            row.update(last_info)
            append_csv(iter_csv, ITER_FIELDS, row)

            logging.info(
                "Epoch %d/%d, Iter %d/%d, Loss %.4f, Fuse %.4f, Sep %.4f, Prm %.4f",
                epoch + 1, args.num_epochs, i + 1, args.iter_per_epoch,
                loss.item(), fuse_total_loss.item(), sep_loss.item(), prm_loss.item(),
            )

        epoch_loss = epoch_total / max(1, args.iter_per_epoch)
        epoch_fuse_loss = epoch_fuse / max(1, args.iter_per_epoch)
        epoch_losses.append(epoch_loss)
        if (epoch + 1) >= post_fusion_start_epoch and epoch_loss < best_epoch_loss:
            best_epoch_loss = epoch_loss
            best_epoch = epoch + 1

        window = epoch_losses[-args.convergence_window:]
        moving_avg = float(np.mean(window))
        epoch_time = time.time() - b
        epoch_row = {
            "epoch": epoch + 1,
            "epoch_loss": epoch_loss,
            "epoch_fuse_loss": epoch_fuse_loss,
            "moving_avg_loss": moving_avg,
            "best_epoch_loss": best_epoch_loss,
            "best_epoch": best_epoch,
            "lr": step_lr,
            "epoch_time_sec": epoch_time,
        }
        epoch_row.update({k: last_info.get(k, "") for k in
                          ["sigma_wt", "sigma_tc", "sigma_et",
                           "lambda_ce", "lambda_dice", "lambda_boundary"]})
        append_csv(epoch_csv, EPOCH_FIELDS, epoch_row)
        save_checkpoint(epoch, model, optimizer, hdal_loss)
        plot_curves(epoch_csv, iter_csv)

        state = {
            "epoch": epoch + 1,
            "epoch_loss": epoch_loss,
            "moving_avg_loss": moving_avg,
            "best_epoch_loss": best_epoch_loss,
            "best_epoch": best_epoch,
            "post_convergence_epochs": args.post_convergence_epochs,
        }
        with open(os.path.join(metrics_dir, "convergence_state.json"), "w") as f:
            json.dump(state, f, indent=2)

        logging.info(
            "Epoch Time: %.2fs, epoch_loss: %.6f, best_epoch: %d, best_loss: %.6f",
            epoch_time, epoch_loss, best_epoch, best_epoch_loss,
        )

        should_stop = False
        min_stop_epoch = post_fusion_start_epoch + args.post_convergence_epochs
        if args.manual_stop_epoch is not None and (epoch + 1) >= args.manual_stop_epoch:
            should_stop = True
        if not args.disable_auto_stop and len(epoch_losses) >= args.convergence_window + args.post_convergence_epochs:
            previous = epoch_losses[-args.convergence_window - args.post_convergence_epochs:-args.post_convergence_epochs]
            recent = epoch_losses[-args.convergence_window:]
            if np.mean(previous) - np.mean(recent) < args.convergence_min_delta:
                if (epoch + 1) >= max(best_epoch + args.post_convergence_epochs, min_stop_epoch):
                    should_stop = True
        if args.best_buffer_epochs is not None and best_epoch > 0:
            if (epoch + 1) >= max(best_epoch + args.best_buffer_epochs, min_stop_epoch):
                should_stop = True

        if should_stop:
            logging.info("Stopping at epoch %d after monitored convergence/best buffer.", epoch + 1)
            break

    logging.info("total time: %.4f hours", (time.time() - start) / 3600)
    if not args.skip_final_test:
        run_evaluation(test_loader, model)
    writer.close()


if __name__ == "__main__":
    main()
