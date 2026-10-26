#!/usr/bin/env python3
                 
import argparse
import csv
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import yaml

from data import make_data_loaders
from evaluation import eval_metrics, evaluate_and_save, regions_to_label
from losses import LearnableLossWrapper, bce_loss, get_losses
from missing_modality_utils import apply_missing_mask, combo_name, random_missing_combo
from models import build_model
from models.discriminator import get_style_discriminator
from solver.build import PolyLR
from utils import init_env


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config.yml")
    parser.add_argument("--savepath", default="./results/brats2018_v5_0")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--train_resume", default=None)
    parser.add_argument("--ale_warmup_epochs", type=int, default=30)
    parser.add_argument("--ale_tau", type=float, default=1.0)
    parser.add_argument("--boundary_weight", type=float, default=1.0)
    parser.add_argument("--boundary_downsample", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=12.0)
    parser.add_argument("--convergence_min_delta", type=float, default=0.001)
    parser.add_argument("--post_convergence_epochs", type=int, default=30)
    parser.add_argument("--min_epochs", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--skip_final_test", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    return parser.parse_args()


def setup_csv(path, header):
    exists = os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if not exists:
        writer.writerow(header)
        f.flush()
    return f, writer


def tensor_float(value):
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def measure_scores(batch_pred, batch_y):
    pred = regions_to_label(batch_pred)
    gt = regions_to_label(batch_y)
    return eval_metrics(gt, pred)


def save_checkpoint(path, epoch, model_full, model_missing, d_style, optimizer, optimizer_d_style, wrapper, best_score):
    state = {
        "model_full": model_full.state_dict(),
        "model_missing": model_missing.state_dict(),
        "d_style": d_style.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_d_style": optimizer_d_style.state_dict(),
        "epochs": epoch,
        "loss_wrapper_dice": wrapper.state_dict(),
        "best_score": best_score,
    }
    torch.save(state, path)


def load_checkpoint(path, model_full, model_missing, d_style, optimizer, optimizer_d_style, wrapper):
    checkpoint = torch.load(path, map_location="cuda")
    model_full.load_state_dict(checkpoint["model_full"])
    model_missing.load_state_dict(checkpoint["model_missing"])
    d_style.load_state_dict(checkpoint["d_style"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "optimizer_d_style" in checkpoint:
        optimizer_d_style.load_state_dict(checkpoint["optimizer_d_style"])
    if "loss_wrapper_dice" in checkpoint:
        wrapper.load_state_dict(checkpoint["loss_wrapper_dice"])
    return int(checkpoint.get("epochs", -1)) + 1, float(checkpoint.get("best_score", -1.0))


def plot_curves(savepath):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    metrics_dir = os.path.join(savepath, "metrics")
    curves_dir = os.path.join(savepath, "curves")
    os.makedirs(curves_dir, exist_ok=True)
    epoch_csv = os.path.join(metrics_dir, "epoch_metrics.csv")
    if not os.path.exists(epoch_csv):
        return

    rows = []
    with open(epoch_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return

    epochs = [int(r["epoch"]) for r in rows]
    def series(key):
        return [float(r[key]) for r in rows]

    plt.figure()
    plt.plot(epochs, series("train_loss"), label="train_loss")
    plt.plot(epochs, series("val_miss_dice_mean"), label="val_miss_dice_mean")
    plt.legend()
    plt.xlabel("epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(curves_dir, "loss_and_val_dice.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, series("sigma_wt"), label="sigma_wt")
    plt.plot(epochs, series("sigma_tc"), label="sigma_tc")
    plt.plot(epochs, series("sigma_et"), label="sigma_et")
    plt.legend()
    plt.xlabel("epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(curves_dir, "subregion_sigma.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, series("lambda_miss_ce"), label="lambda_miss_ce")
    plt.plot(epochs, series("lambda_miss_dice"), label="lambda_miss_dice")
    plt.plot(epochs, series("lambda_miss_boundary"), label="lambda_miss_boundary")
    plt.legend()
    plt.xlabel("epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(curves_dir, "ale_lambdas.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, series("lr"), label="lr")
    plt.plot(epochs, series("grad_norm"), label="grad_norm")
    plt.legend()
    plt.xlabel("epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(curves_dir, "grad_lr.png"), dpi=160)
    plt.close()


def main():
    args = parse_args()
    config = yaml.load(open(args.config), Loader=yaml.FullLoader)
    config["epochs"] = int(args.epochs)
    config["ale_warmup_epochs"] = int(args.ale_warmup_epochs)
    config["ale_tau"] = float(args.ale_tau)
    config["boundary_weight"] = float(args.boundary_weight)
    config["boundary_downsample"] = int(args.boundary_downsample)
    config["num_workers"] = int(args.num_workers)
    if args.lr is not None:
        config["lr"] = float(args.lr)

    os.makedirs(args.savepath, exist_ok=True)
    metrics_dir = os.path.join(args.savepath, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    init_env(args.gpu)
    loaders = make_data_loaders(config)
    model_full, model_missing = build_model(inp_shape=tuple(config.get("inputshape", [160, 192, 128])))
    model_full = model_full.cuda()
    model_missing = model_missing.cuda()
    d_style = get_style_discriminator(num_classes=128).cuda()
    wrapper = LearnableLossWrapper(task_num=3).cuda()

    lr = float(config["lr"])
    optimizer = torch.optim.Adam(
        list(model_full.parameters()) + list(model_missing.parameters()) + list(wrapper.parameters()),
        lr=lr,
        weight_decay=float(config["weight_decay"]),
    )
    optimizer_d_style = torch.optim.Adam(d_style.parameters(), lr=lr, betas=(0.9, 0.99))
    scheduler = PolyLR(optimizer, max_epoch=int(config["epochs"]), power=float(config["power"]))
    losses = get_losses(config)

    print(f"Scratch policy: train_resume={args.train_resume}; no v4 checkpoint is used unless explicitly passed here.")
    start_epoch = 0
    best_score = -1.0
    if args.train_resume:
        start_epoch, best_score = load_checkpoint(
            args.train_resume, model_full, model_missing, d_style, optimizer, optimizer_d_style, wrapper
        )
        print(f"Resumed from v5 checkpoint {args.train_resume}, start_epoch={start_epoch + 1}, best_score={best_score:.6f}")

    iter_f, iter_writer = setup_csv(
        os.path.join(metrics_dir, "iteration_metrics.csv"),
        [
            "epoch",
            "iter",
            "phase",
            "combo",
            "loss",
            "seg_full",
            "seg_miss",
            "consistency",
            "content",
            "style",
            "lambda_miss_ce",
            "lambda_miss_dice",
            "lambda_miss_boundary",
            "grad_norm",
            "lr",
        ],
    )
    epoch_f, epoch_writer = setup_csv(
        os.path.join(metrics_dir, "epoch_metrics.csv"),
        [
            "epoch",
            "train_loss",
            "val_full_dice_mean",
            "val_miss_dice_mean",
            "val_full_hd95_mean",
            "val_miss_hd95_mean",
            "best_score",
            "best_epoch",
            "lr",
            "epoch_time_sec",
            "sigma_wt",
            "sigma_tc",
            "sigma_et",
            "lambda_miss_ce",
            "lambda_miss_dice",
            "lambda_miss_boundary",
            "grad_norm",
        ],
    )

    best_epoch = start_epoch
    if start_epoch > 0:
        epoch_csv = os.path.join(metrics_dir, "epoch_metrics.csv")
        try:
            with open(epoch_csv, newline="", encoding="utf-8") as f:
                prior = list(csv.DictReader(f))
                if prior:
                    best_epoch = int(prior[-1].get("best_epoch", best_epoch))
        except Exception:
            pass

    for epoch in range(start_epoch, int(config["epochs"])):
        tic = time.time()
        scheduler.step()
        train_loss = 0.0
        last_detail = {}
        last_grad_norm = 0.0

        model_full.train()
        model_missing.train()
        wrapper.train()
        d_style.train()

        for batch_id, (batch_x, batch_y) in enumerate(loaders["train"]):
            if args.max_train_batches and batch_id >= args.max_train_batches:
                break
            batch_x = batch_x.cuda(non_blocking=True)
            batch_y = batch_y.cuda(non_blocking=True)
            kept = random_missing_combo(exclude_full=True)
            batch_x_missing = apply_missing_mask(batch_x, kept)

            seg_f, style_f, content_f = model_full(batch_x)
            seg_m, style_m, content_m = model_missing(batch_x_missing)
            loss_dict = losses["co_loss"](
                config,
                seg_f,
                content_f,
                batch_y,
                seg_m,
                content_m,
                style_f,
                style_m,
                epoch,
                wrapper,
                wrapper,
                wrapper,
            )
            loss = loss_dict["loss_Co"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, iter {batch_id + 1}: {loss.item()}")

            optimizer.zero_grad()
            optimizer_d_style.zero_grad()
            for param in d_style.parameters():
                param.requires_grad = False
            loss.backward(retain_graph=True)
            adv_loss = bce_loss(d_style(style_m), 0) * 0.0002
            adv_loss.backward()
            for param in d_style.parameters():
                param.requires_grad = True
            bce_loss(d_style(style_f.detach()), 0).backward()
            bce_loss(d_style(style_m.detach()), 1).backward()

            params = list(model_full.parameters()) + list(model_missing.parameters()) + list(wrapper.parameters())
            last_grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            if not np.isfinite(last_grad_norm):
                raise RuntimeError(f"Non-finite grad norm at epoch {epoch + 1}, iter {batch_id + 1}")

            optimizer.step()
            optimizer_d_style.step()

            train_loss += tensor_float(loss)
            last_detail = loss_dict
            lr_now = optimizer.param_groups[0]["lr"]
            iter_writer.writerow(
                [
                    epoch + 1,
                    batch_id + 1,
                    "train",
                    combo_name(kept),
                    f"{tensor_float(loss):.6f}",
                    f"{tensor_float(loss_dict['seg_loss_full']):.6f}",
                    f"{tensor_float(loss_dict['seg_loss_miss']):.6f}",
                    f"{tensor_float(loss_dict['consistency_loss']):.6f}",
                    f"{tensor_float(loss_dict['content_loss']):.6f}",
                    f"{tensor_float(loss_dict['style_loss']):.6f}",
                    f"{tensor_float(loss_dict['miss_lambda_ce']):.6f}",
                    f"{tensor_float(loss_dict['miss_lambda_dice']):.6f}",
                    f"{tensor_float(loss_dict['miss_lambda_boundary']):.6f}",
                    f"{last_grad_norm:.6f}",
                    f"{lr_now:.8f}",
                ]
            )
            if (batch_id + 1) % 20 == 0:
                iter_f.flush()
                print(
                    f"Epoch {epoch + 1}/{config['epochs']} Iter {batch_id + 1}/{len(loaders['train'])} "
                    f"Loss {train_loss / (batch_id + 1):.4f} combo {combo_name(kept)}"
                )

        n_train = min(len(loaders["train"]), args.max_train_batches or len(loaders["train"]))
        train_loss_avg = train_loss / max(1, n_train)

        model_full.eval()
        model_missing.eval()
        wrapper.eval()
        full_dice_sum = np.zeros(3)
        miss_dice_sum = np.zeros(3)
        full_hd95_sum = np.zeros(3)
        miss_hd95_sum = np.zeros(3)
        eval_count = 0
        with torch.no_grad():
            for batch_id, (batch_x, batch_y) in enumerate(loaders["eval"]):
                if args.max_eval_batches and batch_id >= args.max_eval_batches:
                    break
                batch_x = batch_x.cuda(non_blocking=True)
                batch_y = batch_y.cuda(non_blocking=True)
                kept = random_missing_combo(exclude_full=True)
                seg_f, _, _ = model_full(batch_x)
                seg_m, _, _ = model_missing(apply_missing_mask(batch_x, kept))
                dice_f, hd95_f = measure_scores(seg_f, batch_y)
                dice_m, hd95_m = measure_scores(seg_m, batch_y)
                full_dice_sum += np.array(dice_f)
                full_hd95_sum += np.array(hd95_f)
                miss_dice_sum += np.array(dice_m)
                miss_hd95_sum += np.array(hd95_m)
                eval_count += 1

        full_dice_avg = full_dice_sum / max(1, eval_count)
        miss_dice_avg = miss_dice_sum / max(1, eval_count)
        full_hd95_avg = full_hd95_sum / max(1, eval_count)
        miss_hd95_avg = miss_hd95_sum / max(1, eval_count)
        val_score = float(miss_dice_avg.mean())

        improved = val_score > best_score + float(args.convergence_min_delta)
        if improved:
            best_score = val_score
            best_epoch = epoch + 1
            save_checkpoint(
                os.path.join(args.savepath, "best_model.pth"),
                epoch,
                model_full,
                model_missing,
                d_style,
                optimizer,
                optimizer_d_style,
                wrapper,
                best_score,
            )
            print(f"Epoch {epoch + 1}: saved new best model, val_miss_dice_mean={best_score:.6f}")

        save_checkpoint(
            os.path.join(args.savepath, "model_last.pth"),
            epoch,
            model_full,
            model_missing,
            d_style,
            optimizer,
            optimizer_d_style,
            wrapper,
            best_score,
        )
        if (epoch + 1) % 25 == 0:
            save_checkpoint(
                os.path.join(args.savepath, f"model_{epoch + 1}.pth"),
                epoch,
                model_full,
                model_missing,
                d_style,
                optimizer,
                optimizer_d_style,
                wrapper,
                best_score,
            )

        sigma = wrapper.get_sigma().cpu().numpy()
        epoch_time = time.time() - tic
        lr_now = optimizer.param_groups[0]["lr"]
        epoch_writer.writerow(
            [
                epoch + 1,
                f"{train_loss_avg:.6f}",
                f"{float(full_dice_avg.mean()):.6f}",
                f"{float(miss_dice_avg.mean()):.6f}",
                f"{float(full_hd95_avg.mean()):.6f}",
                f"{float(miss_hd95_avg.mean()):.6f}",
                f"{best_score:.6f}",
                best_epoch,
                f"{lr_now:.8f}",
                f"{epoch_time:.3f}",
                f"{float(sigma[0]):.6f}",
                f"{float(sigma[1]):.6f}",
                f"{float(sigma[2]):.6f}",
                f"{tensor_float(last_detail.get('miss_lambda_ce', 0.0)):.6f}",
                f"{tensor_float(last_detail.get('miss_lambda_dice', 0.0)):.6f}",
                f"{tensor_float(last_detail.get('miss_lambda_boundary', 0.0)):.6f}",
                f"{last_grad_norm:.6f}",
            ]
        )
        epoch_f.flush()
        iter_f.flush()
        with open(os.path.join(metrics_dir, "convergence_state.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss_avg,
                    "val_miss_dice_mean": val_score,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "post_convergence_epochs": args.post_convergence_epochs,
                },
                f,
                indent=2,
            )
        plot_curves(args.savepath)

        print(
            f"Epoch {epoch + 1} done: train_loss={train_loss_avg:.4f}, "
            f"val_miss_dice={val_score:.4f}, best_epoch={best_epoch}, best={best_score:.4f}, "
            f"time={epoch_time:.1f}s"
        )

        enough_after_best = epoch + 1 >= best_epoch + int(args.post_convergence_epochs)
        enough_min_epochs = epoch + 1 >= int(args.min_epochs)
        if enough_after_best and enough_min_epochs:
            print(
                f"Auto stop: epoch {epoch + 1} is at least {args.post_convergence_epochs} epochs "
                f"after best epoch {best_epoch}."
            )
            break

    iter_f.close()
    epoch_f.close()
    print("Training process is finished")

    if not args.skip_final_test:
        print("########### Start Final Evaluation ###########")
        checkpoint = torch.load(os.path.join(args.savepath, "best_model.pth"), map_location="cuda")
        model_full.load_state_dict(checkpoint["model_full"])
        model_missing.load_state_dict(checkpoint["model_missing"])
        evaluate_and_save(model_full, model_missing, loaders, args.savepath)


if __name__ == "__main__":
    main()
