#!/usr/bin/env python3
                 
import argparse
import csv
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import yaml

from data import make_data_loaders
from missing_modality_utils import ALL_COMBINATIONS, apply_missing_mask, combo_name
from models import build_model
from utils import init_env


def canonical_combo_name(kept_indices):
    names = ["flair", "t1ce", "t1", "t2"]
    if kept_indices == (1,):
        return "t1c"
    return "".join(names[i] for i in kept_indices)


def load_model(model_full, model_missing, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cuda")
    model_full.load_state_dict(checkpoint["model_full"])
    model_missing.load_state_dict(checkpoint["model_missing"])
    return model_full, model_missing


def regions_to_label(seg_volume, threshold=0.5):
    seg_volume = seg_volume.detach().cpu().numpy()
    seg_volume = np.squeeze(seg_volume)
    wt_pred = seg_volume[0] >= threshold
    tc_pred = seg_volume[1] >= threshold
    et_pred = seg_volume[2] >= threshold
    mask = np.zeros_like(wt_pred, dtype=np.uint8)
    mask[wt_pred] = 2
    mask[tc_pred] = 1
    mask[et_pred] = 4
    return mask


def dice_score(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / denom)


def compute_hd95(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(np.linalg.norm(pred.shape))
    from medpy.metric.binary import hd95

    return float(hd95(pred, gt))


def eval_metrics(gt, pred):
    pred_wt, gt_wt = pred > 0, gt > 0
    pred_tc, gt_tc = np.logical_or(pred == 1, pred == 4), np.logical_or(gt == 1, gt == 4)
    pred_et, gt_et = pred == 4, gt == 4
    dice = (
        dice_score(pred_wt, gt_wt),
        dice_score(pred_tc, gt_tc),
        dice_score(pred_et, gt_et),
    )
    hd95 = (
        compute_hd95(pred_wt, gt_wt),
        compute_hd95(pred_tc, gt_tc),
        compute_hd95(pred_et, gt_et),
    )
    return dice, hd95


def evaluate_one_combo(model_full, model_missing, loader, kept_indices):
    is_full = len(kept_indices) == 4
    dice_sum = np.zeros(3, dtype=np.float64)
    hd95_sum = np.zeros(3, dtype=np.float64)
    total = len(loader)

    with torch.no_grad():
        for batch_id, (batch_x, batch_y) in enumerate(loader):
            batch_x = batch_x.cuda(non_blocking=True)
            batch_y = batch_y.cuda(non_blocking=True)
            if is_full:
                seg, _, _ = model_full(batch_x)
            else:
                seg, _, _ = model_missing(apply_missing_mask(batch_x, kept_indices))
            pred = regions_to_label(seg)
            gt = regions_to_label(batch_y)
            dice, hd95 = eval_metrics(gt, pred)
            dice_sum += np.array(dice)
            hd95_sum += np.array(hd95)
            if (batch_id + 1) % 10 == 0:
                print(f"  [{batch_id + 1}/{total}]", end="\r")
    return dice_sum / total, hd95_sum / total


def save_results(savepath, results):
    metrics_dir = os.path.join(savepath, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    eval_csv = os.path.join(savepath, "evaluation_results.csv")
    with open(eval_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "combo",
                "mask",
                "num_modalities",
                "dice_wt",
                "dice_core",
                "dice_enhancing",
                "dice_mean",
                "hd95_wt",
                "hd95_core",
                "hd95_enhancing",
                "hd95_mean",
            ]
        )
        for r in results:
            d, h = r["dice"], r["hd95"]
            writer.writerow(
                [
                    r["name"],
                    r["mask"],
                    r["num_modalities"],
                    round(float(d[0]), 4),
                    round(float(d[1]), 4),
                    round(float(d[2]), 4),
                    round(float(d.mean()), 4),
                    round(float(h[0]), 4),
                    round(float(h[1]), 4),
                    round(float(h[2]), 4),
                    round(float(h.mean()), 4),
                ]
            )

    summary_csv = os.path.join(metrics_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mask",
                "dice_whole",
                "dice_core",
                "dice_enhancing",
                "dice_enhancing_postpro",
                "hd95_whole",
                "hd95_core",
                "hd95_enhancing",
            ]
        )
        for r in results:
            d, h = r["dice"], r["hd95"]
            writer.writerow(
                [
                    r["mask"],
                    round(float(d[0]), 4),
                    round(float(d[1]), 4),
                    round(float(d[2]), 4),
                    round(float(d[2]), 4),
                    round(float(h[0]), 4),
                    round(float(h[1]), 4),
                    round(float(h[2]), 4),
                ]
            )
        dice_avg = np.mean([r["dice"] for r in results], axis=0)
        hd95_avg = np.mean([r["hd95"] for r in results], axis=0)
        writer.writerow(
            [
                "AVERAGE",
                round(float(dice_avg[0]), 4),
                round(float(dice_avg[1]), 4),
                round(float(dice_avg[2]), 4),
                round(float(dice_avg[2]), 4),
                round(float(hd95_avg[0]), 4),
                round(float(hd95_avg[1]), 4),
                round(float(hd95_avg[2]), 4),
            ]
        )

    return eval_csv, summary_csv


def evaluate_and_save(model_full, model_missing, loaders, savepath):
    model_full.eval()
    model_missing.eval()
    loader = loaders["eval"]
    results = []
    print(f"\nStart 15-scenario evaluation: {len(ALL_COMBINATIONS)} combinations\n")
    for i, kept in enumerate(ALL_COMBINATIONS):
        name = combo_name(kept)
        mask = canonical_combo_name(kept)
        print(f"[{i + 1:02d}/{len(ALL_COMBINATIONS)}] {name} ({mask})")
        dice_avg, hd95_avg = evaluate_one_combo(model_full, model_missing, loader, kept)
        results.append(
            {
                "name": name,
                "mask": mask,
                "num_modalities": len(kept),
                "dice": dice_avg,
                "hd95": hd95_avg,
            }
        )
        print(
            f"Dice WT:{dice_avg[0]:.4f} TC:{dice_avg[1]:.4f} ET:{dice_avg[2]:.4f}; "
            f"HD95 WT:{hd95_avg[0]:.4f} TC:{hd95_avg[1]:.4f} ET:{hd95_avg[2]:.4f}"
        )
    eval_csv, summary_csv = save_results(savepath, results)
    print(f"evaluation saved to: {eval_csv}")
    print(f"summary saved to: {summary_csv}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config.yml")
    parser.add_argument("--savepath", default="./results/brats2018_v5_0")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    config = yaml.load(open(args.config), Loader=yaml.FullLoader)
    config["path_to_log"] = os.path.dirname(args.savepath.rstrip("/\\"))
    init_env(args.gpu)
    loaders = make_data_loaders(config)
    model_full, model_missing = build_model(inp_shape=tuple(config.get("inputshape", [160, 192, 128])))
    model_full = model_full.cuda()
    model_missing = model_missing.cuda()
    checkpoint = args.checkpoint or os.path.join(args.savepath, "best_model.pth")
    load_model(model_full, model_missing, checkpoint)
    evaluate_and_save(model_full, model_missing, loaders, args.savepath)


if __name__ == "__main__":
    main()
