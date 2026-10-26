#!/usr/bin/env python3
                 
import yaml
from data import make_data_loaders
from models import build_model
from models.discriminator import get_style_discriminator
from losses import DiceLoss
import os
import torch
import numpy as np
import csv
from utils import init_env


def load_old_model(model_full, model_missing, saved_model_path):
    print("Constructing model from saved file... ")
    checkpoint = torch.load(saved_model_path)
    model_full.load_state_dict(checkpoint["model_full"])
    model_missing.load_state_dict(checkpoint["model_missing"])
    return model_full, model_missing


def compute_hd95(pred, gt):
    try:
        from medpy.metric.binary import hd95
        if pred.sum() == 0 or gt.sum() == 0:
            return 0.0
        return hd95(pred, gt)
    except Exception:
        return 0.0


def get_mask(seg_volume):
    seg_volume = seg_volume.cpu().numpy()
    seg_volume = np.squeeze(seg_volume)
    wt_pred = seg_volume[0]
    tc_pred = seg_volume[1]
    et_pred = seg_volume[2]
    mask = np.zeros_like(wt_pred)
    TH = 0.4
    mask[wt_pred >= TH] = 2
    mask[tc_pred >= TH] = 1
    mask[et_pred >= TH] = 4
    mask = mask.astype("uint8")
    return mask


def eval_metrics(gt, pred):
    dice_wt = criteria(np.where(gt > 0, 1, 0), np.where(pred > 0, 1, 0))
    dice_ct = criteria(
        np.where(gt == 1, 1, 0) + np.where(gt == 4, 1, 0),
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0)
    )
    dice_et = criteria(np.where(gt == 4, 1, 0), np.where(pred == 4, 1, 0))

    hd95_wt = compute_hd95(np.where(pred > 0, 1, 0),  np.where(gt > 0, 1, 0))
    hd95_ct = compute_hd95(
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0),
        np.where(gt == 1, 1, 0)   + np.where(gt == 4, 1, 0)
    )
    hd95_et = compute_hd95(np.where(pred == 4, 1, 0), np.where(gt == 4, 1, 0))

    return (dice_wt, dice_ct, dice_et), (hd95_wt, hd95_ct, hd95_et)


def evaluate_sample(batch_pred_full, batch_pred_missing, batch_y):
    pred_full = get_mask(batch_pred_full)
    pred_miss = get_mask(batch_pred_missing)
    gt        = get_mask(batch_y)

    dice_full, hd95_full = eval_metrics(gt, pred_full)
    dice_miss, hd95_miss = eval_metrics(gt, pred_miss)

    return (dice_full, hd95_full), (dice_miss, hd95_miss)


def save_results_to_csv(log_dir, dice_full, hd95_full, dice_miss, hd95_miss):
    csv_path = os.path.join(log_dir, 'evaluation_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'metric',
            'full_wt', 'full_ct', 'full_et',
            'miss_wt', 'miss_ct', 'miss_et',
        ])
        writer.writerow([
            'Dice',
            round(float(dice_full[0]), 4), round(float(dice_full[1]), 4), round(float(dice_full[2]), 4),
            round(float(dice_miss[0]), 4), round(float(dice_miss[1]), 4), round(float(dice_miss[2]), 4),
        ])
        writer.writerow([
            'HD95',
            round(float(hd95_full[0]), 4), round(float(hd95_full[1]), 4), round(float(hd95_full[2]), 4),
            round(float(hd95_miss[0]), 4), round(float(hd95_miss[1]), 4), round(float(hd95_miss[2]), 4),
        ])
    print(f'评估结果已保存至: {csv_path}')


config = yaml.load(open('./config.yml'), Loader=yaml.FullLoader)
init_env('0')
loaders = make_data_loaders(config)
model_full, model_missing = build_model(inp_dim1=4, inp_dim2=1)
model_full    = model_full.cuda()
model_missing = model_missing.cuda()
task_name = 'brats2018_flair'
log_dir = os.path.join(config['path_to_log'], task_name)
criteria = DiceLoss()


def evaluate_performance(model_full, model_missing, loaders):
    dice_full_sum = np.array([0., 0., 0.])
    hd95_full_sum = np.array([0., 0., 0.])
    dice_miss_sum = np.array([0., 0., 0.])
    hd95_miss_sum = np.array([0., 0., 0.])

    loader = loaders['eval']
    total  = len(loader)

    model_full.eval()
    model_missing.eval()

    with torch.no_grad():
        for batch_id, (batch_x, batch_y) in enumerate(loader):
            batch_x, batch_y = batch_x.cuda(non_blocking=True), batch_y.cuda(non_blocking=True)
            seg_f, _, _ = model_full(batch_x[:, :])
            seg_m, _, _ = model_missing(batch_x[:, 0:1])

            (dice_f, hd95_f), (dice_m, hd95_m) = evaluate_sample(seg_f, seg_m, batch_y)

            dice_full_sum += np.array(dice_f)
            hd95_full_sum += np.array(hd95_f)
            dice_miss_sum += np.array(dice_m)
            hd95_miss_sum += np.array(hd95_m)

            print(f'Sample {batch_id+1}/{total} done')

    dice_full_avg = dice_full_sum / total
    hd95_full_avg = hd95_full_sum / total
    dice_miss_avg = dice_miss_sum / total
    hd95_miss_avg = hd95_miss_sum / total

    print('\n========== 评估结果 ==========')
    print(f'Full  Dice >> WT:{dice_full_avg[0]:.4f}  CT:{dice_full_avg[1]:.4f}  ET:{dice_full_avg[2]:.4f}')
    print(f'Full  HD95 >> WT:{hd95_full_avg[0]:.4f}  CT:{hd95_full_avg[1]:.4f}  ET:{hd95_full_avg[2]:.4f}')
    print(f'Miss  Dice >> WT:{dice_miss_avg[0]:.4f}  CT:{dice_miss_avg[1]:.4f}  ET:{dice_miss_avg[2]:.4f}')
    print(f'Miss  HD95 >> WT:{hd95_miss_avg[0]:.4f}  CT:{hd95_miss_avg[1]:.4f}  ET:{hd95_miss_avg[2]:.4f}')

    save_results_to_csv(log_dir, dice_full_avg, hd95_full_avg, dice_miss_avg, hd95_miss_avg)


if __name__ == '__main__':
    saved_model_path = os.path.join(log_dir, 'best_model.pth')
    model_full, model_missing = load_old_model(model_full, model_missing, saved_model_path)
    evaluate_performance(model_full, model_missing, loaders)
