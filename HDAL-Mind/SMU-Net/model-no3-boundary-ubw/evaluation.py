#!/usr/bin/env python3
                 
import yaml
from data import make_data_loaders
from models import build_model
from losses import DiceLoss
from missing_modality_utils import ALL_COMBINATIONS, apply_missing_mask, combo_name
import os
import torch
import numpy as np
import csv
from utils import init_env


def load_old_model(model_full, model_missing, saved_model_path):
    print("Loading model from saved file... ")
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


def get_mask(seg_volume, threshold=0.5):
    seg_volume = seg_volume.cpu().numpy()
    seg_volume = np.squeeze(seg_volume)
    wt_pred = seg_volume[0]
    tc_pred = seg_volume[1]
    et_pred = seg_volume[2]
    mask = np.zeros_like(wt_pred)
    mask[wt_pred >= threshold] = 2
    mask[tc_pred >= threshold] = 1
    mask[et_pred >= threshold] = 4
    return mask.astype("uint8")


def eval_metrics(gt, pred):
    dice_wt = criteria(np.where(gt > 0, 1, 0),  np.where(pred > 0, 1, 0))
    dice_ct = criteria(
        np.where(gt == 1, 1, 0)   + np.where(gt == 4, 1, 0),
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


def evaluate_one_combo(model_full, model_missing, loader, kept_indices):
    is_full = (len(kept_indices) == 4)

    dice_sum = np.array([0., 0., 0.])
    hd95_sum = np.array([0., 0., 0.])
    total = len(loader)

    with torch.no_grad():
        for batch_id, (batch_x, batch_y) in enumerate(loader):
            batch_x = batch_x.cuda(non_blocking=True)
            batch_y = batch_y.cuda(non_blocking=True)

            if is_full:
                seg, _, _ = model_full(batch_x)
            else:
                batch_x_m = apply_missing_mask(batch_x, kept_indices)
                seg, _, _ = model_missing(batch_x_m)

            pred = get_mask(seg)
            gt   = get_mask(batch_y)
            dice, hd95 = eval_metrics(gt, pred)

            dice_sum += np.array(dice)
            hd95_sum += np.array(hd95)

            if (batch_id + 1) % 10 == 0:
                print(f'  [{batch_id+1}/{total}]', end='\r')

    return dice_sum / total, hd95_sum / total


def save_results_to_csv(log_dir, results):
    csv_path = os.path.join(log_dir, 'evaluation_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'combo', 'num_modalities',
            'dice_wt', 'dice_ct', 'dice_et', 'dice_mean',
            'hd95_wt', 'hd95_ct', 'hd95_et', 'hd95_mean',
        ])
        for r in results:
            d = r['dice']
            h = r['hd95']
            writer.writerow([
                r['name'],
                r['num_modalities'],
                round(float(d[0]), 4), round(float(d[1]), 4), round(float(d[2]), 4),
                round(float(d.mean()), 4),
                round(float(h[0]), 4), round(float(h[1]), 4), round(float(h[2]), 4),
                round(float(h.mean()), 4),
            ])
    print(f'\n评估结果已保存至: {csv_path}')


def print_summary(results):
    print('\n' + '='*70)
    print(f'{"组合":<25} {"模态数":>5}  {"Dice WT":>8} {"Dice CT":>8} {"Dice ET":>8} {"Dice Mean":>10}')
    print('-'*70)
    for r in results:
        d = r['dice']
        print(f'{r["name"]:<25} {r["num_modalities"]:>5}  '
              f'{d[0]:>8.4f} {d[1]:>8.4f} {d[2]:>8.4f} {d.mean():>10.4f}')
    print('='*70)


config = yaml.load(open('./config.yml'), Loader=yaml.FullLoader)
init_env('0')
loaders = make_data_loaders(config)

model_full, model_missing = build_model(inp_dim1=4, inp_dim2=4)
model_full    = model_full.cuda()
model_missing = model_missing.cuda()

task_name = 'brats2018_multimodal'
log_dir = os.path.join(config['path_to_log'], task_name)
criteria = DiceLoss()


def evaluate_all_combos(model_full, model_missing, loaders):
    model_full.eval()
    model_missing.eval()

    loader = loaders['eval']
    results = []

    print(f'\n开始评估全部 {len(ALL_COMBINATIONS)} 种模态组合...\n')

    for i, kept in enumerate(ALL_COMBINATIONS):
        name = combo_name(kept)
        num_kept = len(kept)
        print(f'[{i+1:02d}/{len(ALL_COMBINATIONS)}] 组合: {name}  (保留 {num_kept} 个模态)')

        dice_avg, hd95_avg = evaluate_one_combo(model_full, model_missing, loader, kept)

        results.append({
            'name': name,
            'num_modalities': num_kept,
            'kept_indices': kept,
            'dice': dice_avg,
            'hd95': hd95_avg,
        })

        print(f'        Dice >> WT:{dice_avg[0]:.4f}  CT:{dice_avg[1]:.4f}  ET:{dice_avg[2]:.4f}  Mean:{dice_avg.mean():.4f}')
        print(f'        HD95 >> WT:{hd95_avg[0]:.4f}  CT:{hd95_avg[1]:.4f}  ET:{hd95_avg[2]:.4f}')

    print_summary(results)
    save_results_to_csv(log_dir, results)
    return results


if __name__ == '__main__':
    saved_model_path = os.path.join(log_dir, 'best_model.pth')
    model_full, model_missing = load_old_model(model_full, model_missing, saved_model_path)
    evaluate_all_combos(model_full, model_missing, loaders)
