#!/usr/bin/env python3
                 
import yaml
from data import make_data_loaders
from models import build_model
from models.discriminator import get_style_discriminator
from solver import make_optimizer_double
from losses import get_losses, bce_loss, DiceLoss, LearnableLossWrapper
from missing_modality_utils import random_missing_combo, apply_missing_mask, combo_name
import os
import torch
import torch.optim as optim
from utils import init_env
import numpy as np
import csv


def load_old_model(model_full, model_missing, d_style, optimizer, saved_model_path,
                   loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound):
    print("Constructing model from saved file... ")
    checkpoint = torch.load(saved_model_path)
    model_full.load_state_dict(checkpoint["model_full"])
    model_missing.load_state_dict(checkpoint["model_missing"])
    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
    except ValueError as exc:
        print(f"Skipping optimizer state because the shared HDAL wrapper changed: {exc}")
    d_style.load_state_dict(checkpoint["d_style"])
    if "loss_wrapper_dice" in checkpoint:
        loss_wrapper_dice.load_state_dict(checkpoint["loss_wrapper_dice"])
    epoch = checkpoint["epochs"]
    return model_full, model_missing, d_style, optimizer, epoch


def compute_hd95(pred, gt):
    try:
        from medpy.metric.binary import hd95
        if pred.sum() == 0 or gt.sum() == 0:
            return 0.0
        return hd95(pred, gt)
    except Exception:
        return 0.0


def get_mask(seg_volume):
    seg_volume = seg_volume.detach().cpu().numpy()
    seg_volume = np.squeeze(seg_volume)
    wt_pred = seg_volume[0]
    tc_pred = seg_volume[1]
    et_pred = seg_volume[2]
    mask = np.zeros_like(wt_pred)
    mask[wt_pred > 0.5] = 2
    mask[tc_pred > 0.5] = 1
    mask[et_pred > 0.5] = 4
    return mask.astype("uint8")


def eval_metrics(gt, pred):
    dice_wt = criteria(np.where(gt > 0, 1, 0),  np.where(pred > 0, 1, 0))
    dice_ct = criteria(
        np.where(gt == 1, 1, 0)   + np.where(gt == 4, 1, 0),
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0)
    )
    dice_et = criteria(np.where(gt == 4, 1, 0), np.where(pred == 4, 1, 0))

    hd95_wt = compute_hd95(np.where(pred > 0, 1, 0), np.where(gt > 0, 1, 0))
    hd95_ct = compute_hd95(
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0),
        np.where(gt == 1, 1, 0)   + np.where(gt == 4, 1, 0)
    )
    hd95_et = compute_hd95(np.where(pred == 4, 1, 0), np.where(gt == 4, 1, 0))

    return (dice_wt, dice_ct, dice_et), (hd95_wt, hd95_ct, hd95_et)


def measure_scores(batch_pred, batch_y):
    pred = get_mask(batch_pred)
    gt   = get_mask(batch_y)
    return eval_metrics(gt, pred)


def save_metrics_to_csv(log_dir, epoch, phase, dice_full, hd95_full, dice_miss, hd95_miss, combo=None):
    csv_path = os.path.join(log_dir, 'metrics.csv')
    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                'epoch', 'phase', 'missing_combo',
                'dice_full_wt', 'dice_full_ct', 'dice_full_et',
                'hd95_full_wt', 'hd95_full_ct', 'hd95_full_et',
                'dice_miss_wt', 'dice_miss_ct', 'dice_miss_et',
                'hd95_miss_wt', 'hd95_miss_ct', 'hd95_miss_et',
            ])
        writer.writerow([
            epoch + 1, phase, combo if combo else 'random',
            round(float(dice_full[0]), 4), round(float(dice_full[1]), 4), round(float(dice_full[2]), 4),
            round(float(hd95_full[0]), 4), round(float(hd95_full[1]), 4), round(float(hd95_full[2]), 4),
            round(float(dice_miss[0]), 4), round(float(dice_miss[1]), 4), round(float(dice_miss[2]), 4),
            round(float(hd95_miss[0]), 4), round(float(hd95_miss[1]), 4), round(float(hd95_miss[2]), 4),
        ])


def save_learnable_weights_to_csv(log_dir, epoch,
                                   loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound):
    csv_path = os.path.join(log_dir, 'learnable_weights.csv')
    write_header = not os.path.exists(csv_path)
    regions = ['et', 'tc', 'wt']

    d_w = loss_wrapper_dice.get_weights().cpu().numpy()
    c_w = loss_wrapper_ce.get_weights().cpu().numpy()
    b_w = loss_wrapper_bound.get_weights().cpu().numpy()

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            header = ['epoch']
            for r in regions:
                header += [f'w_dice_{r}', f'w_ce_{r}', f'w_bound_{r}']
            writer.writerow(header)
        row = [epoch + 1]
        for idx in range(3):
            row += [round(float(d_w[idx]), 6),
                    round(float(c_w[idx]), 6),
                    round(float(b_w[idx]), 6)]
        writer.writerow(row)


config = yaml.load(open('./config.yml'), Loader=yaml.FullLoader)
init_env('0')
loaders = make_data_loaders(config)

model_full, model_missing = build_model(inp_dim1=4, inp_dim2=4)
model_full    = model_full.cuda()
model_missing = model_missing.cuda()
d_style       = get_style_discriminator(num_classes=128).cuda()

loss_wrapper_dice  = LearnableLossWrapper(task_num=3).cuda()
loss_wrapper_ce    = loss_wrapper_dice
loss_wrapper_bound = loss_wrapper_dice

task_name = 'brats2018_multimodal'
log_dir   = os.path.join(config['path_to_log'], task_name)

lr = float(config['lr'])
print(f'initial learning rate is {lr}')
optimizer = torch.optim.Adam(
    list(model_full.parameters())      +
    list(model_missing.parameters())   +
    list(loss_wrapper_dice.parameters()),
    lr=lr,
    weight_decay=float(config['weight_decay'])
)

from solver.build import PolyLR
scheduler = PolyLR(optimizer, max_epoch=int(config['epochs']), power=float(config['power']))

losses = get_losses(config)
continue_training = False
epoch = 0

if not os.path.exists(log_dir):
    os.makedirs(log_dir)

criteria = DiceLoss()


def train_val(model_full, model_missing, d_style,
              loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound,
              loaders, optimizer, scheduler, losses, epoch_init=0):

    n_epochs  = int(config['epochs'])
    best_dice = 0.0

    for epoch in range(epoch_init, n_epochs):
        scheduler.step()
        train_loss = 0.0

        dice_full_sum = np.array([0., 0., 0.])
        hd95_full_sum = np.array([0., 0., 0.])
        dice_miss_sum = np.array([0., 0., 0.])
        hd95_miss_sum = np.array([0., 0., 0.])

        for phase in ['train', 'eval']:
            model_full.train()    if phase == 'train' else model_full.eval()
            model_missing.train() if phase == 'train' else model_missing.eval()
            loss_wrapper_dice.train()  if phase == 'train' else loss_wrapper_dice.eval()
            loss_wrapper_ce.train()    if phase == 'train' else loss_wrapper_ce.eval()
            loss_wrapper_bound.train() if phase == 'train' else loss_wrapper_bound.eval()

            loader = loaders[phase]
            for batch_id, (batch_x, batch_y) in enumerate(loader):
                batch_x, batch_y = batch_x.cuda(non_blocking=True), batch_y.cuda(non_blocking=True)

                kept = random_missing_combo(exclude_full=True)
                batch_x_missing = apply_missing_mask(batch_x, kept)

                with torch.set_grad_enabled(phase == 'train'):
                    seg_f, style_f, content_f = model_full(batch_x)
                    seg_m, style_m, content_m = model_missing(batch_x_missing)

                    loss_dict = losses['co_loss'](
                        config,
                        seg_f, content_f, batch_y,
                        seg_m, content_m, style_f, style_m, epoch,
                        loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound
                    )

                optimizer_d_style = optim.Adam(
                    d_style.parameters(), lr=lr, betas=(0.9, 0.99)
                )
                optimizer.zero_grad()
                optimizer_d_style.zero_grad()

                for param in d_style.parameters():
                    param.requires_grad = False

                if phase == 'train':
                    loss_dict['loss_Co'].backward(retain_graph=True)
                    train_loss += loss_dict['loss_Co'].item()

                d_style.train()
                loss_adv = bce_loss(d_style(style_m), 0)
                if phase == 'train':
                    (0.0002 * loss_adv).backward()

                for param in d_style.parameters():
                    param.requires_grad = True

                if phase == 'train':
                    bce_loss(d_style(style_f.detach()), 0).backward()
                    bce_loss(d_style(style_m.detach()), 1).backward()
                    optimizer.step()
                    optimizer_d_style.step()

                    if (batch_id + 1) % 20 == 0:
                        print(f'Epoch {epoch+1} >> iter {batch_id+1} '
                              f'>> loss: {train_loss/(batch_id+1):.4f} '
                              f'| combo: {combo_name(kept)}')
                else:
                    dice_f, hd95_f = measure_scores(seg_f, batch_y)
                    dice_m, hd95_m = measure_scores(seg_m, batch_y)
                    dice_full_sum += np.array(dice_f)
                    hd95_full_sum += np.array(hd95_f)
                    dice_miss_sum += np.array(dice_m)
                    hd95_miss_sum += np.array(hd95_m)

            if phase == 'train':
                print(f'Epoch {epoch+1} overall training loss: {train_loss/(batch_id+1):.4f}')
                save_learnable_weights_to_csv(
                    log_dir, epoch,
                    loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound
                )
            else:
                n = batch_id + 1
                dice_full_avg = dice_full_sum / n
                hd95_full_avg = hd95_full_sum / n
                dice_miss_avg = dice_miss_sum / n
                hd95_miss_avg = hd95_miss_sum / n

                print(f'\nEpoch {epoch+1} Val:')
                print(f'  Full  Dice >> WT:{dice_full_avg[0]:.4f} CT:{dice_full_avg[1]:.4f} ET:{dice_full_avg[2]:.4f}')
                print(f'  Full  HD95 >> WT:{hd95_full_avg[0]:.4f} CT:{hd95_full_avg[1]:.4f} ET:{hd95_full_avg[2]:.4f}')
                print(f'  Miss  Dice >> WT:{dice_miss_avg[0]:.4f} CT:{dice_miss_avg[1]:.4f} ET:{dice_miss_avg[2]:.4f}')
                print(f'  Miss  HD95 >> WT:{hd95_miss_avg[0]:.4f} CT:{hd95_miss_avg[1]:.4f} ET:{hd95_miss_avg[2]:.4f}\n')

                save_metrics_to_csv(log_dir, epoch, 'val',
                                    dice_full_avg, hd95_full_avg,
                                    dice_miss_avg, hd95_miss_avg,
                                    combo='random_mixed')

                state = {
                    'model_full':         model_full.state_dict(),
                    'model_missing':      model_missing.state_dict(),
                    'd_style':            d_style.state_dict(),
                    'optimizer':          optimizer.state_dict(),
                    'epochs':             epoch,
                    'loss_wrapper_dice':  loss_wrapper_dice.state_dict(),
                    'loss_wrapper_ce':    loss_wrapper_ce.state_dict(),
                    'loss_wrapper_bound': loss_wrapper_bound.state_dict(),
                }
                torch.save(state, os.path.join(log_dir, 'model_weights.pth'))

                dice_miss_mean = dice_miss_avg.mean()
                if dice_miss_mean > best_dice:
                    best_dice = dice_miss_mean
                    torch.save(state, os.path.join(log_dir, 'best_model.pth'))
                    print(f'Epoch {epoch+1} >> 保存最优模型，best dice: {best_dice:.4f}')


if __name__ == '__main__':
    saved_model_path = os.path.join(log_dir, 'model_weights.pth')
    if continue_training:
        model_full, model_missing, d_style, optimizer, epoch = load_old_model(
            model_full, model_missing, d_style, optimizer, saved_model_path,
            loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound
        )

    train_val(model_full, model_missing, d_style,
              loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound,
              loaders, optimizer, scheduler, losses, epoch)
    print('Training process is finished')
