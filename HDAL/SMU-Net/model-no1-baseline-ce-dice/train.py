#!/usr/bin/env python3
                 
import yaml
from data import make_data_loaders
from models import build_model
from models.discriminator import get_style_discriminator
from solver import make_optimizer_double
from losses import get_losses, bce_loss, DiceLoss
import os
import torch
import torch.optim as optim
import torch.nn.functional as F
from utils import init_env
import nibabel as nib
import numpy as np
import csv


def load_old_model(model_full, model_missing, d_style, optimizer, saved_model_path):
    print("Constructing model from saved file... ")
    checkpoint = torch.load(saved_model_path)
    model_full.load_state_dict(checkpoint["model_full"])
    model_missing.load_state_dict(checkpoint["model_missing"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    d_style.load_state_dict(checkpoint["d_style"])
    epoch = checkpoint["epochs"]
    return model_full, model_missing, d_style, optimizer, epoch


def to_numpy(tensor):
    if isinstance(tensor, (int, float)):
        return tensor
    else:
        return tensor.data.cpu().numpy()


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
    mask = mask.astype("uint8")
    return mask


def eval_metrics(gt, pred):
    dice_wt = criteria(np.where(gt > 0, 1, 0), np.where(pred > 0, 1, 0))
    dice_ct = criteria(
        np.where(gt == 1, 1, 0) + np.where(gt == 4, 1, 0),
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0)
    )
    dice_et = criteria(np.where(gt == 4, 1, 0), np.where(pred == 4, 1, 0))

    hd95_wt = compute_hd95(np.where(pred > 0, 1, 0), np.where(gt > 0, 1, 0))
    hd95_ct = compute_hd95(
        np.where(pred == 1, 1, 0) + np.where(pred == 4, 1, 0),
        np.where(gt == 1, 1, 0) + np.where(gt == 4, 1, 0)
    )
    hd95_et = compute_hd95(np.where(pred == 4, 1, 0), np.where(gt == 4, 1, 0))

    return (dice_wt, dice_ct, dice_et), (hd95_wt, hd95_ct, hd95_et)


def measure_scores(batch_pred, batch_y):
    pred = get_mask(batch_pred)
    gt   = get_mask(batch_y)
    dice, hd95 = eval_metrics(gt, pred)
    return dice, hd95


def save_metrics_to_csv(log_dir, epoch, phase, dice_full, hd95_full, dice_miss, hd95_miss):
    csv_path = os.path.join(log_dir, 'metrics.csv')
    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                'epoch', 'phase',
                'dice_full_wt', 'dice_full_ct', 'dice_full_et',
                'hd95_full_wt', 'hd95_full_ct', 'hd95_full_et',
                'dice_miss_wt', 'dice_miss_ct', 'dice_miss_et',
                'hd95_miss_wt', 'hd95_miss_ct', 'hd95_miss_et',
            ])
        writer.writerow([
            epoch + 1, phase,
            round(float(dice_full[0]), 4), round(float(dice_full[1]), 4), round(float(dice_full[2]), 4),
            round(float(hd95_full[0]), 4), round(float(hd95_full[1]), 4), round(float(hd95_full[2]), 4),
            round(float(dice_miss[0]), 4), round(float(dice_miss[1]), 4), round(float(dice_miss[2]), 4),
            round(float(hd95_miss[0]), 4), round(float(hd95_miss[1]), 4), round(float(hd95_miss[2]), 4),
        ])


config = yaml.load(open('./config.yml'), Loader=yaml.FullLoader)
init_env('0')
loaders = make_data_loaders(config)
model_full, model_missing = build_model(inp_dim1=4, inp_dim2=1)
model_full    = model_full.cuda()
model_missing = model_missing.cuda()
d_style       = get_style_discriminator(num_classes=128).cuda()
task_name = 'brats2018_flair'
log_dir = os.path.join(config['path_to_log'], task_name)
optimizer, scheduler = make_optimizer_double(config, model_full, model_missing)
losses = get_losses(config)

continue_training = False
epoch = 0

if not os.path.exists(log_dir):
    os.makedirs(log_dir)

criteria = DiceLoss()


def train_val(model_full, model_missing, d_style, loaders, optimizer, scheduler, losses, epoch_init=0):
    n_epochs = int(config['epochs'])
    iter_num = 0
    best_dice = 0.0

    for epoch in range(epoch_init, n_epochs):
        scheduler.step()
        train_loss = 0.0

        dice_full_sum  = np.array([0., 0., 0.])
        hd95_full_sum  = np.array([0., 0., 0.])
        dice_miss_sum  = np.array([0., 0., 0.])
        hd95_miss_sum  = np.array([0., 0., 0.])

        for phase in ['train', 'eval']:
            loader = loaders[phase]
            for batch_id, (batch_x, batch_y) in enumerate(loader):
                iter_num += 1
                batch_x, batch_y = batch_x.cuda(non_blocking=True), batch_y.cuda(non_blocking=True)

                with torch.set_grad_enabled(phase == 'train'):
                    seg_f, style_f, content_f = model_full(batch_x[:, 0:])
                    seg_m, style_m, content_m = model_missing(batch_x[:, 0:1])
                    loss_dict = losses['co_loss'](config, seg_f, content_f, batch_y,
                                                  seg_m, content_m, style_f, style_m, epoch)

                    d_style.train()
                    optimizer_d_style = optim.Adam(d_style.parameters(),
                                                   lr=float(config['lr']), betas=(0.9, 0.99))
                    optimizer.zero_grad()
                    optimizer_d_style.zero_grad()

                    for param in d_style.parameters():
                        param.requires_grad = False

                    if phase == 'train':
                        loss_dict['loss_Co'].backward(retain_graph=True)
                        train_loss += loss_dict['loss_Co'].item()

                    df_src_main = style_f
                    df_trg_main = style_m
                    d_df_out_main = d_style(df_trg_main)
                    loss_adv = bce_loss(d_df_out_main, 0)
                    if phase == 'train':
                        (0.0002 * loss_adv).backward()

                    for param in d_style.parameters():
                        param.requires_grad = True

                    df_src_main = df_src_main.detach()
                    d_df_out_main = d_style(df_src_main)
                    if phase == 'train':
                        bce_loss(d_df_out_main, 0).backward()

                    df_trg_main = df_trg_main.detach()
                    d_df_out_main = d_style(df_trg_main)
                    if phase == 'train':
                        bce_loss(d_df_out_main, 1).backward()

                if phase == 'train':
                    optimizer.step()
                    optimizer_d_style.step()
                    if (batch_id + 1) % 20 == 0:
                        print(f'Epoch {epoch+1} >> iter {batch_id+1} >> loss: {train_loss/(batch_id+1):.4f}')
                else:
                    dice_f, hd95_f = measure_scores(seg_f, batch_y)
                    dice_m, hd95_m = measure_scores(seg_m, batch_y)
                    dice_full_sum  += np.array(dice_f)
                    hd95_full_sum  += np.array(hd95_f)
                    dice_miss_sum  += np.array(dice_m)
                    hd95_miss_sum  += np.array(hd95_m)

            if phase == 'train':
                print(f'Epoch {epoch+1} overall training loss: {train_loss/(batch_id+1):.4f}')
            else:
                n = batch_id + 1
                dice_full_avg = dice_full_sum / n
                hd95_full_avg = hd95_full_sum / n
                dice_miss_avg = dice_miss_sum / n
                hd95_miss_avg = hd95_miss_sum / n

                print(f'Epoch {epoch+1} | Full  Dice >> WT:{dice_full_avg[0]:.4f} CT:{dice_full_avg[1]:.4f} ET:{dice_full_avg[2]:.4f}')
                print(f'Epoch {epoch+1} | Full  HD95 >> WT:{hd95_full_avg[0]:.4f} CT:{hd95_full_avg[1]:.4f} ET:{hd95_full_avg[2]:.4f}')
                print(f'Epoch {epoch+1} | Miss  Dice >> WT:{dice_miss_avg[0]:.4f} CT:{dice_miss_avg[1]:.4f} ET:{dice_miss_avg[2]:.4f}')
                print(f'Epoch {epoch+1} | Miss  HD95 >> WT:{hd95_miss_avg[0]:.4f} CT:{hd95_miss_avg[1]:.4f} ET:{hd95_miss_avg[2]:.4f}')

                save_metrics_to_csv(log_dir, epoch, 'val',
                                    dice_full_avg, hd95_full_avg,
                                    dice_miss_avg, hd95_miss_avg)

                state = {
                    'model_full':    model_full.state_dict(),
                    'model_missing': model_missing.state_dict(),
                    'd_style':       d_style.state_dict(),
                    'optimizer':     optimizer.state_dict(),
                    'epochs':        epoch,
                }
                file_name = os.path.join(log_dir, 'model_weights.pth')
                torch.save(state, file_name)
                dice_miss_mean = dice_miss_avg.mean()
                if dice_miss_mean > best_dice:
                    best_dice = dice_miss_mean
                    torch.save(state, os.path.join(log_dir, 'best_model.pth'))
                    print(f'Epoch {epoch+1} >> 保存最优模型，best dice: {best_dice:.4f}')


if __name__ == '__main__':
    saved_model_path = os.path.join(log_dir, 'model_weights.pth')
    if continue_training:
        model_full, model_missing, d_style, optimizer, epoch = load_old_model(
            model_full, model_missing, d_style, optimizer, saved_model_path)

    train_val(model_full, model_missing, d_style, loaders, optimizer, scheduler, losses, epoch)
    print('Training process is finished')
