# coding=utf-8
import argparse
import os
import time
import logging
import random
import csv
import json
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure
from collections import OrderedDict

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import torch
import torch.optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import models_GSS as models
from data.transforms import *
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from utils import Parser, criterions
from utils.criterions import LearnableLossWrapper
from utils.hdal_loss import HDALLoss
from utils.parser import setup
from utils.lr_scheduler import LR_Scheduler, record_loss, MultiEpochsDataLoader
from predict import AverageMeter, test_softmax

from GSS_choice import singel_teacher, double_teacher
from random_mask import random_mask

def boundary_loss_single(pred_c, target_c, eps=1e-7):
    batch_loss = pred_c.new_tensor(0.0)
    for b in range(pred_c.shape[0]):
        gt = target_c[b, 0].detach().cpu().numpy().astype(np.uint8)
        if gt.sum() == 0:
            dist = np.zeros_like(gt, dtype=np.float32)
        else:
            mask = gt.astype(bool)
            structure = generate_binary_structure(mask.ndim, 1)
            boundary = mask & ~binary_erosion(mask, structure=structure, border_value=1)
            if boundary.any():
                dist = distance_transform_edt(~boundary)
                max_dist = float(dist.max())
                if max_dist > 0.0:
                    dist = dist / (max_dist + eps)
                dist = dist.astype(np.float32)
            else:
                dist = np.zeros_like(gt, dtype=np.float32)
        dist_t = torch.from_numpy(dist).to(device=pred_c.device, dtype=pred_c.dtype)
        error = torch.abs(pred_c[b, 0] - target_c[b, 0])
        batch_loss = batch_loss + torch.mean(error * dist_t)
    return batch_loss / pred_c.shape[0]


parser = argparse.ArgumentParser()
parser.add_argument('--batch_size',                 default=1,      type=int)
parser.add_argument('--datapath',                   default='../BRATS2020_Training_none_npy/', type=str)
parser.add_argument('--dataname',                   default='BRATS2020', type=str)
parser.add_argument('--savepath',                   default='./result/', type=str)
parser.add_argument('--resume',                     default=None,   type=str)
parser.add_argument('--train_resume',               default=None,   type=str)
parser.add_argument('--pretrain',                   default=None,   type=str)
parser.add_argument('--lr',                         default=2e-4,   type=float)
parser.add_argument('--weight_decay',               default=1e-4,   type=float)
parser.add_argument('--num_epochs',                 default=500,    type=int)
parser.add_argument('--iter_per_epoch',             default=150,    type=int)
parser.add_argument('--region_fusion_start_epoch',  default=20,     type=int)
parser.add_argument('--seed',                       default=1024,   type=int)
parser.add_argument('--TEMP',                       default=8,      type=float)
parser.add_argument('--mask_ratio',                 default=0.2,    type=float)
parser.add_argument('--TP',                         default=0.75,   type=float)
parser.add_argument('--TM',                         default=0.85,   type=float)
parser.add_argument('--DTP',                        default=0.3,    type=float)
parser.add_argument('--ale_warmup_epochs',          default=30,     type=int)
parser.add_argument('--ale_tau',                    default=1.0,    type=float)
parser.add_argument('--boundary_weight',            default=1.0,  type=float)
parser.add_argument('--grad_clip',                  default=12.0,   type=float)
parser.add_argument('--convergence_window',         default=8,      type=int)
parser.add_argument('--convergence_min_delta',      default=0.002,  type=float)
parser.add_argument('--post_convergence_epochs',    default=30,     type=int)
parser.add_argument('--disable_auto_stop',          action='store_true')
parser.add_argument('--manual_stop_epoch',          default=None,   type=int)
parser.add_argument('--best_buffer_epochs',         default=None,   type=int)
parser.add_argument('--num_workers',                default=8,      type=int)
parser.add_argument('--skip_final_test',            action='store_true')

path = os.path.dirname(__file__)

args = parser.parse_args()
setup(args, 'training')
args.train_transforms = 'Compose([RandCrop3D((80,80,80)), RandomRotion(10), RandomIntensityChange((0.1,0.1)), RandomFlip(0), NumpyType((np.float32, np.int64)),])'
args.test_transforms  = 'Compose([NumpyType((np.float32, np.int64)),])'

ckpts = args.savepath
os.makedirs(ckpts, exist_ok=True)

metrics_dir = os.path.join(args.savepath, 'metrics')
os.makedirs(metrics_dir, exist_ok=True)

writer = SummaryWriter(os.path.join(args.savepath, 'summary'))


masks = [
    [False, False, False, True],  [False, True,  False, False],
    [False, False, True,  False], [True,  False, False, False],
    [False, True,  False, True],  [False, True,  True,  False],
    [True,  False, True,  False], [False, False, True,  True],
    [True,  False, False, True],  [True,  True,  False, False],
    [True,  True,  True,  False], [True,  False, True,  True],
    [True,  True,  False, True],  [False, True,  True,  True],
    [True,  True,  True,  True],
]
masks_torch = torch.from_numpy(np.array(masks))
mask_name = [
    't2', 't1c', 't1', 'flair',
    't1cet2', 't1cet1', 'flairt1', 't1t2', 'flairt2', 'flairt1ce',
    'flairt1cet1', 'flairt1t2', 'flairt1cet2', 't1cet1t2',
    'flairt1cet1t2',
]
print(masks_torch.int())



def save_summary_csv(savepath, mask_names, dice_scores, hd95_scores):
    summary_path = os.path.join(savepath, 'metrics', 'summary.csv')
    fieldnames = [
        'mask',
        'dice_whole', 'dice_core', 'dice_enhancing', 'dice_enhancing_postpro',
        'hd95_whole', 'hd95_core', 'hd95_enhancing',
    ]
    rows = []
    for mn, d, h in zip(mask_names, dice_scores, hd95_scores):
        rows.append({
            'mask':                   mn,
            'dice_whole':             round(float(d[0]), 4),
            'dice_core':              round(float(d[1]), 4),
            'dice_enhancing':         round(float(d[2]), 4),
            'dice_enhancing_postpro': round(float(d[3]), 4),
            'hd95_whole':             round(float(h[0]), 2),
            'hd95_core':              round(float(h[1]), 2),
            'hd95_enhancing':         round(float(h[2]), 2),
        })

    all_dice = np.mean([d for d in dice_scores], axis=0)
    all_hd95 = np.mean([h for h in hd95_scores], axis=0)
    rows.append({
        'mask':                   'AVERAGE',
        'dice_whole':             round(float(all_dice[0]), 4),
        'dice_core':              round(float(all_dice[1]), 4),
        'dice_enhancing':         round(float(all_dice[2]), 4),
        'dice_enhancing_postpro': round(float(all_dice[3]), 4),
        'hd95_whole':             round(float(all_hd95[0]), 2),
        'hd95_core':              round(float(all_hd95[1]), 2),
        'hd95_enhancing':         round(float(all_hd95[2]), 2),
    })

    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    logging.info('汇总指标已保存至: {}'.format(summary_path))
    print('汇总指标已保存至: {}'.format(summary_path))



def make_hdal_regions(pred, target, num_cls):
    if num_cls == 4:
        wt_pred = pred[:, 1:4].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        tc_pred = (pred[:, 1:2] + pred[:, 3:4]).clamp(0.0, 1.0)
        et_pred = pred[:, 3:4]
        wt_target = target[:, 1:4].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        tc_target = (target[:, 1:2] + target[:, 3:4]).clamp(0.0, 1.0)
        et_target = target[:, 3:4]
    else:
        wt_pred = pred[:, 1:num_cls].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        tc_pred = (pred[:, 1:2] + pred[:, 3:4] + pred[:, 4:5]).clamp(0.0, 1.0)
        et_pred = pred[:, 4:5]
        wt_target = target[:, 1:num_cls].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        tc_target = (target[:, 1:2] + target[:, 3:4] + target[:, 4:5]).clamp(0.0, 1.0)
        et_target = target[:, 4:5]
    return (
        torch.cat([wt_pred, tc_pred, et_pred], dim=1),
        torch.cat([wt_target, tc_target, et_target], dim=1),
    )


def init_csv(path, fieldnames):
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
            writer_csv.writeheader()


def append_csv(path, fieldnames, row):
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writerow(row)


def scalar_value(v):
    if torch.is_tensor(v):
        return float(v.detach().cpu().item())
    return float(v)


def save_curve_plots(savepath):
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        logging.info('plot skipped: {}'.format(exc))
        return

    curve_dir = os.path.join(savepath, 'curves')
    os.makedirs(curve_dir, exist_ok=True)
    iter_csv = os.path.join(savepath, 'metrics', 'iteration_metrics.csv')
    epoch_csv = os.path.join(savepath, 'metrics', 'epoch_metrics.csv')

    if os.path.exists(iter_csv):
        df = pd.read_csv(iter_csv)
        for cols, name in [
            (['loss', 'fuse_loss', 'sep_loss', 'prm_loss', 'soft_sep_cross_loss'], 'loss_components.png'),
            (['lambda_ce', 'lambda_dice', 'lambda_boundary'], 'ale_lambdas.png'),
            (['sigma_wt', 'sigma_tc', 'sigma_et'], 'subregion_sigma.png'),
            (['grad_norm', 'lr'], 'grad_lr.png'),
        ]:
            plt.figure(figsize=(10, 5))
            for col in cols:
                if col in df:
                    plt.plot(df['step'], df[col], label=col, linewidth=1.0)
            plt.xlabel('step')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(curve_dir, name), dpi=180)
            plt.close()

    if os.path.exists(epoch_csv):
        df = pd.read_csv(epoch_csv)
        plt.figure(figsize=(9, 5))
        plt.plot(df['epoch'], df['epoch_loss'], label='epoch_loss')
        if 'moving_avg_loss' in df:
            plt.plot(df['epoch'], df['moving_avg_loss'], label='moving_avg_loss')
        plt.xlabel('epoch')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(curve_dir, 'epoch_loss.png'), dpi=180)
        plt.close()


def main():
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark    = False
    cudnn.deterministic = True

    if args.dataname in ['BRATS2020', 'BRATS2018']:
        num_cls = 4
    elif args.dataname == 'BRATS2015':
        num_cls = 5
    else:
        print('dataset is error')
        exit(0)

    model = models.Model(num_cls=num_cls)
    print(model)
    model = torch.nn.DataParallel(model).cuda()

    hdal_loss = HDALLoss(
        boundary_weight=args.boundary_weight,
        tau=args.ale_tau,
        ale_warmup_epochs=args.ale_warmup_epochs,
        detach_ale=False).cuda()
    loss_wrapper_sep  = LearnableLossWrapper(task_num=2).cuda()            
    loss_wrapper_prm  = LearnableLossWrapper(task_num=2).cuda()             

    all_params = list(model.parameters()) +\
                 list(hdal_loss.parameters()) +\
                 list(loss_wrapper_sep.parameters()) +\
                 list(loss_wrapper_prm.parameters())
    optimizer = torch.optim.Adam(
        [{'params': all_params, 'lr': args.lr, 'weight_decay': args.weight_decay}],
        betas=(0.9, 0.999), eps=1e-08, amsgrad=True)

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)
    iter_metrics_csv = os.path.join(metrics_dir, 'iteration_metrics.csv')
    epoch_metrics_csv = os.path.join(metrics_dir, 'epoch_metrics.csv')
    iter_fields = [
        'epoch', 'iter', 'step', 'lr', 'loss', 'fuse_loss', 'sep_loss', 'prm_loss',
        'fuse_cross_loss', 'fuse_dice_loss', 'fuse_bound_loss',
        'sep_cross_loss', 'sep_dice_loss', 'prm_cross_loss', 'prm_dice_loss',
        'soft_sep_cross_loss', 'lambda_ce', 'lambda_dice', 'lambda_boundary',
        'sigma_wt', 'sigma_tc', 'sigma_et', 'precision_wt', 'precision_tc',
        'precision_et', 'ce_filtered', 'dice_filtered', 'boundary_filtered',
        'ce_wt_base', 'ce_tc_base', 'ce_et_base', 'dice_wt_base',
        'dice_tc_base', 'dice_et_base', 'boundary_wt_base',
        'boundary_tc_base', 'boundary_et_base', 'grad_norm',
    ]
    epoch_fields = [
        'epoch', 'lr', 'epoch_loss', 'moving_avg_loss', 'best_epoch_loss',
        'converged_epoch', 'stop_after_epoch',
    ]
    init_csv(iter_metrics_csv, iter_fields)
    init_csv(epoch_metrics_csv, epoch_fields)

    if args.dataname in ['BRATS2020', 'BRATS2015']:
        train_file = 'train.txt'
        test_file  = 'test.txt'
    elif args.dataname == 'BRATS2018':
        train_file = 'train3.txt'
        test_file  = 'test3.txt'

    logging.info(str(args))

    train_set = Brats_loadall_nii(
        transforms=args.train_transforms,
        root=args.datapath,
        num_cls=num_cls,
        train_file=train_file)
    test_set = Brats_loadall_test_nii(
        transforms=args.test_transforms,
        root=args.datapath,
        test_file=test_file)

    train_loader = MultiEpochsDataLoader(
        dataset=train_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=True,
        worker_init_fn=init_fn)
    test_loader = MultiEpochsDataLoader(
        dataset=test_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True)

    if args.resume is not None:
        checkpoint = torch.load(args.resume)
        logging.info('best epoch: {}'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['state_dict'])

        all_dice_scores = []
        all_hd95_scores = []

        with torch.no_grad():
            logging.info('########### test set wi post process ###########')
            for i, mask in enumerate(masks[::-1]):
                mn = mask_name[::-1][i]
                logging.info('{}'.format(mn))
                dice_score, hd95_score = test_softmax(
                    test_loader,
                    model,
                    dataname=args.dataname,
                    feature_mask=mask,
                    mask_name=mn,
                    savepath=metrics_dir)
                all_dice_scores.append(dice_score)
                all_hd95_scores.append(hd95_score)

        save_summary_csv(args.savepath,
                         mask_name[::-1],
                         all_dice_scores,
                         all_hd95_scores)
        exit(0)

    start_epoch = 0
    if args.train_resume is not None:
        checkpoint = torch.load(args.train_resume, map_location='cpu')
        logging.info('train resume epoch: {}'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['state_dict'])
        if 'hdal_loss' in checkpoint:
            hdal_loss.load_state_dict(checkpoint['hdal_loss'])
        if 'loss_wrapper_sep' in checkpoint:
            loss_wrapper_sep.load_state_dict(checkpoint['loss_wrapper_sep'])
        if 'loss_wrapper_prm' in checkpoint:
            loss_wrapper_prm.load_state_dict(checkpoint['loss_wrapper_prm'])
        if 'optim_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optim_dict'])
        start_epoch = int(checkpoint['epoch']) + 1
    elif args.pretrain is not None:
        checkpoint = torch.load(args.pretrain)
        logging.info('pretrain epoch: {}'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['state_dict'])

    start         = time.time()
    torch.set_grad_enabled(True)
    logging.info('############# training #############')

    iter_per_epoch = args.iter_per_epoch
    train_iter     = iter(train_loader)
    temp           = args.TEMP
    TP             = args.TP
    TM             = args.TM
    P              = args.DTP
    mask_rato      = args.mask_ratio
    max_iter       = args.num_epochs * iter_per_epoch

    epoch_loss_history = []
    converged_epoch = None
    stop_after_epoch = None
    best_epoch_loss = float('inf')
    best_epoch = None
    if args.train_resume is not None and os.path.exists(epoch_metrics_csv):
        with open(epoch_metrics_csv, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                try:
                    loss_value = float(row['epoch_loss'])
                except (KeyError, TypeError, ValueError):
                    continue
                epoch_loss_history.append(loss_value)
                if loss_value < best_epoch_loss:
                    best_epoch_loss = loss_value
                    try:
                        best_epoch = int(float(row['epoch']))
                    except (KeyError, TypeError, ValueError):
                        best_epoch = len(epoch_loss_history)
                if row.get('converged_epoch'):
                    try:
                        converged_epoch = int(float(row['converged_epoch']))
                    except ValueError:
                        pass
                if row.get('stop_after_epoch'):
                    try:
                        stop_after_epoch = int(float(row['stop_after_epoch']))
                    except ValueError:
                        pass
        if args.disable_auto_stop:
            converged_epoch = None
            stop_after_epoch = None
        logging.info('loaded {} historical epoch metrics for train resume'.format(
            len(epoch_loss_history)))

    for epoch in range(start_epoch, args.num_epochs):
        step_lr = lr_schedule(optimizer, epoch)
        writer.add_scalar('lr', step_lr, global_step=(epoch + 1))
        b = time.time()
        epoch_losses = []

        for i in range(iter_per_epoch):
            step = (i + 1) + epoch * iter_per_epoch

            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                data       = next(train_iter)

            x, target, mask = data[:3]
            x      = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask   = mask.cuda(non_blocking=True)

            model.module.is_training = True
            fuse_pred, sep_preds, prm_preds, seg_logits = model(x, mask)

            region_pred, region_target = make_hdal_regions(fuse_pred, target, num_cls)
            fuse_loss, hdal_details = hdal_loss(region_pred, region_target, epoch=epoch)
            fuse_cross_loss = hdal_details['ce_full']
            fuse_dice_loss = hdal_details['dice_full']
            fuse_bound_loss = hdal_details['boundary_full']

            flair_logits, t1ce_logits, t1_logits, t2_logits = seg_logits
            flair_logits = F.softmax(flair_logits / temp, dim=1)
            t1ce_logits  = F.softmax(t1ce_logits  / temp, dim=1)
            t1_logits    = F.softmax(t1_logits     / temp, dim=1)
            t2_logits    = F.softmax(t2_logits     / temp, dim=1)

            flair_pred, t1ce_pred, t1_pred, t2_pred = sep_preds

            with torch.no_grad():
                soft_target_1 = singel_teacher(
                    flair_pred[:,0:1].clone(), t1ce_pred[:,0:1].clone(),
                    t1_pred[:,0:1].clone(),    t2_pred[:,0:1].clone(),
                    step, max_iter,
                    flair_logits[:,0:1].clone(), t1ce_logits[:,0:1].clone(),
                    t1_logits[:,0:1].clone(),    t2_logits[:,0:1].clone(),
                    TP, TM)

                soft_target_2 = singel_teacher(
                    t1ce_pred[:,1:2].clone(), flair_pred[:,1:2].clone(),
                    t1_pred[:,1:2].clone(),   t2_pred[:,1:2].clone(),
                    step, max_iter,
                    t1ce_logits[:,1:2].clone(), flair_logits[:,1:2].clone(),
                    t1_logits[:,1:2].clone(),   t2_logits[:,1:2].clone(),
                    TP, TM)

                soft_target_3 = double_teacher(
                    flair_pred[:,2:3].clone(), t2_pred[:,2:3].clone(),
                    t1ce_pred[:,2:3].clone(),  t1_pred[:,2:3].clone(),
                    step, max_iter,
                    flair_logits[:,2:3].clone(), t2_logits[:,2:3].clone(),
                    t1ce_logits[:,2:3].clone(),  t1_logits[:,2:3].clone(),
                    TP, TM, P)

                soft_target_4 = singel_teacher(
                    t1ce_pred[:,3:4].clone(), flair_pred[:,3:4].clone(),
                    t1_pred[:,3:4].clone(),   t2_pred[:,3:4].clone(),
                    step, max_iter,
                    t1ce_logits[:,3:4].clone(), flair_logits[:,3:4].clone(),
                    t1_logits[:,3:4].clone(),   t2_logits[:,3:4].clone(),
                    TP, TM)

                soft_target_sum = (soft_target_1 + soft_target_2 +
                                   soft_target_3 + soft_target_4)
                soft_target = torch.cat([
                    soft_target_1 / soft_target_sum,
                    soft_target_2 / soft_target_sum,
                    soft_target_3 / soft_target_sum,
                    soft_target_4 / soft_target_sum], dim=1)

            soft_sep_cross_loss = torch.zeros(1).cuda().float()

            soft_target_f,   flair_logits = random_mask(soft_target, flair_logits, mask_rato)
            soft_sep_cross_loss += criterions.softmax_weighted_loss(flair_logits, soft_target_f, num_cls=num_cls)

            soft_target_t1c, t1ce_logits  = random_mask(soft_target, t1ce_logits, mask_rato)
            soft_sep_cross_loss += criterions.softmax_weighted_loss(t1ce_logits, soft_target_t1c, num_cls=num_cls)

            soft_target_t1,  t1_logits    = random_mask(soft_target, t1_logits, mask_rato)
            soft_sep_cross_loss += criterions.softmax_weighted_loss(t1_logits, soft_target_t1, num_cls=num_cls)

            soft_target_t2,  t2_logits    = random_mask(soft_target, t2_logits, mask_rato)
            soft_sep_cross_loss += criterions.softmax_weighted_loss(t2_logits, soft_target_t2, num_cls=num_cls)

            soft_sep_loss = soft_sep_cross_loss

            sep_cross_loss = torch.zeros(1).cuda().float()
            sep_dice_loss  = torch.zeros(1).cuda().float()
            for sep_pred in sep_preds:
                sep_cross_loss += criterions.softmax_weighted_loss(sep_pred, target, num_cls=num_cls)
                sep_dice_loss  += criterions.dice_loss(sep_pred, target, num_cls=num_cls)
            sep_loss = loss_wrapper_sep([sep_cross_loss, sep_dice_loss])

            prm_cross_loss = torch.zeros(1).cuda().float()
            prm_dice_loss  = torch.zeros(1).cuda().float()
            for prm_pred in prm_preds:
                prm_cross_loss += criterions.softmax_weighted_loss(prm_pred, target, num_cls=num_cls)
                prm_dice_loss  += criterions.dice_loss(prm_pred, target, num_cls=num_cls)
            prm_loss = loss_wrapper_prm([prm_cross_loss, prm_dice_loss])

            loss = fuse_loss + sep_loss + 0.125 * prm_loss + soft_sep_loss * 0.3 * temp * temp / 10

            optimizer.zero_grad()
            if not torch.isfinite(loss):
                logging.warning('non-finite loss at epoch {}, iter {}; skip step'.format(epoch + 1, i + 1))
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            if not torch.isfinite(grad_norm):
                logging.warning('non-finite grad at epoch {}, iter {}; skip optimizer'.format(epoch + 1, i + 1))
                optimizer.zero_grad()
                continue
            optimizer.step()
            epoch_losses.append(loss.item())

            writer.add_scalar('loss',               loss.item(),            global_step=step)
            writer.add_scalar('fuse_cross_loss',    fuse_cross_loss.item(), global_step=step)
            writer.add_scalar('fuse_dice_loss',     fuse_dice_loss.item(),  global_step=step)
            writer.add_scalar('sep_cross_loss',     sep_cross_loss.item(),  global_step=step)
            writer.add_scalar('sep_dice_loss',      sep_dice_loss.item(),   global_step=step)
            writer.add_scalar('prm_cross_loss',     prm_cross_loss.item(),  global_step=step)
            writer.add_scalar('prm_dice_loss',      prm_dice_loss.item(),   global_step=step)
            writer.add_scalar('soft_sep_cross_loss',soft_sep_cross_loss.item(), global_step=step)
            for key, value in hdal_details.items():
                writer.add_scalar('hdal/{}'.format(key), scalar_value(value), global_step=step)
            writer.add_scalar('grad_norm', scalar_value(grad_norm), global_step=step)

            iter_row = {
                'epoch': epoch + 1,
                'iter': i + 1,
                'step': step,
                'lr': step_lr,
                'loss': loss.item(),
                'fuse_loss': scalar_value(fuse_loss),
                'sep_loss': scalar_value(sep_loss),
                'prm_loss': scalar_value(prm_loss),
                'fuse_cross_loss': scalar_value(fuse_cross_loss),
                'fuse_dice_loss': scalar_value(fuse_dice_loss),
                'fuse_bound_loss': scalar_value(fuse_bound_loss),
                'sep_cross_loss': scalar_value(sep_cross_loss),
                'sep_dice_loss': scalar_value(sep_dice_loss),
                'prm_cross_loss': scalar_value(prm_cross_loss),
                'prm_dice_loss': scalar_value(prm_dice_loss),
                'soft_sep_cross_loss': scalar_value(soft_sep_cross_loss),
                'lambda_ce': scalar_value(hdal_details['lambda_ce']),
                'lambda_dice': scalar_value(hdal_details['lambda_dice']),
                'lambda_boundary': scalar_value(hdal_details['lambda_boundary']),
                'sigma_wt': scalar_value(hdal_details['sigma_wt']),
                'sigma_tc': scalar_value(hdal_details['sigma_tc']),
                'sigma_et': scalar_value(hdal_details['sigma_et']),
                'precision_wt': scalar_value(hdal_details['precision_wt']),
                'precision_tc': scalar_value(hdal_details['precision_tc']),
                'precision_et': scalar_value(hdal_details['precision_et']),
                'ce_filtered': scalar_value(hdal_details['ce_filtered']),
                'dice_filtered': scalar_value(hdal_details['dice_filtered']),
                'boundary_filtered': scalar_value(hdal_details['boundary_filtered']),
                'ce_wt_base': scalar_value(hdal_details['ce_wt_base']),
                'ce_tc_base': scalar_value(hdal_details['ce_tc_base']),
                'ce_et_base': scalar_value(hdal_details['ce_et_base']),
                'dice_wt_base': scalar_value(hdal_details['dice_wt_base']),
                'dice_tc_base': scalar_value(hdal_details['dice_tc_base']),
                'dice_et_base': scalar_value(hdal_details['dice_et_base']),
                'boundary_wt_base': scalar_value(hdal_details['boundary_wt_base']),
                'boundary_tc_base': scalar_value(hdal_details['boundary_tc_base']),
                'boundary_et_base': scalar_value(hdal_details['boundary_et_base']),
                'grad_norm': scalar_value(grad_norm),
            }
            append_csv(iter_metrics_csv, iter_fields, iter_row)

            msg  = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format(
                (epoch+1), args.num_epochs, (i+1), iter_per_epoch, loss.item())
            msg += 'fusecross:{:.4f}, fusedice:{:.4f}, '.format(
                fuse_cross_loss.item(), fuse_dice_loss.item())
            msg += 'sepcross:{:.4f}, sepdice:{:.4f}, '.format(
                sep_cross_loss.item(), sep_dice_loss.item())
            msg += 'prmcross:{:.4f}, prmdice:{:.4f}, '.format(
                prm_cross_loss.item(), prm_dice_loss.item())
            msg += 'soft_sep_cross:{:.4f}'.format(soft_sep_cross_loss.item())
            logging.info(msg)

        epoch_loss = float(np.mean(epoch_losses)) if len(epoch_losses) > 0 else float('inf')
        epoch_loss_history.append(epoch_loss)
        if epoch_loss < best_epoch_loss:
            best_epoch_loss = epoch_loss
            best_epoch = epoch + 1
        if len(epoch_loss_history) >= args.convergence_window:
            moving_avg_loss = float(np.mean(epoch_loss_history[-args.convergence_window:]))
        else:
            moving_avg_loss = epoch_loss

        if (not args.disable_auto_stop and converged_epoch is None and
                len(epoch_loss_history) >= args.convergence_window * 2):
            prev = np.mean(epoch_loss_history[-args.convergence_window * 2:-args.convergence_window])
            recent = np.mean(epoch_loss_history[-args.convergence_window:])
            rel_improvement = (prev - recent) / max(abs(prev), 1e-8)
            if rel_improvement < args.convergence_min_delta:
                converged_epoch = epoch + 1
                stop_after_epoch = converged_epoch + args.post_convergence_epochs
                logging.info('converged at epoch {}; scheduled stop after epoch {}'.format(
                    converged_epoch, stop_after_epoch))

        append_csv(epoch_metrics_csv, epoch_fields, {
            'epoch': epoch + 1,
            'lr': step_lr,
            'epoch_loss': epoch_loss,
            'moving_avg_loss': moving_avg_loss,
            'best_epoch_loss': best_epoch_loss,
            'converged_epoch': converged_epoch if converged_epoch is not None else '',
            'stop_after_epoch': stop_after_epoch if stop_after_epoch is not None else '',
        })
        with open(os.path.join(metrics_dir, 'convergence_state.json'), 'w', encoding='utf-8') as f:
            json.dump({
                'epoch': epoch + 1,
                'epoch_loss': epoch_loss,
                'moving_avg_loss': moving_avg_loss,
                'best_epoch_loss': best_epoch_loss,
                'best_epoch': best_epoch,
                'converged_epoch': converged_epoch,
                'stop_after_epoch': stop_after_epoch,
                'post_convergence_epochs': args.post_convergence_epochs,
            }, f, indent=2)

        logging.info('train time per epoch: {:.2f}s, epoch_loss: {:.6f}'.format(
            time.time() - b, epoch_loss))

        torch.save({
            'epoch':              epoch,
            'state_dict':         model.state_dict(),
            'optim_dict':         optimizer.state_dict(),
            'hdal_loss':          hdal_loss.state_dict(),
            'loss_wrapper_sep':   loss_wrapper_sep.state_dict(),
            'loss_wrapper_prm':   loss_wrapper_prm.state_dict(),
        }, os.path.join(ckpts, 'model_last.pth'))

        if (epoch + 1) % 50 == 0 or epoch >= (args.num_epochs - 10):
            torch.save({
                'epoch':              epoch,
                'state_dict':         model.state_dict(),
                'optim_dict':         optimizer.state_dict(),
                'hdal_loss':          hdal_loss.state_dict(),
                'loss_wrapper_sep':   loss_wrapper_sep.state_dict(),
                'loss_wrapper_prm':   loss_wrapper_prm.state_dict(),
            }, os.path.join(ckpts, 'model_{}.pth'.format(epoch + 1)))

        if stop_after_epoch is not None and (epoch + 1) >= stop_after_epoch:
            logging.info('auto stop after convergence buffer at epoch {}'.format(epoch + 1))
            break
        if args.manual_stop_epoch is not None and (epoch + 1) >= args.manual_stop_epoch:
            logging.info('manual stop at epoch {}'.format(epoch + 1))
            break
        if (args.best_buffer_epochs is not None and best_epoch is not None and
                (epoch + 1) >= best_epoch + args.best_buffer_epochs):
            logging.info('best-buffer stop at epoch {}; best epoch {}'.format(
                epoch + 1, best_epoch))
            break

    logging.info('total time: {:.4f} hours'.format((time.time() - start) / 3600))
    save_curve_plots(args.savepath)
    if args.skip_final_test:
        writer.close()
        return

    all_dice_scores = []
    all_hd95_scores = []

    with torch.no_grad():
        logging.info('########### test set wi/wo postprocess ###########')
        for i, mask in enumerate(masks):
            mn = mask_name[i]
            logging.info('{}'.format(mn))
            dice_score, hd95_score = test_softmax(
                test_loader,
                model,
                dataname=args.dataname,
                feature_mask=mask,
                mask_name=mn,
                savepath=metrics_dir)
            all_dice_scores.append(dice_score)
            all_hd95_scores.append(hd95_score)

    save_summary_csv(args.savepath, mask_name,
                     all_dice_scores, all_hd95_scores)
    save_curve_plots(args.savepath)
    writer.close()


if __name__ == '__main__':
    main()
