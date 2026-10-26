# coding=utf-8
import argparse
import os
import time
import logging
import random
import csv
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure
from collections import OrderedDict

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

    loss_wrapper_dice = LearnableLossWrapper(task_num=3).cuda()                           
    loss_wrapper_ce = LearnableLossWrapper(task_num=3).cuda()
    loss_wrapper_bound = LearnableLossWrapper(task_num=3).cuda()
    loss_wrapper_sep  = LearnableLossWrapper(task_num=2).cuda()            
    loss_wrapper_prm  = LearnableLossWrapper(task_num=2).cuda()             

    all_params = list(model.parameters()) +\
                 list(loss_wrapper_dice.parameters()) +\
                 list(loss_wrapper_ce.parameters()) +\
                 list(loss_wrapper_bound.parameters()) +\
                 list(loss_wrapper_sep.parameters()) +\
                 list(loss_wrapper_prm.parameters())
    optimizer = torch.optim.Adam(
        [{'params': all_params, 'lr': args.lr, 'weight_decay': args.weight_decay}],
        betas=(0.9, 0.999), eps=1e-08, amsgrad=True)

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)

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
        num_workers=8,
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

    startepoch = 0
    if args.pretrain is not None:
        checkpoint = torch.load(args.pretrain)
        logging.info('pretrain epoch: {}'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['state_dict'])
        startepoch = checkpoint['epoch']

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

    for epoch in range(args.num_epochs):
        step_lr = lr_schedule(optimizer, epoch)
        writer.add_scalar('lr', step_lr, global_step=(epoch + 1))
        b = time.time()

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

            dice_losses, ce_losses, bound_losses = [], [], []
            for c in range(1, num_cls):
                pred_c = fuse_pred[:, c:c + 1, ...]
                target_c = target[:, c:c + 1, ...]
                intersection = torch.sum(pred_c * target_c)
                union = torch.sum(pred_c) + torch.sum(target_c)
                dice_losses.append(1.0 - (2.0 * intersection + 1e-5) / (union + 1e-5))
                ce_losses.append((-target_c * torch.log(pred_c.clamp(0.005, 1.0))).mean())
                bound_losses.append(boundary_loss_single(pred_c, target_c))

            fuse_dice_loss = loss_wrapper_dice(dice_losses)
            fuse_cross_loss = loss_wrapper_dice(ce_losses)
            fuse_bound_loss = loss_wrapper_dice(bound_losses)
            fuse_loss = fuse_dice_loss + fuse_cross_loss + fuse_bound_loss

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
            loss.backward()
            optimizer.step()

            writer.add_scalar('loss',               loss.item(),            global_step=step)
            writer.add_scalar('fuse_cross_loss',    fuse_cross_loss.item(), global_step=step)
            writer.add_scalar('fuse_dice_loss',     fuse_dice_loss.item(),  global_step=step)
            writer.add_scalar('sep_cross_loss',     sep_cross_loss.item(),  global_step=step)
            writer.add_scalar('sep_dice_loss',      sep_dice_loss.item(),   global_step=step)
            writer.add_scalar('prm_cross_loss',     prm_cross_loss.item(),  global_step=step)
            writer.add_scalar('prm_dice_loss',      prm_dice_loss.item(),   global_step=step)
            writer.add_scalar('soft_sep_cross_loss',soft_sep_cross_loss.item(), global_step=step)

            with torch.no_grad():
                writer.add_scalar('sigma/fuse_dice_mean',
                    torch.exp(-loss_wrapper_dice.log_vars).mean().item(), global_step=step)
                writer.add_scalar('sigma/fuse_ce_mean',
                    torch.exp(-loss_wrapper_ce.log_vars).mean().item(), global_step=step)
                writer.add_scalar('sigma/fuse_bound_mean',
                    torch.exp(-loss_wrapper_bound.log_vars).mean().item(), global_step=step)
                writer.add_scalar('sigma/sep_cross_w',
                    torch.exp(-loss_wrapper_sep.log_vars[0]).item(),  global_step=step)
                writer.add_scalar('sigma/sep_dice_w',
                    torch.exp(-loss_wrapper_sep.log_vars[1]).item(),  global_step=step)
                writer.add_scalar('sigma/prm_cross_w',
                    torch.exp(-loss_wrapper_prm.log_vars[0]).item(),  global_step=step)
                writer.add_scalar('sigma/prm_dice_w',
                    torch.exp(-loss_wrapper_prm.log_vars[1]).item(),  global_step=step)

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

        logging.info('train time per epoch: {:.2f}s'.format(time.time() - b))

        torch.save({
            'epoch':              epoch,
            'state_dict':         model.state_dict(),
            'optim_dict':         optimizer.state_dict(),
            'loss_wrapper_dice':  loss_wrapper_dice.state_dict(),
            'loss_wrapper_ce':    loss_wrapper_ce.state_dict(),
            'loss_wrapper_bound': loss_wrapper_bound.state_dict(),
            'loss_wrapper_sep':   loss_wrapper_sep.state_dict(),
            'loss_wrapper_prm':   loss_wrapper_prm.state_dict(),
        }, os.path.join(ckpts, 'model_last.pth'))

        if (epoch + 1) % 50 == 0 or epoch >= (args.num_epochs - 10):
            torch.save({
                'epoch':              epoch,
                'state_dict':         model.state_dict(),
                'optim_dict':         optimizer.state_dict(),
                'loss_wrapper_dice':  loss_wrapper_dice.state_dict(),
                'loss_wrapper_ce':    loss_wrapper_ce.state_dict(),
                'loss_wrapper_bound': loss_wrapper_bound.state_dict(),
                'loss_wrapper_sep':   loss_wrapper_sep.state_dict(),
                'loss_wrapper_prm':   loss_wrapper_prm.state_dict(),
            }, os.path.join(ckpts, 'model_{}.pth'.format(epoch + 1)))

    logging.info('total time: {:.4f} hours'.format((time.time() - start) / 3600))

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


if __name__ == '__main__':
    main()
