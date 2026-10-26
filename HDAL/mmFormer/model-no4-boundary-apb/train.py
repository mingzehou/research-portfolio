# coding=utf-8
import argparse
import os
import time
import logging
import random
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure
import pandas as pd
import matplotlib.pyplot as plt
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import mmformer
from data.transforms import *
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from utils import Parser, criterions
from utils.hdal_loss import HDALLoss
from utils.parser import setup
from utils.lr_scheduler import LR_Scheduler, record_loss, MultiEpochsDataLoader
from predict import AverageMeter, test_softmax

class AdaptiveClassLoss(nn.Module):
    def __init__(self, num_cls: int):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_cls))

    def forward(self, losses_per_cls):
        if not isinstance(losses_per_cls, torch.Tensor):
            losses_per_cls = torch.stack(losses_per_cls)              

        weighted = torch.exp(-self.log_vars) * losses_per_cls + 0.5 * self.log_vars
        return weighted.sum()

    def get_weights(self):
        return (0.5 * torch.exp(-self.log_vars)).detach()



def dice_loss_per_cls(pred_prob, target_onehot, num_cls, eps=1e-7):
    losses = []
    for c in range(num_cls):
        p = pred_prob[:, c]                          
        t = target_onehot[:, c].float()

        num = 2.0 * (p * t).sum() + eps
        den = p.sum() + t.sum() + eps
        losses.append(1.0 - num / den)
    return torch.stack(losses)                     


def ce_loss_per_cls(pred_prob, target_onehot, num_cls, eps=1e-7):
    losses = []
    B = pred_prob.shape[0]
    total_voxels = target_onehot.sum()                  

    for c in range(num_cls):
        p_c = pred_prob[:, c]                         
        t_c = target_onehot[:, c].float()

        cls_voxels = t_c.sum(dim=(1, 2, 3))                              
        all_voxels = target_onehot.sum(dim=(1, 2, 3, 4)).clamp(1)        
        weight = 1.0 - cls_voxels / all_voxels                           
        weight = weight.view(B, 1, 1, 1).expand_as(t_c)

        ce = -weight * t_c * torch.log(p_c.clamp(min=1e-7))
        losses.append(ce.mean())
    return torch.stack(losses)                      


def boundary_loss_per_cls(pred_prob, target_onehot, num_cls):
    losses = []
    for c in range(num_cls):
        p_c = pred_prob[:, c]
        t_c = target_onehot[:, c].float()
        batch_loss = pred_prob.new_tensor(0.0)
        for b in range(pred_prob.shape[0]):
            gt = t_c[b].detach().cpu().numpy().astype(np.uint8)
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
                        dist = dist / (max_dist + 1e-7)
                    dist = dist.astype(np.float32)
                else:
                    dist = np.zeros_like(gt, dtype=np.float32)
            dist_t = torch.from_numpy(dist).to(device=pred_prob.device, dtype=pred_prob.dtype)
            batch_loss = batch_loss + torch.mean(torch.abs(p_c[b] - t_c[b]) * dist_t)
        losses.append(batch_loss / pred_prob.shape[0])
    return torch.stack(losses)

def aux_loss(pred, target_onehot, num_cls):
    return (criterions.softmax_weighted_loss(pred, target_onehot, num_cls=num_cls) +
            criterions.dice_loss(pred, target_onehot, num_cls=num_cls))



def plot_results(mask_names, whole, core, enh, save_dir):
    try:
        x = np.arange(len(mask_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.bar(x - width, whole, width, label='Whole Tumor',    color='#1f77b4', alpha=0.85)
        ax.bar(x,          core,  width, label='Tumor Core',     color='#ff7f0e', alpha=0.85)
        ax.bar(x + width,  enh,   width, label='Enhancing Tumor',color='#2ca02c', alpha=0.85)
        ax.set_ylabel('Dice Score')
        ax.set_title('Dice Scores on Different Missing Modality Scenarios')
        ax.set_xticks(x)
        ax.set_xticklabels(mask_names, rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        save_path = os.path.join(save_dir, 'result_visualization.png')
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f'Visualization saved to: {save_path}')
    except Exception as e:
        logging.error(f"Error plotting results: {e}")


def save_results_csv(mask_names, whole, core, enh, save_dir):
    try:
        df = pd.DataFrame({'Mask': mask_names, 'Whole': whole, 'Core': core, 'Enhancing': enh})
        save_path = os.path.join(save_dir, 'test_results.csv')
        df.to_csv(save_path, index=False)
        logging.info(f'Results saved to CSV: {save_path}')
    except Exception as e:
        logging.error(f"Error saving CSV: {e}")



parser = argparse.ArgumentParser()
parser.add_argument('-batch_size', '--batch_size', default=1,    type=int)
parser.add_argument('--datapath',  default='../BraTS2018_Processed',  type=str)
parser.add_argument('--dataname',  default='BRATS2018', type=str)
parser.add_argument('--savepath',  default='./output',  type=str)
parser.add_argument('--resume',    default=None,  type=str)
parser.add_argument('--pretrain',  default=None,  type=str)
parser.add_argument('--lr',        default=2e-4,  type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--num_epochs',   default=1000, type=int)
parser.add_argument('--iter_per_epoch', default=150, type=int)
parser.add_argument('--region_fusion_start_epoch', default=0, type=int)
parser.add_argument('--seed',      default=1024,  type=int)
path = os.path.dirname(__file__)

args = parser.parse_args()
setup(args, 'training')
args.train_transforms = ('Compose([RandCrop3D((128,128,128)), RandomRotion(10), '
                         'RandomIntensityChange((0.1,0.1)), RandomFlip(0), '
                         'NumpyType((np.float32, np.int64)),])')
args.test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'

ckpts = args.savepath
os.makedirs(ckpts, exist_ok=True)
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



def main():
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark    = False
    cudnn.deterministic = True

    if args.dataname in ['BRATS2021', 'BRATS2020', 'BRATS2018']:
        num_cls = 4
    elif args.dataname == 'BRATS2015':
        num_cls = 5
    else:
        print('dataset name error'); exit(0)

    model = mmformer.Model(num_cls=num_cls)
    print(model)
    model = torch.nn.DataParallel(model).cuda()

    hdal_loss = HDALLoss(
        region_channels=range(1, num_cls),
        include_boundary=True,
        use_ale=True,
        tau=1.0).cuda()

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)
    train_params = [
        {'params': model.parameters(),          'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': hdal_loss.parameters(),      'lr': args.lr, 'weight_decay': 0.0},
    ]
    optimizer = torch.optim.Adam(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)

    if args.dataname in ['BRATS2020', 'BRATS2015']:
        train_file, test_file = 'train.txt',  'test.txt'
    else:             
        train_file, test_file = 'train3.txt', 'test3.txt'

    logging.info(str(args))
    train_set = Brats_loadall_nii(
        transforms=args.train_transforms, root=args.datapath,
        num_cls=num_cls, train_file=train_file)
    test_set = Brats_loadall_test_nii(
        transforms=args.test_transforms, root=args.datapath,
        test_file=test_file)

    train_loader = MultiEpochsDataLoader(
        dataset=train_set, batch_size=args.batch_size,
        num_workers=0, pin_memory=True, shuffle=True, worker_init_fn=init_fn)
    test_loader = MultiEpochsDataLoader(
        dataset=test_set, batch_size=1,
        shuffle=False, num_workers=0, pin_memory=True)

    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            logging.info(f"=> loading checkpoint '{args.resume}'")
            ckpt = torch.load(args.resume)
            start_epoch = ckpt['epoch'] + 1
            model.load_state_dict(ckpt['state_dict'])
            optimizer.load_state_dict(ckpt['optim_dict'])
            if 'hdal_loss' in ckpt:
                hdal_loss.load_state_dict(ckpt['hdal_loss'])
                logging.info("=> Adaptive loss wrappers loaded.")
        else:
            logging.info(f"=> no checkpoint found at '{args.resume}'")

    start = time.time()
    torch.set_grad_enabled(True)

    if args.num_epochs > 0:
        logging.info('#############training############')
        iter_per_epoch = len(train_loader)
        train_iter = iter(train_loader)

        for epoch in range(start_epoch, args.num_epochs):
            step_lr = lr_schedule(optimizer, epoch)
            writer.add_scalar('lr', step_lr, global_step=epoch + 1)
            t0 = time.time()

            for i in range(iter_per_epoch):
                step = (i + 1) + epoch * iter_per_epoch

                try:
                    data = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    data = next(train_iter)

                x, target, mask = data[:3]
                x      = x.cuda(non_blocking=True)
                target = target.float().cuda(non_blocking=True)
                mask   = mask.cuda(non_blocking=True)

                model.module.is_training = True
                fuse_pred, sep_preds, prm_preds = model(x, mask)


                fuse_loss, hdal_info = hdal_loss(fuse_pred, target)

                sep_loss = torch.zeros(1, device='cuda')
                for sp in sep_preds:
                    sep_loss = sep_loss + aux_loss(sp, target, num_cls)

                prm_loss = torch.zeros(1, device='cuda')
                for pp in prm_preds:
                    prm_loss = prm_loss + aux_loss(pp, target, num_cls)

                if epoch < args.region_fusion_start_epoch:
                    loss = 0.0 * fuse_loss + 1.0 * sep_loss + 0.125 * prm_loss
                else:
                    loss = 1.0 * fuse_loss + 1.0 * sep_loss + 0.125 * prm_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                writer.add_scalar('loss/total',      loss.item(),      step)
                writer.add_scalar('loss/fuse',       fuse_loss.item(), step)
                writer.add_scalar('loss/sep',        sep_loss.item(),  step)
                writer.add_scalar('loss/prm',        prm_loss.item(),  step)
                for key in ('ce', 'dice', 'boundary'):
                    writer.add_scalar(f'hdal/{key}', hdal_info[f'hdal/{key}'].item(), step)
                    writer.add_scalar(f'hdal/lambda_{key}', hdal_info[f'hdal/lambda_{key}'].item(), step)

                if (i + 1) % 10 == 0:
                    logging.info(
                        f'Epoch [{epoch+1}/{args.num_epochs}] '
                        f'Iter [{i+1}/{iter_per_epoch}] '
                        f'Loss {loss.item():.4f} '
                        f'(fuse={fuse_loss.item():.4f} '
                        f'sep={sep_loss.item():.4f} '
                        f'prm={prm_loss.item():.4f})')

            with torch.no_grad():
                sigma = hdal_info['hdal/sigma']
                for idx, c in enumerate(range(1, num_cls)):
                    writer.add_scalar(f'hdal/sigma_cls{c}', sigma[idx].item(), epoch)

            logging.info(f'Epoch {epoch+1} done. '
                         f'Time: {time.time()-t0:.1f}s | '
                         f'σ-weights dice={w_dice.cpu().numpy().round(3)} '
                         f'ce={w_ce.cpu().numpy().round(3)} '
                         f'bound={w_bound.cpu().numpy().round(3)}')

            save_dict = {
                'epoch':         epoch,
                'state_dict':    model.state_dict(),
                'optim_dict':    optimizer.state_dict(),
                'hdal_loss': hdal_loss.state_dict(),
            }
            torch.save(save_dict, os.path.join(ckpts, 'model_last.pth'))

            if (epoch + 1) % 50 == 0 or epoch >= args.num_epochs - 10:
                torch.save(save_dict,
                           os.path.join(ckpts, f'model_{epoch+1}.pth'))

    logging.info(f'Total training time: {(time.time()-start)/3600:.4f} h')

    test_score  = AverageMeter()
    list_whole, list_core, list_enh = [], [], []

    with torch.no_grad():
        logging.info('########### test set evaluation ###########')
        for i, mask in enumerate(masks):
            logging.info(f'Mask: {mask_name[i]}')
            dice_score = test_softmax(
                test_loader, model,
                dataname=args.dataname,
                feature_mask=mask)
            list_whole.append(dice_score[0])
            list_core.append(dice_score[1])
            list_enh.append(dice_score[2])
            test_score.update(dice_score)
            logging.info(f'  Whole={dice_score[0]:.4f} '
                         f'Core={dice_score[1]:.4f} '
                         f'Enh={dice_score[2]:.4f}')

        logging.info(f'Avg scores: {test_score.avg}')
        plot_results(mask_name, list_whole, list_core, list_enh, args.savepath)
        save_results_csv(mask_name, list_whole, list_core, list_enh, args.savepath)
        logging.info('Done.')


if __name__ == '__main__':
    main()
