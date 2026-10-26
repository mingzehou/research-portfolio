# coding=utf-8
import argparse
import os
import time
import logging
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import OrderedDict

import torch
import torch.optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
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

from utils.criterions import BoundaryLoss, LearnableLossWrapper

try:
    from monai.losses.dice import DiceLoss
except ImportError:
    class DiceLoss(torch.nn.Module):
        def __init__(self, sigmoid=True):
            super().__init__()
            self.sigmoid = sigmoid

        def forward(self, input, target):
            if self.sigmoid: input = torch.sigmoid(input)
            smooth = 1e-5
            intersect = (input * target).sum()
            union = input.sum() + target.sum()
            return 1 - (2 * intersect + smooth) / (union + smooth)

parser = argparse.ArgumentParser()

parser.add_argument('-batch_size', '--batch_size', default=1, type=int, help='Batch size')
parser.add_argument('--datapath', default='../BraTS2018_Processed', type=str)
parser.add_argument('--dataname', default='BRATS2018', type=str)
parser.add_argument('--savepath', default='./output', type=str)
parser.add_argument('--resume', default=None, type=str)
parser.add_argument('--pretrain', default=None, type=str)
parser.add_argument('--lr', default=2e-4, type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--num_epochs', default=1000, type=int)
parser.add_argument('--iter_per_epoch', default=150, type=int)
parser.add_argument('--region_fusion_start_epoch', default=0, type=int)
parser.add_argument('--seed', default=1024, type=int)
path = os.path.dirname(__file__)

args = parser.parse_args()
setup(args, 'training')
args.train_transforms = 'Compose([RandCrop3D((128,128,128)), RandomRotion(10), RandomIntensityChange((0.1,0.1)), RandomFlip(0), NumpyType((np.float32, np.int64)),])'
args.test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'

ckpts = args.savepath
os.makedirs(ckpts, exist_ok=True)

writer = SummaryWriter(os.path.join(args.savepath, 'summary'))

masks = [[False, False, False, True], [False, True, False, False], [False, False, True, False],
         [True, False, False, False],
         [False, True, False, True], [False, True, True, False], [True, False, True, False], [False, False, True, True],
         [True, False, False, True], [True, True, False, False],
         [True, True, True, False], [True, False, True, True], [True, True, False, True], [False, True, True, True],
         [True, True, True, True]]
masks_torch = torch.from_numpy(np.array(masks))
mask_name = ['t2', 't1c', 't1', 'flair',
             't1cet2', 't1cet1', 'flairt1', 't1t2', 'flairt2', 'flairt1ce',
             'flairt1cet1', 'flairt1t2', 'flairt1cet2', 't1cet1t2',
             'flairt1cet1t2']
print(masks_torch.int())


def plot_results(mask_names, whole, core, enh, save_dir):
    try:
        x = np.arange(len(mask_names))
        width = 0.25

        fig, ax = plt.subplots(figsize=(15, 8))
        rects1 = ax.bar(x - width, whole, width, label='Whole Tumor', color='#1f77b4', alpha=0.85)
        rects2 = ax.bar(x, core, width, label='Tumor Core', color='#ff7f0e', alpha=0.85)
        rects3 = ax.bar(x + width, enh, width, label='Enhancing Tumor', color='#2ca02c', alpha=0.85)

        ax.set_ylabel('Dice Score')
        ax.set_title('Dice Scores Evaluation on Different Missing Modalities')
        ax.set_xticks(x)
        ax.set_xticklabels(mask_names, rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.set_ylim(0, 1.05)

        plt.tight_layout()
        save_path = os.path.join(save_dir, 'result_visualization_dice.png')
        plt.savefig(save_path, dpi=300)
        plt.close()        
        logging.info(f'Visualization saved to: {save_path}')
    except Exception as e:
        logging.error(f"Error plotting results: {e}")


def save_results_csv_extended(mask_names, d_whole, d_core, d_enh, h_whole, h_core, h_enh, save_dir):
    try:
        data = {
            'Mask': mask_names,
            'Dice_Whole': d_whole,
            'Dice_Core': d_core,
            'Dice_Enh': d_enh,
            'HD95_Whole': h_whole,
            'HD95_Core': h_core,
            'HD95_Enh': h_enh
        }
        df = pd.DataFrame(data)
        save_path = os.path.join(save_dir, 'test_results_extended.csv')
        df.to_csv(save_path, index=False)
        logging.info(f'Extended Results saved to CSV: {save_path}')
    except Exception as e:
        logging.error(f"Error saving extended CSV: {e}")




def main():
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    if args.dataname in ['BRATS2021', 'BRATS2020', 'BRATS2018']:
        num_cls = 4
    elif args.dataname == 'BRATS2015':
        num_cls = 5
    else:
        print('dataset is error')
        exit(0)

    model = mmformer.Model(num_cls=num_cls)
    print(model)
    model = torch.nn.DataParallel(model).cuda()

    hdal_loss = HDALLoss(
        region_channels=range(1, num_cls),
        include_boundary=True,
        use_ale=False,
        boundary_weight=1.0).cuda()

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)

    train_params = [
        {'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': hdal_loss.parameters(), 'lr': args.lr, 'weight_decay': 0}
    ]
    optimizer = torch.optim.Adam(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)

    if args.dataname in ['BRATS2020', 'BRATS2015']:
        train_file = 'train.txt'
        test_file = 'test.txt'
    elif args.dataname == 'BRATS2018':
        train_file = 'train3.txt'
        test_file = 'test3.txt'

    logging.info(str(args))
    train_set = Brats_loadall_nii(transforms=args.train_transforms, root=args.datapath, num_cls=num_cls,
                                  train_file=train_file)
    test_set = Brats_loadall_test_nii(transforms=args.test_transforms, root=args.datapath, test_file=test_file)

    train_loader = MultiEpochsDataLoader(
        dataset=train_set,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=True,
        shuffle=True,
        worker_init_fn=init_fn)

    test_loader = MultiEpochsDataLoader(
        dataset=test_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True)

    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            logging.info(f"=> loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume)
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optim_dict'])

            if 'hdal_loss' in checkpoint:
                hdal_loss.load_state_dict(checkpoint['hdal_loss'])
                logging.info("=> Loaded Learnable Loss Wrappers")
        else:
            logging.info(f"=> no checkpoint found at '{args.resume}'")

    start = time.time()
    torch.set_grad_enabled(True)

    if args.num_epochs > 0:
        logging.info('#############training############')
        iter_per_epoch = len(train_loader)
        train_iter = iter(train_loader)

        raw_dice_meters = [AverageMeter() for _ in range(num_cls)]
        raw_ce_meters = [AverageMeter() for _ in range(num_cls)]
        raw_bound_meters = [AverageMeter() for _ in range(num_cls)]

        for epoch in range(start_epoch, args.num_epochs):
            step_lr = lr_schedule(optimizer, epoch)
            writer.add_scalar('lr', step_lr, global_step=(epoch + 1))
            b = time.time()

            for m in raw_dice_meters + raw_ce_meters + raw_bound_meters: m.reset()

            for i in range(iter_per_epoch):
                step = (i + 1) + epoch * iter_per_epoch
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(train_loader)
                    data = next(train_iter)
                x, target, mask = data[:3]
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)                                       
                mask = mask.cuda(non_blocking=True)

                model.module.is_training = True
                fuse_pred, sep_preds, prm_preds = model(x, mask)

                fuse_adaptive_loss, hdal_info = hdal_loss(fuse_pred, target)

                sep_loss = torch.zeros(1).cuda().float()
                for sep_pred in sep_preds:
                    sep_loss += criterions.softmax_weighted_loss(sep_pred, target, num_cls=num_cls) +\
                                criterions.dice_loss(sep_pred, target, num_cls=num_cls)

                prm_loss = torch.zeros(1).cuda().float()
                for prm_pred in prm_preds:
                    prm_loss += criterions.softmax_weighted_loss(prm_pred, target, num_cls=num_cls) +\
                                criterions.dice_loss(prm_pred, target, num_cls=num_cls)

                if epoch < args.region_fusion_start_epoch:
                    loss = fuse_adaptive_loss * 0.0 + sep_loss + prm_loss
                else:
                    loss = fuse_adaptive_loss + sep_loss + prm_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                writer.add_scalar('loss/total', loss.item(), global_step=step)
                writer.add_scalar('loss/fuse_adaptive_total', fuse_adaptive_loss.item(), global_step=step)
                writer.add_scalar('hdal/dice', hdal_info['hdal/dice'].item(), global_step=step)
                writer.add_scalar('hdal/ce', hdal_info['hdal/ce'].item(), global_step=step)
                writer.add_scalar('hdal/boundary', hdal_info['hdal/boundary'].item(), global_step=step)

                if (i + 1) % 10 == 0:
                    logging.info(
                        f'Epoch {epoch + 1}/{args.num_epochs}, Iter {i + 1}/{iter_per_epoch}, Loss {loss.item():.4f}')

            with torch.no_grad():
                sigma = hdal_info['hdal/sigma']
                for idx, c in enumerate(range(1, num_cls)):
                    writer.add_scalar(f"hdal/sigma_cls{c}", sigma[idx].item(), epoch)

            logging.info('train time per epoch: {}'.format(time.time() - b))

            save_dict = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
                'hdal_loss': hdal_loss.state_dict(),
            }

            file_name = os.path.join(ckpts, 'model_last.pth')
            torch.save(save_dict, file_name)

            if (epoch + 1) % 50 == 0 or (epoch >= (args.num_epochs - 10)):
                file_name = os.path.join(ckpts, 'model_{}.pth'.format(epoch + 1))
                torch.save(save_dict, file_name)

    msg = 'total time: {:.4f} hours'.format((time.time() - start) / 3600)
    logging.info(msg)

    test_score_dice = AverageMeter()
    test_score_hd = AverageMeter()

    list_whole_dice = []
    list_core_dice = []
    list_enh_dice = []

    list_whole_hd = []
    list_core_hd = []
    list_enh_hd = []

    with torch.no_grad():
        logging.info('###########test set wi/wo postprocess###########')
        for i, mask in enumerate(masks):
            logging.info('Processing mask: {}'.format(mask_name[i]))

            dice_avg, hd_avg = test_softmax(
                test_loader,
                model,
                dataname=args.dataname,
                feature_mask=mask)


            list_whole_dice.append(dice_avg[0])
            list_core_dice.append(dice_avg[1])
            list_enh_dice.append(dice_avg[2])

            list_whole_hd.append(hd_avg[0])
            list_core_hd.append(hd_avg[1])
            list_enh_hd.append(hd_avg[2])

            test_score_dice.update(dice_avg)
            test_score_hd.update(hd_avg)

            logging.info(f"   -> [Dice] Whole: {dice_avg[0]:.4f}, Core: {dice_avg[1]:.4f}, Enh: {dice_avg[2]:.4f}")
            logging.info(f"   -> [HD95] Whole: {hd_avg[0]:.4f}, Core: {hd_avg[1]:.4f}, Enh: {hd_avg[2]:.4f}")

        logging.info('Avg Dice scores: {}'.format(test_score_dice.avg))
        logging.info('Avg HD95 scores: {}'.format(test_score_hd.avg))

        logging.info("Generating plots and saving extended CSV...")
        plot_results(mask_name, list_whole_dice, list_core_dice, list_enh_dice, args.savepath)
        save_results_csv_extended(mask_name, list_whole_dice, list_core_dice, list_enh_dice,
                                  list_whole_hd, list_core_hd, list_enh_hd, args.savepath)
        logging.info("Done!")


if __name__ == '__main__':
    main()
