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
from utils.parser import setup
from utils.lr_scheduler import LR_Scheduler, record_loss, MultiEpochsDataLoader
from predict import AverageMeter, test_softmax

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
        save_path = os.path.join(save_dir, 'result_visualization.png')
        plt.savefig(save_path, dpi=300)
        plt.close()               
        logging.info(f'Visualization saved to: {save_path}')
    except Exception as e:
        logging.error(f"Error plotting results: {e}")


def save_results_csv(mask_names, whole, core, enh, save_dir):
    try:
        data = {
            'Mask': mask_names,
            'Whole Tumor': whole,
            'Tumor Core': core,
            'Enhancing Tumor': enh
        }
        df = pd.DataFrame(data)
        save_path = os.path.join(save_dir, 'test_results.csv')
        df.to_csv(save_path, index=False)
        logging.info(f'Results saved to CSV: {save_path}')
    except Exception as e:
        logging.error(f"Error saving CSV: {e}")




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

    lr_schedule = LR_Scheduler(args.lr, args.num_epochs)
    train_params = [{'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay}]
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

    if args.resume is not None:
        if os.path.isfile(args.resume):
            logging.info(f"=> loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume)
            logging.info('best epoch: {}'.format(checkpoint['epoch']))
            model.load_state_dict(checkpoint['state_dict'])
        else:
            logging.info(f"=> no checkpoint found at '{args.resume}'")

    start = time.time()
    torch.set_grad_enabled(True)

    if args.num_epochs > 0:
        logging.info('#############training############')
        iter_per_epoch = len(train_loader)
        train_iter = iter(train_loader)
        for epoch in range(args.num_epochs):
            step_lr = lr_schedule(optimizer, epoch)
            writer.add_scalar('lr', step_lr, global_step=(epoch + 1))
            b = time.time()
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

                fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target, num_cls=num_cls)
                fuse_dice_loss = criterions.dice_loss(fuse_pred, target, num_cls=num_cls)
                fuse_loss = fuse_cross_loss + fuse_dice_loss

                sep_cross_loss = torch.zeros(1).cuda().float()
                sep_dice_loss = torch.zeros(1).cuda().float()
                for sep_pred in sep_preds:
                    sep_cross_loss += criterions.softmax_weighted_loss(sep_pred, target, num_cls=num_cls)
                    sep_dice_loss += criterions.dice_loss(sep_pred, target, num_cls=num_cls)
                sep_loss = sep_cross_loss + sep_dice_loss

                prm_cross_loss = torch.zeros(1).cuda().float()
                prm_dice_loss = torch.zeros(1).cuda().float()
                for prm_pred in prm_preds:
                    prm_cross_loss += criterions.softmax_weighted_loss(prm_pred, target, num_cls=num_cls)
                    prm_dice_loss += criterions.dice_loss(prm_pred, target, num_cls=num_cls)
                prm_loss = prm_cross_loss + prm_dice_loss

                if epoch < args.region_fusion_start_epoch:
                    loss = fuse_loss * 0.0 + sep_loss + prm_loss
                else:
                    loss = fuse_loss + sep_loss + prm_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                writer.add_scalar('loss', loss.item(), global_step=step)

                if (i + 1) % 10 == 0:                 
                    logging.info(
                        f'Epoch {epoch + 1}/{args.num_epochs}, Iter {i + 1}/{iter_per_epoch}, Loss {loss.item():.4f}')

            logging.info('train time per epoch: {}'.format(time.time() - b))

            file_name = os.path.join(ckpts, 'model_last.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
            }, file_name)

            if (epoch + 1) % 50 == 0 or (epoch >= (args.num_epochs - 10)):
                file_name = os.path.join(ckpts, 'model_{}.pth'.format(epoch + 1))
                torch.save({
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'optim_dict': optimizer.state_dict(),
                }, file_name)

    msg = 'total time: {:.4f} hours'.format((time.time() - start) / 3600)
    logging.info(msg)

    test_score = AverageMeter()

    list_whole = []
    list_core = []
    list_enh = []

    with torch.no_grad():
        logging.info('###########test set wi/wo postprocess###########')
        for i, mask in enumerate(masks):
            logging.info('Processing mask: {}'.format(mask_name[i]))
            dice_score = test_softmax(
                test_loader,
                model,
                dataname=args.dataname,
                feature_mask=mask)

            list_whole.append(dice_score[0])
            list_core.append(dice_score[1])
            list_enh.append(dice_score[2])

            test_score.update(dice_score)

            logging.info(f"   -> Whole: {dice_score[0]:.4f}, Core: {dice_score[1]:.4f}, Enh: {dice_score[2]:.4f}")

        logging.info('Avg scores: {}'.format(test_score.avg))

        logging.info("Generating plots and saving CSV...")
        plot_results(mask_name, list_whole, list_core, list_enh, args.savepath)
        save_results_csv(mask_name, list_whole, list_core, list_enh, args.savepath)
        logging.info("Done!")


if __name__ == '__main__':
    main()
