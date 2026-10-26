# coding=utf-8
import argparse
import os
import time
import logging
import random
import numpy as np
import pandas as pd                                                  
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure

import torch
import torch.optim
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import models
from data.transforms import *
from data.datasets_nii import Brats_loadall_nii, Brats_loadall_test_nii
from data.data_utils import init_fn
from utils import Parser, criterions
from utils.hdal_loss import HDALLoss
from utils.parser import setup
from utils.lr_scheduler import LR_Scheduler, record_loss, MultiEpochsDataLoader
from predict import AverageMeter, test_softmax


class BoundaryLoss(nn.Module):
    def __init__(self):
        super(BoundaryLoss, self).__init__()

    def forward(self, probs, target):
        batch_loss = probs.new_tensor(0.0)
        for i in range(probs.shape[0]):
            gt = target[i, 0].detach().cpu().numpy().astype(np.uint8)
            dist = self._normalized_boundary_map(gt)
            dist_t = torch.from_numpy(dist).to(device=probs.device, dtype=probs.dtype)
            error = torch.abs(probs[i, 0] - target[i, 0])
            batch_loss = batch_loss + torch.mean(error * dist_t)
        return batch_loss / probs.shape[0]

    @staticmethod
    def _normalized_boundary_map(gt, eps=1e-7):
        if gt.sum() == 0:
            return np.zeros_like(gt, dtype=np.float32)
        mask = gt.astype(bool)
        structure = generate_binary_structure(mask.ndim, 1)
        boundary = mask & ~binary_erosion(mask, structure=structure, border_value=1)
        if not boundary.any():
            return np.zeros_like(gt, dtype=np.float32)
        dist = distance_transform_edt(~boundary)
        max_dist = float(dist.max())
        if max_dist > 0.0:
            dist = dist / (max_dist + eps)
        return dist.astype(np.float32)


class LearnableLossWrapper(nn.Module):
    def __init__(self, task_num=3):
        super(LearnableLossWrapper, self).__init__()
        self.log_vars = nn.Parameter(torch.zeros((task_num)))

    def forward(self, losses):
        device = losses[0].device
        stds = torch.exp(self.log_vars).to(device)
        loss_sum = 0
        for i, loss in enumerate(losses):
            precision = 0.5 / (stds[i] ** 2)                                                          
            loss_sum += precision * loss + self.log_vars[i]
        return loss_sum


parser = argparse.ArgumentParser()
parser.add_argument('-batch_size', '--batch_size', default=1, type=int, help='Batch size')
parser.add_argument('--datapath', default='../data/BraTS2021_process', type=str)
parser.add_argument('--dataname', default='BRATS2020', type=str)
parser.add_argument('--savepath', default='./output_2021_experiment_150epochs', type=str)
parser.add_argument('--resume', default=None, type=str)
parser.add_argument('--pretrain', default=None, type=str)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--num_epochs', default=300, type=int)
parser.add_argument('--iter_per_epoch', default=150, type=int)
parser.add_argument('--region_fusion_start_epoch', default=100, type=int)
parser.add_argument('--seed', default=1024, type=int)
path = os.path.dirname(__file__)

args = parser.parse_args()
setup(args, 'training')

args.train_transforms = 'Compose([RandCrop3D((80,80,80)), RandomRotion(10), RandomIntensityChange((0.1,0.1)), RandomFlip(0), NumpyType((np.float32, np.int64)),])'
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


def main():
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    if args.dataname in ['BRATS2020', 'BRATS2018']:
        num_cls = 4
    elif args.dataname == 'BRATS2015':
        num_cls = 5
    else:
        print('dataset is error')
        exit(0)

    model = models.Model(num_cls=num_cls)
    model = torch.nn.DataParallel(model).cuda()

    hdal_loss = HDALLoss(
        region_channels=range(1, 4),
        include_boundary=True,
        use_ale=True,
        tau=1.0).cuda()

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

    train_loader = MultiEpochsDataLoader(dataset=train_set, batch_size=args.batch_size, num_workers=8, pin_memory=True,
                                         shuffle=True, worker_init_fn=init_fn)
    test_loader = MultiEpochsDataLoader(dataset=test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    if args.resume is not None:
        if not os.path.isfile(args.resume):
            print(f"鉂?Error: Checkpoint not found at {args.resume}")
            return

        checkpoint = torch.load(args.resume)
        logging.info('Loading checkpoint from epoch: {}'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['state_dict'])

        if 'hdal_loss' in checkpoint:
            hdal_loss.load_state_dict(checkpoint['hdal_loss'])

        test_score = AverageMeter()
        results_list = []
        with torch.no_grad():
            logging.info('########### Start Evaluation (Resume Mode) ###########')
            for i, mask in enumerate(masks):
                name = mask_name[i]
                logging.info(f'Testing Scenario [{i + 1}/15]: {name}')

                scores = test_softmax(test_loader, model, dataname=args.dataname, feature_mask=mask, mask_name=name)
                test_score.update(scores)

                dice_avg = np.mean(scores[:3])
                results_list.append({
                    'Scenario': name,
                    'Dice_Avg': dice_avg,
                    'Dice_WT (Whole)': scores[0],
                    'Dice_TC (Core)': scores[1],
                    'Dice_ET (Enhancing)': scores[2],
                    'Dice_ET_postpro': scores[3],
                    'HD95_WT': scores[4],
                    'HD95_TC': scores[5],
                    'HD95_ET': scores[6],
                    'HD95_ET_postpro': scores[7]
                })

            logging.info('Avg scores: {}'.format(test_score.avg))
            csv_path = os.path.join(args.savepath, '15_scenarios_result.csv')
            pd.DataFrame(results_list).to_csv(csv_path, index=False)
            print(f"鉁?Results saved to: {csv_path}")
            exit(0)                   
    start = time.time()
    torch.set_grad_enabled(True)
    logging.info('############# Training Start (Hybrid Adaptive Loss) ############')
    iter_per_epoch = args.iter_per_epoch
    train_iter = iter(train_loader)

    hdal_loss.train()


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

            if hasattr(model, 'module'):
                model.module.is_training = True
            else:
                model.is_training = True

            fuse_pred, sep_preds, prm_preds = model(x, mask)

            fuse_total_loss, hdal_info = hdal_loss(fuse_pred, target)

            sep_loss = torch.zeros(1).cuda().float()
            for sep_pred in sep_preds:
                sep_loss += criterions.softmax_weighted_loss(sep_pred, target, num_cls=num_cls)
                sep_loss += criterions.dice_loss(sep_pred, target, num_cls=num_cls)

            prm_loss = torch.zeros(1).cuda().float()
            for prm_pred in prm_preds:
                prm_loss += criterions.softmax_weighted_loss(prm_pred, target, num_cls=num_cls)
                prm_loss += criterions.dice_loss(prm_pred, target, num_cls=num_cls)

            if epoch < args.region_fusion_start_epoch:
                loss = fuse_total_loss * 0.0 + sep_loss + prm_loss
            else:
                loss = fuse_total_loss + sep_loss + prm_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            writer.add_scalar('loss/total', loss.item(), global_step=step)

            with torch.no_grad():
                sigma = hdal_info['hdal/sigma']
                for idx, n in enumerate(['NCR', 'ED', 'ET']):
                    writer.add_scalar(f'hdal/sigma_{n}', sigma[idx].item(), global_step=step)
                for key in ('ce', 'dice', 'boundary'):
                    writer.add_scalar(f'hdal/{key}', hdal_info[f'hdal/{key}'].item(), global_step=step)
                    writer.add_scalar(f'hdal/lambda_{key}', hdal_info[f'hdal/lambda_{key}'].item(), global_step=step)

            with torch.no_grad():
                pass

            msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, Main {:.4f}'.format(
                (epoch + 1), args.num_epochs, (i + 1), iter_per_epoch, loss.item(), fuse_total_loss.item())
            logging.info(msg)

        logging.info('Epoch Time: {:.4f} s'.format(time.time() - b))

        file_name = os.path.join(ckpts, 'model_last.pth')
        state = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'hdal_loss': hdal_loss.state_dict(),
        }
        torch.save(state, file_name)

        if (epoch + 1) % 50 == 0 or (epoch >= (args.num_epochs - 10)):
            torch.save(state, os.path.join(ckpts, 'model_{}.pth'.format(epoch + 1)))

    logging.info('total time: {:.4f} hours'.format((time.time() - start) / 3600))

    test_score = AverageMeter()
    results_list = []
    with torch.no_grad():
        logging.info('########### Start Final Evaluation (Post-Training) ###########')
        for i, mask in enumerate(masks):
            name = mask_name[i]
            logging.info(f'Testing Scenario [{i + 1}/15]: {name}')
            scores = test_softmax(test_loader, model, dataname=args.dataname, feature_mask=mask, mask_name=name)
            test_score.update(scores)

            dice_avg = np.mean(scores[:3])
            results_list.append({
                'Scenario': name,
                'Dice_Avg': dice_avg,
                'Dice_WT (Whole)': scores[0],
                'Dice_TC (Core)': scores[1],
                'Dice_ET (Enhancing)': scores[2],
                'Dice_ET_postpro': scores[3],
                'HD95_WT': scores[4],
                'HD95_TC': scores[5],
                'HD95_ET': scores[6],
                'HD95_ET_postpro': scores[7]
            })

        logging.info('Avg scores: {}'.format(test_score.avg))
        csv_path = os.path.join(args.savepath, '15_scenarios_result.csv')
        pd.DataFrame(results_list).to_csv(csv_path, index=False)
        print(f"鉁?Final results saved to: {csv_path}")


if __name__ == '__main__':
    main()
