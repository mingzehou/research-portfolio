# coding=utf-8
import argparse
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.backends.cudnn as cudnn

import mmformer
from data.datasets_nii import Brats_loadall_test_nii
from data.transforms import *
from utils.parser import setup
from utils.lr_scheduler import MultiEpochsDataLoader
from predict import AverageMeter, test_softmax

cudnn.benchmark = True

parser = argparse.ArgumentParser()
parser.add_argument('--datapath',  required=True,       type=str)
parser.add_argument('--dataname',  default='BRATS2018', type=str)
parser.add_argument('--savepath',  required=True,       type=str)
parser.add_argument('--resume',    required=True,       type=str)
parser.add_argument('--num_cls',   default=4,           type=int)
args = parser.parse_args()

os.makedirs(args.savepath, exist_ok=True)
setup(args, 'test')                                              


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
mask_name = [
    't2', 't1c', 't1', 'flair',
    't1cet2', 't1cet1', 'flairt1', 't1t2', 'flairt2', 'flairt1ce',
    'flairt1cet1', 'flairt1t2', 'flairt1cet2', 't1cet1t2',
    'flairt1cet1t2',
]


def safe_get_scores(ret):
    if isinstance(ret, tuple) and len(ret) == 2:
        dice, hd = ret
        dice = np.array(dice)
        hd   = np.array(hd)
        return dice, hd
    else:
        dice = np.array(ret)
        return dice, None


def plot_results(mask_names, whole, core, enh, save_dir, tag='dice'):
    try:
        x     = np.arange(len(mask_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.bar(x - width, whole, width, label='Whole Tumor',     color='#1f77b4', alpha=0.85)
        ax.bar(x,          core,  width, label='Tumor Core',      color='#ff7f0e', alpha=0.85)
        ax.bar(x + width,  enh,   width, label='Enhancing Tumor', color='#2ca02c', alpha=0.85)
        ylabel = 'Dice Score' if tag == 'dice' else 'HD95 (mm)'
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} on Different Missing Modality Scenarios')
        ax.set_xticks(x)
        ax.set_xticklabels(mask_names, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        if tag == 'dice':
            ax.set_ylim(0, 1.05)
        plt.tight_layout()
        path = os.path.join(save_dir, f'result_{tag}.png')
        plt.savefig(path, dpi=150)
        plt.close()
        logging.info(f'Plot saved: {path}')
    except Exception as e:
        logging.error(f'Plot error: {e}')


def save_csv(mask_names, d_w, d_c, d_e, h_w, h_c, h_e, save_dir):
    try:
        data = {'Mask': mask_names,
                'Dice_Whole': d_w, 'Dice_Core': d_c, 'Dice_Enh': d_e}
        if h_w is not None:
            data.update({'HD95_Whole': h_w, 'HD95_Core': h_c, 'HD95_Enh': h_e})
        df = pd.DataFrame(data)
        path = os.path.join(save_dir, 'test_results.csv')
        df.to_csv(path, index=False)
        logging.info(f'CSV saved: {path}')
        print(df.to_string(index=False))
    except Exception as e:
        logging.error(f'CSV error: {e}')


def main():
    num_cls = args.num_cls
    if args.dataname in ['BRATS2021', 'BRATS2020', 'BRATS2018']:
        num_cls = 4
    elif args.dataname == 'BRATS2015':
        num_cls = 5

    model = mmformer.Model(num_cls=num_cls)
    model = torch.nn.DataParallel(model).cuda()

    if not os.path.isfile(args.resume):
        print(f'[ERROR] checkpoint not found: {args.resume}')
        return
    logging.info(f'Loading checkpoint: {args.resume}')
    ckpt = torch.load(args.resume, map_location='cuda')
    model.load_state_dict(ckpt['state_dict'])
    logging.info(f'Checkpoint epoch: {ckpt.get("epoch", "unknown")}')

    test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'
    test_file = 'test3.txt' if args.dataname == 'BRATS2018' else 'test.txt'
    test_set = Brats_loadall_test_nii(
        transforms=test_transforms,
        root=args.datapath,
        test_file=test_file)
    test_loader = MultiEpochsDataLoader(
        dataset=test_set, batch_size=1,
        shuffle=False, num_workers=0, pin_memory=True)

    dice_meter = AverageMeter()
    list_d_w, list_d_c, list_d_e = [], [], []
    list_h_w, list_h_c, list_h_e = [], [], []
    has_hd = False

    with torch.no_grad():
        logging.info('========== Evaluation Start ==========')
        for i, mask in enumerate(masks):
            logging.info(f'--- Mask: {mask_name[i]} ---')

            ret = test_softmax(
                test_loader, model,
                dataname=args.dataname,
                feature_mask=mask)

            dice, hd = safe_get_scores(ret)

            d_w = float(dice[0])
            d_c = float(dice[1])
            d_e = float(dice[2])
            list_d_w.append(d_w)
            list_d_c.append(d_c)
            list_d_e.append(d_e)
            dice_meter.update(dice)

            msg = f'  Dice -> Whole:{d_w:.4f}  Core:{d_c:.4f}  Enh:{d_e:.4f}'

            if hd is not None:
                has_hd = True
                h_w = float(hd[0])
                h_c = float(hd[1])
                h_e = float(hd[2])
                list_h_w.append(h_w)
                list_h_c.append(h_c)
                list_h_e.append(h_e)
                msg += f'  |  HD95 -> Whole:{h_w:.2f}  Core:{h_c:.2f}  Enh:{h_e:.2f}'
            else:
                list_h_w.append(None); list_h_c.append(None); list_h_e.append(None)

            logging.info(msg)
            print(msg)

        avg = dice_meter.avg
        logging.info(f'======== Average Dice: Whole={avg[0]:.4f} Core={avg[1]:.4f} Enh={avg[2]:.4f} ========')
        print(f'\nAverage Dice:  Whole={avg[0]:.4f}  Core={avg[1]:.4f}  Enh={avg[2]:.4f}')

        h_w_out = list_h_w if has_hd else [None]*len(masks)
        h_c_out = list_h_c if has_hd else [None]*len(masks)
        h_e_out = list_h_e if has_hd else [None]*len(masks)

        plot_results(mask_name, list_d_w, list_d_c, list_d_e, args.savepath, tag='dice')
        if has_hd:
            plot_results(mask_name, list_h_w, list_h_c, list_h_e, args.savepath, tag='hd95')
        save_csv(mask_name, list_d_w, list_d_c, list_d_e,
                 h_w_out, h_c_out, h_e_out, args.savepath)

        logging.info('========== Done ==========')


if __name__ == '__main__':
    main()
