import os
import time
import logging
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import numpy as np
import nibabel as nib
import scipy.misc
from medpy.metric import binary

cudnn.benchmark = True

path = os.path.dirname(__file__)
from utils.generate import generate_snapshot

patch_size = 128


def calculate_hd95(pred, target):
    if pred.sum() > 0 and target.sum() > 0:
        try:
            return binary.hd95(pred, target)
        except:
            return 0.0
    elif pred.sum() == 0 and target.sum() == 0:
        return 0.0
    else:
        return 373.0


def softmax_output_dice_class4(output, target):
    eps = 1e-8

    o_np = output.cpu().numpy().astype(int)
    t_np = target.cpu().numpy().astype(int)

    o1 = (output == 1).float()
    t1 = (target == 1).float()
    intersect1 = torch.sum(2 * (o1 * t1), dim=(1, 2, 3)) + eps
    denominator1 = torch.sum(o1, dim=(1, 2, 3)) + torch.sum(t1, dim=(1, 2, 3)) + eps
    ncr_net_dice = intersect1 / denominator1

    o2 = (output == 2).float()
    t2 = (target == 2).float()
    intersect2 = torch.sum(2 * (o2 * t2), dim=(1, 2, 3)) + eps
    denominator2 = torch.sum(o2, dim=(1, 2, 3)) + torch.sum(t2, dim=(1, 2, 3)) + eps
    edema_dice = intersect2 / denominator2

    o3 = (output == 3).float()
    t3 = (target == 3).float()
    intersect3 = torch.sum(2 * (o3 * t3), dim=(1, 2, 3)) + eps
    denominator3 = torch.sum(o3, dim=(1, 2, 3)) + torch.sum(t3, dim=(1, 2, 3)) + eps
    enhancing_dice = intersect3 / denominator3

    if torch.sum(o3) < 500:
        o4 = o3 * 0.0
    else:
        o4 = o3
    t4 = t3
    intersect4 = torch.sum(2 * (o4 * t4), dim=(1, 2, 3)) + eps
    denominator4 = torch.sum(o4, dim=(1, 2, 3)) + torch.sum(t4, dim=(1, 2, 3)) + eps
    enhancing_dice_postpro = intersect4 / denominator4

    o_whole = (output == 1) | (output == 2) | (output == 3)
    t_whole = (target == 1) | (target == 2) | (target == 3)

    o_core = (output == 1) | (output == 3)
    t_core = (target == 1) | (target == 3)

    o_enh = (output == 3)
    t_enh = (target == 3)

    def get_dice(o, t):
        o = o.float()
        t = t.float()
        return (torch.sum(2 * (o * t), dim=(1, 2, 3)) + eps) / (
                    torch.sum(o, dim=(1, 2, 3)) + torch.sum(t, dim=(1, 2, 3)) + eps)

    dice_whole = get_dice(o_whole, t_whole)
    dice_core = get_dice(o_core, t_core)

    hd_whole = calculate_hd95(o_whole.cpu().numpy()[0], t_whole.cpu().numpy()[0])
    hd_core = calculate_hd95(o_core.cpu().numpy()[0], t_core.cpu().numpy()[0])
    hd_enh = calculate_hd95(o_enh.cpu().numpy()[0], t_enh.cpu().numpy()[0])

    dice_evaluate = torch.tensor(
        [dice_whole.item(), dice_core.item(), enhancing_dice.item(), enhancing_dice_postpro.item()])

    hd_evaluate = torch.tensor([hd_whole, hd_core, hd_enh])

    dice_separate = torch.cat(
        (torch.unsqueeze(ncr_net_dice, 1), torch.unsqueeze(edema_dice, 1), torch.unsqueeze(enhancing_dice, 1)), dim=1)

    return dice_separate.cpu().numpy(), dice_evaluate.numpy(), hd_evaluate.numpy()


def softmax_output_dice_class5(output, target):
    return softmax_output_dice_class4(output, target)


def test_softmax(
        test_loader,
        model,
        dataname='BRATS2020',
        feature_mask=None,
        mask_name=None):
    H, W, T = 240, 240, 155
    model.eval()

    vals_dice = AverageMeter()
    vals_hd95 = AverageMeter()

    one_tensor = torch.ones(1, patch_size, patch_size, patch_size).float().cuda()

    if dataname in ['BRATS2021', 'BRATS2020', 'BRATS2018']:
        num_cls = 4
        class_evaluation = ['whole', 'core', 'enhancing', 'enhancing_postpro']
        hd_evaluation = ['whole', 'core', 'enhancing']
    elif dataname == 'BRATS2015':
        num_cls = 5

    for i, data in enumerate(test_loader):
        target = data[1].cuda()
        x = data[0].cuda()
        names = data[-1]
        if feature_mask is not None:
            mask = torch.from_numpy(np.array(feature_mask))
            mask = torch.unsqueeze(mask, dim=0).repeat(len(names), 1)
        else:
            mask = data[2]
        mask = mask.cuda()
        _, _, H, W, Z = x.size()

        h_cnt = int(np.ceil((H - patch_size) / (patch_size * (1 - 0.5))))
        h_idx_list = range(0, h_cnt)
        h_idx_list = [h_idx * int(patch_size * (1 - 0.5)) for h_idx in h_idx_list]
        h_idx_list.append(H - patch_size)

        w_cnt = int(np.ceil((W - patch_size) / (patch_size * (1 - 0.5))))
        w_idx_list = range(0, w_cnt)
        w_idx_list = [w_idx * int(patch_size * (1 - 0.5)) for w_idx in w_idx_list]
        w_idx_list.append(W - patch_size)

        z_cnt = int(np.ceil((Z - patch_size) / (patch_size * (1 - 0.5))))
        z_idx_list = range(0, z_cnt)
        z_idx_list = [z_idx * int(patch_size * (1 - 0.5)) for z_idx in z_idx_list]
        z_idx_list.append(Z - patch_size)

        weight1 = torch.zeros(1, 1, H, W, Z).float().cuda()
        for h in h_idx_list:
            for w in w_idx_list:
                for z in z_idx_list:
                    weight1[:, :, h:h + patch_size, w:w + patch_size, z:z + patch_size] += one_tensor
        weight = weight1.repeat(len(names), num_cls, 1, 1, 1)

        pred = torch.zeros(len(names), num_cls, H, W, Z).float().cuda()
        model.module.is_training = False
        for h in h_idx_list:
            for w in w_idx_list:
                for z in z_idx_list:
                    x_input = x[:, :, h:h + patch_size, w:w + patch_size, z:z + patch_size]
                    pred_part = model(x_input, mask)
                    pred[:, :, h:h + patch_size, w:w + patch_size, z:z + patch_size] += pred_part
        pred = pred / weight
        pred = pred[:, :, :H, :W, :T]
        pred = torch.argmax(pred, dim=1)                

        _, scores_dice, scores_hd95 = softmax_output_dice_class4(pred, target)

        for k, name in enumerate(names):
            msg = 'Subject {}/{}, {}/{}'.format((i + 1), len(test_loader), (k + 1), len(names))
            msg += '{:>20}, '.format(name)

            vals_dice.update(scores_dice)
            vals_hd95.update(scores_hd95)

            msg += 'Dice: ' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, scores_dice)])
            msg += ' | HD95: ' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(hd_evaluation, scores_hd95)])
            logging.info(msg)

    msg = 'Average scores:\n'
    msg += 'Dice: ' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, vals_dice.avg)]) + '\n'
    msg += 'HD95: ' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(hd_evaluation, vals_hd95.avg)])
    print(msg)

    model.train()
    return vals_dice.avg, vals_hd95.avg


class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
