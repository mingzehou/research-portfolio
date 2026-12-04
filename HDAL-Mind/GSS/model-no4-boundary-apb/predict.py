import os
import time
import logging
import csv
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import numpy as np
from medpy.metric.binary import hd95

cudnn.benchmark = True

path = os.path.dirname(__file__)



def softmax_output_dice_class4(output, target):
    eps = 1e-8
    o1 = (output == 1).float()
    t1 = (target == 1).float()
    intersect1    = torch.sum(2 * (o1 * t1), dim=(1, 2, 3)) + eps
    denominator1  = torch.sum(o1, dim=(1, 2, 3)) + torch.sum(t1, dim=(1, 2, 3)) + eps
    ncr_net_dice  = intersect1 / denominator1

    o2 = (output == 2).float()
    t2 = (target == 2).float()
    intersect2   = torch.sum(2 * (o2 * t2), dim=(1, 2, 3)) + eps
    denominator2 = torch.sum(o2, dim=(1, 2, 3)) + torch.sum(t2, dim=(1, 2, 3)) + eps
    edema_dice   = intersect2 / denominator2

    o3 = (output == 3).float()
    t3 = (target == 3).float()
    intersect3      = torch.sum(2 * (o3 * t3), dim=(1, 2, 3)) + eps
    denominator3    = torch.sum(o3, dim=(1, 2, 3)) + torch.sum(t3, dim=(1, 2, 3)) + eps
    enhancing_dice  = intersect3 / denominator3

    if torch.sum(o3) < 500:
        o4 = o3 * 0.0
    else:
        o4 = o3
    t4 = t3
    intersect4              = torch.sum(2 * (o4 * t4), dim=(1, 2, 3)) + eps
    denominator4            = torch.sum(o4, dim=(1, 2, 3)) + torch.sum(t4, dim=(1, 2, 3)) + eps
    enhancing_dice_postpro  = intersect4 / denominator4

    o_whole           = o1 + o2 + o3
    t_whole           = t1 + t2 + t3
    intersect_whole   = torch.sum(2 * (o_whole * t_whole), dim=(1, 2, 3)) + eps
    denominator_whole = torch.sum(o_whole, dim=(1, 2, 3)) + torch.sum(t_whole, dim=(1, 2, 3)) + eps
    dice_whole        = intersect_whole / denominator_whole

    o_core           = o1 + o3
    t_core           = t1 + t3
    intersect_core   = torch.sum(2 * (o_core * t_core), dim=(1, 2, 3)) + eps
    denominator_core = torch.sum(o_core, dim=(1, 2, 3)) + torch.sum(t_core, dim=(1, 2, 3)) + eps
    dice_core        = intersect_core / denominator_core

    dice_separate = torch.cat((
        torch.unsqueeze(ncr_net_dice,  1),
        torch.unsqueeze(edema_dice,    1),
        torch.unsqueeze(enhancing_dice, 1)), dim=1)

    dice_evaluate = torch.cat((
        torch.unsqueeze(dice_whole,             1),
        torch.unsqueeze(dice_core,              1),
        torch.unsqueeze(enhancing_dice,         1),
        torch.unsqueeze(enhancing_dice_postpro, 1)), dim=1)

    return dice_separate.cpu().numpy(), dice_evaluate.cpu().numpy()


def softmax_output_dice_class5(output, target):
    eps = 1e-8
    o1 = (output == 1).float()
    t1 = (target == 1).float()
    intersect1    = torch.sum(2 * (o1 * t1), dim=(1, 2, 3)) + eps
    denominator1  = torch.sum(o1, dim=(1, 2, 3)) + torch.sum(t1, dim=(1, 2, 3)) + eps
    necrosis_dice = intersect1 / denominator1

    o2 = (output == 2).float()
    t2 = (target == 2).float()
    intersect2   = torch.sum(2 * (o2 * t2), dim=(1, 2, 3)) + eps
    denominator2 = torch.sum(o2, dim=(1, 2, 3)) + torch.sum(t2, dim=(1, 2, 3)) + eps
    edema_dice   = intersect2 / denominator2

    o3 = (output == 3).float()
    t3 = (target == 3).float()
    intersect3          = torch.sum(2 * (o3 * t3), dim=(1, 2, 3)) + eps
    denominator3        = torch.sum(o3, dim=(1, 2, 3)) + torch.sum(t3, dim=(1, 2, 3)) + eps
    non_enhancing_dice  = intersect3 / denominator3

    o4 = (output == 4).float()
    t4 = (target == 4).float()
    intersect4      = torch.sum(2 * (o4 * t4), dim=(1, 2, 3)) + eps
    denominator4    = torch.sum(o4, dim=(1, 2, 3)) + torch.sum(t4, dim=(1, 2, 3)) + eps
    enhancing_dice  = intersect4 / denominator4

    if torch.sum(o4) < 500:
        o5 = o4 * 0
    else:
        o5 = o4
    t5 = t4
    intersect5              = torch.sum(2 * (o5 * t5), dim=(1, 2, 3)) + eps
    denominator5            = torch.sum(o5, dim=(1, 2, 3)) + torch.sum(t5, dim=(1, 2, 3)) + eps
    enhancing_dice_postpro  = intersect5 / denominator5

    o_whole           = o1 + o2 + o3 + o4
    t_whole           = t1 + t2 + t3 + t4
    intersect_whole   = torch.sum(2 * (o_whole * t_whole), dim=(1, 2, 3)) + eps
    denominator_whole = torch.sum(o_whole, dim=(1, 2, 3)) + torch.sum(t_whole, dim=(1, 2, 3)) + eps
    dice_whole        = intersect_whole / denominator_whole

    o_core           = o1 + o3 + o4
    t_core           = t1 + t3 + t4
    intersect_core   = torch.sum(2 * (o_core * t_core), dim=(1, 2, 3)) + eps
    denominator_core = torch.sum(o_core, dim=(1, 2, 3)) + torch.sum(t_core, dim=(1, 2, 3)) + eps
    dice_core        = intersect_core / denominator_core

    dice_separate = torch.cat((
        torch.unsqueeze(necrosis_dice,      1),
        torch.unsqueeze(edema_dice,         1),
        torch.unsqueeze(non_enhancing_dice, 1),
        torch.unsqueeze(enhancing_dice,     1)), dim=1)

    dice_evaluate = torch.cat((
        torch.unsqueeze(dice_whole,             1),
        torch.unsqueeze(dice_core,              1),
        torch.unsqueeze(enhancing_dice,         1),
        torch.unsqueeze(enhancing_dice_postpro, 1)), dim=1)

    return dice_separate.cpu().numpy(), dice_evaluate.cpu().numpy()



_PENALTY_HD95 = np.sqrt(240**2 + 240**2 + 155**2)


def _calc_hd95(pred_mask, gt_mask):
    pred_empty = pred_mask.sum() == 0
    gt_empty   = gt_mask.sum() == 0
    if pred_empty and gt_empty:
        return 0.0
    if pred_empty or gt_empty:
        return _PENALTY_HD95
    return float(hd95(pred_mask, gt_mask))


def compute_hd95_class4(output, target):
    if torch.is_tensor(output):
        output = output.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()

    results = []
    for b in range(output.shape[0]):
        pred = output[b]
        gt   = target[b]

        hd_whole = _calc_hd95(
            ((pred == 1) | (pred == 2) | (pred == 3)).astype(np.uint8),
            ((gt   == 1) | (gt   == 2) | (gt   == 3)).astype(np.uint8))

        hd_core = _calc_hd95(
            ((pred == 1) | (pred == 3)).astype(np.uint8),
            ((gt   == 1) | (gt   == 3)).astype(np.uint8))

        hd_et = _calc_hd95(
            (pred == 3).astype(np.uint8),
            (gt   == 3).astype(np.uint8))

        results.append([hd_whole, hd_core, hd_et])

    return np.array(results)



def test_softmax(
        test_loader,
        model,
        dataname='BRATS2020',
        feature_mask=None,
        mask_name=None,
        savepath=None):

    H, W, T = 240, 240, 155
    model.eval()

    vals_evaluation = AverageMeter()
    vals_separate   = AverageMeter()
    vals_hd95       = AverageMeter()

    one_tensor = torch.ones(1, 80, 80, 80).float().cuda()

    if dataname in ['BRATS2020', 'BRATS2018']:
        num_cls          = 4
        class_evaluation = ('whole', 'core', 'enhancing', 'enhancing_postpro')
        class_separate   = ('ncr_net', 'edema', 'enhancing')
        class_hd95       = ('hd95_whole', 'hd95_core', 'hd95_enhancing')
    elif dataname == 'BRATS2015':
        num_cls          = 5
        class_evaluation = ('whole', 'core', 'enhancing', 'enhancing_postpro')
        class_separate   = ('necrosis', 'edema', 'non_enhancing', 'enhancing')
        class_hd95       = ('hd95_whole', 'hd95_core', 'hd95_enhancing')

    all_results = []

    for i, data in enumerate(test_loader):
        target = data[1].cuda()
        x      = data[0].cuda()
        names  = data[-1]

        if feature_mask is not None:
            mask = torch.from_numpy(np.array(feature_mask))
            mask = torch.unsqueeze(mask, dim=0).repeat(len(names), 1)
        else:
            mask = data[2]
        mask = mask.cuda()

        _, _, H, W, Z = x.size()

        def make_idx_list(dim_size):
            cnt     = int(np.ceil((dim_size - 80) / (80 * 0.5)))
            idx_lst = [k * int(80 * 0.5) for k in range(cnt)]
            idx_lst.append(dim_size - 80)
            return idx_lst

        h_idx_list = make_idx_list(H)
        w_idx_list = make_idx_list(W)
        z_idx_list = make_idx_list(Z)

        weight1 = torch.zeros(1, 1, H, W, Z).float().cuda()
        for h in h_idx_list:
            for w in w_idx_list:
                for z in z_idx_list:
                    weight1[:, :, h:h+80, w:w+80, z:z+80] += one_tensor
        weight = weight1.repeat(len(names), num_cls, 1, 1, 1)

        pred = torch.zeros(len(names), num_cls, H, W, Z).float().cuda()
        model.module.is_training = False
        with torch.no_grad():
            for h in h_idx_list:
                for w in w_idx_list:
                    for z in z_idx_list:
                        x_input   = x[:, :, h:h+80, w:w+80, z:z+80]
                        pred_part = model(x_input, mask)
                        pred[:, :, h:h+80, w:w+80, z:z+80] += pred_part

        pred = pred / weight
        pred = pred[:, :, :H, :W, :T]
        pred = torch.argmax(pred, dim=1)

        if dataname in ['BRATS2020', 'BRATS2018']:
            scores_separate, scores_evaluation = softmax_output_dice_class4(pred, target)
        elif dataname == 'BRATS2015':
            scores_separate, scores_evaluation = softmax_output_dice_class5(pred, target)

        scores_hd95 = compute_hd95_class4(pred, target)

        for k, name in enumerate(names):
            vals_separate.update(scores_separate[k])
            vals_evaluation.update(scores_evaluation[k])
            vals_hd95.update(scores_hd95[k])

            msg  = 'Subject {}/{}, {}/{}, {:>30} | '.format(
                (i+1), len(test_loader), (k+1), len(names), name)
            msg += 'Dice: ' + ', '.join(
                ['{}: {:.4f}'.format(c, v)
                 for c, v in zip(class_evaluation, scores_evaluation[k])])
            msg += ' | HD95: ' + ', '.join(
                ['{}: {:.2f}'.format(c, v)
                 for c, v in zip(class_hd95, scores_hd95[k])])
            logging.info(msg)

            all_results.append({
                'name':                  name,
                'mask':                  mask_name,
                'dice_whole':            float(scores_evaluation[k][0]),
                'dice_core':             float(scores_evaluation[k][1]),
                'dice_enhancing':        float(scores_evaluation[k][2]),
                'dice_enhancing_postpro':float(scores_evaluation[k][3]),
                'hd95_whole':            float(scores_hd95[k][0]),
                'hd95_core':             float(scores_hd95[k][1]),
                'hd95_enhancing':        float(scores_hd95[k][2]),
            })

    msg  = '[{}] Avg Dice: '.format(mask_name)
    msg += ', '.join(['{}: {:.4f}'.format(c, v)
                      for c, v in zip(class_evaluation, vals_evaluation.avg)])
    msg += ' | Avg HD95: '
    msg += ', '.join(['{}: {:.2f}'.format(c, v)
                      for c, v in zip(class_hd95, vals_hd95.avg)])
    logging.info(msg)
    print(msg)

    if savepath is not None and len(all_results) > 0:
        os.makedirs(savepath, exist_ok=True)
        csv_file = os.path.join(savepath, 'results_{}.csv'.format(mask_name))
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        logging.info('已保存: {}'.format(csv_file))

    model.train()
    return vals_evaluation.avg, vals_hd95.avg



class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val   = 0
        self.avg   = 0
        self.sum   = 0
        self.count = 0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count
