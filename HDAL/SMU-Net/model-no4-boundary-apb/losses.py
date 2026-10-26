#!/usr/bin/env python3
                 
import torch
from torch.nn import functional as F
import numpy as np
import torch.nn as nn
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure



def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(epoch, consistency=10, consistency_rampup=20.0):
    return consistency * sigmoid_rampup(epoch, consistency_rampup)


def bce_loss(y_pred, y_label):
    y_truth_tensor = torch.FloatTensor(y_pred.size())
    y_truth_tensor.fill_(y_label)
    y_truth_tensor = y_truth_tensor.to(y_pred.get_device())
    return nn.BCEWithLogitsLoss()(y_pred, y_truth_tensor)


def gram_matrix(input):
    a, b, c, d, e = input.size()
    features = input.view(a * b, c * d * e)
    G = torch.mm(features, features.t())
    return G.div(a * b * c * d * e)


def get_style_loss(sf, sm):
    g_f = gram_matrix(sf)
    g_m = gram_matrix(sm)
    channels = sf.size(1)
    size = sf.size(2) * sf.size(3)
    sloss = torch.sum(torch.square(g_f - g_m)) / (4.0 * (channels ** 2) * (size ** 2))
    return sloss * 0.0001



def dice_loss_single(input, target):
    eps = 1e-7
    iflat = input.reshape(-1)
    tflat = target.reshape(-1)
    intersection = (iflat * tflat).sum()
    return 1 - 2. * intersection / ((iflat ** 2).sum() + (tflat ** 2).sum() + eps)


class BoundaryLoss(nn.Module):
    def __init__(self):
        super(BoundaryLoss, self).__init__()

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        batch_loss = logits.new_tensor(0.0)
        for i in range(logits.shape[0]):
            gt = target[i, 0].detach().cpu().numpy().astype(np.uint8)
            dist = self._normalized_boundary_map(gt)
            dist_t = torch.from_numpy(dist).to(device=logits.device, dtype=logits.dtype)
            error = torch.abs(probs[i, 0] - target[i, 0])
            batch_loss = batch_loss + torch.mean(error * dist_t)
        return batch_loss / logits.shape[0]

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
        self.log_vars = nn.Parameter(torch.zeros(task_num))                

    def forward(self, losses):
        loss_sum = 0.0
        for i, loss in enumerate(losses):
            precision = 0.5 * torch.exp(-self.log_vars[i])              
            loss_sum = loss_sum + precision * loss + 0.5 * self.log_vars[i]
        return loss_sum

    def get_weights(self):
        return (0.5 * torch.exp(-self.log_vars)).detach()



def unet_Co_loss(config, batch_pred_full, content_full, batch_y,
                 batch_pred_missing, content_missing, sf, sm, epoch,
                 loss_wrapper_dice, loss_wrapper_ce, loss_wrapper_bound):
    loss_dict = {}



    dice_losses_full = [
        dice_loss_single(batch_pred_full[:, c], batch_y[:, c]) for c in range(3)
    ]
    dice_losses_miss = [
        dice_loss_single(batch_pred_missing[:, c], batch_y[:, c]) for c in range(3)
    ]

    eps = 1e-7
    def bce_prob(pred, target):
        pred = pred.clamp(eps, 1 - eps)
        return -( target * pred.log() + (1 - target) * (1 - pred).log() ).mean()

    ce_losses_full = [
        bce_prob(batch_pred_full[:, c], batch_y[:, c]) for c in range(3)
    ]
    ce_losses_miss = [
        bce_prob(batch_pred_missing[:, c], batch_y[:, c]) for c in range(3)
    ]

    boundary_fn = BoundaryLoss().to(batch_pred_full.device)
    def to_logit(prob):
        prob = prob.clamp(eps, 1 - eps)
        return torch.log(prob / (1 - prob))

    bound_losses_full = [
        boundary_fn(
            to_logit(batch_pred_full[:, c:c+1]),
            batch_y[:, c:c+1]
        ) for c in range(3)
    ]
    bound_losses_miss = [
        boundary_fn(
            to_logit(batch_pred_missing[:, c:c+1]),
            batch_y[:, c:c+1]
        ) for c in range(3)
    ]

    weighted_dice_full = torch.sum(torch.stack(dice_losses_full))
    weighted_ce_full = torch.sum(torch.stack(ce_losses_full))
    weighted_bound_full = torch.sum(torch.stack(bound_losses_full))

    weighted_dice_miss = torch.sum(torch.stack(dice_losses_miss))
    weighted_ce_miss = torch.sum(torch.stack(ce_losses_miss))
    weighted_bound_miss = torch.sum(torch.stack(bound_losses_miss))

    def ale(metric_losses, tau=1.0):
        values = torch.stack(metric_losses)
        weights = torch.softmax(values / tau, dim=0)
        return torch.sum(weights * values), weights

    loss_dict['seg_loss_full'], lambda_full = ale([
        weighted_ce_full, weighted_dice_full, weighted_bound_full
    ])
    loss_dict['seg_loss_miss'], lambda_miss = ale([
        weighted_ce_miss, weighted_dice_miss, weighted_bound_miss
    ])
    loss_dict['lambda_full_ce'] = lambda_full[0]
    loss_dict['lambda_full_dice'] = lambda_full[1]
    loss_dict['lambda_full_bound'] = lambda_full[2]
    loss_dict['lambda_miss_ce'] = lambda_miss[0]
    loss_dict['lambda_miss_dice'] = lambda_miss[1]
    loss_dict['lambda_miss_bound'] = lambda_miss[2]

    loss_dict['consistency_loss'] = (
        F.mse_loss(batch_pred_full[:, 0], batch_pred_missing[:, 0], reduction='mean') +
        F.mse_loss(batch_pred_full[:, 1], batch_pred_missing[:, 1], reduction='mean') +
        F.mse_loss(batch_pred_full[:, 2], batch_pred_missing[:, 2], reduction='mean')
    )

    loss_dict['content_loss'] = F.mse_loss(content_full, content_missing, reduction='mean')

    loss_dict['style_loss'] = get_style_loss(sf, sm)

    weight_content     = float(config['weight_content'])
    weight_missing     = float(config['weight_mispath'])
    weight_full        = 1.0 - weight_missing
    weight_consistency = get_current_consistency_weight(epoch)

    loss_dict['loss_Co'] = (
        weight_full    * loss_dict['seg_loss_full']   +
        weight_missing * loss_dict['seg_loss_miss']   +
        weight_consistency * loss_dict['consistency_loss'] +
        weight_content * loss_dict['content_loss']    +
        loss_dict['style_loss']
    )

    for c, name in enumerate(['et', 'tc', 'wt']):
        loss_dict[f'dice_full_{name}'] = dice_losses_full[c]
        loss_dict[f'dice_miss_{name}'] = dice_losses_miss[c]
        loss_dict[f'ce_full_{name}']   = ce_losses_full[c]
        loss_dict[f'ce_miss_{name}']   = ce_losses_miss[c]

    return loss_dict


def get_losses(config):
    losses = {}
    losses['co_loss'] = unet_Co_loss
    return losses



class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target     = torch.Tensor(target)
        iflat      = prediction.reshape(-1)
        tflat      = target.reshape(-1)
        intersection = (iflat * tflat).sum()
        return ((2.0 * intersection + self.smooth) /
                (iflat.sum() + tflat.sum() + self.smooth)).numpy()
