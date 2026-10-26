#!/usr/bin/env python3
                 
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure
from torch.nn import functional as F


def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    current = np.clip(current, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(epoch, consistency=10, consistency_rampup=20.0):
    return consistency * sigmoid_rampup(epoch, consistency_rampup)


def bce_loss(y_pred, y_label):
    y_truth_tensor = torch.empty_like(y_pred)
    y_truth_tensor.fill_(y_label)
    return nn.BCEWithLogitsLoss()(y_pred, y_truth_tensor)


def gram_matrix(x):
    a, b, c, d, e = x.size()
    features = x.view(a * b, c * d * e)
    gram = torch.mm(features, features.t())
    return gram.div(a * b * c * d * e)


def get_style_loss(sf, sm):
    gram_full = gram_matrix(sf)
    gram_miss = gram_matrix(sm)
    channels = sf.size(1)
    size = sf.size(2) * sf.size(3)
    return torch.sum(torch.square(gram_full - gram_miss)) / (4.0 * channels**2 * size**2) * 0.0001


def dice_loss_single(prob, target):
    eps = 1e-7
    prob = prob.reshape(-1)
    target = target.reshape(-1)
    intersection = (prob * target).sum()
    return 1.0 - (2.0 * intersection + eps) / ((prob * prob).sum() + (target * target).sum() + eps)


def bce_prob(prob, target):
    eps = 1e-7
    prob = prob.clamp(eps, 1.0 - eps)
    return -(target * prob.log() + (1.0 - target) * (1.0 - prob).log()).mean()


class BoundaryLoss(nn.Module):
    def __init__(self, downsample=4):
        super().__init__()
        self.downsample = int(downsample)

    def forward(self, prob, target):
        if self.downsample > 1:
            prob = F.interpolate(prob, scale_factor=1.0 / self.downsample, mode="trilinear", align_corners=False, recompute_scale_factor=False)
            target = F.interpolate(target, scale_factor=1.0 / self.downsample, mode="nearest", recompute_scale_factor=False)
        batch_loss = prob.new_tensor(0.0)
        for i in range(prob.shape[0]):
            gt = target[i, 0].detach().cpu().numpy().astype(np.uint8)
            dist = self._normalized_boundary_map(gt)
            dist_t = torch.from_numpy(dist).to(device=prob.device, dtype=prob.dtype)
            error = torch.abs(prob[i, 0] - target[i, 0])
            batch_loss = batch_loss + torch.mean(error * dist_t)
        return batch_loss / prob.shape[0]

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
    def __init__(self, task_num=3, clamp=(-5.0, 5.0)):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(task_num))
        self.clamp = clamp

    def _log_vars(self):
        return torch.clamp(self.log_vars, self.clamp[0], self.clamp[1])

    def forward(self, losses, include_log=True):
        log_vars = self._log_vars()
        total = losses[0].new_tensor(0.0)
        for i, loss in enumerate(losses):
            precision = torch.exp(-log_vars[i])
            total = total + 0.5 * precision * loss
            if include_log:
                total = total + 0.5 * log_vars[i]
        return total

    def get_weights(self):
        return (0.5 * torch.exp(-self._log_vars())).detach()

    def get_sigma(self):
        return torch.exp(0.5 * self._log_vars()).detach()


def _metric_losses(pred, target, boundary_fn, boundary_weight):
    dice_losses = [dice_loss_single(pred[:, c], target[:, c]) for c in range(3)]
    ce_losses = [bce_prob(pred[:, c], target[:, c]) for c in range(3)]
    boundary_losses = [
        boundary_fn(pred[:, c : c + 1], target[:, c : c + 1]) * boundary_weight
        for c in range(3)
    ]
    return ce_losses, dice_losses, boundary_losses


def _hdal(pred, target, wrapper, epoch, config, prefix):
    boundary_weight = float(config.get("boundary_weight", 1.0))
    ale_tau = float(config.get("ale_tau", 1.0))
    ale_warmup_epochs = int(config.get("ale_warmup_epochs", 30))
    boundary_fn = BoundaryLoss(downsample=int(config.get("boundary_downsample", 4))).to(pred.device)

    ce_losses, dice_losses, boundary_losses = _metric_losses(
        pred, target, boundary_fn, boundary_weight
    )
    full_metric = [
        wrapper(ce_losses, include_log=True),
        wrapper(dice_losses, include_log=True),
        wrapper(boundary_losses, include_log=True),
    ]
    filtered_metric = [
        wrapper(ce_losses, include_log=False),
        wrapper(dice_losses, include_log=False),
        wrapper(boundary_losses, include_log=False),
    ]

    if epoch < ale_warmup_epochs:
        weights = torch.ones(3, device=pred.device) / 3.0
    else:
        values = torch.stack(filtered_metric)
        weights = torch.softmax(values / ale_tau, dim=0)
    total = torch.sum(weights * torch.stack(full_metric))

    detail = {
        f"{prefix}_ce": filtered_metric[0],
        f"{prefix}_dice": filtered_metric[1],
        f"{prefix}_boundary": filtered_metric[2],
        f"{prefix}_lambda_ce": weights[0],
        f"{prefix}_lambda_dice": weights[1],
        f"{prefix}_lambda_boundary": weights[2],
    }
    for c, name in enumerate(["wt", "tc", "et"]):
        detail[f"{prefix}_ce_{name}"] = ce_losses[c].detach()
        detail[f"{prefix}_dice_{name}"] = dice_losses[c].detach()
        detail[f"{prefix}_boundary_{name}"] = boundary_losses[c].detach()
    return total, detail


def unet_Co_loss(
    config,
    batch_pred_full,
    content_full,
    batch_y,
    batch_pred_missing,
    content_missing,
    sf,
    sm,
    epoch,
    loss_wrapper_dice,
    loss_wrapper_ce,
    loss_wrapper_bound,
):
    loss_dict = {}
    shared_wrapper = loss_wrapper_dice

    seg_full, detail_full = _hdal(batch_pred_full, batch_y, shared_wrapper, epoch, config, "full")
    seg_miss, detail_miss = _hdal(batch_pred_missing, batch_y, shared_wrapper, epoch, config, "miss")
    loss_dict.update(detail_full)
    loss_dict.update(detail_miss)
    loss_dict["seg_loss_full"] = seg_full
    loss_dict["seg_loss_miss"] = seg_miss

    loss_dict["consistency_loss"] = F.mse_loss(batch_pred_full, batch_pred_missing, reduction="mean")
    loss_dict["content_loss"] = F.mse_loss(content_full, content_missing, reduction="mean")
    loss_dict["style_loss"] = get_style_loss(sf, sm)

    weight_missing = float(config["weight_mispath"])
    weight_full = 1.0 - weight_missing
    weight_content = float(config["weight_content"])
    weight_consistency = get_current_consistency_weight(epoch)

    loss_dict["loss_Co"] = (
        weight_full * loss_dict["seg_loss_full"]
        + weight_missing * loss_dict["seg_loss_miss"]
        + weight_consistency * loss_dict["consistency_loss"]
        + weight_content * loss_dict["content_loss"]
        + loss_dict["style_loss"]
    )
    return loss_dict


def get_losses(config):
    return {"co_loss": unet_Co_loss}


class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target = torch.Tensor(target)
        iflat = prediction.reshape(-1)
        tflat = target.reshape(-1)
        intersection = (iflat * tflat).sum()
        return ((2.0 * intersection + self.smooth) / (iflat.sum() + tflat.sum() + self.smooth)).numpy()
