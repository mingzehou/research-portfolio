import torch.nn.functional as F
import torch
import logging
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure

try:
    from monai.losses.dice import DiceLoss
except ImportError:
    class DiceLoss(nn.Module):
        def __init__(self, sigmoid=True):
            super(DiceLoss, self).__init__()
            self.sigmoid = sigmoid

        def forward(self, input, target):
            if self.sigmoid:
                input = torch.sigmoid(input)
            smooth = 1e-5
            intersect = (input * target).sum()
            union = input.sum() + target.sum()
            return 1 - (2 * intersect + smooth) / (union + smooth)

__all__ = ['sigmoid_dice_loss', 'softmax_dice_loss', 'GeneralizedDiceLoss', 'FocalLoss', 'dice_loss', 'BoundaryLoss',
           'LearnableLossWrapper', 'softmax_weighted_loss']

cross_entropy = F.cross_entropy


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
    def __init__(self, task_num=4):         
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



def dice_loss(output, target, num_cls=5, eps=1e-7):
    target = target.float()
    for i in range(num_cls):
        num = torch.sum(output[:, i, :, :, :] * target[:, i, :, :, :])
        l = torch.sum(output[:, i, :, :, :])
        r = torch.sum(target[:, i, :, :, :])
        if i == 0:
            dice = 2.0 * num / (l + r + eps)
        else:
            dice += 2.0 * num / (l + r + eps)
    return 1.0 - 1.0 * dice / num_cls


def softmax_weighted_loss(output, target, num_cls=5):
    target = target.float()
    B, _, H, W, Z = output.size()
    for i in range(num_cls):
        outputi = output[:, i, :, :, :]
        targeti = target[:, i, :, :, :]
        weighted = 1.0 - (torch.sum(targeti, (1, 2, 3)) * 1.0 / torch.sum(target, (1, 2, 3, 4)))
        weighted = torch.reshape(weighted, (-1, 1, 1, 1)).repeat(1, H, W, Z)
        if i == 0:
            cross_loss = -1.0 * weighted * targeti * torch.log(torch.clamp(outputi, min=0.005, max=1)).float()
        else:
            cross_loss += -1.0 * weighted * targeti * torch.log(torch.clamp(outputi, min=0.005, max=1)).float()
    cross_loss = torch.mean(cross_loss)
    return cross_loss


def softmax_loss(output, target, num_cls=5):
    target = target.float()
    _, _, H, W, Z = output.size()
    for i in range(num_cls):
        outputi = output[:, i, :, :, :]
        targeti = target[:, i, :, :, :]
        if i == 0:
            cross_loss = -1.0 * targeti * torch.log(torch.clamp(outputi, min=0.005, max=1)).float()
        else:
            cross_loss += -1.0 * targeti * torch.log(torch.clamp(outputi, min=0.005, max=1)).float()
    cross_loss = torch.mean(cross_loss)
    return cross_loss


def FocalLoss(output, target, alpha=0.25, gamma=2.0):
    target[target == 4] = 3
    if output.dim() > 2:
        output = output.view(output.size(0), output.size(1), -1)
        output = output.transpose(1, 2)
        output = output.contiguous().view(-1, output.size(2))
    if target.dim() == 5:
        target = target.contiguous().view(target.size(0), target.size(1), -1)
        target = target.transpose(1, 2)
        target = target.contiguous().view(-1, target.size(2))
    if target.dim() == 4:
        target = target.view(-1)
    logpt = -F.cross_entropy(output, target)
    pt = torch.exp(logpt)
    loss = -((1 - pt) ** gamma) * logpt
    return loss.mean()


def dice(output, target, eps=1e-5):
    target = target.float()
    num = 2 * (output * target).sum()
    den = output.sum() + target.sum() + eps
    return 1.0 - num / den


def sigmoid_dice_loss(output, target, alpha=1e-5):
    loss1 = dice(output[:, 0, ...], (target == 1).float(), eps=alpha)
    loss2 = dice(output[:, 1, ...], (target == 2).float(), eps=alpha)
    loss3 = dice(output[:, 2, ...], (target == 4).float(), eps=alpha)
    logging.info('1:{:.4f} | 2:{:.4f} | 4:{:.4f}'.format(1 - loss1.data, 1 - loss2.data, 1 - loss3.data))
    return loss1 + loss2 + loss3


def softmax_dice_loss(output, target, eps=1e-5):
    loss1 = dice(output[:, 1, ...], (target == 1).float())
    loss2 = dice(output[:, 2, ...], (target == 2).float())
    loss3 = dice(output[:, 3, ...], (target == 4).float())
    logging.info('1:{:.4f} | 2:{:.4f} | 4:{:.4f}'.format(1 - loss1.data, 1 - loss2.data, 1 - loss3.data))
    return loss1 + loss2 + loss3


def GeneralizedDiceLoss(output, target, eps=1e-5, weight_type='square'):
    if target.dim() == 4:
        target[target == 4] = 3
        target = expand_target(target, n_class=output.size()[1])

    output = flatten(output)[1:, ...]
    target = flatten(target)[1:, ...]

    target_sum = target.sum(-1)
    if weight_type == 'square':
        class_weights = 1. / (target_sum * target_sum + eps)
    elif weight_type == 'identity':
        class_weights = 1. / (target_sum + eps)
    elif weight_type == 'sqrt':
        class_weights = 1. / (torch.sqrt(target_sum) + eps)
    else:
        raise ValueError('Check out the weight_type :', weight_type)

    intersect = (output * target).sum(-1)
    intersect_sum = (intersect * class_weights).sum()
    denominator = (output + target).sum(-1)
    denominator_sum = (denominator * class_weights).sum() + eps

    loss1 = 2 * intersect[0] / (denominator[0] + eps)
    loss2 = 2 * intersect[1] / (denominator[1] + eps)
    loss3 = 2 * intersect[2] / (denominator[2] + eps)

    return 1 - 2. * intersect_sum / denominator_sum, [loss1.data, loss2.data, loss3.data]


def expand_target(x, n_class, mode='softmax'):
    assert x.dim() == 4
    shape = list(x.size())
    shape.insert(1, n_class)
    shape = tuple(shape)
    xx = torch.zeros(shape)
    if mode.lower() == 'softmax':
        xx[:, 1, :, :, :] = (x == 1)
        xx[:, 2, :, :, :] = (x == 2)
        xx[:, 3, :, :, :] = (x == 3)
    if mode.lower() == 'sigmoid':
        xx[:, 0, :, :, :] = (x == 1)
        xx[:, 1, :, :, :] = (x == 2)
        xx[:, 2, :, :, :] = (x == 3)
    return xx.to(x.device)


def flatten(tensor):
    C = tensor.size(1)
    axis_order = (1, 0) + tuple(range(2, tensor.dim()))
    transposed = tensor.permute(axis_order)
    return transposed.reshape(C, -1)
