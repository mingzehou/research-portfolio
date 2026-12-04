import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure


class HDALLoss(nn.Module):

    def __init__(
        self,
        region_channels,
        include_boundary=True,
        use_ale=True,
        boundary_weight=1.0,
        tau=1.0,
        ale_warmup_epochs=30,
        sigma_min=0.2,
        sigma_max=5.0,
    ):
        super().__init__()
        self.region_channels = list(region_channels)
        self.include_boundary = include_boundary
        self.use_ale = use_ale
        self.boundary_weight = boundary_weight
        self.tau = tau
        self.ale_warmup_epochs = ale_warmup_epochs
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.log_sigma = nn.Parameter(torch.zeros(len(self.region_channels)))

    def forward(self, pred_prob, target_onehot, epoch=0):
        self._clamp_log_sigma_()

        raw_losses = {
            "ce": self._ce_losses(pred_prob, target_onehot),
            "dice": self._dice_losses(pred_prob, target_onehot),
        }
        if self.include_boundary:
            raw_losses["boundary"] = self._boundary_losses(pred_prob, target_onehot)

        scaled_losses = {}
        for name, losses in raw_losses.items():
            scale = self.boundary_weight if name == "boundary" else 1.0
            scaled_losses[name] = [scale * loss for loss in losses]

        full = {}
        filtered = {}
        for name, losses in scaled_losses.items():
            full[name], filtered[name] = self._vuw_streams(losses, losses)

        names = list(full.keys())
        if self.use_ale:
            if epoch < self.ale_warmup_epochs:
                lambdas = torch.ones(len(names), device=pred_prob.device, dtype=pred_prob.dtype)
                lambdas = lambdas / len(names)
            else:
                decision = torch.stack([filtered[n] for n in names])
                decision = torch.nan_to_num(decision, nan=0.0, posinf=50.0, neginf=-50.0)
                decision = decision.clamp(min=-50.0, max=50.0)
                lambdas = torch.softmax(decision / self.tau, dim=0)
            total = torch.sum(lambdas * torch.stack([full[n] for n in names]))
        else:
            total = full["dice"] + full["ce"]
            lambdas = torch.ones(len(names), device=pred_prob.device, dtype=pred_prob.dtype)
            if "boundary" in names:
                total = total + full["boundary"]

        sigma = torch.exp(self.log_sigma.detach())
        precision = 0.5 * torch.exp(-2.0 * self.log_sigma.detach())

        details = {
            "hdal/total": total.detach(),
            "hdal/sigma": sigma,
            "hdal/precision": precision,
        }
        for idx, name in enumerate(names):
            details[f"hdal/{name}"] = full[name].detach()
            details[f"hdal/{name}_filtered"] = filtered[name].detach()
            details[f"hdal/lambda_{name}"] = lambdas[idx].detach()
            for region_idx, channel in enumerate(self.region_channels):
                details[f"hdal/raw_{name}_cls{channel}"] = raw_losses[name][region_idx].detach()
                details[f"hdal/scaled_{name}_cls{channel}"] = scaled_losses[name][region_idx].detach()
        return total, details

    def _vuw_streams(self, losses, decision_losses):
        losses = torch.stack(losses)
        decision_losses = torch.stack(decision_losses)
        precision = 0.5 * torch.exp(-2.0 * self.log_sigma)
        filtered = torch.sum(precision * decision_losses)
        full = torch.sum(precision * losses + self.log_sigma)
        return full, filtered

    def _clamp_log_sigma_(self):
        min_log = math.log(self.sigma_min)
        max_log = math.log(self.sigma_max)
        with torch.no_grad():
            self.log_sigma.clamp_(min=min_log, max=max_log)

    def _dice_losses(self, pred_prob, target_onehot, eps=1e-7):
        out = []
        for c in self.region_channels:
            p = pred_prob[:, c]
            t = target_onehot[:, c].float()
            inter = torch.sum(p * t)
            denom = torch.sum(p) + torch.sum(t) + eps
            out.append(1.0 - (2.0 * inter + eps) / denom)
        return out

    def _ce_losses(self, pred_prob, target_onehot, eps=1e-7):
        out = []
        for c in self.region_channels:
            p = pred_prob[:, c].clamp(eps, 1.0 - eps)
            t = target_onehot[:, c].float()
            out.append(-(t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p)).mean())
        return out

    def _boundary_losses(self, pred_prob, target_onehot):
        out = []
        for c in self.region_channels:
            p = pred_prob[:, c]
            t = target_onehot[:, c].float()
            out.append(self._normalized_boundary_loss(p, t))
        return out

    @staticmethod
    def _normalized_boundary_loss(prob, target):
        batch_loss = prob.new_tensor(0.0)
        for b in range(prob.shape[0]):
            gt = target[b].detach().cpu().numpy().astype(np.uint8)
            dist = HDALLoss._normalized_boundary_map(gt)
            dist_t = torch.from_numpy(dist).to(device=prob.device, dtype=prob.dtype)
            error = torch.abs(prob[b] - target[b])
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
