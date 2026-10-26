import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure


class HDALLoss(nn.Module):

    metric_names = ("ce", "dice", "boundary")

    def __init__(self, boundary_weight=1.0, tau=1.0, ale_warmup_epochs=30,
                 detach_ale=False, sigma_clamp=(-3.0, 3.0), eps=1e-7):
        super().__init__()
        self.boundary_weight = boundary_weight
        self.tau = tau
        self.ale_warmup_epochs = ale_warmup_epochs
        self.detach_ale = detach_ale
        self.sigma_clamp = sigma_clamp
        self.eps = eps
        self.log_sigma = nn.Parameter(torch.zeros(3))

    def forward(self, region_prob, region_target, epoch=0):
        base_losses = {
            "ce": self._ce_losses(region_prob, region_target),
            "dice": self._dice_losses(region_prob, region_target),
            "boundary": [self.boundary_weight * v
                         for v in self._boundary_losses(region_prob, region_target)],
        }

        full_losses = {}
        filtered_losses = {}
        for name, losses in base_losses.items():
            full_losses[name], filtered_losses[name] = self._vuw(losses)

        filtered_values = torch.stack([filtered_losses[n] for n in self.metric_names])
        full_values = torch.stack([full_losses[n] for n in self.metric_names])

        if epoch < self.ale_warmup_epochs:
            lambdas = torch.ones_like(filtered_values) / len(self.metric_names)
        else:
            ale_source = filtered_values.detach() if self.detach_ale else filtered_values
            lambdas = torch.softmax(ale_source / self.tau, dim=0)

        total = torch.sum(lambdas * full_values)
        sigma = torch.exp(self._bounded_log_sigma()).detach()
        precision = (0.5 * torch.exp(-2.0 * self._bounded_log_sigma())).detach()

        details = {
            "hdal_total": total.detach(),
            "sigma_wt": sigma[0],
            "sigma_tc": sigma[1],
            "sigma_et": sigma[2],
            "precision_wt": precision[0],
            "precision_tc": precision[1],
            "precision_et": precision[2],
        }
        for i, name in enumerate(self.metric_names):
            details[f"{name}_full"] = full_values[i].detach()
            details[f"{name}_filtered"] = filtered_values[i].detach()
            details[f"lambda_{name}"] = lambdas[i].detach()
            for r, region in enumerate(("wt", "tc", "et")):
                details[f"{name}_{region}_base"] = base_losses[name][r].detach()

        return total, details

    def _bounded_log_sigma(self):
        low, high = self.sigma_clamp
        return torch.clamp(self.log_sigma, min=low, max=high)

    def _vuw(self, losses):
        losses = torch.stack(losses)
        log_sigma = self._bounded_log_sigma()
        precision = 0.5 * torch.exp(-2.0 * log_sigma)
        filtered = torch.sum(precision * losses)
        full = torch.sum(precision * losses + log_sigma)
        return full, filtered

    def _dice_losses(self, pred, target):
        out = []
        for c in range(3):
            p = pred[:, c]
            t = target[:, c].float()
            inter = torch.sum(p * t)
            denom = torch.sum(p) + torch.sum(t) + self.eps
            out.append(1.0 - (2.0 * inter + self.eps) / denom)
        return out

    def _ce_losses(self, pred, target):
        out = []
        pred = pred.clamp(self.eps, 1.0 - self.eps)
        for c in range(3):
            p = pred[:, c]
            t = target[:, c].float()
            out.append(-(t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p)).mean())
        return out

    def _boundary_losses(self, pred, target):
        return [
            self._normalized_boundary_loss(pred[:, c], target[:, c].float())
            for c in range(3)
        ]

    def _normalized_boundary_loss(self, prob, target):
        batch_loss = prob.new_tensor(0.0)
        for b in range(prob.shape[0]):
            gt = target[b].detach().cpu().numpy().astype(np.uint8)
            dist = self._normalized_boundary_map(gt)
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
