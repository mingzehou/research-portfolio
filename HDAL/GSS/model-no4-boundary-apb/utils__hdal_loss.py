import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure


class HDALLoss(nn.Module):
    """Hierarchical Dual-Adaptive Loss from the paper.

    The same three learnable subregion uncertainties are shared by all
    metric losses. VUW first aggregates CE/Dice/Boundary over subregions;
    ALE can then dynamically balance the metric-level losses.
    """

    def __init__(self, region_channels, include_boundary=True, use_ale=True,
                 boundary_weight=1.0, tau=1.0):
        super().__init__()
        self.region_channels = list(region_channels)
        self.include_boundary = include_boundary
        self.use_ale = use_ale
        self.boundary_weight = boundary_weight
        self.tau = tau
    def forward(self, pred_prob, target_onehot):
        metric_losses = {
            "ce": self._ce_losses(pred_prob, target_onehot),
            "dice": self._dice_losses(pred_prob, target_onehot),
        }
        if self.include_boundary:
            metric_losses["boundary"] = self._boundary_losses(pred_prob, target_onehot)

        aggregated = {
            name: self._vuw(losses)
            for name, losses in metric_losses.items()
        }

        if self.use_ale:
            names = list(aggregated.keys())
            values = torch.stack([aggregated[n] for n in names])
            lambdas = torch.softmax(values / self.tau, dim=0)
            total = torch.sum(lambdas * values)
            lambda_dict = {name: lambdas[i].detach() for i, name in enumerate(names)}
        else:
            total = aggregated["dice"] + aggregated["ce"]
            lambda_dict = {"dice": torch.tensor(1.0, device=pred_prob.device),
                           "ce": torch.tensor(1.0, device=pred_prob.device)}
            if self.include_boundary:
                total = total + self.boundary_weight * aggregated["boundary"]
                lambda_dict["boundary"] = torch.tensor(self.boundary_weight, device=pred_prob.device)

        details = {f"hdal/{k}": v.detach() for k, v in aggregated.items()}
        details.update({f"hdal/lambda_{k}": v for k, v in lambda_dict.items()})
        details["hdal/total"] = total.detach()
        details["hdal/sigma"] = torch.ones(len(self.region_channels), device=pred_prob.device)
        return total, details

    def _vuw(self, losses):
        return torch.sum(torch.stack(losses))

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
