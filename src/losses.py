"""
Fully Differentiable Compound Boundary-Weighted Loss (L_CBW).
Integrates:
1. Focal Loss (alpha=0.25, gamma=2.0)
2. Soft Dice Loss (Laplace smooth=1.0)
3. Surface Boundary Distance Loss (Euclidean Distance Transform)
Handles both standard outputs and deep supervision multi-scale heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        intersection = (probs_flat * targets_flat).sum()
        dice = (2. * intersection + self.smooth) / (probs_flat.pow(2).sum() + targets_flat.pow(2).sum() + self.smooth)
        return 1.0 - dice

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_loss = alpha_t * (1.0 - p_t).pow(self.gamma) * bce_loss
        return focal_loss.mean()

class SurfaceBoundaryLoss(nn.Module):
    """
    Penalizes contour boundary displacement using precomputed Signed Distance Maps.
    phi_G(i) < 0 inside lung, > 0 outside lung.
    """
    def __init__(self):
        super().__init__()

    @staticmethod
    def compute_sdf(mask_np):
        """Computes normalized signed distance map for a binary 2D mask."""
        pos_dist = distance_transform_edt(mask_np)
        neg_dist = distance_transform_edt(1 - mask_np)
        sdf = neg_dist - pos_dist
        max_val = max(np.abs(sdf).max(), 1.0)
        return (sdf / max_val).astype(np.float32)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets_np = targets.detach().cpu().numpy().astype(np.uint8)

        batch_size = targets_np.shape[0]
        sdf_list = []
        for i in range(batch_size):
            sdf_map = self.compute_sdf(targets_np[i, 0])
            sdf_list.append(sdf_map)

        sdf_tensor = torch.from_numpy(np.stack(sdf_list)[:, None, ...]).to(logits.device)
        boundary_loss = (probs * sdf_tensor).mean()
        return boundary_loss

class CompoundBoundaryLoss(nn.Module):
    """
    Total Loss = lambda1 * Focal + lambda2 * SoftDice + lambda3 * Boundary
    """
    def __init__(self, l1=0.3, l2=0.5, l3=0.2):
        super().__init__()
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.dice = SoftDiceLoss(smooth=1.0)
        self.boundary = SurfaceBoundaryLoss()
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3

    def _single_loss(self, logits, targets):
        return (self.l1 * self.focal(logits, targets) +
                self.l2 * self.dice(logits, targets) +
                self.l3 * self.boundary(logits, targets))

    def forward(self, preds, targets):
        if isinstance(preds, (list, tuple)):
            # Deep supervision with weighted multi-scale loss
            weights = [0.1, 0.2, 0.3, 0.4]
            total_loss = 0.0
            for pred, w in zip(preds, weights):
                total_loss += w * self._single_loss(pred, targets)
            return total_loss
        else:
            return self._single_loss(preds, targets)
