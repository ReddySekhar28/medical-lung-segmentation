"""
Comprehensive Evaluation Metrics for Medical Lung Segmentation:
- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU / Jaccard Index)
- 95th Percentile Hausdorff Distance (HD95) in millimeters
- Average Surface Distance (ASD)
- Sensitivity (Recall), Specificity, and Precision
Implemented with pure NumPy and SciPy for maximum reliability and zero dependency friction.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion

def compute_dice(pred_mask, gt_mask, smooth=1e-6):
    """Computes binary Dice coefficient."""
    pred_flat = pred_mask.astype(bool).ravel()
    gt_flat = gt_mask.astype(bool).ravel()
    intersection = np.logical_and(pred_flat, gt_flat).sum()
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + gt_flat.sum() + smooth)
    return float(dice)

def compute_iou(pred_mask, gt_mask, smooth=1e-6):
    """Computes binary Intersection over Union (Jaccard Index)."""
    pred_flat = pred_mask.astype(bool).ravel()
    gt_flat = gt_mask.astype(bool).ravel()
    intersection = np.logical_and(pred_flat, gt_flat).sum()
    union = np.logical_or(pred_flat, gt_flat).sum()
    iou = (intersection + smooth) / (union + smooth)
    return float(iou)

def get_surface_mask(mask):
    """Extracts boundary contour of a binary mask via morphological erosion."""
    eroded = binary_erosion(mask)
    surface = np.logical_xor(mask, eroded)
    return surface

def compute_surface_distances(pred_mask, gt_mask, voxel_spacing=(1.0, 1.0)):
    """
    Computes bidirectional surface distances between predicted and ground-truth contours.
    """
    pred_mask = pred_mask.astype(bool)
    gt_mask = gt_mask.astype(bool)

    if not np.any(pred_mask) or not np.any(gt_mask):
        return np.array([np.nan]), np.array([np.nan])

    pred_surface = get_surface_mask(pred_mask)
    gt_surface = get_surface_mask(gt_mask)

    # Distance transform from ground-truth surface
    dt_gt = distance_transform_edt(~gt_surface, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred_surface, sampling=voxel_spacing)

    # Distances from pred surface points to gt surface
    dists_pred_to_gt = dt_gt[pred_surface]
    # Distances from gt surface points to pred surface
    dists_gt_to_pred = dt_pred[gt_surface]

    return dists_pred_to_gt, dists_gt_to_pred

def compute_hd95(pred_mask, gt_mask, voxel_spacing=(1.0, 1.0)):
    """
    Computes 95th Percentile Hausdorff Distance (HD95) in mm.
    """
    d1, d2 = compute_surface_distances(pred_mask, gt_mask, voxel_spacing)
    if np.isnan(d1).any() or np.isnan(d2).any():
        return np.nan
    all_dists = np.concatenate([d1, d2])
    if len(all_dists) == 0:
        return 0.0
    return float(np.percentile(all_dists, 95))

def compute_asd(pred_mask, gt_mask, voxel_spacing=(1.0, 1.0)):
    """
    Computes Average Surface Distance (ASD) in mm.
    """
    d1, d2 = compute_surface_distances(pred_mask, gt_mask, voxel_spacing)
    if np.isnan(d1).any() or np.isnan(d2).any():
        return np.nan
    all_dists = np.concatenate([d1, d2])
    if len(all_dists) == 0:
        return 0.0
    return float(np.mean(all_dists))

def compute_classification_metrics(pred_mask, gt_mask):
    """
    Computes Precision, Recall (Sensitivity), and Specificity.
    """
    pred_flat = pred_mask.astype(bool).ravel()
    gt_flat = gt_mask.astype(bool).ravel()

    tp = np.logical_and(pred_flat, gt_flat).sum()
    fp = np.logical_and(pred_flat, ~gt_flat).sum()
    fn = np.logical_and(~pred_flat, gt_flat).sum()
    tn = np.logical_and(~pred_flat, ~gt_flat).sum()

    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))  # Sensitivity
    specificity = float(tn / (tn + fp + 1e-8))

    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity
    }

def evaluate_batch_metrics(pred_probs, targets, threshold=0.5, voxel_spacing=(1.0, 1.0)):
    """
    Evaluates a batch of predictions against targets.
    """
    preds_np = (pred_probs.detach().cpu().numpy() > threshold).astype(np.uint8)
    targets_np = (targets.detach().cpu().numpy() > 0.5).astype(np.uint8)

    batch_size = preds_np.shape[0]
    metrics = {
        "dice": [],
        "iou": [],
        "hd95": [],
        "asd": [],
        "precision": [],
        "recall": [],
        "specificity": []
    }

    for i in range(batch_size):
        p = preds_np[i, 0]
        g = targets_np[i, 0]

        d = compute_dice(p, g)
        j = compute_iou(p, g)
        h = compute_hd95(p, g, voxel_spacing)
        a = compute_asd(p, g, voxel_spacing)
        cls_m = compute_classification_metrics(p, g)

        metrics["dice"].append(d)
        metrics["iou"].append(j)
        if not np.isnan(h):
            metrics["hd95"].append(h)
        if not np.isnan(a):
            metrics["asd"].append(a)
        metrics["precision"].append(cls_m["precision"])
        metrics["recall"].append(cls_m["recall"])
        metrics["specificity"].append(cls_m["specificity"])

    return metrics
