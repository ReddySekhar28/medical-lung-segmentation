"""
Utility Functions: Reproducibility, Hardware Profiling, and Visualization.
"""
import os
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def set_seed(seed=42):
    """Enforces deterministic reproducibility across all libraries."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def count_parameters(model):
    """Returns total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def profile_model_efficiency(model, input_shape=(1, 1, 256, 256), device="cuda", n_iter=100, prune_level=4):
    """
    Profiles inference latency (ms), parameter count, and peak CUDA memory (MB).
    """
    model.eval()
    model.to(device)
    dummy_input = torch.randn(input_shape).to(device)

    # Warm-up runs
    with torch.no_grad():
        for _ in range(20):
            if hasattr(model, 'deep_supervision'):
                _ = model(dummy_input, prune_level=prune_level)
            else:
                _ = model(dummy_input)

    # Latency benchmarking using CUDA events
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        timings = []
        with torch.no_grad():
            for _ in range(n_iter):
                start_event.record()
                if hasattr(model, 'deep_supervision'):
                    _ = model(dummy_input, prune_level=prune_level)
                else:
                    _ = model(dummy_input)
                end_event.record()
                torch.cuda.synchronize()
                timings.append(start_event.elapsed_time(end_event))

        latency_ms = float(np.mean(timings))
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    else:
        import time
        timings = []
        with torch.no_grad():
            for _ in range(n_iter):
                t0 = time.perf_counter()
                if hasattr(model, 'deep_supervision'):
                    _ = model(dummy_input, prune_level=prune_level)
                else:
                    _ = model(dummy_input)
                t1 = time.perf_counter()
                timings.append((t1 - t0) * 1000.0)
        latency_ms = float(np.mean(timings))
        peak_vram_mb = 0.0

    params_m = float(count_parameters(model) / 1e6)

    return {
        "params_m": params_m,
        "latency_ms": latency_ms,
        "peak_vram_mb": peak_vram_mb
    }

def plot_segmentation_comparison(image, gt_mask, pred_mask, save_path, title="Segmentation Result"):
    """
    Saves a 4-panel comparison: Raw CXR, Ground Truth, Prediction, and Error Difference Map.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # Raw Image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title("Chest Radiograph")
    axes[0].axis('off')

    # Ground Truth Mask
    axes[1].imshow(gt_mask, cmap='gray')
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis('off')

    # Prediction Mask
    axes[2].imshow(pred_mask, cmap='gray')
    axes[2].set_title("Predicted Mask")
    axes[2].axis('off')

    # Difference Error Map
    diff = np.abs(pred_mask.astype(float) - gt_mask.astype(float))
    im = axes[3].imshow(diff, cmap='hot', vmin=0, vmax=1)
    axes[3].set_title("Contour Error Map")
    axes[3].axis('off')
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
