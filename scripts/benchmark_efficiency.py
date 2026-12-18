
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus

FEATURES = [32, 64, 128, 256, 512]
INPUT_SHAPE = (1, 1, 256, 256)
WARMUP = 20
REPEATS = 100

MODELS = {
    "U-Net": {
        "class": UNet,
        "checkpoint": "results/checkpoints/best_unet_controlled_bcedice_seed42_rerun1.pth",
        "kwargs": {"in_channels": 1, "num_classes": 1, "features": FEATURES},
    },
    "Attention U-Net": {
        "class": AttentionUNet,
        "checkpoint": "results/checkpoints/best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
        "kwargs": {"in_channels": 1, "num_classes": 1, "features": FEATURES},
    },
    "U-Net++": {
        "class": UNetPlusPlus,
        "checkpoint": "results/checkpoints/best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "deep_supervision": False,
            "features": FEATURES,
        },
    },
    "Attention U-Net++": {
        "class": AttnUNetPlusPlus,
        "checkpoint": "results/checkpoints/best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "deep_supervision": False,
            "features": FEATURES,
        },
    },
}


def load_model(config, device):
    model = config["class"](**config["kwargs"])

    checkpoint = torch.load(
        config["checkpoint"],
        map_location=device,
        weights_only=False,
    )

    state_dict = (
        checkpoint["model_state"]
        if isinstance(checkpoint, dict) and "model_state" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def calculate_flops(model, sample):
    try:
        from thop import profile

        macs, _ = profile(model, inputs=(sample,), verbose=False)

        # Convention: approximately 2 FLOPs per MAC.
        return float(macs), float(2 * macs)

    except ImportError:
        print("THOP not installed. FLOPs will be left blank.")
        return np.nan, np.nan

    except Exception as exc:
        print(f"FLOPs calculation failed: {exc}")
        return np.nan, np.nan


def benchmark_model(model, sample, device):
    with torch.inference_mode():

        # Warm-up
        for _ in range(WARMUP):
            _ = model(sample)

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()

            for _ in range(REPEATS):
                _ = model(sample)

            end.record()
            torch.cuda.synchronize()

            latency_ms = start.elapsed_time(end) / REPEATS
            peak_memory_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            )

        else:
            start_time = time.perf_counter()

            for _ in range(REPEATS):
                _ = model(sample)

            elapsed = time.perf_counter() - start_time
            latency_ms = (elapsed / REPEATS) * 1000
            peak_memory_mb = np.nan

    return latency_ms, peak_memory_mb


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n========================================")
    print(" LUNG SEGMENTATION EFFICIENCY BENCHMARK")
    print("========================================")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    sample = torch.randn(INPUT_SHAPE, device=device)
    results = []

    for name, config in MODELS.items():
        print(f"\nBenchmarking: {name}")

        if not os.path.exists(config["checkpoint"]):
            raise FileNotFoundError(config["checkpoint"])

        model = load_model(config, device)

        total_params, trainable_params = count_parameters(model)
        macs, flops = calculate_flops(model, sample)

        latency_ms, peak_memory_mb = benchmark_model(
            model, sample, device
        )

        row = {
            "model": name,
            "parameters": total_params,
            "trainable_parameters": trainable_params,
            "parameters_M": total_params / 1e6,
            "MACs_G": macs / 1e9 if np.isfinite(macs) else np.nan,
            "FLOPs_G": flops / 1e9 if np.isfinite(flops) else np.nan,
            "inference_latency_ms": latency_ms,
            "inference_images_per_second": 1000 / latency_ms,
            "peak_gpu_memory_MB": peak_memory_mb,
        }

        results.append(row)

        print(f"Parameters: {row['parameters_M']:.3f} M")
        print(f"MACs: {row['MACs_G']:.3f} G")
        print(f"FLOPs: {row['FLOPs_G']:.3f} G")
        print(f"Inference latency: {latency_ms:.3f} ms")
        print(f"Peak GPU memory: {peak_memory_mb:.2f} MB")

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    results_df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)
    output_path = "results/efficiency_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========================================")
    print(" FINAL EFFICIENCY COMPARISON")
    print("========================================")
    print(results_df.to_string(index=False))
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
