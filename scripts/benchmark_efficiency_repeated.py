
import os
import sys
import gc
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.models import (
    UNet,
    AttentionUNet,
    UNetPlusPlus,
    AttnUNetPlusPlus,
)


# ============================================================
# CONFIGURATION
# ============================================================

FEATURES = [32, 64, 128, 256, 512]

INPUT_SHAPE = (1, 1, 256, 256)

WARMUP = 20
REPEATS = 100
TRIALS = 5

SEED = 42

OUTPUT_DIR = Path(
    "results/efficiency_repeated_v1"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL DEFINITIONS
# ============================================================

MODELS = {
    "U-Net": {
        "class": UNet,
        "checkpoint": (
            "results/checkpoints/"
            "best_unet_controlled_bcedice_seed42_rerun1.pth"
        ),
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "features": FEATURES,
        },
    },

    "Attention U-Net": {
        "class": AttentionUNet,
        "checkpoint": (
            "results/checkpoints/"
            "best_attn_unet_controlled_bcedice_seed42_rerun1.pth"
        ),
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "features": FEATURES,
        },
    },

    "U-Net++": {
        "class": UNetPlusPlus,
        "checkpoint": (
            "results/checkpoints/"
            "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth"
        ),
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "deep_supervision": False,
            "features": FEATURES,
        },
    },

    "Attention U-Net++": {
        "class": AttnUNetPlusPlus,
        "checkpoint": (
            "results/checkpoints/"
            "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth"
        ),
        "kwargs": {
            "in_channels": 1,
            "num_classes": 1,
            "deep_supervision": False,
            "features": FEATURES,
        },
    },
}


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(config):

    model = config["class"](
        **config["kwargs"]
    )

    checkpoint = torch.load(
        config["checkpoint"],
        map_location=DEVICE,
        weights_only=False,
    )

    state_dict = (
        checkpoint["model_state"]
        if isinstance(checkpoint, dict)
        and "model_state" in checkpoint
        else checkpoint
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# PARAMETERS
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ============================================================
# MACS AND FLOPS
# ============================================================

def calculate_flops(model, sample):

    from thop import profile

    macs, _ = profile(
        model,
        inputs=(sample,),
        verbose=False,
    )

    return float(macs), float(2 * macs)


# ============================================================
# ONE BENCHMARK TRIAL
# ============================================================

def benchmark_trial(model, sample):

    # Warm-up
    with torch.inference_mode():

        for _ in range(WARMUP):
            _ = model(sample)

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()

        # Reset peak memory after warm-up
        torch.cuda.reset_peak_memory_stats(
            DEVICE
        )

        start = torch.cuda.Event(
            enable_timing=True
        )

        end = torch.cuda.Event(
            enable_timing=True
        )

        with torch.inference_mode():

            start.record()

            for _ in range(REPEATS):
                _ = model(sample)

            end.record()

            torch.cuda.synchronize()

        elapsed_ms = start.elapsed_time(end)

        latency_ms = elapsed_ms / REPEATS

        peak_memory_mb = (
            torch.cuda.max_memory_allocated(DEVICE)
            / (1024 ** 2)
        )

    else:

        with torch.inference_mode():

            start_time = time.perf_counter()

            for _ in range(REPEATS):
                _ = model(sample)

            elapsed = (
                time.perf_counter() - start_time
            )

        latency_ms = (
            elapsed / REPEATS
        ) * 1000

        peak_memory_mb = np.nan

    throughput = 1000.0 / latency_ms

    return {
        "latency_ms": latency_ms,
        "images_per_second": throughput,
        "peak_gpu_memory_MB": peak_memory_mb,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("REPEATED LUNG SEGMENTATION EFFICIENCY BENCHMARK")
    print("=" * 76)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(DEVICE)
        )

    print(f"Trials per model: {TRIALS}")
    print(f"Warm-up per trial: {WARMUP}")
    print(f"Timed iterations per trial: {REPEATS}")

    # Safety checks
    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    for name, config in MODELS.items():

        if not Path(config["checkpoint"]).is_file():

            raise FileNotFoundError(
                f"Missing checkpoint for {name}: "
                f"{config['checkpoint']}"
            )

    if DEVICE.type == "cuda":

        torch.backends.cudnn.benchmark = True

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    rng = random.Random(SEED)

    sample = torch.randn(
        INPUT_SHAPE,
        device=DEVICE,
    )

    trial_results = []

    parameter_results = {}

    macs_results = {}

    # --------------------------------------------------------
    # Independent trials
    # --------------------------------------------------------

    for trial in range(1, TRIALS + 1):

        print("\n" + "=" * 76)
        print(f"TRIAL {trial}/{TRIALS}")
        print("=" * 76)

        model_names = list(MODELS.keys())

        rng.shuffle(model_names)

        for name in model_names:

            print(f"\nBenchmarking: {name}")

            config = MODELS[name]

            model = load_model(config)

            # Parameters
            if name not in parameter_results:

                total, trainable = count_parameters(
                    model
                )

                parameter_results[name] = {
                    "parameters": total,
                    "trainable_parameters": trainable,
                    "parameters_M": total / 1e6,
                }

            # MACs/FLOPs calculated once per model
            if name not in macs_results:

                try:

                    macs, flops = calculate_flops(
                        model,
                        sample,
                    )

                except Exception as exc:

                    print(
                        f"THOP calculation unavailable: {exc}"
                    )

                    macs = np.nan
                    flops = np.nan

                macs_results[name] = {
                    "MACs_G": macs / 1e9,
                    "FLOPs_G": flops / 1e9,
                }

            measurement = benchmark_trial(
                model,
                sample,
            )

            row = {
                "trial": trial,
                "model": name,
                **measurement,
            }

            trial_results.append(row)

            print(
                f"Latency: "
                f"{measurement['latency_ms']:.4f} ms"
            )

            print(
                f"Throughput: "
                f"{measurement['images_per_second']:.2f} images/sec"
            )

            print(
                f"Peak GPU memory: "
                f"{measurement['peak_gpu_memory_MB']:.2f} MB"
            )

            del model

            gc.collect()

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        # Save after every completed trial
        pd.DataFrame(
            trial_results
        ).to_csv(
            OUTPUT_DIR / "individual_trial_results.csv",
            index=False,
        )

        print(
            f"\nTrial {trial} saved successfully."
        )

    # --------------------------------------------------------
    # Final trial summary
    # --------------------------------------------------------

    trials_df = pd.DataFrame(
        trial_results
    )

    summary_rows = []

    for name in MODELS:

        subset = trials_df[
            trials_df["model"] == name
        ]

        params = parameter_results[name]
        complexity = macs_results[name]

        summary_rows.append({

            "model": name,

            **params,

            **complexity,

            "latency_mean_ms": (
                subset["latency_ms"].mean()
            ),

            "latency_sd_ms": (
                subset["latency_ms"].std(ddof=1)
            ),

            "latency_median_ms": (
                subset["latency_ms"].median()
            ),

            "throughput_mean_images_sec": (
                subset["images_per_second"].mean()
            ),

            "throughput_sd_images_sec": (
                subset["images_per_second"].std(ddof=1)
            ),

            "peak_memory_mean_MB": (
                subset["peak_gpu_memory_MB"].mean()
            ),

            "peak_memory_sd_MB": (
                subset["peak_gpu_memory_MB"].std(ddof=1)
            ),
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    trials_df.to_csv(
        OUTPUT_DIR / "individual_trial_results.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "efficiency_mean_sd_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = [
        "REPEATED EFFICIENCY BENCHMARK",
        "=" * 76,
        f"Device: {DEVICE}",
        (
            f"GPU: {torch.cuda.get_device_name(DEVICE)}"
            if DEVICE.type == "cuda"
            else "GPU: Not available"
        ),
        f"Trials per model: {TRIALS}",
        f"Warm-up iterations: {WARMUP}",
        f"Timed iterations per trial: {REPEATS}",
        f"Input shape: {INPUT_SHAPE}",
        "Timing: CUDA events" if DEVICE.type == "cuda"
        else "Timing: perf_counter",
        "",
        summary_df.to_string(index=False),
        "",
        "NOTE: FLOPs are estimated as approximately 2 x MACs.",
        "THOP may omit certain operations.",
        "Trial standard deviation is descriptive variability.",
    ]

    (OUTPUT_DIR / "benchmark_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("FINAL EFFICIENCY SUMMARY")
    print("=" * 76)

    print(
        summary_df.to_string(index=False)
    )

    print("\nSaved outputs:")
    print(OUTPUT_DIR)

    print("\nOriginal benchmark CSV was not modified.")
    print("Trained checkpoints were not modified.")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"\nBENCHMARK FAILED: {exc}",
            file=sys.stderr,
        )

        raise
