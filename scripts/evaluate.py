
"""
Evaluate a trained segmentation model on the untouched test set.

Outputs:
1. Per-image metrics CSV
2. Overall and source-wise summary CSV

HD95 and ASD are reported in pixels because voxel_spacing=(1.0, 1.0).
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from src.models import (
    UNet,
    AttentionUNet,
    UNetPlusPlus,
    AttnUNetPlusPlus,
)
from src.dataset import LungDataset, JSRTDataset
from src.metrics import evaluate_batch_metrics


FEATURES = [32, 64, 128, 256, 512]


METRIC_KEYS = [
    "dice",
    "iou",
    "hd95",
    "asd",
    "precision",
    "recall",
    "specificity",
]



def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate segmentation model on test data"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "unet",
            "attn_unet",
            "unet_plusplus",
            "attn_unetpp"
        ]
    )

    parser.add_argument(
        "--test_csv",
        type=str,
        default="data/splits/test.csv"
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/unet_test_metrics.csv"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1
    )

    # Select internal or external dataset loader
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["lung", "jsrt"],
        default="lung",
        help="Dataset loader to use"
    )

    return parser.parse_args()


def build_evaluation_model(model_name):

    if model_name == "unet":
        return UNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES
        )

    elif model_name == "attn_unet":
        return AttentionUNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES
        )

    elif model_name == "unet_plusplus":
        return UNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES
        )

    elif model_name == "attn_unetpp":
        return AttnUNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES
        )

    raise ValueError(f"Unknown model: {model_name}")


def load_checkpoint(model, checkpoint_path, device):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    state_dict = (
        checkpoint["model_state"]
        if isinstance(checkpoint, dict)
        and "model_state" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict)

    return checkpoint


def get_single_metric(metric_values):

    if metric_values is None or len(metric_values) == 0:
        return float("nan")

    return float(metric_values[0])


def calculate_summary(results_df):

    metric_columns = [
        "dice",
        "iou",
        "hd95_px",
        "asd_px",
        "precision",
        "recall",
        "specificity"
    ]

    summary_rows = []

    groups = [
        ("Overall", results_df),
        *[
            (str(source), group)
            for source, group in results_df.groupby("source")
        ]
    ]

    for group_name, group_df in groups:

        row = {
            "group": group_name,
            "num_images": len(group_df)
        }

        for metric in metric_columns:

            values = pd.to_numeric(
                group_df[metric],
                errors="coerce"
            ).dropna()

            row[f"{metric}_mean"] = (
                float(values.mean())
                if len(values) > 0
                else float("nan")
            )

            row[f"{metric}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else float("nan")
            )

            if metric in ["hd95_px", "asd_px"]:
                row[f"{metric}_valid_count"] = len(values)

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def main():

    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n========================================")
    print(" LUNG SEGMENTATION TEST EVALUATION")
    print("========================================")

    print(f"Model:      {args.model}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test CSV:   {args.test_csv}")
    print(f"Device:     {device.upper()}")

    if not os.path.exists(args.test_csv):
        raise FileNotFoundError(
            f"Test CSV not found: {args.test_csv}"
        )

    # Build the same architecture used during training.
    model = build_evaluation_model(args.model)

    checkpoint = load_checkpoint(
        model,
        args.checkpoint,
        device
    )

    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        print(f"Checkpoint best epoch: {checkpoint['epoch']}")

    model.to(device)
    model.eval()

    # Load the untouched test dataset without augmentation.

    # Load the selected dataset without augmentation.
    if args.dataset == "jsrt":
        dataset = JSRTDataset(
            args.test_csv,
            img_size=(256, 256)
        )
    else:
        dataset = LungDataset(
            args.test_csv,
            is_train=False,
            img_size=(256, 256)
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda")
    )


    print(f"\nTest images: {len(dataset)}")
    print("Starting evaluation...\n")

    result_rows = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader):

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            predictions = model(images)

            # Handle deep-supervision models safely.
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[-1]

            probabilities = torch.sigmoid(predictions)

            # Evaluate one image at a time so distance metrics
            # remain correctly associated with each patient.
            for image_index in range(images.size(0)):

                image_probs = probabilities[image_index:image_index + 1]
                image_mask = masks[image_index:image_index + 1]

                metrics = evaluate_batch_metrics(
                    image_probs,
                    image_mask,
                    threshold=0.5,
                    voxel_spacing=(1.0, 1.0)
                )

                row = {
                    "patient_id": str(batch["patient_id"][image_index]),
                    "source": str(batch["source"][image_index]),
                }

                for metric in METRIC_KEYS:
                    value = get_single_metric(metrics.get(metric, []))

                    if metric == "hd95":
                        row["hd95_px"] = value
                    elif metric == "asd":
                        row["asd_px"] = value
                    else:
                        row[metric] = value

                result_rows.append(row)

            completed = len(result_rows)

            if completed % 10 == 0 or completed == len(dataset):
                print(
                    f"Evaluated {completed}/{len(dataset)} images"
                )

    # Create per-image results.
    results_df = pd.DataFrame(result_rows)

    if len(results_df) != len(dataset):
        raise RuntimeError(
            f"Expected {len(dataset)} results, "
            f"but obtained {len(results_df)}"
        )

    # Save individual results.
    output_path = args.output_csv
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results_df.to_csv(output_path, index=False)

    # Save overall and source-wise summaries.
    summary_df = calculate_summary(results_df)

    summary_path = (
        os.path.splitext(output_path)[0] + "_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\n========================================")
    print(" TEST EVALUATION RESULTS")
    print("========================================")

    print(summary_df.to_string(index=False))

    print("\nSaved individual results:")
    print(output_path)

    print("\nSaved summary results:")
    print(summary_path)

    print("\nIMPORTANT:")
    print("HD95 and ASD are measured in pixels, not millimetres.")
    print("These are test-set results, not validation results.")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
