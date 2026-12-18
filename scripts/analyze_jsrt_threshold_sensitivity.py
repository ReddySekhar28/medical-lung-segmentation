
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import JSRTDataset
from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_PATH = PROJECT_ROOT / "data" / "splits" / "jsrt_external_pfs.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "results" / "jsrt_diagnostics"

FEATURES = [32, 64, 128, 256, 512]

THRESHOLDS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75]

MODEL_CONFIGS = {
    "unet": {
        "class": UNet,
        "checkpoint": "best_unet_controlled_bcedice_seed42_rerun1.pth",
    },
    "attn_unet": {
        "class": AttentionUNet,
        "checkpoint": "best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
    },
    "unet_plusplus": {
        "class": UNetPlusPlus,
        "checkpoint": "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
    },
    "attn_unetpp": {
        "class": AttnUNetPlusPlus,
        "checkpoint": "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
    },
}


def load_model(model_name, config):
    model_class = config["class"]

    if model_name in ["unet", "attn_unet"]:
        model = model_class(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        )
    else:
        model = model_class(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES,
        )

    checkpoint_path = CHECKPOINT_DIR / config["checkpoint"]

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(DEVICE)
    model.eval()

    print(f"Loaded {model_name}: {checkpoint_path.name}")

    return model


def get_logits(model, image):
    output = model(image)

    if isinstance(output, (tuple, list)):
        output = output[-1]

    return output


def get_lung_regions(mask):
    binary_mask = (mask > 0.5).astype(np.uint8)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )

    components = []

    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])

        if area > 0:
            components.append(
                (
                    float(centroids[component_id][0]),
                    component_id,
                    area,
                )
            )

    if len(components) < 2:
        raise ValueError(
            f"Expected two lung components, found {len(components)}"
        )

    # Keep the two largest components, then order by horizontal position.
    components = sorted(
        components,
        key=lambda item: item[2],
        reverse=True,
    )[:2]

    components = sorted(components, key=lambda item: item[0])

    viewer_left = labels == components[0][1]
    viewer_right = labels == components[1][1]

    return viewer_left, viewer_right


def calculate_metrics(probabilities, ground_truth, threshold):
    prediction = probabilities >= threshold
    gt = ground_truth > 0.5

    tp = int(np.logical_and(prediction, gt).sum())
    fp = int(np.logical_and(prediction, ~gt).sum())
    fn = int(np.logical_and(~prediction, gt).sum())

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn
    precision_denominator = tp + fp
    recall_denominator = tp + fn

    dice = (
        2 * tp / dice_denominator
        if dice_denominator > 0 else 0.0
    )

    iou = (
        tp / iou_denominator
        if iou_denominator > 0 else 0.0
    )

    precision = (
        tp / precision_denominator
        if precision_denominator > 0 else 0.0
    )

    recall = (
        tp / recall_denominator
        if recall_denominator > 0 else 0.0
    )

    viewer_left, viewer_right = get_lung_regions(gt)

    left_pixels = int(viewer_left.sum())
    right_pixels = int(viewer_right.sum())

    left_covered = int(np.logical_and(prediction, viewer_left).sum())
    right_covered = int(np.logical_and(prediction, viewer_right).sum())

    left_coverage = 100.0 * left_covered / left_pixels
    right_coverage = 100.0 * right_covered / right_pixels

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "predicted_pixels": int(prediction.sum()),
        "viewer_left_coverage_pct": left_coverage,
        "viewer_right_coverage_pct": right_coverage,
        "viewer_left_active": left_covered > 0,
        "viewer_right_active": right_covered > 0,
        "both_lungs_active": left_covered > 0 and right_covered > 0,
    }


def main():
    print("=" * 70)
    print("JSRT EXTERNAL THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = JSRTDataset(
        str(CSV_PATH),
        img_size=(256, 256),
    )

    if len(dataset) != 247:
        raise ValueError(f"Expected 247 images, found {len(dataset)}")

    print(f"Images: {len(dataset)}")
    print(f"Models: {len(MODEL_CONFIGS)}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Device: {DEVICE}")

    all_rows = []

    for model_name, config in MODEL_CONFIGS.items():
        print("\n" + "-" * 70)
        print(f"PROCESSING: {model_name}")
        print("-" * 70)

        model = load_model(model_name, config)

        for index in range(len(dataset)):
            sample = dataset[index]

            image = sample["image"].unsqueeze(0).to(DEVICE)
            ground_truth = (
                sample["mask"].squeeze().cpu().numpy()
            )

            patient_id = sample.get(
                "patient_id",
                f"sample_{index:03d}",
            )

            with torch.inference_mode():
                logits = get_logits(model, image)
                probabilities = torch.sigmoid(logits)

            probability_map = (
                probabilities.squeeze().cpu().numpy()
            )

            if probability_map.shape != ground_truth.shape:
                raise ValueError(
                    f"Shape mismatch for {patient_id}"
                )

            for threshold in THRESHOLDS:
                metrics = calculate_metrics(
                    probability_map,
                    ground_truth,
                    threshold,
                )

                all_rows.append({
                    "model": model_name,
                    "patient_id": str(patient_id),
                    "threshold": threshold,
                    **metrics,
                })

            if (index + 1) % 50 == 0 or index + 1 == len(dataset):
                print(
                    f"{model_name}: {index + 1}/{len(dataset)}"
                )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = pd.DataFrame(all_rows)

    expected_rows = (
        len(dataset) * len(MODEL_CONFIGS) * len(THRESHOLDS)
    )

    if len(results) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, got {len(results)}"
        )

    summary = (
        results
        .groupby(["model", "threshold"])
        .agg(
            images=("patient_id", "count"),
            mean_dice=("dice", "mean"),
            std_dice=("dice", "std"),
            mean_iou=("iou", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_predicted_pixels=("predicted_pixels", "mean"),
            mean_left_coverage_pct=(
                "viewer_left_coverage_pct", "mean"
            ),
            mean_right_coverage_pct=(
                "viewer_right_coverage_pct", "mean"
            ),
            both_lungs_active_images=("both_lungs_active", "sum"),
        )
        .reset_index()
    )

    per_image_path = (
        OUTPUT_DIR / "jsrt_threshold_sensitivity_per_image.csv"
    )

    summary_path = (
        OUTPUT_DIR / "jsrt_threshold_sensitivity_summary.csv"
    )

    results.to_csv(per_image_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("THRESHOLD SENSITIVITY SUMMARY")
    print("=" * 70)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Total rows: {len(results)}")
    print(f"Expected rows: {expected_rows}")
    print(f"Per-image results: {per_image_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    main()
