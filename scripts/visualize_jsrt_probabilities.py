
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


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_PATH = PROJECT_ROOT / "data" / "splits" / "jsrt_external_pfs.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "results" / "jsrt_diagnostics"

FEATURES = [32, 64, 128, 256, 512]
THRESHOLD = 0.5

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


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_model(model_name, config):
    model_class = config["class"]

    if model_name == "unet":
        model = model_class(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        )
    elif model_name == "attn_unet":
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


# --------------------------------------------------
# GROUND-TRUTH LUNG REGION EXTRACTION
# --------------------------------------------------

def get_lung_regions(mask):
    """
    Extract the two ground-truth lung regions.
    Returns viewer-left and viewer-right binary masks.
    """

    binary_mask = (mask > 0.5).astype(np.uint8)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )

    components = []

    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])

        if area > 0:
            center_x = float(centroids[component_id][0])
            components.append((center_x, component_id, area))

    if len(components) < 2:
        raise ValueError(
            f"Expected two lung components, found {len(components)}"
        )

    # Keep the two largest components if extra small components exist.
    components = sorted(
        components,
        key=lambda item: item[2],
        reverse=True,
    )[:2]

    # Sort by horizontal position: viewer-left first.
    components = sorted(components, key=lambda item: item[0])

    viewer_left = (labels == components[0][1])
    viewer_right = (labels == components[1][1])

    return viewer_left, viewer_right, len(components)


# --------------------------------------------------
# PROBABILITY STATISTICS
# --------------------------------------------------

def calculate_region_statistics(probabilities, region, prefix):
    values = probabilities[region]

    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_pixels_ge_05": 0,
            f"{prefix}_coverage_pct": np.nan,
        }

    active_pixels = int(np.sum(values >= THRESHOLD))

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_pixels_ge_05": active_pixels,
        f"{prefix}_coverage_pct": float(
            100.0 * active_pixels / values.size
        ),
    }


def calculate_probability_row(
    model_name,
    patient_id,
    probabilities,
    ground_truth,
):
    viewer_left, viewer_right, component_count = get_lung_regions(
        ground_truth
    )

    background = ~(viewer_left | viewer_right)

    prediction = probabilities >= THRESHOLD

    row = {
        "model": model_name,
        "patient_id": str(patient_id),
        "gt_pixels": int(np.sum(ground_truth > 0.5)),
        "predicted_pixels": int(np.sum(prediction)),
        "lung_components": component_count,
    }

    row.update(
        calculate_region_statistics(
            probabilities,
            viewer_left,
            "viewer_left",
        )
    )

    row.update(
        calculate_region_statistics(
            probabilities,
            viewer_right,
            "viewer_right",
        )
    )

    row.update(
        calculate_region_statistics(
            probabilities,
            background,
            "background",
        )
    )

    return row


# --------------------------------------------------
# MAIN FULL-DATASET AUDIT
# --------------------------------------------------

def main():
    print("=" * 65)
    print("FULL JSRT PROBABILITY ACTIVATION AUDIT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = JSRTDataset(
        str(CSV_PATH),
        img_size=(256, 256),
    )

    print(f"JSRT images: {len(dataset)}")
    print(f"Models: {len(MODEL_CONFIGS)}")
    print(f"Expected audit rows: {len(dataset) * len(MODEL_CONFIGS)}")
    print(f"Device: {DEVICE}")

    all_rows = []

    for model_name, config in MODEL_CONFIGS.items():
        print("\n" + "-" * 65)
        print(f"PROCESSING MODEL: {model_name}")
        print("-" * 65)

        model = load_model(model_name, config)

        for index in range(len(dataset)):
            sample = dataset[index]

            image = sample["image"].unsqueeze(0).to(DEVICE)
            ground_truth = (
                sample["mask"].squeeze().cpu().numpy() > 0.5
            ).astype(np.uint8)

            patient_id = sample.get(
                "patient_id",
                f"sample_{index:03d}",
            )

            with torch.inference_mode():
                logits = get_logits(model, image)
                probabilities = torch.sigmoid(logits)

            probability_map = (
                probabilities.squeeze().cpu().numpy().astype(np.float32)
            )

            if probability_map.shape != ground_truth.shape:
                raise ValueError(
                    f"Shape mismatch for {patient_id}: "
                    f"probabilities={probability_map.shape}, "
                    f"mask={ground_truth.shape}"
                )

            row = calculate_probability_row(
                model_name=model_name,
                patient_id=patient_id,
                probabilities=probability_map,
                ground_truth=ground_truth,
            )

            all_rows.append(row)

            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(
                    f"{model_name}: "
                    f"processed {index + 1}/{len(dataset)}"
                )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------
    # SAVE PER-IMAGE AUDIT
    # --------------------------------------------------

    audit_df = pd.DataFrame(all_rows)

    audit_path = OUTPUT_DIR / "jsrt_probability_audit.csv"
    audit_df.to_csv(audit_path, index=False)

    # --------------------------------------------------
    # CREATE MODEL-LEVEL SUMMARY
    # --------------------------------------------------

    numeric_columns = [
        column
        for column in audit_df.select_dtypes(include=[np.number]).columns
        if column != "lung_components"
    ]

    summary_df = (
        audit_df
        .groupby("model")[numeric_columns]
        .mean()
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "jsrt_probability_audit_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)

    print(f"Total rows: {len(audit_df)}")
    print(f"Expected rows: {len(dataset) * len(MODEL_CONFIGS)}")
    print(f"Per-image CSV: {audit_path}")
    print(f"Summary CSV: {summary_path}")

    print("\nMODEL SUMMARY:")
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
