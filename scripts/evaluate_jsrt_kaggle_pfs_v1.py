
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import LungDataset, JSRTDataset
from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_CSV = PROJECT_ROOT / "data" / "splits" / "val_split.csv"
JSRT_CSV = PROJECT_ROOT / "results" / "jsrt_kaggle_pfs_masks_v1" / "jsrt_kaggle_external_pfs.csv"

CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "results" / "jsrt_kaggle_external_evaluation_v1"

FEATURES = [32, 64, 128, 256, 512]

# Fine-grained threshold search.
THRESHOLDS = np.round(
    np.arange(0.01, 1.00, 0.01),
    2,
)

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


# ============================================================
# MODEL LOADING
# ============================================================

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


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(probabilities, ground_truth, threshold):
    prediction = probabilities >= threshold
    gt = ground_truth > 0.5

    tp = int(np.logical_and(prediction, gt).sum())
    fp = int(np.logical_and(prediction, ~gt).sum())
    fn = int(np.logical_and(~prediction, gt).sum())

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn

    dice = (
        2.0 * tp / dice_denominator
        if dice_denominator > 0 else 0.0
    )

    iou = (
        tp / iou_denominator
        if iou_denominator > 0 else 0.0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "predicted_pixels": int(prediction.sum()),
    }


# ============================================================
# CALIBRATION ON INTERNAL VALIDATION
# ============================================================

def calibrate_model(model_name, model, val_dataset):
    print(f"\nCalibrating {model_name} on internal validation...")

    per_image_rows = []

    for index in range(len(val_dataset)):
        sample = val_dataset[index]

        image = sample["image"].unsqueeze(0).to(DEVICE)
        ground_truth = sample["mask"].squeeze().cpu().numpy()

        patient_id = sample["patient_id"]
        source = sample["source"]

        with torch.inference_mode():
            logits = get_logits(model, image)
            probabilities = torch.sigmoid(logits)

        probability_map = probabilities.squeeze().cpu().numpy()

        if probability_map.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch for validation patient {patient_id}"
            )

        for threshold in THRESHOLDS:
            metrics = calculate_metrics(
                probability_map,
                ground_truth,
                float(threshold),
            )

            per_image_rows.append({
                "model": model_name,
                "patient_id": patient_id,
                "source": source,
                "threshold": float(threshold),
                **metrics,
            })

        if (index + 1) % 25 == 0 or index + 1 == len(val_dataset):
            print(
                f"Validation: {index + 1}/{len(val_dataset)}"
            )

    per_image_df = pd.DataFrame(per_image_rows)

    summary = (
        per_image_df
        .groupby(["model", "threshold"])
        .agg(
            images=("patient_id", "count"),
            mean_dice=("dice", "mean"),
            std_dice=("dice", "std"),
            mean_iou=("iou", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
        )
        .reset_index()
    )

    # Select threshold with highest mean per-image validation Dice.
    best_row = (
        summary
        .sort_values(
            ["mean_dice", "threshold"],
            ascending=[False, True],
        )
        .iloc[0]
    )

    selected_threshold = float(best_row["threshold"])

    # Also retrieve the standard 0.5 validation result.
    baseline_row = summary[
        np.isclose(summary["threshold"], 0.50)
    ].iloc[0]

    calibration_result = {
        "model": model_name,
        "selected_threshold": selected_threshold,
        "validation_dice_at_selected": float(best_row["mean_dice"]),
        "validation_iou_at_selected": float(best_row["mean_iou"]),
        "validation_precision_at_selected": float(best_row["mean_precision"]),
        "validation_recall_at_selected": float(best_row["mean_recall"]),
        "validation_dice_at_050": float(baseline_row["mean_dice"]),
        "validation_dice_std_at_selected": float(best_row["std_dice"]),
    }

    print(
        f"Selected threshold: {selected_threshold:.2f} | "
        f"Validation Dice: {best_row['mean_dice']:.4f} | "
        f"Dice at 0.50: {baseline_row['mean_dice']:.4f}"
    )

    return calibration_result, per_image_df, summary


# ============================================================
# EXTERNAL JSRT EVALUATION
# ============================================================

def evaluate_jsrt(model_name, model, jsrt_dataset, selected_threshold):
    print(
        f"\nEvaluating {model_name} on JSRT "
        f"at threshold {selected_threshold:.2f} and 0.50..."
    )

    rows = []

    for index in range(len(jsrt_dataset)):
        sample = jsrt_dataset[index]

        image = sample["image"].unsqueeze(0).to(DEVICE)
        ground_truth = sample["mask"].squeeze().cpu().numpy()

        patient_id = sample["patient_id"]
        source = sample["source"]

        with torch.inference_mode():
            logits = get_logits(model, image)
            probabilities = torch.sigmoid(logits)

        probability_map = probabilities.squeeze().cpu().numpy()

        if probability_map.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch for JSRT patient {patient_id}"
            )

        # Evaluate the validation-selected threshold and baseline 0.50.
        for threshold_type, threshold in [
            ("validation_calibrated", selected_threshold),
            ("fixed_0.50", 0.50),
        ]:
            metrics = calculate_metrics(
                probability_map,
                ground_truth,
                threshold,
            )

            rows.append({
                "model": model_name,
                "patient_id": patient_id,
                "source": source,
                "threshold_type": threshold_type,
                "threshold": float(threshold),
                **metrics,
            })

        if (index + 1) % 50 == 0 or index + 1 == len(jsrt_dataset):
            print(f"JSRT: {index + 1}/{len(jsrt_dataset)}")

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("VALIDATION-BASED THRESHOLD CALIBRATION AND JSRT EVALUATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    val_dataset = LungDataset(
        str(VAL_CSV),
        is_train=False,
        img_size=(256, 256),
    )

    jsrt_dataset = JSRTDataset(
        str(JSRT_CSV),
        img_size=(256, 256),
    )

    print(f"Internal validation images: {len(val_dataset)}")
    print(f"External JSRT images: {len(jsrt_dataset)}")
    print(f"Threshold candidates: {len(THRESHOLDS)}")
    print(f"Device: {DEVICE}")

    if len(val_dataset) != 105:
        raise ValueError(
            f"Expected 105 validation images, found {len(val_dataset)}"
        )

    if len(jsrt_dataset) != 247:
        raise ValueError(
            f"Expected 247 JSRT images, found {len(jsrt_dataset)}"
        )

    calibration_results = []
    validation_details = []
    validation_summaries = []
    external_results = []

    for model_name, config in MODEL_CONFIGS.items():
        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        model = load_model(model_name, config)

        calibration, val_details, val_summary = calibrate_model(
            model_name,
            model,
            val_dataset,
        )

        calibration_results.append(calibration)
        validation_details.append(val_details)
        validation_summaries.append(val_summary)

        selected_threshold = calibration["selected_threshold"]

        jsrt_details = evaluate_jsrt(
            model_name,
            model,
            jsrt_dataset,
            selected_threshold,
        )

        external_results.append(jsrt_details)

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    calibration_df = pd.DataFrame(calibration_results)

    validation_details_df = pd.concat(
        validation_details,
        ignore_index=True,
    )

    validation_summary_df = pd.concat(
        validation_summaries,
        ignore_index=True,
    )

    external_details_df = pd.concat(
        external_results,
        ignore_index=True,
    )

    external_summary_df = (
        external_details_df
        .groupby(["model", "threshold_type", "threshold"])
        .agg(
            images=("patient_id", "count"),
            mean_dice=("dice", "mean"),
            std_dice=("dice", "std"),
            mean_iou=("iou", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_predicted_pixels=("predicted_pixels", "mean"),
        )
        .reset_index()
    )

    calibration_df.to_csv(
        OUTPUT_DIR / "selected_thresholds.csv",
        index=False,
    )

    validation_details_df.to_csv(
        OUTPUT_DIR / "validation_per_image_thresholds.csv",
        index=False,
    )

    validation_summary_df.to_csv(
        OUTPUT_DIR / "validation_threshold_summary.csv",
        index=False,
    )

    external_details_df.to_csv(
        OUTPUT_DIR / "jsrt_calibrated_per_image.csv",
        index=False,
    )

    external_summary_df.to_csv(
        OUTPUT_DIR / "jsrt_calibrated_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SELECTED THRESHOLDS FROM INTERNAL VALIDATION")
    print("=" * 70)

    print(calibration_df.round(4).to_string(index=False))

    print("\n" + "=" * 70)
    print("EXTERNAL JSRT RESULTS")
    print("=" * 70)

    print(external_summary_df.round(4).to_string(index=False))

    print("\n" + "=" * 70)
    print("CALIBRATION AND EXTERNAL EVALUATION COMPLETED")
    print("=" * 70)

    print(f"Selected thresholds: {OUTPUT_DIR / 'selected_thresholds.csv'}")
    print(f"Validation summary: {OUTPUT_DIR / 'validation_threshold_summary.csv'}")
    print(f"JSRT summary: {OUTPUT_DIR / 'jsrt_calibrated_summary.csv'}")
    print(f"JSRT per-image: {OUTPUT_DIR / 'jsrt_calibrated_per_image.csv'}")


if __name__ == "__main__":
    main()
