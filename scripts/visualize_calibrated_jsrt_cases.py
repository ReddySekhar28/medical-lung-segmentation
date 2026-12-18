
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import JSRTDataset
from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

JSRT_CSV = PROJECT_ROOT / "data/splits/jsrt_external_pfs.csv"

RESULTS_CSV = (
    PROJECT_ROOT
    / "results/jsrt_diagnostics/calibration/jsrt_calibrated_per_image.csv"
)

CHECKPOINT_DIR = PROJECT_ROOT / "results/checkpoints"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results/jsrt_diagnostics/calibration/visual_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [32, 64, 128, 256, 512]

THRESHOLDS = {
    "U-Net": 0.47,
    "Attention U-Net": 0.49,
    "U-Net++": 0.49,
    "Attention U-Net++": 0.47,
}

CHECKPOINTS = {
    "U-Net": "best_unet_controlled_bcedice_seed42_rerun1.pth",
    "Attention U-Net": "best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
    "U-Net++": "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
    "Attention U-Net++": "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
}


# --------------------------------------------------
# MODEL CREATION
# --------------------------------------------------

def create_models():

    models = {
        "U-Net": UNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES
        ),

        "Attention U-Net": AttentionUNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES
        ),

        "U-Net++": UNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES
        ),

        "Attention U-Net++": AttnUNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES
        ),
    }

    for name, model in models.items():

        checkpoint_path = CHECKPOINT_DIR / CHECKPOINTS[name]

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        model.to(DEVICE)
        model.eval()

        print(f"Loaded: {name}")

    return models


# --------------------------------------------------
# SELECT REPRESENTATIVE CASES
# --------------------------------------------------

def select_cases():

    df = pd.read_csv(RESULTS_CSV)

    df = df[
        df["threshold_type"] == "validation_calibrated"
    ].copy()

    case_scores = (
        df.groupby("patient_id")["dice"]
        .mean()
        .sort_values(ascending=False)
    )

    best_cases = case_scores.head(3)
    worst_cases = case_scores.tail(3)

    print("\nBEST THREE CASES")
    print(best_cases)

    print("\nWORST THREE CASES")
    print(worst_cases)

    selected = []

    for patient_id in best_cases.index:
        selected.append((patient_id, "Best"))

    for patient_id in worst_cases.index:
        selected.append((patient_id, "Worst"))

    return selected


# --------------------------------------------------
# LOAD JSRT SAMPLES
# --------------------------------------------------

def load_selected_samples(selected_cases):

    dataset = JSRTDataset(
        csv_file=str(JSRT_CSV),
        img_size=(256, 256)
    )

    required_ids = {
        patient_id for patient_id, _ in selected_cases
    }

    samples = {}

    for index in range(len(dataset)):

        sample = dataset[index]
        patient_id = str(sample["patient_id"])

        if patient_id in required_ids:
            samples[patient_id] = sample

        if len(samples) == len(required_ids):
            break

    missing = required_ids - set(samples.keys())

    if missing:
        raise RuntimeError(
            f"Could not find these JSRT cases: {sorted(missing)}"
        )

    return samples


# --------------------------------------------------
# RUN MODEL PREDICTIONS
# --------------------------------------------------

def predict_all(models, image):

    image = image.unsqueeze(0).to(DEVICE)

    predictions = {}

    with torch.no_grad():

        for name, model in models.items():

            logits = model(image)
            probabilities = torch.sigmoid(logits)

            threshold = THRESHOLDS[name]

            prediction = (
                probabilities >= threshold
            ).float()

            predictions[name] = (
                prediction[0, 0].cpu().numpy()
            )

    return predictions


# --------------------------------------------------
# CREATE VISUAL COMPARISON
# --------------------------------------------------

def create_comparison(models, selected_cases, samples):

    columns = [
        "Original X-ray",
        "Ground truth",
        "U-Net",
        "Attention U-Net",
        "U-Net++",
        "Attention U-Net++",
    ]

    fig, axes = plt.subplots(
        nrows=len(selected_cases),
        ncols=6,
        figsize=(18, 3.4 * len(selected_cases))
    )

    if len(selected_cases) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (patient_id, case_type) in enumerate(selected_cases):

        sample = samples[patient_id]

        image = sample["image"].squeeze().numpy()
        mask = sample["mask"].squeeze().numpy()

        predictions = predict_all(models, sample["image"])

        mean_dice = (
            pd.read_csv(RESULTS_CSV)
            .query(
                "patient_id == @patient_id and "
                "threshold_type == 'validation_calibrated'"
            )["dice"]
            .mean()
        )

        images_to_show = [
            image,
            mask,
            predictions["U-Net"],
            predictions["Attention U-Net"],
            predictions["U-Net++"],
            predictions["Attention U-Net++"],
        ]

        for col, (title, visual) in enumerate(
            zip(columns, images_to_show)
        ):

            ax = axes[row, col]

            ax.imshow(
                visual,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            ax.axis("off")

            if row == 0:
                ax.set_title(title, fontsize=10)

            if col == 0:
                ax.set_ylabel(
                    f"{patient_id}\n{case_type}\nMean Dice: {mean_dice:.3f}",
                    fontsize=9
                )

        print(
            f"Visualized {patient_id} | "
            f"{case_type} | Mean Dice: {mean_dice:.4f}"
        )

    fig.suptitle(
        "JSRT External Evaluation - Validation-Calibrated Predictions",
        fontsize=15
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = OUTPUT_DIR / "calibrated_representative_cases.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n========================================")
    print("VISUAL COMPARISON COMPLETED")
    print("========================================")
    print(f"Saved: {output_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("========================================")
    print("CALIBRATED JSRT VISUAL DIAGNOSTICS")
    print("========================================")

    print(f"Device: {DEVICE}")

    selected_cases = select_cases()

    print("\nLoading JSRT samples...")
    samples = load_selected_samples(selected_cases)

    print("\nLoading four trained models...")
    models = create_models()

    print("\nGenerating visual comparison...")
    create_comparison(
        models,
        selected_cases,
        samples
    )
