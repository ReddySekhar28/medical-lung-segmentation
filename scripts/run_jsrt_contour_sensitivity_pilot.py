
from pathlib import Path
import sys
import random

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import (
    UNet,
    AttentionUNet,
    UNetPlusPlus,
    AttnUNetPlusPlus,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MANIFEST = ROOT / "data/splits/jsrt_external_pfs.csv"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_sensitivity_pilot_v1"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = ROOT / "results/checkpoints"

FEATURES = [32, 64, 128, 256, 512]
THRESHOLD = 0.50
RANDOM_SEED = 42

SELECTED_IMAGES = [
    "JPCLN001.jpg",
    "JPCLN082.jpg",
    "JPCNN011.jpg",
    "JPCNN093.jpg",
    "JPCLN016.jpg",
    "JPCLN098.jpg",
    "JPCLN154.jpg",
    "JPCNN083.jpg",
    "JPCLN021.jpg",
    "JPCLN077.jpg",
    "JPCLN129.jpg",
    "JPCNN063.jpg",
]

MODEL_CONFIGS = {
    "unet": (
        UNet(in_channels=1, num_classes=1, features=FEATURES),
        "best_unet_controlled_bcedice_seed42_rerun1.pth",
    ),
    "attn_unet": (
        AttentionUNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        ),
        "best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
    ),
    "unet_plusplus": (
        UNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES,
        ),
        "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
    ),
    "attn_unetpp": (
        AttnUNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES,
        ),
        "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
    ),
}

# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

manifest = pd.read_csv(MANIFEST)

selected_rows = manifest[
    manifest["image_path"].apply(
        lambda x: Path(str(x)).name in SELECTED_IMAGES
    )
].copy()

if len(selected_rows) != len(SELECTED_IMAGES):
    found = set(
        selected_rows["image_path"].apply(
            lambda x: Path(str(x)).name
        )
    )
    missing = sorted(set(SELECTED_IMAGES) - found)
    raise RuntimeError(f"Missing selected images: {missing}")

selected_rows["filename"] = selected_rows["image_path"].apply(
    lambda x: Path(str(x)).name
)

selected_rows = (
    selected_rows.set_index("filename")
    .loc[SELECTED_IMAGES]
    .reset_index()
)

print("Selected images:", len(selected_rows))
print("Device:", DEVICE)

# --------------------------------------------------
# IMAGE / MASK LOADING
# --------------------------------------------------

def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def load_image_and_mask(row):
    image_path = resolve_path(row["image_path"])
    mask_path = resolve_path(row["mask_path"])

    image = cv2.imread(
        str(image_path), cv2.IMREAD_GRAYSCALE
    )
    mask = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise RuntimeError(
            f"Could not load:\n{image_path}\n{mask_path}"
        )

    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch for {image_path.name}: "
            f"{image.shape} vs {mask.shape}"
        )

    mask = (mask > 127).astype(np.uint8)

    return image, mask


def normalize_image(image):
    image_float = image.astype(np.float32) / 255.0

    mean = image_float.mean()
    std = image_float.std()

    normalized = (
        image_float - mean
    ) / (std + 1e-8)

    tensor = torch.from_numpy(
        normalized.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)


# --------------------------------------------------
# CREATE PERTURBATION MASKS
# --------------------------------------------------

def create_perturbations(image, mask, seed):
    image_float = image.astype(np.float32)

    gx = cv2.Sobel(
        image_float, cv2.CV_32F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        image_float, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = np.sqrt(gx**2 + gy**2)

    # Three-pixel ground-truth boundary band.
    kernel = np.ones((3, 3), np.uint8)

    dilated = cv2.dilate(
        mask, kernel, iterations=3
    )
    eroded = cv2.erode(
        mask, kernel, iterations=3
    )

    boundary_band = dilated != eroded

    # Top 1% gradient candidates across the image.
    gradient_threshold = np.percentile(
        gradient, 99
    )

    targeted_mask = (
        (gradient >= gradient_threshold)
        & boundary_band
    ).astype(np.uint8)

    candidate_count = int(targeted_mask.sum())

    # Matched random control: same number of pixels,
    # sampled from the same boundary band.
    boundary_coordinates = np.argwhere(boundary_band)

    if candidate_count > len(boundary_coordinates):
        raise RuntimeError("Invalid random-control sample size")

    rng = np.random.default_rng(seed)

    chosen = rng.choice(
        len(boundary_coordinates),
        size=candidate_count,
        replace=False,
    )

    random_mask = np.zeros_like(mask, dtype=np.uint8)

    if candidate_count:
        coords = boundary_coordinates[chosen]
        random_mask[coords[:, 0], coords[:, 1]] = 1

    # In-memory inpainting only. No source image is changed.
    targeted_image = cv2.inpaint(
        image,
        targeted_mask,
        2,
        cv2.INPAINT_TELEA,
    )

    random_image = cv2.inpaint(
        image,
        random_mask,
        2,
        cv2.INPAINT_TELEA,
    )

    return {
        "Original": image,
        "Targeted_Attenuation": targeted_image,
        "Random_Control": random_image,
    }, candidate_count, float(gradient_threshold)


# --------------------------------------------------
# LOAD FOUR CHECKPOINTS READ-ONLY
# --------------------------------------------------

models = {}

for model_name, (model, checkpoint_name) in MODEL_CONFIGS.items():

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    models[model_name] = model

    print("Loaded:", model_name, checkpoint_name)

# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(probability, ground_truth):
    prediction = probability >= THRESHOLD

    gt = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction, gt
    ).sum()

    pred_count = prediction.sum()
    gt_count = gt.sum()

    dice = (
        2.0 * intersection / (pred_count + gt_count)
        if pred_count + gt_count > 0 else 1.0
    )

    recall = (
        intersection / gt_count
        if gt_count > 0 else 1.0
    )

    precision = (
        intersection / pred_count
        if pred_count > 0 else 0.0
    )

    return {
        "dice": float(dice),
        "recall": float(recall),
        "precision": float(precision),
        "predicted_pixels": int(pred_count),
        "ground_truth_pixels": int(gt_count),
        "mean_probability_inside_gt": float(
            probability[gt].mean()
        ),
    }


# --------------------------------------------------
# RUN PILOT
# --------------------------------------------------

all_results = []

for image_index, row in selected_rows.iterrows():

    filename = row["filename"]

    image, mask = load_image_and_mask(row)

    variants, candidate_count, grad_threshold = (
        create_perturbations(
            image,
            mask,
            RANDOM_SEED + image_index,
        )
    )

    print(
        f"\n{filename}: "
        f"targeted pixels={candidate_count}, "
        f"gradient threshold={grad_threshold:.2f}"
    )

    for model_name, model in models.items():

        probabilities = {}

        with torch.inference_mode():

            for variant_name, variant_image in variants.items():

                input_tensor = normalize_image(
                    variant_image
                )

                output = model(input_tensor)

                if isinstance(output, (tuple, list)):
                    output = output[-1]

                probability = torch.sigmoid(output)

                probabilities[variant_name] = (
                    probability.squeeze().cpu().numpy()
                )

        baseline_probability = probabilities["Original"]

        for variant_name, probability in probabilities.items():

            metrics = calculate_metrics(
                probability, mask
            )

            all_results.append({
                "filename": filename,
                "model": model_name,
                "condition": variant_name,
                "targeted_pixel_count": candidate_count,
                "gradient_threshold": grad_threshold,
                **metrics,
                "mean_absolute_probability_change": float(
                    np.abs(
                        probability - baseline_probability
                    ).mean()
                ),
                "max_absolute_probability_change": float(
                    np.abs(
                        probability - baseline_probability
                    ).max()
                ),
            })

results = pd.DataFrame(all_results)

per_image_path = OUTPUT_DIR / "pilot_per_image_results.csv"
results.to_csv(per_image_path, index=False)

summary = (
    results.groupby(["model", "condition"])
    .agg({
        "dice": "mean",
        "recall": "mean",
        "precision": "mean",
        "predicted_pixels": "mean",
        "mean_probability_inside_gt": "mean",
        "mean_absolute_probability_change": "mean",
        "max_absolute_probability_change": "mean",
        "targeted_pixel_count": "mean",
    })
    .reset_index()
)

summary_path = OUTPUT_DIR / "pilot_summary.csv"
summary.to_csv(summary_path, index=False)

print("\n==============================================")
print("JSRT CONTOUR SENSITIVITY PILOT SUMMARY")
print("==============================================")
print(summary.to_string(index=False))

print("\nPer-image results:", per_image_path)
print("Summary:", summary_path)
print("\nCompleted. Original images, masks and checkpoints were not modified.")
