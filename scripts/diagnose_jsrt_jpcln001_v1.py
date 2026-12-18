
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import JSRTDataset
from src.models import UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

JSRT_CSV = PROJECT_ROOT / "results/jsrt_pfs_masks_v2/jsrt_external_pfs.csv"
CHECKPOINT = (
    PROJECT_ROOT / "results/checkpoints/"
    "best_unet_controlled_bcedice_seed42_rerun1.pth"
)
THRESHOLDS_CSV = (
    PROJECT_ROOT / "results/jsrt_external_evaluation_v1/"
    "selected_thresholds.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results/jsrt_visual_diagnostic_v1"

PATIENT_ID = "JPCLN001"
FEATURES = [32, 64, 128, 256, 512]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = JSRTDataset(str(JSRT_CSV), img_size=(256, 256))

    matches = dataset.df.index[
        dataset.df["patient_id"].astype(str) == PATIENT_ID
    ].tolist()

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {PATIENT_ID} entry, found {len(matches)}"
        )

    index = matches[0]
    row = dataset.df.iloc[index]
    sample = dataset[index]

    # Load the original trained U-Net checkpoint without modifying it.
    model = UNet(
        in_channels=1,
        num_classes=1,
        features=FEATURES,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(DEVICE)
    model.eval()

    image_tensor = sample["image"].unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()

    # Reuse the threshold selected by the existing validation evaluation.
    threshold_df = pd.read_csv(THRESHOLDS_CSV)
    threshold = float(
        threshold_df.loc[
            threshold_df["model"] == "unet",
            "selected_threshold"
        ].iloc[0]
    )

    prediction = probabilities >= threshold
    ground_truth = sample["mask"].squeeze().numpy() > 0.5

    # Read the original image for display.
    raw_image = cv2.imread(
        str(row["image_path"]),
        cv2.IMREAD_GRAYSCALE,
    )

    if raw_image is None:
        raise FileNotFoundError(row["image_path"])

    raw_image = cv2.resize(
        raw_image,
        (256, 256),
        interpolation=cv2.INTER_AREA,
    )

    # Calculate Dice.
    intersection = np.logical_and(prediction, ground_truth).sum()
    denominator = prediction.sum() + ground_truth.sum()
    dice = (
        2.0 * intersection / denominator
        if denominator else 0.0
    )

    print(f"Patient: {PATIENT_ID}")
    print(f"Device: {DEVICE}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Probability range: {probabilities.min():.4f}–{probabilities.max():.4f}")
    print(f"Reference foreground pixels: {ground_truth.sum()}")
    print(f"Predicted foreground pixels: {prediction.sum()}")
    print(f"Dice: {dice:.4f}")

    # Build an RGB overlay:
    # Green = reference only, red = prediction only,
    # yellow = overlap.
    overlay = np.repeat(raw_image[:, :, None], 3, axis=2)

    only_gt = ground_truth & ~prediction
    only_pred = prediction & ~ground_truth
    overlap = ground_truth & prediction

    overlay[only_gt] = [0, 255, 0]
    overlay[only_pred] = [255, 0, 0]
    overlay[overlap] = [255, 255, 0]

    panels = [
        ("Original JSRT image", Image.fromarray(raw_image).convert("RGB")),
        ("PFS reference mask", Image.fromarray(
            (ground_truth * 255).astype(np.uint8)
        ).convert("RGB")),
        ("U-Net prediction", Image.fromarray(
            (prediction * 255).astype(np.uint8)
        ).convert("RGB")),
        ("Overlay: green=reference, red=prediction, yellow=overlap",
         Image.fromarray(overlay)),
    ]

    panel_size = 512
    label_height = 38
    canvas = Image.new(
        "RGB",
        (panel_size * 2, (panel_size + label_height) * 2),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for i, (label, panel) in enumerate(panels):
        panel = panel.resize(
            (panel_size, panel_size),
            Image.Resampling.NEAREST,
        )

        x = (i % 2) * panel_size
        y = (i // 2) * (panel_size + label_height)

        draw.text((x + 8, y + 10), label, fill="black")
        canvas.paste(panel, (x, y + label_height))

    output_path = OUTPUT_DIR / f"{PATIENT_ID}_unet_diagnostic.png"
    canvas.save(output_path)

    print(f"\nDiagnostic image saved to:\n{output_path}")


if __name__ == "__main__":
    main()
