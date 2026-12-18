
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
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

SAMPLE_INDICES = [0, 1, 3, 6, 9]

MODEL_CONFIGS = {
    "U-Net": {
        "class": UNet,
        "checkpoint": "best_unet_controlled_bcedice_seed42_rerun1.pth",
    },
    "Attention U-Net": {
        "class": AttentionUNet,
        "checkpoint": "best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
    },
    "U-Net++": {
        "class": UNetPlusPlus,
        "checkpoint": "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
    },
    "Attention U-Net++": {
        "class": AttnUNetPlusPlus,
        "checkpoint": "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
    },
}


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_model(model_name, config):
    model_class = config["class"]

    if model_name == "U-Net":
        model = model_class(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        )
    elif model_name == "Attention U-Net":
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
# IMAGE DISPLAY HELPERS
# --------------------------------------------------

def prepare_image_for_display(image):
    image = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(image, [1, 99])

    if high <= low:
        return np.zeros_like(image)

    image = np.clip((image - low) / (high - low), 0, 1)
    return image


def create_overlay(ax, image, mask, title):
    ax.imshow(image, cmap="gray")

    if np.any(mask):
        ax.contour(
            mask.astype(np.uint8),
            levels=[0.5],
            colors=["red"],
            linewidths=0.8,
        )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("=" * 65)
    print("ALL FOUR MODELS - JSRT EXTERNAL PREDICTION COMPARISON")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = JSRTDataset(
        str(CSV_PATH),
        img_size=(256, 256),
    )

    print(f"JSRT images: {len(dataset)}")
    print(f"Device: {DEVICE}")

    models = {}

    for model_name, config in MODEL_CONFIGS.items():
        models[model_name] = load_model(model_name, config)

    for sample_index in SAMPLE_INDICES:
        sample = dataset[sample_index]

        image_tensor = sample["image"].unsqueeze(0).to(DEVICE)
        ground_truth = sample["mask"].squeeze().cpu().numpy()

        patient_id = sample.get("patient_id", f"sample_{sample_index}")

        with torch.inference_mode():
            predictions = {}

            for model_name, model in models.items():
                logits = get_logits(model, image_tensor)
                probabilities = torch.sigmoid(logits)

                prediction = (
                    probabilities.squeeze().cpu().numpy() >= 0.5
                ).astype(np.uint8)

                predictions[model_name] = prediction

        original_image = image_tensor.squeeze().cpu().numpy()
        display_image = prepare_image_for_display(original_image)

        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes = axes.flatten()

        axes[0].imshow(display_image, cmap="gray")
        axes[0].set_title(f"{patient_id} - Original X-ray")
        axes[0].axis("off")

        create_overlay(
            axes[1],
            display_image,
            ground_truth,
            "Ground Truth",
        )

        model_names = list(MODEL_CONFIGS.keys())

        for position, model_name in enumerate(model_names, start=2):
            create_overlay(
                axes[position],
                display_image,
                predictions[model_name],
                model_name,
            )

        axes[5].axis("off")

        fig.suptitle(
            f"JSRT External Prediction Comparison - {patient_id}",
            fontsize=14,
        )

        plt.tight_layout()

        output_path = OUTPUT_DIR / f"all_models_{patient_id}.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {output_path}")

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=" * 65)
    print("ALL MODEL VISUALIZATIONS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
