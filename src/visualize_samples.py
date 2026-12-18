
from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

OUTPUT = ROOT / "results" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)


def get_pairs(dataset_name):
    dataset_dir = DATA / dataset_name
    image_dir = dataset_dir / "CXR_png"
    mask_dir = dataset_dir / "masks"

    pairs = []

    for image_path in image_dir.glob("*.png"):
        if dataset_name == "shenzhen":
            mask_name = image_path.stem + "_mask.png"
        else:
            mask_name = image_path.name

        mask_path = mask_dir / mask_name

        if mask_path.exists():
            pairs.append((image_path, mask_path))

    return pairs


def visualize_dataset(dataset_name, number=3):
    pairs = get_pairs(dataset_name)

    if not pairs:
        print(f"No matched pairs found for {dataset_name}")
        return

    samples = random.sample(pairs, min(number, len(pairs)))

    fig, axes = plt.subplots(
        len(samples), 3,
        figsize=(12, 4 * len(samples))
    )

    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (image_path, mask_path) in enumerate(samples):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"Could not load: {image_path.name}")
            continue

        binary_mask = mask > 0

        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        overlay = image_rgb.copy()
        overlay[binary_mask] = [0, 255, 0]

        result = cv2.addWeighted(
            image_rgb, 0.7, overlay, 0.3, 0
        )

        axes[row, 0].imshow(image, cmap="gray")
        axes[row, 0].set_title("Original X-ray")

        axes[row, 1].imshow(binary_mask, cmap="gray")
        axes[row, 1].set_title("Ground-truth mask")

        axes[row, 2].imshow(result)
        axes[row, 2].set_title("Segmentation overlay")

        for col in range(3):
            axes[row, col].axis("off")

        print(
            f"{dataset_name}: {image_path.name} | "
            f"Image: {image.shape} | Mask: {mask.shape}"
        )

    fig.suptitle(
        f"{dataset_name.capitalize()} Dataset - Visual Inspection",
        fontsize=15
    )

    plt.tight_layout()

    output_path = OUTPUT / f"{dataset_name}_visual_check.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    print(f"Saved visualization: {output_path}")

    plt.show()


if __name__ == "__main__":
    visualize_dataset("montgomery")
    visualize_dataset("shenzhen")
