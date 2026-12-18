
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

MANIFEST = ROOT / "data/splits/jsrt_external_pfs.csv"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_sensitivity_pilot_v1/"
    "visualizations"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

RANDOM_SEED = 42


def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def create_variants(image, mask, seed):

    image_float = image.astype(np.float32)

    gx = cv2.Sobel(
        image_float, cv2.CV_32F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        image_float, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = np.sqrt(gx**2 + gy**2)

    kernel = np.ones((3, 3), np.uint8)

    dilated = cv2.dilate(mask, kernel, iterations=3)
    eroded = cv2.erode(mask, kernel, iterations=3)

    boundary_band = dilated != eroded

    threshold = np.percentile(gradient, 99)

    targeted_mask = (
        (gradient >= threshold) & boundary_band
    ).astype(np.uint8)

    count = int(targeted_mask.sum())

    coordinates = np.argwhere(boundary_band)

    rng = np.random.default_rng(seed)

    chosen = rng.choice(
        len(coordinates),
        size=count,
        replace=False,
    )

    random_mask = np.zeros_like(mask, dtype=np.uint8)

    if count:
        selected = coordinates[chosen]
        random_mask[selected[:, 0], selected[:, 1]] = 1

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

    return (
        gradient,
        boundary_band,
        targeted_mask,
        random_mask,
        targeted_image,
        random_image,
        threshold,
    )


# Load selected rows in exactly the pilot order.
manifest = pd.read_csv(MANIFEST)

manifest["filename"] = manifest["image_path"].apply(
    lambda x: Path(str(x)).name
)

selected = (
    manifest.set_index("filename")
    .loc[SELECTED_IMAGES]
    .reset_index()
)

# Create one comparison figure per image.
for index, row in selected.iterrows():

    filename = row["filename"]

    image_path = resolve_path(row["image_path"])
    mask_path = resolve_path(row["mask_path"])

    image = cv2.imread(
        str(image_path), cv2.IMREAD_GRAYSCALE
    )

    mask = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise RuntimeError(f"Cannot read {filename}")

    mask = (mask > 127).astype(np.uint8)

    (
        gradient,
        boundary_band,
        targeted_mask,
        random_mask,
        targeted_image,
        random_image,
        threshold,
    ) = create_variants(
        image,
        mask,
        RANDOM_SEED + index,
    )

    # Absolute pixel difference.
    targeted_difference = cv2.absdiff(
        image, targeted_image
    )

    random_difference = cv2.absdiff(
        image, random_image
    )

    fig, axes = plt.subplots(
        2, 4, figsize=(18, 9)
    )

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original X-ray")

    axes[0, 1].imshow(image, cmap="gray")
    axes[0, 1].contour(
        mask,
        levels=[0.5],
        colors="red",
        linewidths=0.8,
    )
    axes[0, 1].set_title("Ground-truth boundary")

    axes[0, 2].imshow(image, cmap="gray")
    axes[0, 2].imshow(
        targeted_mask,
        cmap="autumn",
        alpha=0.85,
    )
    axes[0, 2].set_title(
        f"Targeted pixels ({targeted_mask.sum()})"
    )

    axes[0, 3].imshow(
        targeted_image, cmap="gray"
    )
    axes[0, 3].set_title("Targeted inpainting")

    axes[1, 0].imshow(
        random_mask, cmap="autumn"
    )
    axes[1, 0].set_title(
        f"Random control pixels ({random_mask.sum()})"
    )

    axes[1, 1].imshow(
        random_image, cmap="gray"
    )
    axes[1, 1].set_title("Random-control inpainting")

    axes[1, 2].imshow(
        targeted_difference, cmap="inferno"
    )
    axes[1, 2].set_title("Targeted absolute difference")

    axes[1, 3].imshow(
        random_difference, cmap="inferno"
    )
    axes[1, 3].set_title("Random absolute difference")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"{filename} | Gradient threshold: {threshold:.2f}",
        fontsize=14,
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / (
        Path(filename).stem + "_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path.name)

print("\nCompleted visual reconstruction.")
print("Total images:", len(selected))
print("Output directory:", OUTPUT_DIR)
print("Original images and masks were not modified.")
