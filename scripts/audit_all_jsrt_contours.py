
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data/raw/jsrt/images"
OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/full_contour_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

print("Total JSRT images:", len(image_paths))

if len(image_paths) != 247:
    raise RuntimeError(
        f"Expected 247 JPEG images, found {len(image_paths)}"
    )

# Eight sheets, up to 32 cases per sheet.
CASES_PER_SHEET = 32
COLUMNS = 4
ROWS = 8

for sheet_number, start in enumerate(
    range(0, len(image_paths), CASES_PER_SHEET), start=1
):
    paths = image_paths[start:start + CASES_PER_SHEET]

    fig, axes = plt.subplots(
        ROWS, COLUMNS,
        figsize=(16, 24)
    )

    axes = axes.flatten()

    for ax, path in zip(axes, paths):

        image = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        image = cv2.resize(
            image,
            (128, 128),
            interpolation=cv2.INTER_AREA
        )

        gx = cv2.Sobel(
            image.astype(np.float32),
            cv2.CV_32F, 1, 0, ksize=3
        )

        gy = cv2.Sobel(
            image.astype(np.float32),
            cv2.CV_32F, 0, 1, ksize=3
        )

        gradient = np.sqrt(gx**2 + gy**2)

        threshold = np.percentile(gradient, 99)
        edge_mask = gradient >= threshold

        # Display original image with orange edge candidates.
        ax.imshow(image, cmap="gray")

        overlay = np.zeros((128, 128, 4))
        overlay[edge_mask] = [1, 0.3, 0, 0.9]

        ax.imshow(overlay)
        ax.set_title(path.stem, fontsize=8)
        ax.axis("off")

    for ax in axes[len(paths):]:
        ax.axis("off")

    fig.suptitle(
        f"JSRT contour audit — sheet {sheet_number}",
        fontsize=15
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"jsrt_contour_audit_sheet_{sheet_number:02d}.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

print("\nAll JSRT contact sheets generated.")
