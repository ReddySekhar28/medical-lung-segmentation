
import cv2
import numpy as np

from pathlib import Path

IMAGE_DIR = Path("data/raw/jsrt/images")
MASK_DIR = Path("data/processed/jsrt_pfs_masks")

OUTPUT_DIR = Path("results/jsrt_pfs_validation/extra_overlays")

CASES = [
    "JPCLN137",
    "JPCNN092",
    "JPCLN107",
    "JPCLN018",
    "JPCLN089",
    "JPCNN045",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("===== EXTRA JSRT VISUAL REVIEW =====")

    for patient_id in CASES:
        image_path = IMAGE_DIR / f"{patient_id}.jpg"
        mask_path = MASK_DIR / f"{patient_id}.png"

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"FAIL: {patient_id} - image or mask missing")
            continue

        if image.shape != (256, 256) or mask.shape != (256, 256):
            print(f"FAIL: {patient_id} - unexpected dimensions")
            continue

        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        green = np.zeros_like(overlay)
        green[:, :, 1] = 255

        foreground = mask > 0

        overlay[foreground] = cv2.addWeighted(
            overlay[foreground], 0.5,
            green[foreground], 0.5, 0
        )

        output_path = OUTPUT_DIR / f"{patient_id}_overlay.png"

        if not cv2.imwrite(str(output_path), overlay):
            print(f"FAIL: {patient_id} - could not save")
            continue

        print(
            f"PASS: {patient_id} | "
            f"Foreground pixels: {np.count_nonzero(mask)} | "
            f"Ratio: {np.mean(foreground):.4f}"
        )

    print("\nSaved overlays to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
