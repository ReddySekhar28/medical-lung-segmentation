
import csv
import cv2
import numpy as np

from pathlib import Path

IMAGE_DIR = Path("data/raw/jsrt/images")
MASK_DIR = Path("data/processed/jsrt_pfs_masks")

OUTPUT_DIR = Path("results/jsrt_pfs_validation")
OVERLAY_DIR = OUTPUT_DIR / "overlays"
REPORT = OUTPUT_DIR / "mask_validation.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)


def main():
    images = {p.stem: p for p in IMAGE_DIR.glob("*.jpg")}
    masks = {p.stem: p for p in MASK_DIR.glob("*.png")}

    rows = []
    valid_cases = []

    for patient_id in sorted(images.keys()):
        errors = []

        image = cv2.imread(str(images[patient_id]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(masks[patient_id]), cv2.IMREAD_GRAYSCALE) \
            if patient_id in masks else None

        if image is None:
            errors.append("Image unreadable")

        if mask is None:
            errors.append("Mask missing or unreadable")

        if image is not None and image.shape != (256, 256):
            errors.append(f"Unexpected image shape: {image.shape}")

        if mask is not None:
            if mask.shape != (256, 256):
                errors.append(f"Unexpected mask shape: {mask.shape}")

            unique_values = np.unique(mask)

            if not set(unique_values.tolist()).issubset({0, 255}):
                errors.append(f"Unexpected pixel values: {unique_values}")

            foreground = int(np.count_nonzero(mask))
            ratio = foreground / mask.size

            if foreground == 0:
                errors.append("Empty mask")

            component_count, _ = cv2.connectedComponents(
                (mask > 0).astype(np.uint8)
            )
            components = component_count - 1

        else:
            foreground = 0
            ratio = 0.0
            components = 0
            unique_values = []

        status = "PASS" if not errors else "FAIL"

        rows.append({
            "patient_id": patient_id,
            "status": status,
            "foreground_pixels": foreground,
            "foreground_ratio": round(ratio, 5),
            "connected_components": components,
            "pixel_values": str(unique_values),
            "errors": "; ".join(errors)
        })

        if status == "PASS":
            valid_cases.append(patient_id)

    # Report extra masks without matching images.
    extra_masks = sorted(set(masks) - set(images))

    for patient_id in extra_masks:
        rows.append({
            "patient_id": patient_id,
            "status": "FAIL",
            "foreground_pixels": 0,
            "foreground_ratio": 0,
            "connected_components": 0,
            "pixel_values": "",
            "errors": "Mask has no matching image"
        })

    with REPORT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Select 12 evenly distributed cases for visual inspection.
    if valid_cases:
        indices = np.linspace(
            0, len(valid_cases) - 1,
            min(12, len(valid_cases)),
            dtype=int
        )

        selected = [valid_cases[i] for i in indices]

        for patient_id in selected:
            image = cv2.imread(
                str(images[patient_id]), cv2.IMREAD_GRAYSCALE
            )
            mask = cv2.imread(
                str(masks[patient_id]), cv2.IMREAD_GRAYSCALE
            )

            overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            green = np.zeros_like(overlay)
            green[:, :, 1] = 255

            foreground = mask > 0

            overlay[foreground] = cv2.addWeighted(
                overlay[foreground], 0.5,
                green[foreground], 0.5, 0
            )

            cv2.imwrite(
                str(OVERLAY_DIR / f"{patient_id}_overlay.png"),
                overlay
            )

        print("\nOverlay cases:", selected)

    passed = sum(r["status"] == "PASS" for r in rows)
    failed = len(rows) - passed

    print("\n===== JSRT MASK VALIDATION =====")
    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Overlay directory:", OVERLAY_DIR)
    print("Validation report:", REPORT)


if __name__ == "__main__":
    main()
