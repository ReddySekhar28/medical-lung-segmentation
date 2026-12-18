
import cv2
import numpy as np

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from generate_jsrt_pfs_masks import extract_lung_contours, generate_mask
PFS_DIR = Path("data/raw/jsrt/points_download/points")
IMAGE_DIR = Path("data/raw/jsrt/images")
GENERATED_DIR = Path("data/processed/jsrt_pfs_masks")
OUTPUT_DIR = Path("results/jsrt_pfs_diagnostics")

CASES = ["JPCNN045"]

SIZE = 1024
OUTPUT_SIZE = 256

COLORS = {
    "right lung": (255, 100, 0),
    "left lung": (0, 0, 255)
}


def make_overlay(image, mask):
    overlay = image.copy()
    green = np.zeros_like(image)
    green[:, :] = (0, 220, 0)

    foreground = mask > 0
    overlay[foreground] = cv2.addWeighted(
        image[foreground], 0.45,
        green[foreground], 0.55, 0
    )

    return overlay


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for patient_id in CASES:
        print(f"\n===== {patient_id} =====")

        pfs_path = PFS_DIR / f"{patient_id}.pfs"
        image_path = IMAGE_DIR / f"{patient_id}.jpg"
        generated_path = GENERATED_DIR / f"{patient_id}.png"

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            print("ERROR: Image not found")
            continue

        contours = extract_lung_contours(pfs_path)

        # 1. Plot original PFS coordinates on the 256x256 image.
        pfs_overlay = image.copy()

        for label in ("right lung", "left lung"):
            if len(contours[label]) != 1:
                raise ValueError(
                    f"{patient_id}: {label} contour count "
                    f"is {len(contours[label])}"
                )

            points = contours[label][0]

            # Convert 1024-coordinate points to 256-coordinate display.
            points_256 = np.rint(points / 4.0).astype(np.int32)
            points_256 = np.clip(points_256, 0, 255)

            color = COLORS[label]

            cv2.polylines(
                pfs_overlay,
                [points_256],
                True,
                color,
                1,
                cv2.LINE_AA
            )

            for point in points_256:
                cv2.circle(
                    pfs_overlay,
                    tuple(point),
                    1,
                    color,
                    -1
                )

            # Coordinate diagnostics.
            differences = np.diff(
                np.vstack([points, points[0]]),
                axis=0
            )
            lengths = np.linalg.norm(differences, axis=1)

            unique_points = np.unique(points, axis=0)

            print(f"\n{label}")
            print("Vertices:", len(points))
            print("Unique vertices:", len(unique_points))
            print("Duplicate vertices:", len(points) - len(unique_points))
            print("X range:", points[:, 0].min(), "-", points[:, 0].max())
            print("Y range:", points[:, 1].min(), "-", points[:, 1].max())
            print("Shortest segment:", lengths.min())
            print("Longest segment:", lengths.max())

        # 2. Generate the original 1024x1024 mask.
        mask_1024 = generate_mask(pfs_path)

        # 3. Resize using the exact original method.
        mask_256 = cv2.resize(
            mask_1024,
            (OUTPUT_SIZE, OUTPUT_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        mask_256 = (mask_256 > 0).astype(np.uint8) * 255

        # 4. Compare with the already generated mask.
        existing_mask = cv2.imread(
            str(generated_path),
            cv2.IMREAD_GRAYSCALE
        )

        if existing_mask is not None:
            identical = np.array_equal(mask_256, existing_mask)
            differences = np.count_nonzero(mask_256 != existing_mask)
            print("\nMatches existing generated mask:", identical)
            print("Different pixels:", differences)

        # 5. Save diagnostic images. No original files are modified.
        cv2.imwrite(
            str(OUTPUT_DIR / f"{patient_id}_pfs_contours.png"),
            pfs_overlay
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{patient_id}_mask_1024.png"),
            mask_1024 * 255
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{patient_id}_mask_256.png"),
            mask_256
        )

        overlay = make_overlay(image, mask_256)

        cv2.imwrite(
            str(OUTPUT_DIR / f"{patient_id}_mask_overlay.png"),
            overlay
        )

        # 6. Create an enlarged comparison image.
        image_large = cv2.resize(
            image, (512, 512),
            interpolation=cv2.INTER_CUBIC
        )

        pfs_large = cv2.resize(
            pfs_overlay, (512, 512),
            interpolation=cv2.INTER_NEAREST
        )

        mask_large = cv2.resize(
            mask_256, (512, 512),
            interpolation=cv2.INTER_NEAREST
        )

        overlay_large = cv2.resize(
            overlay, (512, 512),
            interpolation=cv2.INTER_NEAREST
        )

        top = np.hstack([image_large, pfs_large])
        bottom = np.hstack([
            cv2.cvtColor(mask_large, cv2.COLOR_GRAY2BGR),
            overlay_large
        ])

        comparison = np.vstack([top, bottom])

        cv2.putText(
            comparison, "Original image",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.putText(
            comparison, "PFS contours",
            (522, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.putText(
            comparison, "256x256 binary mask",
            (10, 537), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 0, 255), 2
        )

        cv2.putText(
            comparison, "Mask overlay",
            (522, 537), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.imwrite(
            str(OUTPUT_DIR / f"{patient_id}_comparison.png"),
            comparison
        )

        print("Foreground at 1024:", np.count_nonzero(mask_1024))
        print("Foreground at 256:", np.count_nonzero(mask_256))
        print("Saved diagnostics for", patient_id)

    print("\n===== DIAGNOSTICS COMPLETE =====")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
