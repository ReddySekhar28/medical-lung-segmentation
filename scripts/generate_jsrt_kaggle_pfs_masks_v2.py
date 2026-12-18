
import re
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# JSRT KAGGLE PNG + PFS MASK GENERATION V1
# ============================================================

IMAGE_DIR = Path("data/raw/jsrt_kaggle_png/images/images")
PFS_DIR = Path("data/raw/jsrt/points_download/points")

OUTPUT_DIR = Path("results/jsrt_kaggle_pfs_masks_v1")
MASK_DIR = OUTPUT_DIR / "masks"

MANIFEST_PATH = OUTPUT_DIR / "jsrt_kaggle_external_pfs.csv"
AUDIT_PATH = OUTPUT_DIR / "jsrt_kaggle_pfs_audit.csv"

SIZE = 2048
COORDINATE_SCALE = 2.0

LABELS = ("right lung", "left lung")

# Create only a new output directory.
MASK_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PFS CONTOUR PARSER
# ============================================================

def extract_contours(pfs_path):

    content = pfs_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    blocks = re.finditer(
        r"\{\s*\[Label=([^\]]+)\](.*?)\n\}",
        content,
        re.S,
    )

    contours = {}

    for match in blocks:

        label = match.group(1).strip()

        if label not in LABELS:
            continue

        points = [
            (float(x), float(y))
            for x, y in re.findall(
                r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
                match.group(2),
            )
        ]

        contours[label] = points

    if set(contours) != set(LABELS):
        raise ValueError(
            "Both right and left lung contours are required"
        )

    return contours


# ============================================================
# DISCOVER MATCHED IMAGE / PFS PAIRS
# ============================================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Kaggle image directory not found: {IMAGE_DIR}"
    )

if not PFS_DIR.exists():
    raise FileNotFoundError(
        f"PFS annotation directory not found: {PFS_DIR}"
    )

image_files = {
    path.stem: path
    for path in IMAGE_DIR.glob("*.png")
}

pfs_files = {
    path.stem: path
    for path in PFS_DIR.glob("*.pfs")
}

common_ids = sorted(set(image_files) & set(pfs_files))

missing_pfs = sorted(set(image_files) - set(pfs_files))
missing_images = sorted(set(pfs_files) - set(image_files))

if not common_ids:
    raise RuntimeError("No matching PNG/PFS pairs found")

print("PNG images found:", len(image_files))
print("PFS annotations found:", len(pfs_files))
print("Matched pairs:", len(common_ids))
print("Images without PFS:", len(missing_pfs))
print("PFS without images:", len(missing_images))


# ============================================================
# GENERATE MASKS AND AUDIT EACH CASE
# ============================================================

manifest_rows = []
audit_rows = []
errors = []

for index, patient_id in enumerate(common_ids, start=1):

    image_path = image_files[patient_id]
    pfs_path = pfs_files[patient_id]

    output_path = MASK_DIR / f"{patient_id}.tif"

    try:

        # ----------------------------------------------------
        # Validate source image
        # ----------------------------------------------------

        with Image.open(image_path) as image:

            if image.size != (SIZE, SIZE):
                raise ValueError(
                    f"Unexpected image dimensions: {image.size}"
                )

            image_array = np.asarray(
                image.convert("L")
            )

        if image_array.shape != (SIZE, SIZE):
            raise ValueError("Invalid grayscale image dimensions")

        # ----------------------------------------------------
        # Extract original PFS coordinates
        # ----------------------------------------------------

        contours = extract_contours(pfs_path)

        mask = Image.new(
            "L",
            (SIZE, SIZE),
            0,
        )

        draw = ImageDraw.Draw(mask)

        contour_statistics = {}

        # ----------------------------------------------------
        # Scale and draw bilateral contours
        # ----------------------------------------------------

                # ----------------------------------------------------
        # Scale and draw bilateral contours
        # ----------------------------------------------------

        for label in LABELS:

            original_points = contours[label]

            if len(original_points) < 3:
                raise ValueError(
                    f"{label}: fewer than 3 contour points"
                )

            # Validate original PFS coordinate boundaries.
            if any(
                not (
                    0 <= x <= 1024
                    and 0 <= y <= 1024
                )
                for x, y in original_points
            ):
                raise ValueError(
                    f"{label}: original coordinate outside 0-1024"
                )

            # Scale 1024x1024 PFS coordinates to 2048x2048.
            # Coordinate 1024 maps to the final pixel (2047).
            scaled_points = [
                (
                    min(x * COORDINATE_SCALE, SIZE - 1),
                    min(y * COORDINATE_SCALE, SIZE - 1),
                )
                for x, y in original_points
            ]

            draw.polygon(
                scaled_points,
                fill=255,
            )

            xs = [point[0] for point in scaled_points]
            ys = [point[1] for point in scaled_points]

            contour_statistics[label] = {
                "point_count": len(scaled_points),
                "x_min": min(xs),
                "x_max": max(xs),
                "y_min": min(ys),
                "y_max": max(ys),
            }

        # ----------------------------------------------------
        # Validate generated mask
        # ----------------------------------------------------

        # ----------------------------------------------------
        # Validate generated mask
        # ----------------------------------------------------

        mask_array = np.asarray(mask)

        foreground_pixels = int(
            np.count_nonzero(mask_array == 255)
        )

        if foreground_pixels == 0:
            raise ValueError("Generated mask is empty")

        if not np.all(
            np.isin(np.unique(mask_array), [0, 255])
        ):
            raise ValueError("Mask contains unexpected pixel values")

        right_stats = contour_statistics["right lung"]
        left_stats = contour_statistics["left lung"]

        right_foreground = int(
            np.count_nonzero(
                np.asarray(
                    Image.new("L", (SIZE, SIZE), 0)
                )
            )
        )

        # ----------------------------------------------------
        # Save new mask
        # ----------------------------------------------------

        mask.save(
            output_path,
            format="TIFF",
        )

        manifest_rows.append({
            "patient_id": patient_id,
            "image_path": str(image_path).replace("/", "\\"),
            "mask_path": str(output_path).replace("/", "\\"),
            "source": "JSRT_Kaggle_PNG_PFS",
            "image_width": SIZE,
            "image_height": SIZE,
            "mask_width": SIZE,
            "mask_height": SIZE,
            "coordinate_scale": COORDINATE_SCALE,
        })

        audit_rows.append({
            "patient_id": patient_id,
            "status": "PASS",
            "right_points": right_stats["point_count"],
            "left_points": left_stats["point_count"],
            "right_x_min": round(right_stats["x_min"], 2),
            "right_x_max": round(right_stats["x_max"], 2),
            "right_y_min": round(right_stats["y_min"], 2),
            "right_y_max": round(right_stats["y_max"], 2),
            "left_x_min": round(left_stats["x_min"], 2),
            "left_x_max": round(left_stats["x_max"], 2),
            "left_y_min": round(left_stats["y_min"], 2),
            "left_y_max": round(left_stats["y_max"], 2),
            "foreground_pixels": foreground_pixels,
            "foreground_percentage": round(
                foreground_pixels / (SIZE * SIZE) * 100,
                4,
            ),
            "error": "",
        })

        print(
            f"[{index}/{len(common_ids)}] "
            f"{patient_id}: PASS | "
            f"foreground={foreground_pixels}"
        )

    except Exception as exc:

        errors.append((patient_id, str(exc)))

        audit_rows.append({
            "patient_id": patient_id,
            "status": "FAIL",
            "error": str(exc),
        })

        print(
            f"[{index}/{len(common_ids)}] "
            f"{patient_id}: FAIL | {exc}"
        )


# ============================================================
# WRITE NEW MANIFEST AND AUDIT REPORT
# ============================================================

manifest_fields = [
    "patient_id",
    "image_path",
    "mask_path",
    "source",
    "image_width",
    "image_height",
    "mask_width",
    "mask_height",
    "coordinate_scale",
]

audit_fields = [
    "patient_id",
    "status",
    "right_points",
    "left_points",
    "right_x_min",
    "right_x_max",
    "right_y_min",
    "right_y_max",
    "left_x_min",
    "left_x_max",
    "left_y_min",
    "left_y_max",
    "foreground_pixels",
    "foreground_percentage",
    "error",
]

with MANIFEST_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=manifest_fields,
    )

    writer.writeheader()
    writer.writerows(manifest_rows)


with AUDIT_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=audit_fields,
        extrasaction="ignore",
    )

    writer.writeheader()
    writer.writerows(audit_rows)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("JSRT KAGGLE PFS MASK GENERATION SUMMARY")
print("=" * 55)

print("PNG images:", len(image_files))
print("PFS annotations:", len(pfs_files))
print("Matched pairs:", len(common_ids))
print("Masks generated:", len(manifest_rows))
print("Failed cases:", len(errors))
print("Missing PFS:", len(missing_pfs))
print("Missing images:", len(missing_images))

print("\nOutput directory:", OUTPUT_DIR)
print("Mask directory:", MASK_DIR)
print("Manifest:", MANIFEST_PATH)
print("Audit report:", AUDIT_PATH)

print("\nExisting v1/v2 masks and manifests were not modified.")
print("Original images, PFS annotations, and checkpoints were not modified.")

if errors:
    print("\nGeneration completed with failures.")
    print("Inspect the audit CSV before using these masks.")
else:
    print("\nAll matched cases passed generation checks.")
