
import re
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMAGE_DIR = Path("data/raw/jsrt/images")
PFS_DIR = Path("data/raw/jsrt/points_download/points")
OUTPUT_DIR = Path("results/jsrt_pfs_masks_v2")
MASK_DIR = OUTPUT_DIR / "masks"

SOURCE_MANIFEST = Path("data/splits/jsrt_external.csv")
NEW_MANIFEST = OUTPUT_DIR / "jsrt_external_pfs.csv"

SIZE = 1024
LABELS = ("right lung", "left lung")

MASK_DIR.mkdir(parents=True, exist_ok=True)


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
        raise ValueError("Both lung contours are required")

    return contours


with SOURCE_MANIFEST.open(
    "r", newline="", encoding="utf-8-sig"
) as f:
    source_rows = list(csv.DictReader(f))

if not source_rows:
    raise RuntimeError("Source manifest is empty")

new_rows = []
errors = []

for row in source_rows:
    patient_id = row["patient_id"]
    image_path = Path(row["image_path"])
    pfs_path = PFS_DIR / f"{patient_id}.pfs"
    output_path = MASK_DIR / f"{patient_id}.tif"

    try:
        if not image_path.exists():
            raise FileNotFoundError(f"Image missing: {image_path}")

        if not pfs_path.exists():
            raise FileNotFoundError(f"PFS missing: {pfs_path}")

        contours = extract_contours(pfs_path)

        mask = Image.new("L", (SIZE, SIZE), 0)
        draw = ImageDraw.Draw(mask)

        for label in LABELS:
            points = contours[label]

            if len(points) < 3:
                raise ValueError(f"{label}: insufficient points")

            if any(
                not (0 <= x <= SIZE and 0 <= y <= SIZE)
                for x, y in points
            ):
                raise ValueError(f"{label}: coordinate outside 0-1024")

            # PIL clips boundary coordinates to the image canvas.
            draw.polygon(points, fill=255)

        array = np.asarray(mask)

        if not np.any(array == 255):
            raise ValueError("Generated mask is empty")

        mask.save(output_path, format="TIFF")

        new_rows.append({
            "patient_id": patient_id,
            "image_path": row["image_path"],
            "mask_path": str(output_path).replace("/", "\\"),
            "source": "JSRT_PFS",
        })

    except Exception as exc:
        errors.append((patient_id, str(exc)))

if errors:
    print("Generation errors:")
    for patient_id, error in errors:
        print(patient_id, "-", error)

    raise RuntimeError(
        f"Stopped: {len(errors)} cases failed. "
        "Inspect errors before using generated masks."
    )

with NEW_MANIFEST.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "patient_id",
            "image_path",
            "mask_path",
            "source",
        ],
    )
    writer.writeheader()
    writer.writerows(new_rows)

print("Cases in source manifest:", len(source_rows))
print("Masks generated:", len(new_rows))
print("Errors:", len(errors))
print("Mask directory:", MASK_DIR)
print("New manifest:", NEW_MANIFEST)
print("Original masks and manifest were not modified.")
