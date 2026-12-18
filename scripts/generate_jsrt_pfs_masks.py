
import re
import csv
import cv2
import numpy as np

from pathlib import Path

PFS_DIR = Path("data/raw/jsrt/points_download/points")
IMAGE_DIR = Path("data/raw/jsrt/images")
OUTPUT_DIR = Path("data/processed/jsrt_pfs_masks")
REPORT = Path("results/jsrt_mask_generation_report.csv")

SIZE = 1024
OUTPUT_SIZE = 256


def extract_lung_contours(file_path):
    content = file_path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^\s*\},?\s*$", content)

    contours = {
        "right lung": [],
        "left lung": []
    }

    for section in sections:
        label_match = re.search(r"\[Label=([^\]]+)\]", section)
        mode_match = re.search(r"\[LineMode=([^\]]+)\]", section)

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip()
        mode = mode_match.group(1).strip()

        if label not in contours or mode != "ClosedContour":
            continue

        points = re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
            section
        )

        contour = np.array(
            [[float(x), float(y)] for x, y in points],
            dtype=np.float32
        )

        contours[label].append(contour)

    return contours


def generate_mask(pfs_path):
    contours = extract_lung_contours(pfs_path)

    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)

    for label in ("right lung", "left lung"):

        if len(contours[label]) != 1:
            raise ValueError(
                f"{label}: expected one contour, found {len(contours[label])}"
            )

        contour = contours[label][0]

        if len(contour) < 3:
            raise ValueError(f"{label}: insufficient points")

        if not np.isfinite(contour).all():
            raise ValueError(f"{label}: non-finite coordinates")

        if np.any(contour < 0) or np.any(contour > SIZE):
            raise ValueError(f"{label}: coordinates outside image boundary")

        # Round coordinates and clip boundary points to valid pixel indices.
        contour = np.rint(contour).astype(np.int32)
        contour = np.clip(contour, 0, SIZE - 1)

        cv2.fillPoly(mask, [contour], 1)

    return mask


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    pfs_files = sorted(PFS_DIR.glob("*.pfs"))
    image_stems = {p.stem for p in IMAGE_DIR.glob("*.jpg")}

    rows = []

    for pfs_path in pfs_files:
        patient_id = pfs_path.stem
        output_path = OUTPUT_DIR / f"{patient_id}.png"

        try:
            if patient_id not in image_stems:
                raise ValueError("Matching image not found")

            # Never overwrite an existing generated mask.
            if output_path.exists():
                raise FileExistsError(
                    f"Output already exists: {output_path}"
                )

            mask_1024 = generate_mask(pfs_path)

            mask_256 = cv2.resize(
                mask_1024,
                (OUTPUT_SIZE, OUTPUT_SIZE),
                interpolation=cv2.INTER_NEAREST
            )

            mask_256 = (mask_256 > 0).astype(np.uint8) * 255

            if not set(np.unique(mask_256)).issubset({0, 255}):
                raise ValueError("Unexpected mask values")

            if np.count_nonzero(mask_256) == 0:
                raise ValueError("Empty mask")

            if not cv2.imwrite(str(output_path), mask_256):
                raise IOError("Could not save mask")

            rows.append({
                "patient_id": patient_id,
                "status": "PASS",
                "foreground_pixels": int(np.count_nonzero(mask_256)),
                "error": ""
            })

        except Exception as exc:
            rows.append({
                "patient_id": patient_id,
                "status": "FAIL",
                "foreground_pixels": 0,
                "error": str(exc)
            })

    with REPORT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "status",
                "foreground_pixels",
                "error"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(r["status"] == "PASS" for r in rows)
    failed = len(rows) - passed

    print("\n===== JSRT BILATERAL MASK GENERATION =====")
    print("PFS files:", len(pfs_files))
    print("Generated successfully:", passed)
    print("Failed:", failed)
    print("Output directory:", OUTPUT_DIR)
    print("Report:", REPORT)

    if failed:
        print("\nFailures:")
        for row in rows:
            if row["status"] == "FAIL":
                print(row["patient_id"], row["error"])


if __name__ == "__main__":
    main()
