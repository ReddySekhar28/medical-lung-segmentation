
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT / "data/raw/jsrt_kaggle_png/images/images"
)

PFS_DIR = (
    ROOT / "data/raw/jsrt/points_download/points"
)

OUTPUT_DIR = (
    ROOT / "results/jsrt_kaggle_pfs_samples_v1"
)

SAMPLE_IDS = [
    "JPCLN062",
    "JPCLN124",
    "JPCNN032",
    "JPCNN093",
]

SCALE = 2.0

COLORS = {
    "right lung": (0, 255, 255),
    "left lung": (255, 100, 0),
}


def parse_pfs_lung_contours(path):

    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    annotations = []
    current_block = []
    inside_block = False

    for line in lines:

        if re.match(r"^\{\s*$", line):
            inside_block = True
            current_block = [line]
            continue

        if inside_block:

            if re.match(r"^\},?\s*$", line):
                current_block.append(line)
                annotations.append(current_block)
                current_block = []
                inside_block = False
            else:
                current_block.append(line)

    contours = {}

    for block in annotations:

        block_text = "\n".join(block)

        label_match = re.search(
            r"\[Label=([^\]]+)\]",
            block_text
        )

        mode_match = re.search(
            r"\[LineMode=([^\]]+)\]",
            block_text
        )

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip().lower()
        mode = mode_match.group(1).strip()

        if mode != "ClosedContour":
            continue

        if label not in COLORS:
            continue

        matches = re.findall(
            r"\{\s*([-+]?\d+(?:\.\d+)?)\s*,"
            r"\s*([-+]?\d+(?:\.\d+)?)\s*\}",
            block_text
        )

        points = np.array(
            [[float(x), float(y)] for x, y in matches],
            dtype=np.float32
        )

        if len(points) < 3:
            raise ValueError(f"Invalid contour: {label}")

        contours[label] = points

    for label in COLORS:
        if label not in contours:
            raise ValueError(f"Missing contour: {label}")

    return contours


def main():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    for patient_id in SAMPLE_IDS:

        image_path = IMAGE_DIR / f"{patient_id}.png"
        pfs_path = PFS_DIR / f"{patient_id}.pfs"

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not pfs_path.exists():
            raise FileNotFoundError(pfs_path)

        gray = np.array(
            Image.open(image_path).convert("L")
        )

        height, width = gray.shape

        if (width, height) != (2048, 2048):
            raise ValueError(
                f"{patient_id}: unexpected dimensions "
                f"{width}x{height}"
            )

        overlay = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR
        )

        contours = parse_pfs_lung_contours(pfs_path)

        print(f"\n{patient_id}: {width}x{height}")

        for label, points in contours.items():

            scaled = np.rint(
                points * SCALE
            ).astype(np.int32)

            if (
                np.any(scaled[:, 0] < 0)
                or np.any(scaled[:, 0] >= width)
                or np.any(scaled[:, 1] < 0)
                or np.any(scaled[:, 1] >= height)
            ):
                raise ValueError(
                    f"{patient_id}: {label} outside image"
                )

            cv2.polylines(
                overlay,
                [scaled.reshape((-1, 1, 2))],
                True,
                COLORS[label],
                3,
                cv2.LINE_AA
            )

            print(
                f"  {label}: {len(points)} points"
            )

        output_path = (
            OUTPUT_DIR /
            f"{patient_id}_pfs_x2_overlay.png"
        )

        if not cv2.imwrite(str(output_path), overlay):
            raise RuntimeError(
                f"Could not save {output_path}"
            )

        print(f"  Saved: {output_path}")

    print("\nAll four sample overlays generated.")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
