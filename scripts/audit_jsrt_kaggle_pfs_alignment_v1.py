
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT / "data/raw/jsrt_kaggle_png/"
    "images/images/JPCLN001.png"
)

PFS_PATH = (
    ROOT / "data/raw/jsrt/points_download/"
    "points/JPCLN001.pfs"
)

OUTPUT_DIR = (
    ROOT / "results/jsrt_kaggle_pfs_alignment_v1"
)

SCALE = 2.0

RIGHT_COLOR = (0, 255, 255)   # Yellow in BGR
LEFT_COLOR = (255, 100, 0)    # Blue-orange in BGR


# ============================================================
# SAFETY CHECKS
# ============================================================

for path in [IMAGE_PATH, PFS_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists: {OUTPUT_DIR}"
    )

OUTPUT_DIR.mkdir(parents=True)


# ============================================================
# PFS CONTOUR PARSER
# ============================================================

def parse_pfs_lung_contours(path):

    text = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = text.splitlines()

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

        if label not in ["right lung", "left lung"]:
            continue

        coordinate_matches = re.findall(
            r"\{\s*([-+]?\d+(?:\.\d+)?)\s*,"
            r"\s*([-+]?\d+(?:\.\d+)?)\s*\}",
            block_text
        )

        points = np.array(
            [
                [float(x), float(y)]
                for x, y in coordinate_matches
            ],
            dtype=np.float32
        )

        if len(points) < 3:
            raise ValueError(f"Invalid contour: {label}")

        if not np.all(np.isfinite(points)):
            raise ValueError(f"Non-finite coordinates: {label}")

        contours[label] = points

    for label in ["right lung", "left lung"]:
        if label not in contours:
            raise ValueError(f"Missing PFS contour: {label}")

    return contours


# ============================================================
# LOAD IMAGE
# ============================================================

# Convert the palette PNG using PIL's palette-to-grayscale mapping.
image = Image.open(IMAGE_PATH).convert("L")
gray = np.array(image)

height, width = gray.shape

if (width, height) != (2048, 2048):
    raise ValueError(
        f"Unexpected image dimensions: {width}x{height}"
    )

overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ============================================================
# LOAD AND DRAW PFS CONTOURS
# ============================================================

contours = parse_pfs_lung_contours(PFS_PATH)

colors = {
    "right lung": RIGHT_COLOR,
    "left lung": LEFT_COLOR,
}

for label, points in contours.items():

    scaled = np.rint(points * SCALE).astype(np.int32)

    # Check transformed coordinates remain within the image.
    if (
        np.any(scaled[:, 0] < 0)
        or np.any(scaled[:, 0] >= width)
        or np.any(scaled[:, 1] < 0)
        or np.any(scaled[:, 1] >= height)
    ):
        raise ValueError(
            f"{label} contour falls outside the image."
        )

    polygon = scaled.reshape((-1, 1, 2))

    cv2.polylines(
        overlay,
        [polygon],
        isClosed=True,
        color=colors[label],
        thickness=3,
        lineType=cv2.LINE_AA
    )

    print(f"\n{label}")
    print(f"  Points: {len(points)}")
    print(
        f"  Original X range: "
        f"{points[:, 0].min():.2f} to {points[:, 0].max():.2f}"
    )
    print(
        f"  Original Y range: "
        f"{points[:, 1].min():.2f} to {points[:, 1].max():.2f}"
    )
    print(
        f"  Scaled X range: "
        f"{scaled[:, 0].min()} to {scaled[:, 0].max()}"
    )
    print(
        f"  Scaled Y range: "
        f"{scaled[:, 1].min()} to {scaled[:, 1].max()}"
    )


# ============================================================
# SAVE DIAGNOSTIC OVERLAY
# ============================================================

output_path = OUTPUT_DIR / "JPCLN001_pfs_x2_overlay.png"

if not cv2.imwrite(str(output_path), overlay):
    raise RuntimeError("Failed to save diagnostic overlay.")

print("\nAlignment diagnostic completed.")
print(f"Image dimensions: {width} x {height}")
print(f"Tested PFS coordinate scale: {SCALE}")
print(f"Overlay saved to: {output_path}")
