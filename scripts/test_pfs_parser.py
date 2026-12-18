
import re
from pathlib import Path

import cv2
import numpy as np


PFS_PATH = Path(
    "data/raw/jsrt/points_download/points/JPCLN001.pfs"
)

IMAGE_PATH = Path(
    "data/raw/jsrt/images/JPCLN001.jpg"
)

# Match each annotation block independently.
text = PFS_PATH.read_text(encoding="utf-8")

blocks = re.findall(
    r"\{(.*?)\}",
    text,
    flags=re.DOTALL
)

contours = {
    "right lung": [],
    "left lung": [],
}

current_label = None
current_mode = None

# Parse annotation sections using their Label and LineMode metadata.
sections = re.split(r"(?m)^\s*\},\s*$", text)

for section in sections:
    label_match = re.search(r"\[Label=([^\]]+)\]", section)
    mode_match = re.search(r"\[LineMode=([^\]]+)\]", section)

    if not label_match or not mode_match:
        continue

    label = label_match.group(1).strip()
    mode = mode_match.group(1).strip()

    if label not in contours:
        continue

    if mode != "ClosedContour":
        continue

    points = re.findall(
        r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
        section
    )

    if len(points) < 3:
        print(f"WARNING: insufficient points for {label}")
        continue

    contour = np.array(
        [[float(x), float(y)] for x, y in points],
        dtype=np.float32
    )

    contours[label].append(contour)

# Confirm that exactly one valid contour was found for each lung.
for label, found in contours.items():
    print(f"{label}: {len(found)} contour(s)")

    for i, contour in enumerate(found):
        print(
            f"  Contour {i + 1}: "
            f"{len(contour)} points, "
            f"x={contour[:, 0].min():.1f}–{contour[:, 0].max():.1f}, "
            f"y={contour[:, 1].min():.1f}–{contour[:, 1].max():.1f}"
        )

if len(contours["right lung"]) != 1:
    raise ValueError("Expected exactly one right lung contour.")

if len(contours["left lung"]) != 1:
    raise ValueError("Expected exactly one left lung contour.")

# Create a 1024x1024 binary mask.
mask = np.zeros((1024, 1024), dtype=np.uint8)

for label in ("right lung", "left lung"):
    contour = np.rint(contours[label][0]).astype(np.int32)
    cv2.fillPoly(mask, [contour], 1)

# Check that both halves contain foreground pixels.
left_half = int(np.count_nonzero(mask[:, :512]))
right_half = int(np.count_nonzero(mask[:, 512:]))

print("\nCombined mask:")
print("Shape:", mask.shape)
print("Unique values:", np.unique(mask))
print("Total foreground:", int(mask.sum()))
print("Viewer-left foreground:", left_half)
print("Viewer-right foreground:", right_half)

# Save a temporary preview only; do not alter original data.
image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

mask_256 = cv2.resize(
    mask,
    (256, 256),
    interpolation=cv2.INTER_NEAREST
)

overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
overlay[mask_256 > 0] = (
    0.5 * overlay[mask_256 > 0]
    + 0.5 * np.array([0, 255, 0])
).astype(np.uint8)

output = Path("results/jsrt_pfs_test")
output.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output / "JPCLN001_bilateral_mask.png"), mask_256 * 255)
cv2.imwrite(str(output / "JPCLN001_overlay.png"), overlay)

print("\nSaved test previews in:", output)
