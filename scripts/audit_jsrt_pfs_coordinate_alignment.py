
from pathlib import Path
import re
import csv

import cv2
import numpy as np
import pydicom
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DICOM_PATH = (
    ROOT / "data/raw/jsrt_original_dicom/"
    "Nodule154images/JPCLN001.dcm"
)

JPEG_PATH = ROOT / "data/raw/jsrt/images/JPCLN001.jpg"

PFS_PATH = (
    ROOT / "data/raw/jsrt/points_download/"
    "points/JPCLN001.pfs"
)

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "pfs_coordinate_alignment"
)

# Candidate coordinate transformations
DICOM_SCALE = 2.0
JPEG_SCALE = 0.25

# Colors in BGR
RIGHT_COLOR = (0, 255, 255)
LEFT_COLOR = (255, 100, 0)

# ============================================================
# SAFETY CHECKS
# ============================================================

for path in [DICOM_PATH, JPEG_PATH, PFS_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists:\n{OUTPUT_DIR}\n"
        "Rename it or choose a new output directory. "
        "Existing results will not be overwritten."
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
            raise ValueError(
                f"Invalid contour: {label}"
            )

        if not np.all(np.isfinite(points)):
            raise ValueError(
                f"Non-finite coordinates: {label}"
            )

        contours[label] = points

    required = ["right lung", "left lung"]

    for label in required:
        if label not in contours:
            raise ValueError(
                f"Missing PFS contour: {label}"
            )

    return contours


# ============================================================
# LOAD ORIGINAL DICOM
# ============================================================

print("=" * 65)
print("JSRT PFS COORDINATE ALIGNMENT AUDIT")
print("=" * 65)

ds = pydicom.dcmread(str(DICOM_PATH))

dicom = ds.pixel_array.astype(np.float32)

if dicom.shape != (2048, 2048):
    raise ValueError(
        f"Unexpected DICOM shape: {dicom.shape}"
    )

print("\nDICOM:")
print("Shape:", dicom.shape)
print("Minimum:", float(dicom.min()))
print("Maximum:", float(dicom.max()))
print("Pixel spacing:", ds.get("PixelSpacing"))

# Apply the previously inspected linear display window.
window_center = float(ds.get("WindowCenter", 2047))
window_width = float(ds.get("WindowWidth", 4095))

if isinstance(ds.get("WindowCenter"), (list, tuple)):
    window_center = float(ds.WindowCenter[0])

if isinstance(ds.get("WindowWidth"), (list, tuple)):
    window_width = float(ds.WindowWidth[0])

lower = window_center - window_width / 2
upper = window_center + window_width / 2

dicom_display = np.clip(
    (dicom - lower) / (upper - lower),
    0,
    1
)

dicom_display = (
    dicom_display * 255
).astype(np.uint8)


# ============================================================
# LOAD EXISTING JPEG
# ============================================================

jpeg = cv2.imread(
    str(JPEG_PATH),
    cv2.IMREAD_GRAYSCALE
)

if jpeg is None:
    raise ValueError("Could not load JPEG.")

if jpeg.shape != (256, 256):
    raise ValueError(
        f"Unexpected JPEG shape: {jpeg.shape}"
    )

print("\nJPEG:")
print("Shape:", jpeg.shape)
print("Minimum:", int(jpeg.min()))
print("Maximum:", int(jpeg.max()))


# ============================================================
# LOAD PFS CONTOURS
# ============================================================

contours = parse_pfs_lung_contours(PFS_PATH)

print("\nPFS CONTOURS:")

for label, points in contours.items():

    print(
        f"{label}: {len(points)} points | "
        f"x range={points[:, 0].min():.2f}"
        f" to {points[:, 0].max():.2f} | "
        f"y range={points[:, 1].min():.2f}"
        f" to {points[:, 1].max():.2f}"
    )


# ============================================================
# DRAW CONTOURS
# ============================================================

def draw_contours(image, scale):

    output = cv2.cvtColor(
        image.copy(),
        cv2.COLOR_GRAY2BGR
    )

    for label, points in contours.items():

        scaled = points * scale

        polygon = np.rint(scaled).astype(
            np.int32
        ).reshape((-1, 1, 2))

        color = (
            RIGHT_COLOR
            if label == "right lung"
            else LEFT_COLOR
        )

        cv2.polylines(
            output,
            [polygon],
            isClosed=True,
            color=color,
            thickness=2,
            lineType=cv2.LINE_AA
        )

    return cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )


# ============================================================
# THREE CANDIDATE VISUALIZATIONS
# ============================================================

# Candidate A:
# PFS coordinate x2 -> original 2048 DICOM.

dicom_overlay = draw_contours(
    dicom_display,
    DICOM_SCALE
)

# Candidate B:
# Resize DICOM to 1024 and use PFS coordinates directly.

dicom_1024 = cv2.resize(
    dicom_display,
    (1024, 1024),
    interpolation=cv2.INTER_AREA
)

dicom_1024_overlay = draw_contours(
    dicom_1024,
    1.0
)

# Candidate C:
# PFS coordinate /4 -> existing 256 JPEG.

jpeg_overlay = draw_contours(
    jpeg,
    JPEG_SCALE
)


# ============================================================
# CREATE COMPARISON FIGURE
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(21, 8)
)

axes[0].imshow(
    dicom_overlay
)

axes[0].set_title(
    "Original DICOM 2048×2048\n"
    "Candidate PFS scale ×2",
    fontsize=12
)

axes[1].imshow(
    dicom_1024_overlay
)

axes[1].set_title(
    "DICOM resized to 1024×1024\n"
    "PFS scale ×1",
    fontsize=12
)

axes[2].imshow(
    jpeg_overlay
)

axes[2].set_title(
    "Existing JPEG 256×256\n"
    "Candidate PFS scale ×0.25",
    fontsize=12
)

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "JPCLN001: PFS Lung Contour Coordinate Audit",
    fontsize=16
)

plt.tight_layout()

figure_path = (
    OUTPUT_DIR /
    "JPCLN001_coordinate_alignment.png"
)

plt.savefig(
    figure_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# SAVE COORDINATE SUMMARY
# ============================================================

csv_path = (
    OUTPUT_DIR /
    "JPCLN001_coordinate_summary.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "contour",
        "number_of_points",
        "min_x",
        "max_x",
        "min_y",
        "max_y",
        "dicom_scale",
        "jpeg_scale"
    ])

    for label, points in contours.items():

        writer.writerow([
            label,
            len(points),
            float(points[:, 0].min()),
            float(points[:, 0].max()),
            float(points[:, 1].min()),
            float(points[:, 1].max()),
            DICOM_SCALE,
            JPEG_SCALE
        ])


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print("\nGenerated files:")
print(figure_path)
print(csv_path)

print(
    "\nIMPORTANT: The scale factors are candidate mappings. "
    "Visual inspection is required before accepting them."
)

print(
    "\nNo original images, masks, model checkpoints, "
    "or previous diagnostic results were modified."
)
