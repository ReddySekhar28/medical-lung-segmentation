
from pathlib import Path
import re
import csv

import cv2
import numpy as np
import pydicom
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CASE_ID = "JPCLN001"

DICOM_PATH = (
    ROOT / "data/raw/jsrt_original_dicom/"
    "Nodule154images" / f"{CASE_ID}.dcm"
)

JPEG_PATH = (
    ROOT / "data/raw/jsrt/images" /
    f"{CASE_ID}.jpg"
)

PFS_PATH = (
    ROOT / "data/raw/jsrt/points_download/"
    "points" / f"{CASE_ID}.pfs"
)

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "dicom_jpeg_boundary_differences_v1"
)

IMAGE_SIZE = 256

PROFILE_HALF_WIDTH = 8.0
PROFILE_STEP = 0.5

CONTOUR_SAMPLE_SPACING = 2.0
TANGENT_RADIUS = 3

BOUNDARY_BAND_WIDTH = 17

# ============================================================
# SAFETY CHECKS
# ============================================================

for path in [DICOM_PATH, JPEG_PATH, PFS_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists:\n{OUTPUT_DIR}\n"
        "Choose a new output directory. Existing results "
        "will not be overwritten."
    )

OUTPUT_DIR.mkdir(parents=True)

print("=" * 70)
print("JSRT ORIGINAL DICOM VS JPEG BOUNDARY DIFFERENCE AUDIT")
print("=" * 70)


# ============================================================
# PFS CONTOUR PARSER
# ============================================================

def parse_pfs_lung_contours(path):

    text = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = text.splitlines()

    blocks = []
    current = []
    inside = False

    for line in lines:

        if re.match(r"^\{\s*$", line):
            inside = True
            current = [line]
            continue

        if inside:

            if re.match(r"^\},?\s*$", line):
                current.append(line)
                blocks.append("\n".join(current))
                current = []
                inside = False
            else:
                current.append(line)

    contours = {}

    for block in blocks:

        label_match = re.search(
            r"\[Label=([^\]]+)\]",
            block
        )

        mode_match = re.search(
            r"\[LineMode=([^\]]+)\]",
            block
        )

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip().lower()
        mode = mode_match.group(1).strip()

        if mode != "ClosedContour":
            continue

        if label not in ["right lung", "left lung"]:
            continue

        matches = re.findall(
            r"\{\s*([-+]?\d+(?:\.\d+)?)\s*,"
            r"\s*([-+]?\d+(?:\.\d+)?)\s*\}",
            block
        )

        points = np.asarray(
            [
                [float(x), float(y)]
                for x, y in matches
            ],
            dtype=np.float32
        )

        if len(points) < 3:
            raise ValueError(
                f"Invalid PFS contour: {label}"
            )

        if not np.all(np.isfinite(points)):
            raise ValueError(
                f"Non-finite coordinates: {label}"
            )

        contours[label] = points

    for label in ["right lung", "left lung"]:

        if label not in contours:
            raise ValueError(
                f"Missing PFS contour: {label}"
            )

    return contours


# ============================================================
# LOAD ORIGINAL DICOM
# ============================================================

ds = pydicom.dcmread(str(DICOM_PATH))

dicom_raw = ds.pixel_array.astype(np.float32)

if dicom_raw.shape != (2048, 2048):
    raise ValueError(
        f"Unexpected DICOM dimensions: {dicom_raw.shape}"
    )

print("\nORIGINAL DICOM")
print("Shape:", dicom_raw.shape)
print("Bits stored:", ds.get("BitsStored"))
print("Photometric:", ds.get("PhotometricInterpretation"))
print("Minimum:", float(dicom_raw.min()))
print("Maximum:", float(dicom_raw.max()))
print("Mean:", float(dicom_raw.mean()))
print("Standard deviation:", float(dicom_raw.std()))


# ============================================================
# DICOM DISPLAY CONVERSION
# ============================================================

def first_numeric_value(value, default):

    if value is None:
        return float(default)

    if isinstance(value, (list, tuple)):
        value = value[0]

    return float(value)


window_center = first_numeric_value(
    ds.get("WindowCenter"),
    2047
)

window_width = first_numeric_value(
    ds.get("WindowWidth"),
    4095
)

if window_width <= 1:
    raise ValueError("Invalid DICOM window width.")

lower = window_center - window_width / 2.0
upper = window_center + window_width / 2.0

print("\nDICOM DISPLAY WINDOW")
print("Window center:", window_center)
print("Window width:", window_width)
print("Lower:", lower)
print("Upper:", upper)

# Use the same simple linear window conversion used
# in the previous DICOM-JPEG comparison.

dicom_display = np.clip(
    (dicom_raw - lower) / (upper - lower),
    0,
    1
)

dicom_display = (
    dicom_display * 255
).astype(np.uint8)

# Resize using AREA, the closest tested interpolation
# method in the previous comparison.

dicom_256 = cv2.resize(
    dicom_display,
    (IMAGE_SIZE, IMAGE_SIZE),
    interpolation=cv2.INTER_AREA
)


# ============================================================
# LOAD EXISTING JPEG
# ============================================================

jpeg = cv2.imread(
    str(JPEG_PATH),
    cv2.IMREAD_GRAYSCALE
)

if jpeg is None:
    raise ValueError("Unable to load JPEG.")

if jpeg.shape != (IMAGE_SIZE, IMAGE_SIZE):
    raise ValueError(
        f"Unexpected JPEG dimensions: {jpeg.shape}"
    )

print("\nEXISTING JPEG")
print("Shape:", jpeg.shape)
print("Minimum:", int(jpeg.min()))
print("Maximum:", int(jpeg.max()))
print("Mean:", float(jpeg.mean()))
print("Standard deviation:", float(jpeg.std()))


# ============================================================
# LOAD PFS CONTOURS
# ============================================================

pfs_contours = parse_pfs_lung_contours(PFS_PATH)

# PFS coordinates are mapped to the 256 image using
# the candidate 0.25 scale established in the alignment audit.

contours_256 = {
    label: points * 0.25
    for label, points in pfs_contours.items()
}

print("\nPFS CONTOURS")

for label, points in contours_256.items():

    print(
        label,
        "| points:", len(points),
        "| x range:",
        round(float(points[:, 0].min()), 2),
        "to",
        round(float(points[:, 0].max()), 2),
        "| y range:",
        round(float(points[:, 1].min()), 2),
        "to",
        round(float(points[:, 1].max()), 2)
    )


# ============================================================
# IMAGE COMPARISON METRICS
# ============================================================

def calculate_comparison(a, b):

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    difference = a - b

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))

    if np.std(a) > 0 and np.std(b) > 0:
        correlation = np.corrcoef(
            a.ravel(),
            b.ravel()
        )[0, 1]
    else:
        correlation = np.nan

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "correlation": float(correlation)
    }


# ============================================================
# CREATE LUNG BOUNDARY BAND
# ============================================================

boundary_mask = np.zeros(
    (IMAGE_SIZE, IMAGE_SIZE),
    dtype=np.uint8
)

for points in contours_256.values():

    polygon = np.rint(points).astype(
        np.int32
    ).reshape((-1, 1, 2))

    cv2.polylines(
        boundary_mask,
        [polygon],
        isClosed=True,
        color=255,
        thickness=BOUNDARY_BAND_WIDTH,
        lineType=cv2.LINE_8
    )

boundary_region = boundary_mask > 0
non_boundary_region = ~boundary_region

if not np.any(boundary_region):
    raise RuntimeError("Empty boundary region.")

if not np.any(non_boundary_region):
    raise RuntimeError("Empty non-boundary region.")


# ============================================================
# COMPARISON METRICS BY REGION
# ============================================================

global_metrics = calculate_comparison(
    dicom_256,
    jpeg
)

boundary_metrics = calculate_comparison(
    dicom_256[boundary_region],
    jpeg[boundary_region]
)

non_boundary_metrics = calculate_comparison(
    dicom_256[non_boundary_region],
    jpeg[non_boundary_region]
)

print("\nIMAGE DIFFERENCE METRICS")

for name, metrics in [
    ("GLOBAL", global_metrics),
    ("LUNG BOUNDARY BAND", boundary_metrics),
    ("NON-BOUNDARY REGION", non_boundary_metrics)
]:

    print("\n", name)

    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


# ============================================================
# ABSOLUTE DIFFERENCE IMAGE
# ============================================================

absolute_difference = cv2.absdiff(
    dicom_256,
    jpeg
)

difference_visual = cv2.normalize(
    absolute_difference,
    None,
    0,
    255,
    cv2.NORM_MINMAX
)

difference_visual = cv2.applyColorMap(
    difference_visual,
    cv2.COLORMAP_INFERNO
)

difference_visual = cv2.cvtColor(
    difference_visual,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# OVERLAY IMAGES
# ============================================================

def create_contour_overlay(image):

    output = cv2.cvtColor(
        image.copy(),
        cv2.COLOR_GRAY2RGB
    )

    for label, points in contours_256.items():

        polygon = np.rint(points).astype(
            np.int32
        ).reshape((-1, 1, 2))

        color = (
            (255, 255, 0)
            if label == "right lung"
            else (0, 150, 255)
        )

        cv2.polylines(
            output,
            [polygon],
            True,
            color,
            1,
            cv2.LINE_AA
        )

    return output


dicom_overlay = create_contour_overlay(dicom_256)
jpeg_overlay = create_contour_overlay(jpeg)


# ============================================================
# SAVE MAIN COMPARISON FIGURE
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 13)
)

axes[0, 0].imshow(
    dicom_overlay,
    cmap="gray"
)

axes[0, 0].set_title(
    "Original DICOM resized to 256×256\n"
    "PFS lung contours"
)

axes[0, 1].imshow(
    jpeg_overlay,
    cmap="gray"
)

axes[0, 1].set_title(
    "Existing JPEG 256×256\n"
    "PFS lung contours"
)

axes[1, 0].imshow(
    difference_visual
)

axes[1, 0].set_title(
    "Absolute pixel difference\n"
    "DICOM vs JPEG"
)

axes[1, 1].imshow(
    boundary_mask,
    cmap="gray"
)

axes[1, 1].set_title(
    "PFS lung boundary analysis band"
)

for ax in axes.ravel():
    ax.axis("off")

fig.suptitle(
    f"{CASE_ID}: DICOM vs JPEG comparison",
    fontsize=16
)

plt.tight_layout()

figure_path = (
    OUTPUT_DIR /
    f"{CASE_ID}_dicom_jpeg_difference.png"
)

plt.savefig(
    figure_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# BILINEAR PROFILE SAMPLING
# ============================================================

def bilinear_sample(image, x, y):

    map_x = np.asarray(
        x,
        dtype=np.float32
    ).reshape(-1, 1)

    map_y = np.asarray(
        y,
        dtype=np.float32
    ).reshape(-1, 1)

    sampled = cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.nan
    )

    return sampled.ravel()


# ============================================================
# SAMPLE CONTOUR POINTS BY ARC LENGTH
# ============================================================

def sample_contour(points, spacing):

    closed = np.vstack([
        points,
        points[0]
    ])

    differences = np.diff(
        closed,
        axis=0
    )

    segment_lengths = np.linalg.norm(
        differences,
        axis=1
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    perimeter = cumulative[-1]

    distances = np.arange(
        0,
        perimeter,
        spacing
    )

    sampled = []

    for distance in distances:

        segment = np.searchsorted(
            cumulative,
            distance,
            side="right"
        ) - 1

        segment = min(
            segment,
            len(segment_lengths) - 1
        )

        length = segment_lengths[segment]

        if length <= 0:
            continue

        fraction = (
            distance - cumulative[segment]
        ) / length

        point = (
            closed[segment]
            + fraction * differences[segment]
        )

        sampled.append(point)

    return np.asarray(
        sampled,
        dtype=np.float32
    )


# ============================================================
# GENERATE MATCHED BOUNDARY PROFILES
# ============================================================

offsets = np.arange(
    -PROFILE_HALF_WIDTH,
    PROFILE_HALF_WIDTH + PROFILE_STEP / 2,
    PROFILE_STEP
)

profile_rows = []
image_profile_rows = []

valid_profile_count = 0
invalid_profile_count = 0

for label, contour in contours_256.items():

    sampled_points = sample_contour(
        contour,
        CONTOUR_SAMPLE_SPACING
    )

    for point_index, point in enumerate(sampled_points):

        x, y = point

        previous = sampled_points[
            (point_index - TANGENT_RADIUS)
            % len(sampled_points)
        ]

        following = sampled_points[
            (point_index + TANGENT_RADIUS)
            % len(sampled_points)
        ]

        tangent = following - previous

        tangent_length = np.linalg.norm(tangent)

        if tangent_length < 1e-6:
            continue

        tangent = tangent / tangent_length

        # Perpendicular unit normal.
        # Direction is arbitrary; both images use the
        # exact same sample coordinates.

        normal = np.array(
            [-tangent[1], tangent[0]],
            dtype=np.float32
        )

        sample_x = x + offsets * normal[0]
        sample_y = y + offsets * normal[1]

        valid = (
            (sample_x >= 0)
            & (sample_x <= IMAGE_SIZE - 1)
            & (sample_y >= 0)
            & (sample_y <= IMAGE_SIZE - 1)
        )

        if not np.all(valid):
            invalid_profile_count += 1
            continue

        dicom_profile = bilinear_sample(
            dicom_256,
            sample_x,
            sample_y
        )

        jpeg_profile = bilinear_sample(
            jpeg,
            sample_x,
            sample_y
        )

        if (
            not np.all(np.isfinite(dicom_profile))
            or not np.all(np.isfinite(jpeg_profile))
        ):
            invalid_profile_count += 1
            continue

        valid_profile_count += 1

        profile_difference = (
            jpeg_profile - dicom_profile
        )

        for j, offset in enumerate(offsets):

            profile_rows.append({

                "case_id": CASE_ID,
                "contour": label,
                "point_index": point_index,
                "offset_px": float(offset),

                "dicom_intensity": float(
                    dicom_profile[j]
                ),

                "jpeg_intensity": float(
                    jpeg_profile[j]
                ),

                "jpeg_minus_dicom": float(
                    profile_difference[j]
                ),

                "absolute_difference": float(
                    abs(profile_difference[j])
                )
            })

        for image_name, values in [
            ("DICOM", dicom_profile),
            ("JPEG", jpeg_profile)
        ]:

            image_profile_rows.append({

                "case_id": CASE_ID,
                "contour": label,
                "point_index": point_index,
                "image": image_name,
                "profile_values": values
            })


# ============================================================
# SAVE PROFILE-LEVEL CSV
# ============================================================

profile_csv = (
    OUTPUT_DIR /
    f"{CASE_ID}_matched_boundary_profiles.csv"
)

profile_fields = [
    "case_id",
    "contour",
    "point_index",
    "offset_px",
    "dicom_intensity",
    "jpeg_intensity",
    "jpeg_minus_dicom",
    "absolute_difference"
]

with open(
    profile_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=profile_fields
    )

    writer.writeheader()
    writer.writerows(profile_rows)


# ============================================================
# PROFILE SUMMARY BY OFFSET
# ============================================================

summary_rows = []

for offset in offsets:

    selected = [
        row for row in profile_rows
        if abs(row["offset_px"] - offset) < 1e-6
    ]

    if not selected:
        continue

    dicom_values = np.array([
        row["dicom_intensity"]
        for row in selected
    ])

    jpeg_values = np.array([
        row["jpeg_intensity"]
        for row in selected
    ])

    differences = np.array([
        row["jpeg_minus_dicom"]
        for row in selected
    ])

    summary_rows.append({

        "case_id": CASE_ID,
        "offset_px": float(offset),
        "n_profiles": len(selected),

        "dicom_mean": float(
            np.mean(dicom_values)
        ),

        "jpeg_mean": float(
            np.mean(jpeg_values)
        ),

        "mean_jpeg_minus_dicom": float(
            np.mean(differences)
        ),

        "mean_absolute_difference": float(
            np.mean(np.abs(differences))
        ),

        "difference_std": float(
            np.std(differences)
        ),

        "dicom_median": float(
            np.median(dicom_values)
        ),

        "jpeg_median": float(
            np.median(jpeg_values)
        )
    })


summary_csv = (
    OUTPUT_DIR /
    f"{CASE_ID}_boundary_profile_summary.csv"
)

with open(
    summary_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# PLOT MATCHED MEAN PROFILES
# ============================================================

summary_offsets = np.array([
    row["offset_px"]
    for row in summary_rows
])

dicom_means = np.array([
    row["dicom_mean"]
    for row in summary_rows
])

jpeg_means = np.array([
    row["jpeg_mean"]
    for row in summary_rows
])

difference_means = np.array([
    row["mean_jpeg_minus_dicom"]
    for row in summary_rows
])

difference_abs = np.array([
    row["mean_absolute_difference"]
    for row in summary_rows
])

fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 10)
)

axes[0].plot(
    summary_offsets,
    dicom_means,
    label="Original DICOM",
    linewidth=2
)

axes[0].plot(
    summary_offsets,
    jpeg_means,
    label="Existing JPEG",
    linewidth=2
)

axes[0].axvline(
    0,
    linestyle="--",
    alpha=0.7
)

axes[0].set_title(
    "Mean matched lung-boundary intensity profiles"
)

axes[0].set_xlabel("Offset from PFS contour (pixels)")
axes[0].set_ylabel("8-bit display intensity")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    summary_offsets,
    difference_means,
    label="Mean JPEG − DICOM",
    linewidth=2
)

axes[1].plot(
    summary_offsets,
    difference_abs,
    label="Mean absolute difference",
    linewidth=2
)

axes[1].axhline(
    0,
    linestyle="--",
    alpha=0.7
)

axes[1].axvline(
    0,
    linestyle="--",
    alpha=0.7
)

axes[1].set_title(
    "Difference across matched boundary profiles"
)

axes[1].set_xlabel("Offset from PFS contour (pixels)")
axes[1].set_ylabel("Intensity difference")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

profile_plot_path = (
    OUTPUT_DIR /
    f"{CASE_ID}_matched_boundary_profiles.png"
)

plt.savefig(
    profile_plot_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# SAVE REGION METRICS
# ============================================================

metrics_csv = (
    OUTPUT_DIR /
    f"{CASE_ID}_regional_difference_metrics.csv"
)

regions = [
    ("Global", global_metrics, dicom_256.size),
    (
        "Lung_boundary_band",
        boundary_metrics,
        int(boundary_region.sum())
    ),
    (
        "Non_boundary_region",
        non_boundary_metrics,
        int(non_boundary_region.sum())
    )
]

with open(
    metrics_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "case_id",
        "region",
        "pixel_count",
        "MAE",
        "RMSE",
        "correlation"
    ])

    for name, metrics, count in regions:

        writer.writerow([
            CASE_ID,
            name,
            count,
            metrics["mae"],
            metrics["rmse"],
            metrics["correlation"]
        ])


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("AUDIT COMPLETED")
print("=" * 70)

print("Valid matched profiles:", valid_profile_count)
print("Skipped profiles:", invalid_profile_count)

print("\nGLOBAL MAE:", round(global_metrics["mae"], 4))
print("BOUNDARY MAE:", round(boundary_metrics["mae"], 4))
print(
    "NON-BOUNDARY MAE:",
    round(non_boundary_metrics["mae"], 4)
)

print("\nGenerated files:")

for path in [
    figure_path,
    profile_csv,
    summary_csv,
    profile_plot_path,
    metrics_csv
]:
    print(path)

print("\nNo original files or checkpoints were modified.")

print(
    "\nIMPORTANT: These are differences between the "
    "DICOM's linearly windowed and resized representation "
    "and the existing JPEG. They do not by themselves "
    "identify the cause of any visible markings."
)
