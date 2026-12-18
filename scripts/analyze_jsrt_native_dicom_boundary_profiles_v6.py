import re
import csv
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt


# ============================================================
# JSRT NATIVE DICOM BOUNDARY PROFILE ANALYSIS V5
#
# Objective:
# Assess fixed PFS-to-native-DICOM coordinate alignment across
# the 154 cases that have matching DICOM and PFS files.
#
# Coordinate transformation:
#     dicom_x = 2 * pfs_x
#     dicom_y = 2 * pfs_y
#
# Important:
# - No per-image translation optimization.
# - No JPEG images.
# - No old TIFF masks.
# - No segmentation predictions.
# - No model checkpoints.
# - Original images and annotations are read-only.
#
# Negative profile offsets = inside lung.
# Positive profile offsets = outside lung.
#
# Regions are assigned from the outward normal direction:
# lateral, mediastinal, apical, diaphragmatic.
#
# The transition offset is the location of the strongest
# directionally consistent derivative near the contour.
# It is NOT asserted to be the exact manual boundary.
# ============================================================


# ------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PFS_DIR = ROOT / "data/raw/jsrt/points_download/points"

DICOM_DIR = (
    ROOT / "data/raw/jsrt_original_dicom/Nodule154images"
)

OUTPUT_DIR = (
    ROOT
    / "results/jsrt_diagnostics/"
    / "native_dicom_boundary_profiles_v6"
)

PROFILE_HALF_WIDTH = 15.0
PROFILE_STEP = 0.25

OFFSETS = np.arange(
    -PROFILE_HALF_WIDTH,
    PROFILE_HALF_WIDTH + PROFILE_STEP / 2,
    PROFILE_STEP,
    dtype=np.float64,
)

# Approximate distance between sampled contour points
# in native DICOM pixels.
CONTOUR_SAMPLE_SPACING = 10.0

# Distance used to determine which side of the polygon
# is inside and which side is outside.
NORMAL_TEST_DISTANCE = 2.0

# Tangent estimation distance on either side of a point.
TANGENT_HALF_DISTANCE = 5.0

# Local baseline ranges.
INSIDE_BASELINE_RANGE = (-12.0, -7.0)
OUTSIDE_BASELINE_RANGE = (7.0, 12.0)

# Search for the strongest signed transition close to
# the fixed PFS contour.
TRANSITION_SEARCH_RANGE = (-5.0, 5.0)

MIN_LOCAL_CONTRAST = 20.0

# Minimum number of usable profile samples for an
# image-region summary to be reported.
MIN_PROFILES_PER_IMAGE_REGION = 5

EXPECTED_CASES = 154

# Generate overlays for selected cases only.
OVERLAY_CASES = [
    "JPCLN001",
    "JPCLN010",
    "JPCLN050",
    "JPCLN100",
    "JPCLN154",
]


# ------------------------------------------------------------
# 2. INPUT AND OUTPUT VALIDATION
# ------------------------------------------------------------

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput directory already exists:\n{OUTPUT_DIR}\n\n"
        "Stopping to protect previous results. "
        "Do not delete or overwrite existing results."
    )

if not PFS_DIR.exists():
    raise FileNotFoundError(PFS_DIR)

if not DICOM_DIR.exists():
    raise FileNotFoundError(DICOM_DIR)

pfs_files = {
    path.stem: path
    for path in PFS_DIR.glob("*.pfs")
}

dicom_files = {
    path.stem: path
    for path in DICOM_DIR.glob("*.dcm")
}

matched_ids = sorted(
    set(pfs_files) & set(dicom_files)
)

if len(matched_ids) != EXPECTED_CASES:
    raise ValueError(
        f"Expected {EXPECTED_CASES} matched DICOM/PFS cases, "
        f"found {len(matched_ids)}.\n"
        f"PFS files: {len(pfs_files)}\n"
        f"DICOM files: {len(dicom_files)}"
    )

pfs_only = sorted(set(pfs_files) - set(dicom_files))
dicom_only = sorted(set(dicom_files) - set(pfs_files))

print("=" * 76)
print("JSRT NATIVE DICOM BOUNDARY PROFILE ANALYSIS V5")
print("=" * 76)
print("Matched cases:", len(matched_ids))
print("PFS only:", len(pfs_only))
print("DICOM only:", len(dicom_only))
print("Coordinate mapping: fixed Ã—2")
print("Profile range:", OFFSETS[0], "to", OFFSETS[-1])
print("Profile step:", PROFILE_STEP)
print("Contour sample spacing:", CONTOUR_SAMPLE_SPACING)
print("Output:", OUTPUT_DIR)


# ------------------------------------------------------------
# 3. PFS CONTOUR EXTRACTION
# ------------------------------------------------------------

def extract_lung_contours(file_path):

    content = file_path.read_text(encoding="utf-8")

    sections = re.split(
        r"(?m)^\s*\},?\s*$",
        content,
    )

    contours = {
        "right lung": [],
        "left lung": [],
    }

    for section in sections:

        label_match = re.search(
            r"\[Label=([^\]]+)\]",
            section,
        )

        mode_match = re.search(
            r"\[LineMode=([^\]]+)\]",
            section,
        )

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip()
        mode = mode_match.group(1).strip()

        if (
            label not in contours
            or mode != "ClosedContour"
        ):
            continue

        points = re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*"
            r"([-+]?\d*\.?\d+)\s*\}",
            section,
        )

        contour = np.asarray(
            [
                [float(x), float(y)]
                for x, y in points
            ],
            dtype=np.float64,
        )

        contours[label].append(contour)

    for label, contour_list in contours.items():

        if len(contour_list) != 1:
            raise ValueError(
                f"{label}: expected exactly one ClosedContour, "
                f"found {len(contour_list)}"
            )

        contour = contour_list[0]

        if len(contour) < 10:
            raise ValueError(
                f"{label}: insufficient contour points"
            )

        if not np.isfinite(contour).all():
            raise ValueError(
                f"{label}: non-finite coordinates"
            )

        if (
            np.any(contour < 0)
            or np.any(contour > 1024)
        ):
            raise ValueError(
                f"{label}: coordinates outside inferred "
                "1024 Ã— 1024 PFS canvas"
            )

    return contours


# ------------------------------------------------------------
# 4. NATIVE DICOM LOADING
# ------------------------------------------------------------

def load_native_dicom(path):

    ds = pydicom.dcmread(str(path))

    image = ds.pixel_array.astype(np.float32)

    if image.shape != (2048, 2048):
        raise ValueError(
            f"Unexpected DICOM dimensions: {image.shape}"
        )

    photometric = str(
        getattr(ds, "PhotometricInterpretation", "")
    ).upper()

    if photometric not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError(
            f"Unsupported photometric interpretation: "
            f"{photometric}"
        )

    # MONOCHROME1 has inverse display polarity.
    # Invert so the analysis uses a consistent display
    # intensity direction.
    if photometric == "MONOCHROME1":
        image = (
            float(np.max(image))
            + float(np.min(image))
            - image
        )

    if not np.isfinite(image).all():
        raise ValueError("DICOM contains non-finite pixels")

    return image, ds, photometric


# ------------------------------------------------------------
# 5. FIXED PFS-TO-DICOM TRANSFORMATION
# ------------------------------------------------------------

def transform_contour_fixed_2x(contour):

    transformed = contour.astype(
        np.float64,
        copy=True,
    )

    transformed[:, 0] *= 2.0
    transformed[:, 1] *= 2.0

    # Allow points on the geometric image boundary.
    # Valid DICOM pixel-centre indices remain 0 to 2047.
    if (
        np.any(transformed < 0)
        or np.any(transformed[:, 0] > 2048)
        or np.any(transformed[:, 1] > 2048)
    ):
        raise ValueError(
            "Transformed contour falls outside DICOM image"
        )

    return transformed


# ------------------------------------------------------------
# 6. BILINEAR SUBPIXEL INTENSITY SAMPLING
# ------------------------------------------------------------

def bilinear_sample(image, x, y):

    height, width = image.shape

    if (
        x < 0
        or y < 0
        or x >= width - 1
        or y >= height - 1
    ):
        return None

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))

    x1 = x0 + 1
    y1 = y0 + 1

    wx = x - x0
    wy = y - y0

    value = (
        image[y0, x0] * (1 - wx) * (1 - wy)
        + image[y0, x1] * wx * (1 - wy)
        + image[y1, x0] * (1 - wx) * wy
        + image[y1, x1] * wx * wy
    )

    return float(value)


# ------------------------------------------------------------
# 7. CLOSED-POLYGON GEOMETRY
# ------------------------------------------------------------

def prepare_polygon(contour):

    polygon = np.asarray(
        contour,
        dtype=np.float32,
    ).reshape(-1, 1, 2)

    return polygon


def polygon_test(polygon, x, y):

    return cv2.pointPolygonTest(
        polygon,
        (float(x), float(y)),
        False,
    )


def determine_outward_normal(
    polygon,
    x,
    y,
    tangent,
):

    length = float(np.linalg.norm(tangent))

    if length < 1e-8:
        return None

    tangent = tangent / length

    normal = np.asarray(
        [-tangent[1], tangent[0]],
        dtype=np.float64,
    )

    distance = NORMAL_TEST_DISTANCE

    plus = polygon_test(
        polygon,
        x + distance * normal[0],
        y + distance * normal[1],
    )

    minus = polygon_test(
        polygon,
        x - distance * normal[0],
        y - distance * normal[1],
    )

    # OpenCV:
    # +1 = inside
    #  0 = boundary
    # -1 = outside

    if plus == -1 and minus == 1:
        return normal

    if minus == -1 and plus == 1:
        return -normal

    return None


# ------------------------------------------------------------
# 8. ARC-LENGTH RESAMPLING OF PFS POLYGONS
# ------------------------------------------------------------

def sample_closed_contour(contour):

    next_points = np.roll(
        contour,
        -1,
        axis=0,
    )

    segment_vectors = next_points - contour

    segment_lengths = np.linalg.norm(
        segment_vectors,
        axis=1,
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths),
    ])

    perimeter = float(cumulative[-1])

    if perimeter <= 0:
        return []

    distances = np.arange(
        0.0,
        perimeter,
        CONTOUR_SAMPLE_SPACING,
    )

    samples = []

    for distance in distances:

        segment_index = int(
            np.searchsorted(
                cumulative,
                distance,
                side="right",
            ) - 1
        )

        segment_index = min(
            max(segment_index, 0),
            len(contour) - 1,
        )

        segment_length = segment_lengths[segment_index]

        if segment_length < 1e-8:
            continue

        fraction = (
            distance - cumulative[segment_index]
        ) / segment_length

        fraction = float(
            np.clip(fraction, 0.0, 1.0)
        )

        point = (
            contour[segment_index]
            + fraction * segment_vectors[segment_index]
        )

        samples.append({
            "x": float(point[0]),
            "y": float(point[1]),
            "arc_distance": float(distance),
            "segment_index": segment_index,
        })

    return samples


# ------------------------------------------------------------
# 9. ESTIMATE TANGENT AND OUTWARD NORMAL
# ------------------------------------------------------------

def estimate_profile_normal(
    contour,
    polygon,
    sample,
):

    x = sample["x"]
    y = sample["y"]

    # Use local arc-length positions rather than relying
    # on uneven spacing of the original PFS vertices.
    contour_samples = sample_closed_contour_for_tangent(
        contour,
        sample["arc_distance"],
    )

    if contour_samples is None:
        return None

    before, after = contour_samples

    tangent = after - before

    normal = determine_outward_normal(
        polygon,
        x,
        y,
        tangent,
    )

    if normal is None:
        return None

    return normal


def sample_closed_contour_for_tangent(
    contour,
    arc_distance,
):

    next_points = np.roll(
        contour,
        -1,
        axis=0,
    )

    vectors = next_points - contour

    lengths = np.linalg.norm(
        vectors,
        axis=1,
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(lengths),
    ])

    perimeter = float(cumulative[-1])

    if perimeter <= 0:
        return None

    def point_at(distance):

        distance = distance % perimeter

        index = int(
            np.searchsorted(
                cumulative,
                distance,
                side="right",
            ) - 1
        )

        index = min(
            max(index, 0),
            len(contour) - 1,
        )

        if lengths[index] < 1e-8:
            return None

        fraction = (
            distance - cumulative[index]
        ) / lengths[index]

        return (
            contour[index]
            + fraction * vectors[index]
        )

    before = point_at(
        arc_distance - TANGENT_HALF_DISTANCE
    )

    after = point_at(
        arc_distance + TANGENT_HALF_DISTANCE
    )

    if before is None or after is None:
        return None

    return before, after


# ------------------------------------------------------------
# 10. ASSIGN ANATOMICAL REGION FROM NORMAL DIRECTION
# ------------------------------------------------------------

def classify_region(normal, contour):

    nx, ny = normal

    centroid_x = float(
        np.mean(contour[:, 0])
    )

    # Determine which horizontal direction points away
    # from the thoracic midline.
    if centroid_x < 1024:
        lateral_direction = -1.0
    else:
        lateral_direction = 1.0

    lateral_score = nx * lateral_direction

    if lateral_score >= 0.65:
        return "lateral"

    if lateral_score <= -0.65:
        return "mediastinal"

    if ny >= 0.65:
        return "diaphragmatic"

    if ny <= -0.65:
        return "apical"

    return "oblique_other"


# ------------------------------------------------------------
# 11. SUBPIXEL TRANSITION LOCATION
# ------------------------------------------------------------

def parabolic_peak_position(x_values, y_values, index):

    if index <= 0 or index >= len(y_values) - 1:
        return float(x_values[index])

    y1 = float(y_values[index - 1])
    y2 = float(y_values[index])
    y3 = float(y_values[index + 1])

    denominator = y1 - 2.0 * y2 + y3

    if abs(denominator) < 1e-10:
        return float(x_values[index])

    delta = 0.5 * (y1 - y3) / denominator

    delta = float(
        np.clip(delta, -1.0, 1.0)
    )

    return float(
        x_values[index] + delta * PROFILE_STEP
    )


# ------------------------------------------------------------
# 12. SAMPLE AND ANALYZE ONE PROFILE
# ------------------------------------------------------------

def sample_boundary_profile(
    image,
    x,
    y,
    normal,
):

    profile = []

    for offset in OFFSETS:

        px = x + offset * normal[0]
        py = y + offset * normal[1]

        value = bilinear_sample(
            image,
            px,
            py,
        )

        if value is None:
            return None

        profile.append(value)

    profile = np.asarray(
        profile,
        dtype=np.float64,
    )

    inside_mask = (
        (OFFSETS >= INSIDE_BASELINE_RANGE[0])
        & (OFFSETS <= INSIDE_BASELINE_RANGE[1])
    )

    outside_mask = (
        (OFFSETS >= OUTSIDE_BASELINE_RANGE[0])
        & (OFFSETS <= OUTSIDE_BASELINE_RANGE[1])
    )

    inside_mean = float(
        np.mean(profile[inside_mask])
    )

    outside_mean = float(
        np.mean(profile[outside_mask])
    )

    signed_contrast = outside_mean - inside_mean

    absolute_contrast = abs(signed_contrast)

    if absolute_contrast < MIN_LOCAL_CONTRAST:
        return None

    # Expected derivative direction is determined from
    # the actual local inside/outside contrast.
    expected_sign = float(
        np.sign(signed_contrast)
    )

    derivative = np.gradient(
        profile,
        PROFILE_STEP,
    )

    directional_derivative = (
        expected_sign * derivative
    )

    search_mask = (
        (OFFSETS >= TRANSITION_SEARCH_RANGE[0])
        & (OFFSETS <= TRANSITION_SEARCH_RANGE[1])
    )

    search_indices = np.where(search_mask)[0]

    if len(search_indices) < 3:
        return None

    local_values = directional_derivative[
        search_indices
    ]

    local_index = int(
        np.argmax(local_values)
    )

    peak_index = int(
        search_indices[local_index]
    )

    peak_strength = float(
        directional_derivative[peak_index]
    )

    if not np.isfinite(peak_strength):
        return None

    transition_offset = parabolic_peak_position(
        OFFSETS,
        directional_derivative,
        peak_index,
    )

    # Mean directional gradient in the search interval.
    mean_directional_gradient = float(
        np.mean(local_values)
    )

    return {
        "inside_mean": inside_mean,
        "outside_mean": outside_mean,
        "signed_local_contrast": signed_contrast,
        "absolute_local_contrast": absolute_contrast,
        "transition_offset_px": transition_offset,
        "peak_directional_gradient": peak_strength,
        "mean_directional_gradient": mean_directional_gradient,
        "raw_profile": profile,
    }


# ------------------------------------------------------------
# 13. PROFILE COLUMN NAMES
# ------------------------------------------------------------

def profile_column(offset):

    return (
        f"profile_{offset:+.2f}"
        .replace(".", "_")
        .replace("+", "p")
        .replace("-", "m")
    )


PROFILE_COLUMNS = [
    profile_column(offset)
    for offset in OFFSETS
]


# ------------------------------------------------------------
# 14. PROCESS ONE LUNG CONTOUR
# ------------------------------------------------------------

def process_lung(
    image,
    patient_id,
    side,
    contour_pfs,
):

    contour_native = transform_contour_fixed_2x(
        contour_pfs
    )

    polygon = prepare_polygon(
        contour_native
    )

    samples = sample_closed_contour(
        contour_native
    )

    profile_records = []

    for sample_index, sample in enumerate(samples):

        x = sample["x"]
        y = sample["y"]

        normal = estimate_profile_normal(
            contour_native,
            polygon,
            sample,
        )

        if normal is None:
            continue

        region = classify_region(
            normal,
            contour_native,
        )

        measurement = sample_boundary_profile(
            image,
            x,
            y,
            normal,
        )

        if measurement is None:
            continue

        record = {
            "patient_id": patient_id,
            "side": side,
            "sample_index": sample_index,
            "arc_distance_native_px": sample["arc_distance"],
            "boundary_x_native_px": x,
            "boundary_y_native_px": y,
            "normal_x": float(normal[0]),
            "normal_y": float(normal[1]),
            "region": region,
            "inside_mean": measurement["inside_mean"],
            "outside_mean": measurement["outside_mean"],
            "signed_local_contrast": measurement[
                "signed_local_contrast"
            ],
            "absolute_local_contrast": measurement[
                "absolute_local_contrast"
            ],
            "transition_offset_px": measurement[
                "transition_offset_px"
            ],
            "peak_directional_gradient": measurement[
                "peak_directional_gradient"
            ],
            "mean_directional_gradient": measurement[
                "mean_directional_gradient"
            ],
        }

        for column, value in zip(
            PROFILE_COLUMNS,
            measurement["raw_profile"],
        ):
            record[column] = float(value)

        profile_records.append(record)

    return contour_native, profile_records, len(samples)


# ------------------------------------------------------------
# 15. IMAGE-LEVEL AND REGION-LEVEL AGGREGATION
# ------------------------------------------------------------

def summarize_profiles(profile_df):

    image_region_rows = []
    profile_summary_rows = []

    if profile_df.empty:
        return image_region_rows, profile_summary_rows

    metric_columns = [
        "transition_offset_px",
        "signed_local_contrast",
        "absolute_local_contrast",
        "peak_directional_gradient",
        "mean_directional_gradient",
    ]

    group_columns = [
        "patient_id",
        "side",
        "region",
    ]

    for (patient_id, side, region), group in (
        profile_df.groupby(group_columns)
    ):

        if len(group) < MIN_PROFILES_PER_IMAGE_REGION:
            continue

        row = {
            "patient_id": patient_id,
            "side": side,
            "region": region,
            "valid_profiles": len(group),
        }

        for metric in metric_columns:

            values = group[metric].dropna()

            row[f"{metric}_median"] = (
                float(values.median())
                if len(values)
                else np.nan
            )

            row[f"{metric}_mean"] = (
                float(values.mean())
                if len(values)
                else np.nan
            )

            row[f"{metric}_q25"] = (
                float(values.quantile(0.25))
                if len(values)
                else np.nan
            )

            row[f"{metric}_q75"] = (
                float(values.quantile(0.75))
                if len(values)
                else np.nan
            )

        image_region_rows.append(row)

        # Mean raw profile for this image, side and region.
        mean_profile = group[PROFILE_COLUMNS].mean(
            axis=0
        )

        profile_row = {
            "patient_id": patient_id,
            "side": side,
            "region": region,
            "valid_profiles": len(group),
        }

        for column, value in zip(
            PROFILE_COLUMNS,
            mean_profile.to_numpy(dtype=float),
        ):
            profile_row[column] = float(value)

        profile_summary_rows.append(profile_row)

    return image_region_rows, profile_summary_rows


# ------------------------------------------------------------
# 16. IMAGE-LEVEL STATISTICS AND BOOTSTRAP CI
# ------------------------------------------------------------

def bootstrap_median_ci(
    values,
    n_bootstrap=10000,
    seed=42,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    medians = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    for i in range(n_bootstrap):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )

        medians[i] = np.median(sample)

    return (
        float(np.percentile(medians, 2.5)),
        float(np.percentile(medians, 97.5)),
    )


def calculate_population_statistics(image_region_df):

    results = []

    if image_region_df.empty:
        return results

    for (side, region), group in (
        image_region_df.groupby(["side", "region"])
    ):

        values = (
            group["transition_offset_px_median"]
            .dropna()
            .to_numpy(dtype=np.float64)
        )

        if len(values) == 0:
            continue

        ci_low, ci_high = bootstrap_median_ci(
            values,
            seed=42,
        )

        results.append({
            "side": side,
            "region": region,
            "independent_images_n": len(values),
            "median_transition_offset_px": float(
                np.median(values)
            ),
            "mean_transition_offset_px": float(
                np.mean(values)
            ),
            "std_transition_offset_px": float(
                np.std(values, ddof=1)
            ) if len(values) > 1 else np.nan,
            "q25_transition_offset_px": float(
                np.percentile(values, 25)
            ),
            "q75_transition_offset_px": float(
                np.percentile(values, 75)
            ),
            "bootstrap_95ci_lower": ci_low,
            "bootstrap_95ci_upper": ci_high,
            "positive_image_count": int(
                np.sum(values > 0)
            ),
            "negative_image_count": int(
                np.sum(values < 0)
            ),
            "zero_image_count": int(
                np.sum(values == 0)
            ),
        })

    return results


# ------------------------------------------------------------
# 17. VISUALIZATION
# ------------------------------------------------------------

def save_overlay(
    image,
    contours,
    patient_id,
    output_dir,
):

    # Display-only normalization for the overlay.
    low, high = np.percentile(
        image,
        [0.5, 99.5],
    )

    display = np.clip(
        (image - low) / max(high - low, 1e-6) * 255,
        0,
        255,
    ).astype(np.uint8)

    overlay = cv2.cvtColor(
        display,
        cv2.COLOR_GRAY2BGR,
    )

    colors = {
        "right lung": (0, 0, 255),
        "left lung": (0, 255, 0),
    }

    for side, contour in contours.items():

        points = np.rint(
            contour
        ).astype(np.int32)

        cv2.polylines(
            overlay,
            [points.reshape(-1, 1, 2)],
            isClosed=True,
            color=colors[side],
            thickness=3,
            lineType=cv2.LINE_AA,
        )

    path = output_dir / f"{patient_id}_fixed_2x_overlay.png"

    if not cv2.imwrite(str(path), overlay):
        raise IOError(f"Could not save overlay: {path}")


def save_offset_plot(
    image_region_df,
    output_dir,
):

    if image_region_df.empty:
        return

    for side in sorted(image_region_df["side"].unique()):

        subset = image_region_df[
            image_region_df["side"] == side
        ]

        regions = [
            "lateral",
            "diaphragmatic",
            "apical",
            "mediastinal",
        ]

        data = []

        labels = []

        for region in regions:

            values = subset.loc[
                subset["region"] == region,
                "transition_offset_px_median",
            ].dropna().to_numpy()

            if len(values):
                data.append(values)
                labels.append(region)

        if not data:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
        )

        ax.axhline(
            0,
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(
            f"V5 Native DICOM Transition Offsets â€” {side}"
        )

        ax.set_ylabel(
            "Transition offset from fixed Ã—2 contour (native px)"
        )

        ax.set_xlabel("Anatomical region")

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"v6_transition_offsets_{side.replace(' ', '_')}.png",
            dpi=160,
        )

        plt.close(fig)


# ------------------------------------------------------------
# 18. MAIN PROCESSING
# ------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    overlay_dir = OUTPUT_DIR / "overlays"

    overlay_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    all_profile_records = []
    all_case_records = []
    all_contours_for_overlay = {}

    failures = []

    for case_number, patient_id in enumerate(
        matched_ids,
        start=1,
    ):

        print(
            f"\n[{case_number}/{len(matched_ids)}] "
            f"{patient_id}"
        )

        try:

            pfs_path = pfs_files[patient_id]
            dicom_path = dicom_files[patient_id]

            contours_pfs = extract_lung_contours(
                pfs_path
            )

            image, ds, photometric = load_native_dicom(
                dicom_path
            )

            case_profile_records = []

            case_contours = {}

            for side in [
                "right lung",
                "left lung",
            ]:

                pfs_contour = contours_pfs[side][0]

                (
                    native_contour,
                    records,
                    sampled_count,
                ) = process_lung(
                    image,
                    patient_id,
                    side,
                    pfs_contour,
                )

                case_contours[side] = native_contour

                case_profile_records.extend(records)

                print(
                    f"  {side}: sampled={sampled_count}, "
                    f"valid={len(records)}"
                )

            if not case_profile_records:
                raise RuntimeError(
                    "No valid boundary profiles for either lung"
                )

            all_profile_records.extend(
                case_profile_records
            )

            all_contours_for_overlay[patient_id] = (
                image,
                case_contours,
            )

            all_case_records.append({
                "patient_id": patient_id,
                "dicom_filename": dicom_path.name,
                "pfs_filename": pfs_path.name,
                "dicom_rows": int(ds.Rows),
                "dicom_columns": int(ds.Columns),
                "photometric_interpretation": photometric,
                "right_lung_profiles": sum(
                    r["side"] == "right lung"
                    for r in case_profile_records
                ),
                "left_lung_profiles": sum(
                    r["side"] == "left lung"
                    for r in case_profile_records
                ),
                "total_valid_profiles": len(
                    case_profile_records
                ),
                "status": "PASS",
                "error": "",
            })

            print(
                f"  PASS | total profiles: "
                f"{len(case_profile_records)}"
            )

            if patient_id in OVERLAY_CASES:
                save_overlay(
                    image,
                    case_contours,
                    patient_id,
                    overlay_dir,
                )

        except Exception as exc:

            failures.append({
                "patient_id": patient_id,
                "error": str(exc),
            })

            all_case_records.append({
                "patient_id": patient_id,
                "dicom_filename": dicom_files[patient_id].name,
                "pfs_filename": pfs_files[patient_id].name,
                "dicom_rows": np.nan,
                "dicom_columns": np.nan,
                "photometric_interpretation": "",
                "right_lung_profiles": 0,
                "left_lung_profiles": 0,
                "total_valid_profiles": 0,
                "status": "FAIL",
                "error": str(exc),
            })

            print(
                f"  FAIL | {exc}"
            )

    # --------------------------------------------------------
    # 19. SAVE PROFILE-LEVEL AND CASE-LEVEL RESULTS
    # --------------------------------------------------------

    profile_df = pd.DataFrame(
        all_profile_records
    )

    case_df = pd.DataFrame(
        all_case_records
    )

    case_df.to_csv(
        OUTPUT_DIR / "v6_per_case_results.csv",
        index=False,
    )

    pd.DataFrame(failures).to_csv(
        OUTPUT_DIR / "v6_failures.csv",
        index=False,
    )

    if profile_df.empty:
        raise RuntimeError(
            "No profile data were generated. "
            "Inspect v6_failures.csv."
        )

    profile_df.to_csv(
        OUTPUT_DIR / "v6_profile_measurements.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 20. IMAGE-REGION SUMMARIES
    # --------------------------------------------------------

    image_region_rows, profile_summary_rows = (
        summarize_profiles(profile_df)
    )

    image_region_df = pd.DataFrame(
        image_region_rows
    )

    profile_summary_df = pd.DataFrame(
        profile_summary_rows
    )

    image_region_df.to_csv(
        OUTPUT_DIR / "v6_per_image_region_metrics.csv",
        index=False,
    )

    profile_summary_df.to_csv(
        OUTPUT_DIR / "v6_mean_profiles_per_image_region.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 21. POPULATION-LEVEL STATISTICS
    # --------------------------------------------------------

    population_rows = calculate_population_statistics(
        image_region_df
    )

    population_df = pd.DataFrame(
        population_rows
    )

    population_df.to_csv(
        OUTPUT_DIR / "v6_alignment_statistics.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 22. PLOTS
    # --------------------------------------------------------

    save_offset_plot(
        image_region_df,
        OUTPUT_DIR,
    )

    # --------------------------------------------------------
    # 23. FINAL SUMMARY
    # --------------------------------------------------------

    successful = int(
        (case_df["status"] == "PASS").sum()
    )

    failed = int(
        (case_df["status"] == "FAIL").sum()
    )

    print("\n" + "=" * 76)
    print("V5 NATIVE DICOM BOUNDARY PROFILE SUMMARY")
    print("=" * 76)

    print("Matched cases:", len(matched_ids))
    print("Successful cases:", successful)
    print("Failed cases:", failed)
    print("Total valid profiles:", len(profile_df))

    print("\nProfiles by side:")
    print(
        profile_df.groupby("side").size().to_string()
    )

    print("\nProfiles by anatomical region:")
    print(
        profile_df.groupby("region").size().to_string()
    )

    print("\nPopulation-level transition statistics:")

    if not population_df.empty:
        print(
            population_df.to_string(index=False)
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(" ", path.name)

    print("\nOriginal DICOM files, PFS annotations,")
    print("existing diagnostic results and model checkpoints")
    print("were not modified.")

    if failed:
        print(
            "\nWARNING: Some cases failed. "
            "Review v6_failures.csv before interpreting "
            "the cohort results."
        )


if __name__ == "__main__":
    main()
