
from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# INDEPENDENT LUNG-BOUNDARY INTENSITY PROFILE ANALYSIS V2
#
# Purpose:
# Characterize grayscale intensity transitions perpendicular
# to independently annotated lung boundaries.
#
# Datasets:
#   JSRT: 247 images, PFS-derived masks
#   Internal test: 107 images
#       Montgomery: 22
#       Shenzhen: 85
#
# This analysis:
#   - Uses reference masks ONLY to locate lung boundaries.
#   - Does NOT use V4 candidate detection.
#   - Does NOT use segmentation predictions.
#   - Does NOT load or modify model checkpoints.
#   - Does NOT modify original images or masks.
#
# Profile orientation:
#   Negative offsets = inside lung
#   Positive offsets = outside lung
#
# Outputs:
#   boundary_profile_measurements.csv
#   per_image_boundary_profile_summary.csv
#   dataset_boundary_profile_summary.csv
#   dataset_mean_raw_profiles.png
#   dataset_mean_normalized_profiles.png
#   individual_profiles/
#
# Existing results are protected.
# ============================================================


# ------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

JSRT_MANIFEST = (
    ROOT / "data" / "splits" / "jsrt_external_pfs.csv"
)

INTERNAL_MANIFEST = (
    ROOT / "data" / "splits" / "test_internal_split.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "jsrt_diagnostics"
    / "independent_boundary_profiles_v2"
)

INDIVIDUAL_DIR = OUTPUT_DIR / "individual_profiles"

# Profile sampling.
PROFILE_HALF_WIDTH = 8.0
PROFILE_STEP = 0.5

OFFSETS = np.arange(
    -PROFILE_HALF_WIDTH,
    PROFILE_HALF_WIDTH + PROFILE_STEP / 2,
    PROFILE_STEP,
    dtype=np.float64,
)

# Sample approximately one contour point every 5 pixels.
CONTOUR_SAMPLE_SPACING = 5.0

# Ignore very small connected components.
MIN_COMPONENT_AREA = 500

# Number of pixels used to determine outward normal.
NORMAL_TEST_DISTANCE = 2.0

# Require sufficient local contrast for transition-width analysis.
MIN_LOCAL_CONTRAST = 5.0

# Plot individual examples for each dataset.
MAX_INDIVIDUAL_PLOTS_PER_SOURCE = 5

EXPECTED_SOURCES = [
    "Montgomery",
    "Shenzhen",
    "JSRT",
]


# ------------------------------------------------------------
# 2. VALIDATE INPUTS AND OUTPUT PROTECTION
# ------------------------------------------------------------

if OUTPUT_DIR.exists():
    raise FileExistsError(
        "\nOutput directory already exists:\n"
        f"{OUTPUT_DIR}\n\n"
        "Stopping to protect existing results. "
        "Use a new output directory for another run."
    )

if not JSRT_MANIFEST.exists():
    raise FileNotFoundError(
        f"JSRT manifest not found:\n{JSRT_MANIFEST}"
    )

if not INTERNAL_MANIFEST.exists():
    raise FileNotFoundError(
        f"Internal test manifest not found:\n"
        f"{INTERNAL_MANIFEST}"
    )


# ------------------------------------------------------------
# 3. LOAD AND STANDARDIZE MANIFESTS
# ------------------------------------------------------------

def resolve_path(value):
    """Resolve a manifest path relative to the project root."""

    path = Path(str(value))

    if path.is_absolute():
        return path

    return (ROOT / path).resolve()


def load_manifest(path, forced_source=None):

    df = pd.read_csv(path)

    required = {"image_path", "mask_path"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest {path.name} is missing columns: "
            f"{sorted(missing)}"
        )

    df = df.copy()

    if forced_source is not None:
        df["source"] = forced_source

    elif "source" not in df.columns:
        raise ValueError(
            f"Manifest {path.name} has no source column."
        )

    df["source"] = (
        df["source"].astype(str).str.strip()
    )

    if "patient_id" not in df.columns:
        df["patient_id"] = (
            df["image_path"]
            .astype(str)
            .map(lambda x: Path(x).stem)
        )

    df["patient_id"] = (
        df["patient_id"].astype(str).str.strip()
    )

    df["image_path"] = (
        df["image_path"].astype(str)
    )

    df["mask_path"] = (
        df["mask_path"].astype(str)
    )

    if df[["image_path", "mask_path"]].isna().any().any():
        raise ValueError(
            f"Missing image or mask paths in {path.name}"
        )

    df["manifest_name"] = path.name

    return df


jsrt_df = load_manifest(
    JSRT_MANIFEST,
    forced_source="JSRT",
)

internal_df = load_manifest(
    INTERNAL_MANIFEST,
)

manifest = pd.concat(
    [internal_df, jsrt_df],
    ignore_index=True,
)

manifest["source"] = (
    manifest["source"].astype(str).str.strip()
)

unexpected = (
    set(manifest["source"].unique())
    - set(EXPECTED_SOURCES)
)

if unexpected:
    raise ValueError(
        f"Unexpected dataset sources: {unexpected}"
    )

if manifest.duplicated(
    subset=["source", "patient_id", "image_path"]
).any():
    raise ValueError(
        "Duplicate image records found in combined manifest."
    )

print("=" * 76)
print("INDEPENDENT LUNG-BOUNDARY INTENSITY PROFILE ANALYSIS V2")
print("=" * 76)

print("\nManifest counts:")
print(manifest.groupby("source").size().to_string())

expected_counts = {
    "JSRT": 247,
    "Montgomery": 22,
    "Shenzhen": 85,
}

for source, expected in expected_counts.items():

    actual = int(
        (manifest["source"] == source).sum()
    )

    if actual != expected:
        raise ValueError(
            f"{source}: expected {expected} images, "
            f"but found {actual}. Stopping."
        )


# ------------------------------------------------------------
# 4. IMAGE AND MASK LOADING
# ------------------------------------------------------------

def load_grayscale_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not load image:\n{path}"
        )

    return image.astype(np.float32)


def load_binary_mask(path, target_shape):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        raise FileNotFoundError(
            f"Could not load mask:\n{path}"
        )

    if mask.shape != target_shape:

        mask = cv2.resize(
            mask,
            (target_shape[1], target_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    binary = (mask > 0).astype(np.uint8)

    return binary


# ------------------------------------------------------------
# 5. BILINEAR INTENSITY SAMPLING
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


def nearest_mask_value(mask, x, y):

    height, width = mask.shape

    xi = int(round(x))
    yi = int(round(y))

    if (
        xi < 0
        or yi < 0
        or xi >= width
        or yi >= height
    ):
        return None

    return int(mask[yi, xi])


# ------------------------------------------------------------
# 6. EXTRACT LUNG CONTOURS
# ------------------------------------------------------------

def extract_lung_contours(mask):

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    valid = []

    for contour in contours:

        area = float(
            cv2.contourArea(contour)
        )

        if area < MIN_COMPONENT_AREA:
            continue

        valid.append(contour[:, 0, :].astype(np.float64))

    return valid


# ------------------------------------------------------------
# 7. SAMPLE CONTOUR POINTS BY APPROXIMATE ARC LENGTH
# ------------------------------------------------------------

def sample_contour_indices(contour):

    count = len(contour)

    if count < 10:
        return []

    next_points = np.roll(
        contour,
        -1,
        axis=0,
    )

    segment_lengths = np.linalg.norm(
        next_points - contour,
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
        0,
        perimeter,
        CONTOUR_SAMPLE_SPACING,
    )

    indices = np.searchsorted(
        cumulative[:-1],
        distances,
        side="right",
    )

    indices = np.clip(
        indices,
        0,
        count - 1,
    )

    return np.unique(indices).tolist()


# ------------------------------------------------------------
# 8. ESTIMATE OUTWARD NORMAL
# ------------------------------------------------------------

def estimate_outward_normal(mask, contour, index):

    count = len(contour)

    # Use a wider local neighborhood to estimate tangent.
    before = contour[
        (index - 3) % count
    ]

    after = contour[
        (index + 3) % count
    ]

    tangent = after - before

    length = float(
        np.linalg.norm(tangent)
    )

    if length < 1e-8:
        return None

    tangent = tangent / length

    # Perpendicular vector.
    normal = np.array(
        [-tangent[1], tangent[0]],
        dtype=np.float64,
    )

    x, y = contour[index]

    distance = NORMAL_TEST_DISTANCE

    plus_value = nearest_mask_value(
        mask,
        x + distance * normal[0],
        y + distance * normal[1],
    )

    minus_value = nearest_mask_value(
        mask,
        x - distance * normal[0],
        y - distance * normal[1],
    )

    if plus_value is None or minus_value is None:
        return None

    # The outward direction must lead outside the mask.
    if plus_value == 0 and minus_value > 0:
        return normal

    if minus_value == 0 and plus_value > 0:
        return -normal

    # Ambiguous local geometry.
    return None


# ------------------------------------------------------------
# 9. SAMPLE INTENSITY PROFILE PERPENDICULAR TO BOUNDARY
# ------------------------------------------------------------

def sample_boundary_profile(image, mask, contour, index):

    boundary_x, boundary_y = contour[index]

    outward_normal = estimate_outward_normal(
        mask,
        contour,
        index,
    )

    if outward_normal is None:
        return None

    profile = []

    for offset in OFFSETS:

        # Negative offset: inside lung.
        # Positive offset: outside lung.
        x = (
            boundary_x
            + offset * outward_normal[0]
        )

        y = (
            boundary_y
            + offset * outward_normal[1]
        )

        value = bilinear_sample(
            image,
            x,
            y,
        )

        if value is None:
            return None

        profile.append(value)

    profile = np.asarray(
        profile,
        dtype=np.float64,
    )

    # Local baselines.
    inside_values = profile[
        (OFFSETS >= -8.0)
        & (OFFSETS <= -5.0)
    ]

    outside_values = profile[
        (OFFSETS >= 5.0)
        & (OFFSETS <= 8.0)
    ]

    inside_mean = float(
        inside_values.mean()
    )

    outside_mean = float(
        outside_values.mean()
    )

    contrast = outside_mean - inside_mean

    absolute_contrast = abs(contrast)

    # Derivative per pixel.
    gradient = np.gradient(
        profile,
        PROFILE_STEP,
    )

    central_region = (
        (OFFSETS >= -3.0)
        & (OFFSETS <= 3.0)
    )

    central_gradient = gradient[
        central_region
    ]

    maximum_absolute_gradient = float(
        np.max(np.abs(central_gradient))
    )

    mean_absolute_gradient = float(
        np.mean(np.abs(central_gradient))
    )

    # Local linear baseline between the two outer regions.
    baseline = (
        inside_mean
        + (OFFSETS + PROFILE_HALF_WIDTH)
        / (2.0 * PROFILE_HALF_WIDTH)
        * (outside_mean - inside_mean)
    )

    residual = profile - baseline

    dark_undershoot = float(
        max(0.0, -np.min(residual))
    )

    bright_overshoot = float(
        max(0.0, np.max(residual))
    )

    # Normalize relative to local inside/outside contrast.
    if absolute_contrast >= MIN_LOCAL_CONTRAST:

        normalized_profile = (
            profile - inside_mean
        ) / contrast

        # Transition width: first 10% and 90% crossings.
        # This is a diagnostic width, not a fitted edge model.
        transition_width = np.nan

        crossing_10 = np.where(
            normalized_profile >= 0.10
        )[0]

        crossing_90 = np.where(
            normalized_profile >= 0.90
        )[0]

        if (
            len(crossing_10) > 0
            and len(crossing_90) > 0
        ):

            index_10 = int(crossing_10[0])
            index_90 = int(crossing_90[0])

            if index_90 >= index_10:

                transition_width = float(
                    OFFSETS[index_90]
                    - OFFSETS[index_10]
                )

        normalized_valid = True

    else:

        normalized_profile = np.full_like(
            profile,
            np.nan,
        )

        transition_width = np.nan
        normalized_valid = False

    return {
        "boundary_x": float(boundary_x),
        "boundary_y": float(boundary_y),
        "normal_x": float(outward_normal[0]),
        "normal_y": float(outward_normal[1]),
        "inside_mean": inside_mean,
        "outside_mean": outside_mean,
        "signed_local_contrast": contrast,
        "absolute_local_contrast": absolute_contrast,
        "maximum_absolute_gradient": maximum_absolute_gradient,
        "mean_absolute_gradient": mean_absolute_gradient,
        "dark_undershoot": dark_undershoot,
        "bright_overshoot": bright_overshoot,
        "transition_width_10_90_px": transition_width,
        "normalized_profile_valid": normalized_valid,
        "raw_profile": profile,
        "normalized_profile": normalized_profile,
    }


# ------------------------------------------------------------
# 10. PROFILE COLUMN NAMES
# ------------------------------------------------------------

def raw_profile_column(offset):

    return (
        f"raw_{offset:+.1f}"
        .replace(".", "_")
        .replace("+", "p")
        .replace("-", "m")
    )


def normalized_profile_column(offset):

    return (
        f"norm_{offset:+.1f}"
        .replace(".", "_")
        .replace("+", "p")
        .replace("-", "m")
    )


RAW_COLUMNS = [
    raw_profile_column(offset)
    for offset in OFFSETS
]

NORMALIZED_COLUMNS = [
    normalized_profile_column(offset)
    for offset in OFFSETS
]


# ------------------------------------------------------------
# 11. PROCESS DATASETS
# ------------------------------------------------------------

all_boundary_records = []
image_summary_records = []

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False,
)

INDIVIDUAL_DIR.mkdir(
    parents=True,
    exist_ok=False,
)

for case_number, (_, row) in enumerate(
    manifest.iterrows(),
    start=1,
):

    source = str(row["source"])
    patient_id = str(row["patient_id"])

    image_path = resolve_path(
        row["image_path"]
    )

    mask_path = resolve_path(
        row["mask_path"]
    )

    print(
        f"\n[{case_number}/{len(manifest)}] "
        f"{source} | {patient_id}"
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Mask not found:\n{mask_path}"
        )

    image = load_grayscale_image(
        image_path
    )

    mask = load_binary_mask(
        mask_path,
        image.shape,
    )

    contours = extract_lung_contours(mask)

    if len(contours) == 0:
        raise RuntimeError(
            f"No valid lung contours found for {patient_id}"
        )

    image_records = []

    total_contour_points = 0
    valid_profiles = 0

    for component_index, contour in enumerate(
        contours,
        start=1,
    ):

        indices = sample_contour_indices(
            contour
        )

        total_contour_points += len(indices)

        for point_index in indices:

            measurement = sample_boundary_profile(
                image,
                mask,
                contour,
                point_index,
            )

            if measurement is None:
                continue

            valid_profiles += 1

            record = {
                "source": source,
                "patient_id": patient_id,
                "image_filename": image_path.name,
                "component_index": component_index,
                "contour_point_index": point_index,
                "boundary_x": measurement["boundary_x"],
                "boundary_y": measurement["boundary_y"],
                "normal_x": measurement["normal_x"],
                "normal_y": measurement["normal_y"],
                "inside_mean": measurement["inside_mean"],
                "outside_mean": measurement["outside_mean"],
                "signed_local_contrast": measurement[
                    "signed_local_contrast"
                ],
                "absolute_local_contrast": measurement[
                    "absolute_local_contrast"
                ],
                "maximum_absolute_gradient": measurement[
                    "maximum_absolute_gradient"
                ],
                "mean_absolute_gradient": measurement[
                    "mean_absolute_gradient"
                ],
                "dark_undershoot": measurement[
                    "dark_undershoot"
                ],
                "bright_overshoot": measurement[
                    "bright_overshoot"
                ],
                "transition_width_10_90_px": measurement[
                    "transition_width_10_90_px"
                ],
                "normalized_profile_valid": measurement[
                    "normalized_profile_valid"
                ],
            }

            for column, value in zip(
                RAW_COLUMNS,
                measurement["raw_profile"],
            ):
                record[column] = float(value)

            for column, value in zip(
                NORMALIZED_COLUMNS,
                measurement["normalized_profile"],
            ):
                record[column] = float(value)

            image_records.append(record)

    if not image_records:
        warnings.warn(
            f"No valid boundary profiles for {patient_id}"
        )
        continue

    image_pair_df = pd.DataFrame(
        image_records
    )

    all_boundary_records.extend(
        image_records
    )

    # --------------------------------------------------------
    # IMAGE-LEVEL SUMMARY
    # --------------------------------------------------------

    image_summary = {
        "source": source,
        "patient_id": patient_id,
        "image_filename": image_path.name,
        "number_of_lung_components": len(contours),
        "sampled_contour_points": total_contour_points,
        "valid_boundary_profiles": valid_profiles,
        "valid_profile_fraction": (
            valid_profiles / total_contour_points
            if total_contour_points > 0
            else np.nan
        ),
        "normalized_valid_profiles": int(
            image_pair_df["normalized_profile_valid"].sum()
        ),
    }

    metrics = [
        "inside_mean",
        "outside_mean",
        "signed_local_contrast",
        "absolute_local_contrast",
        "maximum_absolute_gradient",
        "mean_absolute_gradient",
        "dark_undershoot",
        "bright_overshoot",
        "transition_width_10_90_px",
    ]

    for metric in metrics:

        image_summary[f"{metric}_mean"] = float(
            image_pair_df[metric].mean()
        )

        image_summary[f"{metric}_median"] = float(
            image_pair_df[metric].median()
        )

    # Equal-weight boundary profiles within each image.
    raw_average = (
        image_pair_df[RAW_COLUMNS]
        .mean(axis=0)
        .to_numpy(dtype=float)
    )

    normalized_average = (
        image_pair_df[NORMALIZED_COLUMNS]
        .mean(axis=0)
        .to_numpy(dtype=float)
    )

    for column, value in zip(
        RAW_COLUMNS,
        raw_average,
    ):
        image_summary[f"mean_{column}"] = float(value)

    for column, value in zip(
        NORMALIZED_COLUMNS,
        normalized_average,
    ):
        image_summary[f"mean_{column}"] = float(value)

    image_summary_records.append(
        image_summary
    )

    # --------------------------------------------------------
    # SAVE SELECTED INDIVIDUAL PROFILE PLOTS
    # --------------------------------------------------------

    source_count = sum(
        1
        for item in image_summary_records
        if item["source"] == source
    )

    if source_count <= MAX_INDIVIDUAL_PLOTS_PER_SOURCE:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for profile_index in range(
            len(image_pair_df)
        ):

            values = image_pair_df.iloc[
                profile_index
            ][RAW_COLUMNS].to_numpy(dtype=float)

            ax.plot(
                OFFSETS,
                values,
                alpha=0.08,
                linewidth=0.6,
            )

        ax.plot(
            OFFSETS,
            raw_average,
            linewidth=2.2,
            label="Image mean",
        )

        ax.axvline(
            0,
            linestyle="--",
            linewidth=0.8,
        )

        ax.set_xlabel(
            "Distance from lung boundary (pixels)"
        )

        ax.set_ylabel(
            "Original grayscale intensity (0–255)"
        )

        ax.set_title(
            f"{source} | {patient_id}\n"
            f"Valid profiles: {valid_profiles}"
        )

        ax.legend()
        ax.grid(alpha=0.2)

        safe_name = (
            f"{source}_{patient_id}"
            .replace("/", "_")
            .replace("\\", "_")
        )

        fig.tight_layout()

        fig.savefig(
            INDIVIDUAL_DIR / f"{safe_name}_raw.png",
            dpi=170,
        )

        plt.close(fig)

    print(
        f"Components: {len(contours)} | "
        f"Sampled points: {total_contour_points} | "
        f"Valid profiles: {valid_profiles}"
    )


# ------------------------------------------------------------
# 12. SAVE PROFILE-LEVEL AND IMAGE-LEVEL RESULTS
# ------------------------------------------------------------

if not all_boundary_records:
    raise RuntimeError(
        "No boundary profiles were generated."
    )

boundary_df = pd.DataFrame(
    all_boundary_records
)

image_df = pd.DataFrame(
    image_summary_records
)

if image_df.empty:
    raise RuntimeError(
        "No image-level summaries were generated."
    )

boundary_csv = (
    OUTPUT_DIR / "boundary_profile_measurements.csv"
)

image_csv = (
    OUTPUT_DIR / "per_image_boundary_profile_summary.csv"
)

boundary_df.to_csv(
    boundary_csv,
    index=False,
)

image_df.to_csv(
    image_csv,
    index=False,
)


# ------------------------------------------------------------
# 13. DATASET-LEVEL SUMMARY
# ------------------------------------------------------------

summary_metrics = [
    "absolute_local_contrast_mean",
    "maximum_absolute_gradient_mean",
    "mean_absolute_gradient_mean",
    "dark_undershoot_mean",
    "bright_overshoot_mean",
    "transition_width_10_90_px_mean",
]

summary_rows = []

for source in EXPECTED_SOURCES:

    subset = image_df[
        image_df["source"] == source
    ].copy()

    if subset.empty:
        continue

    record = {
        "source": source,
        "number_of_images": len(subset),
        "total_valid_boundary_profiles": int(
            subset["valid_boundary_profiles"].sum()
        ),
        "mean_valid_profiles_per_image": float(
            subset["valid_boundary_profiles"].mean()
        ),
    }

    for metric in summary_metrics:

        record[f"{metric}_dataset_mean"] = float(
            subset[metric].mean()
        )

        record[f"{metric}_between_image_std"] = float(
            subset[metric].std()
        )

    summary_rows.append(record)


dataset_summary = pd.DataFrame(
    summary_rows
)

summary_csv = (
    OUTPUT_DIR / "dataset_boundary_profile_summary.csv"
)

dataset_summary.to_csv(
    summary_csv,
    index=False,
)


# ------------------------------------------------------------
# 14. DATASET MEAN RAW PROFILES
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for source in EXPECTED_SOURCES:

    subset = image_df[
        image_df["source"] == source
    ]

    if subset.empty:
        continue

    profiles = subset[
        [f"mean_{column}" for column in RAW_COLUMNS]
    ].to_numpy(dtype=float)

    mean_profile = np.nanmean(
        profiles,
        axis=0,
    )

    std_profile = np.nanstd(
        profiles,
        axis=0,
        ddof=1,
    ) if len(profiles) > 1 else np.zeros_like(mean_profile)

    ax.plot(
        OFFSETS,
        mean_profile,
        linewidth=2,
        label=f"{source} (n={len(subset)} images)",
    )

    ax.fill_between(
        OFFSETS,
        mean_profile - std_profile,
        mean_profile + std_profile,
        alpha=0.15,
    )

ax.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
)

ax.set_xlabel(
    "Distance from lung boundary (pixels)"
)

ax.set_ylabel(
    "Original grayscale intensity (0–255)"
)

ax.set_title(
    "Independent Lung-Boundary Mean Raw Intensity Profiles"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

raw_plot = (
    OUTPUT_DIR / "dataset_mean_raw_profiles.png"
)

fig.savefig(
    raw_plot,
    dpi=220,
)

plt.close(fig)


# ------------------------------------------------------------
# 15. DATASET MEAN LOCALLY NORMALIZED PROFILES
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for source in EXPECTED_SOURCES:

    subset = image_df[
        image_df["source"] == source
    ]

    if subset.empty:
        continue

    profiles = subset[
        [f"mean_{column}" for column in NORMALIZED_COLUMNS]
    ].to_numpy(dtype=float)

    mean_profile = np.nanmean(
        profiles,
        axis=0,
    )

    std_profile = np.nanstd(
        profiles,
        axis=0,
        ddof=1,
    ) if len(profiles) > 1 else np.zeros_like(mean_profile)

    ax.plot(
        OFFSETS,
        mean_profile,
        linewidth=2,
        label=f"{source} (n={len(subset)} images)",
    )

    ax.fill_between(
        OFFSETS,
        mean_profile - std_profile,
        mean_profile + std_profile,
        alpha=0.15,
    )

ax.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
)

ax.axhline(
    0,
    linestyle=":",
    linewidth=0.7,
)

ax.axhline(
    1,
    linestyle=":",
    linewidth=0.7,
)

ax.set_xlabel(
    "Distance from lung boundary (pixels)"
)

ax.set_ylabel(
    "Locally normalized intensity"
)

ax.set_title(
    "Independent Lung-Boundary Mean Normalized Profiles"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

normalized_plot = (
    OUTPUT_DIR / "dataset_mean_normalized_profiles.png"
)

fig.savefig(
    normalized_plot,
    dpi=220,
)

plt.close(fig)


# ------------------------------------------------------------
# 16. FINAL REPORT
# ------------------------------------------------------------

print("\n" + "=" * 76)
print("INDEPENDENT BOUNDARY PROFILE ANALYSIS COMPLETED")
print("=" * 76)

print("\nProcessed images:", len(image_df))
print("Total boundary profiles:", len(boundary_df))

print("\nImages by source:")
print(
    image_df.groupby("source").size().to_string()
)

print("\nDataset-level summary:")
print(
    dataset_summary.to_string(index=False)
)

print("\nSaved files:")
print(boundary_csv)
print(image_csv)
print(summary_csv)
print(raw_plot)
print(normalized_plot)
print(INDIVIDUAL_DIR)

print(
    "\nOriginal images, masks, checkpoints, "
    "and previous diagnostic outputs were not modified."
)

print(
    "\nIMPORTANT INTERPRETATION NOTES:"
)

print(
    "1. Reference masks define the anatomical boundary "
    "locations; they are not used for model predictions."
)

print(
    "2. Boundary profiles are sampled approximately every "
    f"{CONTOUR_SAMPLE_SPACING} pixels."
)

print(
    "3. Profiles are aggregated within images. "
    "Do not treat boundary points as independent patients."
)

print(
    "4. The 10-90% transition width is a diagnostic estimate "
    "and can be unreliable for non-monotonic profiles."
)

print(
    "5. This experiment characterizes boundary appearance. "
    "It does not establish the cause of any observed pattern."
)
