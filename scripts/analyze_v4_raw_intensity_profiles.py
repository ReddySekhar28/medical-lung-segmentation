
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# RAW INTENSITY PROFILE ANALYSIS V1
#
# Purpose:
# Compare raw grayscale intensity profiles across V4 accepted
# dark-bright candidate pairs in JSRT, Montgomery and Shenzhen.
#
# Uses:
#   - Existing V4 detector from visualization V3
#   - Existing 10 selected visualization cases
#   - Original grayscale X-ray images only
#
# Does NOT use:
#   - Ground-truth masks for profile selection
#   - Segmentation predictions
#   - Model checkpoints
#   - Inpainting or image modification
#
# Outputs:
#   pair_profile_measurements.csv
#   per_image_profile_summary.csv
#   dataset_profile_summary.csv
#   dataset_mean_profiles.png
#   individual_profiles/
#
# Existing results are protected.
# ============================================================


# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = ROOT / "scripts"

VISUALIZATION_DIR = (
    ROOT / "results"
    / "jsrt_diagnostics"
    / "v4_boundary_visualization_v3"
)

SELECTED_CASES_CSV = (
    VISUALIZATION_DIR / "selected_visualization_cases.csv"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "jsrt_diagnostics"
    / "raw_intensity_profiles_v1"
)

INDIVIDUAL_DIR = OUTPUT_DIR / "individual_profiles"

# Profile sampling settings.
PROFILE_HALF_WIDTH = 6
PROFILE_STEP = 0.5

# Number of offsets: -6 to +6, at 0.5-pixel intervals.
OFFSETS = np.arange(
    -PROFILE_HALF_WIDTH,
    PROFILE_HALF_WIDTH + PROFILE_STEP / 2,
    PROFILE_STEP,
)

EXPECTED_SOURCES = [
    "Montgomery",
    "Shenzhen",
    "JSRT",
]


# ------------------------------------------------------------
# 2. IMPORT EXACT EXISTING V4 IMPLEMENTATION
# ------------------------------------------------------------

sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from visualize_v4_boundary_localization_v3 import (
        detect_v4,
        load_image,
        resolve_path,
        bilinear_sample,
    )

except ImportError as error:
    raise ImportError(
        "Could not import the existing V4 visualization script.\n"
        "Expected file:\n"
        "scripts/visualize_v4_boundary_localization_v3.py\n"
        f"Original error: {error}"
    )


# ------------------------------------------------------------
# 3. PROTECT EXISTING OUTPUTS
# ------------------------------------------------------------

if OUTPUT_DIR.exists():
    raise FileExistsError(
        "\nOutput directory already exists:\n"
        f"{OUTPUT_DIR}\n\n"
        "Stopping to protect existing results. "
        "Choose a new output directory if a new run is needed."
    )

if not SELECTED_CASES_CSV.exists():
    raise FileNotFoundError(
        "Selected visualization cases not found:\n"
        f"{SELECTED_CASES_CSV}"
    )


# ------------------------------------------------------------
# 4. LOAD SELECTED CASES
# ------------------------------------------------------------

selected = pd.read_csv(SELECTED_CASES_CSV)

required_columns = {
    "source",
    "patient_id",
    "image_path",
    "selection",
}

missing = required_columns - set(selected.columns)

if missing:
    raise ValueError(
        f"Selected cases CSV missing columns: {sorted(missing)}"
    )

selected["source"] = (
    selected["source"].astype(str).str.strip()
)

selected["patient_id"] = (
    selected["patient_id"].astype(str).str.strip()
)

if selected["source"].isna().any():
    raise ValueError("Missing dataset source.")

if selected["image_path"].isna().any():
    raise ValueError("Missing image paths.")

for source in EXPECTED_SOURCES:
    count = int((selected["source"] == source).sum())

    if count == 0:
        raise ValueError(
            f"No selected cases found for {source}."
        )

print("=" * 72)
print("RAW INTENSITY PROFILE ANALYSIS V1")
print("=" * 72)

print("Selected cases:", len(selected))
print("\nCases by dataset:")
print(selected.groupby("source").size().to_string())


# ------------------------------------------------------------
# 5. SAMPLE A PROFILE ACROSS EACH ACCEPTED PAIR
# ------------------------------------------------------------

def sample_pair_profile(image, pair):

    dark_x = float(pair["dark_x"])
    dark_y = float(pair["dark_y"])

    bright_x = float(pair["bright_x"])
    bright_y = float(pair["bright_y"])

    dx = bright_x - dark_x
    dy = bright_y - dark_y

    separation = float(np.hypot(dx, dy))

    if separation < 1e-8:
        return None

    # Unit vector from dark candidate to bright candidate.
    direction_x = dx / separation
    direction_y = dy / separation

    # Profile origin is the midpoint between the pair endpoints.
    midpoint_x = (dark_x + bright_x) / 2.0
    midpoint_y = (dark_y + bright_y) / 2.0

    profile_values = []

    for offset in OFFSETS:

        x = midpoint_x + offset * direction_x
        y = midpoint_y + offset * direction_y

        # Avoid sampling outside the original image.
        if (
            x < 0
            or x >= image.shape[1] - 1
            or y < 0
            or y >= image.shape[0] - 1
        ):
            return None

        value = bilinear_sample(image, x, y)

        profile_values.append(float(value))

    profile = np.asarray(
        profile_values,
        dtype=np.float64,
    )

    # Original endpoint intensities.
    dark_intensity = bilinear_sample(
        image,
        dark_x,
        dark_y,
    )

    bright_intensity = bilinear_sample(
        image,
        bright_x,
        bright_y,
    )

    # Profile characteristics.
    gradient = np.diff(profile) / PROFILE_STEP

    outer_values = np.concatenate([
        profile[:4],
        profile[-4:],
    ])

    center_index = len(profile) // 2

    center_intensity = float(
        profile[center_index]
    )

    outer_mean = float(
        outer_values.mean()
    )

    dark_to_bright_contrast = float(
        bright_intensity - dark_intensity
    )

    profile_range = float(
        profile.max() - profile.min()
    )

    maximum_absolute_gradient = float(
        np.max(np.abs(gradient))
    )

    mean_absolute_gradient = float(
        np.mean(np.abs(gradient))
    )

    center_to_outer_difference = float(
        outer_mean - center_intensity
    )

    return {
        "dark_intensity": float(dark_intensity),
        "bright_intensity": float(bright_intensity),
        "dark_to_bright_contrast": dark_to_bright_contrast,
        "pair_separation_px": separation,
        "profile_center_intensity": center_intensity,
        "profile_outer_mean": outer_mean,
        "center_to_outer_difference": (
            center_to_outer_difference
        ),
        "profile_min": float(profile.min()),
        "profile_max": float(profile.max()),
        "profile_range": profile_range,
        "maximum_absolute_gradient": (
            maximum_absolute_gradient
        ),
        "mean_absolute_gradient": (
            mean_absolute_gradient
        ),
        "profile": profile,
    }


# ------------------------------------------------------------
# 6. PROCESS EVERY SELECTED IMAGE
# ------------------------------------------------------------

all_pair_records = []
image_profile_records = []

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False,
)

INDIVIDUAL_DIR.mkdir(
    parents=True,
    exist_ok=False,
)

for case_number, (_, row) in enumerate(
    selected.iterrows(),
    start=1,
):

    source = str(row["source"])
    patient_id = str(row["patient_id"])
    selection = str(row["selection"])

    image_path = resolve_path(row["image_path"])

    print(
        f"\n[{case_number}/{len(selected)}] "
        f"{source} | {patient_id} | {selection}"
    )

    # Load original image only.
    image = load_image(image_path)

    # V4 detector receives no ground-truth mask.
    detection = detect_v4(image)

    pairs = detection["pairs"]

    print(
        "V4 accepted pairs:",
        len(pairs),
    )

    image_pair_records = []

    for pair_index, pair in enumerate(
        pairs,
        start=1,
    ):

        measurement = sample_pair_profile(
            image,
            pair,
        )

        if measurement is None:
            continue

        record = {
            "source": source,
            "patient_id": patient_id,
            "selection": selection,
            "image_filename": image_path.name,
            "pair_index": pair_index,
            "dark_x": pair["dark_x"],
            "dark_y": pair["dark_y"],
            "bright_x": pair["bright_x"],
            "bright_y": pair["bright_y"],
            "pair_distance_px": pair["distance_px"],
            "angle_difference_degrees": (
                pair["angle_difference_degrees"]
            ),
            "pair_cost": pair["cost"],
        }

        for key, value in measurement.items():

            if key == "profile":
                for offset, intensity in zip(
                    OFFSETS,
                    value,
                ):
                    offset_name = (
                        f"profile_{offset:+.1f}".replace(
                            ".", "_"
                        )
                    )

                    record[offset_name] = float(intensity)

            else:
                record[key] = value

        all_pair_records.append(record)
        image_pair_records.append(record)

    if not image_pair_records:

        print(
            "WARNING: No valid pair profiles for this image."
        )

        continue

    pair_df = pd.DataFrame(image_pair_records)

    # Aggregate measurements within each image.
    image_summary = {
        "source": source,
        "patient_id": patient_id,
        "selection": selection,
        "image_filename": image_path.name,
        "accepted_pairs": len(pairs),
        "valid_profiles": len(pair_df),
        "valid_profile_fraction": (
            len(pair_df) / len(pairs)
            if len(pairs) > 0 else np.nan
        ),
    }

    numeric_metrics = [
        "dark_intensity",
        "bright_intensity",
        "dark_to_bright_contrast",
        "pair_separation_px",
        "profile_center_intensity",
        "profile_outer_mean",
        "center_to_outer_difference",
        "profile_range",
        "maximum_absolute_gradient",
        "mean_absolute_gradient",
    ]

    for metric in numeric_metrics:

        image_summary[f"{metric}_mean"] = float(
            pair_df[metric].mean()
        )

        image_summary[f"{metric}_median"] = float(
            pair_df[metric].median()
        )

    # Calculate one average profile per image.
    profile_columns = [
        f"profile_{offset:+.1f}".replace(".", "_")
        for offset in OFFSETS
    ]

    average_profile = (
        pair_df[profile_columns]
        .mean()
        .to_numpy(dtype=float)
    )

    for column, value in zip(
        profile_columns,
        average_profile,
    ):
        image_summary[f"mean_{column}"] = float(value)

    image_profile_records.append(image_summary)

    # Save individual image profile plot.
    fig, ax = plt.subplots(figsize=(9, 5))

    for profile_index in range(len(pair_df)):

        values = pair_df.iloc[
            profile_index
        ][profile_columns].to_numpy(dtype=float)

        ax.plot(
            OFFSETS,
            values,
            alpha=0.12,
            linewidth=0.6,
        )

    ax.plot(
        OFFSETS,
        average_profile,
        linewidth=2.2,
        label="Mean profile",
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Distance from pair midpoint (pixels)"
    )

    ax.set_ylabel(
        "Original grayscale intensity (0–255)"
    )

    ax.set_title(
        f"{source} | {patient_id}\n"
        f"Valid pair profiles: {len(pair_df)}"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    safe_name = (
        f"{source}_{patient_id}_{selection}"
        .replace("/", "_")
        .replace("\\", "_")
    )

    fig.tight_layout()

    fig.savefig(
        INDIVIDUAL_DIR / f"{safe_name}.png",
        dpi=180,
    )

    plt.close(fig)


# ------------------------------------------------------------
# 7. SAVE PAIR-LEVEL AND IMAGE-LEVEL RESULTS
# ------------------------------------------------------------

if not all_pair_records:
    raise RuntimeError(
        "No valid pair profiles were generated."
    )

pair_df = pd.DataFrame(all_pair_records)

image_df = pd.DataFrame(image_profile_records)

pair_csv = (
    OUTPUT_DIR / "pair_profile_measurements.csv"
)

image_csv = (
    OUTPUT_DIR / "per_image_profile_summary.csv"
)

pair_df.to_csv(
    pair_csv,
    index=False,
)

image_df.to_csv(
    image_csv,
    index=False,
)


# ------------------------------------------------------------
# 8. DATASET-LEVEL SUMMARY
# ------------------------------------------------------------

metrics = [
    "dark_to_bright_contrast_mean",
    "pair_separation_px_mean",
    "profile_range_mean",
    "maximum_absolute_gradient_mean",
    "mean_absolute_gradient_mean",
    "center_to_outer_difference_mean",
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
        "total_valid_profiles": int(
            subset["valid_profiles"].sum()
        ),
    }

    # Aggregate image-level means rather than treating
    # individual candidate pairs as independent images.
    for metric in metrics:

        record[f"{metric}_dataset_mean"] = float(
            subset[metric].mean()
        )

        record[f"{metric}_between_image_std"] = float(
            subset[metric].std()
        )

    summary_rows.append(record)


dataset_summary = pd.DataFrame(summary_rows)

summary_csv = (
    OUTPUT_DIR / "dataset_profile_summary.csv"
)

dataset_summary.to_csv(
    summary_csv,
    index=False,
)


# ------------------------------------------------------------
# 9. PLOT DATASET-LEVEL MEAN INTENSITY PROFILES
# ------------------------------------------------------------

profile_columns = [
    f"mean_profile_{offset:+.1f}".replace(".", "_")
    for offset in OFFSETS
]

fig, ax = plt.subplots(figsize=(10, 6))

for source in EXPECTED_SOURCES:

    subset = image_df[
        image_df["source"] == source
    ]

    if subset.empty:
        continue

    image_profiles = subset[
        profile_columns
    ].to_numpy(dtype=float)

    mean_profile = image_profiles.mean(axis=0)

    if len(image_profiles) > 1:
        std_profile = image_profiles.std(
            axis=0,
            ddof=1,
        )
    else:
        std_profile = np.zeros_like(mean_profile)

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
    "Distance from pair midpoint (pixels)"
)

ax.set_ylabel(
    "Original grayscale intensity (0–255)"
)

ax.set_title(
    "Mean V4 Pair-Centered Raw Intensity Profiles"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

profile_plot_path = (
    OUTPUT_DIR / "dataset_mean_profiles.png"
)

fig.savefig(
    profile_plot_path,
    dpi=220,
)

plt.close(fig)


# ------------------------------------------------------------
# 10. FINAL REPORT
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("RAW INTENSITY PROFILE ANALYSIS COMPLETED")
print("=" * 72)

print("Selected images:", len(selected))
print("Images with valid profiles:", len(image_df))
print("Total valid pair profiles:", len(pair_df))

print("\nDataset summary:")
print(dataset_summary.to_string(index=False))

print("\nSaved files:")
print(pair_csv)
print(image_csv)
print(summary_csv)
print(profile_plot_path)
print(INDIVIDUAL_DIR)

print(
    "\nOriginal images, masks, checkpoints and "
    "previous diagnostic outputs were not modified."
)

print(
    "\nIMPORTANT: Pair-level measurements are nested "
    "within images. Do not treat individual pairs as "
    "independent samples for statistical significance."
)
