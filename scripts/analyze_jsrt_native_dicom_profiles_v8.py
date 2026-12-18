
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# V8: PER-IMAGE PEAK GRADIENT DISTRIBUTIONS
# ============================================================

INPUT_CSV = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_mean_profiles_per_image_region.csv"
)

OUTPUT_DIR = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v8"
)

SEED = 42
BOOTSTRAP_ITERATIONS = 10000

# Exclude endpoints, where numerical differentiation is one-sided.
ANALYSIS_MIN_OFFSET = -14.0
ANALYSIS_MAX_OFFSET = 14.0

EXPECTED_N_OFFSETS = 121

PROFILE_PATTERN = re.compile(
    r"^profile_(m|p)(\d+)_(\d+)$"
)

SIDES = ["left lung", "right lung"]

REGIONS = [
    "apical",
    "diaphragmatic",
    "lateral",
    "mediastinal",
]


def parse_offset(column):
    match = PROFILE_PATTERN.match(column)

    if not match:
        return None

    sign, whole, fraction = match.groups()
    value = float(f"{whole}.{fraction}")

    return -value if sign == "m" else value


def bootstrap_median_ci(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_ITERATIONS, len(values))
    )

    boot_medians = np.median(values[indices], axis=1)

    lower, upper = np.percentile(
        boot_medians,
        [2.5, 97.5]
    )

    return lower, upper


def summarize_metric(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {}

    lower, upper = bootstrap_median_ci(values, rng)

    return {
        "n_images": len(values),
        "mean": np.mean(values),
        "std": np.std(values, ddof=1) if len(values) > 1 else np.nan,
        "median": np.median(values),
        "q25": np.percentile(values, 25),
        "q75": np.percentile(values, 75),
        "bootstrap_95ci_lower": lower,
        "bootstrap_95ci_upper": upper,
    }


def main():

    print("=" * 76)
    print("V8 PER-IMAGE PEAK GRADIENT ANALYSIS")
    print("=" * 76)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    df = pd.read_csv(INPUT_CSV)

    required = {
        "patient_id",
        "side",
        "region",
        "valid_profiles",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.duplicated(
        ["patient_id", "side", "region"]
    ).any():
        raise ValueError(
            "Duplicate image/side/region rows detected."
        )

    profile_columns = {}

    for column in df.columns:
        offset = parse_offset(column)

        if offset is not None:
            profile_columns[offset] = column

    offsets = np.array(sorted(profile_columns))

    expected_offsets = np.round(
        np.arange(-15, 15.0001, 0.25),
        2
    )

    if len(offsets) != EXPECTED_N_OFFSETS:
        raise ValueError(
            f"Expected 121 offsets; found {len(offsets)}"
        )

    if not np.allclose(offsets, expected_offsets):
        raise ValueError("Unexpected offset coordinates.")

    intensity = df[
        [profile_columns[x] for x in offsets]
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    # Require complete profiles for this analysis.
    complete = np.isfinite(intensity).all(axis=1)

    print(f"Input image-region rows: {len(df)}")
    print(f"Complete profiles: {complete.sum()}")
    print(f"Excluded incomplete profiles: {(~complete).sum()}")

    df = df.loc[complete].reset_index(drop=True)
    intensity = intensity[complete]

    # Calculate individual profile derivatives.
    gradients = np.gradient(
        intensity,
        offsets,
        axis=1
    )

    # Restrict analysis to interior offsets.
    valid_positions = (
        (offsets >= ANALYSIS_MIN_OFFSET) &
        (offsets <= ANALYSIS_MAX_OFFSET)
    )

    analysis_offsets = offsets[valid_positions]
    analysis_gradients = gradients[:, valid_positions]

    records = []

    for i, row in df.iterrows():

        individual_gradient = analysis_gradients[i]

        # Maximum positive gradient, not maximum absolute gradient.
        peak_index = int(
            np.argmax(individual_gradient)
        )

        peak_offset = analysis_offsets[peak_index]
        peak_gradient = individual_gradient[peak_index]

        # Also retain the strongest negative gradient.
        negative_index = int(
            np.argmin(individual_gradient)
        )

        records.append({
            "patient_id": row["patient_id"],
            "side": row["side"],
            "region": row["region"],
            "valid_profiles": row["valid_profiles"],
            "positive_peak_offset": peak_offset,
            "positive_peak_gradient": peak_gradient,
            "negative_peak_offset": analysis_offsets[negative_index],
            "negative_peak_gradient": individual_gradient[
                negative_index
            ],
        })

    per_image = pd.DataFrame(records)

    per_image.to_csv(
        OUTPUT_DIR / "v8_per_image_peak_gradients.csv",
        index=False
    )

    # Population-level summaries.
    summary_records = []

    for side in SIDES:
        for region in REGIONS:

            subset = per_image[
                (per_image["side"] == side) &
                (per_image["region"] == region)
            ]

            if len(subset) == 0:
                continue

            offset_stats = summarize_metric(
                subset["positive_peak_offset"],
                rng
            )

            magnitude_stats = summarize_metric(
                subset["positive_peak_gradient"],
                rng
            )

            summary_records.append({
                "side": side,
                "region": region,
                **{
                    f"peak_offset_{key}": value
                    for key, value in offset_stats.items()
                },
                **{
                    f"peak_gradient_{key}": value
                    for key, value in magnitude_stats.items()
                },
            })

    summary_df = pd.DataFrame(summary_records)

    summary_df.to_csv(
        OUTPUT_DIR / "v8_peak_gradient_summary.csv",
        index=False
    )

    # Plot individual-image peak offset distributions.
    fig, axes = plt.subplots(
        2, 4,
        figsize=(18, 9),
        sharey=True
    )

    for row_index, side in enumerate(SIDES):

        for col_index, region in enumerate(REGIONS):

            ax = axes[row_index, col_index]

            subset = per_image[
                (per_image["side"] == side) &
                (per_image["region"] == region)
            ]

            values = subset[
                "positive_peak_offset"
            ].to_numpy()

            ax.hist(
                values,
                bins=np.arange(-14.125, 14.376, 0.5),
                edgecolor="black",
                alpha=0.75
            )

            median = np.median(values)

            ax.axvline(
                median,
                color="red",
                linestyle="--",
                label=f"Median = {median:.2f}"
            )

            ax.axvline(
                0,
                color="black",
                linestyle=":"
            )

            ax.set_title(
                f"{side.title()} | {region.title()} (N={len(values)})"
            )

            ax.set_xlabel(
                "Individual peak-gradient offset (pixels)"
            )

            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

    axes[0, 0].set_ylabel("Number of images")
    axes[1, 0].set_ylabel("Number of images")

    fig.suptitle(
        "V8 Individual-Image Peak-Gradient Offset Distributions",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "v8_peak_offset_distributions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Plot peak-gradient magnitude distributions.
    fig, axes = plt.subplots(
        2, 4,
        figsize=(18, 9),
        sharey=False
    )

    for row_index, side in enumerate(SIDES):

        for col_index, region in enumerate(REGIONS):

            ax = axes[row_index, col_index]

            subset = per_image[
                (per_image["side"] == side) &
                (per_image["region"] == region)
            ]

            values = subset[
                "positive_peak_gradient"
            ].to_numpy()

            ax.hist(
                values,
                bins=20,
                edgecolor="black",
                alpha=0.75
            )

            ax.axvline(
                np.median(values),
                color="red",
                linestyle="--",
                label=f"Median = {np.median(values):.2f}"
            )

            ax.set_title(
                f"{side.title()} | {region.title()} (N={len(values)})"
            )

            ax.set_xlabel(
                "Peak gradient (DICOM units/pixel)"
            )

            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

    axes[0, 0].set_ylabel("Number of images")
    axes[1, 0].set_ylabel("Number of images")

    fig.suptitle(
        "V8 Individual-Image Peak-Gradient Magnitudes",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "v8_peak_gradient_magnitudes.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nV8 SUMMARY")
    print("-" * 76)

    display_columns = [
        "side",
        "region",
        "peak_offset_n_images",
        "peak_offset_median",
        "peak_offset_q25",
        "peak_offset_q75",
        "peak_offset_bootstrap_95ci_lower",
        "peak_offset_bootstrap_95ci_upper",
        "peak_gradient_median",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nFiles saved:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {path.name}")

    print("\nV8 ANALYSIS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
