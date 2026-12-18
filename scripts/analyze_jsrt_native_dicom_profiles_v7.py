
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# V7: BASELINE-CENTERED NATIVE DICOM POPULATION PROFILES
# ============================================================

INPUT_CSV = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_mean_profiles_per_image_region.csv"
)

OUTPUT_DIR = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v7"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILE_PATTERN = re.compile(r"^profile_(m|p)(\d+)_(\d+)$")

EXPECTED_OFFSETS = np.round(
    np.arange(-15.0, 15.0001, 0.25), 2
)

SIDES = ["left lung", "right lung"]

REGIONS = [
    "apical",
    "diaphragmatic",
    "lateral",
    "mediastinal",
]


def parse_profile_offset(column):
    match = PROFILE_PATTERN.match(column)

    if not match:
        return None

    sign, whole, fraction = match.groups()
    value = float(f"{whole}.{fraction}")

    return -value if sign == "m" else value


def main():
    print("=" * 72)
    print("V7 BASELINE-CENTERED NATIVE DICOM PROFILE ANALYSIS")
    print("=" * 72)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV}"
        )

    df = pd.read_csv(INPUT_CSV)

    required = {"patient_id", "side", "region", "valid_profiles"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    profile_columns = {}

    for column in df.columns:
        offset = parse_profile_offset(column)

        if offset is not None:
            profile_columns[offset] = column

    offsets = np.array(sorted(profile_columns))

    if len(offsets) != 121:
        raise ValueError(
            f"Expected 121 offsets, found {len(offsets)}"
        )

    if not np.allclose(offsets, EXPECTED_OFFSETS):
        raise ValueError("Unexpected profile offset coordinates.")

    if df.duplicated(
        ["patient_id", "side", "region"]
    ).any():
        raise ValueError(
            "Duplicate image/side/region rows detected."
        )

    # Convert original wide profiles into a numeric matrix.
    intensity = df[
        [profile_columns[x] for x in offsets]
    ].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=float
    )

    # Find the zero-offset profile value.
    zero_index = int(np.where(np.isclose(offsets, 0))[0][0])

    baseline = intensity[:, zero_index]

    if np.isnan(baseline).any():
        raise ValueError(
            "Missing zero-offset intensity values detected."
        )

    # Baseline-center each image/side/region independently.
    centered = intensity - baseline[:, None]

    # Convert back to long format.
    records = []

    for row_index, row in df.iterrows():
        for offset_index, offset in enumerate(offsets):
            value = centered[row_index, offset_index]

            records.append({
                "patient_id": row["patient_id"],
                "side": row["side"],
                "region": row["region"],
                "offset": offset,
                "delta_intensity": value,
            })

    centered_df = pd.DataFrame(records)

    centered_df.to_csv(
        OUTPUT_DIR / "v7_baseline_centered_profiles.csv",
        index=False
    )

    # Population summaries: independent image is the unit.
    summary = (
        centered_df
        .groupby(["side", "region", "offset"])
        ["delta_intensity"]
        .agg(
            independent_images_n="count",
            mean_delta_intensity="mean",
            std_delta_intensity="std",
            median_delta_intensity="median",
            q25_delta_intensity=lambda x: x.quantile(0.25),
            q75_delta_intensity=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "v7_population_centered_summary.csv",
        index=False
    )

    # Calculate derivative of the population mean profile.
    derivative_records = []

    for (side, region), group in summary.groupby(
        ["side", "region"]
    ):
        group = group.sort_values("offset")

        x = group["offset"].to_numpy()
        y = group["mean_delta_intensity"].to_numpy()

        derivative = np.gradient(y, x)

        for offset, gradient in zip(x, derivative):
            derivative_records.append({
                "side": side,
                "region": region,
                "offset": offset,
                "mean_gradient": gradient,
            })

    derivative_df = pd.DataFrame(derivative_records)

    derivative_df.to_csv(
        OUTPUT_DIR / "v7_population_mean_derivatives.csv",
        index=False
    )

    # Per-region peak gradient locations and magnitudes.
    peak_records = []

    for (side, region), group in derivative_df.groupby(
        ["side", "region"]
    ):
        group = group.sort_values("offset")

        # Exclude endpoints where numerical differentiation
        # uses one-sided differences.
        interior = group[
            (group["offset"] > -15) &
            (group["offset"] < 15)
        ].copy()

        peak_index = interior["mean_gradient"].abs().idxmax()
        peak = interior.loc[peak_index]

        peak_records.append({
            "side": side,
            "region": region,
            "peak_gradient_offset": peak["offset"],
            "peak_gradient": peak["mean_gradient"],
            "absolute_peak_gradient": abs(
                peak["mean_gradient"]
            ),
        })

    peaks_df = pd.DataFrame(peak_records)

    peaks_df.to_csv(
        OUTPUT_DIR / "v7_peak_gradient_summary.csv",
        index=False
    )

    # Plot baseline-centered profiles.
    for side in SIDES:
        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 10),
            sharex=True
        )

        axes = axes.flatten()

        for ax, region in zip(axes, REGIONS):
            subset = summary[
                (summary["side"] == side) &
                (summary["region"] == region)
            ].sort_values("offset")

            if len(subset) != 121:
                raise ValueError(
                    f"Unexpected point count: {side}, {region}"
                )

            x = subset["offset"].to_numpy()
            mean = subset["mean_delta_intensity"].to_numpy()
            std = subset["std_delta_intensity"].to_numpy()

            n = int(
                subset["independent_images_n"].min()
            )

            ax.plot(
                x,
                mean,
                linewidth=2,
                label="Mean baseline-centered intensity"
            )

            ax.fill_between(
                x,
                mean - std,
                mean + std,
                alpha=0.20,
                label="±1 SD"
            )

            ax.axvline(
                0,
                color="black",
                linestyle="--",
                linewidth=1
            )

            ax.axhline(
                0,
                color="gray",
                linestyle=":",
                linewidth=0.8
            )

            ax.set_title(
                f"{region.title()} (N={n})"
            )

            ax.set_ylabel("Intensity change from contour")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)

            ax.set_xticks(
                np.arange(-15, 16, 5)
            )

        for ax in axes:
            ax.set_xlabel(
                "Offset from contour (native DICOM pixels)"
            )

        fig.suptitle(
            f"V7 Baseline-Centered Native DICOM Profiles: {side.title()}",
            fontsize=14
        )

        fig.tight_layout()

        filename = (
            "v7_left_lung_centered_profiles.png"
            if side == "left lung"
            else "v7_right_lung_centered_profiles.png"
        )

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Plot population mean derivatives.
    for side in SIDES:
        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 10),
            sharex=True
        )

        axes = axes.flatten()

        for ax, region in zip(axes, REGIONS):
            subset = derivative_df[
                (derivative_df["side"] == side) &
                (derivative_df["region"] == region)
            ].sort_values("offset")

            ax.plot(
                subset["offset"],
                subset["mean_gradient"],
                linewidth=2
            )

            ax.axvline(
                0,
                color="black",
                linestyle="--",
                linewidth=1
            )

            ax.axhline(
                0,
                color="gray",
                linestyle=":",
                linewidth=0.8
            )

            ax.set_title(region.title())
            ax.set_ylabel("Mean intensity gradient")
            ax.grid(alpha=0.25)
            ax.set_xticks(np.arange(-15, 16, 5))

        for ax in axes:
            ax.set_xlabel(
                "Offset from contour (native DICOM pixels)"
            )

        fig.suptitle(
            f"V7 Population Mean Derivatives: {side.title()}",
            fontsize=14
        )

        fig.tight_layout()

        filename = (
            "v7_left_lung_derivatives.png"
            if side == "left lung"
            else "v7_right_lung_derivatives.png"
        )

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\nV7 ANALYSIS COMPLETED")
    print("-" * 72)
    print(f"Input rows: {len(df)}")
    print(f"Unique images: {df['patient_id'].nunique()}")
    print(f"Offsets per profile: {len(offsets)}")
    print(f"Centered profile rows: {len(centered_df)}")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nPeak-gradient summary:")
    print(
        peaks_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nAll outputs saved successfully.")


if __name__ == "__main__":
    main()
