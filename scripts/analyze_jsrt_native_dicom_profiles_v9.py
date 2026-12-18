from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.stats import spearmanr


# ============================================================
# V9: PER-IMAGE PEAK-SELECTION STABILITY AUDIT
# ============================================================

INPUT_FILE = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_mean_profiles_per_image_region.csv"
)

OUTPUT_DIR = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v9_retry1"
)

SEED = 42
BOOTSTRAP_ITERATIONS = 10000

# Search interval used in V8.
SEARCH_MIN = -14.0
SEARCH_MAX = 14.0

# Near-maximum gradient bands.
NEAR_MAX_THRESHOLDS = [0.95, 0.99]

# Relative prominence thresholds for local maxima.
RELATIVE_PROMINENCE_THRESHOLDS = [0.10, 0.25, 0.50]

AGREEMENT_TOLERANCES = [1.0, 2.0]


def parse_offset(column_name):
    """
    Convert profile column labels such as:
        m15_00 -> -15.00
        p0_25  -> +0.25
        p15_00 -> +15.00
    """
    match = re.fullmatch(r"profile_([mp])(\d+)_(\d+)", column_name)

    if match is None:
        raise ValueError(
            f"Unexpected profile column format: {column_name}"
        )

    sign, whole, fraction = match.groups()
    value = float(f"{whole}.{fraction}")

    return -value if sign == "m" else value


def bootstrap_median_ci(values, rng):
    """Image-level bootstrap confidence interval for the median."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    if len(values) == 1:
        return values[0], values[0]

    boot_medians = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)

    for i in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choice(values, size=len(values), replace=True)
        boot_medians[i] = np.median(sample)

    lower, upper = np.percentile(boot_medians, [2.5, 97.5])
    return float(lower), float(upper)


def safe_spearman(x, y):
    """Spearman correlation with safeguards for constant arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan, np.nan, len(x)

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, len(x)

    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue), len(x)


def choose_nearest_peak(peak_indices, offsets):
    """Return the local-peak index closest to offset zero."""
    if len(peak_indices) == 0:
        return None

    return int(
        peak_indices[
            np.argmin(np.abs(offsets[peak_indices]))
        ]
    )


def main():
    print("=" * 72)
    print("V9 PER-IMAGE PEAK-SELECTION STABILITY AUDIT")
    print("=" * 72)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE.resolve()}"
        )

    # Never overwrite previous V9 outputs.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n"
            f"{OUTPUT_DIR.resolve()}\n\n"
            "Rename or move that directory before running again. "
            "Existing results will not be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "patient_id",
        "side",
        "region",
        "valid_profiles",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    profile_columns = [
        column for column in df.columns
        if column.startswith("profile_")
    ]

    if not profile_columns:
        raise ValueError("No profile_* columns were found.")

    offsets_all = np.array(
        [parse_offset(column) for column in profile_columns],
        dtype=float,
    )

    order = np.argsort(offsets_all)
    offsets_all = offsets_all[order]
    profile_columns = [profile_columns[i] for i in order]

    if len(offsets_all) != 121:
        raise ValueError(
            f"Expected 121 profile offsets, found {len(offsets_all)}."
        )

    if not np.all(np.diff(offsets_all) > 0):
        raise ValueError("Profile offsets are not strictly increasing.")

    profiles = df[profile_columns].to_numpy(dtype=float)

    if not np.isfinite(profiles).all():
        raise ValueError("Input contains missing or non-finite profile values.")

    # Derivative of each image-region mean profile.
    derivatives = np.gradient(
        profiles,
        offsets_all,
        axis=1,
    )

    search_mask = (
        (offsets_all >= SEARCH_MIN)
        & (offsets_all <= SEARCH_MAX)
    )

    search_offsets = offsets_all[search_mask]
    search_derivatives = derivatives[:, search_mask]

    if len(search_offsets) != 113:
        raise ValueError(
            f"Expected 113 search positions, found {len(search_offsets)}."
        )

    if not np.isclose(search_offsets[0], SEARCH_MIN):
        raise ValueError("Search interval lower boundary is incorrect.")

    if not np.isclose(search_offsets[-1], SEARCH_MAX):
        raise ValueError("Search interval upper boundary is incorrect.")

    print(f"Input rows: {len(df)}")
    print(f"Profile offsets: {len(offsets_all)}")
    print(f"Search positions: {len(search_offsets)}")
    print(f"Search interval: {SEARCH_MIN} to {SEARCH_MAX} px")

    rng = np.random.default_rng(SEED)

    records = []

    for row_index, row in df.iterrows():
        patient_id = row["patient_id"]
        side = row["side"]
        region = row["region"]
        valid_profiles = int(row["valid_profiles"])

        gradient = search_derivatives[row_index]
        offsets = search_offsets

        # ----------------------------------------------------
        # Method 1: V8 global maximum positive derivative
        # ----------------------------------------------------
        global_index = int(np.argmax(gradient))
        global_offset = float(offsets[global_index])
        global_gradient = float(gradient[global_index])

        global_boundary_hit = bool(
            global_index == 0 or global_index == len(offsets) - 1
        )

        # ----------------------------------------------------
        # Local maxima and their prominences
        # ----------------------------------------------------
        peak_indices, peak_properties = find_peaks(
            gradient,
            prominence=0,
        )

        prominences = peak_properties.get(
            "prominences",
            np.array([], dtype=float),
        )

        # Keep local maxima with positive derivative.
        positive_peak_mask = gradient[peak_indices] > 0

        positive_peak_indices = peak_indices[positive_peak_mask]
        positive_prominences = prominences[positive_peak_mask]

        # Method 2: nearest positive local maximum to contour.
        nearest_index = choose_nearest_peak(
            positive_peak_indices,
            offsets,
        )

        if nearest_index is None:
            nearest_offset = global_offset
            nearest_gradient = global_gradient
            nearest_fallback = True
        else:
            nearest_offset = float(offsets[nearest_index])
            nearest_gradient = float(gradient[nearest_index])
            nearest_fallback = False

        # ----------------------------------------------------
        # Methods 3-5: nearest local maximum after applying
        # relative prominence filters.
        #
        # Each threshold is relative to the largest positive
        # local-peak prominence in this image-region profile.
        # ----------------------------------------------------
        prominence_results = {}

        if len(positive_prominences):
            maximum_prominence = float(np.max(positive_prominences))
        else:
            maximum_prominence = 0.0

        for threshold in RELATIVE_PROMINENCE_THRESHOLDS:
            method_name = f"nearest_peak_prominence_{threshold:.2f}"

            if maximum_prominence > 0:
                eligible = (
                    positive_prominences
                    >= threshold * maximum_prominence
                )
                eligible_indices = positive_peak_indices[eligible]
            else:
                eligible_indices = np.array([], dtype=int)

            selected_index = choose_nearest_peak(
                eligible_indices,
                offsets,
            )

            fallback = selected_index is None

            if fallback:
                selected_offset = global_offset
                selected_gradient = global_gradient
            else:
                selected_offset = float(offsets[selected_index])
                selected_gradient = float(gradient[selected_index])

            prominence_results[method_name] = {
                "offset": selected_offset,
                "gradient": selected_gradient,
                "fallback": fallback,
            }

        # ----------------------------------------------------
        # Methods 6-7: centroid of near-maximum gradient band
        # ----------------------------------------------------
        near_max_results = {}

        for threshold in NEAR_MAX_THRESHOLDS:
            method_name = f"near_max_centroid_{threshold:.2f}"

            if global_gradient > 0:
                band_mask = gradient >= threshold * global_gradient
                band_mask &= gradient > 0
            else:
                band_mask = np.zeros(len(gradient), dtype=bool)

            if np.any(band_mask):
                selected_offset = float(
                    np.mean(offsets[band_mask])
                )
                selected_gradient = float(
                    np.mean(gradient[band_mask])
                )
                fallback = False
                band_points = int(np.sum(band_mask))
            else:
                selected_offset = global_offset
                selected_gradient = global_gradient
                fallback = True
                band_points = 0

            near_max_results[method_name] = {
                "offset": selected_offset,
                "gradient": selected_gradient,
                "fallback": fallback,
                "band_points": band_points,
            }

        record = {
            "patient_id": patient_id,
            "side": side,
            "region": region,
            "valid_profiles": valid_profiles,

            "v8_global_offset": global_offset,
            "v8_global_gradient": global_gradient,
            "v8_global_boundary_hit": global_boundary_hit,

            "number_positive_local_peaks": int(
                len(positive_peak_indices)
            ),
            "maximum_positive_peak_prominence": maximum_prominence,

            "nearest_local_peak_offset": nearest_offset,
            "nearest_local_peak_gradient": nearest_gradient,
            "nearest_local_peak_fallback": nearest_fallback,

            "nearest_local_peak_distance_from_v8": abs(
                nearest_offset - global_offset
            ),
        }

        for method_name, result in prominence_results.items():
            record[f"{method_name}_offset"] = result["offset"]
            record[f"{method_name}_gradient"] = result["gradient"]
            record[f"{method_name}_fallback"] = result["fallback"]
            record[f"{method_name}_distance_from_v8"] = abs(
                result["offset"] - global_offset
            )

        for method_name, result in near_max_results.items():
            record[f"{method_name}_offset"] = result["offset"]
            record[f"{method_name}_gradient"] = result["gradient"]
            record[f"{method_name}_fallback"] = result["fallback"]
            record[f"{method_name}_band_points"] = result["band_points"]
            record[f"{method_name}_distance_from_v8"] = abs(
                result["offset"] - global_offset
            )

        records.append(record)

    per_image = pd.DataFrame(records)

    # --------------------------------------------------------
    # Save per-image measurements
    # --------------------------------------------------------
    per_image_file = OUTPUT_DIR / "v9_per_image_peak_methods.csv"
    per_image.to_csv(per_image_file, index=False)

    print(f"\nPer-image rows: {len(per_image)}")
    print(f"Unique images: {per_image['patient_id'].nunique()}")

    # --------------------------------------------------------
    # Method summary by side and region
    # --------------------------------------------------------
    method_columns = {
        "V8_global_max": "v8_global_offset",
        "Nearest_local_peak": "nearest_local_peak_offset",
        "Near_max_95_centroid": "near_max_centroid_0.95_offset",
        "Near_max_99_centroid": "near_max_centroid_0.99_offset",
    }

    for threshold in RELATIVE_PROMINENCE_THRESHOLDS:
        method_name = f"Nearest_peak_prominence_{threshold:.2f}"
        column = f"nearest_peak_prominence_{threshold:.2f}_offset"
        method_columns[method_name] = column

    summary_rows = []

    for (side, region), group in per_image.groupby(
        ["side", "region"],
        sort=True,
    ):
        for method_name, column in method_columns.items():
            values = group[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]

            ci_lower, ci_upper = bootstrap_median_ci(values, rng)

            summary_rows.append({
                "side": side,
                "region": region,
                "method": method_name,
                "n_images": len(values),
                "mean_offset": float(np.mean(values)),
                "std_offset": float(np.std(values, ddof=1))
                if len(values) > 1 else np.nan,
                "median_offset": float(np.median(values)),
                "q25_offset": float(np.percentile(values, 25)),
                "q75_offset": float(np.percentile(values, 75)),
                "bootstrap_median_ci_lower": ci_lower,
                "bootstrap_median_ci_upper": ci_upper,
            })

    method_summary = pd.DataFrame(summary_rows)
    method_summary.to_csv(
        OUTPUT_DIR / "v9_method_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Agreement with V8 global maximum
    # --------------------------------------------------------
    agreement_rows = []

    for method_name, column in method_columns.items():
        if method_name == "V8_global_max":
            continue

        distance = np.abs(
            per_image[column].to_numpy(dtype=float)
            - per_image["v8_global_offset"].to_numpy(dtype=float)
        )

        for tolerance in AGREEMENT_TOLERANCES:
            agreement_rows.append({
                "method": method_name,
                "tolerance_px": tolerance,
                "n_image_regions": len(distance),
                "agreement_count": int(np.sum(distance <= tolerance)),
                "agreement_percentage": float(
                    100.0 * np.mean(distance <= tolerance)
                ),
                "median_absolute_difference_px": float(
                    np.median(distance)
                ),
                "mean_absolute_difference_px": float(
                    np.mean(distance)
                ),
            })

    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(
        OUTPUT_DIR / "v9_agreement_with_v8.csv",
        index=False,
    )

    # Per-region agreement.
    region_agreement_rows = []

    for (side, region), group in per_image.groupby(
        ["side", "region"],
        sort=True,
    ):
        for method_name, column in method_columns.items():
            if method_name == "V8_global_max":
                continue

            distance = np.abs(
                group[column].to_numpy(dtype=float)
                - group["v8_global_offset"].to_numpy(dtype=float)
            )

            row = {
                "side": side,
                "region": region,
                "method": method_name,
                "n_image_regions": len(distance),
                "median_absolute_difference_px": float(
                    np.median(distance)
                ),
            }

            for tolerance in AGREEMENT_TOLERANCES:
                row[f"agreement_within_{tolerance:.0f}px_pct"] = float(
                    100.0 * np.mean(distance <= tolerance)
                )

            region_agreement_rows.append(row)

    pd.DataFrame(region_agreement_rows).to_csv(
        OUTPUT_DIR / "v9_region_agreement_with_v8.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Peak multiplicity and boundary-hit summary
    # --------------------------------------------------------
    peak_summary = (
        per_image.groupby(["side", "region"], as_index=False)
        .agg(
            n_images=("patient_id", "count"),
            mean_positive_local_peaks=(
                "number_positive_local_peaks", "mean"
            ),
            median_positive_local_peaks=(
                "number_positive_local_peaks", "median"
            ),
            zero_local_peak_count=(
                "number_positive_local_peaks",
                lambda x: int(np.sum(x == 0)),
            ),
            v8_boundary_hit_count=(
                "v8_global_boundary_hit",
                lambda x: int(np.sum(x)),
            ),
            v8_boundary_hit_percentage=(
                "v8_global_boundary_hit",
                lambda x: 100.0 * np.mean(x),
            ),
        )
    )

    peak_summary.to_csv(
        OUTPUT_DIR / "v9_peak_multiplicity_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Profile-count association with peak offset/stability
    # --------------------------------------------------------
    association_rows = []

    stability_columns = {
        "nearest_local_peak_distance_from_v8":
            "nearest_local_peak_distance_from_v8",
        "prominence_0.10_distance":
            "nearest_peak_prominence_0.10_distance_from_v8",
        "prominence_0.25_distance":
            "nearest_peak_prominence_0.25_distance_from_v8",
        "prominence_0.50_distance":
            "nearest_peak_prominence_0.50_distance_from_v8",
        "near_max_95_distance":
            "near_max_centroid_0.95_distance_from_v8",
        "near_max_99_distance":
            "near_max_centroid_0.99_distance_from_v8",
    }

    for (side, region), group in per_image.groupby(
        ["side", "region"],
        sort=True,
    ):
        for measure_name, column in stability_columns.items():
            rho, p_value, n = safe_spearman(
                group["valid_profiles"],
                group[column],
            )

            association_rows.append({
                "side": side,
                "region": region,
                "measure": measure_name,
                "n_images": n,
                "spearman_rho": rho,
                "p_value_unadjusted": p_value,
            })

        rho, p_value, n = safe_spearman(
            group["valid_profiles"],
            np.abs(group["v8_global_offset"]),
        )

        association_rows.append({
            "side": side,
            "region": region,
            "measure": "absolute_v8_offset",
            "n_images": n,
            "spearman_rho": rho,
            "p_value_unadjusted": p_value,
        })

    pd.DataFrame(association_rows).to_csv(
        OUTPUT_DIR / "v9_profile_count_associations.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Plot 1: per-image peak offset distributions by method
    # --------------------------------------------------------
    plot_methods = [
        "V8_global_max",
        "Nearest_local_peak",
        "Near_max_95_centroid",
        "Near_max_99_centroid",
        "Nearest_peak_prominence_0.10",
        "Nearest_peak_prominence_0.25",
        "Nearest_peak_prominence_0.50",
    ]

    plot_columns = [
        method_columns[name] for name in plot_methods
    ]

    for side in sorted(per_image["side"].unique()):
        side_data = per_image[per_image["side"] == side]

        regions = sorted(side_data["region"].unique())

        fig, axes = plt.subplots(
            len(regions),
            1,
            figsize=(12, 4.2 * len(regions)),
            squeeze=False,
        )

        for axis, region in zip(axes[:, 0], regions):
            group = side_data[side_data["region"] == region]

            values = [
                group[column].dropna().to_numpy(dtype=float)
                for column in plot_columns
            ]

            axis.boxplot(
    values,
    tick_labels=plot_methods,
    showfliers=False,
)

            axis.axhline(0, linestyle="--", linewidth=1)
            axis.set_title(
                f"{side.title()} lung — {region.title()} "
                f"(N={len(group)})"
            )
            axis.set_ylabel("Selected gradient peak offset (px)")
            axis.tick_params(axis="x", rotation=25)
            axis.grid(axis="y", alpha=0.25)

        fig.suptitle(
            f"V9 Peak-Selection Sensitivity — {side.title()} Lung",
            fontsize=14,
        )
        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"v9_{side}_peak_method_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # --------------------------------------------------------
    # Plot 2: V8 offset versus alternative-method offset
    # --------------------------------------------------------
    scatter_methods = [
        ("Nearest local peak", "nearest_local_peak_offset"),
        ("Near-max 95% centroid", "near_max_centroid_0.95_offset"),
        ("Near-max 99% centroid", "near_max_centroid_0.99_offset"),
        ("Prominence 0.25", "nearest_peak_prominence_0.25_offset"),
    ]

    for side in sorted(per_image["side"].unique()):
        side_data = per_image[per_image["side"] == side]
        regions = sorted(side_data["region"].unique())

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(11, 9),
        )

        for axis, region in zip(axes.flat, regions):
            group = side_data[side_data["region"] == region]

            for _, row in group.iterrows():
                axis.scatter(
                    row["v8_global_offset"],
                    row["nearest_peak_prominence_0.25_offset"],
                    alpha=0.55,
                    s=18,
                )

            axis.plot(
                [SEARCH_MIN, SEARCH_MAX],
                [SEARCH_MIN, SEARCH_MAX],
                linestyle="--",
                linewidth=1,
            )

            axis.set_title(region.title())
            axis.set_xlabel("V8 global maximum offset (px)")
            axis.set_ylabel("Prominence 0.25 nearest peak (px)")
            axis.grid(alpha=0.25)

        fig.suptitle(
            f"V9 V8-versus-Alternative Peak Locations — "
            f"{side.title()} Lung"
        )
        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"v9_{side}_v8_vs_prominence_peak.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # --------------------------------------------------------
    # Final validation and report
    # --------------------------------------------------------
    expected_rows = len(df)

    if len(per_image) != expected_rows:
        raise RuntimeError("Per-image output row count does not match input.")

    if per_image["patient_id"].nunique() != df["patient_id"].nunique():
        raise RuntimeError("Unique image count changed unexpectedly.")

    if per_image["v8_global_offset"].isna().any():
        raise RuntimeError("Missing V8 global peak offsets.")

    report_lines = [
        "V9 PER-IMAGE PEAK-SELECTION STABILITY AUDIT",
        "=" * 60,
        f"Input file: {INPUT_FILE}",
        f"Output directory: {OUTPUT_DIR}",
        f"Input rows: {len(df)}",
        f"Output per-image rows: {len(per_image)}",
        f"Unique images: {per_image['patient_id'].nunique()}",
        f"Profile offsets: {len(offsets_all)}",
        f"Search offsets: {len(search_offsets)}",
        f"Search interval: {SEARCH_MIN} to {SEARCH_MAX} px",
        "",
        "IMPORTANT INTERPRETATION NOTES",
        "- V8 global maximum is retained as the reference method.",
        "- Nearest local maxima are sensitivity alternatives, not ground truth.",
        "- Prominence thresholds are relative to each profile's largest",
        "  positive local-peak prominence.",
        "- Near-maximum centroids summarize samples close to the global",
        "  maximum; they are not anatomical boundary estimates.",
        "- Fallbacks use the V8 global maximum when no eligible local peak",
        "  or near-maximum band is available.",
        "- Boundary hits may indicate a truncated search-domain maximum.",
        "- Each row represents one image, side, and region.",
        "- Bootstrap intervals resample image-level observations within",
        "  each side-region group.",
        "- Profile-count correlations are exploratory and unadjusted.",
        "- Gradient peaks do not establish anatomical ground truth.",
        "",
        "V8 GLOBAL SEARCH-BOUNDARY HITS",
        str(
            per_image.groupby(["side", "region"])[
                "v8_global_boundary_hit"
            ].agg(["count", "sum"])
        ),
        "",
        "METHOD AGREEMENT WITH V8",
        agreement.to_string(index=False),
    ]

    report_file = OUTPUT_DIR / "v9_run_report.txt"
    report_file.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("V9 COMPLETED SUCCESSFULLY")
    print("=" * 72)
    print(f"Per-image methods: {per_image_file}")
    print(f"Method summary: {OUTPUT_DIR / 'v9_method_summary.csv'}")
    print(f"Agreement: {OUTPUT_DIR / 'v9_agreement_with_v8.csv'}")
    print(f"Peak summary: {OUTPUT_DIR / 'v9_peak_multiplicity_summary.csv'}")
    print(f"Profile-count associations: "
          f"{OUTPUT_DIR / 'v9_profile_count_associations.csv'}")
    print(f"Run report: {report_file}")
    print("\nNo input files or prior experiment outputs were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nV9 FAILED: {exc}", file=sys.stderr)
        raise
