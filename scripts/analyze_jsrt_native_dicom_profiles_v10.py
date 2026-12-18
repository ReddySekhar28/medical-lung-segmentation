
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# V10: MULTIPLE-TESTING CORRECTION AND ROBUSTNESS CLASSIFICATION
# ============================================================

BASE_DIR = Path("results/jsrt_diagnostics")

INPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v9_retry1"

# New output directory: never overwrite the previous V10 attempt.
OUTPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v10_retry1"

ASSOCIATION_FILE = INPUT_DIR / "v9_profile_count_associations.csv"
REGION_AGREEMENT_FILE = INPUT_DIR / "v9_region_agreement_with_v8.csv"
PEAK_SUMMARY_FILE = INPUT_DIR / "v9_peak_multiplicity_summary.csv"
METHOD_SUMMARY_FILE = INPUT_DIR / "v9_method_summary.csv"

EXPECTED_ASSOCIATION_TESTS = 56

STRONG_AGREEMENT_PCT = 80.0
MODERATE_AGREEMENT_PCT = 50.0
NEAR_MAX_CONSISTENCY_PCT = 90.0

FDR_ALPHA = 0.05


# ============================================================
# BENJAMINI-HOCHBERG FDR CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """Return BH-adjusted p-values in original input order."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan, dtype=float)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    if np.any((valid_p < 0) | (valid_p > 1)):
        raise ValueError("P-values must be between 0 and 1.")

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)
    ranks = np.arange(1, m + 1, dtype=float)

    raw_adjusted = sorted_p * m / ranks

    monotonic_adjusted = np.minimum.accumulate(
        raw_adjusted[::-1]
    )[::-1]

    monotonic_adjusted = np.clip(
        monotonic_adjusted, 0.0, 1.0
    )

    sorted_adjusted = np.empty(m, dtype=float)
    sorted_adjusted[order] = monotonic_adjusted

    adjusted[valid_indices] = sorted_adjusted

    return adjusted


def classify_association(rho, adjusted_p):
    """Describe correlation magnitude and FDR significance."""
    if not np.isfinite(rho):
        magnitude = "not_estimable"
    elif abs(rho) < 0.10:
        magnitude = "negligible"
    elif abs(rho) < 0.30:
        magnitude = "weak"
    elif abs(rho) < 0.50:
        magnitude = "moderate"
    elif abs(rho) < 0.70:
        magnitude = "strong"
    else:
        magnitude = "very_strong"

    if not np.isfinite(adjusted_p):
        significance = "not_estimable"
    elif adjusted_p < FDR_ALPHA:
        significance = "FDR_significant"
    else:
        significance = "not_FDR_significant"

    return magnitude, significance


def classify_local_peak_robustness(nearest_pct, prominence_pct):
    """Compare two local-peak methods against the V8 global maximum."""
    if not np.isfinite(nearest_pct) or not np.isfinite(prominence_pct):
        return "insufficient_data"

    if (
        nearest_pct >= STRONG_AGREEMENT_PCT
        and prominence_pct >= STRONG_AGREEMENT_PCT
    ):
        return "strong_local_method_agreement"

    if (
        nearest_pct >= MODERATE_AGREEMENT_PCT
        and prominence_pct >= MODERATE_AGREEMENT_PCT
    ):
        return "moderate_local_method_agreement"

    return "method_sensitive"


def classify_near_max_consistency(centroid_99_pct):
    """Consistency with V8; this is not independent validation."""
    if not np.isfinite(centroid_99_pct):
        return "insufficient_data"

    if centroid_99_pct >= NEAR_MAX_CONSISTENCY_PCT:
        return "high_near_max_consistency"

    return "lower_near_max_consistency"


def require_columns(df, required, filename):
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {sorted(missing)}"
        )


def get_agreement_column(agreement, method, column, output_name):
    """Extract one method's agreement values with a unique output name."""
    subset = agreement.loc[
        agreement["method"] == method,
        ["side", "region", column],
    ].copy()

    if subset.duplicated(["side", "region"]).any():
        raise ValueError(
            f"Duplicate agreement entries for {method}"
        )

    if subset.empty:
        raise ValueError(
            f"No agreement rows found for method: {method}"
        )

    return subset.rename(columns={column: output_name})


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("V10 MULTIPLE-TESTING AND ROBUSTNESS AUDIT")
    print("=" * 72)

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    input_files = [
        ASSOCIATION_FILE,
        REGION_AGREEMENT_FILE,
        PEAK_SUMMARY_FILE,
        METHOD_SUMMARY_FILE,
    ]

    for file_path in input_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required input not found:\n{file_path.resolve()}"
            )

    # Never overwrite previous results.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n"
            f"{OUTPUT_DIR.resolve()}\n\n"
            "Existing results will not be overwritten. "
            "Choose a new output directory before retrying."
        )

    # Load and validate inputs before creating output directory.
    associations = pd.read_csv(ASSOCIATION_FILE)
    agreement = pd.read_csv(REGION_AGREEMENT_FILE)
    peak_summary = pd.read_csv(PEAK_SUMMARY_FILE)
    method_summary = pd.read_csv(METHOD_SUMMARY_FILE)

    require_columns(
        associations,
        [
            "side", "region", "measure", "n_images",
            "spearman_rho", "p_value_unadjusted",
        ],
        ASSOCIATION_FILE.name,
    )

    require_columns(
        agreement,
        [
            "side", "region", "method", "n_image_regions",
            "median_absolute_difference_px",
            "agreement_within_1px_pct",
            "agreement_within_2px_pct",
        ],
        REGION_AGREEMENT_FILE.name,
    )

    require_columns(
        peak_summary,
        [
            "side", "region", "n_images",
            "mean_positive_local_peaks",
            "median_positive_local_peaks",
            "v8_boundary_hit_count",
            "v8_boundary_hit_percentage",
        ],
        PEAK_SUMMARY_FILE.name,
    )

    require_columns(
        method_summary,
        [
            "side", "region", "method", "n_images",
            "median_offset",
            "bootstrap_median_ci_lower",
            "bootstrap_median_ci_upper",
        ],
        METHOD_SUMMARY_FILE.name,
    )

    print(f"Association rows: {len(associations)}")
    print(f"Regional agreement rows: {len(agreement)}")
    print(f"Peak summary rows: {len(peak_summary)}")
    print(f"Method summary rows: {len(method_summary)}")

    # Create output directory only after input validation.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    # --------------------------------------------------------
    # V10-A: Correct all 56 association tests together
    # --------------------------------------------------------

    if len(associations) != EXPECTED_ASSOCIATION_TESTS:
        raise ValueError(
            f"Expected {EXPECTED_ASSOCIATION_TESTS} association tests, "
            f"found {len(associations)}."
        )

    if associations.duplicated(
        ["side", "region", "measure"]
    ).any():
        raise ValueError(
            "Duplicate side-region-measure association tests found."
        )

    associations["p_value_fdr_bh"] = benjamini_hochberg(
        associations["p_value_unadjusted"].to_numpy(dtype=float)
    )

    classifications = associations.apply(
        lambda row: classify_association(
            row["spearman_rho"],
            row["p_value_fdr_bh"],
        ),
        axis=1,
    )

    associations["correlation_magnitude"] = [
        item[0] for item in classifications
    ]

    associations["fdr_result"] = [
        item[1] for item in classifications
    ]

    associations["direction"] = np.where(
        associations["spearman_rho"] > 0,
        "positive",
        np.where(
            associations["spearman_rho"] < 0,
            "negative",
            "zero_or_unavailable",
        ),
    )

    associations = associations.sort_values(
        ["p_value_fdr_bh", "side", "region", "measure"],
        na_position="last",
    )

    associations.to_csv(
        OUTPUT_DIR / "v10_fdr_corrected_associations.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FDR summary
    # --------------------------------------------------------

    fdr_significant = associations[
        associations["p_value_fdr_bh"] < FDR_ALPHA
    ].copy()

    fdr_summary = (
        associations.groupby(
            ["side", "region"],
            as_index=False,
        )
        .agg(
            tests=("measure", "count"),
            fdr_significant_tests=(
                "fdr_result",
                lambda x: int(np.sum(x == "FDR_significant")),
            ),
            minimum_unadjusted_p=("p_value_unadjusted", "min"),
            minimum_adjusted_p=("p_value_fdr_bh", "min"),
        )
    )

    fdr_summary.to_csv(
        OUTPUT_DIR / "v10_fdr_summary_by_region.csv",
        index=False,
    )

    # --------------------------------------------------------
    # V10-B: Regional peak-selection robustness classification
    # --------------------------------------------------------

    agreement_tables = [
        get_agreement_column(
            agreement,
            "Nearest_local_peak",
            "agreement_within_1px_pct",
            "nearest_peak_agreement_1px_pct",
        ),
        get_agreement_column(
            agreement,
            "Nearest_peak_prominence_0.25",
            "agreement_within_1px_pct",
            "prominence_025_agreement_1px_pct",
        ),
        get_agreement_column(
            agreement,
            "Near_max_99_centroid",
            "agreement_within_1px_pct",
            "near_max_99_agreement_1px_pct",
        ),
        get_agreement_column(
            agreement,
            "Nearest_local_peak",
            "agreement_within_2px_pct",
            "nearest_peak_agreement_2px_pct",
        ),
        get_agreement_column(
            agreement,
            "Nearest_peak_prominence_0.25",
            "agreement_within_2px_pct",
            "prominence_025_agreement_2px_pct",
        ),
        get_agreement_column(
            agreement,
            "Near_max_99_centroid",
            "agreement_within_2px_pct",
            "near_max_99_agreement_2px_pct",
        ),
    ]

    robustness = peak_summary.copy()

    if robustness.duplicated(["side", "region"]).any():
        raise ValueError("Duplicate side-region rows in peak summary.")

    for table in agreement_tables:
        robustness = robustness.merge(
            table,
            on=["side", "region"],
            how="left",
            validate="one_to_one",
        )

    expected_agreement_names = [
        "nearest_peak_agreement_1px_pct",
        "prominence_025_agreement_1px_pct",
        "near_max_99_agreement_1px_pct",
        "nearest_peak_agreement_2px_pct",
        "prominence_025_agreement_2px_pct",
        "near_max_99_agreement_2px_pct",
    ]

    for column in expected_agreement_names:
        if column not in robustness.columns:
            raise ValueError(
                f"Missing expected robustness field: {column}"
            )

    robustness["local_peak_robustness"] = robustness.apply(
        lambda row: classify_local_peak_robustness(
            row["nearest_peak_agreement_1px_pct"],
            row["prominence_025_agreement_1px_pct"],
        ),
        axis=1,
    )

    robustness["near_max_consistency"] = robustness[
        "near_max_99_agreement_1px_pct"
    ].apply(classify_near_max_consistency)

    robustness["boundary_hit_interpretation"] = np.where(
        robustness["v8_boundary_hit_count"] > 0,
        "inspect_boundary_hit_cases",
        "no_observed_boundary_hits",
    )

    robustness.to_csv(
        OUTPUT_DIR / "v10_regional_robustness_classification.csv",
        index=False,
    )

    # --------------------------------------------------------
    # V10-C: Regional method offset summary
    # --------------------------------------------------------

    selected_methods = [
        "V8_global_max",
        "Nearest_local_peak",
        "Near_max_95_centroid",
        "Near_max_99_centroid",
        "Nearest_peak_prominence_0.25",
        "Nearest_peak_prominence_0.50",
    ]

    selected_method_summary = method_summary[
        method_summary["method"].isin(selected_methods)
    ].copy()

    selected_method_summary.to_csv(
        OUTPUT_DIR / "v10_selected_method_offset_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # V10-D: Compact publication-oriented regional table
    # --------------------------------------------------------

    publication_columns = [
        "side",
        "region",
        "n_images",
        "mean_positive_local_peaks",
        "median_positive_local_peaks",
        "nearest_peak_agreement_1px_pct",
        "prominence_025_agreement_1px_pct",
        "near_max_99_agreement_1px_pct",
        "v8_boundary_hit_count",
        "v8_boundary_hit_percentage",
        "local_peak_robustness",
        "near_max_consistency",
    ]

    publication_table = robustness[publication_columns].copy()

    publication_table.to_csv(
        OUTPUT_DIR / "v10_publication_regional_table.csv",
        index=False,
    )

    # --------------------------------------------------------
    # V10-E: Validation checks
    # --------------------------------------------------------

    if len(robustness) != 8:
        raise RuntimeError(
            f"Expected 8 regional groups, found {len(robustness)}."
        )

    if len(fdr_significant) > len(associations):
        raise RuntimeError("Invalid FDR result count.")

    adjusted_p = associations["p_value_fdr_bh"].dropna()

    if not np.isfinite(adjusted_p.to_numpy()).all():
        raise RuntimeError("Non-finite adjusted p-values found.")

    if adjusted_p.lt(0).any() or adjusted_p.gt(1).any():
        raise RuntimeError("Adjusted p-values outside [0, 1].")

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    report = [
        "V10 MULTIPLE-TESTING AND ROBUSTNESS AUDIT",
        "=" * 72,
        f"Association tests: {len(associations)}",
        "FDR procedure: Benjamini-Hochberg",
        f"FDR alpha: {FDR_ALPHA}",
        f"FDR-significant tests: {len(fdr_significant)}",
        f"Regional groups: {len(robustness)}",
        "",
        "FDR-SIGNIFICANT ASSOCIATIONS",
        "-" * 72,
    ]

    if len(fdr_significant) == 0:
        report.append(
            "No association remained significant after "
            "Benjamini-Hochberg correction."
        )
    else:
        report.append(
            fdr_significant[
                [
                    "side",
                    "region",
                    "measure",
                    "spearman_rho",
                    "p_value_unadjusted",
                    "p_value_fdr_bh",
                ]
            ].to_string(index=False)
        )

    report.extend([
        "",
        "REGIONAL ROBUSTNESS CLASSIFICATION",
        "-" * 72,
        publication_table.to_string(index=False),
        "",
        "INTERPRETATION LIMITATIONS",
        "-" * 72,
        "1. The 56 profile-count associations are exploratory.",
        "2. Benjamini-Hochberg correction controls FDR under its "
        "usual assumptions; it does not establish causality.",
        "3. Correlations are within side-region groups.",
        "4. Robustness thresholds are descriptive reporting rules, "
        "not validated clinical thresholds.",
        "5. Near-maximum centroid agreement is mathematically related "
        "to the V8 global maximum and is not independent validation.",
        "6. Peak-selection stability does not establish anatomical "
        "ground truth or PFS annotation error.",
        "7. Image-level observations are repeated across anatomical "
        "regions; regional tests should not be interpreted as "
        "independent cohorts.",
        "8. This analysis does not prove that JPEG processing caused "
        "the external segmentation performance decline.",
    ])

    report_path = OUTPUT_DIR / "v10_run_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("V10 COMPLETED SUCCESSFULLY")
    print("=" * 72)

    print(f"Total association tests: {len(associations)}")
    print(f"FDR-significant associations: {len(fdr_significant)}")

    print("\nFDR-significant results:")

    if len(fdr_significant) == 0:
        print("None.")
    else:
        print(
            fdr_significant[
                [
                    "side",
                    "region",
                    "measure",
                    "spearman_rho",
                    "p_value_unadjusted",
                    "p_value_fdr_bh",
                ]
            ].to_string(index=False)
        )

    print("\nRegional robustness classification:")
    print(
        publication_table[
            [
                "side",
                "region",
                "nearest_peak_agreement_1px_pct",
                "prominence_025_agreement_1px_pct",
                "near_max_99_agreement_1px_pct",
                "local_peak_robustness",
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nNo previous experiment outputs were modified.")
    print("No images, annotations, or checkpoints were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nV10 FAILED: {exc}", file=sys.stderr)
        raise
