
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# V13: BONFERRONI-ADJUSTED PAIRED LEFT-RIGHT ANALYSIS
# ============================================================

BASE_DIR = Path("results/jsrt_diagnostics")

INPUT_DIR = (
    BASE_DIR / "native_dicom_boundary_profiles_v12"
)

OUTPUT_DIR = (
    BASE_DIR / "native_dicom_boundary_profiles_v13"
)

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42
EXPECTED_IMAGES = 154
FAMILY_ALPHA = 0.05
NUMBER_OF_COMPARISONS = 4

COMPARISONS = [
    {
        "file": "paired_01_lateral_prominence_0p50_distance.csv",
        "region": "lateral",
        "measure": "prominence_0.50_distance",
    },
    {
        "file": "paired_02_mediastinal_prominence_0p25_distance.csv",
        "region": "mediastinal",
        "measure": "prominence_0.25_distance",
    },
    {
        "file": "paired_03_lateral_prominence_0p25_distance.csv",
        "region": "lateral",
        "measure": "prominence_0.25_distance",
    },
    {
        "file": (
            "paired_04_mediastinal_"
            "nearest_local_peak_distance_from_v8.csv"
        ),
        "region": "mediastinal",
        "measure": "nearest_local_peak_distance_from_v8",
    },
]


# ============================================================
# SPEARMAN CORRELATION
# ============================================================

def spearman_rho(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    rank_x = pd.Series(x).rank(
        method="average"
    ).to_numpy()

    rank_y = pd.Series(y).rank(
        method="average"
    ).to_numpy()

    if np.std(rank_x) == 0 or np.std(rank_y) == 0:
        return np.nan

    return float(
        np.corrcoef(rank_x, rank_y)[0, 1]
    )


# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

def paired_bootstrap(
    left_x,
    left_y,
    right_x,
    right_y,
    rng,
):

    n = len(left_x)

    deltas = np.full(
        BOOTSTRAP_ITERATIONS,
        np.nan,
        dtype=float,
    )

    for iteration in range(BOOTSTRAP_ITERATIONS):

        # Same sampled image indices for both lungs.
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        rho_left = spearman_rho(
            left_x[indices],
            left_y[indices],
        )

        rho_right = spearman_rho(
            right_x[indices],
            right_y[indices],
        )

        if (
            np.isfinite(rho_left)
            and np.isfinite(rho_right)
        ):
            deltas[iteration] = (
                rho_right - rho_left
            )

    valid = deltas[np.isfinite(deltas)]

    if len(valid) < 0.95 * BOOTSTRAP_ITERATIONS:
        raise RuntimeError(
            "More than 5% of bootstrap iterations were invalid: "
            f"{len(valid)}/{BOOTSTRAP_ITERATIONS}"
        )

    return valid


# ============================================================
# CONFIDENCE INTERVAL
# ============================================================

def percentile_interval(values, confidence_level):

    alpha = 1.0 - confidence_level

    lower_percentile = 100.0 * alpha / 2.0
    upper_percentile = 100.0 * (1.0 - alpha / 2.0)

    lower, upper = np.percentile(
        values,
        [
            lower_percentile,
            upper_percentile,
        ],
    )

    return float(lower), float(upper)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("V13 BONFERRONI-ADJUSTED PAIRED LEFT-RIGHT ANALYSIS")
    print("=" * 76)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"V12 input directory not found:\n{INPUT_DIR.resolve()}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"V13 output directory already exists:\n"
            f"{OUTPUT_DIR.resolve()}\n"
            "No existing output will be overwritten."
        )

    adjusted_alpha = (
        FAMILY_ALPHA / NUMBER_OF_COMPARISONS
    )

    adjusted_confidence = 1.0 - adjusted_alpha

    print(f"Family-wise alpha: {FAMILY_ALPHA}")
    print(f"Number of comparisons: {NUMBER_OF_COMPARISONS}")
    print(f"Adjusted alpha: {adjusted_alpha:.5f}")
    print(
        f"Adjusted confidence level: "
        f"{adjusted_confidence * 100:.3f}%"
    )
    print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
    print(f"Expected paired images: {EXPECTED_IMAGES}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    # --------------------------------------------------------
    # Analyze four comparisons
    # --------------------------------------------------------

    for index, comparison in enumerate(
        COMPARISONS,
        start=1,
    ):

        print("\n" + "-" * 76)
        print(
            f"[{index}/4] {comparison['region']} | "
            f"{comparison['measure']}"
        )
        print("-" * 76)

        input_file = INPUT_DIR / comparison["file"]

        if not input_file.exists():
            raise FileNotFoundError(input_file)

        paired = pd.read_csv(input_file)

        required_columns = [
            "patient_id",
            "left_valid_profiles",
            "left_distance",
            "right_valid_profiles",
            "right_distance",
        ]

        missing = (
            set(required_columns)
            - set(paired.columns)
        )

        if missing:
            raise ValueError(
                f"{input_file.name} is missing columns: "
                f"{sorted(missing)}"
            )

        if paired["patient_id"].duplicated().any():
            raise ValueError(
                f"Duplicate patient IDs in {input_file.name}"
            )

        numeric_columns = [
            "left_valid_profiles",
            "left_distance",
            "right_valid_profiles",
            "right_distance",
        ]

        for column in numeric_columns:
            paired[column] = pd.to_numeric(
                paired[column],
                errors="coerce",
            )

        paired = paired.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        paired = paired.dropna(
            subset=numeric_columns
        )

        paired = paired.sort_values(
            "patient_id"
        ).reset_index(drop=True)

        n = len(paired)

        if n != EXPECTED_IMAGES:
            raise ValueError(
                f"Expected {EXPECTED_IMAGES} paired images, "
                f"found {n} in {input_file.name}"
            )

        # ----------------------------------------------------
        # Original correlations
        # ----------------------------------------------------

        left_x = paired[
            "left_valid_profiles"
        ].to_numpy(dtype=float)

        left_y = paired[
            "left_distance"
        ].to_numpy(dtype=float)

        right_x = paired[
            "right_valid_profiles"
        ].to_numpy(dtype=float)

        right_y = paired[
            "right_distance"
        ].to_numpy(dtype=float)

        rho_left = spearman_rho(
            left_x,
            left_y,
        )

        rho_right = spearman_rho(
            right_x,
            right_y,
        )

        observed_delta = rho_right - rho_left

        # ----------------------------------------------------
        # Paired bootstrap
        # ----------------------------------------------------

        bootstrap_deltas = paired_bootstrap(
            left_x,
            left_y,
            right_x,
            right_y,
            rng,
        )

        ci95_lower, ci95_upper = percentile_interval(
            bootstrap_deltas,
            0.95,
        )

        adjusted_lower, adjusted_upper = percentile_interval(
            bootstrap_deltas,
            adjusted_confidence,
        )

        ordinary_excludes_zero = bool(
            ci95_lower > 0 or ci95_upper < 0
        )

        adjusted_excludes_zero = bool(
            adjusted_lower > 0
            or adjusted_upper < 0
        )

        result = {
            "region": comparison["region"],
            "measure": comparison["measure"],
            "n_paired_images": n,
            "rho_left": rho_left,
            "rho_right": rho_right,
            "delta_rho_right_minus_left": observed_delta,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "valid_bootstrap_iterations": len(
                bootstrap_deltas
            ),
            "ordinary_95ci_lower": ci95_lower,
            "ordinary_95ci_upper": ci95_upper,
            "bonferroni_confidence_level_percent": (
                adjusted_confidence * 100
            ),
            "bonferroni_ci_lower": adjusted_lower,
            "bonferroni_ci_upper": adjusted_upper,
            "ordinary_ci_excludes_zero": (
                ordinary_excludes_zero
            ),
            "bonferroni_ci_excludes_zero": (
                adjusted_excludes_zero
            ),
        }

        results.append(result)

        print(f"Paired images: {n}")
        print(f"Left rho: {rho_left:.6f}")
        print(f"Right rho: {rho_right:.6f}")
        print(f"Observed difference: {observed_delta:.6f}")

        print(
            f"Ordinary 95% CI: "
            f"[{ci95_lower:.6f}, {ci95_upper:.6f}]"
        )

        print(
            f"Bonferroni-adjusted "
            f"{adjusted_confidence * 100:.3f}% CI: "
            f"[{adjusted_lower:.6f}, {adjusted_upper:.6f}]"
        )

        print(
            "Adjusted interval excludes zero: "
            f"{adjusted_excludes_zero}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "v13_bonferroni_adjusted_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Final interpretation
    # --------------------------------------------------------

    significant_count = int(
        summary[
            "bonferroni_ci_excludes_zero"
        ].sum()
    )

    lines = [
        "V13 BONFERRONI-ADJUSTED PAIRED LEFT-RIGHT ANALYSIS",
        "=" * 76,
        "",
        f"Family-wise alpha: {FAMILY_ALPHA}",
        f"Number of comparisons: {NUMBER_OF_COMPARISONS}",
        f"Adjusted alpha: {adjusted_alpha}",
        f"Adjusted confidence level: "
        f"{adjusted_confidence * 100:.3f}%",
        f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}",
        f"Random seed: {RANDOM_SEED}",
        "Resampling unit: paired JSRT image",
        "Contrast: rho_right - rho_left",
        "",
        summary.to_string(index=False),
        "",
        "=" * 76,
        "INTERPRETATION",
        "=" * 76,
        "",
        f"Comparisons with adjusted intervals excluding zero: "
        f"{significant_count}/4",
        "",
        "An adjusted interval entirely above zero indicates a "
        "stronger positive/right-side correlation.",
        "An adjusted interval entirely below zero indicates a "
        "more negative right-side correlation.",
        "An interval containing zero does not establish a "
        "left-right difference.",
        "",
        "These are exploratory comparisons of related measurements.",
        "The results do not establish anatomical causality or "
        "boundary accuracy.",
        "Bonferroni adjustment controls family-wise coverage "
        "across the four specified comparisons.",
    ]

    report_path = OUTPUT_DIR / "v13_run_report.txt"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("V13 COMPLETED SUCCESSFULLY")
    print("=" * 76)

    print(summary.to_string(index=False))

    print(
        "\nComparisons retaining adjusted evidence: "
        f"{significant_count}/4"
    )

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nV8-V12 outputs were not modified.")
    print("No images, annotations, or model checkpoints were modified.")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(
            f"\nV13 FAILED: {exc}",
            file=sys.stderr,
        )
        raise
