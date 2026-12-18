
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# V12: LEFT-RIGHT CORRELATION ASYMMETRY ANALYSIS
# ============================================================

BASE_DIR = Path("results/jsrt_diagnostics")
INPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v9_retry1"
IMAGE_FILE = INPUT_DIR / "v9_per_image_peak_methods.csv"

OUTPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v12"

EXPECTED_IMAGES = 154
BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42

TARGETS = [
    {
        "region": "lateral",
        "measure": "prominence_0.50_distance",
        "column": "nearest_peak_prominence_0.50_distance_from_v8",
    },
    {
        "region": "mediastinal",
        "measure": "prominence_0.25_distance",
        "column": "nearest_peak_prominence_0.25_distance_from_v8",
    },
    {
        "region": "lateral",
        "measure": "prominence_0.25_distance",
        "column": "nearest_peak_prominence_0.25_distance_from_v8",
    },
    {
        "region": "mediastinal",
        "measure": "nearest_local_peak_distance_from_v8",
        "column": "nearest_local_peak_distance_from_v8",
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

    rank_x = pd.Series(x).rank(method="average").to_numpy()
    rank_y = pd.Series(y).rank(method="average").to_numpy()

    if np.std(rank_x) == 0 or np.std(rank_y) == 0:
        return np.nan

    return float(np.corrcoef(rank_x, rank_y)[0, 1])


# ============================================================
# PAIRED IMAGE-LEVEL BOOTSTRAP
# ============================================================

def paired_bootstrap_delta(
    left_x,
    left_y,
    right_x,
    right_y,
    iterations,
    rng,
):
    """
    Resample image indices jointly for left and right lungs.
    Returns bootstrap distributions of rho_right - rho_left.
    """

    n = len(left_x)
    deltas = np.full(iterations, np.nan, dtype=float)

    for b in range(iterations):
        indices = rng.integers(0, n, size=n)

        rho_left = spearman_rho(
            left_x[indices],
            left_y[indices],
        )

        rho_right = spearman_rho(
            right_x[indices],
            right_y[indices],
        )

        if np.isfinite(rho_left) and np.isfinite(rho_right):
            deltas[b] = rho_right - rho_left

    return deltas


def percentile_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("V12 LEFT-RIGHT CORRELATION ASYMMETRY ANALYSIS")
    print("=" * 72)

    if not IMAGE_FILE.exists():
        raise FileNotFoundError(IMAGE_FILE)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n"
            f"{OUTPUT_DIR.resolve()}\n"
            "Previous results will not be overwritten."
        )

    data = pd.read_csv(IMAGE_FILE)

    required = [
        "patient_id",
        "side",
        "region",
        "valid_profiles",
    ]

    for target in TARGETS:
        required.append(target["column"])

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Input CSV missing columns: {sorted(missing)}"
        )

    data["valid_profiles"] = pd.to_numeric(
        data["valid_profiles"],
        errors="coerce",
    )

    for target in TARGETS:
        column = target["column"]
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.replace([np.inf, -np.inf], np.nan)

    if data.duplicated(
        ["patient_id", "side", "region"]
    ).any():
        raise ValueError(
            "Duplicate image-side-region observations found."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    # --------------------------------------------------------
    # Analyze each measurement
    # --------------------------------------------------------

    for index, target in enumerate(TARGETS, start=1):

        region = target["region"]
        measure = target["measure"]
        column = target["column"]

        print("\n" + "-" * 72)
        print(f"[{index}/4] {region} | {measure}")
        print("-" * 72)

        subset = data[
            data["region"] == region
        ].copy()

        left = subset[
            subset["side"] == "left lung"
        ][
            ["patient_id", "valid_profiles", column]
        ].copy()

        right = subset[
            subset["side"] == "right lung"
        ][
            ["patient_id", "valid_profiles", column]
        ].copy()

        left = left.rename(
            columns={
                "valid_profiles": "left_valid_profiles",
                column: "left_distance",
            }
        )

        right = right.rename(
            columns={
                "valid_profiles": "right_valid_profiles",
                column: "right_distance",
            }
        )

        paired = left.merge(
            right,
            on="patient_id",
            how="inner",
            validate="one_to_one",
        )

        numeric_columns = [
            "left_valid_profiles",
            "left_distance",
            "right_valid_profiles",
            "right_distance",
        ]

        paired[numeric_columns] = paired[
            numeric_columns
        ].apply(pd.to_numeric, errors="coerce")

        paired = paired.replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna(subset=numeric_columns)

        paired = paired.sort_values(
            "patient_id"
        ).reset_index(drop=True)

        n = len(paired)

        if n != EXPECTED_IMAGES:
            raise ValueError(
                f"{region} {measure}: expected {EXPECTED_IMAGES} "
                f"paired images, found {n}."
            )

        # ----------------------------------------------------
        # Full-sample correlations
        # ----------------------------------------------------

        rho_left = spearman_rho(
            paired["left_valid_profiles"],
            paired["left_distance"],
        )

        rho_right = spearman_rho(
            paired["right_valid_profiles"],
            paired["right_distance"],
        )

        delta_observed = rho_right - rho_left

        # ----------------------------------------------------
        # Paired bootstrap
        # ----------------------------------------------------

        left_x = paired["left_valid_profiles"].to_numpy(dtype=float)
        left_y = paired["left_distance"].to_numpy(dtype=float)

        right_x = paired["right_valid_profiles"].to_numpy(dtype=float)
        right_y = paired["right_distance"].to_numpy(dtype=float)

        bootstrap_deltas = paired_bootstrap_delta(
            left_x,
            left_y,
            right_x,
            right_y,
            BOOTSTRAP_ITERATIONS,
            rng,
        )

        valid_bootstrap = bootstrap_deltas[
            np.isfinite(bootstrap_deltas)
        ]

        if len(valid_bootstrap) < 0.95 * BOOTSTRAP_ITERATIONS:
            raise RuntimeError(
                f"Too many invalid bootstrap samples for {measure}: "
                f"{len(valid_bootstrap)}/{BOOTSTRAP_ITERATIONS}"
            )

        ci_lower, ci_upper = percentile_ci(valid_bootstrap)

        # Descriptive bootstrap proportions.
        proportion_delta_positive = float(
            np.mean(valid_bootstrap > 0)
        )

        proportion_delta_negative = float(
            np.mean(valid_bootstrap < 0)
        )

        results.append({
            "region": region,
            "measure": measure,
            "n_paired_images": n,
            "rho_left": rho_left,
            "rho_right": rho_right,
            "delta_rho_right_minus_left": delta_observed,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "valid_bootstrap_iterations": len(valid_bootstrap),
            "delta_ci_95_lower": ci_lower,
            "delta_ci_95_upper": ci_upper,
            "bootstrap_proportion_delta_positive": (
                proportion_delta_positive
            ),
            "bootstrap_proportion_delta_negative": (
                proportion_delta_negative
            ),
            "ci_excludes_zero": bool(
                ci_lower > 0 or ci_upper < 0
            ),
        })

        # ----------------------------------------------------
        # Save paired image-level data
        # ----------------------------------------------------

        paired_output = paired.copy()

        paired_output["measure"] = measure
        paired_output["region"] = region

        paired_output["left_distance"] = paired_output[
            "left_distance"
        ]

        paired_output["right_distance"] = paired_output[
            "right_distance"
        ]

        paired_output.to_csv(
            OUTPUT_DIR / (
                f"paired_{index:02d}_{region}_"
                f"{measure.replace('.', 'p')}.csv"
            ),
            index=False,
        )

        print(f"Paired images: {n}")
        print(f"Left rho: {rho_left:.6f}")
        print(f"Right rho: {rho_right:.6f}")
        print(f"Right - left rho: {delta_observed:.6f}")
        print(
            f"Paired bootstrap 95% CI: "
            f"[{ci_lower:.6f}, {ci_upper:.6f}]"
        )
        print(
            f"Bootstrap samples with positive delta: "
            f"{proportion_delta_positive:.3f}"
        )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "v12_left_right_correlation_comparison.csv",
        index=False,
    )

    report = [
        "V12 LEFT-RIGHT CORRELATION ASYMMETRY ANALYSIS",
        "=" * 72,
        f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}",
        f"Random seed: {RANDOM_SEED}",
        "Bootstrap unit: paired JSRT image",
        "Contrast: rho_right - rho_left",
        "",
        summary.to_string(index=False),
        "",
        "INTERPRETATION LIMITATIONS",
        "-" * 72,
        "1. Bootstrap intervals quantify uncertainty in the "
        "left-right correlation difference.",
        "2. A confidence interval excluding zero is evidence of "
        "a difference in these sampled image-level associations.",
        "3. This analysis does not establish anatomical causality.",
        "4. The four measurements are related and should not be "
        "treated as four independent discoveries.",
        "5. These comparisons are exploratory follow-up analyses.",
        "6. The bootstrap resamples paired images, preserving "
        "left-right correspondence.",
    ]

    (OUTPUT_DIR / "v12_run_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("V12 COMPLETED SUCCESSFULLY")
    print("=" * 72)

    print(summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nV8-V11 outputs were not modified.")
    print("No images, annotations, or checkpoints were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nV12 FAILED: {exc}", file=sys.stderr)
        raise
