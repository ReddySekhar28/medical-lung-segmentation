
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_DIR
    / "results"
    / "jsrt_diagnostics"
    / "contour_sensitivity_v2"
    / "contour_sensitivity_per_image.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "jsrt_diagnostics"
    / "contour_sensitivity_statistics"
)

RADII = [2, 4, 6]

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

METRICS = ["dice", "precision", "recall"]

CONDITION_ALIASES = {
    "Original": [
        "original",
    ],
    "Random_boundary_control": [
        "randomboundarycontrol",
        "randomboundary",
    ],
    "Random_image_control": [
        "randomimagecontrol",
        "randomimage",
    ],
    "Targeted_V4_boundary": [
        "targetedv4boundary",
        "targetedboundary",
        "targetedv4",
    ],
}


# ============================================================
# COLUMN DETECTION
# ============================================================

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, possible_names, description):
    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for name in possible_names:
        key = normalize_name(name)

        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not identify the {description} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def find_metric_column(df, metric):
    aliases = {
        "dice": [
            "dice",
            "dice_score",
            "mean_dice",
            "dice_coefficient",
        ],
        "precision": [
            "precision",
            "mean_precision",
        ],
        "recall": [
            "recall",
            "sensitivity",
            "mean_recall",
        ],
    }

    normalized = {
        normalize_name(col): col
        for col in df.columns
    }

    for alias in aliases[metric]:
        key = normalize_name(alias)

        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not identify the {metric} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def identify_columns(df):
    model_col = find_column(
        df,
        ["model", "model_name", "architecture"],
        "model",
    )

    condition_col = find_column(
        df,
        ["condition", "experiment_condition", "method"],
        "condition",
    )

    radius_col = find_column(
        df,
        [
            "radius",
            "inpaint_radius",
            "inpainting_radius",
            "perturbation_radius",
        ],
        "radius",
    )

    image_col = find_column(
        df,
        [
            "image_id",
            "image_name",
            "filename",
            "image_path",
            "patient_id",
            "case_id",
            "sample_id",
        ],
        "image identifier",
    )

    metric_cols = {
        metric: find_metric_column(df, metric)
        for metric in METRICS
    }

    return {
        "model": model_col,
        "condition": condition_col,
        "radius": radius_col,
        "image": image_col,
        "metrics": metric_cols,
    }


# ============================================================
# CONDITION STANDARDIZATION
# ============================================================

def standardize_condition(value):
    normalized = normalize_name(value)

    for canonical, aliases in CONDITION_ALIASES.items():
        if normalized in aliases:
            return canonical

    return None


# ============================================================
# STATISTICAL FUNCTIONS
# ============================================================

def bootstrap_mean_ci(
    differences,
    n_bootstrap=N_BOOTSTRAP,
    seed=RANDOM_SEED,
):
    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if len(differences) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    n = len(differences)

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=float,
    )

    for i in range(n_bootstrap):
        sample = rng.choice(
            differences,
            size=n,
            replace=True,
        )

        bootstrap_means[i] = np.mean(sample)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def calculate_rank_biserial(differences):
    """
    Matched-pairs rank-biserial correlation.

    Positive values indicate that the first condition
    in the difference calculation tends to score higher.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    nonzero = differences[differences != 0]

    if len(nonzero) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(nonzero),
        method="average",
    )

    positive_rank_sum = np.sum(
        ranks[nonzero > 0]
    )

    negative_rank_sum = np.sum(
        ranks[nonzero < 0]
    )

    total_rank_sum = np.sum(ranks)

    if total_rank_sum == 0:
        return 0.0

    return float(
        (positive_rank_sum - negative_rank_sum)
        / total_rank_sum
    )


def calculate_wilcoxon(differences):
    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if len(differences) == 0:
        return np.nan

    if np.all(differences == 0):
        return 1.0

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = wilcoxon(
                differences,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )

        return float(result.pvalue)

    except ValueError:
        return np.nan


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_adjust(p_values):
    """
    Holm-Bonferroni correction.
    NaN values remain NaN.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        len(p_values),
        np.nan,
        dtype=float,
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    sorted_adjusted = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for i, p in enumerate(sorted_p):
        value = (m - i) * p

        running_max = max(
            running_max,
            value,
        )

        sorted_adjusted[i] = min(
            running_max,
            1.0,
        )

    original_order_adjusted = np.empty(
        m,
        dtype=float,
    )

    original_order_adjusted[order] = sorted_adjusted

    adjusted[valid_indices] = original_order_adjusted

    return adjusted


# ============================================================
# PAIRING
# ============================================================

def get_condition_data(
    df,
    model,
    condition,
    radius,
    columns,
):
    model_col = columns["model"]
    condition_col = columns["condition"]
    radius_col = columns["radius"]

    selected = df[
        (df["_model_standard"] == model)
        & (df["_condition_standard"] == condition)
    ].copy()

    if condition == "Original":
        # Original images are the unmodified baseline.
        # Radius is not used to select the baseline.
        pass
    else:
        selected = selected[
            np.isclose(
                pd.to_numeric(
                    selected[radius_col],
                    errors="coerce",
                ),
                radius,
                equal_nan=False,
            )
        ]

    return selected


def create_paired_data(
    df,
    model,
    condition_a,
    condition_b,
    radius,
    metric,
    columns,
):
    image_col = columns["image"]
    metric_col = columns["metrics"][metric]

    data_a = get_condition_data(
        df,
        model,
        condition_a,
        radius,
        columns,
    )

    data_b = get_condition_data(
        df,
        model,
        condition_b,
        radius,
        columns,
    )

    data_a = data_a[
        [image_col, metric_col]
    ].copy()

    data_b = data_b[
        [image_col, metric_col]
    ].copy()

    data_a[metric_col] = pd.to_numeric(
        data_a[metric_col],
        errors="coerce",
    )

    data_b[metric_col] = pd.to_numeric(
        data_b[metric_col],
        errors="coerce",
    )

    if data_a[image_col].duplicated().any():
        raise ValueError(
            f"Duplicate image identifiers in {condition_a}, "
            f"model={model}, radius={radius}."
        )

    if data_b[image_col].duplicated().any():
        raise ValueError(
            f"Duplicate image identifiers in {condition_b}, "
            f"model={model}, radius={radius}."
        )

    paired = data_a.merge(
        data_b,
        on=image_col,
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    value_a = paired[
        f"{metric_col}_a"
    ].to_numpy(dtype=float)

    value_b = paired[
        f"{metric_col}_b"
    ].to_numpy(dtype=float)

    valid = (
        np.isfinite(value_a)
        & np.isfinite(value_b)
    )

    paired = paired.loc[valid].copy()

    value_a = value_a[valid]
    value_b = value_b[valid]

    return paired, value_a, value_b


# ============================================================
# ANALYSIS
# ============================================================

def main():
    print("=" * 70)
    print("JSRT CONTOUR SENSITIVITY V2: PAIRED STATISTICAL ANALYSIS")
    print("=" * 70)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{INPUT_CSV}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(INPUT_CSV)

    if df.empty:
        raise ValueError("Input CSV is empty.")

    print(f"\nInput file: {INPUT_CSV}")
    print(f"Rows loaded: {len(df)}")

    print("\nDetected columns:")
    columns = identify_columns(df)

    for name, value in columns.items():
        print(f"  {name}: {value}")

    # Standardize identifiers and conditions.
    df["_model_standard"] = (
        df[columns["model"]]
        .astype(str)
        .str.strip()
    )

    df["_condition_standard"] = (
        df[columns["condition"]]
        .apply(standardize_condition)
    )

    df[columns["radius"]] = pd.to_numeric(
        df[columns["radius"]],
        errors="coerce",
    )

    unknown_conditions = sorted(
        df.loc[
            df["_condition_standard"].isna(),
            columns["condition"],
        ].astype(str).unique()
    )

    if unknown_conditions:
        raise ValueError(
            "Unrecognized condition names found:\n"
            f"{unknown_conditions}\n"
            "Update CONDITION_ALIASES in the script."
        )

    models = sorted(
        df["_model_standard"].unique()
    )

    print("\nModels found:")
    for model in models:
        print(f"  {model}")

    print("\nConditions found:")
    for condition in sorted(
        df["_condition_standard"].unique()
    ):
        print(f"  {condition}")

    # Confirm the expected experiment conditions exist.
    required_conditions = set(
        CONDITION_ALIASES.keys()
    )

    available_conditions = set(
        df["_condition_standard"].unique()
    )

    missing_conditions = (
        required_conditions - available_conditions
    )

    if missing_conditions:
        raise ValueError(
            "Missing required experiment conditions:\n"
            f"{sorted(missing_conditions)}"
        )

    comparisons = [
        {
            "name": "Targeted_vs_Original",
            "condition_a": "Targeted_V4_boundary",
            "condition_b": "Original",
            "radii": RADII,
        },
        {
            "name": "Targeted_vs_Random_Boundary",
            "condition_a": "Targeted_V4_boundary",
            "condition_b": "Random_boundary_control",
            "radii": RADII,
        },
        {
            "name": "Targeted_vs_Random_Image",
            "condition_a": "Targeted_V4_boundary",
            "condition_b": "Random_image_control",
            "radii": RADII,
        },
    ]

    summary_rows = []
    paired_rows = []

    print("\nStarting paired analysis...")

    for model in models:
        print(f"\nMODEL: {model}")

        for metric in METRICS:
            for comparison in comparisons:
                for radius in comparison["radii"]:

                    condition_a = comparison["condition_a"]
                    condition_b = comparison["condition_b"]

                    paired, values_a, values_b = (
                        create_paired_data(
                            df=df,
                            model=model,
                            condition_a=condition_a,
                            condition_b=condition_b,
                            radius=radius,
                            metric=metric,
                            columns=columns,
                        )
                    )

                    if len(paired) == 0:
                        print(
                            f"  WARNING: No matched images for "
                            f"{metric}, {comparison['name']}, "
                            f"radius={radius}"
                        )

                        continue

                    # Positive difference means the targeted
                    # condition performed better.
                    differences = values_a - values_b

                    mean_a = float(np.mean(values_a))
                    mean_b = float(np.mean(values_b))

                    mean_difference = float(
                        np.mean(differences)
                    )

                    median_difference = float(
                        np.median(differences)
                    )

                    std_difference = float(
                        np.std(differences, ddof=1)
                    ) if len(differences) > 1 else 0.0

                    ci_lower, ci_upper = bootstrap_mean_ci(
                        differences,
                        seed=(
                            RANDOM_SEED
                            + len(summary_rows)
                        ),
                    )

                    p_value = calculate_wilcoxon(
                        differences
                    )

                    effect_size = calculate_rank_biserial(
                        differences
                    )

                    summary_rows.append({
                        "model": model,
                        "metric": metric,
                        "comparison": comparison["name"],
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "radius": radius,
                        "n_paired": len(differences),
                        "mean_condition_a": mean_a,
                        "mean_condition_b": mean_b,
                        "mean_paired_difference": mean_difference,
                        "median_paired_difference": median_difference,
                        "std_paired_difference": std_difference,
                        "bootstrap_95ci_lower": ci_lower,
                        "bootstrap_95ci_upper": ci_upper,
                        "wilcoxon_p": p_value,
                        "rank_biserial": effect_size,
                    })

                    image_col = columns["image"]

                    for i, (_, row) in enumerate(
                        paired.iterrows()
                    ):
                        paired_rows.append({
                            "model": model,
                            "metric": metric,
                            "comparison": comparison["name"],
                            "radius": radius,
                            "image_id": row[image_col],
                            "condition_a": condition_a,
                            "condition_b": condition_b,
                            "value_a": values_a[i],
                            "value_b": values_b[i],
                            "paired_difference_a_minus_b": differences[i],
                        })

                    print(
                        f"  {metric:9s} | "
                        f"{comparison['name']:30s} | "
                        f"r={radius} | "
                        f"n={len(differences):3d} | "
                        f"diff={mean_difference:+.5f} | "
                        f"p={p_value:.5g}"
                    )

    if not summary_rows:
        raise RuntimeError(
            "No statistical comparisons were produced. "
            "Check the CSV columns and condition labels."
        )

    summary = pd.DataFrame(summary_rows)

    # Holm correction is applied separately for each model
    # and metric, across all comparisons and radii.
    summary["holm_adjusted_p"] = np.nan

    for (model, metric), indices in summary.groupby(
        ["model", "metric"]
    ).groups.items():

        p_values = summary.loc[
            indices,
            "wilcoxon_p",
        ].to_numpy(dtype=float)

        summary.loc[
            indices,
            "holm_adjusted_p",
        ] = holm_adjust(p_values)

    summary["significant_holm_0_05"] = (
        summary["holm_adjusted_p"] < 0.05
    )

    paired_df = pd.DataFrame(paired_rows)

    # Save detailed outputs.
    summary_path = (
        OUTPUT_DIR
        / "contour_sensitivity_paired_statistics.csv"
    )

    paired_path = (
        OUTPUT_DIR
        / "contour_sensitivity_paired_differences.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    paired_df.to_csv(
        paired_path,
        index=False,
    )

    # A compact table for quick review.
    compact = summary[
        [
            "model",
            "metric",
            "comparison",
            "radius",
            "n_paired",
            "mean_paired_difference",
            "bootstrap_95ci_lower",
            "bootstrap_95ci_upper",
            "wilcoxon_p",
            "holm_adjusted_p",
            "rank_biserial",
            "significant_holm_0_05",
        ]
    ].copy()

    compact_path = (
        OUTPUT_DIR
        / "contour_sensitivity_statistics_compact.csv"
    )

    compact.to_csv(
        compact_path,
        index=False,
    )

    # ========================================================
    # FINAL CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"\nSummary rows: {len(summary)}")
    print(f"Paired difference rows: {len(paired_df)}")

    print("\nOutput files:")
    print(f"  {summary_path}")
    print(f"  {paired_path}")
    print(f"  {compact_path}")

    print("\nCOMPACT RESULTS")
    print("-" * 70)

    display_columns = [
        "model",
        "metric",
        "comparison",
        "radius",
        "n_paired",
        "mean_paired_difference",
        "holm_adjusted_p",
        "significant_holm_0_05",
    ]

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 220,
        "display.float_format", "{:.6f}".format,
    ):
        print(
            summary[display_columns].to_string(
                index=False
            )
        )

    print("\nInterpretation:")
    print(
        "Positive mean_paired_difference means the "
        "Targeted V4 boundary condition scored higher."
    )
    print(
        "Negative mean_paired_difference means the "
        "comparison condition scored higher."
    )
    print(
        "Use holm_adjusted_p for statistical significance "
        "after multiple-comparison correction."
    )
    print(
        "The confidence interval is a paired bootstrap "
        "95% CI for the mean difference."
    )

    print("\nNo images, masks, or model checkpoints were modified.")


if __name__ == "__main__":
    main()
