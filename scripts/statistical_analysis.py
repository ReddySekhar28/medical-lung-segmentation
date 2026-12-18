
import os
import pandas as pd
import numpy as np

from scipy.stats import wilcoxon, rankdata
from itertools import combinations
from statsmodels.stats.multitest import multipletests


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
N_BOOTSTRAP = 10000
ALPHA = 0.05

os.makedirs("results", exist_ok=True)
files = {
    "U-Net": "results/unet_test_metrics.csv",
    "Attention U-Net": "results/attn_unet_test_metrics.csv",
    "U-Net++": "results/unet_plusplus_test_metrics.csv",
    "Attention U-Net++": "results/attn_unetpp_test_metrics_recheck.csv"
}
data = {
    name: pd.read_csv(path)
    for name, path in files.items()
}

manifest = pd.read_csv("data/splits/test_internal_split.csv")


# ============================================================
# 1. DATA AND SAMPLE ALIGNMENT CHECKS
# ============================================================

print("\n========== DATA CHECK ==========")

reference = data["U-Net"]

for name, df in data.items():

    print(f"{name}: {len(df)} samples")

    if len(df) != 107:
        raise ValueError(f"Unexpected sample count for {name}")

    if not reference["patient_id"].equals(df["patient_id"]):
        raise ValueError(f"Patient order mismatch: {name}")

    if not reference["source"].equals(df["source"]):
        raise ValueError(f"Source order mismatch: {name}")

    if df.isna().any().any():
        raise ValueError(f"Missing values found in {name}")

# Compare evaluation order against the saved test manifest.
if len(manifest) != len(reference):
    raise ValueError("Manifest and evaluation row counts differ.")

if not manifest["patient_id"].reset_index(drop=True).equals(
    reference["patient_id"].reset_index(drop=True)
):
    raise ValueError("Manifest patient order does not match evaluation.")

if not manifest["source"].reset_index(drop=True).equals(
    reference["source"].reset_index(drop=True)
):
    raise ValueError("Manifest source order does not match evaluation.")

print("\nPASS: All four models have matching sample order.")
print("PASS: Evaluation order matches the test manifest.")
print("PASS: No missing values found.")

print("\nSource distribution:")
print(reference["source"].value_counts())


# ============================================================
# 2. STATISTICAL HELPER FUNCTIONS
# ============================================================

def rank_biserial_effect(a, b):
    """
    Matched-pairs rank-biserial correlation.
    Positive value means A tends to have higher values than B.
    """

    differences = np.asarray(a) - np.asarray(b)
    differences = differences[differences != 0]

    if len(differences) == 0:
        return 0.0

    ranks = rankdata(np.abs(differences))

    positive_rank_sum = ranks[differences > 0].sum()
    negative_rank_sum = ranks[differences < 0].sum()

    denominator = positive_rank_sum + negative_rank_sum

    if denominator == 0:
        return 0.0

    return (positive_rank_sum - negative_rank_sum) / denominator


def paired_bootstrap_ci(a, b, seed=SEED):
    """
    Percentile 95% bootstrap confidence interval
    for the paired mean difference A - B.
    """

    rng = np.random.default_rng(seed)

    differences = np.asarray(a) - np.asarray(b)
    n = len(differences)

    bootstrap_means = np.empty(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        sample = rng.choice(differences, size=n, replace=True)
        bootstrap_means[i] = np.mean(sample)

    lower = np.percentile(bootstrap_means, 2.5)
    upper = np.percentile(bootstrap_means, 97.5)

    return lower, upper


def paired_comparison(a, b):
    """
    Calculate paired Wilcoxon, effect size,
    mean difference, and bootstrap CI.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) != len(b):
        raise ValueError("Paired arrays have different lengths.")

    differences = a - b

    if np.allclose(differences, 0):
        statistic = 0.0
        p_value = 1.0
    else:
        test = wilcoxon(
            a,
            b,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )
        statistic = test.statistic
        p_value = test.pvalue

    effect = rank_biserial_effect(a, b)

    ci_low, ci_high = paired_bootstrap_ci(a, b)

    return {
        "N": len(a),
        "Mean A": np.mean(a),
        "Mean B": np.mean(b),
        "Mean difference A-B": np.mean(differences),
        "95% CI lower": ci_low,
        "95% CI upper": ci_high,
        "Rank-biserial effect": effect,
        "Wilcoxon statistic": statistic,
        "p-value": p_value
    }


# ============================================================
# 3. OVERALL PAIRWISE MODEL COMPARISONS
# ============================================================

def run_pairwise_analysis(metric, output_name):

    print(f"\n========== {metric.upper()} COMPARISONS ==========")

    results = []

    for (name_a, df_a), (name_b, df_b) in combinations(data.items(), 2):

        a = pd.to_numeric(df_a[metric], errors="raise").to_numpy()
        b = pd.to_numeric(df_b[metric], errors="raise").to_numpy()

        result = paired_comparison(a, b)

        result["Comparison"] = f"{name_a} vs {name_b}"

        results.append(result)

    results_df = pd.DataFrame(results)

    # Holm correction across the six comparisons for this metric.
    results_df["Holm adjusted p"] = multipletests(
        results_df["p-value"],
        method="holm"
    )[1]

    results_df["Significant"] = (
        results_df["Holm adjusted p"] < ALPHA
    )

    results_df = results_df[
        [
            "Comparison",
            "N",
            "Mean A",
            "Mean B",
            "Mean difference A-B",
            "95% CI lower",
            "95% CI upper",
            "Rank-biserial effect",
            "Wilcoxon statistic",
            "p-value",
            "Holm adjusted p",
            "Significant"
        ]
    ]

    print(results_df.to_string(index=False))

    output_path = f"results/{output_name}"

    results_df.to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")

    return results_df


# Primary metric
dice_results = run_pairwise_analysis(
    "dice",
    "dice_statistical_comparisons.csv"
)

# Boundary metrics
hd95_results = run_pairwise_analysis(
    "hd95_px",
    "hd95_statistical_comparisons.csv"
)

asd_results = run_pairwise_analysis(
    "asd_px",
    "asd_statistical_comparisons.csv"
)


# ============================================================
# 4. SOURCE-WISE DICE ANALYSIS
# ============================================================

print("\n========== SOURCE-WISE DICE ANALYSIS ==========")

subgroup_results = []

for source in ["Montgomery", "Shenzhen"]:

    print(f"\n--- {source} ---")

    source_indices = (
        reference["source"].to_numpy() == source
    )

    source_count = int(source_indices.sum())

    print(f"Samples: {source_count}")

    for (name_a, df_a), (name_b, df_b) in combinations(data.items(), 2):

        a = pd.to_numeric(
            df_a.loc[source_indices, "dice"],
            errors="raise"
        ).to_numpy()

        b = pd.to_numeric(
            df_b.loc[source_indices, "dice"],
            errors="raise"
        ).to_numpy()

        result = paired_comparison(a, b)

        result["Source"] = source
        result["Comparison"] = f"{name_a} vs {name_b}"

        subgroup_results.append(result)

subgroup_df = pd.DataFrame(subgroup_results)

# Holm correction separately within each source subgroup.
subgroup_df["Holm adjusted p"] = np.nan

for source in ["Montgomery", "Shenzhen"]:

    mask = subgroup_df["Source"] == source

    subgroup_df.loc[mask, "Holm adjusted p"] = multipletests(
        subgroup_df.loc[mask, "p-value"],
        method="holm"
    )[1]

subgroup_df["Significant"] = (
    subgroup_df["Holm adjusted p"] < ALPHA
)

print(subgroup_df.to_string(index=False))

subgroup_df.to_csv(
    "results/source_wise_dice_comparisons.csv",
    index=False
)

print("\nSaved: results/source_wise_dice_comparisons.csv")


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

print("\n========== OVERALL DICE MEANS ==========")

for name, df in data.items():

    print(
        f"{name:25s} "
        f"Mean Dice = {df['dice'].mean():.6f} "
        f"SD = {df['dice'].std():.6f}"
    )

print("\n========== ANALYSIS COMPLETE ==========")
print("All statistical result files were saved in results/.")
