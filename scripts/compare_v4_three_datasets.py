from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

# --------------------------------------------------
# V4 THREE-DATASET COMPARISON
# Read-only input; new output directory.
# --------------------------------------------------

INPUT = Path(
    "results/jsrt_diagnostics/v4_cross_dataset_comparison/"
    "v4_per_image_comparison.csv"
)

OUT = Path(
    "results/jsrt_diagnostics/v4_three_dataset_comparison"
)
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAP_ITERATIONS = 5000

METRICS = [
    "hysteresis_candidates",
    "dark_candidates",
    "bright_candidates",
    "ambiguous_candidates",
    "geometric_pair_options",
    "accepted_pairs",
    "paired_connected_components",
    "pair_density_per_10000_pixels",
    "hysteresis_density_per_10000_pixels",
    "dark_bright_candidate_ratio",
]

COMPARISONS = [
    ("Montgomery", "Shenzhen"),
    ("Montgomery", "JSRT"),
    ("Shenzhen", "JSRT"),
]

rng = np.random.default_rng(SEED)

df = pd.read_csv(INPUT)

# Recover the two internal sources from patient IDs.
def identify_source(row):
    if row["dataset"] == "JSRT":
        return "JSRT"

    pid = str(row["patient_id"])

    if pid.startswith("MC"):
        return "Montgomery"
    if pid.startswith("SZ"):
        return "Shenzhen"

    return "Unknown"

df["source_group"] = df.apply(identify_source, axis=1)

if (df["source_group"] == "Unknown").any():
    unknown = df.loc[
        df["source_group"] == "Unknown", "patient_id"
    ].tolist()
    raise ValueError(f"Unknown patient IDs: {unknown[:10]}")

groups = {
    name: df.loc[
        df["source_group"] == name, METRICS
    ].copy()
    for name in ["Montgomery", "Shenzhen", "JSRT"]
}

print("\nDATASET COUNTS")
for name, group in groups.items():
    print(f"{name}: {len(group)}")

# Confirm expected counts.
expected = {"Montgomery": 22, "Shenzhen": 85, "JSRT": 247}
for name, count in expected.items():
    if len(groups[name]) != count:
        raise ValueError(
            f"{name}: expected {count}, found {len(groups[name])}"
        )

# Descriptive statistics.
summary_rows = []

for metric in METRICS:
    for name, group in groups.items():
        values = group[metric].dropna().to_numpy(dtype=float)

        summary_rows.append({
            "metric": metric,
            "dataset": name,
            "n": len(values),
            "mean": np.mean(values),
            "std": np.std(values, ddof=1),
            "median": np.median(values),
            "q1": np.percentile(values, 25),
            "q3": np.percentile(values, 75),
        })

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "three_dataset_summary.csv", index=False)

# Omnibus Kruskal-Wallis tests.
omnibus_rows = []

for metric in METRICS:
    arrays = [
        groups[name][metric].dropna().to_numpy(dtype=float)
        for name in ["Montgomery", "Shenzhen", "JSRT"]
    ]

    statistic, p_value = kruskal(*arrays)

    omnibus_rows.append({
        "metric": metric,
        "kruskal_statistic": statistic,
        "p_value": p_value,
    })

omnibus = pd.DataFrame(omnibus_rows)

# Holm correction for the 10 omnibus tests.
def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)

    running_max = 0.0

    for rank, index in enumerate(order):
        value = (n - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    return adjusted

omnibus["holm_adjusted_p"] = holm_adjust(
    omnibus["p_value"].to_numpy()
)
omnibus["significant_holm_0_05"] = (
    omnibus["holm_adjusted_p"] < 0.05
)

omnibus.to_csv(OUT / "three_dataset_kruskal_wallis.csv", index=False)

# Pairwise comparisons.
pairwise_rows = []

for metric in METRICS:
    for group_a, group_b in COMPARISONS:
        a = groups[group_a][metric].dropna().to_numpy(dtype=float)
        b = groups[group_b][metric].dropna().to_numpy(dtype=float)

        u_stat, p_value = mannwhitneyu(
            a, b, alternative="two-sided"
        )

        # Cliff's delta: probability A > B minus probability A < B.
        # Positive means values tend to be higher in group A.
        comparisons = a[:, None] - b[None, :]
        cliffs_delta = (
            np.sum(comparisons > 0) -
            np.sum(comparisons < 0)
        ) / (len(a) * len(b))

        # Independent image-level bootstrap for mean difference B - A.
        bootstrap_differences = np.empty(
            BOOTSTRAP_ITERATIONS, dtype=float
        )

        for i in range(BOOTSTRAP_ITERATIONS):
            sample_a = rng.choice(a, size=len(a), replace=True)
            sample_b = rng.choice(b, size=len(b), replace=True)

            bootstrap_differences[i] = (
                np.mean(sample_b) - np.mean(sample_a)
            )

        ci_lower, ci_upper = np.percentile(
            bootstrap_differences, [2.5, 97.5]
        )

        pairwise_rows.append({
            "metric": metric,
            "group_a": group_a,
            "group_b": group_b,
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": np.mean(a),
            "mean_b": np.mean(b),
            "mean_difference_b_minus_a": np.mean(b) - np.mean(a),
            "median_a": np.median(a),
            "median_b": np.median(b),
            "mann_whitney_u": u_stat,
            "p_value": p_value,
            "cliffs_delta_a_vs_b": cliffs_delta,
            "bootstrap_95ci_lower": ci_lower,
            "bootstrap_95ci_upper": ci_upper,
        })

pairwise = pd.DataFrame(pairwise_rows)

# Holm correction across all 30 pairwise tests.
pairwise["holm_adjusted_p"] = holm_adjust(
    pairwise["p_value"].to_numpy()
)
pairwise["significant_holm_0_05"] = (
    pairwise["holm_adjusted_p"] < 0.05
)

pairwise.to_csv(
    OUT / "three_dataset_pairwise_tests.csv", index=False
)

print("\nOMNIBUS KRUSKAL-WALLIS RESULTS")
print(omnibus.to_string(index=False))

print("\nPAIRWISE RESULTS")
print(pairwise.to_string(index=False))

print(f"\nAll outputs saved to: {OUT}")
