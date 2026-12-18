
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_boundary_concentration/"
    "per_image_edge_concentration.csv"
)

OUTPUT_DIR = INPUT.parent
df = pd.read_csv(INPUT)

rng = np.random.default_rng(42)

metrics = [
    "top1pct_in_boundary",
    "boundary_gradient_mean",
    "boundary_pixel_fraction",
]

internal = df[df["dataset"] == "Internal_Test"]
jsrt = df[df["dataset"] == "JSRT"]

def cliff_delta(a, b):
    # Positive means values tend to be higher in b.
    comparisons = (
        b[:, None] > a[None, :]
    ).sum() - (
        b[:, None] < a[None, :]
    ).sum()

    return comparisons / (len(a) * len(b))


rows = []

for metric in metrics:

    a = internal[metric].dropna().to_numpy()
    b = jsrt[metric].dropna().to_numpy()

    observed_difference = b.mean() - a.mean()

    bootstrap_differences = []

    for _ in range(10000):
        sample_a = rng.choice(a, len(a), replace=True)
        sample_b = rng.choice(b, len(b), replace=True)

        bootstrap_differences.append(
            sample_b.mean() - sample_a.mean()
        )

    ci_low, ci_high = np.percentile(
        bootstrap_differences, [2.5, 97.5]
    )

    test = mannwhitneyu(
        a, b, alternative="two-sided"
    )

    rows.append({
        "metric": metric,
        "internal_mean": a.mean(),
        "jsrt_mean": b.mean(),
        "internal_median": np.median(a),
        "jsrt_median": np.median(b),
        "mean_difference_jsrt_minus_internal":
            observed_difference,
        "bootstrap_95ci_lower": ci_low,
        "bootstrap_95ci_upper": ci_high,
        "mann_whitney_p": test.pvalue,
        "cliffs_delta_jsrt_vs_internal":
            cliff_delta(a, b),
    })

results = pd.DataFrame(rows)

output = OUTPUT_DIR / "edge_concentration_statistical_tests.csv"
results.to_csv(output, index=False)

print("\nEDGE CONCENTRATION STATISTICAL TESTS")
print("=" * 75)
print(results.to_string(index=False))
print("\nSaved:", output)
