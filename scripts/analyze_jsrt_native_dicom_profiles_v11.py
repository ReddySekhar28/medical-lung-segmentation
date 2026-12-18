
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# V11: INFLUENCE AND CORRELATION STABILITY ANALYSIS
# ============================================================

BASE_DIR = Path("results/jsrt_diagnostics")

INPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v9_retry1"

V9_ASSOCIATION_FILE = (
    INPUT_DIR / "v9_profile_count_associations.csv"
)

V9_IMAGE_FILE = (
    INPUT_DIR / "v9_per_image_peak_methods.csv"
)

OUTPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v11"

EXPECTED_N = 154
RHO_TOLERANCE = 1e-6


# Exact four associations that remained significant after V10.
TARGETS = [
    {
        "side": "right lung",
        "region": "lateral",
        "measure": "prominence_0.50_distance",
        "column": "nearest_peak_prominence_0.50_distance_from_v8",
    },
    {
        "side": "right lung",
        "region": "mediastinal",
        "measure": "prominence_0.25_distance",
        "column": "nearest_peak_prominence_0.25_distance_from_v8",
    },
    {
        "side": "right lung",
        "region": "lateral",
        "measure": "prominence_0.25_distance",
        "column": "nearest_peak_prominence_0.25_distance_from_v8",
    },
    {
        "side": "right lung",
        "region": "mediastinal",
        "measure": "nearest_local_peak_distance_from_v8",
        "column": "nearest_local_peak_distance_from_v8",
    },
]


# ============================================================
# SPEARMAN CORRELATION WITHOUT SCIPY
# ============================================================

def spearman_rho(x, y):

    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan

    rank_x = x.rank(method="average").to_numpy()
    rank_y = y.rank(method="average").to_numpy()

    return float(np.corrcoef(rank_x, rank_y)[0, 1])


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("V11 IMAGE-LEVEL INFLUENCE AND STABILITY ANALYSIS")
    print("=" * 72)

    if not V9_IMAGE_FILE.exists():
        raise FileNotFoundError(V9_IMAGE_FILE)

    if not V9_ASSOCIATION_FILE.exists():
        raise FileNotFoundError(V9_ASSOCIATION_FILE)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n{OUTPUT_DIR.resolve()}\n"
            "Previous outputs will not be overwritten."
        )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    image_data = pd.read_csv(V9_IMAGE_FILE)
    v9_associations = pd.read_csv(V9_ASSOCIATION_FILE)

    required_image_columns = [
        "patient_id",
        "side",
        "region",
        "valid_profiles",
    ]

    for target in TARGETS:
        required_image_columns.append(target["column"])

    missing = set(required_image_columns) - set(image_data.columns)

    if missing:
        raise ValueError(
            f"Image-level CSV missing columns: {sorted(missing)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    all_loo_results = []
    summary_rows = []

    # --------------------------------------------------------
    # Analyze each significant association
    # --------------------------------------------------------

    for target_index, target in enumerate(TARGETS, start=1):

        side = target["side"]
        region = target["region"]
        measure = target["measure"]
        outcome_column = target["column"]

        print("\n" + "-" * 72)
        print(f"[{target_index}/4] {side} | {region} | {measure}")
        print("-" * 72)

        subset = image_data[
            (image_data["side"] == side)
            & (image_data["region"] == region)
        ].copy()

        subset["valid_profiles"] = pd.to_numeric(
            subset["valid_profiles"],
            errors="coerce",
        )

        subset[outcome_column] = pd.to_numeric(
            subset[outcome_column],
            errors="coerce",
        )

        subset = subset.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        subset = subset.dropna(
            subset=[
                "patient_id",
                "valid_profiles",
                outcome_column,
            ]
        ).reset_index(drop=True)

        if subset["patient_id"].duplicated().any():
            raise ValueError(
                f"Duplicate image IDs in {side} {region}."
            )

        n = len(subset)

        if n != EXPECTED_N:
            raise ValueError(
                f"Expected {EXPECTED_N} images for {side} {region}, "
                f"found {n}."
            )

        x = subset["valid_profiles"].to_numpy(dtype=float)
        y = subset[outcome_column].to_numpy(dtype=float)

        full_rho = spearman_rho(x, y)

        # Verify against original V9 result.
        original = v9_associations[
            (v9_associations["side"] == side)
            & (v9_associations["region"] == region)
            & (v9_associations["measure"] == measure)
        ]

        if len(original) != 1:
            raise ValueError(
                f"Expected exactly one V9 association for {measure}; "
                f"found {len(original)}."
            )

        v9_rho = float(original.iloc[0]["spearman_rho"])

        rho_difference = abs(full_rho - v9_rho)

        if rho_difference > RHO_TOLERANCE:
            raise ValueError(
                f"Recalculated correlation does not match V9 for "
                f"{measure}: V9={v9_rho}, recalculated={full_rho}"
            )

        # ----------------------------------------------------
        # Leave-one-image-out analysis
        # ----------------------------------------------------

        loo_values = []

        for i in range(n):

            keep = np.ones(n, dtype=bool)
            keep[i] = False

            loo_rho = spearman_rho(
                x[keep],
                y[keep],
            )

            delta_rho = loo_rho - full_rho

            record = {
                "side": side,
                "region": region,
                "measure": measure,
                "omitted_image": subset.loc[i, "patient_id"],
                "omitted_valid_profiles": x[i],
                "omitted_distance_px": y[i],
                "full_sample_rho": full_rho,
                "leave_one_out_rho": loo_rho,
                "delta_rho": delta_rho,
                "absolute_delta_rho": abs(delta_rho),
            }

            loo_values.append(record)
            all_loo_results.append(record)

        loo_df = pd.DataFrame(loo_values)

        valid_loo = loo_df[
            np.isfinite(loo_df["leave_one_out_rho"])
        ].copy()

        if valid_loo.empty:
            raise RuntimeError(
                f"No valid leave-one-out correlations for {measure}."
            )

        direction_stable = int(
            np.sum(valid_loo["leave_one_out_rho"] < 0)
        )

        most_influential = valid_loo.loc[
            valid_loo["absolute_delta_rho"].idxmax()
        ]

        summary_rows.append({
            "side": side,
            "region": region,
            "measure": measure,
            "n_images": n,
            "v9_rho": v9_rho,
            "recalculated_rho": full_rho,
            "recalculation_difference": rho_difference,
            "loo_valid_count": len(valid_loo),
            "loo_min_rho": valid_loo["leave_one_out_rho"].min(),
            "loo_max_rho": valid_loo["leave_one_out_rho"].max(),
            "loo_mean_rho": valid_loo["leave_one_out_rho"].mean(),
            "loo_median_rho": valid_loo["leave_one_out_rho"].median(),
            "loo_sd_rho": valid_loo["leave_one_out_rho"].std(ddof=1),
            "loo_all_negative": bool(
                (valid_loo["leave_one_out_rho"] < 0).all()
            ),
            "loo_negative_count": direction_stable,
            "loo_nonnegative_count": int(
                np.sum(valid_loo["leave_one_out_rho"] >= 0)
            ),
            "maximum_absolute_delta_rho": (
                most_influential["absolute_delta_rho"]
            ),
            "most_influential_image": (
                most_influential["omitted_image"]
            ),
        })

        # ----------------------------------------------------
        # Scatterplot
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.scatter(
            x,
            y,
            alpha=0.7,
        )

        # Descriptive linear trend, not a fitted inferential model.
        slope, intercept = np.polyfit(x, y, 1)

        line_x = np.linspace(x.min(), x.max(), 100)
        line_y = slope * line_x + intercept

        ax.plot(
            line_x,
            line_y,
            linestyle="--",
            linewidth=1.5,
        )

        ax.set_xlabel("Number of valid contour profiles")
        ax.set_ylabel("Peak-selection distance from V8 (pixels)")

        ax.set_title(
            f"{side.title()} — {region.title()}\n"
            f"{measure}\n"
            f"Spearman rho = {full_rho:.3f}, N = {n}"
        )

        ax.grid(alpha=0.25)
        fig.tight_layout()

        plot_name = (
            f"{target_index:02d}_{region}_"
            f"{measure.replace('.', 'p')}.png"
        )

        fig.savefig(
            OUTPUT_DIR / plot_name,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Images: {n}")
        print(f"V9 rho: {v9_rho:.6f}")
        print(f"Recalculated rho: {full_rho:.6f}")
        print(
            f"Leave-one-out range: "
            f"{valid_loo['leave_one_out_rho'].min():.6f} to "
            f"{valid_loo['leave_one_out_rho'].max():.6f}"
        )
        print(
            f"Negative leave-one-out correlations: "
            f"{direction_stable}/{len(valid_loo)}"
        )
        print(
            f"Most influential image: "
            f"{most_influential['omitted_image']}"
        )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    loo_results = pd.DataFrame(all_loo_results)
    summary = pd.DataFrame(summary_rows)

    loo_results.to_csv(
        OUTPUT_DIR / "v11_leave_one_image_out_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "v11_correlation_stability_summary.csv",
        index=False,
    )

    # Top 10 influential observations per association.
    influential = (
        loo_results.sort_values(
            ["measure", "absolute_delta_rho"],
            ascending=[True, False],
        )
        .groupby("measure", group_keys=False)
        .head(10)
    )

    influential.to_csv(
        OUTPUT_DIR / "v11_top_influential_images.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report = [
        "V11 IMAGE-LEVEL INFLUENCE AND STABILITY ANALYSIS",
        "=" * 72,
        "Analysis: Leave-one-image-out Spearman correlation",
        "Predictor: valid_profiles",
        "Observations: individual JSRT image-region records",
        "",
        summary.to_string(index=False),
        "",
        "INTERPRETATION NOTES",
        "-" * 72,
        "1. Each leave-one-out result omits one image and recalculates "
        "Spearman correlation.",
        "2. Delta rho is leave-one-out rho minus full-sample rho.",
        "3. A stable negative direction does not establish causality.",
        "4. Leave-one-out stability does not replace independent "
        "replication.",
        "5. The linear trend in scatterplots is descriptive.",
        "6. These four associations were selected after V10 FDR "
        "correction; this follow-up is a sensitivity analysis.",
        "7. No images, annotations, or model checkpoints are modified.",
    ]

    (OUTPUT_DIR / "v11_run_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("V11 COMPLETED SUCCESSFULLY")
    print("=" * 72)

    print(summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nPrevious V8, V9, and V10 outputs were not modified.")
    print("No images, PFS annotations, or checkpoints were modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nV11 FAILED: {exc}", file=sys.stderr)
        raise
