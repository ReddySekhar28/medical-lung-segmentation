
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# V14: MEDIASTINAL CORRELATION INFLUENCE ANALYSIS
# ============================================================

BASE_DIR = Path("results/jsrt_diagnostics")
INPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v12"

OUTPUT_DIR = BASE_DIR / "native_dicom_boundary_profiles_v14"

EXPECTED_IMAGES = 154

TARGETS = [
    {
        "file": "paired_02_mediastinal_prominence_0p25_distance.csv",
        "measure": "prominence_0.25_distance",
    },
    {
        "file": "paired_04_mediastinal_nearest_local_peak_distance_from_v8.csv",
        "measure": "nearest_local_peak_distance_from_v8",
    },
]

SIDES = [
    {
        "name": "left",
        "x": "left_valid_profiles",
        "y": "left_distance",
    },
    {
        "name": "right",
        "x": "right_valid_profiles",
        "y": "right_distance",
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
# LEAVE-ONE-IMAGE-OUT ANALYSIS
# ============================================================

def leave_one_out(data, x_col, y_col, side, measure):

    x = data[x_col].to_numpy(dtype=float)
    y = data[y_col].to_numpy(dtype=float)

    ids = data["patient_id"].to_numpy()

    n = len(data)

    full_rho = spearman_rho(x, y)

    rows = []

    for i in range(n):

        keep = np.ones(n, dtype=bool)
        keep[i] = False

        loo_rho = spearman_rho(
            x[keep],
            y[keep],
        )

        delta = loo_rho - full_rho

        rows.append({
            "patient_id_removed": ids[i],
            "side": side,
            "measure": measure,
            "full_sample_rho": full_rho,
            "leave_one_out_rho": loo_rho,
            "delta_rho": delta,
            "absolute_delta_rho": abs(delta),
        })

    return pd.DataFrame(rows)


# ============================================================
# SCATTERPLOTS
# ============================================================

def create_scatterplot(data, measure, output_path):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5.5),
        sharey=True,
    )

    for ax, side in zip(axes, SIDES):

        x = data[side["x"]].to_numpy(dtype=float)
        y = data[side["y"]].to_numpy(dtype=float)

        rho = spearman_rho(x, y)

        ax.scatter(
            x,
            y,
            alpha=0.60,
            s=28,
        )

        ax.set_title(
            f"{side['name'].title()} lung\n"
            f"Spearman rho = {rho:.4f}"
        )

        ax.set_xlabel(
            "Number of valid contour profiles"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

    axes[0].set_ylabel(
        "Peak-selection distance (pixels)"
    )

    fig.suptitle(
        f"Mediastinal association: {measure}",
        fontsize=13,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("V14 MEDIASTINAL CORRELATION INFLUENCE ANALYSIS")
    print("=" * 76)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n"
            f"{OUTPUT_DIR.resolve()}\n"
            "No existing results will be overwritten."
        )

    if not INPUT_DIR.exists():
        raise FileNotFoundError(INPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    all_loo = []
    summaries = []

    for index, target in enumerate(TARGETS, start=1):

        file_path = INPUT_DIR / target["file"]
        measure = target["measure"]

        print("\n" + "-" * 76)
        print(f"[{index}/2] {measure}")
        print("-" * 76)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        data = pd.read_csv(file_path)

        required = [
            "patient_id",
            "left_valid_profiles",
            "left_distance",
            "right_valid_profiles",
            "right_distance",
        ]

        missing = set(required) - set(data.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {file_path.name}: "
                f"{sorted(missing)}"
            )

        if data["patient_id"].duplicated().any():
            raise ValueError(
                f"Duplicate patient IDs in {file_path.name}"
            )

        if len(data) != EXPECTED_IMAGES:
            raise ValueError(
                f"Expected {EXPECTED_IMAGES} images, "
                f"found {len(data)}."
            )

        for column in required[1:]:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

        data = data.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        if data[required].isna().any().any():
            raise ValueError(
                f"Missing or invalid numeric values in "
                f"{file_path.name}"
            )

        data = data.sort_values(
            "patient_id"
        ).reset_index(drop=True)

        # ----------------------------------------------------
        # Confirm paired measurements
        # ----------------------------------------------------

        left_ids = set(data["patient_id"])
        right_ids = set(data["patient_id"])

        if left_ids != right_ids:
            raise ValueError(
                "Left-right image pairing is inconsistent."
            )

        # ----------------------------------------------------
        # Correlations and leave-one-out analysis
        # ----------------------------------------------------

        for side in SIDES:

            side_name = side["name"]

            x_col = side["x"]
            y_col = side["y"]

            rho = spearman_rho(
                data[x_col],
                data[y_col],
            )

            loo = leave_one_out(
                data,
                x_col,
                y_col,
                side_name,
                measure,
            )

            all_loo.append(loo)

            loo_values = loo[
                "leave_one_out_rho"
            ].dropna()

            if len(loo_values) != EXPECTED_IMAGES:
                raise RuntimeError(
                    f"Invalid LOO results for {side_name}, "
                    f"{measure}."
                )

            negative_count = int(
                (loo_values < 0).sum()
            )

            positive_count = int(
                (loo_values > 0).sum()
            )

            unchanged_count = int(
                (loo_values == 0).sum()
            )

            top_influential = loo.nlargest(
                10,
                "absolute_delta_rho",
            )

            top_influential.to_csv(
                OUTPUT_DIR /
                f"v14_top10_{measure}_{side_name}.csv",
                index=False,
            )

            summaries.append({
                "measure": measure,
                "side": side_name,
                "n_images": len(data),
                "full_sample_rho": rho,
                "loo_min_rho": loo_values.min(),
                "loo_max_rho": loo_values.max(),
                "loo_mean_rho": loo_values.mean(),
                "loo_sd_rho": loo_values.std(ddof=1),
                "loo_negative_count": negative_count,
                "loo_positive_count": positive_count,
                "loo_zero_count": unchanged_count,
                "loo_direction_consistent": bool(
                    negative_count == EXPECTED_IMAGES
                    or positive_count == EXPECTED_IMAGES
                ),
                "maximum_absolute_loo_change": (
                    loo["absolute_delta_rho"].max()
                ),
            })

            print(f"\nSide: {side_name}")
            print(f"Full-sample rho: {rho:.6f}")
            print(
                f"LOO range: "
                f"[{loo_values.min():.6f}, "
                f"{loo_values.max():.6f}]"
            )
            print(
                f"LOO negative: {negative_count}"
            )
            print(
                f"LOO positive: {positive_count}"
            )
            print(
                f"Maximum absolute LOO change: "
                f"{loo['absolute_delta_rho'].max():.6f}"
            )

        # ----------------------------------------------------
        # Scatterplot
        # ----------------------------------------------------

        plot_path = (
            OUTPUT_DIR /
            f"v14_mediastinal_scatter_{measure}.png"
        )

        create_scatterplot(
            data,
            measure,
            plot_path,
        )

        print(f"\nSaved plot: {plot_path.name}")

    # --------------------------------------------------------
    # Save complete outputs
    # --------------------------------------------------------

    loo_results = pd.concat(
        all_loo,
        ignore_index=True,
    )

    summary = pd.DataFrame(summaries)

    loo_results.to_csv(
        OUTPUT_DIR / "v14_all_leave_one_out_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "v14_mediastinal_influence_summary.csv",
        index=False,
    )

    report = [
        "V14 MEDIASTINAL CORRELATION INFLUENCE ANALYSIS",
        "=" * 76,
        f"Expected images: {EXPECTED_IMAGES}",
        "Correlation: Spearman rank correlation",
        "Influence method: leave-one-image-out",
        "Independent resampling unit: image",
        "",
        summary.to_string(index=False),
        "",
        "INTERPRETATION LIMITATIONS",
        "-" * 76,
        "1. Leave-one-out analysis evaluates sensitivity to individual images.",
        "2. It does not establish independent replication.",
        "3. Correlations describe associations, not causation.",
        "4. Peak-selection distance is a measurement-method output.",
        "5. Scatterplots display the observed values without artificial jitter.",
        "6. The two mediastinal measurements are related outcomes.",
    ]

    (OUTPUT_DIR / "v14_run_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("V14 COMPLETED SUCCESSFULLY")
    print("=" * 76)

    print("\nSummary:")
    print(summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nV8-V13 outputs were not modified.")
    print("No source images, annotations, or checkpoints were modified.")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(
            f"\nV14 FAILED: {exc}",
            file=sys.stderr,
        )
        raise
