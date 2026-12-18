
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "jsrt_diagnostics"
    / "jsrt_probability_audit.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "jsrt_diagnostics"

MODELS = [
    "unet",
    "attn_unet",
    "unet_plusplus",
    "attn_unetpp",
]


def main():
    print("=" * 70)
    print("PER-IMAGE JSRT PROBABILITY ACTIVATION ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "model",
        "patient_id",
        "viewer_left_mean",
        "viewer_right_mean",
        "viewer_left_pixels_ge_05",
        "viewer_right_pixels_ge_05",
        "viewer_left_coverage_pct",
        "viewer_right_coverage_pct",
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 988:
        raise ValueError(f"Expected 988 rows, found {len(df)}")

    if df["patient_id"].nunique() != 247:
        raise ValueError(
            f"Expected 247 patients, found {df['patient_id'].nunique()}"
        )

    # --------------------------------------------------
    # PER-IMAGE ANALYSIS
    # --------------------------------------------------

    df["left_active"] = df["viewer_left_pixels_ge_05"] > 0
    df["right_active"] = df["viewer_right_pixels_ge_05"] > 0

    df["both_lungs_active"] = (
        df["left_active"] & df["right_active"]
    )

    df["left_only_active"] = (
        df["left_active"] & ~df["right_active"]
    )

    df["right_only_active"] = (
        ~df["left_active"] & df["right_active"]
    )

    df["neither_lung_active"] = (
        ~df["left_active"] & ~df["right_active"]
    )

    df["coverage_difference_pct"] = (
        df["viewer_left_coverage_pct"]
        - df["viewer_right_coverage_pct"]
    ).abs()

    # --------------------------------------------------
    # MODEL-LEVEL SUMMARY
    # --------------------------------------------------

    summary_rows = []

    for model in MODELS:
        part = df[df["model"] == model].copy()

        summary_rows.append({
            "model": model,
            "images": len(part),

            "both_lungs_active": int(
                part["both_lungs_active"].sum()
            ),

            "left_only_active": int(
                part["left_only_active"].sum()
            ),

            "right_only_active": int(
                part["right_only_active"].sum()
            ),

            "neither_lung_active": int(
                part["neither_lung_active"].sum()
            ),

            "zero_left_images": int(
                (~part["left_active"]).sum()
            ),

            "zero_right_images": int(
                (~part["right_active"]).sum()
            ),

            "mean_left_coverage_pct":
                part["viewer_left_coverage_pct"].mean(),

            "median_left_coverage_pct":
                part["viewer_left_coverage_pct"].median(),

            "mean_right_coverage_pct":
                part["viewer_right_coverage_pct"].mean(),

            "median_right_coverage_pct":
                part["viewer_right_coverage_pct"].median(),

            "mean_coverage_difference_pct":
                part["coverage_difference_pct"].mean(),

            "median_coverage_difference_pct":
                part["coverage_difference_pct"].median(),

            "mean_left_probability":
                part["viewer_left_mean"].mean(),

            "mean_right_probability":
                part["viewer_right_mean"].mean(),
        })

    summary = pd.DataFrame(summary_rows)

    # --------------------------------------------------
    # EXTREME CASES
    # --------------------------------------------------

    extreme_parts = []

    for model in MODELS:
        part = df[df["model"] == model].copy()

        part = part.sort_values(
            "coverage_difference_pct",
            ascending=False,
        )

        part["activation_pattern"] = np.select(
            [
                part["both_lungs_active"],
                part["left_only_active"],
                part["right_only_active"],
                part["neither_lung_active"],
            ],
            [
                "Both lungs active",
                "Viewer-left only",
                "Viewer-right only",
                "Neither lung active",
            ],
            default="Unknown",
        )

        extreme_parts.append(part.head(10))

    extreme_cases = pd.concat(
        extreme_parts,
        ignore_index=True,
    )

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------

    summary_path = OUTPUT_DIR / "jsrt_activation_failure_summary.csv"

    per_image_path = OUTPUT_DIR / "jsrt_activation_per_image.csv"

    extreme_path = OUTPUT_DIR / "jsrt_activation_extreme_cases.csv"

    summary.to_csv(summary_path, index=False)

    df.to_csv(per_image_path, index=False)

    extreme_cases.to_csv(extreme_path, index=False)

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\nMODEL-LEVEL ACTIVATION FAILURE SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nTOP 10 LEFT/RIGHT ACTIVATION IMBALANCE CASES PER MODEL")

    for model in MODELS:
        print(f"\n{model.upper()}")

        part = extreme_cases[
            extreme_cases["model"] == model
        ]

        print(
            part[
                [
                    "patient_id",
                    "viewer_left_coverage_pct",
                    "viewer_right_coverage_pct",
                    "coverage_difference_pct",
                    "activation_pattern",
                ]
            ].round(4).to_string(index=False)
        )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Summary: {summary_path}")
    print(f"Per-image analysis: {per_image_path}")
    print(f"Extreme cases: {extreme_path}")


if __name__ == "__main__":
    main()
