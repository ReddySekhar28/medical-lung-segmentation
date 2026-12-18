
import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6"
)

INPUT = BASE / "v6_population_mean_profiles.csv"
OUTPUT_DIR = BASE / "population_profile_plots_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

regions = ["apical", "diaphragmatic", "lateral", "mediastinal"]

def parse_offset(value):
    value = str(value).strip()

    if value.startswith("m"):
        return -float(value[1:])

    if value.startswith("p"):
        return float(value[1:])

    raise ValueError(f"Invalid offset label: {value}")

    sign, whole, fraction = match.groups()
    number = float(f"{whole}.{fraction}")
    return -number if sign == "m" else number


df["offset_numeric"] = df["offset"].apply(parse_offset)

assert df["offset_numeric"].nunique() == 121
assert df["offset_numeric"].min() == -15.0
assert df["offset_numeric"].max() == 15.0

for side in ["left lung", "right lung"]:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

    for ax, region in zip(axes.flatten(), regions):
        subset = df[
            (df["side"] == side) &
            (df["region"] == region)
        ].copy()

        subset = subset.sort_values("offset_numeric")

        x = subset["offset_numeric"].to_numpy(dtype=float)
        mean = subset["mean_intensity"].to_numpy(dtype=float)
        std = subset["std_intensity"].to_numpy(dtype=float)

        valid = (
            pd.notna(x) &
            pd.notna(mean) &
            pd.notna(std)
        )

        x, mean, std = x[valid], mean[valid], std[valid]

        if len(x) != 121:
            raise ValueError(
                f"Expected 121 points for {side}, {region}; got {len(x)}"
            )

        n = int(subset["independent_images_n"].iloc[0])

        ax.plot(x, mean, linewidth=2, label="Population mean")
        ax.fill_between(x, mean - std, mean + std,
                        alpha=0.20, label="±1 SD")
        ax.axvline(0, linestyle="--", color="black",
                   linewidth=1, label="Annotated contour")

        ax.set_xlim(-15, 15)
        ax.set_title(f"{region.capitalize()} (N={n})")
        ax.set_xlabel("Offset from contour (native DICOM pixels)")
        ax.set_ylabel("Mean native DICOM intensity")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

        print(
            f"PASS | {side} | {region} | N={n} | "
            f"points={len(x)} | "
            f"intensity={mean.min():.2f}–{mean.max():.2f}"
        )

    fig.suptitle(
        f"V6 Population Mean Boundary Profiles — {side}",
        fontsize=15
    )
    fig.tight_layout()

    filename = side.replace(" ", "_") + "_population_profiles_v2.png"
    fig.savefig(OUTPUT_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", OUTPUT_DIR / filename)

print("\nAll population profile plots generated successfully.")
