
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INPUT = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_population_mean_profiles.csv"
)

OUTPUT_DIR = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "population_profile_plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

regions = [
    "apical",
    "diaphragmatic",
    "lateral",
    "mediastinal"
]

for side in ["left lung", "right lung"]:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10),
        sharex=True
    )

    axes = axes.flatten()

    for ax, region in zip(axes, regions):

        subset = df[
            (df["side"] == side) &
            (df["region"] == region)
        ].copy()

        subset["offset"] = pd.to_numeric(
            subset["offset"],
            errors="coerce"
        )

        subset = subset.sort_values("offset")

        x = subset["offset"].to_numpy()
        mean = subset["mean_intensity"].to_numpy()
        std = subset["std_intensity"].to_numpy()

        ax.plot(
            x,
            mean,
            linewidth=2,
            label="Population mean"
        )

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            alpha=0.2,
            label="±1 SD"
        )

        ax.axvline(
            0,
            linestyle="--",
            linewidth=1,
            label="Annotated contour"
        )

        ax.set_title(region.capitalize())
        ax.set_xlabel("Offset from contour (native DICOM pixels)")
        ax.set_ylabel("Mean native DICOM intensity")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"V6 Population Mean Boundary Profiles — {side}",
        fontsize=15
    )

    fig.tight_layout()

    filename = side.replace(" ", "_") + "_population_profiles.png"

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", OUTPUT_DIR / filename)

print("\nPopulation profile visualization completed.")
