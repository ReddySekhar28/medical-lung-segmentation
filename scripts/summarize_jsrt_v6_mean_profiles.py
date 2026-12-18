
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_mean_profiles_per_image_region.csv"
)

OUTPUT = Path(
    "results/jsrt_diagnostics/native_dicom_boundary_profiles_v6/"
    "v6_population_mean_profiles.csv"
)

df = pd.read_csv(INPUT)

profile_columns = [
    col for col in df.columns
    if col.startswith("profile_")
]

print("=" * 75)
print("V6 POPULATION MEAN PROFILE SUMMARY")
print("=" * 75)

print("Input rows:", len(df))
print("Unique cases:", df["patient_id"].nunique())
print("Profile offsets:", len(profile_columns))
print("Sides:", sorted(df["side"].unique()))
print("Regions:", sorted(df["region"].unique()))

# Each row represents one image/side/region.
# Aggregate across images, not individual contour samples.
summary = (
    df.groupby(["side", "region"])[profile_columns]
    .agg(["mean", "std", "count"])
)

rows = []

for (side, region), group in df.groupby(["side", "region"]):
    for column in profile_columns:
        values = pd.to_numeric(group[column], errors="coerce").dropna()

        rows.append({
            "side": side,
            "region": region,
            "offset": column.replace("profile_", "").replace("_", "."),
            "independent_images_n": len(values),
            "mean_intensity": values.mean(),
            "std_intensity": values.std(ddof=1),
            "median_intensity": values.median(),
            "q25_intensity": values.quantile(0.25),
            "q75_intensity": values.quantile(0.75),
        })

result = pd.DataFrame(rows)

result.to_csv(OUTPUT, index=False)

print("\nPopulation profile summary:")
print(
    result.groupby(["side", "region"])["independent_images_n"]
    .first()
    .to_string()
)

print("\nSaved:", OUTPUT)
print("Total summary rows:", len(result))
print("=" * 75)
