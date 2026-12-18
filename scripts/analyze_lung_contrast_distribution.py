
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

SIDES = {
    "Viewer-left": (slice(None), slice(0, 128)),
    "Viewer-right": (slice(None), slice(128, 256)),
}

for dataset_name, csv_path in DATASETS.items():
    df = pd.read_csv(csv_path)
    records = []

    for _, row in df.iterrows():
        image_path = ROOT / str(row["image_path"])
        mask_path = ROOT / str(row["mask_path"])

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise FileNotFoundError(row["patient_id"])

        image = cv2.resize(
            image, (256, 256),
            interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0

        mask = cv2.resize(
            mask, (256, 256),
            interpolation=cv2.INTER_NEAREST
        )

        image = (image - image.mean()) / (image.std() + 1e-8)

        for side, region in SIDES.items():
            side_image = image[region]
            side_mask = mask[region] > 127

            lung = side_image[side_mask]
            background = side_image[~side_mask]

            records.append({
                "patient_id": row["patient_id"],
                "side": side,
                "contrast": background.mean() - lung.mean(),
                "lung_std": lung.std()
            })

    result = pd.DataFrame(records)

    print(f"\n{'=' * 55}")
    print(f"{dataset_name} — {len(df)} images")
    print(f"{'=' * 55}")

    for side in SIDES:
        subset = result[result["side"] == side]

        print(f"\n{side}")

        for metric in ["contrast", "lung_std"]:
            values = subset[metric]

            print(
                f"{metric:12s} "
                f"Mean={values.mean():.4f} "
                f"Median={values.median():.4f} "
                f"P25={values.quantile(0.25):.4f} "
                f"P75={values.quantile(0.75):.4f}"
            )

print("\nDistribution analysis completed.")
