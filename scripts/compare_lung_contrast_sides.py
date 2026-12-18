
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

IMAGE_SIZE = 256
MIDPOINT = IMAGE_SIZE // 2


def analyze_dataset(name, csv_path):
    df = pd.read_csv(csv_path)

    results = {
        "Viewer-left": [],
        "Viewer-right": []
    }

    for _, row in df.iterrows():
        image_path = ROOT / str(row["image_path"])
        mask_path = ROOT / str(row["mask_path"])

        image = cv2.imread(
            str(image_path), cv2.IMREAD_GRAYSCALE
        )
        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise FileNotFoundError(
                f"Could not read {row['patient_id']}"
            )

        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0

        mask = cv2.resize(
            mask, (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        normalized = (
            image - image.mean()
        ) / (image.std() + 1e-8)

        sides = {
            "Viewer-left": (slice(None), slice(0, MIDPOINT)),
            "Viewer-right": (slice(None), slice(MIDPOINT, None))
        }

        for side, region in sides.items():
            side_image = normalized[region]
            side_mask = mask[region] > 127

            lung = side_image[side_mask]
            background = side_image[~side_mask]

            lung_mean = lung.mean()
            background_mean = background.mean()

            results[side].append({
                "lung_mean": lung_mean,
                "background_mean": background_mean,
                "contrast": background_mean - lung_mean,
                "lung_std": lung.std()
            })

    print(f"\n{'=' * 55}")
    print(f"{name} — {len(df)} images")
    print(f"{'=' * 55}")

    for side, records in results.items():
        data = pd.DataFrame(records)
        contrast = data["contrast"].to_numpy()

        print(f"\n{side}")
        print(f"Lung mean:       {data['lung_mean'].mean():.4f}")
        print(f"Background mean: {data['background_mean'].mean():.4f}")
        print(f"Contrast:        {data['contrast'].mean():.4f}")
        print(f"Lung std:        {data['lung_std'].mean():.4f}")
        print(
            "Images with darker lungs: "
            f"{(contrast > 0).mean() * 100:.2f}%"
        )


for name, csv_path in DATASETS.items():
    analyze_dataset(name, csv_path)

print("\nSide-specific contrast analysis completed.")
