
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}


def inspect(label, csv_path):
    df = pd.read_csv(csv_path)

    lung_means = []
    outside_means = []
    contrasts = []
    lung_stds = []

    for _, row in df.iterrows():
        image_path = ROOT / str(row["image_path"])
        mask_path = ROOT / str(row["mask_path"])

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise FileNotFoundError(
                f"Could not read: {row['patient_id']}"
            )

        image = cv2.resize(
            image, (256, 256), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0

        mask = cv2.resize(
            mask, (256, 256), interpolation=cv2.INTER_NEAREST
        )

        lung = mask > 127
        outside = ~lung

        normalized = (
            image - image.mean()
        ) / (image.std() + 1e-8)

        lung_mean = normalized[lung].mean()
        outside_mean = normalized[outside].mean()

        lung_means.append(lung_mean)
        outside_means.append(outside_mean)
        contrasts.append(outside_mean - lung_mean)
        lung_stds.append(normalized[lung].std())

    contrasts = np.array(contrasts)

    print(f"\n===== {label} ({len(df)} images) =====")
    print(f"Lung mean:       {np.mean(lung_means):.4f}")
    print(f"Outside mean:    {np.mean(outside_means):.4f}")
    print(f"Contrast:        {np.mean(contrasts):.4f}")
    print(f"Lung std:        {np.mean(lung_stds):.4f}")
    print(
        "Images with darker lungs: "
        f"{np.mean(contrasts > 0) * 100:.2f}%"
    )


for name, path in DATASETS.items():
    inspect(name, path)
