
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Training": ROOT / "data/splits/train_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/contrast_visualization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_contrast(row):
    image = cv2.imread(
        str(ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE
    )
    mask = cv2.imread(
        str(ROOT / row["mask_path"]), cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise FileNotFoundError(row["patient_id"])

    image = cv2.resize(
        image, (256, 256), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0

    mask = cv2.resize(
        mask, (256, 256), interpolation=cv2.INTER_NEAREST
    ) > 127

    image = (image - image.mean()) / (image.std() + 1e-8)

    lung = image[mask]
    background = image[~mask]

    return float(background.mean() - lung.mean())


fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for row_index, (dataset_name, csv_path) in enumerate(DATASETS.items()):
    df = pd.read_csv(csv_path)

    df["contrast"] = df.apply(calculate_contrast, axis=1)

    median_contrast = df["contrast"].median()

    selected = (
        df.assign(
            distance=(df["contrast"] - median_contrast).abs()
        )
        .nsmallest(3, "distance")
    )

    print(f"\n{dataset_name}")
    print(f"Median contrast: {median_contrast:.4f}")

    for col_index, (_, record) in enumerate(selected.iterrows()):
        image = cv2.imread(
            str(ROOT / record["image_path"]),
            cv2.IMREAD_GRAYSCALE
        )
        mask = cv2.imread(
            str(ROOT / record["mask_path"]),
            cv2.IMREAD_GRAYSCALE
        )

        image = cv2.resize(image, (256, 256))
        mask = cv2.resize(
            mask, (256, 256),
            interpolation=cv2.INTER_NEAREST
        )

        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        overlay[mask > 127] = (
            0.5 * overlay[mask > 127] +
            0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        axes[row_index, col_index].imshow(overlay)
        axes[row_index, col_index].set_title(
            f"{dataset_name}\n{record['patient_id']}\n"
            f"Contrast: {record['contrast']:.3f}"
        )
        axes[row_index, col_index].axis("off")

        print(
            f"{record['patient_id']}: "
            f"contrast={record['contrast']:.4f}"
        )

plt.tight_layout()

output_path = OUTPUT_DIR / "median_contrast_examples.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.close()

print(f"\nSaved visualization: {output_path}")
