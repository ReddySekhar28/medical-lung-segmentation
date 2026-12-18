
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "Internal_Test": ROOT / "data/splits/test_internal_split.csv",
    "JSRT": ROOT / "data/splits/jsrt_external_pfs.csv",
}

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_boundary_concentration"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def analyze_image(image_path, mask_path):
    image = cv2.imread(
        str(image_path), cv2.IMREAD_GRAYSCALE
    )
    mask = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise RuntimeError(
            f"Could not read image or mask:\n"
            f"{image_path}\n{mask_path}"
        )

    if image.shape != mask.shape:
        raise ValueError(
            f"Dimension mismatch: {image.shape}, {mask.shape}"
        )

    mask = (mask > 127).astype(np.uint8)

    # Three-pixel band around the ground-truth lung boundary.
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=3)
    eroded = cv2.erode(mask, kernel, iterations=3)

    boundary_band = dilated != eroded
    lung_interior = (mask == 1) & (~boundary_band)
    outside = (mask == 0) & (~boundary_band)

    image_float = image.astype(np.float32)

    gx = cv2.Sobel(
        image_float, cv2.CV_32F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        image_float, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = np.sqrt(gx**2 + gy**2)

    threshold = np.percentile(gradient, 99)
    strongest = gradient >= threshold

    total_candidates = int(strongest.sum())

    def candidate_fraction(region):
        count = int((strongest & region).sum())
        return (
            count / total_candidates
            if total_candidates else 0.0
        )

    return {
        "image_filename": image_path.name,
        "gradient_p99_threshold": float(threshold),
        "boundary_gradient_mean": float(
            gradient[boundary_band].mean()
        ),
        "interior_gradient_mean": float(
            gradient[lung_interior].mean()
        ),
        "outside_gradient_mean": float(
            gradient[outside].mean()
        ),
        "top1pct_in_boundary": candidate_fraction(
            boundary_band
        ),
        "top1pct_in_lung_interior": candidate_fraction(
            lung_interior
        ),
        "top1pct_outside_lung": candidate_fraction(
            outside
        ),
        "boundary_pixel_fraction": float(
            boundary_band.mean()
        ),
    }


all_rows = []

for dataset_name, manifest_path in DATASETS.items():

    df = pd.read_csv(manifest_path)
    print(f"\nProcessing {dataset_name}: {len(df)} images")

    for index, item in df.iterrows():

        image_path = resolve_path(item["image_path"])
        mask_path = resolve_path(item["mask_path"])

        result = analyze_image(image_path, mask_path)
        result["dataset"] = dataset_name
        all_rows.append(result)

        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(df)}")

results = pd.DataFrame(all_rows)

per_image_path = OUTPUT_DIR / "per_image_edge_concentration.csv"
results.to_csv(per_image_path, index=False)

summary = (
    results.groupby("dataset")
    .agg({
        "gradient_p99_threshold": "mean",
        "boundary_gradient_mean": "mean",
        "interior_gradient_mean": "mean",
        "outside_gradient_mean": "mean",
        "top1pct_in_boundary": "mean",
        "top1pct_in_lung_interior": "mean",
        "top1pct_outside_lung": "mean",
        "boundary_pixel_fraction": "mean",
    })
    .reset_index()
)

summary_path = OUTPUT_DIR / "edge_concentration_summary.csv"
summary.to_csv(summary_path, index=False)

print("\n==========================================")
print("EDGE CONCENTRATION SUMMARY")
print("==========================================")
print(summary.to_string(index=False))

print("\nPer-image results:", per_image_path)
print("Summary:", summary_path)
print("\nAnalysis completed. No source files modified.")
