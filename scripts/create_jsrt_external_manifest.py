
from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd

IMAGE_DIR = Path("data/raw/jsrt/images")
MASK_DIR = Path("data/processed/jsrt_pfs_masks")
OUTPUT = Path("data/splits/jsrt_external_pfs.csv")


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    image_files = {
        path.stem: path for path in IMAGE_DIR.glob("*.jpg")
    }

    mask_files = {
        path.stem: path for path in MASK_DIR.glob("*.png")
    }

    print("Images found:", len(image_files))
    print("Masks found:", len(mask_files))

    if set(image_files) != set(mask_files):
        missing_masks = sorted(set(image_files) - set(mask_files))
        missing_images = sorted(set(mask_files) - set(image_files))

        raise RuntimeError(
            f"Image-mask mismatch.\n"
            f"Missing masks: {missing_masks}\n"
            f"Missing images: {missing_images}"
        )

    rows = []

    for patient_id in sorted(image_files):
        image_path = image_files[patient_id]
        mask_path = mask_files[patient_id]

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise RuntimeError(f"Cannot read files for {patient_id}")

        if image.shape != (256, 256):
            raise ValueError(
                f"Unexpected image shape: {patient_id} {image.shape}"
            )

        if mask.shape != (256, 256):
            raise ValueError(
                f"Unexpected mask shape: {patient_id} {mask.shape}"
            )

        if not set(np.unique(mask).tolist()).issubset({0, 255}):
            raise ValueError(
                f"Unexpected mask pixel values: {patient_id}"
            )

        if np.count_nonzero(mask) == 0:
            raise ValueError(f"Empty mask: {patient_id}")

        rows.append({
            "patient_id": patient_id,
            "image_path": image_path.as_posix(),
            "mask_path": mask_path.as_posix(),
            "source": "JSRT",
            "sha256": sha256_file(image_path)
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "patient_id",
            "image_path",
            "mask_path",
            "source",
            "sha256"
        ]
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\n===== JSRT EXTERNAL MANIFEST =====")
    print("Total matched pairs:", len(df))
    print("Unique patient IDs:", df["patient_id"].nunique())
    print("Source distribution:")
    print(df["source"].value_counts().to_string())
    print("\nManifest columns:", df.columns.tolist())
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
