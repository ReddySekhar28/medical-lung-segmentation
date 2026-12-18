
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

datasets = {
    "Montgomery": DATA / "montgomery" / "masks",
    "Shenzhen": DATA / "shenzhen" / "masks"
}

for name, mask_folder in datasets.items():

    print(f"\n========== {name} ==========")

    mask_files = sorted(mask_folder.glob("*.png"))

    all_values = set()

    for mask_path in mask_files:

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            print("Unreadable:", mask_path.name)
            continue

        values = np.unique(mask)
        all_values.update(values.tolist())

    print("Masks checked:", len(mask_files))
    print("Unique pixel values:", sorted(all_values))
