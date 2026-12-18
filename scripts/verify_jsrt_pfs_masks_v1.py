
import csv
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

manifest = Path("results/jsrt_pfs_masks_v1/jsrt_external_pfs.csv")

with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

errors = []
shapes = Counter()
foreground_counts = []

for row in rows:
    path = Path(row["mask_path"])

    try:
        with Image.open(path) as image:
            array = np.asarray(image.convert("L"))

        shapes[str(array.shape)] += 1

        values = set(np.unique(array).tolist())

        if array.shape != (1024, 1024):
            errors.append(f"{row['patient_id']}: incorrect shape")

        if not values.issubset({0, 1}):
            errors.append(f"{row['patient_id']}: non-binary values")

        if not np.any(array == 1):
            errors.append(f"{row['patient_id']}: empty mask")

        # Check foreground exists on both sides.
        midpoint = array.shape[1] // 2
        right_half = np.count_nonzero(array[:, :midpoint])
        left_half = np.count_nonzero(array[:, midpoint:])

        if right_half == 0 or left_half == 0:
            errors.append(f"{row['patient_id']}: one side is empty")

        foreground_counts.append(np.count_nonzero(array))

    except Exception as exc:
        errors.append(f"{row['patient_id']}: {exc}")

print("Manifest cases:", len(rows))
print("Mask dimensions:", dict(shapes))
print("Verified masks:", len(foreground_counts))
print("Errors:", len(errors))

if foreground_counts:
    print("Minimum foreground pixels:", min(foreground_counts))
    print("Maximum foreground pixels:", max(foreground_counts))
    print("Mean foreground pixels:", round(float(np.mean(foreground_counts)), 2))

for error in errors[:20]:
    print("ERROR:", error)

if errors:
    raise RuntimeError("Mask verification failed.")

print("\nALL MASKS PASSED BASIC VERIFICATION.")
