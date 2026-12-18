
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

datasets = {
    "Montgomery": {
        "images": DATA / "montgomery" / "CXR_png",
        "masks": DATA / "montgomery" / "masks",
    },
    "Shenzhen": {
        "images": DATA / "shenzhen" / "CXR_png",
        "masks": DATA / "shenzhen" / "masks",
    }
}

for name, paths in datasets.items():

    print(f"\n========== {name} ==========")

    image_files = sorted(paths["images"].glob("*.png"))

    checked = 0
    mismatches = []

    for image_path in image_files:

        if name == "Montgomery":
            mask_name = image_path.name
        else:
            mask_name = image_path.stem + "_mask.png"

        mask_path = paths["masks"] / mask_name

        if not mask_path.exists():
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print("Unreadable file:", image_path.name)
            continue

        checked += 1

        if image.shape != mask.shape:
            mismatches.append(image_path.name)

    print("Matched pairs checked:", checked)
    print("Dimension mismatches:", len(mismatches))

    if mismatches:
        print("Files with mismatched dimensions:")
        for filename in mismatches:
            print(filename)
    else:
        print("All checked image-mask dimensions match!")
