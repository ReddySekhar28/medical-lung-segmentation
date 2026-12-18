
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "data/raw/jsrt/images"
OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/full_contour_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

if len(image_paths) != 247:
    raise RuntimeError(f"Expected 247 images, found {len(image_paths)}")

# Gemini's classification, indexed by sheet, row, column.
# Only non-Clear entries need explicit labels.
special = {
    (1, 4, 4): "Possible",
    (1, 6, 1): "Uncertain",

    (2, 3, 2): "Possible",
    (2, 8, 1): "Possible",

    (3, 1, 4): "Possible",
    (3, 4, 1): "Uncertain",
    (3, 6, 4): "Possible",

    (4, 1, 2): "Possible",
    (4, 6, 3): "Possible",
    (4, 7, 2): "Possible",

    (5, 1, 1): "Uncertain",
    (5, 1, 3): "Possible",
    (5, 5, 3): "Possible",
    (5, 7, 2): "Possible",

    (6, 5, 2): "Possible",
    (6, 7, 4): "Possible",

    (7, 6, 4): "Possible",
    (7, 7, 1): "Uncertain",
    (7, 8, 2): "Possible",

    (8, 3, 2): "Possible",
    (8, 4, 1): "Possible",
}

rows = []

for index, path in enumerate(image_paths):
    sheet = index // 32 + 1
    position = index % 32

    row = position // 4 + 1
    col = position % 4 + 1

    coordinate = (sheet, row, col)

    rows.append({
        "sheet": sheet,
        "row": row,
        "column": col,
        "tile_coordinate": f"S{sheet}_R{row}_C{col}",
        "image_filename": path.name,
        "image_path": str(path),
        "gemini_visual_classification": special.get(
            coordinate, "Clear"
        ),
        "classification_source": "Gemini contact-sheet visual estimate"
    })

output_path = OUTPUT_DIR / "jsrt_tile_filename_mapping.csv"

with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Images mapped:", len(rows))
print("Output:", output_path)

from collections import Counter
counts = Counter(
    item["gemini_visual_classification"] for item in rows
)

for label in ["Clear", "Possible", "Absent", "Uncertain"]:
    print(f"{label}: {counts[label]}")

assert counts["Clear"] == 226
assert counts["Possible"] == 17
assert counts["Uncertain"] == 4
assert counts["Absent"] == 0

print("Mapping and classification counts verified.")
