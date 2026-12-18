
import re
import csv
from pathlib import Path
from PIL import Image

IMAGE_DIR = Path("data/raw/jsrt/images")
PFS_DIR = Path("data/raw/jsrt/points_download/points")
OUTPUT_DIR = Path("results/jsrt_pfs_validation_v1")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def polygon_area(points):
    total = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0

def extract_contours(path):
    content = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.finditer(
        r"\{\s*\[Label=([^\]]+)\](.*?)\n\}",
        content,
        re.S,
    )

    contours = {}

    for match in blocks:
        label = match.group(1).strip()

        if label not in ("right lung", "left lung"):
            continue

        points = [
            (float(x), float(y))
            for x, y in re.findall(
                r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
                match.group(2),
            )
        ]

        contours[label] = points

    return contours

image_files = sorted(IMAGE_DIR.glob("*.jpg"))
rows = []

for image_path in image_files:
    case_id = image_path.stem
    pfs_path = PFS_DIR / f"{case_id}.pfs"
    errors = []

    if not pfs_path.exists():
        rows.append({
            "case": case_id,
            "status": "FAIL",
            "right_points": 0,
            "left_points": 0,
            "right_area": 0,
            "left_area": 0,
            "right_centroid_x": "",
            "left_centroid_x": "",
            "errors": "Missing PFS",
        })
        continue

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        contours = extract_contours(pfs_path)

        if set(contours) != {"right lung", "left lung"}:
            errors.append("Missing lung contour")

        details = {}

        for label in ("right lung", "left lung"):
            points = contours.get(label, [])

            if len(points) < 3:
                errors.append(f"{label}: fewer than 3 points")
                details[label] = (0, 0, "")
                continue

            outside = [
                (x, y) for x, y in points
                if not (0 <= x <= 1023 and 0 <= y <= 1023)
            ]

            if outside:
                errors.append(f"{label}: coordinates outside 0-1023")

            area = polygon_area(points)

            if area <= 0:
                errors.append(f"{label}: zero polygon area")

            centroid_x = sum(x for x, y in points) / len(points)

            details[label] = (len(points), area, centroid_x)

        right_x = details["right lung"][2]
        left_x = details["left lung"][2]

        if right_x != "" and left_x != "" and right_x >= left_x:
            errors.append("Unexpected left/right contour ordering")

        status = "PASS" if not errors else "FAIL"

        rows.append({
            "case": case_id,
            "status": status,
            "right_points": details["right lung"][0],
            "left_points": details["left lung"][0],
            "right_area": round(details["right lung"][1], 2),
            "left_area": round(details["left lung"][1], 2),
            "right_centroid_x": right_x,
            "left_centroid_x": left_x,
            "errors": "; ".join(errors),
        })

    except Exception as exc:
        rows.append({
            "case": case_id,
            "status": "FAIL",
            "right_points": 0,
            "left_points": 0,
            "right_area": 0,
            "left_area": 0,
            "right_centroid_x": "",
            "left_centroid_x": "",
            "errors": str(exc),
        })

csv_path = OUTPUT_DIR / "jsrt_pfs_validation.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

passed = sum(row["status"] == "PASS" for row in rows)
failed = len(rows) - passed

print("Total JPG images:", len(image_files))
print("Passed:", passed)
print("Failed:", failed)
print("Validation CSV:", csv_path)

if failed:
    print("\nFirst 20 failures:")
    for row in [r for r in rows if r["status"] == "FAIL"][:20]:
        print(row["case"], "-", row["errors"])
