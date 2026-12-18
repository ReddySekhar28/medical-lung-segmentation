
import re
import csv
import math
from pathlib import Path

PFS_DIR = Path("data/raw/jsrt/points_download/points")
IMAGE_DIR = Path("data/raw/jsrt/images")
OUTPUT = Path("results/jsrt_pfs_audit.csv")

def extract_contours(file_path):
    content = file_path.read_text(encoding="utf-8")

    sections = re.split(r"(?m)^\s*\},?\s*$", content)

    contours = {
        "right lung": [],
        "left lung": []
    }

    for section in sections:
        label_match = re.search(
            r"\[Label=([^\]]+)\]", section
        )
        mode_match = re.search(
            r"\[LineMode=([^\]]+)\]", section
        )

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip()
        mode = mode_match.group(1).strip()

        if label not in contours or mode != "ClosedContour":
            continue

        points = re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*"
            r"([-+]?\d*\.?\d+)\s*\}",
            section
        )

        contour = [
            (float(x), float(y))
            for x, y in points
        ]

        contours[label].append(contour)

    return contours


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    pfs_files = sorted(PFS_DIR.glob("*.pfs"))
    images = {p.stem for p in IMAGE_DIR.glob("*.jpg")}

    print("PFS files:", len(pfs_files))
    print("JSRT images:", len(images))

    rows = []
    errors = []

    for pfs in pfs_files:
        patient_id = pfs.stem

        try:
            contours = extract_contours(pfs)

            row = {
                "patient_id": patient_id,
                "right_points": 0,
                "left_points": 0,
                "right_x_min": "",
                "right_x_max": "",
                "left_x_min": "",
                "left_x_max": "",
                "status": "PASS"
            }

            if patient_id not in images:
                errors.append(f"{patient_id}: matching image missing")

            for label in ("right lung", "left lung"):
                found = contours[label]

                if len(found) != 1:
                    errors.append(
                        f"{patient_id}: {label} has {len(found)} contours"
                    )
                    continue

                points = found[0]

                if len(points) < 3:
                    errors.append(
                        f"{patient_id}: {label} has fewer than 3 points"
                    )
                    continue

                if not all(
                    math.isfinite(x) and math.isfinite(y)
                    and 0 <= x < 1024 and 0 <= y < 1024
                    for x, y in points
                ):
                    errors.append(
                        f"{patient_id}: invalid coordinates in {label}"
                    )
                    continue

                xs = [p[0] for p in points]

                prefix = "right" if label == "right lung" else "left"

                row[f"{prefix}_points"] = len(points)
                row[f"{prefix}_x_min"] = min(xs)
                row[f"{prefix}_x_max"] = max(xs)

            if any(patient_id in e for e in errors):
                row["status"] = "CHECK"

            rows.append(row)

        except Exception as exc:
            errors.append(f"{patient_id}: {exc}")

    pfs_stems = {p.stem for p in pfs_files}

    for missing in sorted(images - pfs_stems):
        errors.append(f"{missing}: PFS file missing")

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys() if rows else []
        )
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(r["status"] == "PASS" for r in rows)

    print("\nAUDIT SUMMARY")
    print("Total PFS files:", len(pfs_files))
    print("Total matching images:", len(images))
    print("Passed:", passed)
    print("Files needing inspection:", len(rows) - passed)
    print("Errors:", len(errors))

    for error in errors[:30]:
        print("ERROR:", error)

    print("\nAudit saved to:", OUTPUT)


if __name__ == "__main__":
    main()
