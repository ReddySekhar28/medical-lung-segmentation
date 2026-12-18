
import re
import csv
import cv2
import numpy as np
import pydicom

from pathlib import Path


PFS_DIR = Path("data/raw/jsrt/points_download/points")
DICOM_DIR = Path("data/raw/jsrt_original_dicom/Nodule154images")

OUTPUT_DIR = Path(
    "results/jsrt_diagnostics/pfs_native_coordinate_mapping_v4_retry"
)

PATIENT_IDS = [
    "JPCLN001",
    "JPCLN010",
    "JPCLN050",
    "JPCLN100",
    "JPCLN154",
]

PFS_SIZE = 1024
DICOM_SIZE = 2048
TRANSLATIONS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def extract_lung_contours(file_path):
    content = file_path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^\s*\},?\s*$", content)

    contours = {"right lung": [], "left lung": []}

    for section in sections:
        label_match = re.search(r"\[Label=([^\]]+)\]", section)
        mode_match = re.search(r"\[LineMode=([^\]]+)\]", section)

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip()
        mode = mode_match.group(1).strip()

        if label not in contours or mode != "ClosedContour":
            continue

        points = re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
            section
        )

        contour = np.array(
            [[float(x), float(y)] for x, y in points],
            dtype=np.float32
        )
        contours[label].append(contour)

    for label, contour_list in contours.items():
        if len(contour_list) != 1:
            raise ValueError(
                f"{label}: expected one contour, found {len(contour_list)}"
            )

        contour = contour_list[0]

        if len(contour) < 3:
            raise ValueError(f"{label}: insufficient points")

        if not np.isfinite(contour).all():
            raise ValueError(f"{label}: non-finite coordinates")

        if np.any(contour < 0) or np.any(contour > PFS_SIZE):
            raise ValueError(f"{label}: coordinates outside PFS canvas")

    return contours


def load_dicom(dicom_path):
    ds = pydicom.dcmread(str(dicom_path))
    image = ds.pixel_array.astype(np.float32)

    if image.shape != (DICOM_SIZE, DICOM_SIZE):
        raise ValueError(f"Unexpected DICOM shape: {image.shape}")

    wc = ds.WindowCenter
    ww = ds.WindowWidth

    if isinstance(wc, (pydicom.multival.MultiValue, list, tuple)):
        wc = wc[0]

    if isinstance(ww, (pydicom.multival.MultiValue, list, tuple)):
        ww = ww[0]

    wc = float(wc)
    ww = float(ww)

    if ww <= 1:
        raise ValueError(f"Invalid WindowWidth: {ww}")

    lower = wc - 0.5 - (ww - 1) / 2
    upper = wc - 0.5 + (ww - 1) / 2

    display = np.clip(image, lower, upper)
    display = ((display - lower) / (upper - lower) * 255.0)
    display = np.clip(display, 0, 255).astype(np.uint8)

    return image, display, ds


def transform_contour(contour, dx=0.0, dy=0.0):
    transformed = contour.copy()
    transformed[:, 0] = transformed[:, 0] * 2.0 + dx
    transformed[:, 1] = transformed[:, 1] * 2.0 + dy
    return transformed


def contour_to_mask(contour, shape):
    height, width = shape

    points = np.rint(contour).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)

    mask = np.zeros((height, width), dtype=np.uint8)

    cv2.polylines(
        mask,
        [points.reshape(-1, 1, 2)],
        isClosed=True,
        color=1,
        thickness=1,
        lineType=cv2.LINE_8
    )

    return mask


def calculate_edge_score(image, contour):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)

    contour_mask = contour_to_mask(contour, image.shape)
    values = magnitude[contour_mask > 0]

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def make_overlay(display, contours, output_path):
    overlay = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

    colors = {
        "right lung": (0, 0, 255),
        "left lung": (0, 255, 0)
    }

    for label, contour_list in contours.items():
        # FIX: each dictionary value is a list containing one contour.
        contour = contour_list[0]

        points = np.rint(contour).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, DICOM_SIZE - 1)
        points[:, 1] = np.clip(points[:, 1], 0, DICOM_SIZE - 1)

        cv2.polylines(
            overlay,
            [points.reshape(-1, 1, 2)],
            isClosed=True,
            color=colors[label],
            thickness=3,
            lineType=cv2.LINE_AA
        )

    if not cv2.imwrite(str(output_path), overlay):
        raise IOError(f"Could not save overlay: {output_path}")


def save_preview(overlay, output_path):
    preview = cv2.resize(
        overlay,
        (256, 256),
        interpolation=cv2.INTER_AREA
    )

    if not cv2.imwrite(str(output_path), preview):
        raise IOError(f"Could not save preview: {output_path}")


def process_case(patient_id):
    pfs_path = PFS_DIR / f"{patient_id}.pfs"
    dicom_path = DICOM_DIR / f"{patient_id}.dcm"

    if not pfs_path.exists():
        raise FileNotFoundError(pfs_path)

    if not dicom_path.exists():
        raise FileNotFoundError(dicom_path)

    pfs_contours = extract_lung_contours(pfs_path)
    _, display, _ = load_dicom(dicom_path)

    case_dir = OUTPUT_DIR / patient_id
    case_dir.mkdir(parents=True, exist_ok=False)

    candidate_rows = []
    baseline_contours = {}
    best_contours = {}

    print(f"\nProcessing {patient_id}")

    for label, contour_list in pfs_contours.items():
        pfs_contour = contour_list[0]
        candidate_results = []

        for dx in TRANSLATIONS:
            for dy in TRANSLATIONS:
                transformed = transform_contour(pfs_contour, dx, dy)

                score = calculate_edge_score(display, transformed)

                row = {
                    "patient_id": patient_id,
                    "side": label,
                    "dx_native_px": dx,
                    "dy_native_px": dy,
                    "mean_contour_gradient": score,
                    "pfs_points": len(pfs_contour)
                }

                candidate_results.append(row)
                candidate_rows.append(row)

        baseline = transform_contour(pfs_contour)
        baseline_contours[label] = [baseline]

        valid = [
            row for row in candidate_results
            if np.isfinite(row["mean_contour_gradient"])
        ]

        if not valid:
            raise ValueError(f"No valid candidate scores: {patient_id}, {label}")

        best = max(valid, key=lambda row: row["mean_contour_gradient"])

        best_contours[label] = [
            transform_contour(
                pfs_contour,
                best["dx_native_px"],
                best["dy_native_px"]
            )
        ]

        baseline_score = calculate_edge_score(display, baseline)

        print(
            f"{label}: baseline={baseline_score:.3f}, "
            f"best={best['mean_contour_gradient']:.3f}, "
            f"dx={best['dx_native_px']}, dy={best['dy_native_px']}"
        )

    baseline_path = case_dir / f"{patient_id}_baseline_2x_overlay.png"

    make_overlay(display, baseline_contours, baseline_path)

    make_overlay(
        display,
        best_contours,
        case_dir / f"{patient_id}_best_gradient_overlay.png"
    )

    baseline_image = cv2.imread(str(baseline_path))

    if baseline_image is None:
        raise IOError(f"Could not read overlay: {baseline_path}")

    save_preview(
        baseline_image,
        case_dir / f"{patient_id}_baseline_2x_preview.png"
    )

    return candidate_rows


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Retry output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    all_rows = []
    failures = []

    print("=" * 65)
    print("JSRT PFS NATIVE DICOM COORDINATE MAPPING V4 - RETRY")
    print("=" * 65)
    print("Cases:", len(PATIENT_IDS))
    print("Base scale:", 2.0)
    print("Translations:", TRANSLATIONS)
    print("Output:", OUTPUT_DIR)

    for patient_id in PATIENT_IDS:
        try:
            rows = process_case(patient_id)
            all_rows.extend(rows)
            print(f"PASS | {patient_id}")

        except Exception as exc:
            failures.append({
                "patient_id": patient_id,
                "error": str(exc)
            })
            print(f"FAIL | {patient_id} | {exc}")

    if all_rows:
        with (OUTPUT_DIR / "v4_coordinate_candidates.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    with (OUTPUT_DIR / "v4_failures.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "error"])
        writer.writeheader()
        writer.writerows(failures)

    print("\n" + "=" * 65)
    print("V4 RETRY SUMMARY")
    print("=" * 65)
    print("Requested:", len(PATIENT_IDS))
    print("Successful:", len(PATIENT_IDS) - len(failures))
    print("Failed:", len(failures))
    print("Candidate report:", OUTPUT_DIR / "v4_coordinate_candidates.csv")
    print("Failure report:", OUTPUT_DIR / "v4_failures.csv")
    print("Overlays:", OUTPUT_DIR)
    print("\nOriginal data and trained checkpoints were not modified.")


if __name__ == "__main__":
    main()
