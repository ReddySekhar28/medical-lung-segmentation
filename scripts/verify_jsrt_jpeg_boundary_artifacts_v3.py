
from pathlib import Path
import re
import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pydicom


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DICOM_DIR = ROOT / "data/raw/jsrt_original_dicom/Nodule154images"
JPEG_DIR = ROOT / "data/raw/jsrt/images"
PFS_DIR = ROOT / "data/raw/jsrt/points_download/points"

OUTPUT_DIR = ROOT / "results/jsrt_diagnostics/jpeg_boundary_artifacts_v3_full_run"

IMAGE_SIZE = 256
DICOM_SIZE = 2048
PFS_SIZE = 1024

BOUNDARY_THICKNESS = 17

# Profile offsets are expressed in 256x256 image pixels.
PROFILE_HALF_WIDTH = 4.0
PROFILE_STEP = 0.25
PROFILE_SAMPLE_SPACING = 2.0

# Candidate global translation search, in 256x256 pixels.
REGISTRATION_LIMIT = 1.0
REGISTRATION_STEP = 0.25

CALIBRATION_MAX_ITERATIONS = 8
CALIBRATION_MAD_MULTIPLIER = 3.5

MIN_CALIBRATION_PIXELS = 1000

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# SAFETY AND FILE DISCOVERY
# ============================================================

def prepare_output():
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"V3 output directory is not empty:\n{OUTPUT_DIR}\n"
            "Use a new output directory. Existing results will not be overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def discover_cases():
    dicom_ids = {p.stem for p in DICOM_DIR.glob("*.dcm")}
    jpeg_ids = {p.stem for p in JPEG_DIR.glob("*.jpg")}
    pfs_ids = {p.stem for p in PFS_DIR.glob("*.pfs")}

    matched = sorted(dicom_ids & jpeg_ids & pfs_ids)

    print("DICOM files:", len(dicom_ids))
    print("JPEG files:", len(jpeg_ids))
    print("PFS files:", len(pfs_ids))
    print("Matched cases:", len(matched))

    return matched


# ============================================================
# DICOM AND JPEG
# ============================================================

def dicom_to_images(path):
    dicom = pydicom.dcmread(str(path))

    raw = dicom.pixel_array.astype(np.float32)

    if raw.shape != (DICOM_SIZE, DICOM_SIZE):
        raise ValueError(f"Unexpected DICOM dimensions: {raw.shape}")

    center = float(np.asarray(dicom.WindowCenter).flat[0])
    width = float(np.asarray(dicom.WindowWidth).flat[0])

    if width <= 1:
        raise ValueError(f"Invalid window width: {width}")

    lower = center - width / 2.0
    upper = center + width / 2.0

    display = np.clip(raw, lower, upper)
    display = np.round(
        (display - lower) / (upper - lower) * 255.0
    ).astype(np.uint8)

    resized = cv2.resize(
        display,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    return raw, display, resized, dicom


def read_jpeg(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Could not read JPEG: {path}")

    if image.ndim == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected JPEG dimensions: {image.shape}")

    return image.astype(np.uint8)


# ============================================================
# PFS CONTOURS
# ============================================================

def parse_pfs(path):
    content = path.read_text(encoding="utf-8", errors="replace")

    sections = re.split(r"(?m)^\s*\},?\s*$", content)

    contours = {
        "right lung": [],
        "left lung": [],
    }

    for section in sections:
        label_match = re.search(r"\[Label=([^\]]+)\]", section)
        mode_match = re.search(r"\[LineMode=([^\]]+)\]", section)

        if not label_match or not mode_match:
            continue

        label = label_match.group(1).strip().lower()
        mode = mode_match.group(1).strip()

        if label not in contours or mode != "ClosedContour":
            continue

        pairs = re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
            section,
        )

        points = np.asarray(
            [[float(x), float(y)] for x, y in pairs],
            dtype=np.float32,
        )

        if len(points) < 3:
            raise ValueError(f"Insufficient points for {label}")

        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite coordinates in {label}")

        if np.any(points < 0) or np.any(points > PFS_SIZE):
            raise ValueError(f"PFS coordinates outside 1024 canvas: {label}")

        contours[label].append(points)

    result = {}

    for label in ("right lung", "left lung"):
        if len(contours[label]) != 1:
            raise ValueError(
                f"{label}: expected one ClosedContour, "
                f"found {len(contours[label])}"
            )

        # PFS canvas -> 256 image candidate mapping.
        result[label] = contours[label][0] * 0.25

    return result


# ============================================================
# MASKS
# ============================================================

def make_masks(contours):
    masks = {}

    for label, points in contours.items():
        polygon = np.clip(
            np.rint(points).astype(np.int32),
            0,
            IMAGE_SIZE - 1,
        )

        mask = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        )

        cv2.polylines(
            mask,
            [polygon.reshape(-1, 1, 2)],
            True,
            255,
            BOUNDARY_THICKNESS,
        )

        masks[label] = mask > 0

    combined = masks["right lung"] | masks["left lung"]

    return masks, combined


# ============================================================
# ROBUST INTENSITY CALIBRATION
# ============================================================

def robust_calibration(reference, target, fit_mask):
    x = reference[fit_mask].astype(np.float64)
    y = target[fit_mask].astype(np.float64)

    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    if len(x) < MIN_CALIBRATION_PIXELS:
        raise ValueError(f"Too few calibration pixels: {len(x)}")

    keep = np.ones(len(x), dtype=bool)

    for _ in range(CALIBRATION_MAX_ITERATIONS):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)

        residual = y - (slope * x + intercept)
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median))
        sigma = 1.4826 * mad

        if sigma < 1e-8:
            break

        new_keep = (
            np.abs(residual - median)
            <= CALIBRATION_MAD_MULTIPLIER * sigma
        )

        if new_keep.sum() < MIN_CALIBRATION_PIXELS:
            break

        if np.array_equal(new_keep, keep):
            break

        keep = new_keep

    slope, intercept = np.polyfit(x[keep], y[keep], 1)

    calibrated = (
        slope * reference.astype(np.float32) + intercept
    )

    calibrated = np.clip(calibrated, 0, 255)

    return calibrated, float(slope), float(intercept), int(keep.sum())


# ============================================================
# SUBPIXEL TRANSLATION SEARCH
# ============================================================

def translate_image(image, dx, dy):
    height, width = image.shape

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    map_x = np.asarray(grid_x - float(dx), dtype=np.float32)
    map_y = np.asarray(grid_y - float(dy), dtype=np.float32)

    return cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def find_best_translation(reference, target, fit_mask):
    shifts = np.arange(
        -REGISTRATION_LIMIT,
        REGISTRATION_LIMIT + 1e-6,
        REGISTRATION_STEP,
    )

    best = None

    for dy in shifts:
        for dx in shifts:
            shifted = translate_image(reference, dx, dy)

            calibrated, slope, intercept, retained = (
                robust_calibration(shifted, target, fit_mask)
            )

            error = float(
                np.mean(
                    np.abs(
                        target[fit_mask].astype(np.float32)
                        - calibrated[fit_mask]
                    )
                )
            )

            if best is None or error < best["fit_mae"]:
                best = {
                    "dx": float(dx),
                    "dy": float(dy),
                    "reference": shifted,
                    "calibrated": calibrated,
                    "slope": slope,
                    "intercept": intercept,
                    "retained": retained,
                    "fit_mae": error,
                }

    return best


# ============================================================
# METRICS
# ============================================================

def regional_metrics(reference, target, mask, region, stage):
    x = reference[mask].astype(np.float64)
    y = target[mask].astype(np.float64)

    if len(x) == 0:
        return {
            "region": region,
            "stage": stage,
            "pixels": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "correlation": np.nan,
            "mean_signed_difference": np.nan,
        }

    difference = y - x

    correlation = np.nan
    if np.std(x) > 1e-8 and np.std(y) > 1e-8:
        correlation = float(np.corrcoef(x, y)[0, 1])

    return {
        "region": region,
        "stage": stage,
        "pixels": int(len(x)),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "correlation": correlation,
        "mean_signed_difference": float(np.mean(difference)),
    }


# ============================================================
# PROFILE SAMPLING
# ============================================================

def sample_image(image, x, y):
    return float(
        cv2.getRectSubPix(
            image.astype(np.float32),
            (1, 1),
            (float(x), float(y)),
        )[0, 0]
    )


def sample_profiles(image, points, label, image_type, case_id,
                    native=False):
    offsets = np.arange(
        -PROFILE_HALF_WIDTH,
        PROFILE_HALF_WIDTH + 1e-6,
        PROFILE_STEP,
    )

    rows = []

    # Native DICOM coordinates: PFS canvas -> 2048 DICOM.
    scale = 8.0 if native else 1.0

    for i in range(len(points)):
        previous = points[(i - 1) % len(points)]
        following = points[(i + 1) % len(points)]

        tangent = following - previous
        norm = np.linalg.norm(tangent)

        if norm < 1e-6:
            continue

        tangent = tangent / norm
        normal = np.array([-tangent[1], tangent[0]])

        x, y = points[i]

        for offset in offsets:
            sx = x + normal[0] * offset
            sy = y + normal[1] * offset

            if native:
                sx *= scale
                sy *= scale
                native_offset = offset * scale
            else:
                native_offset = np.nan

            value = sample_image(image, sx, sy)

            rows.append({
                "case_id": case_id,
                "contour": label,
                "sample_index": i,
                "offset_256_px": float(offset),
                "native_offset_px": native_offset,
                "image_type": image_type,
                "intensity": value,
            })

    return rows


# ============================================================
# ONE CASE
# ============================================================

def process_case(case_id):
    dicom_path = DICOM_DIR / f"{case_id}.dcm"
    jpeg_path = JPEG_DIR / f"{case_id}.jpg"
    pfs_path = PFS_DIR / f"{case_id}.pfs"

    raw, dicom_display, dicom_resized, dicom = (
        dicom_to_images(dicom_path)
    )

    jpeg = read_jpeg(jpeg_path)
    contours = parse_pfs(pfs_path)

    contour_masks, boundary = make_masks(contours)
    non_boundary = ~boundary

    # No registration.
    original_calibrated, raw_slope, raw_intercept, raw_retained = (
        robust_calibration(dicom_resized, jpeg, non_boundary)
    )

    # Search for a small translation using non-boundary pixels only.
    registration = find_best_translation(
        dicom_resized,
        jpeg,
        non_boundary,
    )

    aligned = registration["reference"]
    calibrated = registration["calibrated"]

    regions = {
        "whole_image": np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=bool),
        "all_lung_boundaries": boundary,
        "right_lung_boundary": contour_masks["right lung"],
        "left_lung_boundary": contour_masks["left lung"],
        "non_boundary": non_boundary,
    }

    metric_rows = []

    for region_name, mask in regions.items():
        metric_rows.append(
            regional_metrics(
                dicom_resized, jpeg, mask, region_name, "raw_unregistered"
            )
        )

        metric_rows.append(
            regional_metrics(
                original_calibrated, jpeg, mask, region_name,
                "calibrated_unregistered"
            )
        )

        metric_rows.append(
            regional_metrics(
                aligned, jpeg, mask, region_name, "aligned_uncalibrated"
            )
        )

        metric_rows.append(
            regional_metrics(
                calibrated, jpeg, mask, region_name,
                "aligned_calibrated"
            )
        )

    # Native-resolution DICOM profiles.
    native_points = contours

    profile_rows = []

    for label, points in contours.items():
        profile_rows.extend(
            sample_profiles(
                dicom_resized, points, label,
                "dicom_resized", case_id,
            )
        )

        profile_rows.extend(
            sample_profiles(
                jpeg, points, label,
                "jpeg", case_id,
            )
        )

        profile_rows.extend(
            sample_profiles(
                calibrated, points, label,
                "dicom_aligned_calibrated", case_id,
            )
        )

        profile_rows.extend(
            sample_profiles(
                dicom_display, native_points[label], label,
                "dicom_native", case_id, native=True,
            )
        )

    # Case-level results: the image is the independent unit.
    case_row = {
        "case_id": case_id,
        "status": "PASS",
        "dicom_rows": raw.shape[0],
        "dicom_columns": raw.shape[1],
        "jpeg_rows": jpeg.shape[0],
        "jpeg_columns": jpeg.shape[1],
        "right_contour_points": len(contours["right lung"]),
        "left_contour_points": len(contours["left lung"]),
        "boundary_pixels": int(boundary.sum()),
        "non_boundary_pixels": int(non_boundary.sum()),
        "raw_slope": raw_slope,
        "raw_intercept": raw_intercept,
        "raw_calibration_pixels": raw_retained,
        "registration_dx_px": registration["dx"],
        "registration_dy_px": registration["dy"],
        "registration_fit_mae": registration["fit_mae"],
        "aligned_slope": registration["slope"],
        "aligned_intercept": registration["intercept"],
        "aligned_calibration_pixels": registration["retained"],
        "boundary_mae_raw": regional_metrics(
            dicom_resized, jpeg, boundary, "boundary", "raw"
        )["mae"],
        "boundary_mae_aligned_calibrated": regional_metrics(
            calibrated, jpeg, boundary, "boundary", "aligned_calibrated"
        )["mae"],
        "nonboundary_mae_raw": regional_metrics(
            dicom_resized, jpeg, non_boundary, "nonboundary", "raw"
        )["mae"],
        "nonboundary_mae_aligned_calibrated": regional_metrics(
            calibrated, jpeg, non_boundary, "nonboundary",
            "aligned_calibrated"
        )["mae"],
    }

    # Save a comparison image for JPCLN001 only.
    if case_id == "JPCLN001":
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))

        panels = [
            (dicom_resized, "DICOM resized"),
            (jpeg, "Existing JPEG"),
            (aligned, "DICOM after translation"),
            (calibrated, "Aligned + calibrated DICOM"),
            (np.abs(jpeg.astype(float) - calibrated), "Absolute residual"),
            (boundary.astype(np.uint8), "PFS lung boundary band"),
        ]

        for ax, (image, title) in zip(axes.flat, panels):
            ax.imshow(image, cmap="gray")
            ax.set_title(title)
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / "JPCLN001_v3_comparison.png",
            dpi=160,
        )
        plt.close(fig)

    return case_row, metric_rows, profile_rows


# ============================================================
# MAIN
# ============================================================

def main():
    prepare_output()

    print("=" * 72)
    print("JSRT DICOM/JPEG BOUNDARY INVESTIGATION V3")
    print("=" * 72)

    case_ids = discover_cases()

    case_rows = []
    metric_rows = []
    profile_rows = []
    failures = []

    for index, case_id in enumerate(case_ids, start=1):
        print(f"\n[{index}/{len(case_ids)}] {case_id}")

        try:
            case_row, case_metrics, case_profiles = process_case(case_id)

            case_rows.append(case_row)
            metric_rows.extend(case_metrics)
            profile_rows.extend(case_profiles)

            print(
                "PASS | registration:",
                f"dx={case_row['registration_dx_px']:.2f},",
                f"dy={case_row['registration_dy_px']:.2f}",
                "| boundary MAE:",
                f"{case_row['boundary_mae_raw']:.3f}",
                "->",
                f"{case_row['boundary_mae_aligned_calibrated']:.3f}",
            )

        except Exception as exc:
            failures.append({
                "case_id": case_id,
                "status": "FAIL",
                "error": str(exc),
            })
            print("FAIL:", exc)

    # Save complete per-image results.
    pd.DataFrame(case_rows).to_csv(
        OUTPUT_DIR / "v3_per_image_results.csv",
        index=False,
    )

    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "v3_regional_metrics.csv",
        index=False,
    )

    pd.DataFrame(profile_rows).to_csv(
        OUTPUT_DIR / "v3_boundary_profiles.csv",
        index=False,
    )

    pd.DataFrame(failures).to_csv(
        OUTPUT_DIR / "v3_failures.csv",
        index=False,
    )

    # Aggregate by image first: each image contributes one value.
    if case_rows:
        case_df = pd.DataFrame(case_rows)

        summary_columns = [
            "boundary_mae_raw",
            "boundary_mae_aligned_calibrated",
            "nonboundary_mae_raw",
            "nonboundary_mae_aligned_calibrated",
            "registration_dx_px",
            "registration_dy_px",
        ]

        summary_rows = []

        for column in summary_columns:
            values = case_df[column].dropna().to_numpy(dtype=float)

            summary_rows.append({
                "measure": column,
                "image_count": len(values),
                "mean": float(np.mean(values)) if len(values) else np.nan,
                "std": float(np.std(values, ddof=1))
                if len(values) > 1 else np.nan,
                "median": float(np.median(values))
                if len(values) else np.nan,
                "q25": float(np.percentile(values, 25))
                if len(values) else np.nan,
                "q75": float(np.percentile(values, 75))
                if len(values) else np.nan,
            })

        pd.DataFrame(summary_rows).to_csv(
            OUTPUT_DIR / "v3_image_level_summary.csv",
            index=False,
        )

        # Separate right and left profiles; do not pool their orientations.
        if profile_rows:
            profile_df = pd.DataFrame(profile_rows)

            matched_profiles = profile_df[
                profile_df["image_type"].isin(
                    ["dicom_resized", "jpeg", "dicom_aligned_calibrated"]
                )
            ]

            profile_summary = (
                matched_profiles
                .groupby(
                    ["contour", "image_type", "offset_256_px"]
                )["intensity"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )

            profile_summary.to_csv(
                OUTPUT_DIR / "v3_profile_summary_by_side.csv",
                index=False,
            )

    print("\n" + "=" * 72)
    print("V3 COMPLETED")
    print("=" * 72)
    print("Matched cases:", len(case_ids))
    print("Successful:", len(case_rows))
    print("Failed:", len(failures))
    print("Output:", OUTPUT_DIR)

    print("\nGenerated files:")
    print("- v3_per_image_results.csv")
    print("- v3_regional_metrics.csv")
    print("- v3_boundary_profiles.csv")
    print("- v3_profile_summary_by_side.csv")
    print("- v3_image_level_summary.csv")
    print("- v3_failures.csv")
    print("- JPCLN001_v3_comparison.png (if JPCLN001 passed)")

    print("\nOriginal data, V2 results, and model checkpoints were not modified.")


if __name__ == "__main__":
    main()
