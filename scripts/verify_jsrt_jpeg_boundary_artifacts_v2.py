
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE_ID = "JPCLN001"

DICOM_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "jsrt_original_dicom"
    / "Nodule154images"
    / f"{CASE_ID}.dcm"
)

JPEG_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "jsrt"
    / "images"
    / f"{CASE_ID}.jpg"
)

PFS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "jsrt"
    / "points_download"
    / "points"
    / f"{CASE_ID}.pfs"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "jsrt_diagnostics"
    / "jpeg_boundary_artifacts_v2"
)

IMAGE_SIZE = 256
BOUNDARY_THICKNESS = 17
PROFILE_HALF_WIDTH = 8
PROFILE_STEP = 0.5
PROFILE_SAMPLE_SPACING = 2.0

# Robust intensity calibration settings
CALIBRATION_MAX_ITERATIONS = 8
CALIBRATION_MAD_MULTIPLIER = 3.5


# ============================================================
# FILE AND IMAGE HELPERS
# ============================================================

def check_files():
    required = [DICOM_PATH, JPEG_PATH, PFS_PATH]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def dicom_to_display_image(dicom):
    """
    Convert original DICOM pixel data using the stored window
    center/width, then resize to the existing JPEG dimensions.
    """

    pixels = dicom.pixel_array.astype(np.float32)

    center = float(dicom.WindowCenter)
    width = float(dicom.WindowWidth)

    if width <= 1:
        raise ValueError(f"Invalid DICOM window width: {width}")

    lower = center - width / 2.0
    upper = center + width / 2.0

    display = np.clip(pixels, lower, upper)

    display = (
        (display - lower)
        / (upper - lower)
        * 255.0
    )

    display = np.round(display).astype(np.uint8)

    resized = cv2.resize(
        display,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    return pixels, display, resized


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
        raise ValueError(
            f"Unexpected JPEG dimensions: {image.shape}"
        )

    return image.astype(np.uint8)


# ============================================================
# PFS CONTOUR PARSING
# ============================================================

def parse_pfs_contours(path):
    """
    Extract right lung and left lung ClosedContour coordinate pairs.

    PFS coordinates are mapped to the 256x256 JPEG using the
    previously inspected candidate scale factor of 0.25.
    """

    content = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    sections = re.split(
        r"(?=\[\s*Label\s*=)",
        content,
        flags=re.IGNORECASE,
    )

    contours = {}

    for section in sections:
        label_match = re.search(
            r"\[\s*Label\s*=\s*([^\]]+)\]",
            section,
            flags=re.IGNORECASE,
        )

        if not label_match:
            continue

        label = label_match.group(1).strip().lower()

        if label not in ("right lung", "left lung"):
            continue

        if not re.search(
            r"LineMode\s*=\s*ClosedContour",
            section,
            flags=re.IGNORECASE,
        ):
            continue

        # Extract coordinate pairs from the contour section.
        pairs = re.findall(
            r"\{\s*(-?\d+(?:\.\d+)?)\s*,\s*"
            r"(-?\d+(?:\.\d+)?)\s*\}",
            section,
        )

        if not pairs:
            # Some PFS variants may store coordinates without braces.
            pairs = re.findall(
                r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*,\s*"
                r"(-?\d+(?:\.\d+)?)(?![\w.])",
                section,
            )

        points = np.asarray(
            [[float(x), float(y)] for x, y in pairs],
            dtype=np.float32,
        )

        if len(points) < 3:
            raise ValueError(
                f"Could not extract enough points for {label}. "
                f"Extracted {len(points)}."
            )

        # Candidate mapping: PFS coordinate -> 256 image coordinate.
        points *= 0.25

        contours[label] = points

    for required_label in ("right lung", "left lung"):
        if required_label not in contours:
            raise ValueError(
                f"Missing ClosedContour for {required_label} in {path}"
            )

    return contours


# ============================================================
# MASKS AND REGION DEFINITIONS
# ============================================================

def make_contour_masks(contours):
    masks = {}

    for label, points in contours.items():
        contour = np.round(points).astype(np.int32).reshape(-1, 1, 2)

        mask = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        )

        cv2.polylines(
            mask,
            [contour],
            isClosed=True,
            color=255,
            thickness=BOUNDARY_THICKNESS,
        )

        masks[label] = mask > 0

    combined = masks["right lung"] | masks["left lung"]

    return masks, combined


def make_medial_boundary_mask(contours):
    """
    Approximate the medial lung boundaries adjacent to the central
    heart/mediastinal region.

    This is a geometric region definition, not a heart annotation.
    """

    result = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8,
    )

    for label, points in contours.items():
        centroid_x = float(np.mean(points[:, 0]))

        for i in range(len(points)):
            p1 = points[i]
            p2 = points[(i + 1) % len(points)]

            midpoint_x = (p1[0] + p2[0]) / 2.0
            midpoint_y = (p1[1] + p2[1]) / 2.0

            if label == "right lung":
                is_medial = midpoint_x > centroid_x
            else:
                is_medial = midpoint_x < centroid_x

            # Focus on the middle/lower thoracic region.
            if is_medial and midpoint_y > IMAGE_SIZE * 0.30:
                cv2.line(
                    result,
                    tuple(np.round(p1).astype(int)),
                    tuple(np.round(p2).astype(int)),
                    255,
                    BOUNDARY_THICKNESS,
                )

    return result > 0


# ============================================================
# ROBUST CALIBRATION
# ============================================================

def robust_linear_calibration(reference, target, fit_mask):
    """
    Fit:
        target ~= slope * reference + intercept

    The fit uses only pixels outside the PFS boundary band.
    Iterative MAD trimming reduces the influence of outliers.

    reference: resized DICOM display image
    target: existing JPEG
    """

    x = reference[fit_mask].astype(np.float64)
    y = target[fit_mask].astype(np.float64)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 1000:
        raise ValueError(
            f"Too few calibration pixels: {len(x)}"
        )

    keep = np.ones(len(x), dtype=bool)

    for _ in range(CALIBRATION_MAX_ITERATIONS):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)

        residuals = y - (slope * x + intercept)

        median_residual = np.median(residuals[keep])
        mad = np.median(
            np.abs(residuals[keep] - median_residual)
        )

        robust_sigma = 1.4826 * mad

        if robust_sigma < 1e-8:
            break

        new_keep = (
            np.abs(residuals - median_residual)
            <= CALIBRATION_MAD_MULTIPLIER * robust_sigma
        )

        if new_keep.sum() < 1000:
            break

        if np.array_equal(new_keep, keep):
            break

        keep = new_keep

    slope, intercept = np.polyfit(x[keep], y[keep], 1)

    calibrated = (
        slope * reference.astype(np.float32)
        + intercept
    )

    calibrated = np.clip(calibrated, 0, 255)

    residuals = (
        target.astype(np.float32) - calibrated
    )

    return calibrated, residuals, slope, intercept, int(keep.sum())


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(reference, target, mask, region_name):
    x = reference[mask].astype(np.float64)
    y = target[mask].astype(np.float64)

    if len(x) == 0:
        return {
            "region": region_name,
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
        "region": region_name,
        "pixels": int(len(x)),
        "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "correlation": correlation,
        "mean_signed_difference": float(np.mean(difference)),
    }


def sample_profiles(image, points, label):
    """
    Sample profiles along PFS contour normals.
    Coordinates are in the 256x256 image space.
    """

    offsets = np.arange(
        -PROFILE_HALF_WIDTH,
        PROFILE_HALF_WIDTH + 1e-6,
        PROFILE_STEP,
    )

    rows = []

    for i in range(len(points)):
        previous = points[(i - 1) % len(points)]
        following = points[(i + 1) % len(points)]

        tangent = following - previous
        norm = np.linalg.norm(tangent)

        if norm < 1e-6:
            continue

        tangent /= norm

        normal = np.array(
            [-tangent[1], tangent[0]],
            dtype=np.float32,
        )

        x, y = points[i]

        profile_values = []

        for offset in offsets:
            sx = float(x + normal[0] * offset)
            sy = float(y + normal[1] * offset)

            value = cv2.getRectSubPix(
                image.astype(np.float32),
                (1, 1),
                (sx, sy),
            )[0, 0]

            profile_values.append(float(value))

        for offset, value in zip(offsets, profile_values):
            rows.append({
                "contour": label,
                "sample_index": i,
                "offset_px": float(offset),
                "intensity": value,
            })

    return rows


# ============================================================
# VISUALIZATION
# ============================================================

def save_comparison_plot(
    dicom_resized,
    jpeg,
    calibrated_dicom,
    residual,
    contours,
    boundary_mask,
):
    fig, axes = plt.subplots(2, 3, figsize=(17, 11))

    axes[0, 0].imshow(dicom_resized, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original DICOM resized")

    axes[0, 1].imshow(jpeg, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Existing JPEG")

    axes[0, 2].imshow(calibrated_dicom, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("DICOM after non-boundary calibration")

    axes[1, 0].imshow(
        np.abs(residual),
        cmap="magma",
        vmin=0,
        vmax=np.percentile(np.abs(residual), 99),
    )
    axes[1, 0].set_title("Absolute residual after calibration")

    axes[1, 1].imshow(boundary_mask, cmap="gray")
    axes[1, 1].set_title("PFS lung-boundary analysis band")

    axes[1, 2].imshow(jpeg, cmap="gray")
    for points in contours.values():
        axes[1, 2].plot(
            points[:, 0],
            points[:, 1],
            linewidth=1.2,
        )
    axes[1, 2].set_title("JPEG with PFS contours")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"{CASE_ID}: DICOM/JPEG boundary artifact verification V2",
        fontsize=15,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{CASE_ID}_calibrated_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_profile_plot(profile_df):
    summary = (
        profile_df
        .groupby(["image_type", "offset_px"])["intensity"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for image_type in summary["image_type"].unique():
        subset = summary[summary["image_type"] == image_type]

        ax.plot(
            subset["offset_px"],
            subset["mean"],
            label=image_type,
            linewidth=2,
        )

    ax.axvline(0, linestyle="--", alpha=0.7)
    ax.set_xlabel("Offset from PFS contour (pixels)")
    ax.set_ylabel("Intensity (8-bit scale)")
    ax.set_title("Matched boundary profiles after calibration")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{CASE_ID}_calibrated_profiles.png",
        dpi=180,
    )

    plt.close(fig)

    summary.to_csv(
        OUTPUT_DIR / f"{CASE_ID}_calibrated_profile_summary.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    check_files()

    print("=" * 70)
    print("JSRT JPEG BOUNDARY ARTIFACT VERIFICATION V2")
    print("=" * 70)

    # 1. Read source files.
    dicom = pydicom.dcmread(str(DICOM_PATH))

    raw_dicom, dicom_display, dicom_resized = (
        dicom_to_display_image(dicom)
    )

    jpeg = read_jpeg(JPEG_PATH)

    print("\nIMAGE INFORMATION")
    print("DICOM dimensions:", raw_dicom.shape)
    print("DICOM bits stored:", getattr(dicom, "BitsStored", "unknown"))
    print("DICOM min/max:", raw_dicom.min(), raw_dicom.max())
    print("Resized DICOM:", dicom_resized.shape)
    print("JPEG:", jpeg.shape)
    print("JPEG min/max:", jpeg.min(), jpeg.max())

    # 2. Read PFS contours and construct analysis masks.
    contours = parse_pfs_contours(PFS_PATH)

    contour_masks, boundary_mask = make_contour_masks(contours)
    medial_mask = make_medial_boundary_mask(contours)

    non_boundary_mask = ~boundary_mask

    print("\nPFS CONTOURS")
    for label, points in contours.items():
        print(
            f"{label}: {len(points)} points | "
            f"x={points[:, 0].min():.2f}..{points[:, 0].max():.2f} | "
            f"y={points[:, 1].min():.2f}..{points[:, 1].max():.2f}"
        )

    print("Boundary pixels:", int(boundary_mask.sum()))
    print("Non-boundary pixels:", int(non_boundary_mask.sum()))
    print("Medial boundary pixels:", int(medial_mask.sum()))

    # 3. Calibrate DICOM display to JPEG using non-boundary pixels.
    calibrated, residual, slope, intercept, fit_pixels = (
        robust_linear_calibration(
            dicom_resized,
            jpeg,
            non_boundary_mask,
        )
    )

    print("\nNON-BOUNDARY INTENSITY CALIBRATION")
    print("JPEG ~= slope * DICOM + intercept")
    print(f"Slope: {slope:.8f}")
    print(f"Intercept: {intercept:.8f}")
    print("Calibration pixels retained:", fit_pixels)

    # 4. Compute raw and calibrated regional differences.
    metric_rows = []

    regions = {
        "whole_image": np.ones(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=bool,
        ),
        "all_lung_boundaries": boundary_mask,
        "right_lung_boundary": contour_masks["right lung"],
        "left_lung_boundary": contour_masks["left lung"],
        "medial_lung_boundary": medial_mask,
        "non_boundary": non_boundary_mask,
    }

    for region_name, region_mask in regions.items():
        metric_rows.append(
            calculate_metrics(
                dicom_resized,
                jpeg,
                region_mask,
                f"{region_name}_raw",
            )
        )

        metric_rows.append(
            calculate_metrics(
                calibrated,
                jpeg,
                region_mask,
                f"{region_name}_calibrated",
            )
        )

    metrics_df = pd.DataFrame(metric_rows)

    metrics_df.to_csv(
        OUTPUT_DIR / f"{CASE_ID}_regional_metrics.csv",
        index=False,
    )

    print("\nREGIONAL DIFFERENCE METRICS")
    print(
        metrics_df[
            [
                "region",
                "pixels",
                "mae",
                "rmse",
                "correlation",
                "mean_signed_difference",
            ]
        ].to_string(index=False)
    )

    # 5. Compare boundary profiles before and after calibration.
    profile_rows = []

    for label, points in contours.items():
        for image_type, image in [
            ("original_dicom_resized", dicom_resized),
            ("existing_jpeg", jpeg),
            ("calibrated_dicom", calibrated),
        ]:
            rows = sample_profiles(image, points, label)

            for row in rows:
                row["image_type"] = image_type
                profile_rows.append(row)

    profile_df = pd.DataFrame(profile_rows)

    profile_df.to_csv(
        OUTPUT_DIR / f"{CASE_ID}_boundary_profiles.csv",
        index=False,
    )

    save_profile_plot(profile_df)

    # 6. Save visualization.
    save_comparison_plot(
        dicom_resized,
        jpeg,
        calibrated,
        residual,
        contours,
        boundary_mask,
    )

    # 7. Save calibrated image and residual for pixel inspection.
    cv2.imwrite(
        str(OUTPUT_DIR / f"{CASE_ID}_calibrated_dicom.png"),
        np.round(calibrated).astype(np.uint8),
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{CASE_ID}_calibration_residual.png"),
        np.clip(
            residual + 128,
            0,
            255,
        ).astype(np.uint8),
    )

    print("\nOUTPUTS SAVED")
    print(OUTPUT_DIR)

    print("\nMain files:")
    print(f"- {CASE_ID}_calibrated_comparison.png")
    print(f"- {CASE_ID}_calibrated_profiles.png")
    print(f"- {CASE_ID}_regional_metrics.csv")
    print(f"- {CASE_ID}_boundary_profiles.csv")
    print(f"- {CASE_ID}_calibrated_profile_summary.csv")

    print("\nCompleted. Original images, masks and checkpoints were not modified.")


if __name__ == "__main__":
    main()
