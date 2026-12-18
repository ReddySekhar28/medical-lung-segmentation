
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
import torch

from scipy.ndimage import gaussian_filter, label, binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree


# ============================================================
# JSRT CONTOUR SENSITIVITY EXPERIMENT V2
# Full 247-image experiment, four trained models
#
# Conditions:
#   Original
#   V4-targeted boundary attenuation
#   Matched random boundary control
#   Random whole-image control
#
# Inpainting radii: 2, 4, 6 pixels
#
# Original images, masks and checkpoints are READ-ONLY.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import (
    UNet,
    AttentionUNet,
    UNetPlusPlus,
    AttnUNetPlusPlus,
)


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MANIFEST = ROOT / "data/splits/jsrt_external_pfs.csv"
CHECKPOINT_DIR = ROOT / "results/checkpoints"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "contour_sensitivity_v2"
)

FEATURES = [32, 64, 128, 256, 512]

RANDOM_SEED = 42
INPAINT_RADII = [2, 4, 6]

# Thresholds selected using internal validation data.
MODEL_THRESHOLDS = {
    "unet": 0.47,
    "attn_unet": 0.49,
    "unet_plusplus": 0.49,
    "attn_unetpp": 0.47,
}

# Exact V4 reference counts for JPCLN001.
REFERENCE_COUNTS = {
    "hysteresis_candidates": 2242,
    "dark_candidates": 1300,
    "bright_candidates": 817,
    "accepted_pairs": 345,
}

# Exact V4 candidate-generation settings.
SIGMAS = [1.0, 1.5]
HIGH_PERCENTILE = 97.5
LOW_PERCENTILE = 90.0
BORDER = 8

PROFILE_RADIUS = 4
PROFILE_PROMINENCE = 8.0

PAIR_MIN_DISTANCE = 1.0
PAIR_MAX_DISTANCE = 4.0
MAX_ANGLE_DIFFERENCE = 30.0
MIN_COMPONENT_AREA = 3


# ------------------------------------------------------------
# 2. PROTECT EXISTING OUTPUTS
# ------------------------------------------------------------

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"\nOutput directory already exists:\n{OUTPUT_DIR}\n\n"
        "Stopping to protect existing results. "
        "Do not delete or overwrite the previous experiment."
    )

if not MANIFEST.exists():
    raise FileNotFoundError(MANIFEST)

print("=" * 72)
print("JSRT CONTOUR SENSITIVITY EXPERIMENT V2")
print("=" * 72)
print("Device:", DEVICE)
print("Output:", OUTPUT_DIR)
print("Inpainting radii:", INPAINT_RADII)


# ------------------------------------------------------------
# 3. MODEL CONFIGURATIONS
# ------------------------------------------------------------

MODEL_CONFIGS = {
    "unet": (
        UNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        ),
        "best_unet_controlled_bcedice_seed42_rerun1.pth",
    ),

    "attn_unet": (
        AttentionUNet(
            in_channels=1,
            num_classes=1,
            features=FEATURES,
        ),
        "best_attn_unet_controlled_bcedice_seed42_rerun1.pth",
    ),

    "unet_plusplus": (
        UNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES,
        ),
        "best_unet_plusplus_controlled_bcedice_seed42_rerun1.pth",
    ),

    "attn_unetpp": (
        AttnUNetPlusPlus(
            in_channels=1,
            num_classes=1,
            deep_supervision=False,
            features=FEATURES,
        ),
        "best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth",
    ),
}


# ------------------------------------------------------------
# 4. LOAD MANIFEST
# ------------------------------------------------------------

manifest = pd.read_csv(MANIFEST)

required_columns = ["image_path", "mask_path"]

for column in required_columns:
    if column not in manifest.columns:
        raise ValueError(f"Missing manifest column: {column}")

if len(manifest) != 247:
    raise ValueError(
        f"Expected 247 JSRT images, found {len(manifest)}"
    )

def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


# ------------------------------------------------------------
# 5. LOAD FOUR CHECKPOINTS READ-ONLY
# ------------------------------------------------------------

models = {}

for model_name, (model, checkpoint_name) in MODEL_CONFIGS.items():

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    models[model_name] = model

    print("Loaded:", model_name, checkpoint_name)

print("\nAll four checkpoints loaded successfully.")


# ------------------------------------------------------------
# 6. IMAGE AND MASK LOADING
# ------------------------------------------------------------

def load_image_and_mask(row):

    image_path = resolve_path(row["image_path"])
    mask_path = resolve_path(row["mask_path"])

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None or mask is None:
        raise RuntimeError(
            f"Could not load image or mask:\n"
            f"{image_path}\n{mask_path}"
        )

    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask shape mismatch: {image_path.name}"
        )

    if image.shape != (256, 256):
        raise ValueError(
            f"Unexpected image shape {image.shape}: "
            f"{image_path.name}"
        )

    mask = (mask > 127).astype(np.uint8)

    if mask.sum() == 0:
        raise ValueError(
            f"Empty ground-truth mask: {mask_path}"
        )

    return image, mask, image_path.name


# ------------------------------------------------------------
# 7. EXACT V4 DETECTOR
# ------------------------------------------------------------

def bilinear_sample(array, x, y):

    height, width = array.shape

    x0 = max(0, min(int(np.floor(x)), width - 1))
    y0 = max(0, min(int(np.floor(y)), height - 1))

    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)

    dx = x - x0
    dy = y - y0

    return (
        array[y0, x0] * (1 - dx) * (1 - dy)
        + array[y0, x1] * dx * (1 - dy)
        + array[y1, x0] * (1 - dx) * dy
        + array[y1, x1] * dx * dy
    )


def angle_difference_degrees(a, b):

    difference = abs(np.degrees(a - b)) % 180.0

    return min(difference, 180.0 - difference)


def detect_v4_pairs(image):

    image_float = image.astype(np.float32)

    height, width = image_float.shape

    best_response = np.zeros_like(
        image_float,
        dtype=np.float32,
    )

    best_eigenvalue = np.zeros_like(
        image_float,
        dtype=np.float32,
    )

    best_angle = np.zeros_like(
        image_float,
        dtype=np.float32,
    )

    # Multi-scale Hessian.
    for sigma in SIGMAS:

        hxx = gaussian_filter(
            image_float,
            sigma=sigma,
            order=(0, 2),
        ) * sigma**2

        hyy = gaussian_filter(
            image_float,
            sigma=sigma,
            order=(2, 0),
        ) * sigma**2

        hxy = gaussian_filter(
            image_float,
            sigma=sigma,
            order=(1, 1),
        ) * sigma**2

        trace = hxx + hyy

        discriminant = np.sqrt(
            np.maximum(
                (hxx - hyy)**2 + 4.0 * hxy**2,
                0,
            )
        )

        eig1 = 0.5 * (trace + discriminant)
        eig2 = 0.5 * (trace - discriminant)

        angle1 = 0.5 * np.arctan2(
            2.0 * hxy,
            hxx - hyy,
        )

        choose_eig1 = np.abs(eig1) >= np.abs(eig2)

        dominant = np.where(
            choose_eig1,
            eig1,
            eig2,
        )

        angle = angle1 + np.where(
            choose_eig1,
            0.0,
            np.pi / 2.0,
        )

        response = np.abs(dominant)

        update = response > best_response

        best_response[update] = response[update]
        best_eigenvalue[update] = dominant[update]
        best_angle[update] = angle[update]

    # Non-maximum suppression.
    yy, xx = np.mgrid[0:height, 0:width]

    normal_x = np.cos(best_angle)
    normal_y = np.sin(best_angle)

    plus_x = np.clip(
        np.rint(xx + normal_x).astype(int),
        0,
        width - 1,
    )

    plus_y = np.clip(
        np.rint(yy + normal_y).astype(int),
        0,
        height - 1,
    )

    minus_x = np.clip(
        np.rint(xx - normal_x).astype(int),
        0,
        width - 1,
    )

    minus_y = np.clip(
        np.rint(yy - normal_y).astype(int),
        0,
        height - 1,
    )

    plus_response = best_response[plus_y, plus_x]
    minus_response = best_response[minus_y, minus_x]

    nms_mask = (
        (best_response >= plus_response)
        & (best_response >= minus_response)
    )

    valid = np.zeros_like(nms_mask, dtype=bool)

    valid[BORDER:height-BORDER, BORDER:width-BORDER] = True

    valid_responses = best_response[valid]

    high_threshold = np.percentile(
        valid_responses,
        HIGH_PERCENTILE,
    )

    low_threshold = np.percentile(
        valid_responses,
        LOW_PERCENTILE,
    )

    high_mask = (
        (best_response >= high_threshold)
        & nms_mask
        & valid
    )

    low_mask = (
        (best_response >= low_threshold)
        & nms_mask
        & valid
    )

    # Hysteresis.
    labels, number_components = label(
        low_mask,
        structure=np.ones((3, 3)),
    )

    candidate_mask = np.zeros_like(
        low_mask,
        dtype=bool,
    )

    for component_id in range(1, number_components + 1):

        component = labels == component_id

        area = int(component.sum())

        contains_high_seed = bool(
            np.any(high_mask & component)
        )

        if (
            area >= MIN_COMPONENT_AREA
            and contains_high_seed
        ):
            candidate_mask |= component

    candidate_y, candidate_x = np.where(candidate_mask)

    # Profile polarity.
    dark_candidates = []
    bright_candidates = []

    offsets = np.arange(
        -PROFILE_RADIUS,
        PROFILE_RADIUS + 1,
    )

    for x, y in zip(candidate_x, candidate_y):

        angle = float(best_angle[y, x])

        nx = np.cos(angle)
        ny = np.sin(angle)

        profile = np.array([
            bilinear_sample(
                image_float,
                x + offset * nx,
                y + offset * ny,
            )
            for offset in offsets
        ])

        center_value = float(profile[PROFILE_RADIUS])

        side_values = np.concatenate([
            profile[:2],
            profile[-2:],
        ])

        side_mean = float(side_values.mean())

        dark_prominence = side_mean - center_value
        bright_prominence = center_value - side_mean

        if dark_prominence >= PROFILE_PROMINENCE:

            dark_candidates.append(
                (int(x), int(y), angle, dark_prominence)
            )

        elif bright_prominence >= PROFILE_PROMINENCE:

            bright_candidates.append(
                (int(x), int(y), angle, bright_prominence)
            )

    # Geometric pair options.
    pair_options = []

    if bright_candidates and dark_candidates:

        bright_coordinates = np.array(
            [[item[0], item[1]] for item in bright_candidates],
            dtype=np.float64,
        )

        tree = cKDTree(bright_coordinates)

        for dark_index, dark in enumerate(dark_candidates):

            dx, dy, dark_angle, _ = dark

            nx = np.cos(dark_angle)
            ny = np.sin(dark_angle)

            nearby = tree.query_ball_point(
                [dx, dy],
                r=PAIR_MAX_DISTANCE,
            )

            # Preserve the original V4 candidate ordering.
            for bright_index in sorted(nearby):

                bright = bright_candidates[bright_index]

                bx, by, bright_angle, _ = bright

                vx = bx - dx
                vy = by - dy

                distance = float(np.hypot(vx, vy))

                if not (
                    PAIR_MIN_DISTANCE
                    <= distance
                    <= PAIR_MAX_DISTANCE
                ):
                    continue

                projection = vx * nx + vy * ny

                if projection <= 0:
                    continue

                angle_error = angle_difference_degrees(
                    dark_angle,
                    bright_angle,
                )

                if angle_error > MAX_ANGLE_DIFFERENCE:
                    continue

                perpendicular_error = abs(
                    -vx * ny + vy * nx
                )

                if perpendicular_error > 1.5:
                    continue

                cost = (
                    distance
                    + 0.05 * angle_error
                    + 0.5 * perpendicular_error
                )

                pair_options.append({
                    "dark_index": dark_index,
                    "bright_index": bright_index,
                    "dark_x": dx,
                    "dark_y": dy,
                    "bright_x": bx,
                    "bright_y": by,
                    "distance_px": distance,
                    "angle_difference_degrees": angle_error,
                    "perpendicular_error_px": perpendicular_error,
                    "cost": cost,
                })

    # Strict one-to-one greedy matching.
    pair_options.sort(key=lambda item: item["cost"])

    used_dark = set()
    used_bright = set()
    accepted_pairs = []

    for option in pair_options:

        di = option["dark_index"]
        bi = option["bright_index"]

        if di in used_dark or bi in used_bright:
            continue

        used_dark.add(di)
        used_bright.add(bi)

        accepted_pairs.append(option)

    paired_mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    for pair in accepted_pairs:

        paired_mask[
            pair["dark_y"],
            pair["dark_x"],
        ] = 1

        paired_mask[
            pair["bright_y"],
            pair["bright_x"],
        ] = 1

    return {
        "hysteresis_candidates": int(len(candidate_x)),
        "dark_candidates": int(len(dark_candidates)),
        "bright_candidates": int(len(bright_candidates)),
        "accepted_pairs": int(len(accepted_pairs)),
        "paired_mask": paired_mask,
    }


# ------------------------------------------------------------
# 8. BUILD GROUND-TRUTH BOUNDARY BAND
# ------------------------------------------------------------

def create_boundary_band(mask):

    kernel = np.ones((3, 3), dtype=np.uint8)

    dilated = cv2.dilate(
        mask,
        kernel,
        iterations=3,
    )

    eroded = cv2.erode(
        mask,
        kernel,
        iterations=3,
    )

    return dilated != eroded


# ------------------------------------------------------------
# 9. CREATE MATCHED PERTURBATION MASKS
# ------------------------------------------------------------

def create_control_masks(
    paired_mask,
    boundary_band,
    seed,
):

    # Target only V4 accepted-pair endpoints in the
    # ground-truth lung-boundary band.
    targeted_mask = (
        (paired_mask > 0)
        & boundary_band
    )

    target_coordinates = np.argwhere(targeted_mask)

    candidate_count = len(target_coordinates)

    boundary_coordinates = np.argwhere(boundary_band)

    image_height, image_width = paired_mask.shape

    all_coordinates = np.argwhere(
        np.ones_like(paired_mask, dtype=bool)
    )

    if candidate_count > len(boundary_coordinates):
        raise RuntimeError(
            "Target count exceeds boundary control population."
        )

    rng = np.random.default_rng(seed)

    boundary_random = np.zeros_like(
        paired_mask,
        dtype=np.uint8,
    )

    image_random = np.zeros_like(
        paired_mask,
        dtype=np.uint8,
    )

    if candidate_count > 0:

        boundary_indices = rng.choice(
            len(boundary_coordinates),
            size=candidate_count,
            replace=False,
        )

        boundary_random[
            boundary_coordinates[boundary_indices, 0],
            boundary_coordinates[boundary_indices, 1],
        ] = 1

        image_indices = rng.choice(
            len(all_coordinates),
            size=candidate_count,
            replace=False,
        )

        image_random[
            all_coordinates[image_indices, 0],
            all_coordinates[image_indices, 1],
        ] = 1

    return (
        targeted_mask.astype(np.uint8),
        boundary_random,
        image_random,
        candidate_count,
    )


# ------------------------------------------------------------
# 10. APPLY INPAINTING
# ------------------------------------------------------------

def apply_inpainting(image, mask, radius):

    if int(mask.sum()) == 0:
        return image.copy()

    inpaint_mask = (
        mask.astype(np.uint8) * 255
    )

    return cv2.inpaint(
        image,
        inpaint_mask,
        float(radius),
        cv2.INPAINT_TELEA,
    )


# ------------------------------------------------------------
# 11. MODEL INPUT NORMALIZATION
# ------------------------------------------------------------

def normalize_image(image):

    image_float = image.astype(np.float32) / 255.0

    mean = image_float.mean()
    std = image_float.std()

    normalized = (
        image_float - mean
    ) / (std + 1e-8)

    tensor = torch.from_numpy(
        normalized.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)


def predict_probability(model, image):

    input_tensor = normalize_image(image)

    with torch.inference_mode():

        output = model(input_tensor)

        if isinstance(output, (tuple, list)):
            output = output[-1]

        probability = torch.sigmoid(output)

    return probability.squeeze().cpu().numpy()


# ------------------------------------------------------------
# 12. SEGMENTATION METRICS
# ------------------------------------------------------------

def calculate_surface_metrics(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    if not prediction.any() or not ground_truth.any():
        return np.nan, np.nan

    structure = np.ones((3, 3), dtype=bool)

    pred_surface = (
        prediction
        & ~binary_erosion(
            prediction,
            structure=structure,
            border_value=0,
        )
    )

    gt_surface = (
        ground_truth
        & ~binary_erosion(
            ground_truth,
            structure=structure,
            border_value=0,
        )
    )

    distance_to_gt = distance_transform_edt(
        ~gt_surface
    )

    distance_to_pred = distance_transform_edt(
        ~pred_surface
    )

    distances_pred_to_gt = distance_to_gt[pred_surface]
    distances_gt_to_pred = distance_to_pred[gt_surface]

    all_distances = np.concatenate([
        distances_pred_to_gt,
        distances_gt_to_pred,
    ])

    hd95 = float(np.percentile(all_distances, 95))
    asd = float(np.mean(all_distances))

    return hd95, asd


def calculate_metrics(probability, ground_truth, threshold):

    prediction = probability >= threshold

    gt = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        gt,
    ).sum()

    pred_count = int(prediction.sum())
    gt_count = int(gt.sum())

    union = np.logical_or(
        prediction,
        gt,
    ).sum()

    dice = (
        2.0 * intersection / (pred_count + gt_count)
        if pred_count + gt_count > 0 else 1.0
    )

    iou = (
        intersection / union
        if union > 0 else 1.0
    )

    recall = (
        intersection / gt_count
        if gt_count > 0 else np.nan
    )

    precision = (
        intersection / pred_count
        if pred_count > 0 else 0.0
    )

    hd95, asd = calculate_surface_metrics(
        prediction,
        gt,
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "predicted_pixels": pred_count,
        "ground_truth_pixels": gt_count,
        "predicted_area_fraction": float(
            pred_count / gt.size
        ),
        "mean_probability_inside_gt": float(
            probability[gt].mean()
        ),
        "hd95_px": hd95,
        "asd_px": asd,
    }


# ------------------------------------------------------------
# 13. RUN EXPERIMENT
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

all_results = []
detector_results = []

print("\nStarting full JSRT experiment.")
print("Images:", len(manifest))
print("Models:", len(models))
print("Perturbation radii:", INPAINT_RADII)

for image_index, row in manifest.iterrows():

    image, mask, filename = load_image_and_mask(row)

    print(
        f"\n[{image_index + 1}/{len(manifest)}] "
        f"{filename}"
    )

    # V4 detector runs once per original image.
    detection = detect_v4_pairs(image)

    paired_mask = detection.pop("paired_mask")

    boundary_band = create_boundary_band(mask)

    (
        targeted_mask,
        random_boundary_mask,
        random_image_mask,
        targeted_count,
    ) = create_control_masks(
        paired_mask,
        boundary_band,
        RANDOM_SEED + image_index,
    )

    detector_record = {
        "filename": filename,
        "hysteresis_candidates": detection[
            "hysteresis_candidates"
        ],
        "dark_candidates": detection["dark_candidates"],
        "bright_candidates": detection["bright_candidates"],
        "accepted_pairs": detection["accepted_pairs"],
        "targeted_boundary_pixels": targeted_count,
        "boundary_band_pixels": int(boundary_band.sum()),
        "paired_endpoints_total": int(paired_mask.sum()),
    }

    detector_results.append(detector_record)

    # JPCLN001 must reproduce the original V4 counts.
    if filename == "JPCLN001.jpg":

        for key, expected in REFERENCE_COUNTS.items():

            actual = detection[key]

            if actual != expected:
                raise RuntimeError(
                    f"JPCLN001 V4 mismatch for {key}: "
                    f"expected {expected}, got {actual}"
                )

        print("JPCLN001 V4 reference counts: ALL MATCH")

    # Build image variants once per image.
    variants = [
        ("Original", 0, image),
    ]

    for radius in INPAINT_RADII:

        variants.append((
            "Targeted_V4_boundary",
            radius,
            apply_inpainting(
                image,
                targeted_mask,
                radius,
            ),
        ))

        variants.append((
            "Random_boundary_control",
            radius,
            apply_inpainting(
                image,
                random_boundary_mask,
                radius,
            ),
        ))

        variants.append((
            "Random_image_control",
            radius,
            apply_inpainting(
                image,
                random_image_mask,
                radius,
            ),
        ))

    # Evaluate all variants using all four models.
    for model_name, model in models.items():

        threshold = MODEL_THRESHOLDS[model_name]

        baseline_probability = None

        for condition, radius, variant_image in variants:

            probability = predict_probability(
                model,
                variant_image,
            )

            if condition == "Original":
                baseline_probability = probability

            metrics = calculate_metrics(
                probability,
                mask,
                threshold,
            )

            probability_change = float(
                np.abs(
                    probability - baseline_probability
                ).mean()
            )

            maximum_probability_change = float(
                np.abs(
                    probability - baseline_probability
                ).max()
            )

            all_results.append({
                "filename": filename,
                "model": model_name,
                "threshold": threshold,
                "condition": condition,
                "inpaint_radius": radius,
                "targeted_pixel_count": targeted_count,
                "mean_absolute_probability_change": (
                    probability_change
                ),
                "max_absolute_probability_change": (
                    maximum_probability_change
                ),
                **metrics,
            })

    print(
        "V4 pairs:", detection["accepted_pairs"],
        "| Target pixels:", targeted_count,
    )


# ------------------------------------------------------------
# 14. SAVE RESULTS
# ------------------------------------------------------------

results = pd.DataFrame(all_results)

detector_df = pd.DataFrame(detector_results)

per_image_path = (
    OUTPUT_DIR / "contour_sensitivity_per_image.csv"
)

detector_path = (
    OUTPUT_DIR / "v4_detector_per_image.csv"
)

results.to_csv(
    per_image_path,
    index=False,
)

detector_df.to_csv(
    detector_path,
    index=False,
)


# ------------------------------------------------------------
# 15. SUMMARY
# ------------------------------------------------------------

summary = (
    results.groupby(
        ["model", "condition", "inpaint_radius"],
        dropna=False,
    )
    .agg(
        image_count=("filename", "nunique"),
        dice_mean=("dice", "mean"),
        dice_std=("dice", "std"),
        iou_mean=("iou", "mean"),
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        predicted_pixels_mean=("predicted_pixels", "mean"),
        predicted_area_fraction_mean=(
            "predicted_area_fraction",
            "mean",
        ),
        mean_probability_inside_gt=(
            "mean_probability_inside_gt",
            "mean",
        ),
        mean_absolute_probability_change=(
            "mean_absolute_probability_change",
            "mean",
        ),
        hd95_mean=("hd95_px", "mean"),
        hd95_valid_count=("hd95_px", "count"),
        asd_mean=("asd_px", "mean"),
        asd_valid_count=("asd_px", "count"),
        targeted_pixel_count_mean=(
            "targeted_pixel_count",
            "mean",
        ),
    )
    .reset_index()
)

summary_path = (
    OUTPUT_DIR / "contour_sensitivity_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)


# ------------------------------------------------------------
# 16. FINAL VALIDATION
# ------------------------------------------------------------

expected_rows = (
    len(manifest)
    * len(models)
    * (1 + 3 * len(INPAINT_RADII))
)

if len(results) != expected_rows:
    raise RuntimeError(
        f"Expected {expected_rows} results rows, "
        f"got {len(results)}"
    )

if len(detector_df) != len(manifest):
    raise RuntimeError(
        "Detector result count does not match manifest."
    )

if not (results["image_count"] if "image_count" in results else pd.Series()).empty:
    pass

print("\n" + "=" * 72)
print("EXPERIMENT COMPLETED")
print("=" * 72)

print("Images:", len(manifest))
print("Models:", len(models))
print("Per-image evaluation rows:", len(results))
print("Detector rows:", len(detector_df))

print("\nSummary:")
print(summary.to_string(index=False))

print("\nSaved files:")
print(per_image_path)
print(detector_path)
print(summary_path)

print("\nOriginal images, masks and checkpoints were not modified.")
