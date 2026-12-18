
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT / "data/raw/jsrt/images/JPCLN001.jpg"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "hessian_stroke_diagnostic_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMAS = [1.0, 1.5]
BORDER = 4

# Keep the strongest 0.5% of Hessian responses initially.
RESPONSE_PERCENTILE = 99.5

MIN_COMPONENT_AREA = 10

# Minimum grayscale excursion from the profile endpoints.
PROFILE_CONTRAST_THRESHOLD = 8.0


# ============================================================
# LOAD IMAGE
# ============================================================

image = cv2.imread(
    str(IMAGE_PATH),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

image_float = image.astype(np.float32)

height, width = image.shape

print("Image:", IMAGE_PATH.name)
print("Shape:", image.shape)


# ============================================================
# HESSIAN RESPONSE AT MULTIPLE SCALES
# ============================================================

best_response = np.zeros_like(image_float)
best_normal_angle = np.zeros_like(image_float)
best_sigma = np.zeros_like(image_float)
best_polarity = np.zeros_like(image_float)

for sigma in SIGMAS:

    # Scale-normalized second derivatives.
    hxx = gaussian_filter(
        image_float,
        sigma=sigma,
        order=(0, 2)
    ) * sigma**2

    hyy = gaussian_filter(
        image_float,
        sigma=sigma,
        order=(2, 0)
    ) * sigma**2

    hxy = gaussian_filter(
        image_float,
        sigma=sigma,
        order=(1, 1)
    ) * sigma**2

    trace = hxx + hyy

    discriminant = np.sqrt(
        np.maximum(
            (hxx - hyy)**2 + 4.0 * hxy**2,
            0
        )
    )

    lambda_plus = 0.5 * (trace + discriminant)
    lambda_minus = 0.5 * (trace - discriminant)

    use_plus = (
        np.abs(lambda_plus) >= np.abs(lambda_minus)
    )

    dominant = np.where(
        use_plus,
        lambda_plus,
        lambda_minus
    )

    secondary = np.where(
        use_plus,
        lambda_minus,
        lambda_plus
    )

    # Dominant Hessian eigenvector angle.
    angle = 0.5 * np.arctan2(
        2.0 * hxy,
        hxx - hyy
    )

    angle = np.where(
        use_plus,
        angle,
        angle + np.pi / 2
    )

    # Ridge-like response:
    # strong curvature perpendicular to a locally straighter line.
    response = np.abs(dominant) / (
        np.abs(secondary) + 1e-6
    )

    response *= np.abs(dominant)

    update = response > best_response

    best_response[update] = response[update]
    best_normal_angle[update] = angle[update]
    best_sigma[update] = sigma
    best_polarity[update] = np.sign(dominant[update])


# ============================================================
# EXCLUDE IMAGE BORDER
# ============================================================

valid = np.zeros_like(image, dtype=bool)

valid[
    BORDER:height-BORDER,
    BORDER:width-BORDER
] = True

valid_values = best_response[valid]

response_threshold = np.percentile(
    valid_values,
    RESPONSE_PERCENTILE
)


# ============================================================
# NON-MAXIMUM SUPPRESSION ALONG RIDGE NORMAL
# ============================================================

yy, xx = np.indices((height, width), dtype=np.float32)

normal_x = np.cos(best_normal_angle)
normal_y = np.sin(best_normal_angle)

map_plus_x = xx + normal_x
map_plus_y = yy + normal_y

map_minus_x = xx - normal_x
map_minus_y = yy - normal_y

response_plus = cv2.remap(
    best_response,
    map_plus_x,
    map_plus_y,
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_REPLICATE
)

response_minus = cv2.remap(
    best_response,
    map_minus_x,
    map_minus_y,
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_REPLICATE
)

local_ridge_maximum = (
    (best_response >= response_plus)
    & (best_response >= response_minus)
)

raw_candidates = (
    valid
    & local_ridge_maximum
    & (best_response >= response_threshold)
)


# ============================================================
# CONNECTED COMPONENTS
# ============================================================

raw_uint8 = raw_candidates.astype(np.uint8)

number_labels, labels, stats, centroids = (
    cv2.connectedComponentsWithStats(
        raw_uint8,
        connectivity=8
    )
)

kept_candidates = np.zeros_like(raw_candidates)

component_rows = []

for component_id in range(1, number_labels):

    x, y, w, h, area = stats[component_id]

    if area < MIN_COMPONENT_AREA:
        continue

    component_mask = labels == component_id
    kept_candidates[component_mask] = True

    component_rows.append({
        "component_id": component_id,
        "x": int(x),
        "y": int(y),
        "width": int(w),
        "height": int(h),
        "area": int(area)
    })


# ============================================================
# PERPENDICULAR INTENSITY PROFILE
# ============================================================

profile_rows = []

final_candidates = np.zeros_like(raw_candidates)

offsets = np.arange(-4, 5, dtype=np.float32)

candidate_y, candidate_x = np.where(kept_candidates)

for y, x in zip(candidate_y, candidate_x):

    angle = best_normal_angle[y, x]

    nx = np.cos(angle)
    ny = np.sin(angle)

    sample_x = (
        np.full(9, x, dtype=np.float32)
        + offsets * nx
    )

    sample_y = (
        np.full(9, y, dtype=np.float32)
        + offsets * ny
    )

    profile = cv2.remap(
        image_float,
        sample_x.reshape(1, -1),
        sample_y.reshape(1, -1),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    ).ravel()

    center = float(profile[4])

    endpoint_mean = float(
        (profile[0] + profile[-1]) / 2
    )

    # Positive = bright central ridge.
    # Negative = dark central ridge.
    excursion = center - endpoint_mean

    # Center must be an extremum relative to both endpoints.
    bright_peak = (
        center > profile[0]
        and center > profile[-1]
    )

    dark_valley = (
        center < profile[0]
        and center < profile[-1]
    )

    impulse_like = (
        (bright_peak or dark_valley)
        and abs(excursion) >= PROFILE_CONTRAST_THRESHOLD
    )

    if impulse_like:
        final_candidates[y, x] = True

    profile_rows.append({
        "x": int(x),
        "y": int(y),
        "sigma": float(best_sigma[y, x]),
        "response": float(best_response[y, x]),
        "polarity": int(best_polarity[y, x]),
        "profile_excursion": excursion,
        "impulse_like": bool(impulse_like),
        "profile": ",".join(
            f"{v:.2f}" for v in profile
        )
    })


# ============================================================
# FINAL COMPONENTS
# ============================================================

final_uint8 = final_candidates.astype(np.uint8)

final_label_count, final_labels, final_stats, _ = (
    cv2.connectedComponentsWithStats(
        final_uint8,
        connectivity=8
    )
)

final_component_count = sum(
    1
    for i in range(1, final_label_count)
    if final_stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA
)


# ============================================================
# SAVE DIAGNOSTIC DATA
# ============================================================

pd.DataFrame(profile_rows).to_csv(
    OUTPUT_DIR / "hessian_profile_candidates.csv",
    index=False
)

pd.DataFrame(component_rows).to_csv(
    OUTPUT_DIR / "hessian_components.csv",
    index=False
)

cv2.imwrite(
    str(OUTPUT_DIR / "hessian_raw_candidate_mask.png"),
    raw_uint8 * 255
)

cv2.imwrite(
    str(OUTPUT_DIR / "hessian_final_candidate_mask.png"),
    final_uint8 * 255
)


# ============================================================
# FOUR-PANEL VISUALIZATION
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 12)
)

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(
    best_response,
    cmap="inferno"
)
axes[0, 1].set_title(
    "Multi-scale Hessian response"
)

axes[1, 0].imshow(image, cmap="gray")

raw_overlay = np.zeros(
    (height, width, 4)
)

raw_overlay[kept_candidates] = [
    1.0, 0.65, 0.0, 0.95
]

axes[1, 0].imshow(raw_overlay)
axes[1, 0].set_title(
    f"Connected Hessian candidates: "
    f"{int(kept_candidates.sum())} pixels"
)

axes[1, 1].imshow(image, cmap="gray")

final_overlay = np.zeros(
    (height, width, 4)
)

final_overlay[final_candidates] = [
    0.0, 1.0, 0.2, 0.95
]

axes[1, 1].imshow(final_overlay)
axes[1, 1].set_title(
    f"Profile-filtered candidates: "
    f"{int(final_candidates.sum())} pixels"
)

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = (
    OUTPUT_DIR / "hessian_stroke_diagnostic.png"
)

fig.savefig(
    figure_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# REPORT
# ============================================================

print("\n========================================")
print("HESSIAN STROKE GEOMETRY DIAGNOSTIC")
print("========================================")

print("Scales:", SIGMAS)
print("Response percentile:", RESPONSE_PERCENTILE)
print("Response threshold:", round(float(response_threshold), 4))

print("Raw ridge candidates:", int(raw_candidates.sum()))
print("Connected components retained:", len(component_rows))
print("Connected candidate pixels:", int(kept_candidates.sum()))

print("Profile candidates:", len(profile_rows))
print("Final impulse-like pixels:", int(final_candidates.sum()))
print("Final connected components (area >= 10):", final_component_count)

print("\nOutput directory:", OUTPUT_DIR)
print("Visualization:", figure_path)

print("\nOriginal images and masks were not modified.")
print("No trained checkpoints were loaded or modified.")
