
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label


# ============================================================
# V4: HESSIAN STROKE POLARITY + ONE-TO-ONE PAIRING DIAGNOSTIC
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "jsrt", "images", "JPCLN001.jpg"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "results", "jsrt_diagnostics", "stroke_pairing_v4"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Keep the V2 candidate-generation settings for this experiment.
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
# 1. LOAD IMAGE
# ------------------------------------------------------------

if not os.path.isfile(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if image is None:
    raise RuntimeError("OpenCV could not read JPCLN001.jpg")

image = image.astype(np.float32)

height, width = image.shape

print("=" * 65)
print("HESSIAN STROKE PAIRING V4")
print("=" * 65)
print(f"Image: JPCLN001.jpg")
print(f"Shape: {image.shape}")


# ------------------------------------------------------------
# 2. MULTI-SCALE HESSIAN RESPONSE
# ------------------------------------------------------------

best_response = np.zeros_like(image, dtype=np.float32)
best_eigenvalue = np.zeros_like(image, dtype=np.float32)
best_angle = np.zeros_like(image, dtype=np.float32)

for sigma in SIGMAS:

    smoothed = gaussian_filter(image, sigma=sigma)

    hxx = gaussian_filter(
        image, sigma=sigma, order=(0, 2)
    ) * (sigma ** 2)

    hyy = gaussian_filter(
        image, sigma=sigma, order=(2, 0)
    ) * (sigma ** 2)

    hxy = gaussian_filter(
        image, sigma=sigma, order=(1, 1)
    ) * (sigma ** 2)

    # Eigenvalues of the 2x2 symmetric Hessian matrix.
    trace = hxx + hyy
    discriminant = np.sqrt(
        np.maximum((hxx - hyy) ** 2 + 4.0 * hxy ** 2, 0)
    )

    eig1 = 0.5 * (trace + discriminant)
    eig2 = 0.5 * (trace - discriminant)

    # Eigenvector angle associated with eig1.
    angle1 = 0.5 * np.arctan2(2.0 * hxy, hxx - hyy)

    # Choose the eigenvalue with the larger absolute magnitude.
    choose_eig1 = np.abs(eig1) >= np.abs(eig2)

    dominant = np.where(choose_eig1, eig1, eig2)

    angle = angle1 + np.where(choose_eig1, 0.0, np.pi / 2.0)

    response = np.abs(dominant)

    update = response > best_response

    best_response[update] = response[update]
    best_eigenvalue[update] = dominant[update]
    best_angle[update] = angle[update]


# ------------------------------------------------------------
# 3. NON-MAXIMUM SUPPRESSION ALONG THE HESSIAN NORMAL
# ------------------------------------------------------------

yy, xx = np.mgrid[0:height, 0:width]

normal_x = np.cos(best_angle)
normal_y = np.sin(best_angle)

plus_x = np.clip(
    np.rint(xx + normal_x).astype(int), 0, width - 1
)
plus_y = np.clip(
    np.rint(yy + normal_y).astype(int), 0, height - 1
)

minus_x = np.clip(
    np.rint(xx - normal_x).astype(int), 0, width - 1
)
minus_y = np.clip(
    np.rint(yy - normal_y).astype(int), 0, height - 1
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
    valid_responses, HIGH_PERCENTILE
)

low_threshold = np.percentile(
    valid_responses, LOW_PERCENTILE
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


# ------------------------------------------------------------
# 4. HYSTERESIS: KEEP LOW-THRESHOLD COMPONENTS WITH HIGH SEEDS
# ------------------------------------------------------------

labels, number_components = label(low_mask, structure=np.ones((3, 3)))

candidate_mask = np.zeros_like(low_mask, dtype=bool)
component_records = []

for component_id in range(1, number_components + 1):

    component = labels == component_id
    area = int(component.sum())

    contains_high_seed = bool(np.any(high_mask & component))

    if area >= MIN_COMPONENT_AREA and contains_high_seed:
        candidate_mask |= component

        cy, cx = np.where(component)

        component_records.append({
            "component_id": component_id,
            "area": area,
            "contains_high_seed": contains_high_seed,
            "centroid_x": float(cx.mean()),
            "centroid_y": float(cy.mean()),
        })

candidate_y, candidate_x = np.where(candidate_mask)

print(f"High threshold: {high_threshold:.4f}")
print(f"Low threshold: {low_threshold:.4f}")
print(f"Hysteresis candidates: {len(candidate_x)}")


# ------------------------------------------------------------
# 5. CLASSIFY POLARITY USING ACTUAL PERPENDICULAR PROFILES
# ------------------------------------------------------------

def bilinear_sample(array, x, y):
    """Bilinear interpolation at floating-point image coordinates."""

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))

    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)

    x0 = max(x0, 0)
    y0 = max(y0, 0)

    dx = x - x0
    dy = y - y0

    return (
        array[y0, x0] * (1 - dx) * (1 - dy)
        + array[y0, x1] * dx * (1 - dy)
        + array[y1, x0] * (1 - dx) * dy
        + array[y1, x1] * dx * dy
    )


profile_records = []
dark_candidates = []
bright_candidates = []
ambiguous_candidates = []

for x, y in zip(candidate_x, candidate_y):

    angle = float(best_angle[y, x])

    nx = np.cos(angle)
    ny = np.sin(angle)

    offsets = np.arange(-PROFILE_RADIUS, PROFILE_RADIUS + 1)

    profile = np.array([
        bilinear_sample(
            image,
            x + offset * nx,
            y + offset * ny
        )
        for offset in offsets
    ])

    center_value = float(profile[PROFILE_RADIUS])

    # Compare center intensity with the two outer profile regions.
    side_values = np.concatenate([
        profile[:2],
        profile[-2:]
    ])

    side_mean = float(side_values.mean())

    dark_prominence = side_mean - center_value
    bright_prominence = center_value - side_mean

    polarity = "ambiguous"
    prominence = max(dark_prominence, bright_prominence)

    if dark_prominence >= PROFILE_PROMINENCE:
        polarity = "dark"
        dark_candidates.append((int(x), int(y), angle, dark_prominence))

    elif bright_prominence >= PROFILE_PROMINENCE:
        polarity = "bright"
        bright_candidates.append((int(x), int(y), angle, bright_prominence))

    else:
        ambiguous_candidates.append((int(x), int(y), angle, prominence))

    profile_records.append({
        "x": int(x),
        "y": int(y),
        "center_intensity": center_value,
        "side_mean": side_mean,
        "dark_prominence": dark_prominence,
        "bright_prominence": bright_prominence,
        "polarity": polarity,
        "hessian_eigenvalue": float(best_eigenvalue[y, x]),
        "normal_angle_degrees": float(np.degrees(angle)),
    })


print(f"Dark profile candidates: {len(dark_candidates)}")
print(f"Bright profile candidates: {len(bright_candidates)}")
print(f"Ambiguous candidates: {len(ambiguous_candidates)}")


# ------------------------------------------------------------
# 6. BUILD GEOMETRIC PAIR OPTIONS
# ------------------------------------------------------------

def angle_difference_degrees(a, b):
    """Orientation difference modulo 180 degrees."""

    difference = abs(np.degrees(a - b)) % 180.0
    return min(difference, 180.0 - difference)


pair_options = []

for dark_index, dark in enumerate(dark_candidates):

    dx, dy, dark_angle, dark_prominence = dark

    nx = np.cos(dark_angle)
    ny = np.sin(dark_angle)

    for bright_index, bright in enumerate(bright_candidates):

        bx, by, bright_angle, bright_prominence = bright

        vx = bx - dx
        vy = by - dy

        distance = float(np.hypot(vx, vy))

        if not (PAIR_MIN_DISTANCE <= distance <= PAIR_MAX_DISTANCE):
            continue

        # Candidate should lie approximately along the dark candidate's normal.
        projection = vx * nx + vy * ny

        if projection <= 0:
            continue

        # Orientation compatibility.
        angle_error = angle_difference_degrees(
            dark_angle, bright_angle
        )

        if angle_error > MAX_ANGLE_DIFFERENCE:
            continue

        # Require displacement to be reasonably aligned with the normal.
        perpendicular_error = abs(-vx * ny + vy * nx)

        if perpendicular_error > 1.5:
            continue

        # Lower cost means closer, better-aligned pair.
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


# ------------------------------------------------------------
# 7. STRICT ONE-TO-ONE GREEDY MATCHING
# ------------------------------------------------------------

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


print(f"Possible geometric pair options: {len(pair_options)}")
print(f"Accepted one-to-one pairs: {len(accepted_pairs)}")
print(f"Dark candidates used: {len(used_dark)}")
print(f"Bright candidates used: {len(used_bright)}")


# ------------------------------------------------------------
# 8. CONNECTED COMPONENT ANALYSIS OF ACCEPTED PAIRS
# ------------------------------------------------------------

paired_mask = np.zeros((height, width), dtype=np.uint8)

for pair in accepted_pairs:

    paired_mask[pair["dark_y"], pair["dark_x"]] = 255
    paired_mask[pair["bright_y"], pair["bright_x"]] = 255

pair_component_count, pair_labels = cv2.connectedComponents(
    paired_mask, connectivity=8
)

pair_component_records = []

for component_id in range(1, pair_component_count):

    component = pair_labels == component_id
    area = int(component.sum())

    if area == 0:
        continue

    cy, cx = np.where(component)

    pair_component_records.append({
        "component_id": component_id,
        "pixel_count": area,
        "bbox_width": int(cx.max() - cx.min() + 1),
        "bbox_height": int(cy.max() - cy.min() + 1),
        "centroid_x": float(cx.mean()),
        "centroid_y": float(cy.mean()),
    })


# ------------------------------------------------------------
# 9. SAVE CSV REPORTS
# ------------------------------------------------------------

pd.DataFrame(profile_records).to_csv(
    os.path.join(OUTPUT_DIR, "profile_polarity_audit.csv"),
    index=False
)

pd.DataFrame(pair_options).to_csv(
    os.path.join(OUTPUT_DIR, "all_geometric_pair_options.csv"),
    index=False
)

pd.DataFrame(accepted_pairs).to_csv(
    os.path.join(OUTPUT_DIR, "accepted_one_to_one_pairs.csv"),
    index=False
)

pd.DataFrame(component_records).to_csv(
    os.path.join(OUTPUT_DIR, "hysteresis_components.csv"),
    index=False
)

pd.DataFrame(pair_component_records).to_csv(
    os.path.join(OUTPUT_DIR, "paired_component_geometry.csv"),
    index=False
)


# ------------------------------------------------------------
# 10. SAVE DIAGNOSTIC MASKS
# ------------------------------------------------------------

dark_mask = np.zeros((height, width), dtype=np.uint8)
bright_mask = np.zeros((height, width), dtype=np.uint8)
ambiguous_mask = np.zeros((height, width), dtype=np.uint8)

for x, y, *_ in dark_candidates:
    dark_mask[y, x] = 255

for x, y, *_ in bright_candidates:
    bright_mask[y, x] = 255

for x, y, *_ in ambiguous_candidates:
    ambiguous_mask[y, x] = 255

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "dark_profile_candidates.png"),
    dark_mask
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "bright_profile_candidates.png"),
    bright_mask
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "ambiguous_profile_candidates.png"),
    ambiguous_mask
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "paired_one_to_one_mask.png"),
    paired_mask
)


# ------------------------------------------------------------
# 11. CREATE OVERLAY VISUALIZATION
# ------------------------------------------------------------

overlay = cv2.cvtColor(
    image.astype(np.uint8),
    cv2.COLOR_GRAY2BGR
)

# Dark candidates: blue
for x, y, *_ in dark_candidates:
    cv2.circle(overlay, (x, y), 1, (255, 0, 0), -1)

# Bright candidates: red
for x, y, *_ in bright_candidates:
    cv2.circle(overlay, (x, y), 1, (0, 0, 255), -1)

# Accepted pairs: green line and endpoints
for pair in accepted_pairs:

    p1 = (pair["dark_x"], pair["dark_y"])
    p2 = (pair["bright_x"], pair["bright_y"])

    cv2.line(overlay, p1, p2, (0, 255, 0), 1)
    cv2.circle(overlay, p1, 2, (0, 255, 0), -1)
    cv2.circle(overlay, p2, 2, (0, 255, 0), -1)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "stroke_pairing_v4_overlay.png"),
    overlay
)


# ------------------------------------------------------------
# 12. SUMMARY FIGURE
# ------------------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(best_response, cmap="inferno")
axes[0, 1].set_title("Hessian response")

axes[0, 2].imshow(candidate_mask, cmap="gray")
axes[0, 2].set_title("Hysteresis candidates")

axes[1, 0].imshow(dark_mask, cmap="gray")
axes[1, 0].set_title("Dark profile candidates")

axes[1, 1].imshow(bright_mask, cmap="gray")
axes[1, 1].set_title("Bright profile candidates")

axes[1, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
axes[1, 2].set_title("One-to-one accepted pairs")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = os.path.join(
    OUTPUT_DIR, "stroke_pairing_v4_diagnostic.png"
)

plt.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)


# ------------------------------------------------------------
# 13. SUMMARY REPORT
# ------------------------------------------------------------

summary = {
    "image": "JPCLN001.jpg",
    "image_width": width,
    "image_height": height,
    "high_threshold": high_threshold,
    "low_threshold": low_threshold,
    "hysteresis_candidates": len(candidate_x),
    "dark_profile_candidates": len(dark_candidates),
    "bright_profile_candidates": len(bright_candidates),
    "ambiguous_candidates": len(ambiguous_candidates),
    "geometric_pair_options": len(pair_options),
    "accepted_one_to_one_pairs": len(accepted_pairs),
    "unused_dark_candidates": len(dark_candidates) - len(used_dark),
    "unused_bright_candidates": len(bright_candidates) - len(used_bright),
    "paired_connected_components": len(pair_component_records),
}

if accepted_pairs:

    distances = [p["distance_px"] for p in accepted_pairs]
    angle_errors = [
        p["angle_difference_degrees"] for p in accepted_pairs
    ]

    summary.update({
        "mean_pair_distance_px": float(np.mean(distances)),
        "median_pair_distance_px": float(np.median(distances)),
        "mean_orientation_error_degrees": float(np.mean(angle_errors)),
        "median_orientation_error_degrees": float(np.median(angle_errors)),
    })

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "v4_summary.csv"),
    index=False
)

print("\n" + "=" * 65)
print("V4 SUMMARY")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved results to:")
print(OUTPUT_DIR)

print("\nDiagnostic figure:")
print(figure_path)

print("\nV4 completed.")
print("This is a diagnostic candidate detector, not proof of artificial markings.")
