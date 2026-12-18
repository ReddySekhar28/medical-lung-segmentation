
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
    "stroke_pairing_v3"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMAS = [1.0, 1.5]
BORDER = 8

HIGH_PERCENTILE = 97.5
LOW_PERCENTILE = 90.0

MIN_COMPONENT_AREA = 5

PAIR_MIN_DISTANCE = 1
PAIR_MAX_DISTANCE = 4
MAX_NORMAL_ANGLE_DEG = 30.0

PROFILE_OFFSETS = np.arange(-4, 5, dtype=np.float32)
PROFILE_PROMINENCE = 25.0
PROFILE_PAIR_MAX_DISTANCE = 4

# ============================================================
# LOAD IMAGE
# ============================================================

image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

gray = image.astype(np.float32)
height, width = gray.shape

print("Image:", IMAGE_PATH.name)
print("Shape:", gray.shape)


# ============================================================
# REPRODUCE V2 HESSIAN CANDIDATE GENERATION
# ============================================================

best_abs_eigenvalue = np.zeros_like(gray)
best_eigenvalue = np.zeros_like(gray)
best_angle = np.zeros_like(gray)
best_sigma = np.zeros_like(gray)

for sigma in SIGMAS:

    hxx = gaussian_filter(gray, sigma=sigma, order=(0, 2)) * sigma**2
    hyy = gaussian_filter(gray, sigma=sigma, order=(2, 0)) * sigma**2
    hxy = gaussian_filter(gray, sigma=sigma, order=(1, 1)) * sigma**2

    trace = hxx + hyy

    discriminant = np.sqrt(
        np.maximum((hxx - hyy)**2 + 4 * hxy**2, 0)
    )

    eig1 = 0.5 * (trace + discriminant)
    eig2 = 0.5 * (trace - discriminant)

    choose_eig1 = np.abs(eig1) >= np.abs(eig2)

    dominant = np.where(choose_eig1, eig1, eig2)

    angle = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
    angle = np.where(choose_eig1, angle, angle + np.pi / 2)

    update = np.abs(dominant) > best_abs_eigenvalue

    best_abs_eigenvalue[update] = np.abs(dominant[update])
    best_eigenvalue[update] = dominant[update]
    best_angle[update] = angle[update]
    best_sigma[update] = sigma


# ============================================================
# THRESHOLDS AND NON-MAXIMUM SUPPRESSION
# ============================================================

valid = np.zeros_like(gray, dtype=bool)
valid[BORDER:height-BORDER, BORDER:width-BORDER] = True

high_threshold = np.percentile(
    best_abs_eigenvalue[valid], HIGH_PERCENTILE
)
low_threshold = np.percentile(
    best_abs_eigenvalue[valid], LOW_PERCENTILE
)

yy, xx = np.indices((height, width), dtype=np.float32)

normal_x = np.cos(best_angle)
normal_y = np.sin(best_angle)

plus = cv2.remap(
    best_abs_eigenvalue,
    xx + normal_x,
    yy + normal_y,
    cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_REPLICATE
)

minus = cv2.remap(
    best_abs_eigenvalue,
    xx - normal_x,
    yy - normal_y,
    cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_REPLICATE
)

nms = (
    (best_abs_eigenvalue >= plus)
    & (best_abs_eigenvalue >= minus)
    & valid
)


# ============================================================
# HYSTERESIS COMPONENTS - SAME V2 LOGIC
# ============================================================

def hysteresis_components(response):

    weak = nms & (response >= low_threshold)
    strong = nms & (response >= high_threshold)

    number, labels, stats, _ = cv2.connectedComponentsWithStats(
        weak.astype(np.uint8),
        connectivity=8
    )

    result = np.zeros_like(weak)

    for component_id in range(1, number):

        component = labels == component_id

        if (
            int(component.sum()) >= MIN_COMPONENT_AREA
            and np.any(strong & component)
        ):
            result[component] = True

    return result


dark_response = np.where(
    best_eigenvalue < 0, best_abs_eigenvalue, 0
)

bright_response = np.where(
    best_eigenvalue > 0, best_abs_eigenvalue, 0
)

dark_candidates = hysteresis_components(dark_response)
bright_candidates = hysteresis_components(bright_response)

all_candidates = dark_candidates | bright_candidates


# ============================================================
# PROFILE SAMPLING
# ============================================================

def sample_profile(x, y):

    angle = best_angle[y, x]

    nx = np.cos(angle)
    ny = np.sin(angle)

    sx = (x + PROFILE_OFFSETS * nx).astype(np.float32)
    sy = (y + PROFILE_OFFSETS * ny).astype(np.float32)

    return cv2.remap(
        gray,
        sx.reshape(1, -1),
        sy.reshape(1, -1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    ).ravel()


def profile_extrema(profile):

    dark_positions = []
    bright_positions = []

    for i in range(1, len(profile) - 1):

        left = float(profile[i - 1])
        center = float(profile[i])
        right = float(profile[i + 1])

        dark_prominence = min(left, right) - center
        bright_prominence = center - max(left, right)

        if dark_prominence >= PROFILE_PROMINENCE:
            dark_positions.append(i)

        if bright_prominence >= PROFILE_PROMINENCE:
            bright_positions.append(i)

    return dark_positions, bright_positions


def has_profile_pair(dark_positions, bright_positions):

    for d in dark_positions:
        for b in bright_positions:

            distance = abs(
                float(PROFILE_OFFSETS[d] - PROFILE_OFFSETS[b])
            )

            if 1 <= distance <= PROFILE_PAIR_MAX_DISTANCE:
                return True

    return False


# ============================================================
# GEOMETRIC DARK-BRIGHT PAIRING
# ============================================================

dark_y, dark_x = np.where(dark_candidates)
bright_y, bright_x = np.where(bright_candidates)

bright_lookup = set(zip(bright_y.tolist(), bright_x.tolist()))

paired_dark = np.zeros_like(dark_candidates)
paired_bright = np.zeros_like(bright_candidates)

pair_rows = []

cos_limit = np.cos(np.deg2rad(MAX_NORMAL_ANGLE_DEG))

for y, x in zip(dark_y, dark_x):

    angle_d = float(best_angle[y, x])

    nx = np.cos(angle_d)
    ny = np.sin(angle_d)

    for distance in range(PAIR_MIN_DISTANCE, PAIR_MAX_DISTANCE + 1):

        for sign in (-1, 1):

            tx = int(round(x + sign * distance * nx))
            ty = int(round(y + sign * distance * ny))

            if (ty, tx) not in bright_lookup:
                continue

            angle_b = float(best_angle[ty, tx])

            # Hessian normals are unoriented: compare modulo 180 degrees.
            alignment = abs(np.cos(angle_d - angle_b))

            if alignment < cos_limit:
                continue

            paired_dark[y, x] = True
            paired_bright[ty, tx] = True

            pair_rows.append({
                "dark_x": int(x),
                "dark_y": int(y),
                "bright_x": int(tx),
                "bright_y": int(ty),
                "distance_px": float(
                    np.hypot(tx - x, ty - y)
                ),
                "normal_alignment": float(alignment)
            })

            break

        if paired_dark[y, x]:
            break


paired_candidates = paired_dark | paired_bright

unpaired_dark = dark_candidates & ~paired_dark
unpaired_bright = bright_candidates & ~paired_bright

unpaired_candidates = unpaired_dark | unpaired_bright


# ============================================================
# PROFILE AUDIT OF ALL CANDIDATES
# ============================================================

profile_rows = []

profile_paired = np.zeros_like(all_candidates)
profile_rejected = np.zeros_like(all_candidates)

candidate_y, candidate_x = np.where(all_candidates)

for y, x in zip(candidate_y, candidate_x):

    if (
        x < 5 or x >= width - 5
        or y < 5 or y >= height - 5
    ):
        continue

    profile = sample_profile(x, y)

    dark_positions, bright_positions = profile_extrema(profile)

    actual_dark = profile[4] < np.mean(
        [profile[2], profile[6]]
    )

    actual_bright = profile[4] > np.mean(
        [profile[2], profile[6]]
    )

    eigen_polarity = (
        "dark_hessian"
        if best_eigenvalue[y, x] < 0
        else "bright_hessian"
    )

    actual_polarity = (
        "dark_profile" if actual_dark
        else "bright_profile" if actual_bright
        else "neither"
    )

    profile_pair = has_profile_pair(
        dark_positions,
        bright_positions
    )

    # Record evidence independently; do not treat a single extremum
    # as proof of a contour stroke.
    accepted_pair = (
        profile_pair
        and paired_candidates[y, x]
    )

    if accepted_pair:
        profile_paired[y, x] = True
    else:
        profile_rejected[y, x] = True

    profile_rows.append({
        "x": int(x),
        "y": int(y),
        "hessian_polarity": eigen_polarity,
        "profile_polarity": actual_polarity,
        "polarity_agreement": (
            (eigen_polarity == "dark_hessian" and actual_dark)
            or (eigen_polarity == "bright_hessian" and actual_bright)
        ),
        "dark_extrema_offsets": ",".join(
            str(int(PROFILE_OFFSETS[i]))
            for i in dark_positions
        ),
        "bright_extrema_offsets": ",".join(
            str(int(PROFILE_OFFSETS[i]))
            for i in bright_positions
        ),
        "profile_pair": bool(profile_pair),
        "geometric_pair": bool(paired_candidates[y, x]),
        "accepted_pair_evidence": bool(accepted_pair),
        "profile": ",".join(f"{v:.2f}" for v in profile)
    })


# ============================================================
# COMPONENT GEOMETRY
# ============================================================

def component_statistics(mask, name):

    number, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    rows = []

    for component_id in range(1, number):

        ys, xs = np.where(labels == component_id)

        area = len(xs)

        if area == 0:
            continue

        points = np.column_stack([xs, ys]).astype(np.float32)

        centered = points - points.mean(axis=0)

        covariance = np.cov(centered.T) if area > 1 else np.zeros((2, 2))

        eigenvalues = np.linalg.eigvalsh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0)

        major = 4 * np.sqrt(eigenvalues[-1]) if area > 1 else 1.0
        minor = 4 * np.sqrt(eigenvalues[0]) if area > 1 else 1.0

        rows.append({
            "candidate_type": name,
            "component_id": int(component_id),
            "area_pixels": int(area),
            "x_min": int(xs.min()),
            "x_max": int(xs.max()),
            "y_min": int(ys.min()),
            "y_max": int(ys.max()),
            "major_axis_estimate": float(major),
            "minor_axis_estimate": float(minor),
            "aspect_ratio": float(major / max(minor, 1e-6))
        })

    return rows


component_rows = []

for name, mask in [
    ("dark", dark_candidates),
    ("bright", bright_candidates),
    ("paired", paired_candidates),
    ("unpaired", unpaired_candidates),
    ("profile_pair_evidence", profile_paired),
    ("profile_rejected", profile_rejected)
]:
    component_rows.extend(component_statistics(mask, name))


# ============================================================
# SAVE TABLES AND MASKS
# ============================================================

pd.DataFrame(pair_rows).to_csv(
    OUTPUT_DIR / "geometric_pairs.csv", index=False
)

pd.DataFrame(profile_rows).to_csv(
    OUTPUT_DIR / "profile_audit.csv", index=False
)

pd.DataFrame(component_rows).to_csv(
    OUTPUT_DIR / "component_geometry.csv", index=False
)

for name, mask in [
    ("dark_candidates.png", dark_candidates),
    ("bright_candidates.png", bright_candidates),
    ("paired_candidates.png", paired_candidates),
    ("unpaired_candidates.png", unpaired_candidates),
    ("profile_pair_evidence.png", profile_paired),
    ("profile_rejected.png", profile_rejected)
]:
    cv2.imwrite(
        str(OUTPUT_DIR / name),
        mask.astype(np.uint8) * 255
    )


# ============================================================
# VISUALIZATION
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(image, cmap="gray")
overlay = np.zeros((height, width, 4))
overlay[paired_dark] = [1, 0, 0, 0.95]
overlay[paired_bright] = [0, 0.8, 1, 0.95]
axes[0, 1].imshow(overlay)
axes[0, 1].set_title("Geometrically paired: dark / bright")

axes[0, 2].imshow(image, cmap="gray")
overlay = np.zeros((height, width, 4))
overlay[unpaired_dark] = [1, 0.2, 0.2, 0.95]
overlay[unpaired_bright] = [1, 0.8, 0, 0.95]
axes[0, 2].imshow(overlay)
axes[0, 2].set_title("Unpaired dark / bright candidates")

axes[1, 0].imshow(image, cmap="gray")
overlay = np.zeros((height, width, 4))
overlay[profile_paired] = [0, 1, 0.2, 0.95]
axes[1, 0].imshow(overlay)
axes[1, 0].set_title("Geometric + profile pair evidence")

axes[1, 1].imshow(image, cmap="gray")
overlay = np.zeros((height, width, 4))
overlay[profile_rejected] = [1, 0, 1, 0.85]
axes[1, 1].imshow(overlay)
axes[1, 1].set_title("Candidates without pair evidence")

axes[1, 2].imshow(np.log1p(best_abs_eigenvalue), cmap="inferno")
axes[1, 2].set_title("Log Hessian response")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = OUTPUT_DIR / "stroke_pairing_v3_diagnostic.png"
fig.savefig(figure_path, dpi=180, bbox_inches="tight")
plt.close(fig)


# ============================================================
# SUMMARY
# ============================================================

total = int(all_candidates.sum())
paired = int(paired_candidates.sum())
unpaired = int(unpaired_candidates.sum())

profile_count = len(profile_rows)

profile_pair_count = int(profile_paired.sum())

agreement_count = sum(
    row["polarity_agreement"] for row in profile_rows
)

print("\n==============================================")
print("JSRT HESSIAN STROKE PAIRING DIAGNOSTIC V3")
print("==============================================")

print("High threshold:", round(float(high_threshold), 3))
print("Low threshold:", round(float(low_threshold), 3))

print("Dark candidates:", int(dark_candidates.sum()))
print("Bright candidates:", int(bright_candidates.sum()))
print("Combined candidates:", total)

print("Geometric pair records:", len(pair_rows))
print("Paired candidate pixels:", paired)
print("Unpaired candidate pixels:", unpaired)

print("Profile-tested pixels:", profile_count)
print("Profile-pair evidence pixels:", profile_pair_count)

print(
    "Hessian/profile polarity agreement:",
    agreement_count,
    "/",
    profile_count
)

print("\nOutput directory:", OUTPUT_DIR)
print("Visualization:", figure_path)

print("\nOriginal images and masks were not modified.")
print("No trained checkpoints were loaded or modified.")
