
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT / "data/raw/jsrt/images/JPCLN001.jpg"

OUTPUT_DIR = (
    ROOT / "results/jsrt_diagnostics/"
    "hessian_stroke_diagnostic_v2"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIGMAS = [1.0, 1.5]
BORDER = 8

HIGH_PERCENTILE = 97.5
LOW_PERCENTILE = 90.0

MIN_COMPONENT_AREA = 5

PROFILE_OFFSETS = np.arange(-3, 4, dtype=np.float32)

SINGLE_EXCURSION = 8.0
BIPHASIC_AMPLITUDE = 15.0

# Prevent profiles from crossing image borders.
PROFILE_MARGIN = 4


# ============================================================
# LOAD ORIGINAL IMAGE
# ============================================================

image = cv2.imread(
    str(IMAGE_PATH),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

gray = image.astype(np.float32)

height, width = gray.shape

print("Image:", IMAGE_PATH.name)
print("Shape:", gray.shape)


# ============================================================
# MULTI-SCALE HESSIAN EIGENVALUES
# ============================================================

best_abs_eigenvalue = np.zeros_like(gray)

best_eigenvalue = np.zeros_like(gray)
best_angle = np.zeros_like(gray)
best_sigma = np.zeros_like(gray)

for sigma in SIGMAS:

    hxx = gaussian_filter(
        gray, sigma=sigma, order=(0, 2)
    ) * sigma**2

    hyy = gaussian_filter(
        gray, sigma=sigma, order=(2, 0)
    ) * sigma**2

    hxy = gaussian_filter(
        gray, sigma=sigma, order=(1, 1)
    ) * sigma**2

    trace = hxx + hyy

    discriminant = np.sqrt(
        np.maximum(
            (hxx - hyy)**2 + 4 * hxy**2,
            0
        )
    )

    eig1 = 0.5 * (trace + discriminant)
    eig2 = 0.5 * (trace - discriminant)

    # Select the eigenvalue with the largest absolute magnitude.
    choose_eig1 = np.abs(eig1) >= np.abs(eig2)

    dominant = np.where(
        choose_eig1, eig1, eig2
    )

    # Eigenvector angle associated with dominant eigenvalue.
    angle = 0.5 * np.arctan2(
        2 * hxy,
        hxx - hyy
    )

    angle = np.where(
        choose_eig1,
        angle,
        angle + np.pi / 2
    )

    update = np.abs(dominant) > best_abs_eigenvalue

    best_abs_eigenvalue[update] = np.abs(dominant[update])
    best_eigenvalue[update] = dominant[update]
    best_angle[update] = angle[update]
    best_sigma[update] = sigma


# ============================================================
# BORDER EXCLUSION
# ============================================================

valid = np.zeros_like(gray, dtype=bool)

valid[
    BORDER:height-BORDER,
    BORDER:width-BORDER
] = True

valid_values = best_abs_eigenvalue[valid]

high_threshold = np.percentile(
    valid_values, HIGH_PERCENTILE
)

low_threshold = np.percentile(
    valid_values, LOW_PERCENTILE
)

print("\nHigh threshold:", high_threshold)
print("Low threshold:", low_threshold)


# ============================================================
# NON-MAXIMUM SUPPRESSION ALONG NORMAL
# ============================================================

yy, xx = np.indices(
    (height, width), dtype=np.float32
)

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
)

nms &= valid


# ============================================================
# HYSTERESIS LINKING
# ============================================================

def hysteresis_components(response, high, low):

    weak = (
        nms
        & (response >= low)
    )

    strong = (
        nms
        & (response >= high)
    )

    number, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            weak.astype(np.uint8),
            connectivity=8
        )
    )

    result = np.zeros_like(weak)

    rows = []

    for component_id in range(1, number):

        component = labels == component_id

        area = int(component.sum())

        has_seed = np.any(strong & component)

        if area >= MIN_COMPONENT_AREA and has_seed:

            result[component] = True

            ys, xs = np.where(component)

            rows.append({
                "component_id": component_id,
                "area": area,
                "x_min": int(xs.min()),
                "x_max": int(xs.max()),
                "y_min": int(ys.min()),
                "y_max": int(ys.max())
            })

    return result, rows


dark_response = np.where(
    best_eigenvalue < 0,
    best_abs_eigenvalue,
    0
)

bright_response = np.where(
    best_eigenvalue > 0,
    best_abs_eigenvalue,
    0
)

dark_candidates, dark_components = hysteresis_components(
    dark_response,
    high_threshold,
    low_threshold
)

bright_candidates, bright_components = hysteresis_components(
    bright_response,
    high_threshold,
    low_threshold
)

all_candidates = dark_candidates | bright_candidates


# ============================================================
# PROFILE CLASSIFICATION
# ============================================================

def sample_profile(x, y):

    angle = best_angle[y, x]

    nx = np.cos(angle)
    ny = np.sin(angle)

    sx = (
        x + PROFILE_OFFSETS * nx
    ).astype(np.float32)

    sy = (
        y + PROFILE_OFFSETS * ny
    ).astype(np.float32)

    profile = cv2.remap(
        gray,
        sx.reshape(1, -1),
        sy.reshape(1, -1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    ).ravel()

    return profile


profile_rows = []

final_candidates = np.zeros_like(all_candidates)

candidate_y, candidate_x = np.where(all_candidates)

for y, x in zip(candidate_y, candidate_x):

    if (
        x < PROFILE_MARGIN
        or x >= width - PROFILE_MARGIN
        or y < PROFILE_MARGIN
        or y >= height - PROFILE_MARGIN
    ):
        continue

    profile = sample_profile(x, y)

    center = profile[3]

    endpoint_mean = (
        profile[0] + profile[-1]
    ) / 2

    excursion = center - endpoint_mean

    single_peak = (
        center > profile[0]
        and center > profile[-1]
        and excursion >= SINGLE_EXCURSION
    )

    single_valley = (
        center < profile[0]
        and center < profile[-1]
        and excursion <= -SINGLE_EXCURSION
    )

    amplitude = float(
        profile.max() - profile.min()
    )

    # Biphasic candidate: both a dark and bright excursion
    # relative to the profile endpoints.
    baseline = endpoint_mean

    has_dark_excursion = (
        baseline - profile.min()
    ) >= BIPHASIC_AMPLITUDE / 2

    has_bright_excursion = (
        profile.max() - baseline
    ) >= BIPHASIC_AMPLITUDE / 2

    biphasic = (
        has_dark_excursion
        and has_bright_excursion
        and amplitude >= BIPHASIC_AMPLITUDE
    )

    accepted = (
        single_peak
        or single_valley
        or biphasic
    )

    if accepted:
        final_candidates[y, x] = True

    profile_rows.append({
        "x": int(x),
        "y": int(y),
        "polarity": (
            "dark" if best_eigenvalue[y, x] < 0
            else "bright"
        ),
        "sigma": float(best_sigma[y, x]),
        "response": float(best_abs_eigenvalue[y, x]),
        "excursion": float(excursion),
        "amplitude": amplitude,
        "single_peak": bool(single_peak),
        "single_valley": bool(single_valley),
        "biphasic": bool(biphasic),
        "accepted": bool(accepted),
        "profile": ",".join(
            f"{v:.2f}" for v in profile
        )
    })


# ============================================================
# COMPONENT STATISTICS
# ============================================================

def component_count(mask):

    number, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )
    )

    areas = [
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, number)
    ]

    return len(areas), areas


dark_count, dark_areas = component_count(dark_candidates)
bright_count, bright_areas = component_count(bright_candidates)

all_count, all_areas = component_count(all_candidates)

final_count, final_areas = component_count(final_candidates)


# ============================================================
# SAVE CSV AND MASKS
# ============================================================

pd.DataFrame(profile_rows).to_csv(
    OUTPUT_DIR / "perpendicular_profiles.csv",
    index=False
)

pd.DataFrame(
    dark_components + bright_components
).to_csv(
    OUTPUT_DIR / "hysteresis_components.csv",
    index=False
)

for name, mask in [
    ("dark_candidates.png", dark_candidates),
    ("bright_candidates.png", bright_candidates),
    ("all_candidates.png", all_candidates),
    ("final_candidates.png", final_candidates)
]:

    cv2.imwrite(
        str(OUTPUT_DIR / name),
        mask.astype(np.uint8) * 255
    )


# ============================================================
# VISUALIZATION
# ============================================================

display_response = np.log1p(best_abs_eigenvalue)

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 12)
)

axes[0, 0].imshow(image, cmap="gray")
axes[0, 0].set_title("Original JPCLN001")

axes[0, 1].imshow(
    display_response,
    cmap="inferno"
)
axes[0, 1].set_title(
    "Log-scaled absolute Hessian response"
)

axes[1, 0].imshow(image, cmap="gray")

orange = np.zeros((height, width, 4))
orange[all_candidates] = [1, 0.6, 0, 0.95]

axes[1, 0].imshow(orange)
axes[1, 0].set_title(
    f"Hysteresis candidates: {int(all_candidates.sum())}"
)

axes[1, 1].imshow(image, cmap="gray")

green = np.zeros((height, width, 4))
green[final_candidates] = [0, 1, 0.2, 0.95]

axes[1, 1].imshow(green)
axes[1, 1].set_title(
    f"Profile-filtered: {int(final_candidates.sum())}"
)

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

figure_path = (
    OUTPUT_DIR / "hessian_stroke_diagnostic_v2.png"
)

fig.savefig(
    figure_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# SAMPLE 10 PERPENDICULAR PROFILES
# ============================================================

accepted_rows = [
    row for row in profile_rows
    if row["accepted"]
]

sample_rows = accepted_rows[:10]

if len(sample_rows) == 0:
    sample_rows = profile_rows[:10]

fig, axes = plt.subplots(
    max(1, len(sample_rows)),
    1,
    figsize=(9, max(4, 2.2 * len(sample_rows))),
    squeeze=False
)

for ax, row in zip(axes[:, 0], sample_rows):

    values = np.array([
        float(v) for v in row["profile"].split(",")
    ])

    ax.plot(PROFILE_OFFSETS, values, marker="o")
    ax.axvline(0, linestyle="--")
    ax.set_title(
        f"({row['x']}, {row['y']}) "
        f"{row['polarity']} "
        f"accepted={row['accepted']}"
    )

    ax.set_xlabel("Distance from candidate center (pixels)")
    ax.set_ylabel("Grayscale intensity")
    ax.grid(True)

profile_figure = OUTPUT_DIR / "sample_profiles.png"

plt.tight_layout()
fig.savefig(profile_figure, dpi=160, bbox_inches="tight")
plt.close(fig)


# ============================================================
# REPORT
# ============================================================

print("\n========================================")
print("HESSIAN STROKE DIAGNOSTIC V2")
print("========================================")

print("High threshold:", round(float(high_threshold), 3))
print("Low threshold:", round(float(low_threshold), 3))

print("Dark candidate pixels:", int(dark_candidates.sum()))
print("Dark components:", dark_count)

print("Bright candidate pixels:", int(bright_candidates.sum()))
print("Bright components:", bright_count)

print("Combined candidate pixels:", int(all_candidates.sum()))
print("Combined components:", all_count)

print("Profile-tested pixels:", len(profile_rows))
print("Accepted profile pixels:", int(final_candidates.sum()))
print("Final components:", final_count)

print("\nVisualization:", figure_path)
print("Sample profiles:", profile_figure)
print("Output directory:", OUTPUT_DIR)

print("\nOriginal images and masks were not modified.")
print("No trained checkpoints were loaded or modified.")
