
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu


# ============================================================
# V4 CROSS-DATASET COMPARISON
# Internal Test (107) vs JSRT (247)
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INTERNAL_CSV = os.path.join(
    PROJECT_ROOT, "data", "splits", "test_internal_split.csv"
)

JSRT_CSV = os.path.join(
    PROJECT_ROOT, "data", "splits", "jsrt_external_pfs.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "jsrt_diagnostics",
    "v4_cross_dataset_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# EXACT V4 PARAMETERS
# ============================================================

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

BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 42


# ============================================================
# 1. PATH RESOLUTION
# ============================================================

def resolve_image_path(path_value):

    path_value = str(path_value).strip()
    normalized = path_value.replace("\\", os.sep)

    if os.path.isabs(normalized) and os.path.isfile(normalized):
        return normalized

    candidate = os.path.join(PROJECT_ROOT, normalized)

    if os.path.isfile(candidate):
        return candidate

    candidate = os.path.abspath(normalized)

    if os.path.isfile(candidate):
        return candidate

    raise FileNotFoundError(
        f"Image not found: {path_value}"
    )


# ============================================================
# 2. IMAGE LOADING
# ============================================================

def load_image(path):

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise RuntimeError(f"Could not read image: {path}")

    return image.astype(np.float32)


# ============================================================
# 3. BILINEAR SAMPLING
# ============================================================

def bilinear_sample(array, x, y):

    height, width = array.shape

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


# ============================================================
# 4. ANGLE DIFFERENCE
# ============================================================

def angle_difference_degrees(a, b):

    difference = abs(np.degrees(a - b)) % 180.0

    return min(difference, 180.0 - difference)


# ============================================================
# 5. V4 HESSIAN DETECTOR
# ============================================================

def run_v4(image):

    height, width = image.shape

    if height <= 2 * BORDER or width <= 2 * BORDER:
        raise ValueError("Image is too small.")

    # --------------------------------------------------------
    # MULTI-SCALE HESSIAN
    # --------------------------------------------------------

    best_response = np.zeros_like(image, dtype=np.float32)
    best_eigenvalue = np.zeros_like(image, dtype=np.float32)
    best_angle = np.zeros_like(image, dtype=np.float32)

    for sigma in SIGMAS:

        hxx = gaussian_filter(
            image, sigma=sigma, order=(0, 2)
        ) * sigma ** 2

        hyy = gaussian_filter(
            image, sigma=sigma, order=(2, 0)
        ) * sigma ** 2

        hxy = gaussian_filter(
            image, sigma=sigma, order=(1, 1)
        ) * sigma ** 2

        trace = hxx + hyy

        discriminant = np.sqrt(
            np.maximum(
                (hxx - hyy) ** 2 + 4.0 * hxy ** 2,
                0
            )
        )

        eig1 = 0.5 * (trace + discriminant)
        eig2 = 0.5 * (trace - discriminant)

        angle1 = 0.5 * np.arctan2(
            2.0 * hxy,
            hxx - hyy
        )

        choose_eig1 = np.abs(eig1) >= np.abs(eig2)

        dominant = np.where(
            choose_eig1, eig1, eig2
        )

        angle = angle1 + np.where(
            choose_eig1, 0.0, np.pi / 2.0
        )

        response = np.abs(dominant)

        update = response > best_response

        best_response[update] = response[update]
        best_eigenvalue[update] = dominant[update]
        best_angle[update] = angle[update]

    # --------------------------------------------------------
    # NON-MAXIMUM SUPPRESSION
    # --------------------------------------------------------

    yy, xx = np.mgrid[0:height, 0:width]

    normal_x = np.cos(best_angle)
    normal_y = np.sin(best_angle)

    plus_x = np.clip(
        np.rint(xx + normal_x).astype(int),
        0, width - 1
    )

    plus_y = np.clip(
        np.rint(yy + normal_y).astype(int),
        0, height - 1
    )

    minus_x = np.clip(
        np.rint(xx - normal_x).astype(int),
        0, width - 1
    )

    minus_y = np.clip(
        np.rint(yy - normal_y).astype(int),
        0, height - 1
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

    # --------------------------------------------------------
    # HYSTERESIS
    # --------------------------------------------------------

    labels, number_components = label(
        low_mask,
        structure=np.ones((3, 3))
    )

    candidate_mask = np.zeros_like(low_mask, dtype=bool)

    for component_id in range(1, number_components + 1):

        component = labels == component_id

        area = int(component.sum())

        contains_high_seed = bool(
            np.any(high_mask & component)
        )

        if area >= MIN_COMPONENT_AREA and contains_high_seed:
            candidate_mask |= component

    candidate_y, candidate_x = np.where(candidate_mask)

    # --------------------------------------------------------
    # PROFILE POLARITY
    # --------------------------------------------------------

    dark_candidates = []
    bright_candidates = []
    ambiguous_count = 0

    offsets = np.arange(
        -PROFILE_RADIUS,
        PROFILE_RADIUS + 1
    )

    for x, y in zip(candidate_x, candidate_y):

        angle = float(best_angle[y, x])

        nx = np.cos(angle)
        ny = np.sin(angle)

        profile = np.array([
            bilinear_sample(
                image,
                x + offset * nx,
                y + offset * ny
            )
            for offset in offsets
        ])

        center_value = float(profile[PROFILE_RADIUS])

        side_values = np.concatenate([
            profile[:2],
            profile[-2:]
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

        else:

            ambiguous_count += 1

    # --------------------------------------------------------
    # GEOMETRIC PAIR OPTIONS
    # --------------------------------------------------------

    pair_options = []

    if bright_candidates:

        bright_coordinates = np.array([
            [item[0], item[1]]
            for item in bright_candidates
        ], dtype=np.float64)

        tree = cKDTree(bright_coordinates)

        for dark_index, dark in enumerate(dark_candidates):

            dx, dy, dark_angle, _ = dark

            nx = np.cos(dark_angle)
            ny = np.sin(dark_angle)

            nearby = tree.query_ball_point(
                [dx, dy],
                r=PAIR_MAX_DISTANCE
            )

            nearby.sort()

            for bright_index in nearby:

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
                    bright_angle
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
                    "cost": cost
                })

    # --------------------------------------------------------
    # GREEDY ONE-TO-ONE MATCHING
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CONNECTED COMPONENTS
    # --------------------------------------------------------

    paired_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for pair in accepted_pairs:

        paired_mask[pair["dark_y"], pair["dark_x"]] = 255
        paired_mask[pair["bright_y"], pair["bright_x"]] = 255

    component_count, pair_labels = cv2.connectedComponents(
        paired_mask,
        connectivity=8
    )

    component_areas = []

    for component_id in range(1, component_count):

        area = int(np.sum(pair_labels == component_id))

        if area > 0:
            component_areas.append(area)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    distances = [
        p["distance_px"] for p in accepted_pairs
    ]

    angle_errors = [
        p["angle_difference_degrees"]
        for p in accepted_pairs
    ]

    total_pixels = height * width

    return {
        "image_width": width,
        "image_height": height,

        "high_threshold": float(high_threshold),
        "low_threshold": float(low_threshold),

        "hysteresis_candidates": len(candidate_x),

        "dark_candidates": len(dark_candidates),
        "bright_candidates": len(bright_candidates),
        "ambiguous_candidates": ambiguous_count,

        "geometric_pair_options": len(pair_options),
        "accepted_pairs": len(accepted_pairs),

        "unused_dark_candidates": (
            len(dark_candidates) - len(used_dark)
        ),

        "unused_bright_candidates": (
            len(bright_candidates) - len(used_bright)
        ),

        "paired_connected_components": len(component_areas),

        "paired_component_mean_area": (
            float(np.mean(component_areas))
            if component_areas else 0.0
        ),

        "paired_component_max_area": (
            int(max(component_areas))
            if component_areas else 0
        ),

        "pair_density_per_10000_pixels": (
            len(accepted_pairs) / total_pixels * 10000
        ),

        "hysteresis_density_per_10000_pixels": (
            len(candidate_x) / total_pixels * 10000
        ),

        "dark_bright_candidate_ratio": (
            len(dark_candidates) / len(bright_candidates)
            if bright_candidates else np.nan
        ),

        "mean_pair_distance_px": (
            float(np.mean(distances)) if distances else np.nan
        ),

        "median_pair_distance_px": (
            float(np.median(distances)) if distances else np.nan
        ),

        "mean_orientation_error_degrees": (
            float(np.mean(angle_errors))
            if angle_errors else np.nan
        ),

        "median_orientation_error_degrees": (
            float(np.median(angle_errors))
            if angle_errors else np.nan
        )
    }


# ============================================================
# 6. LOAD MANIFESTS
# ============================================================

def load_manifest(path, dataset_name):

    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if "image_path" not in df.columns:
        raise ValueError(
            f"Missing image_path column in {path}"
        )

    if "patient_id" not in df.columns:
        df["patient_id"] = df["image_path"].astype(str)

    df["dataset"] = dataset_name

    return df


internal_df = load_manifest(
    INTERNAL_CSV,
    "Internal_Test"
)

jsrt_df = load_manifest(
    JSRT_CSV,
    "JSRT"
)

print("=" * 70)
print("V4 INTERNAL VS JSRT COMPARISON")
print("=" * 70)

print("Internal images:", len(internal_df))
print("JSRT images:", len(jsrt_df))

all_images = pd.concat(
    [internal_df, jsrt_df],
    ignore_index=True
)


# ============================================================
# 7. PROCESS ALL IMAGES
# ============================================================

results = []
failures = []

for index, row in all_images.iterrows():

    dataset = row["dataset"]
    patient_id = str(row["patient_id"])

    print(
        f"\n[{index + 1}/{len(all_images)}] "
        f"{dataset} - {patient_id}"
    )

    try:

        image_path = resolve_image_path(
            row["image_path"]
        )

        image = load_image(image_path)

        metrics = run_v4(image)

        results.append({
            "dataset": dataset,
            "patient_id": patient_id,
            "image_path": row["image_path"],
            **metrics
        })

        print(
            f"Candidates: {metrics['hysteresis_candidates']} | "
            f"Dark: {metrics['dark_candidates']} | "
            f"Bright: {metrics['bright_candidates']} | "
            f"Pairs: {metrics['accepted_pairs']}"
        )

    except Exception as error:

        print("ERROR:", error)

        failures.append({
            "dataset": dataset,
            "patient_id": patient_id,
            "image_path": row["image_path"],
            "error": str(error)
        })


# ============================================================
# 8. SAVE PER-IMAGE RESULTS
# ============================================================

results_df = pd.DataFrame(results)
failures_df = pd.DataFrame(failures)

if results_df.empty:
    raise RuntimeError("No images processed successfully.")

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v4_per_image_comparison.csv"
    ),
    index=False
)

failures_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v4_processing_failures.csv"
    ),
    index=False
)


# ============================================================
# 9. DESCRIPTIVE SUMMARY
# ============================================================

metrics_to_summarize = [
    "hysteresis_candidates",
    "dark_candidates",
    "bright_candidates",
    "ambiguous_candidates",
    "geometric_pair_options",
    "accepted_pairs",
    "paired_connected_components",
    "paired_component_mean_area",
    "pair_density_per_10000_pixels",
    "hysteresis_density_per_10000_pixels",
    "dark_bright_candidate_ratio",
    "mean_pair_distance_px",
    "median_pair_distance_px",
    "mean_orientation_error_degrees",
    "median_orientation_error_degrees"
]

summary_records = []

for dataset, group in results_df.groupby("dataset"):

    for metric in metrics_to_summarize:

        values = pd.to_numeric(
            group[metric],
            errors="coerce"
        ).dropna()

        summary_records.append({
            "dataset": dataset,
            "metric": metric,
            "n": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "p25": values.quantile(0.25),
            "p75": values.quantile(0.75)
        })

summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v4_dataset_summary.csv"
    ),
    index=False
)


# ============================================================
# 10. STATISTICAL COMPARISON
# ============================================================

def cliffs_delta(a, b):

    a = np.asarray(a)
    b = np.asarray(b)

    greater = 0
    smaller = 0

    for value in a:
        greater += np.sum(value > b)
        smaller += np.sum(value < b)

    return (
        (greater - smaller) / (len(a) * len(b))
    )


def holm_adjust(p_values):

    p_values = np.asarray(p_values)
    n = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.zeros(n)
    running_max = 0.0

    for rank, index in enumerate(order):

        value = (n - rank) * p_values[index]

        running_max = max(running_max, value)

        adjusted[index] = min(running_max, 1.0)

    return adjusted


test_metrics = [
    "hysteresis_candidates",
    "dark_candidates",
    "bright_candidates",
    "ambiguous_candidates",
    "geometric_pair_options",
    "accepted_pairs",
    "paired_connected_components",
    "pair_density_per_10000_pixels",
    "hysteresis_density_per_10000_pixels",
    "dark_bright_candidate_ratio"
]

internal_results = results_df[
    results_df["dataset"] == "Internal_Test"
]

jsrt_results = results_df[
    results_df["dataset"] == "JSRT"
]

test_records = []

for metric in test_metrics:

    a = internal_results[metric].dropna().to_numpy()
    b = jsrt_results[metric].dropna().to_numpy()

    if len(a) == 0 or len(b) == 0:
        continue

    test = mannwhitneyu(
        a,
        b,
        alternative="two-sided"
    )

    test_records.append({
        "metric": metric,
        "internal_n": len(a),
        "jsrt_n": len(b),
        "internal_mean": np.mean(a),
        "jsrt_mean": np.mean(b),
        "mean_difference_jsrt_minus_internal": (
            np.mean(b) - np.mean(a)
        ),
        "internal_median": np.median(a),
        "jsrt_median": np.median(b),
        "mann_whitney_u": test.statistic,
        "p_value": test.pvalue,
        "cliffs_delta_jsrt_vs_internal": cliffs_delta(b, a)
    })


tests_df = pd.DataFrame(test_records)

if not tests_df.empty:

    tests_df["holm_adjusted_p"] = holm_adjust(
        tests_df["p_value"].to_numpy()
    )

    tests_df["significant_holm_0_05"] = (
        tests_df["holm_adjusted_p"] < 0.05
    )

tests_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "v4_statistical_comparison.csv"
    ),
    index=False
)


# ============================================================
# 11. BOOTSTRAP CI FOR PAIR DENSITY
# ============================================================

internal_density = internal_results[
    "pair_density_per_10000_pixels"
].dropna().to_numpy()

jsrt_density = jsrt_results[
    "pair_density_per_10000_pixels"
].dropna().to_numpy()

if len(internal_density) and len(jsrt_density):

    rng = np.random.default_rng(RANDOM_SEED)

    differences = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        a = rng.choice(
            internal_density,
            size=len(internal_density),
            replace=True
        )

        b = rng.choice(
            jsrt_density,
            size=len(jsrt_density),
            replace=True
        )

        differences.append(
            np.mean(b) - np.mean(a)
        )

    lower, upper = np.percentile(
        differences,
        [2.5, 97.5]
    )

    pd.DataFrame([{
        "metric": "pair_density_per_10000_pixels",
        "mean_difference_jsrt_minus_internal": (
            np.mean(jsrt_density) - np.mean(internal_density)
        ),
        "bootstrap_95ci_lower": lower,
        "bootstrap_95ci_upper": upper,
        "iterations": BOOTSTRAP_ITERATIONS
    }]).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "v4_pair_density_bootstrap.csv"
        ),
        index=False
    )


# ============================================================
# 12. COMPARISON PLOTS
# ============================================================

plot_metrics = [
    (
        "accepted_pairs",
        "Accepted one-to-one pairs per image",
        "Accepted pairs"
    ),
    (
        "hysteresis_candidates",
        "Hysteresis candidates per image",
        "Candidates"
    ),
    (
        "dark_candidates",
        "Dark profile candidates per image",
        "Dark candidates"
    ),
    (
        "bright_candidates",
        "Bright profile candidates per image",
        "Bright candidates"
    ),
    (
        "paired_connected_components",
        "Paired connected components per image",
        "Components"
    ),
    (
        "pair_density_per_10000_pixels",
        "Accepted pair density",
        "Pairs per 10,000 pixels"
    )
]

for metric, title, ylabel in plot_metrics:

    fig, ax = plt.subplots(figsize=(8, 5))

    values = [
        internal_results[metric].dropna().to_numpy(),
        jsrt_results[metric].dropna().to_numpy()
    ]

    ax.boxplot(
        values,
        labels=["Internal Test", "JSRT"],
        showfliers=True
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{metric}_comparison.png"
        ),
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("V4 CROSS-DATASET COMPARISON FINISHED")
print("=" * 70)

print("Successfully processed:", len(results_df))
print("Processing failures:", len(failures_df))

print("\nDataset counts:")

print(
    results_df.groupby("dataset")["patient_id"].count()
)

for dataset, group in results_df.groupby("dataset"):

    print(f"\n{dataset}")

    for metric in [
        "hysteresis_candidates",
        "dark_candidates",
        "bright_candidates",
        "accepted_pairs",
        "paired_connected_components",
        "pair_density_per_10000_pixels"
    ]:

        print(
            f"{metric}: "
            f"mean={group[metric].mean():.3f}, "
            f"median={group[metric].median():.3f}"
        )

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- v4_per_image_comparison.csv")
print("- v4_processing_failures.csv")
print("- v4_dataset_summary.csv")
print("- v4_statistical_comparison.csv")
print("- v4_pair_density_bootstrap.csv")
print("- Comparison PNG figures")

print("\nOriginal images, masks and model checkpoints were not modified.")
print("V4 cross-dataset comparison completed.")
