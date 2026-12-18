from pathlib import Path
import numpy as np
import pandas as pd
import cv2

from scipy.ndimage import gaussian_filter, label

ROOT = Path(".")
INTERNAL_MANIFEST = ROOT / "data/splits/test_internal_split.csv"
JSRT_MANIFEST = ROOT / "data/splits/jsrt_external_pfs.csv"

OUT = ROOT / "results/jsrt_diagnostics/v4_boundary_localization"
OUT.mkdir(parents=True, exist_ok=True)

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

BOUNDARY_ITERATIONS = 3
BOOTSTRAP_ITERATIONS = 5000
SEED = 42

rng = np.random.default_rng(SEED)


def angle_difference_degrees(a, b):
    difference = abs(np.degrees(a - b)) % 180.0
    return min(difference, 180.0 - difference)


def bilinear_sample(array, x, y):
    height, width = array.shape
    x0 = max(0, min(int(np.floor(x)), width - 1))
    y0 = max(0, min(int(np.floor(y)), height - 1))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)

    dx = x - x0
    dy = y - y0

    return (
        array[y0, x0] * (1-dx) * (1-dy)
        + array[y0, x1] * dx * (1-dy)
        + array[y1, x0] * (1-dx) * dy
        + array[y1, x1] * dx * dy
    )


def detect_v4(image):
    image = image.astype(np.float32)
    height, width = image.shape

    best_response = np.zeros_like(image)
    best_eigenvalue = np.zeros_like(image)
    best_angle = np.zeros_like(image)

    for sigma in SIGMAS:
        hxx = gaussian_filter(
            image, sigma=sigma, order=(0, 2)
        ) * sigma**2

        hyy = gaussian_filter(
            image, sigma=sigma, order=(2, 0)
        ) * sigma**2

        hxy = gaussian_filter(
            image, sigma=sigma, order=(1, 1)
        ) * sigma**2

        trace = hxx + hyy
        discriminant = np.sqrt(
            np.maximum((hxx-hyy)**2 + 4*hxy**2, 0)
        )

        eig1 = 0.5 * (trace + discriminant)
        eig2 = 0.5 * (trace - discriminant)

        angle1 = 0.5 * np.arctan2(2*hxy, hxx-hyy)
        choose = np.abs(eig1) >= np.abs(eig2)

        dominant = np.where(choose, eig1, eig2)
        angle = angle1 + np.where(choose, 0, np.pi/2)
        response = np.abs(dominant)

        update = response > best_response
        best_response[update] = response[update]
        best_eigenvalue[update] = dominant[update]
        best_angle[update] = angle[update]

    yy, xx = np.mgrid[0:height, 0:width]

    nx = np.cos(best_angle)
    ny = np.sin(best_angle)

    px = np.clip(np.rint(xx+nx).astype(int), 0, width-1)
    py = np.clip(np.rint(yy+ny).astype(int), 0, height-1)
    mx = np.clip(np.rint(xx-nx).astype(int), 0, width-1)
    my = np.clip(np.rint(yy-ny).astype(int), 0, height-1)

    nms = (
        (best_response >= best_response[py, px])
        & (best_response >= best_response[my, mx])
    )

    valid = np.zeros_like(nms)
    valid[BORDER:height-BORDER, BORDER:width-BORDER] = True

    valid_responses = best_response[valid]
    high = np.percentile(valid_responses, HIGH_PERCENTILE)
    low = np.percentile(valid_responses, LOW_PERCENTILE)

    high_mask = (best_response >= high) & nms & valid
    low_mask = (best_response >= low) & nms & valid

    labels, count = label(
        low_mask, structure=np.ones((3, 3))
    )

    candidate_mask = np.zeros_like(low_mask)

    for component_id in range(1, count+1):
        component = labels == component_id
        if (
            component.sum() >= MIN_COMPONENT_AREA
            and np.any(high_mask & component)
        ):
            candidate_mask |= component

    cy, cx = np.where(candidate_mask)

    dark = []
    bright = []
    ambiguous = []

    for x, y in zip(cx, cy):
        angle = float(best_angle[y, x])
        nx = np.cos(angle)
        ny = np.sin(angle)

        offsets = np.arange(-PROFILE_RADIUS, PROFILE_RADIUS+1)

        profile = np.array([
            bilinear_sample(
                image, x+offset*nx, y+offset*ny
            )
            for offset in offsets
        ])

        center = float(profile[PROFILE_RADIUS])
        side_mean = float(
            np.concatenate([profile[:2], profile[-2:]]).mean()
        )

        dark_prominence = side_mean-center
        bright_prominence = center-side_mean

        item = (int(x), int(y), angle)

        if dark_prominence >= PROFILE_PROMINENCE:
            dark.append(item)
        elif bright_prominence >= PROFILE_PROMINENCE:
            bright.append(item)
        else:
            ambiguous.append(item)

    options = []

    for di, (dx, dy, da) in enumerate(dark):
        nx, ny = np.cos(da), np.sin(da)

        for bi, (bx, by, ba) in enumerate(bright):
            vx, vy = bx-dx, by-dy
            distance = float(np.hypot(vx, vy))

            if not PAIR_MIN_DISTANCE <= distance <= PAIR_MAX_DISTANCE:
                continue

            if vx*nx + vy*ny <= 0:
                continue

            angle_error = angle_difference_degrees(da, ba)
            if angle_error > MAX_ANGLE_DIFFERENCE:
                continue

            perpendicular_error = abs(-vx*ny + vy*nx)
            if perpendicular_error > 1.5:
                continue

            cost = (
                distance
                + 0.05*angle_error
                + 0.5*perpendicular_error
            )

            options.append((cost, di, bi))

    options.sort()

    used_dark = set()
    used_bright = set()
    pairs = []

    for cost, di, bi in options:
        if di in used_dark or bi in used_bright:
            continue

        used_dark.add(di)
        used_bright.add(bi)
        pairs.append((dark[di], bright[bi]))

    return dark, bright, ambiguous, pairs, len(candidate_mask.nonzero()[0])


def point_zone(mask, x, y):
    if mask[y, x] == 0:
        return "outside"
    return "lung_interior"


def classify_points(points, boundary, lung):
    counts = {
        "boundary": 0,
        "lung_interior": 0,
        "outside": 0,
    }

    for x, y in points:
        if boundary[y, x]:
            counts["boundary"] += 1
        elif lung[y, x]:
            counts["lung_interior"] += 1
        else:
            counts["outside"] += 1

    return counts


def analyze_case(row):
    image_path = ROOT / str(row.image_path)
    mask_path = ROOT / str(row.mask_path)

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not readable: {image_path}")
    if mask is None:
        raise FileNotFoundError(f"Mask not readable: {mask_path}")

    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask shape mismatch: {row.patient_id} "
            f"{image.shape} vs {mask.shape}"
        )

    lung = mask > 127

    if not np.any(lung):
        raise ValueError(f"Empty lung mask: {row.patient_id}")

    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = lung.astype(np.uint8)

    dilated = cv2.dilate(
        mask_u8, kernel, iterations=BOUNDARY_ITERATIONS
    ) > 0

    eroded = cv2.erode(
        mask_u8, kernel, iterations=BOUNDARY_ITERATIONS
    ) > 0

    boundary = dilated & ~eroded

    dark, bright, ambiguous, pairs, candidate_count = detect_v4(image)

    dark_points = [(x, y) for x, y, _ in dark]
    bright_points = [(x, y) for x, y, _ in bright]
    pair_endpoints = [
        point
        for dark_point, bright_point in pairs
        for point in (
            (dark_point[0], dark_point[1]),
            (bright_point[0], bright_point[1]),
        )
    ]

    dark_zones = classify_points(dark_points, boundary, lung)
    bright_zones = classify_points(bright_points, boundary, lung)
    pair_zones = classify_points(pair_endpoints, boundary, lung)

    total_pixels = lung.size
    boundary_fraction = boundary.sum()/total_pixels

    record = {
        "patient_id": row.patient_id,
        "source": row.source,
        "hysteresis_candidates": candidate_count,
        "dark_candidates": len(dark),
        "bright_candidates": len(bright),
        "ambiguous_candidates": len(ambiguous),
        "accepted_pairs": len(pairs),
        "boundary_pixel_fraction": boundary_fraction,
        "boundary_pixels": int(boundary.sum()),
        "lung_pixels": int(lung.sum()),
        "image_pixels": int(total_pixels),
    }

    for prefix, zones, total in [
        ("dark", dark_zones, len(dark_points)),
        ("bright", bright_zones, len(bright_points)),
        ("pair_endpoints", pair_zones, len(pair_endpoints)),
    ]:
        record[f"{prefix}_boundary_count"] = zones["boundary"]
        record[f"{prefix}_interior_count"] = zones["lung_interior"]
        record[f"{prefix}_outside_count"] = zones["outside"]

        record[f"{prefix}_boundary_fraction"] = (
            zones["boundary"]/total if total else np.nan
        )

        record[f"{prefix}_boundary_enrichment"] = (
            (zones["boundary"]/total)/boundary_fraction
            if total and boundary_fraction > 0 else np.nan
        )

    return record


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0

    for rank, index in enumerate(order):
        running = max(running, (len(p_values)-rank)*p_values[index])
        adjusted[index] = min(running, 1.0)

    return adjusted


def main():
    internal = pd.read_csv(INTERNAL_MANIFEST)
    jsrt = pd.read_csv(JSRT_MANIFEST)

    manifest = pd.concat([internal, jsrt], ignore_index=True)

    expected = {"Montgomery": 22, "Shenzhen": 85, "JSRT": 247}
    counts = manifest["source"].value_counts().to_dict()

    print("DATASET COUNTS:", counts)

    if counts != expected:
        raise ValueError(f"Unexpected dataset counts: {counts}")

    records = []
    failures = []

    for index, row in manifest.iterrows():
        try:
            records.append(analyze_case(row))
        except Exception as exc:
            failures.append({
                "patient_id": row.patient_id,
                "source": row.source,
                "error": str(exc),
            })

        if (index+1) % 25 == 0:
            print(f"Processed {index+1}/{len(manifest)}")

    per_image = pd.DataFrame(records)
    per_image.to_csv(OUT/"boundary_localization_per_image.csv", index=False)
    pd.DataFrame(failures).to_csv(
        OUT/"processing_failures.csv", index=False
    )

    print("\nSUCCESS:", len(records))
    print("FAILURES:", len(failures))

    if failures:
        print(pd.DataFrame(failures).to_string(index=False))
        raise RuntimeError("Some images failed. Inspect failures before analysis.")

    groups = ["Montgomery", "Shenzhen", "JSRT"]

    metrics = [
        "dark_boundary_fraction",
        "dark_boundary_enrichment",
        "bright_boundary_fraction",
        "bright_boundary_enrichment",
        "pair_endpoints_boundary_fraction",
        "pair_endpoints_boundary_enrichment",
    ]

    summary = (
        per_image.groupby("source")[metrics]
        .agg(["count", "mean", "std", "median"])
    )
    summary.to_csv(OUT/"boundary_localization_summary.csv")

    from scipy.stats import kruskal, mannwhitneyu

    omnibus_rows = []

    for metric in metrics:
        arrays = [
            per_image.loc[
                per_image.source == group, metric
            ].dropna().to_numpy()
            for group in groups
        ]

        statistic, p = kruskal(*arrays)
        omnibus_rows.append({
            "metric": metric,
            "kruskal_statistic": statistic,
            "p_value": p,
        })

    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["holm_adjusted_p"] = holm_adjust(omnibus.p_value)
    omnibus.to_csv(OUT/"boundary_localization_kruskal.csv", index=False)

    pairwise_rows = []

    comparisons = [
        ("Montgomery", "JSRT"),
        ("Shenzhen", "JSRT"),
        ("Montgomery", "Shenzhen"),
    ]

    for metric in metrics:
        for a_name, b_name in comparisons:
            a = per_image.loc[
                per_image.source == a_name, metric
            ].dropna().to_numpy()

            b = per_image.loc[
                per_image.source == b_name, metric
            ].dropna().to_numpy()

            if len(a) < 2 or len(b) < 2:
                continue

            u, p = mannwhitneyu(a, b, alternative="two-sided")

            # Cliff's delta, positive means A tends to be larger.
            delta = (
                np.sum(a[:, None] > b[None, :])
                - np.sum(a[:, None] < b[None, :])
            ) / (len(a)*len(b))

            pairwise_rows.append({
                "metric": metric,
                "group_a": a_name,
                "group_b": b_name,
                "n_a": len(a),
                "n_b": len(b),
                "mean_a": np.mean(a),
                "mean_b": np.mean(b),
                "mean_difference_b_minus_a": np.mean(b)-np.mean(a),
                "mann_whitney_u": u,
                "p_value": p,
                "cliffs_delta_a_vs_b": delta,
            })

    pairwise = pd.DataFrame(pairwise_rows)
    pairwise["holm_adjusted_p"] = holm_adjust(pairwise.p_value)
    pairwise["significant_holm_0_05"] = (
        pairwise.holm_adjusted_p < 0.05
    )
    pairwise.to_csv(
        OUT/"boundary_localization_pairwise.csv", index=False
    )

    print("\nBOUNDARY LOCALIZATION SUMMARY")
    print(summary.to_string())

    print("\nKRUSKAL-WALLIS")
    print(omnibus.to_string(index=False))

    print("\nPAIRWISE TESTS")
    print(pairwise.to_string(index=False))

    print("\nSaved outputs:", OUT)


if __name__ == "__main__":
    main()
