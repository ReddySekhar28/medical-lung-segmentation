from pathlib import Path
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label


# ============================================================
# V4 BOUNDARY-LOCALIZATION VISUALIZATION
# Uses the detector and pairing logic from analyze_jsrt_stroke_pairing_v4.py.
# Ground-truth masks are used ONLY after detection, for visualization.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INTERNAL_MANIFEST = ROOT / "data" / "splits" / "test_internal_split.csv"
JSRT_MANIFEST = ROOT / "data" / "splits" / "jsrt_external_pfs.csv"

LOCALIZATION_CSV = (
    ROOT / "results" / "jsrt_diagnostics" / "v4_boundary_localization"
    / "boundary_localization_per_image.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "jsrt_diagnostics"
    / "v4_boundary_visualization_v3"
)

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

EXPECTED_JPCLN001 = {
    "hysteresis_candidates": 2242,
    "dark_profile_candidates": 1300,
    "bright_profile_candidates": 817,
    "accepted_one_to_one_pairs": 345,
}


def resolve_path(value):
    path = Path(str(value).replace("\\", os.sep))
    if path.is_absolute():
        return path
    return ROOT / path


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.shape != (256, 256):
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if mask.shape != (256, 256):
        mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def make_boundary_band(mask):
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=3) > 0
    eroded = cv2.erode(binary, kernel, iterations=3) > 0
    return dilated & ~eroded


def bilinear_sample(array, x, y):
    """Same bilinear profile sampling used by the original V4 script."""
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


def angle_difference_degrees(a, b):
    difference = abs(np.degrees(a - b)) % 180.0
    return min(difference, 180.0 - difference)


def detect_v4(image):
    """
    Reproduces the supplied V4 detector:
    multi-scale Hessian, rounded-pixel NMS, percentile hysteresis,
    perpendicular intensity-profile polarity, and greedy one-to-one pairing.
    No mask information is passed to this function.
    """
    image = image.astype(np.float32)
    height, width = image.shape

    best_response = np.zeros_like(image, dtype=np.float32)
    best_eigenvalue = np.zeros_like(image, dtype=np.float32)
    best_angle = np.zeros_like(image, dtype=np.float32)

    for sigma in SIGMAS:
        # Retained to mirror the supplied V4 implementation.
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

        trace = hxx + hyy
        discriminant = np.sqrt(
            np.maximum((hxx - hyy) ** 2 + 4.0 * hxy ** 2, 0)
        )

        eig1 = 0.5 * (trace + discriminant)
        eig2 = 0.5 * (trace - discriminant)

        angle1 = 0.5 * np.arctan2(2.0 * hxy, hxx - hyy)

        choose_eig1 = np.abs(eig1) >= np.abs(eig2)
        dominant = np.where(choose_eig1, eig1, eig2)
        angle = angle1 + np.where(choose_eig1, 0.0, np.pi / 2.0)

        response = np.abs(dominant)
        update = response > best_response

        best_response[update] = response[update]
        best_eigenvalue[update] = dominant[update]
        best_angle[update] = angle[update]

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
    high_threshold = np.percentile(valid_responses, HIGH_PERCENTILE)
    low_threshold = np.percentile(valid_responses, LOW_PERCENTILE)

    high_mask = (
        (best_response >= high_threshold) & nms_mask & valid
    )
    low_mask = (
        (best_response >= low_threshold) & nms_mask & valid
    )

    labels, number_components = label(
        low_mask, structure=np.ones((3, 3))
    )

    candidate_mask = np.zeros_like(low_mask, dtype=bool)

    for component_id in range(1, number_components + 1):
        component = labels == component_id
        area = int(component.sum())
        contains_high_seed = bool(np.any(high_mask & component))

        if area >= MIN_COMPONENT_AREA and contains_high_seed:
            candidate_mask |= component

    candidate_y, candidate_x = np.where(candidate_mask)

    dark_candidates = []
    bright_candidates = []
    ambiguous_candidates = []
    profile_records = []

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
        side_values = np.concatenate([profile[:2], profile[-2:]])
        side_mean = float(side_values.mean())

        dark_prominence = side_mean - center_value
        bright_prominence = center_value - side_mean

        polarity = "ambiguous"
        prominence = max(dark_prominence, bright_prominence)

        if dark_prominence >= PROFILE_PROMINENCE:
            polarity = "dark"
            dark_candidates.append(
                (int(x), int(y), angle, dark_prominence)
            )
        elif bright_prominence >= PROFILE_PROMINENCE:
            polarity = "bright"
            bright_candidates.append(
                (int(x), int(y), angle, bright_prominence)
            )
        else:
            ambiguous_candidates.append(
                (int(x), int(y), angle, prominence)
            )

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

            projection = vx * nx + vy * ny
            if projection <= 0:
                continue

            angle_error = angle_difference_degrees(
                dark_angle, bright_angle
            )
            if angle_error > MAX_ANGLE_DIFFERENCE:
                continue

            perpendicular_error = abs(-vx * ny + vy * nx)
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

    return {
        "candidate_mask": candidate_mask,
        "hysteresis_count": int(len(candidate_x)),
        "dark": dark_candidates,
        "bright": bright_candidates,
        "ambiguous": ambiguous_candidates,
        "pairs": accepted_pairs,
        "high_threshold": float(high_threshold),
        "low_threshold": float(low_threshold),
        "profile_records": profile_records,
        "pair_options_count": len(pair_options),
    }


def points_array(records, x_key=None, y_key=None):
    if not records:
        return np.empty((0, 2), dtype=float)

    if x_key is not None:
        return np.array(
            [[r[x_key], r[y_key]] for r in records],
            dtype=float
        )

    return np.array([[r[0], r[1]] for r in records], dtype=float)


def select_cases(localization):
    required = {
        "source", "patient_id", "image_path", "mask_path",
        "pair_endpoints_boundary_enrichment"
    }
    missing = required - set(localization.columns)
    if missing:
        raise ValueError(
            f"Localization CSV is missing required columns: {sorted(missing)}"
        )

    selected = []

    for source in ["Montgomery", "Shenzhen", "JSRT"]:
        subset = localization[
            localization["source"].astype(str) == source
        ].copy()

        if subset.empty:
            raise ValueError(f"No rows found for source {source}")

        subset = subset.sort_values(
            "pair_endpoints_boundary_enrichment"
        ).reset_index(drop=True)

        for label_name, fraction in [
            ("low", 0.10), ("median", 0.50), ("high", 0.90)
        ]:
            index = int(round(fraction * (len(subset) - 1)))
            row = subset.iloc[index].copy()
            row["selection"] = label_name
            selected.append(row)

    return pd.DataFrame(selected)


def draw_case(row, detection, save_path):
    image = load_image(resolve_path(row["image_path"]))
    mask = load_mask(resolve_path(row["mask_path"]))
    boundary = make_boundary_band(mask)

    dark = points_array(detection["dark"])
    bright = points_array(detection["bright"])

    pair_dark = np.array(
        [[p["dark_x"], p["dark_y"]] for p in detection["pairs"]],
        dtype=float
    ).reshape(-1, 2)

    pair_bright = np.array(
        [[p["bright_x"], p["bright_y"]] for p in detection["pairs"]],
        dtype=float
    ).reshape(-1, 2)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()

    axes[0].imshow(image, cmap="gray")
    axes[0].contour(mask.astype(float), levels=[0.5],
                    colors="lime", linewidths=0.8)
    axes[0].set_title("Original X-ray + GT lung contour")

    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(boundary, cmap="autumn", alpha=0.55)
    axes[1].contour(mask.astype(float), levels=[0.5],
                    colors="lime", linewidths=0.6)
    axes[1].set_title("3-iteration GT boundary band")

    axes[2].imshow(image, cmap="gray")
    if len(dark):
        axes[2].scatter(dark[:, 0], dark[:, 1], s=5, c="red")
    axes[2].set_title(f'Dark profile candidates ({len(dark)})')

    axes[3].imshow(image, cmap="gray")
    if len(bright):
        axes[3].scatter(bright[:, 0], bright[:, 1], s=5, c="cyan")
    axes[3].set_title(f'Bright profile candidates ({len(bright)})')

    axes[4].imshow(image, cmap="gray")
    if len(pair_dark):
        axes[4].scatter(pair_dark[:, 0], pair_dark[:, 1],
                        s=9, c="yellow", label="Dark endpoints")
        axes[4].scatter(pair_bright[:, 0], pair_bright[:, 1],
                        s=9, c="magenta", label="Bright endpoints")
        for p1, p2 in zip(pair_dark, pair_bright):
            axes[4].plot([p1[0], p2[0]], [p1[1], p2[1]],
                         color="lime", linewidth=0.65)
        axes[4].legend(loc="lower right", fontsize=7)
    axes[4].set_title(f'Accepted one-to-one pairs ({len(pair_dark)})')

    axes[5].imshow(image, cmap="gray")
    if len(dark):
        axes[5].scatter(dark[:, 0], dark[:, 1], s=4, c="red",
                        label="Dark")
    if len(bright):
        axes[5].scatter(bright[:, 0], bright[:, 1], s=4, c="cyan",
                        label="Bright")
    if len(pair_dark):
        for p1, p2 in zip(pair_dark, pair_bright):
            axes[5].plot([p1[0], p2[0]], [p1[1], p2[1]],
                         color="yellow", linewidth=0.65)
    axes[5].contour(mask.astype(float), levels=[0.5],
                    colors="lime", linewidths=0.8)
    axes[5].set_title("All candidates + GT contour")

    for ax in axes:
        ax.set_xlim(0, image.shape[1] - 1)
        ax.set_ylim(image.shape[0] - 1, 0)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        f'{row["source"]} | {row["patient_id"]} | '
        f'{row["selection"]} pair-endpoint enrichment',
        fontsize=13
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    individual_dir = OUTPUT_DIR / "individual_cases"
    individual_dir.mkdir(parents=True, exist_ok=True)

    if not LOCALIZATION_CSV.exists():
        raise FileNotFoundError(
            f"Localization results not found: {LOCALIZATION_CSV}"
        )

    # --------------------------------------------------------
    # Load manifests and localization results
    # --------------------------------------------------------
    internal_manifest = pd.read_csv(INTERNAL_MANIFEST)
    jsrt_manifest = pd.read_csv(JSRT_MANIFEST)
    localization = pd.read_csv(LOCALIZATION_CSV)

    required_manifest = {
        "source", "patient_id", "image_path", "mask_path"
    }
    for name, frame in [
        ("Internal manifest", internal_manifest),
        ("JSRT manifest", jsrt_manifest),
    ]:
        missing = required_manifest - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} missing columns: {sorted(missing)}"
            )

    required_localization = {
        "source", "patient_id",
        "pair_endpoints_boundary_enrichment"
    }
    missing = required_localization - set(localization.columns)
    if missing:
        raise ValueError(
            f"Localization CSV missing columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Combine manifests
    # --------------------------------------------------------
    manifest = pd.concat(
        [internal_manifest, jsrt_manifest],
        ignore_index=True
    )

    # Normalize matching fields
    for frame in [manifest, localization]:
        frame["source"] = frame["source"].astype(str).str.strip()
        frame["patient_id"] = (
            frame["patient_id"].astype(str).str.strip()
        )

    # --------------------------------------------------------
    # Occurrence-based matching
    # Important: MC_GROUP_0113 has two distinct images.
    # Do NOT match using patient_id alone.
    # --------------------------------------------------------
    manifest["_occurrence"] = (
        manifest.groupby(
            ["source", "patient_id"], sort=False
        ).cumcount()
    )

    localization["_occurrence"] = (
        localization.groupby(
            ["source", "patient_id"], sort=False
        ).cumcount()
    )

    manifest_lookup = manifest[
        [
            "source",
            "patient_id",
            "_occurrence",
            "image_path",
            "mask_path",
        ]
    ].copy()

    if manifest_lookup.duplicated(
        ["source", "patient_id", "_occurrence"]
    ).any():
        raise ValueError("Duplicate manifest matching keys found.")

    if localization.duplicated(
        ["source", "patient_id", "_occurrence"]
    ).any():
        raise ValueError("Duplicate localization matching keys found.")

    localization_with_paths = localization.merge(
        manifest_lookup,
        on=["source", "patient_id", "_occurrence"],
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = localization_with_paths[
        localization_with_paths["_merge"] != "both"
    ]

    if not unmatched.empty:
        raise ValueError(
            "Some localization rows could not be matched to manifests:\n"
            + unmatched[
                ["source", "patient_id", "_occurrence"]
            ].to_string(index=False)
        )

    localization_with_paths = localization_with_paths.drop(
        columns=["_merge"]
    )

    print("MANIFEST MATCHING CHECK")
    print(f"Manifest rows: {len(manifest)}")
    print(f"Localization rows: {len(localization)}")
    print(
        "Successfully matched rows:",
        len(localization_with_paths)
    )

    # Explicitly verify the duplicate Montgomery group.
    duplicate_check = localization_with_paths[
        (localization_with_paths["source"] == "Montgomery")
        & (
            localization_with_paths["patient_id"]
            == "MC_GROUP_0113"
        )
    ]

    print("\nMC_GROUP_0113 MATCHING CHECK")
    print(
        duplicate_check[
            [
                "patient_id",
                "_occurrence",
                "image_path",
                "mask_path",
            ]
        ].to_string(index=False)
    )

    if len(duplicate_check) != 2:
        raise ValueError(
            "Expected exactly two MC_GROUP_0113 images; "
            f"found {len(duplicate_check)}"
        )

    # --------------------------------------------------------
    # Select low, median and high cases
    # --------------------------------------------------------
    selected = select_cases(localization_with_paths)

    # --------------------------------------------------------
    # Add JPCLN001 as the original V4 reference case
    # --------------------------------------------------------
    reference = manifest[
        manifest["patient_id"] == "JPCLN001"
    ].copy()

    if len(reference) != 1:
        raise ValueError(
            f"Expected one JPCLN001 manifest row; found {len(reference)}"
        )

    reference_row = reference.iloc[0].copy()
    reference_row["selection"] = "V4_reference"

    # Avoid adding the exact same image twice, without removing
    # other images that share a patient_id.
    already_selected = (
        (selected["source"].astype(str) == str(reference_row["source"]))
        & (
            selected["image_path"].astype(str)
            == str(reference_row["image_path"])
        )
    ).any()

    if not already_selected:
        selected = pd.concat(
            [selected, pd.DataFrame([reference_row])],
            ignore_index=True
        )

    selected = selected.reset_index(drop=True)

    selected.to_csv(
        OUTPUT_DIR / "selected_visualization_cases.csv",
        index=False
    )

    # --------------------------------------------------------
    # Reproduce detector and create visualizations
    # --------------------------------------------------------
    count_rows = []

    print(f"\nSelected cases: {len(selected)}")
    print("Detector settings copied from the supplied V4 script.")
    print("Ground-truth masks are not used during candidate detection.")

    for number, (_, row) in enumerate(
        selected.iterrows(), start=1
    ):
        patient_id = str(row["patient_id"])
        source = str(row["source"])

        image = load_image(resolve_path(row["image_path"]))
        detection = detect_v4(image)

        counts = {
            "patient_id": patient_id,
            "source": source,
            "occurrence": int(row["_occurrence"]),
            "selection": row["selection"],
            "hysteresis_candidates": detection["hysteresis_count"],
            "dark_profile_candidates": len(detection["dark"]),
            "bright_profile_candidates": len(detection["bright"]),
            "ambiguous_candidates": len(detection["ambiguous"]),
            "geometric_pair_options": detection["pair_options_count"],
            "accepted_one_to_one_pairs": len(detection["pairs"]),
            "high_threshold": detection["high_threshold"],
            "low_threshold": detection["low_threshold"],
        }
        count_rows.append(counts)

        print(
            f"[{number}/{len(selected)}] {source} {patient_id} "
            f"(occurrence {counts['occurrence']}): "
            f"hysteresis={counts['hysteresis_candidates']}, "
            f"dark={counts['dark_profile_candidates']}, "
            f"bright={counts['bright_profile_candidates']}, "
            f"pairs={counts['accepted_one_to_one_pairs']}"
        )

        if patient_id == "JPCLN001":
            print("\nJPCLN001 V4 REFERENCE CHECK")
            all_match = True

            for key, expected in EXPECTED_JPCLN001.items():
                actual = counts[key]
                match = actual == expected
                all_match = all_match and match

                print(
                    f"{key}: reproduced={actual}, "
                    f"original={expected}, "
                    f"{'MATCH' if match else 'MISMATCH'}"
                )

            print(
                "REFERENCE RESULT:",
                "ALL COUNTS MATCH" if all_match
                else "COUNTS DO NOT FULLY MATCH - INVESTIGATE"
            )

        safe_name = (
            f'{source}_{patient_id}_'
            f'occ{counts["occurrence"]}_'
            f'{row["selection"]}.png'
        )

        draw_case(
            row,
            detection,
            individual_dir / safe_name
        )

    counts_df = pd.DataFrame(count_rows)

    counts_df.to_csv(
        OUTPUT_DIR / "visualization_detection_counts.csv",
        index=False
    )

    print("\nVISUALIZATION COMPLETE")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Individual figures: {individual_dir}")
    print(
        "Selected cases:",
        OUTPUT_DIR / "selected_visualization_cases.csv"
    )
    print(
        "Detection counts:",
        OUTPUT_DIR / "visualization_detection_counts.csv"
    )


if __name__ == "__main__":
    main()
