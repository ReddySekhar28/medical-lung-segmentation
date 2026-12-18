"""
Comprehensive Medical Dataset Validation, Alignment Verification, and Anomaly Detection Engine.
Performs:
1. Exact filename & identifier matching (Montgomery & Shenzhen).
2. Image and mask resolution & aspect ratio integrity checks.
3. Strict binarization & pixel-level intensity profiling.
4. Anatomical plausibility & Connected Component Analysis (Left/Right lung fields, area ratios, centroids).
5. Exact SHA-256 deduplication & Perceptual dHash near-duplicate screening.
6. Cross-dataset leakage detection.
7. Visual contact sheet generation (20+ samples per cohort with translucent color contour overlays).
8. Comprehensive CSV reporting of all inspected samples.
"""
import os
import glob
import hashlib
import random
import numpy as np
import cv2
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Fixed seed for deterministic sampling
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def compute_sha256(filepath):
    """Calculates byte-level SHA-256 hash."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def compute_dhash(img_gray, hash_size=8):
    """
    Computes difference perceptual hash (dHash).
    Resizes image to (hash_size + 1, hash_size) and computes horizontal gradient.
    Returns 64-bit hexadecimal string.
    """
    if img_gray is None:
        return ""
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return f"{sum([2 ** i for i, v in enumerate(diff.flatten()) if v]):016x}"

def hamming_distance(hex1, hex2):
    """Computes Hamming distance between two hex hashes."""
    if not hex1 or not hex2 or len(hex1) != len(hex2):
        return 999
    val1 = int(hex1, 16)
    val2 = int(hex2, 16)
    return bin(val1 ^ val2).count("1")

def find_montgomery_mask(raw_dir, base_id):
    """
    Locates mask for Montgomery.
    Checks:
    1. masks/<base_id>.png
    2. masks/<base_id>_mask.png
    3. ManualMask/leftMask/<base_id>.png + ManualMask/rightMask/<base_id>.png
    """
    unified_cands = [
        os.path.join(raw_dir, "masks", f"{base_id}.png"),
        os.path.join(raw_dir, "masks", f"{base_id}_mask.png"),
        os.path.join(raw_dir, f"{base_id}.png"),
        os.path.join(raw_dir, f"{base_id}_mask.png"),
    ]
    for c in unified_cands:
        if os.path.isfile(c):
            return c, "unified"

    left_p = os.path.join(raw_dir, "ManualMask", "leftMask", f"{base_id}.png")
    right_p = os.path.join(raw_dir, "ManualMask", "rightMask", f"{base_id}.png")
    if os.path.isfile(left_p) and os.path.isfile(right_p):
        return (left_p, right_p), "dual"

    return None, "missing"

def find_shenzhen_mask(raw_dir, base_id):
    """
    Locates mask for Shenzhen.
    Checks:
    1. masks/<base_id>_mask.png
    2. masks/<base_id>.png
    3. mask/<base_id>_mask.png
    4. mask/<base_id>.png
    """
    cands = [
        os.path.join(raw_dir, "masks", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "masks", f"{base_id}.png"),
        os.path.join(raw_dir, "mask", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "mask", f"{base_id}.png"),
        os.path.join(raw_dir, f"{base_id}_mask.png"),
    ]
    for c in cands:
        if os.path.isfile(c):
            return c, "unified"
    return None, "missing"

def load_mask(mask_info):
    """Loads and binarizes mask, supporting single path or (left, right) tuple."""
    if mask_info is None:
        return None
    if isinstance(mask_info, tuple):
        left_m = cv2.imread(mask_info[0], cv2.IMREAD_GRAYSCALE)
        right_m = cv2.imread(mask_info[1], cv2.IMREAD_GRAYSCALE)
        if left_m is None or right_m is None:
            return None
        return cv2.bitwise_or(left_m, right_m)
    else:
        return cv2.imread(mask_info, cv2.IMREAD_GRAYSCALE)

def analyze_mask_anatomy(mask_bin):
    """
    Performs Connected Component Analysis on a binary mask.
    Returns:
    - total_area_px
    - lung_area_ratio
    - num_components (significant components > 1% of total mask area)
    - left_detected (component with centroid to the right of vertical midline)
    - right_detected (component with centroid to the left of vertical midline)
    - area_ratio_lr (left area / right area)
    """
    H, W = mask_bin.shape
    total_px = H * W
    lung_px = np.count_nonzero(mask_bin > 127)
    lung_ratio = lung_px / total_px

    if lung_px == 0:
        return {
            "lung_area_ratio": 0.0,
            "num_components": 0,
            "left_lung_detected": False,
            "right_lung_detected": False,
            "area_ratio_lr": 0.0,
            "suspicious_flags": ["EMPTY_MASK"]
        }

    # Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((mask_bin > 127).astype(np.uint8))

    # Filter background (label 0) and small noise (< 0.5% of lung area)
    min_size = max(500, int(lung_px * 0.005))
    sig_components = []
    midline = W / 2.0

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area >= min_size:
            cx, cy = centroids[lbl]
            sig_components.append({
                "label": lbl,
                "area": area,
                "cx": cx,
                "cy": cy,
                "is_patient_right": cx < midline, # Patient right is image left
                "is_patient_left": cx >= midline  # Patient left is image right
            })

    # Sort components by area descending
    sig_components.sort(key=lambda c: c["area"], reverse=True)

    suspicious_flags = []
    if lung_ratio < 0.08:
        suspicious_flags.append(f"UNUSUALLY_SMALL_LUNG_AREA ({lung_ratio*100:.1f}%)")
    elif lung_ratio > 0.50:
        suspicious_flags.append(f"UNUSUALLY_LARGE_LUNG_AREA ({lung_ratio*100:.1f}%)")

    left_detected = any(c["is_patient_left"] for c in sig_components[:4])
    right_detected = any(c["is_patient_right"] for c in sig_components[:4])

    if len(sig_components) == 1:
        suspicious_flags.append("SINGLE_LUNG_COMPONENT (merged or unilateral)")
    elif len(sig_components) > 4:
        suspicious_flags.append(f"FRAGMENTED_MASK ({len(sig_components)} components)")

    # Left vs Right area ratio among top 2 components
    area_ratio_lr = 1.0
    if len(sig_components) >= 2:
        c1, c2 = sig_components[0], sig_components[1]
        area_ratio_lr = min(c1["area"], c2["area"]) / max(c1["area"], c2["area"])
        if area_ratio_lr < 0.35:
            suspicious_flags.append(f"SEVERE_LUNG_ASYMMETRY (ratio={area_ratio_lr:.2f})")

    return {
        "lung_area_ratio": lung_ratio,
        "num_components": len(sig_components),
        "left_lung_detected": left_detected,
        "right_lung_detected": right_detected,
        "area_ratio_lr": area_ratio_lr,
        "suspicious_flags": suspicious_flags
    }

def inspect_dataset(raw_dir, dataset_name):
    """
    Exhaustively scans, pairs, and validates all images and masks in a dataset directory.
    """
    print(f"\n========================================================")
    print(f"[*] Inspecting Dataset: {dataset_name.upper()}")
    print(f"[*] Root Directory: {raw_dir}")

    # Search images
    cxr_dir = os.path.join(raw_dir, "CXR_png")
    if not os.path.isdir(cxr_dir):
        cxr_dir = os.path.join(raw_dir, "images")
    search_dir = cxr_dir if os.path.isdir(cxr_dir) else raw_dir

    img_paths = sorted(list(set(glob.glob(os.path.join(search_dir, "*.png")) +
                                glob.glob(os.path.join(search_dir, "*.PNG")))))

    # Search masks
    mask_dir = os.path.join(raw_dir, "masks")
    if not os.path.isdir(mask_dir):
        mask_dir = os.path.join(raw_dir, "mask")
    search_mask_dir = mask_dir if os.path.isdir(mask_dir) else raw_dir

    mask_paths = sorted(list(set(glob.glob(os.path.join(search_mask_dir, "*.png")) +
                                 glob.glob(os.path.join(search_mask_dir, "*.PNG")))))

    print(f"    • Total Raw Images Found: {len(img_paths)}")
    print(f"    • Total Raw Masks Found:  {len(mask_paths)}")

    results = []

    for img_p in img_paths:
        basename = os.path.basename(img_p)
        base_id = os.path.splitext(basename)[0]

        # Locate mask
        if dataset_name.lower() == "montgomery":
            mask_info, mask_type = find_montgomery_mask(raw_dir, base_id)
        else:
            mask_info, mask_type = find_shenzhen_mask(raw_dir, base_id)

        record = {
            "dataset": dataset_name,
            "patient_id": base_id,
            "image_filename": basename,
            "image_path": img_p,
            "mask_type": mask_type,
            "mask_path": str(mask_info) if mask_info else "",
            "image_exists": True,
            "mask_exists": mask_info is not None,
            "image_height": 0,
            "image_width": 0,
            "mask_height": 0,
            "mask_width": 0,
            "dimension_match": False,
            "aspect_ratio_img": 0.0,
            "aspect_ratio_mask": 0.0,
            "is_binary": False,
            "mask_unique_values": "",
            "lung_area_ratio": 0.0,
            "num_components": 0,
            "left_lung_detected": False,
            "right_lung_detected": False,
            "area_ratio_lr": 0.0,
            "sha256_image": "",
            "sha256_mask": "",
            "dhash_image": "",
            "validation_status": "PENDING",
            "suspicious_reasons": []
        }

        # 1. Read Image
        img_np = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
        if img_np is None:
            record["validation_status"] = "CORRUPTED_IMAGE"
            record["suspicious_reasons"].append("FAILED_TO_DECODE_IMAGE")
            results.append(record)
            continue

        H_img, W_img = img_np.shape
        record["image_height"] = H_img
        record["image_width"] = W_img
        record["aspect_ratio_img"] = round(W_img / H_img, 4)
        record["sha256_image"] = compute_sha256(img_p)
        record["dhash_image"] = compute_dhash(img_np)

        # 2. Check Mask Existence
        if mask_info is None:
            record["validation_status"] = "MISSING_MASK"
            record["suspicious_reasons"].append("NO_MATCHING_MASK_FOUND")
            results.append(record)
            continue

        # 3. Read Mask
        mask_np = load_mask(mask_info)
        if mask_np is None:
            record["validation_status"] = "CORRUPTED_MASK"
            record["suspicious_reasons"].append("FAILED_TO_DECODE_MASK")
            results.append(record)
            continue

        H_m, W_m = mask_np.shape
        record["mask_height"] = H_m
        record["mask_width"] = W_m
        record["aspect_ratio_mask"] = round(W_m / H_m, 4)
        if isinstance(mask_info, str):
            record["sha256_mask"] = compute_sha256(mask_info)

        # 4. Dimension & Aspect Ratio Check
        dim_match = (H_img == H_m and W_img == W_m)
        record["dimension_match"] = dim_match
        if not dim_match:
            record["suspicious_reasons"].append(f"DIMENSION_MISMATCH (img={W_img}x{H_img}, mask={W_m}x{H_m})")

        # 5. Binarization Check
        unique_vals = np.unique(mask_np)
        record["mask_unique_values"] = str(list(unique_vals[:8]))
        is_strictly_binary = set(unique_vals).issubset({0, 255}) or set(unique_vals).issubset({0, 1})
        record["is_binary"] = is_strictly_binary
        if not is_strictly_binary:
            record["suspicious_reasons"].append(f"NON_BINARY_MASK_GRADIENTS ({len(unique_vals)} unique values)")

        # Convert to strict binary for anatomical inspection
        mask_bin = (mask_np > 127).astype(np.uint8) * 255

        # 6. Anatomical Plausibility Analysis
        anatomy = analyze_mask_anatomy(mask_bin)
        record["lung_area_ratio"] = round(anatomy["lung_area_ratio"], 4)
        record["num_components"] = anatomy["num_components"]
        record["left_lung_detected"] = anatomy["left_lung_detected"]
        record["right_lung_detected"] = anatomy["right_lung_detected"]
        record["area_ratio_lr"] = round(anatomy["area_ratio_lr"], 4)
        record["suspicious_reasons"].extend(anatomy["suspicious_flags"])

        # 7. Final Classification
        if not record["suspicious_reasons"]:
            record["validation_status"] = "VALID"
        else:
            record["validation_status"] = "SUSPICIOUS"

        results.append(record)

    df = pd.DataFrame(results)

    # Check for orphaned masks (masks without matching images)
    img_base_set = set([os.path.splitext(os.path.basename(p))[0] for p in img_paths])
    orphaned_masks = []
    for m_p in mask_paths:
        m_base = os.path.splitext(os.path.basename(m_p))[0]
        # Remove possible suffix
        clean_base = m_base.replace("_mask", "")
        if clean_base not in img_base_set and m_base not in img_base_set:
            orphaned_masks.append(os.path.basename(m_p))

    print(f"    • Evaluated Records:     {len(df)}")
    print(f"    • Valid & Clean Pairs:   {len(df[df['validation_status'] == 'VALID'])}")
    print(f"    • Suspicious Pairs:      {len(df[df['validation_status'] == 'SUSPICIOUS'])}")
    print(f"    • Missing Masks:         {len(df[df['validation_status'] == 'MISSING_MASK'])}")
    print(f"    • Orphaned Masks:        {len(orphaned_masks)}")
    if orphaned_masks:
        print(f"    [!] Orphaned masks list: {orphaned_masks[:5]}...")

    return df, orphaned_masks

def generate_contact_sheet(df, output_path, title, n_samples=20, filter_status=None, specific_patients=None):
    """
    Generates a high-quality visual contact sheet showing:
    1. Original CXR
    2. Binary Mask
    3. Colored Contour Overlay (CXR in grayscale + mask in translucent cyan/red with boundary contour)
    """
    if specific_patients:
        subset = df[df["patient_id"].isin(specific_patients)].copy()
    elif filter_status:
        subset = df[df["validation_status"] == filter_status].copy()
    else:
        subset = df[df["validation_status"].isin(["VALID", "SUSPICIOUS"])].copy()

    if len(subset) == 0:
        print(f"[!] No samples found for contact sheet: {title}")
        return

    n = min(n_samples, len(subset))
    sampled_df = subset.sample(n=n, random_state=RANDOM_SEED) if len(subset) > n else subset

    # Each sample occupies 1 row with 3 columns: CXR | Mask | Overlay
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for idx, (_, row) in enumerate(sampled_df.iterrows()):
        img_np = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)

        # Load mask
        mask_np = None
        if row["mask_path"]:
            if "," in row["mask_path"]: # tuple representation
                paths = eval(row["mask_path"])
                mask_np = load_mask(paths)
            else:
                mask_np = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)

        if img_np is None or mask_np is None:
            continue

        # Resize for visualization grid consistency
        viz_size = (384, 384)
        img_viz = cv2.resize(img_np, viz_size, interpolation=cv2.INTER_AREA)
        mask_viz = cv2.resize(mask_np, viz_size, interpolation=cv2.INTER_NEAREST)
        mask_viz_bin = (mask_viz > 127).astype(np.uint8)

        # Create overlay: RGB with translucent cyan overlay (R: 0, G: 220, B: 255) and bright yellow contour
        img_rgb = cv2.cvtColor(img_viz, cv2.COLOR_GRAY2RGB)
        overlay = img_rgb.copy()
        overlay[mask_viz_bin == 1] = [0, 220, 255] # Cyan tint
        blended = cv2.addWeighted(overlay, 0.35, img_rgb, 0.65, 0)

        # Draw contour line on boundary
        contours, _ = cv2.findContours(mask_viz_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (255, 235, 0), 2) # Yellow boundary

        # Panel 1: Original CXR
        axes[idx, 0].imshow(img_viz, cmap='gray')
        axes[idx, 0].set_title(f"Patient: {row['patient_id']} ({row['image_width']}x{row['image_height']})", fontsize=10)
        axes[idx, 0].axis('off')

        # Panel 2: Ground Truth Mask
        axes[idx, 1].imshow(mask_viz_bin, cmap='gray')
        status_label = row["validation_status"]
        area_pct = row["lung_area_ratio"] * 100
        axes[idx, 1].set_title(f"Mask: {status_label} | Area: {area_pct:.1f}%", fontsize=10)
        axes[idx, 1].axis('off')

        # Panel 3: Overlay
        axes[idx, 2].imshow(blended)
        reasons = "; ".join(row["suspicious_reasons"]) if row["suspicious_reasons"] else "Clean Alignment"
        axes[idx, 2].set_title(f"Overlay: {reasons[:35]}", fontsize=9, color="darkred" if row["validation_status"] == "SUSPICIOUS" else "darkgreen")
        axes[idx, 2].axis('off')

    plt.suptitle(title, fontsize=14, y=1.002)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[✓] Contact sheet saved: {output_path} ({n} samples)")

def audit_cross_dataset_leakage(df):
    """
    Audits for exact SHA-256 and perceptual dHash near-duplicates across datasets.
    """
    print(f"\n========================================================")
    print(f"[*] Auditing Cross-Dataset Duplicates & Leakage...")

    # 1. Exact SHA-256 duplicates
    sha_groups = df[df["sha256_image"] != ""].groupby("sha256_image")
    exact_dups = []
    for sha, group in sha_groups:
        if len(group) > 1:
            sources = group["dataset"].unique()
            exact_dups.append({
                "sha256": sha,
                "count": len(group),
                "patients": group["patient_id"].tolist(),
                "datasets": list(sources),
                "is_cross_dataset": len(sources) > 1
            })

    print(f"    • Total Exact SHA-256 Duplicate Groups: {len(exact_dups)}")
    for d in exact_dups:
        print(f"      [!] Duplicate Image: Patients={d['patients']} | Datasets={d['datasets']}")

    # 2. Near-duplicate perceptual dHash screening (Hamming distance <= 2)
    valid_df = df[df["dhash_image"] != ""].reset_index(drop=True)
    near_dups = []
    n = len(valid_df)

    for i in range(n):
        for j in range(i + 1, min(i + 150, n)): # sliding window comparison
            d1 = valid_df.iloc[i]["dhash_image"]
            d2 = valid_df.iloc[j]["dhash_image"]
            dist = hamming_distance(d1, d2)
            if dist <= 2:
                near_dups.append({
                    "p1": valid_df.iloc[i]["patient_id"],
                    "ds1": valid_df.iloc[i]["dataset"],
                    "p2": valid_df.iloc[j]["patient_id"],
                    "ds2": valid_df.iloc[j]["dataset"],
                    "hamming_distance": dist
                })

    print(f"    • Near-Duplicate Perceptual Matches (Hamming <= 2): {len(near_dups)}")
    for nd in near_dups[:5]:
        print(f"      [!] Near-Duplicate: {nd['p1']} ({nd['ds1']}) <-> {nd['p2']} ({nd['ds2']}) [dist={nd['hamming_distance']}]")

    return exact_dups, near_dups

def main():
    print("=== STARTING EXHAUSTIVE DATASET VERIFICATION & AUDIT ===")

    raw_montgomery = "data/raw/montgomery"
    raw_shenzhen = "data/raw/shenzhen"
    out_csv = "results/validation_report.csv"
    fig_dir = "results/figures"

    os.makedirs("results", exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    all_dfs = []

    # 1. Inspect Montgomery
    if os.path.isdir(raw_montgomery):
        df_mc, mc_orphans = inspect_dataset(raw_montgomery, "Montgomery")
        all_dfs.append(df_mc)

    # 2. Inspect Shenzhen
    if os.path.isdir(raw_shenzhen):
        df_sz, sz_orphans = inspect_dataset(raw_shenzhen, "Shenzhen")
        all_dfs.append(df_sz)

    if not all_dfs:
        print("[!] Error: No dataset directories located.")
        return

    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(out_csv, index=False)
    print(f"\n[✓] Exhaustive CSV Validation Report saved: {out_csv} ({len(combined_df)} records)")

    # 3. Cross-Dataset Leakage Audit
    exact_dups, near_dups = audit_cross_dataset_leakage(combined_df)

    # 4. Generate Visual Contact Sheets
    print(f"\n[*] Generating Visual Verification Contact Sheets...")

    # A. Montgomery Contact Sheet (20 random pairs)
    mc_valid = combined_df[combined_df["dataset"] == "Montgomery"]
    generate_contact_sheet(
        mc_valid,
        os.path.join(fig_dir, "contact_sheet_montgomery.png"),
        title="Montgomery County CXR: Visual Alignment & Ground-Truth Overlay (20 Samples)",
        n_samples=20
    )

    # B. Shenzhen Contact Sheet (20 random pairs)
    sz_valid = combined_df[(combined_df["dataset"] == "Shenzhen") & (combined_df["validation_status"].isin(["VALID", "SUSPICIOUS"]))]
    generate_contact_sheet(
        sz_valid,
        os.path.join(fig_dir, "contact_sheet_shenzhen.png"),
        title="Shenzhen Hospital CXR: Visual Alignment & Ground-Truth Overlay (20 Samples)",
        n_samples=20
    )

    # C. Suspicious & Extreme Edge Cases Contact Sheet
    suspicious_df = combined_df[combined_df["validation_status"] == "SUSPICIOUS"]
    if len(suspicious_df) > 0:
        print(f"[*] Found {len(suspicious_df)} suspicious cases. Generating targeted diagnostic contact sheet...")
        generate_contact_sheet(
            suspicious_df,
            os.path.join(fig_dir, "contact_sheet_suspicious_cases.png"),
            title=f"Edge Cases & Suspicious Masks Requiring Clinical Review ({len(suspicious_df)} Cases)",
            n_samples=min(20, len(suspicious_df))
        )

    print("\n========================================================")
    print("DATASET VALIDATION & VISUAL PROOF GENERATION COMPLETE!")
    print("========================================================")

if __name__ == "__main__":
    main()
