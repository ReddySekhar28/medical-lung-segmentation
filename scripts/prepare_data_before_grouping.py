"""
Multi-Center Dataset Preparation and Anti-Contamination Verification Engine.
Standardizes resolutions (256x256), binarizes masks, matches images and masks by base filename,
audits SHA-256 hashes to prevent data leakage, and creates deterministic patient-level splits.

Supports Kaggle dataset structures:
- Montgomery: CXR_png/ + masks/ (base_id_mask.png) OR ManualMask/ (leftMask + rightMask)
- Shenzhen:   CXR_png/ + masks/ (base_id_mask.png) OR mask/
"""
import os
import glob
import hashlib
import numpy as np
import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_SIZE = (256, 256)

def compute_sha256(filepath):
    """Calculates SHA-256 hash to identify and eliminate duplicate images across datasets."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def find_montgomery_mask(raw_dir, base_id):
    """
    Finds and loads the corresponding mask for a Montgomery image using filename matching.
    Supports both:
    1. Unified mask: base_id_mask.png or base_id.png in masks/ or mask/
    2. Separate left and right masks: ManualMask/leftMask + ManualMask/rightMask
    Returns (merged_mask_numpy, mask_source_type) or (None, None).
    """
    # 1. Check for unified single-file mask formats (e.g. MCUCXR_0001_0_mask.png)
    unified_candidates = [
        os.path.join(raw_dir, "masks", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "masks", f"{base_id}.png"),
        os.path.join(raw_dir, "mask", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "mask", f"{base_id}.png"),
        os.path.join(raw_dir, f"{base_id}_mask.png"),
    ]
    for cand in unified_candidates:
        if os.path.isfile(cand):
            mask = cv2.imread(cand, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                return mask, f"unified ({os.path.basename(cand)})"

    # 2. Check for separate left/right masks (e.g. ManualMask/leftMask/MCUCXR_0001_0.png)
    left_mask_p = os.path.join(raw_dir, "ManualMask", "leftMask", f"{base_id}.png")
    right_mask_p = os.path.join(raw_dir, "ManualMask", "rightMask", f"{base_id}.png")

    if os.path.isfile(left_mask_p) and os.path.isfile(right_mask_p):
        left_m = cv2.imread(left_mask_p, cv2.IMREAD_GRAYSCALE)
        right_m = cv2.imread(right_mask_p, cv2.IMREAD_GRAYSCALE)
        if left_m is not None and right_m is not None:
            merged_mask = cv2.bitwise_or(left_m, right_m)
            return merged_mask, "dual-mask (leftMask + rightMask)"

    return None, None

def find_shenzhen_mask(raw_dir, base_id):
    """
    Finds and loads the corresponding mask for a Shenzhen image using filename matching.
    Supports base_id_mask.png or base_id.png in masks/ or mask/ subdirectories.
    Returns mask_numpy or None.
    """
    mask_candidates = [
        os.path.join(raw_dir, "masks", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "masks", f"{base_id}.png"),
        os.path.join(raw_dir, "mask", f"{base_id}_mask.png"),
        os.path.join(raw_dir, "mask", f"{base_id}.png"),
        os.path.join(raw_dir, f"{base_id}_mask.png"),
    ]
    for cand in mask_candidates:
        if os.path.isfile(cand):
            mask = cv2.imread(cand, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                return mask, os.path.basename(cand)
    return None, None

def process_montgomery_dataset(raw_dir, out_img_dir, out_mask_dir):
    """
    Processes Montgomery County CXR images.
    Matches each image with its mask by exact filename base_id.
    Preserves all original raw files.
    """
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    # Search in CXR_png subdirectory first, then fallback to raw_dir
    cxr_dir = os.path.join(raw_dir, "CXR_png")
    search_dir = cxr_dir if os.path.isdir(cxr_dir) else raw_dir
    img_files = sorted(list(set(glob.glob(os.path.join(search_dir, "*.png")) +
                                glob.glob(os.path.join(search_dir, "*.PNG")))))

    total_discovered = len(img_files)
    records = []
    skipped_no_mask = []
    skipped_corrupted = []

    print(f"\n[Montgomery County] Discovered {total_discovered} candidate images in: {search_dir}")

    for img_path in img_files:
        basename = os.path.basename(img_path)
        base_id = os.path.splitext(basename)[0]

        # Match mask using base_id
        mask_np, mask_type = find_montgomery_mask(raw_dir, base_id)

        if mask_np is None:
            skipped_no_mask.append(basename)
            continue

        img_np = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img_np is None:
            skipped_corrupted.append(basename)
            continue

        # Standardized 256x256 resizing
        img_res = cv2.resize(img_np, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        mask_res = cv2.resize(mask_np, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

        # Strict binary conversion: values in {0, 255}
        mask_bin = (mask_res > 127).astype(np.uint8) * 255

        # Output file paths
        dest_img_path = os.path.join(out_img_dir, f"MC_{base_id}.png")
        dest_mask_path = os.path.join(out_mask_dir, f"MC_{base_id}.png")

        cv2.imwrite(dest_img_path, img_res)
        cv2.imwrite(dest_mask_path, mask_bin)

        records.append({
            "patient_id": f"MC_{base_id}",
            "image_path": dest_img_path,
            "mask_path": dest_mask_path,
            "source": "Montgomery",
            "sha256": compute_sha256(dest_img_path)
        })

    # Summary statistics
    print(f"[Montgomery County] Statistics:")
    print(f"   • Total Images Found:    {total_discovered}")
    print(f"   • Successfully Matched:  {len(records)}")
    print(f"   • Skipped (No Mask):     {len(skipped_no_mask)}")
    print(f"   • Skipped (Corrupted):   {len(skipped_corrupted)}")

    if skipped_no_mask:
        print(f"   [!] Unmatched images (skipped without inventing masks): {skipped_no_mask[:5]}"
              f"{' ... and more' if len(skipped_no_mask) > 5 else ''}")

    return records

def process_shenzhen_dataset(raw_dir, out_img_dir, out_mask_dir):
    """
    Processes Shenzhen Hospital CXR images.
    Matches each image with its mask by exact filename base_id (e.g. CHNCXR_0001_0_mask.png).
    Preserves all original raw files.
    """
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    # Search in CXR_png, then images, then raw_dir
    cxr_dir = os.path.join(raw_dir, "CXR_png")
    if not os.path.isdir(cxr_dir):
        cxr_dir = os.path.join(raw_dir, "images")
    search_dir = cxr_dir if os.path.isdir(cxr_dir) else raw_dir

    img_files = sorted(list(set(glob.glob(os.path.join(search_dir, "*.png")) +
                                glob.glob(os.path.join(search_dir, "*.PNG")))))

    total_discovered = len(img_files)
    records = []
    skipped_no_mask = []
    skipped_corrupted = []

    print(f"\n[Shenzhen Hospital] Discovered {total_discovered} candidate images in: {search_dir}")

    for img_path in img_files:
        basename = os.path.basename(img_path)
        base_id = os.path.splitext(basename)[0]

        # Match mask using base_id
        mask_np, mask_filename = find_shenzhen_mask(raw_dir, base_id)

        if mask_np is None:
            skipped_no_mask.append(basename)
            continue

        img_np = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img_np is None:
            skipped_corrupted.append(basename)
            continue

        # Standardized 256x256 resizing
        img_res = cv2.resize(img_np, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        mask_res = cv2.resize(mask_np, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

        # Strict binary conversion: values in {0, 255}
        mask_bin = (mask_res > 127).astype(np.uint8) * 255

        # Output file paths
        dest_img_path = os.path.join(out_img_dir, f"SZ_{base_id}.png")
        dest_mask_path = os.path.join(out_mask_dir, f"SZ_{base_id}.png")

        cv2.imwrite(dest_img_path, img_res)
        cv2.imwrite(dest_mask_path, mask_bin)

        records.append({
            "patient_id": f"SZ_{base_id}",
            "image_path": dest_img_path,
            "mask_path": dest_mask_path,
            "source": "Shenzhen",
            "sha256": compute_sha256(dest_img_path)
        })

    # Summary statistics
    print(f"[Shenzhen Hospital] Statistics:")
    print(f"   • Total Images Found:    {total_discovered}")
    print(f"   • Successfully Matched:  {len(records)}")
    print(f"   • Skipped (No Mask):     {len(skipped_no_mask)}")
    print(f"   • Skipped (Corrupted):   {len(skipped_corrupted)}")

    if skipped_no_mask:
        print(f"   [!] Note: {len(skipped_no_mask)} images skipped due to absence of verified masks "
              f"(Standard behavior: Shenzhen has 662 images but ~566 masks).")

    return records

def build_deterministic_splits(records, output_dir, seed=42):
    """
    Enforces anti-contamination hash deduplication and creates
    patient-stratified 70-15-15 Train, Validation, and Internal Test splits.
    """
    if not records:
        print("[!] No records to split. Preprocessing aborted.")
        return

    df = pd.DataFrame(records)
    print(f"\n============================================================")
    print(f"Combined Training Pool: {len(df)} total verified image-mask pairs.")

    # Audit for duplicate SHA-256 hashes
    dup_count = df.duplicated(subset=['sha256']).sum()
    if dup_count > 0:
        print(f"[!] Warning: Discovered and removed {dup_count} duplicate images.")
        df = df.drop_duplicates(subset=['sha256']).reset_index(drop=True)
    else:
        print("[✓] Anti-Contamination Audit: Zero duplicate image hashes detected.")

    # Deterministic 70-15-15 Split
    train_df, test_val_df = train_test_split(df, test_size=0.30, random_state=seed, shuffle=True)
    val_df, test_df = train_test_split(test_val_df, test_size=0.50, random_state=seed, shuffle=True)

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train_split.csv")
    val_path = os.path.join(output_dir, "val_split.csv")
    test_path = os.path.join(output_dir, "test_internal_split.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n[✓] Deterministic Splits Created (Seed={seed}):")
    print(f"   • Training Set (70%):        {len(train_df):>4d} samples -> {train_path}")
    print(f"   • Validation Set (15%):      {len(val_df):>4d} samples -> {val_path}")
    print(f"   • Internal Test Set (15%):   {len(test_df):>4d} samples -> {test_path}")

    # Composition Breakdown
    print(f"\nDataset Composition:")
    for split_name, s_df in [("Train", train_df), ("Validation", val_df), ("Internal Test", test_df)]:
        counts = s_df['source'].value_counts().to_dict()
        breakdown_str = ", ".join([f"{k}: {v}" for k, v in counts.items()])
        print(f"   • {split_name:<14s} [{breakdown_str}]")
    print(f"============================================================")

def main():
    """
    Master pipeline runner.
    Prepares Montgomery and Shenzhen cohorts and exports deterministic splits.
    """
    raw_montgomery = "data/raw/montgomery"
    raw_shenzhen = "data/raw/shenzhen"
    out_img_dir = "data/processed/images"
    out_mask_dir = "data/processed/masks"
    splits_dir = "data/splits"

    print("=== Multi-Center Medical Data Preparation Pipeline ===")
    all_records = []

    # Process Montgomery
    if os.path.isdir(raw_montgomery):
        mc_records = process_montgomery_dataset(raw_montgomery, out_img_dir, out_mask_dir)
        all_records.extend(mc_records)
    else:
        print(f"[!] Warning: Montgomery directory not found at {raw_montgomery}")

    # Process Shenzhen
    if os.path.isdir(raw_shenzhen):
        sz_records = process_shenzhen_dataset(raw_shenzhen, out_img_dir, out_mask_dir)
        all_records.extend(sz_records)
    else:
        print(f"[!] Warning: Shenzhen directory not found at {raw_shenzhen}")

    # Build Splits
    if all_records:
        build_deterministic_splits(all_records, splits_dir, seed=42)
    else:
        print("[!] No images processed. Ensure data is placed in data/raw/ before executing.")

if __name__ == "__main__":
    main()
