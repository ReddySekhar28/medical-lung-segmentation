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
from sklearn.model_selection import GroupShuffleSplit
import re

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
    montgomery_groups = {
    "MCUCXR_0113_1": "MC_GROUP_0113",
    "MCUCXR_0117_1": "MC_GROUP_0113",
    "MCUCXR_0162_1": "MC_GROUP_0162",
    "MCUCXR_0166_1": "MC_GROUP_0162",
    "MCUCXR_0170_1": "MC_GROUP_0162",
}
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
    "patient_id": montgomery_groups.get(base_id, f"MC_{base_id}"),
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
        match = re.match(r"^CHNCXR_(\d{4})_[01]$", base_id)

        if not match:
            raise ValueError(f"Unexpected Shenzhen image identifier: {base_id}")

        records.append({
    "patient_id": f"SZ_{match.group(1)}",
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
    Creates deterministic, source-stratified, patient-grouped
    70/15/15 train, validation and internal test splits.
    """

    if not records:
        print("[!] No records to split. Preprocessing aborted.")
        return

    df = pd.DataFrame(records).copy()

    required = {"patient_id", "image_path", "mask_path", "source", "sha256"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df["patient_id"].isna().any():
        raise ValueError("Missing patient/group identifiers detected.")

    print("\nCombined verified image-mask pairs:", len(df))

    # Remove exact duplicate image hashes.
    duplicate_count = df.duplicated(subset=["sha256"]).sum()

    if duplicate_count:
        print(f"[!] Removing {duplicate_count} exact duplicate images.")
        df = df.drop_duplicates(subset=["sha256"]).reset_index(drop=True)

    # Ensure a patient group does not appear under multiple sources.
    source_counts = df.groupby("patient_id")["source"].nunique()

    if (source_counts > 1).any():
        raise ValueError("A patient/group ID appears in multiple dataset sources.")

    # Split each source independently so both datasets are represented.
    train_parts = []
    val_parts = []
    test_parts = []

    for source_index, source in enumerate(sorted(df["source"].unique())):
        source_df = df[df["source"] == source].copy()

        groups = source_df["patient_id"].drop_duplicates()

        if len(groups) < 3:
            raise ValueError(f"Not enough patient groups in {source}.")

        # First: 70% train, 30% temporary.
        splitter1 = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=seed + source_index
        )

        train_idx, temp_idx = next(
            splitter1.split(source_df, groups=source_df["patient_id"])
        )

        train_df = source_df.iloc[train_idx].copy()
        temp_df = source_df.iloc[temp_idx].copy()

        # Second: divide temporary groups equally into validation and test.
        splitter2 = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=seed + 100 + source_index
        )

        val_idx, test_idx = next(
            splitter2.split(temp_df, groups=temp_df["patient_id"])
        )

        val_df = temp_df.iloc[val_idx].copy()
        test_df = temp_df.iloc[test_idx].copy()

        train_parts.append(train_df)
        val_parts.append(val_df)
        test_parts.append(test_df)

    train_df = pd.concat(train_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    val_df = pd.concat(val_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_parts).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Patient-group leakage audit.
    train_groups = set(train_df["patient_id"])
    val_groups = set(val_df["patient_id"])
    test_groups = set(test_df["patient_id"])

    assert train_groups.isdisjoint(val_groups), "Train/validation patient leakage!"
    assert train_groups.isdisjoint(test_groups), "Train/test patient leakage!"
    assert val_groups.isdisjoint(test_groups), "Validation/test patient leakage!"

    # Exact image hash leakage audit.
    assert set(train_df["sha256"]).isdisjoint(set(val_df["sha256"]))
    assert set(train_df["sha256"]).isdisjoint(set(test_df["sha256"]))
    assert set(val_df["sha256"]).isdisjoint(set(test_df["sha256"]))

    # Save only after all checks pass.
    os.makedirs(output_dir, exist_ok=True)

    train_df.to_csv(os.path.join(output_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_internal_split.csv"), index=False)

    print("\nPatient-grouped splits created successfully.")
    print(f"Train:      {len(train_df)} images, {len(train_groups)} groups")
    print(f"Validation: {len(val_df)} images, {len(val_groups)} groups")
    print(f"Test:       {len(test_df)} images, {len(test_groups)} groups")

    print("\nSource composition:")
    for name, split_df in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        print(f"\n{name}:")
        print(split_df["source"].value_counts().to_string())

    print("\n[PASS] No patient-group overlap.")
    print("[PASS] No exact image-hash overlap.")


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
