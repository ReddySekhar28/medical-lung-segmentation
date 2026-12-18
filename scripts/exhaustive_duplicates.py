"""
exhaustive_duplicates.py
------------------------
Exhaustive all-pairs dHash comparison across all 704 validated pairs.
Replaces the previous windowed approaches that produced inconsistent counts.

Output: results/near_duplicates_exhaustive.csv
"""

import sys, itertools, time
import numpy as np
import cv2
import pandas as pd
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PAIRS_CSV   = ROOT / "results" / "verified_704_pairs.csv"
PROC_IMGS   = ROOT / "data" / "processed" / "images"
OUT_CSV     = ROOT / "results" / "near_duplicates_exhaustive.csv"
HAMMING_THR = 2    # pairs with Hamming ≤ this are reported
SSIM_THR    = 0.95 # threshold used for DUP vs REVIEW labelling (not auto-classification)

# ── dHash implementation ───────────────────────────────────────────────────────
def dhash(img_gray: np.ndarray, size: int = 8) -> int:
    """8×8 dHash → 64-bit integer."""
    resized = cv2.resize(img_gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return int(sum(bit << i for i, bit in enumerate(diff.flatten())))

def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")

# ── manual SSIM (no skimage) ───────────────────────────────────────────────────
def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1, C2 = 6.5025, 58.5225
    mu_a = cv2.GaussianBlur(a, (11,11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11,11), 1.5)
    mu_a2 = mu_a ** 2
    mu_b2 = mu_b ** 2
    mu_ab = mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a**2, (11,11), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b**2, (11,11), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a*b,  (11,11), 1.5) - mu_ab
    num = (2*mu_ab + C1) * (2*sig_ab + C2)
    den = (mu_a2 + mu_b2 + C1) * (sig_a2 + sig_b2 + C2)
    return float(np.mean(num / (den + 1e-10)))

# ── load & hash ────────────────────────────────────────────────────────────────
print("Loading verified_704_pairs.csv …")
df = pd.read_csv(PAIRS_CSV)
n = len(df)
print(f"  {n} pairs loaded.")

def proc_path(row):
    """Map raw filename -> processed filename (MC_ / SZ_ prefix added by prepare_data.py)."""
    fn = row["image_filename"]
    if row["dataset"] == "Montgomery":
        return PROC_IMGS / f"MC_{fn}"
    else:
        return PROC_IMGS / f"SZ_{fn}"

print("Computing dHash for all images …")
hashes = {}
for _, row in df.iterrows():
    p = proc_path(row)
    if not p.exists():
        print(f"  WARNING: {p.name} not found in processed dir, skipping")
        continue
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        continue
    # key = original filename (from verified_704_pairs.csv)
    hashes[row["image_filename"]] = (dhash(gray), gray, row["dataset"])

filenames = list(hashes.keys())
n = len(filenames)
print(f"  Hashed {n} images.")

# ── exhaustive all-pairs ───────────────────────────────────────────────────────
total_pairs = n*(n-1)//2
print(f"Exhaustive comparison: {total_pairs:,} pairs …")
t0 = time.time()

records = []
report_every = 50_000
count = 0
for i, j in itertools.combinations(range(n), 2):
    fa, fb = filenames[i], filenames[j]
    ha, hb = hashes[fa][0], hashes[fb][0]
    hd = hamming(ha, hb)
    if hd <= HAMMING_THR:
        ga, gb = hashes[fa][1], hashes[fb][1]
        sv = ssim(ga, gb)
        mse_v = float(np.mean((ga.astype(np.float64) - gb.astype(np.float64))**2))
        ds_a = hashes[fa][2]
        ds_b = hashes[fb][2]
        # Classification: requires_visual_review vs no_evidence_of_duplication
        if sv >= SSIM_THR:
            classification = "REQUIRES_VISUAL_REVIEW"
        else:
            classification = "NO_EVIDENCE_OF_DUPLICATION"
        records.append({
            "image_1": fa, "dataset_1": ds_a,
            "image_2": fb, "dataset_2": ds_b,
            "hamming_distance": hd,
            "ssim": round(sv, 4),
            "mse": round(mse_v, 2),
            "classification": classification,
            "note": (
                "SSIM >= 0.95 — warrants visual review; SSIM alone does NOT confirm same patient"
                if sv >= SSIM_THR else
                "SSIM < 0.95 — no strong evidence of duplication"
            )
        })
    count += 1
    if count % report_every == 0:
        elapsed = time.time() - t0
        pct = 100.0 * count / total_pairs
        print(f"  {count:,}/{total_pairs:,} pairs checked ({pct:.1f}%) — {elapsed:.0f}s elapsed — {len(records)} candidates so far")

elapsed = time.time() - t0
print(f"Done. {count:,} pairs checked in {elapsed:.1f}s")
print(f"Candidate pairs with Hamming ≤ {HAMMING_THR}: {len(records)}")

# ── save ───────────────────────────────────────────────────────────────────────
out_df = pd.DataFrame(records)
if len(out_df) > 0:
    out_df = out_df.sort_values("hamming_distance")
out_df.to_csv(OUT_CSV, index=False)
print(f"Saved → {OUT_CSV}")

# ── summary ────────────────────────────────────────────────────────────────────
if len(records) > 0:
    print("\nSummary:")
    print(f"  Hamming = 0 (identical hash):   {sum(1 for r in records if r['hamming_distance']==0)}")
    print(f"  Hamming = 1:                    {sum(1 for r in records if r['hamming_distance']==1)}")
    print(f"  Hamming = 2:                    {sum(1 for r in records if r['hamming_distance']==2)}")
    print(f"  SSIM >= 0.95 (review):          {sum(1 for r in records if r['classification']=='REQUIRES_VISUAL_REVIEW')}")
    print(f"  Max SSIM observed:              {max(r['ssim'] for r in records):.4f}")
else:
    print("No candidate pairs found — dataset appears clean.")
