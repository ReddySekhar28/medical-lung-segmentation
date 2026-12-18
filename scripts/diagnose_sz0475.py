
import os
import sys
import cv2
import numpy as np
import torch
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.evaluate import build_evaluation_model, load_checkpoint
from src.dataset import LungDataset
from src.metrics import (
    get_surface_mask,
    compute_surface_distances,
    compute_asd,
    compute_hd95
)

CHECKPOINT = "results/checkpoints/best_attn_unetpp_controlled_bcedice_seed42_rerun1.pth"
TEST_CSV = "data/splits/test_internal_split.csv"
TARGET_ID = "SZ_0475"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load the exact model used by the original evaluation.
model = build_evaluation_model("attn_unetpp")
load_checkpoint(model, CHECKPOINT, device)
model.to(device)
model.eval()

# Load the same untouched test dataset, without augmentation.
dataset = LungDataset(
    TEST_CSV,
    is_train=False,
    img_size=(256, 256)
)

# Locate SZ_0475 using the manifest row order.
manifest = pd.read_csv(TEST_CSV)
indices = manifest.index[
    manifest["patient_id"].astype(str) == TARGET_ID
].tolist()

if len(indices) != 1:
    raise RuntimeError(f"Expected one {TARGET_ID} row, found {len(indices)}")

idx = indices[0]
sample = dataset[idx]

image = sample["image"].unsqueeze(0).to(device)
mask = sample["mask"].cpu().numpy()[0]

with torch.inference_mode():
    logits = model(image)
    if isinstance(logits, (list, tuple)):
        logits = logits[-1]
    probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

prediction = (probabilities > 0.5).astype(np.uint8)
ground_truth = (mask > 0.5).astype(np.uint8)

print("\n--- SZ_0475 DIAGNOSTIC ---")
print("Manifest index:", idx)
print("Image shape:", tuple(image.shape))
print("Ground-truth foreground pixels:", int(ground_truth.sum()))
print("Probability min:", float(probabilities.min()))
print("Probability max:", float(probabilities.max()))
print("Probability mean:", float(probabilities.mean()))
print("Predicted foreground pixels:", int(prediction.sum()))
print("Predicted surface pixels:", int(get_surface_mask(prediction).sum()))
print("Ground-truth surface pixels:", int(get_surface_mask(ground_truth).sum()))

d1, d2 = compute_surface_distances(
    prediction,
    ground_truth,
    voxel_spacing=(1.0, 1.0)
)

print("\n--- DISTANCE METRICS ---")
print("Pred-to-GT distances:", len(d1))
print("GT-to-pred distances:", len(d2))
print("Any NaN in first distances:", bool(np.isnan(d1).any()))
print("Any NaN in second distances:", bool(np.isnan(d2).any()))
print("ASD:", compute_asd(prediction, ground_truth))
print("HD95:", compute_hd95(prediction, ground_truth))
