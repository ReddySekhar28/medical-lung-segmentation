
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from src.dataset import JSRTDataset
from src.models import UNet
checkpoint_path = (
    "results/checkpoints/"
    "best_unet_controlled_bcedice_seed42_rerun1.pth"
)

dataset = JSRTDataset(
    "data/splits/jsrt_external_pfs.csv",
    img_size=(256, 256)
)
sample_index = 0
sample = dataset[sample_index]

image = sample["image"]
mask = sample["mask"]
patient_id = sample["patient_id"]
source = sample["source"]

print("Image type:", type(image))
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Patient:", patient_id)
print("Source:", source)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet(
    in_channels=1,
    num_classes=1,
    features=[32, 64, 128, 256, 512]
).to(device)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

state = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
model.load_state_dict(state)
model.eval()

with torch.inference_mode():
    logits = model(image.unsqueeze(0).to(device))
    probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()

ground_truth = mask.squeeze().numpy() > 0.5

print("Patient:", patient_id)
print("Ground-truth pixels:", int(ground_truth.sum()))

for threshold in [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
    prediction = probabilities >= threshold

    intersection = np.logical_and(prediction, ground_truth).sum()
    dice = (2 * intersection) / (
        prediction.sum() + ground_truth.sum() + 1e-8
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Predicted pixels: {prediction.sum():6d} | "
        f"Dice: {dice:.4f}"
    )
