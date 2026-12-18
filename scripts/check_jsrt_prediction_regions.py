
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

sample = dataset[0]
image = sample["image"]
mask = sample["mask"].squeeze().numpy() > 0.5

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

prediction = probabilities >= 0.5

# Split the image into viewer-left and viewer-right halves.
for name, region in [
    ("Viewer-left", slice(0, 128)),
    ("Viewer-right", slice(128, 256))
]:
    gt_region = mask[:, region]
    pred_region = prediction[:, region]

    print(f"\n{name}")
    print("GT pixels:", int(gt_region.sum()))
    print("Predicted pixels:", int(pred_region.sum()))

    intersection = np.logical_and(
        gt_region, pred_region
    ).sum()

    dice = (
        2 * intersection /
        (gt_region.sum() + pred_region.sum() + 1e-8)
    )

    print("Dice:", round(float(dice), 4))

print("\nTotal GT:", int(mask.sum()))
print("Total prediction:", int(prediction.sum()))
