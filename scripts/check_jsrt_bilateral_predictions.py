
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

print("Device:", device)
print("\n===== JSRT BILATERAL PREDICTION ANALYSIS =====")

with torch.inference_mode():
    for i in range(10):
        sample = dataset[i]

        image = sample["image"].unsqueeze(0).to(device)
        mask = sample["mask"].squeeze().numpy() > 0.5

        probabilities = torch.sigmoid(model(image)).squeeze().cpu().numpy()
        prediction = probabilities >= 0.5

        print(f"\n{sample['patient_id']}")

        for name, region in [
            ("Viewer-left", slice(0, 128)),
            ("Viewer-right", slice(128, 256))
        ]:
            gt = mask[:, region]
            pred = prediction[:, region]

            intersection = np.logical_and(gt, pred).sum()

            dice = (
                2.0 * intersection /
                (gt.sum() + pred.sum() + 1e-8)
            )

            print(
                f"{name:12} | "
                f"GT: {gt.sum():5d} | "
                f"Pred: {pred.sum():5d} | "
                f"Dice: {dice:.4f}"
            )
