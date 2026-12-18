
import sys
from pathlib import Path

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import LungDataset, JSRTDataset
from src.models import UNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT = (
    "results/checkpoints/"
    "best_unet_controlled_bcedice_seed42_rerun1.pth"
)

INTERNAL_CSV = "data/splits/test_internal_split.csv"
JSRT_CSV = "data/splits/jsrt_external_pfs.csv"

INDICES = [0, 1, 3, 6, 9]


# Load the exact trained U-Net checkpoint
model = UNet(
    in_channels=1,
    num_classes=1,
    features=[32, 64, 128, 256, 512]
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

state = (
    checkpoint["model_state"]
    if "model_state" in checkpoint
    else checkpoint
)

model.load_state_dict(state)
model.to(DEVICE)
model.eval()


internal_dataset = LungDataset(
    INTERNAL_CSV,
    is_train=False,
    img_size=(256, 256)
)

jsrt_dataset = JSRTDataset(
    JSRT_CSV,
    img_size=(256, 256)
)


def inspect_dataset(dataset, dataset_name):

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_name}")
    print("=" * 65)

    with torch.inference_mode():

        for idx in INDICES:

            sample = dataset[idx]

            image = sample["image"].unsqueeze(0).to(DEVICE)
            mask = sample["mask"].squeeze().cpu().numpy()

            logits = model(image)
            probability = torch.sigmoid(logits).squeeze().cpu().numpy()

            prediction = probability >= 0.5

            # Divide the image into viewer-left and viewer-right halves
            left_gt = mask[:, :128] > 0.5
            right_gt = mask[:, 128:] > 0.5

            left_prob = probability[:, :128][left_gt]
            right_prob = probability[:, 128:][right_gt]

            left_prediction = prediction[:, :128]
            right_prediction = prediction[:, 128:]

            left_dice = (
                2 * np.logical_and(left_prediction, left_gt).sum()
                / (left_prediction.sum() + left_gt.sum() + 1e-8)
            )

            right_dice = (
                2 * np.logical_and(right_prediction, right_gt).sum()
                / (right_prediction.sum() + right_gt.sum() + 1e-8)
            )

            background_prob = probability[mask < 0.5]

            print(f"\nPatient: {sample['patient_id']}")
            print(f"Source: {sample['source']}")

            print("GT left pixels:", int(left_gt.sum()))
            print("GT right pixels:", int(right_gt.sum()))

            print("\nViewer-left lung:")
            print("  Mean probability:", round(float(left_prob.mean()), 4))
            print("  90th percentile:", round(float(np.percentile(left_prob, 90)), 4))
            print("  Predicted pixels:", int(left_prediction.sum()))
            print("  Dice:", round(float(left_dice), 4))

            print("\nViewer-right lung:")
            print("  Mean probability:", round(float(right_prob.mean()), 4))
            print("  90th percentile:", round(float(np.percentile(right_prob, 90)), 4))
            print("  Predicted pixels:", int(right_prediction.sum()))
            print("  Dice:", round(float(right_dice), 4))

            print(
                "\nBackground mean probability:",
                round(float(background_prob.mean()), 4)
            )


inspect_dataset(internal_dataset, "INTERNAL TEST")
inspect_dataset(jsrt_dataset, "EXTERNAL JSRT")

print("\n===== COMPARISON COMPLETED =====")
