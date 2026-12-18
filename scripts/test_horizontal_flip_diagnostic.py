
import sys
from pathlib import Path

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import JSRTDataset, LungDataset
from src.models import UNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT = (
    "results/checkpoints/"
    "best_unet_controlled_bcedice_seed42_rerun1.pth"
)

INDICES = [0, 1, 3, 6, 9]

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


def calculate_metrics(probability, mask):

    prediction = probability >= 0.5

    left_gt = mask[:, :128] > 0.5
    right_gt = mask[:, 128:] > 0.5

    left_pred = prediction[:, :128]
    right_pred = prediction[:, 128:]

    left_dice = (
        2 * np.logical_and(left_pred, left_gt).sum()
        / (left_pred.sum() + left_gt.sum() + 1e-8)
    )

    right_dice = (
        2 * np.logical_and(right_pred, right_gt).sum()
        / (right_pred.sum() + right_gt.sum() + 1e-8)
    )

    left_prob = probability[:, :128][left_gt]
    right_prob = probability[:, 128:][right_gt]

    return {
        "left_dice": float(left_dice),
        "right_dice": float(right_dice),
        "left_mean": float(left_prob.mean()),
        "right_mean": float(right_prob.mean()),
        "predicted_pixels": int(prediction.sum())
    }


def inspect_dataset(dataset, name):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    with torch.inference_mode():

        for idx in INDICES:

            sample = dataset[idx]

            image = sample["image"].unsqueeze(0).to(DEVICE)
            mask = sample["mask"].squeeze().cpu().numpy()

            # Original image
            original_logits = model(image)
            original_prob = (
                torch.sigmoid(original_logits)
                .squeeze()
                .cpu()
                .numpy()
            )

            # Horizontally flipped image
            flipped_image = torch.flip(image, dims=[3])

            flipped_logits = model(flipped_image)

            flipped_prob = (
                torch.sigmoid(flipped_logits)
                .squeeze()
                .cpu()
                .numpy()
            )

            # Restore probability map to original orientation
            flipped_prob = np.fliplr(flipped_prob).copy()

            original = calculate_metrics(original_prob, mask)
            flipped = calculate_metrics(flipped_prob, mask)

            print(f"\nPatient: {sample['patient_id']}")

            print("\nORIGINAL:")
            print("Left Dice:", round(original["left_dice"], 4))
            print("Right Dice:", round(original["right_dice"], 4))
            print("Left mean probability:", round(original["left_mean"], 4))
            print("Right mean probability:", round(original["right_mean"], 4))
            print("Predicted pixels:", original["predicted_pixels"])

            print("\nFLIPPED INPUT (prediction restored):")
            print("Left Dice:", round(flipped["left_dice"], 4))
            print("Right Dice:", round(flipped["right_dice"], 4))
            print("Left mean probability:", round(flipped["left_mean"], 4))
            print("Right mean probability:", round(flipped["right_mean"], 4))
            print("Predicted pixels:", flipped["predicted_pixels"])


jsrt_dataset = JSRTDataset(
    "data/splits/jsrt_external_pfs.csv",
    img_size=(256, 256)
)

internal_dataset = LungDataset(
    "data/splits/test_internal_split.csv",
    is_train=False,
    img_size=(256, 256)
)

inspect_dataset(internal_dataset, "INTERNAL TEST FLIP CONTROL")
inspect_dataset(jsrt_dataset, "JSRT EXTERNAL FLIP DIAGNOSTIC")

print("\n===== FLIP DIAGNOSTIC COMPLETED =====")
