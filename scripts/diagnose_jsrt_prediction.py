
import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import JSRTDataset
from src.models import UNet

FEATURES = [32, 64, 128, 256, 512]

CHECKPOINT_PATH = (
    "results/checkpoints/"
    "best_unet_controlled_bcedice_seed42_rerun1.pth"
)

CSV_PATH = "data/splits/jsrt_external_pfs.csv"
PATIENT_ID = "JPCLN001"


def add_title(image, title):
    panel = np.zeros((290, 256, 3), dtype=np.uint8)
    panel[34:290, :, :] = image
    cv2.putText(
        panel, title, (5, 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (255, 255, 255), 1, cv2.LINE_AA
    )
    return panel


def overlay_mask(image, mask, color):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    colored = np.zeros_like(result)
    colored[mask > 0] = color
    return cv2.addWeighted(result, 0.65, colored, 0.35, 0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(CSV_PATH)
    matches = df[df["patient_id"] == PATIENT_ID]

    if len(matches) != 1:
        raise ValueError(f"Expected one row for {PATIENT_ID}")

    dataset = JSRTDataset(CSV_PATH, img_size=(256, 256))
    index = matches.index[0]
    sample = dataset.loc[index] if hasattr(dataset, "loc") else dataset[index]

    model = UNet(
        in_channels=1,
        num_classes=1,
        features=FEATURES
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    state_dict = (
        checkpoint["model_state"]
        if isinstance(checkpoint, dict) and "model_state" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    image_tensor = sample["image"].unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

    gt = sample["mask"][0].numpy() > 0.5
    pred = probabilities >= 0.5

    print("\n===== JPCLN001 PREDICTION DIAGNOSTIC =====")
    print("Device:", device)
    print("Image tensor shape:", tuple(image_tensor.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Probability min:", float(probabilities.min()))
    print("Probability max:", float(probabilities.max()))
    print("Probability mean:", float(probabilities.mean()))
    print("Probability percentiles:",
          np.percentile(probabilities, [25, 50, 75, 90, 95, 99]))
    print("Threshold:", 0.5)
    print("GT foreground pixels:", int(gt.sum()))
    print("Predicted foreground pixels:", int(pred.sum()))
    print("GT foreground ratio:", float(gt.mean()))
    print("Predicted foreground ratio:", float(pred.mean()))

    if pred.any():
        ys, xs = np.where(pred)
        print("Prediction bounding box:",
              (int(xs.min()), int(ys.min()),
               int(xs.max()), int(ys.max())))
    else:
        print("Prediction bounding box: EMPTY")

    image_path = matches.iloc[0]["image_path"]
    original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if original is None:
        raise FileNotFoundError(image_path)

    original = cv2.resize(
        original, (256, 256),
        interpolation=cv2.INTER_AREA
    )

    gt_overlay = overlay_mask(original, gt, (0, 255, 0))
    pred_overlay = overlay_mask(original, pred, (0, 0, 255))

    combined = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    combined[gt & ~pred] = (0, 255, 0)
    combined[pred & ~gt] = (0, 0, 255)
    combined[gt & pred] = (0, 255, 255)

    panels = [
        add_title(cv2.cvtColor(original, cv2.COLOR_GRAY2BGR), "Original X-ray"),
        add_title(gt_overlay, "Reference mask (green)"),
        add_title(pred_overlay, "Prediction (red)"),
        add_title(combined, "Green: missed | Red: extra | Yellow: overlap")
    ]

    top = cv2.hconcat(panels[:2])
    bottom = cv2.hconcat(panels[2:])
    output = cv2.vconcat([top, bottom])

    output_dir = "results/jsrt_diagnostics"
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir, f"{PATIENT_ID}_unet_diagnostic.png"
    )

    cv2.imwrite(output_path, output)
    print("\nSaved visual diagnostic:", output_path)


if __name__ == "__main__":
    main()
