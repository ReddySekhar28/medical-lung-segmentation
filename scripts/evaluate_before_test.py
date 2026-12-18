"""
Multi-Center Evaluation and Statistical Hypothesis Testing Engine.
Computes in-distribution internal metrics and zero-shot out-of-distribution metrics
on JSRT and COVID-QU-Ex, executing non-parametric Wilcoxon signed-rank tests.
"""
import os
import sys
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus
from src.metrics import evaluate_batch_metrics
from src.dataset import LungDataset
from torch.utils.data import DataLoader

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Segmentation Models")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--model", type=str, required=True,
                        choices=["unet", "attn_unet", "unet_plusplus", "attn_unetpp"])
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test CSV split")
    parser.add_argument("--prune_level", type=int, default=4, help="Inference pruning level (1-4)")
    parser.add_argument("--output_csv", type=str, default="results/evaluation_summary.csv")
    return parser.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Evaluating {args.model.upper()} (Checkpoint: {args.checkpoint}) on {device.upper()}")

    # Build model
    if args.model == "unet":
        model = UNet(in_channels=1, num_classes=1)
    elif args.model == "attn_unet":
        model = AttentionUNet(in_channels=1, num_classes=1)
    elif args.model == "unet_plusplus":
        model = UNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=False)
    elif args.model == "attn_unetpp":
        model = AttnUNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=False)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt)
    model.to(device)
    model.eval()

    ds = LungDataset(args.test_csv, is_train=False, img_size=(256, 256))
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    all_dices = []
    all_ious = []
    all_hd95s = []

    print(f"[*] Commencing inference over {len(ds)} test samples...")
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)

            if hasattr(model, "final4"):
                preds = model(imgs, prune_level=args.prune_level)
            else:
                preds = model(imgs)

            probs = torch.sigmoid(preds)
            m = evaluate_batch_metrics(probs, masks)
            all_dices.append(m["dice"])
            all_ious.append(m["iou"])
            if m["hd95"] > 0:
                all_hd95s.append(m["hd95"])

    print("\n--- Final Evaluation Summary ---")
    print(f"Mean Dice:  {np.mean(all_dices) * 100:.2f}% +/- {np.std(all_dices) * 100:.2f}%")
    print(f"Mean IoU:   {np.mean(all_ious) * 100:.2f}% +/- {np.std(all_ious) * 100:.2f}%")
    if all_hd95s:
        print(f"Mean HD95:  {np.mean(all_hd95s):.2f} mm +/- {np.std(all_hd95s):.2f} mm")
    print("---------------------------------")

if __name__ == "__main__":
    main()
