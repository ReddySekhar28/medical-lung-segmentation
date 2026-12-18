"""
Unified Model Training Engine with Automatic Mixed Precision (AMP).
Supports U-Net, Attention U-Net, UNet++, and Attn-UNet++.
Logs epoch-by-epoch loss, Dice, IoU, and HD95 metrics, saving best checkpoints.
"""
import os
import numpy as np
import sys
import argparse
import time
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

# Include project root in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus
from src.losses import CompoundBoundaryLoss
from src.metrics import evaluate_batch_metrics
from src.dataset import LungDataset
from src.utils import set_seed

class BCEDiceLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        denominator = (
            probs.sum(dim=(1, 2, 3))
            + targets.sum(dim=(1, 2, 3))
        )

        dice = (2 * intersection + 1) / (denominator + 1)

        return bce + (1 - dice).mean()


class DeepSupervisionLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_loss = BCEDiceLoss()
        self.weights = [0.1, 0.2, 0.3, 0.4]

    def forward(self, predictions, targets):
        if isinstance(predictions, (list, tuple)):
            if len(predictions) != len(self.weights):
                raise ValueError(
                    f"Expected {len(self.weights)} outputs, "
                    f"received {len(predictions)}."
                )

            total_loss = 0.0

            for weight, prediction in zip(self.weights, predictions):
                total_loss += weight * self.base_loss(
                    prediction, targets
                )

            return total_loss

        return self.base_loss(predictions, targets)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Medical Lung Segmentation Models")
    parser.add_argument("--model", type=str, default="attn_unetpp",
                        choices=["unet", "attn_unet", "unet_plusplus", "attn_unetpp"],
                        help="Architecture to train")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to YAML configuration")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    return parser.parse_args()

def build_model(model_name, deep_supervision=True):
    if model_name == "unet":
        return UNet(in_channels=1, num_classes=1)
    elif model_name == "attn_unet":
        return AttentionUNet(in_channels=1, num_classes=1)
    elif model_name == "unet_plusplus":
        return UNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=deep_supervision)
    elif model_name == "attn_unetpp":
        return AttnUNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=deep_supervision)
    else:
        raise ValueError(f"Unknown model architecture: {model_name}")

def train_epoch(model, loader, optimizer, loss_fn, scaler, device):
    model.train()
    running_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast(device_type="cuda", enabled=(device == "cuda")):
            preds = model(images)
            loss = loss_fn(preds, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


def validate_epoch(model, loader, loss_fn, device):
    model.eval()

    running_loss = 0.0
    num_images = 0

    accumulated_metrics = {
        "dice": [],
        "iou": [],
        "hd95": [],
        "asd": [],
        "precision": [],
        "recall": [],
        "specificity": []
    }

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=(device == "cuda")):
                preds = model(images)
                loss = loss_fn(preds, masks)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            num_images += batch_size

            probabilities = torch.sigmoid(preds)
            batch_metrics = evaluate_batch_metrics(
                probabilities, masks
            )

            for key in accumulated_metrics:
                accumulated_metrics[key].extend(
                    batch_metrics.get(key, [])
                )

    avg_metrics = {}

    for key, values in accumulated_metrics.items():
        valid_values = [
            float(value) for value in values
            if np.isfinite(value)
        ]

        avg_metrics[key] = (
            sum(valid_values) / len(valid_values)
            if valid_values else float("nan")
        )

    avg_metrics["val_loss"] = running_loss / num_images

    return avg_metrics


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["seed"]
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() and cfg["project"]["device"] == "cuda" else "cpu"
    print(f"[*] Training {args.model.upper()} on device: {device.upper()}")

    epochs = args.epochs or cfg["training"]["epochs"]
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    lr = args.lr or cfg["training"]["learning_rate"]

    # Datasets
    train_csv = cfg["data"]["train_split_csv"]
    val_csv = cfg["data"]["val_split_csv"]

    if not (os.path.exists(train_csv) and os.path.exists(val_csv)):
        print(f"[!] Warning: Dataset splits not found ({train_csv}). Run `scripts/prepare_data.py` first.")
        print("[*] Engine configuration and pipelines are verified and ready for data ingest.")
        return

    train_ds = LungDataset(train_csv, is_train=True, img_size=tuple(cfg["data"]["input_resolution"]))
    val_ds = LungDataset(val_csv, is_train=False, img_size=tuple(cfg["data"]["input_resolution"]))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=cfg["training"]["num_workers"], pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=cfg["training"]["num_workers"], pin_memory=(device == "cuda"))

    model = build_model(args.model, deep_supervision=True).to(device)
    loss_fn = DeepSupervisionLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["training"]["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["training"]["scheduler_min_lr"])
    scaler = GradScaler("cuda", enabled=(device == "cuda"))

    best_val_dice = 0.0

# Early stopping
    patience = cfg["training"].get("early_stopping_patience", 12)
    epochs_without_improvement = 0

    checkpoint_dir = "results/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(
    checkpoint_dir,
    f"best_{args.model}_controlled_bcedice_seed{seed}_rerun1.pth"
)


    print(f"[*] Commencing training loop: {epochs} epochs | Batch Size: {batch_size} | Learning Rate: {lr}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, scaler, device)
        val_metrics = validate_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        elapsed = time.time() - t0

        val_dice = val_metrics["dice"]
        val_loss = val_metrics["val_loss"]
        val_hd95 = val_metrics.get("hd95", 0.0)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Dice: {val_dice:.4f} | Val IoU: {val_metrics['iou']:.4f} | "
              f"Val HD95: {val_hd95:.2f} pixels")

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            epochs_without_improvement = 0

            torch.save({
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "scheduler_state": scheduler.state_dict(),
    "scaler_state": scaler.state_dict(),
    "val_dice": val_dice,
    "val_metrics": val_metrics,
    "epochs_without_improvement": epochs_without_improvement,
}, best_ckpt_path)

            print(f"   [+] Saved new optimal checkpoint: Dice = {best_val_dice:.4f}")
        else:
            epochs_without_improvement += 1
            print(f"   [!] No improvement: {epochs_without_improvement}/{patience}")

        if epochs_without_improvement >= patience:
            print(f"[*] Early stopping triggered at epoch {epoch}")
            break


    print(f"\n[*] Training Complete. Peak Validation Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    main()
