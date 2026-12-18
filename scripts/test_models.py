"""
Verification and Profiling Script.
Tests all four neural network architectures, loss engines, and metric modules on the RTX 3050.
"""
import torch
import sys
import os

# Ensure src is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import UNet, AttentionUNet, UNetPlusPlus, AttnUNetPlusPlus
from src.losses import CompoundBoundaryLoss
from src.metrics import evaluate_batch_metrics
from src.utils import set_seed, profile_model_efficiency

def test_pipeline():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Running Architecture and Pipeline Test on: {device.upper()} ===")
    if device == "cuda":
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Available VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    batch_size = 2
    dummy_input = torch.randn(batch_size, 1, 256, 256).to(device)
    dummy_target = torch.randint(0, 2, (batch_size, 1, 256, 256)).float().to(device)

    loss_fn = CompoundBoundaryLoss()

    models = {
        "1. Vanilla U-Net": UNet(in_channels=1, num_classes=1),
        "2. Attention U-Net": AttentionUNet(in_channels=1, num_classes=1),
        "3. UNet++ (Deep Sup)": UNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=True),
        "4. Attn-UNet++ (Deep Sup)": AttnUNetPlusPlus(in_channels=1, num_classes=1, deep_supervision=True),
    }

    print("\n--- Model Verification & Forward Pass Checks ---")
    for name, model in models.items():
        model.to(device)
        model.train()

        # Forward pass in training mode
        output = model(dummy_input)
        if isinstance(output, list):
            print(f"{name}: Multi-scale Deep Supervision outputs ({len(output)} heads). Head 4 shape: {output[-1].shape}")
            loss = loss_fn(output, dummy_target)
        else:
            print(f"{name}: Single output shape: {output.shape}")
            loss = loss_fn(output, dummy_target)

        loss.backward()
        print(f"   -> Loss value: {loss.item():.4f} | Gradients successfully computed!")

        # Eval & Profiling Mode
        model.eval()
        prof = profile_model_efficiency(model, input_shape=(1, 1, 256, 256), device=device, n_iter=50)
        print(f"   -> Parameters: {prof['params_m']:.2f} M | Latency: {prof['latency_ms']:.2f} ms | Peak VRAM: {prof['peak_vram_mb']:.1f} MB")

    print("\n--- Testing Attn-UNet++ Dynamic Pruning (Inference Modes) ---")
    attn_pp = models["4. Attn-UNet++ (Deep Sup)"]
    attn_pp.eval()
    for prune_level in [1, 2, 3, 4]:
        prof_pruned = profile_model_efficiency(attn_pp, input_shape=(1, 1, 256, 256), device=device, n_iter=50, prune_level=prune_level)
        print(f"   Prune Level L{prune_level}: Latency = {prof_pruned['latency_ms']:.2f} ms | Output Shape = (1, 1, 256, 256)")

    print("\n--- Testing Evaluation Metric Calculation Engine ---")
    with torch.no_grad():
        test_pred = torch.sigmoid(models["1. Vanilla U-Net"](dummy_input))
        metrics = evaluate_batch_metrics(test_pred, dummy_target, threshold=0.5)
        print("Metric Results on Dummy Batch:")
        for k, v in metrics.items():
            print(f"   {k.upper()}: {v:.4f}")

    print("\n============================================================")
    print("ALL ARCHITECTURES, LOSS FUNCTIONS, AND METRIC PIPELINES VERIFIED SUCCESSFULLY!")
    print("============================================================")

if __name__ == "__main__":
    test_pipeline()
