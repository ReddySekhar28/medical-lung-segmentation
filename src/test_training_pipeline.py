
import torch
from scripts.train import build_model, DeepSupervisionLoss

device = "cuda" if torch.cuda.is_available() else "cpu"

models = [
    "unet",
    "attn_unet",
    "unet_plusplus",
    "attn_unetpp"
]

loss_fn = DeepSupervisionLoss()

print("Device:", device, flush=True)

for name in models:
    print(f"\nTesting {name}...", flush=True)

    model = build_model(name, deep_supervision=True).to(device)
    model.train()

    images = torch.randn(2, 1, 256, 256, device=device)
    masks = torch.randint(
        0, 2, (2, 1, 256, 256), device=device
    ).float()

    model.zero_grad(set_to_none=True)

    predictions = model(images)
    loss = loss_fn(predictions, masks)
    loss.backward()

    print("Output type:", type(predictions).__name__)

    if isinstance(predictions, (list, tuple)):
        print("Output heads:", len(predictions))

    print("Loss:", round(loss.item(), 5))
    print("Backward: PASS")

    del model, images, masks, predictions, loss
    torch.cuda.empty_cache()

print("\nALL MODEL TESTS COMPLETED.", flush=True)
