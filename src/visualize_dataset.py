
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"

# Start with Montgomery
image_path = DATA / "montgomery" / "CXR_png" / "MCUCXR_0001_0.png"
mask_path = DATA / "montgomery" / "masks" / "MCUCXR_0001_0.png"

# Read image and mask
image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise FileNotFoundError("Image or mask could not be loaded.")

# Convert mask into binary format
binary_mask = (mask > 0).astype(np.uint8)

# Create a colored overlay
image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
overlay = image_rgb.copy()

# Green indicates annotated lung regions
overlay[binary_mask == 1] = [0, 255, 0]

# Blend original image and mask
result = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)

# Display
plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Chest X-ray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(binary_mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(result)
plt.title("Lung Segmentation Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()
