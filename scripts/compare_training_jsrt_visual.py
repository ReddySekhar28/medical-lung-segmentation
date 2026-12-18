
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load manifests
train_df = pd.read_csv("data/splits/train_split.csv")
jsrt_df = pd.read_csv("data/splits/jsrt_external_pfs.csv")

# Select one training sample and JPCLN001
train_row = train_df.iloc[0]
jsrt_row = jsrt_df[
    jsrt_df["patient_id"] == "JPCLN001"
].iloc[0]


def load_sample(row):
    image = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)

    image = cv2.resize(image, (256, 256))
    mask = cv2.resize(
        mask,
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay[mask > 127] = (
        overlay[mask > 127] * 0.5
        + np.array([0, 255, 0]) * 0.5
    ).astype(np.uint8)

    return image, mask, overlay


train_image, train_mask, train_overlay = load_sample(train_row)
jsrt_image, jsrt_mask, jsrt_overlay = load_sample(jsrt_row)

fig, axes = plt.subplots(2, 3, figsize=(14, 9))

samples = [
    (train_image, "Training X-ray"),
    (train_mask, "Training ground truth"),
    (train_overlay, "Training overlay"),
    (jsrt_image, "JSRT X-ray"),
    (jsrt_mask, "JSRT ground truth"),
    (jsrt_overlay, "JSRT overlay"),
]

for ax, (image, title) in zip(axes.flat, samples):
    if len(image.shape) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

output = "results/jsrt_diagnostics/training_vs_jsrt.png"
plt.savefig(output, dpi=150)
plt.show()

print("Training patient:", train_row["patient_id"])
print("JSRT patient:", jsrt_row["patient_id"])
print("Saved comparison:", output)
