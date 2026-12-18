
import pydicom
import cv2
import numpy as np
from PIL import Image

DICOM_PATH = (
    "data/raw/jsrt_original_dicom/"
    "Nodule154images/JPCLN001.dcm"
)

JPEG_PATH = "data/raw/jsrt/images/JPCLN001.jpg"

# Load original DICOM and existing JPEG.
dicom = pydicom.dcmread(DICOM_PATH)
original = dicom.pixel_array.astype(np.float32)

jpeg = np.array(
    Image.open(JPEG_PATH).convert("L"),
    dtype=np.float32
)

# Apply the DICOM window settings.
center = float(dicom.WindowCenter)
width = float(dicom.WindowWidth)

lower = center - width / 2
upper = center + width / 2

windowed = np.clip(
    (original - lower) / (upper - lower) * 255,
    0,
    255
)

print("=" * 65)
print("JSRT ORIGINAL DICOM VS EXISTING JPEG")
print("=" * 65)

print(f"DICOM shape: {original.shape}")
print(f"JPEG shape: {jpeg.shape}")
print(f"Window range: {lower} to {upper}")

print("\nRESIZING COMPARISON")

methods = [
    (cv2.INTER_AREA, "AREA"),
    (cv2.INTER_LINEAR, "LINEAR"),
    (cv2.INTER_CUBIC, "CUBIC"),
    (cv2.INTER_NEAREST, "NEAREST"),
]

for method, name in methods:
    resized = cv2.resize(
        windowed,
        (256, 256),
        interpolation=method
    )

    mae = np.mean(np.abs(resized - jpeg))
    correlation = np.corrcoef(
        resized.ravel(),
        jpeg.ravel()
    )[0, 1]

    print(
        f"{name:10s} | "
        f"MAE: {mae:.4f} | "
        f"Correlation: {correlation:.6f}"
    )

print("\nComparison completed. No files were modified.")
