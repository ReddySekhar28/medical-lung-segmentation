Skip to content








visualize_v4_boundary_localization_v4.py

Open



from pathlib import Path
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label


# ============================================================
# V4 BOUNDARY-LOCALIZATION VISUALIZATION
# Uses the detector and pairing logic from analyze_jsrt_stroke_pairing_v4.py.
# Ground-truth masks are used ONLY after detection, for visualization.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INTERNAL_MANIFEST = ROOT / "data" / "splits" / "test_internal_split.csv"
JSRT_MANIFEST = ROOT / "data" / "splits" / "jsrt_external_pfs.csv"

LOCALIZATION_CSV = (
    ROOT / "results" / "jsrt_diagnostics" / "v4_boundary_localization"
    / "boundary_localization_per_image.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "jsrt_diagnostics"
    / "v4_boundary_visualization_v4"
)

SIGMAS = [1.0, 1.5]
HIGH_PERCENTILE = 97.5
LOW_PERCENTILE = 90.0
BORDER = 8

PROFILE_RADIUS = 4
PROFILE_PROMINENCE = 8.0

PAIR_MIN_DISTANCE = 1.0
PAIR_MAX_DISTANCE = 4.0
MAX_ANGLE_DIFFERENCE = 30.0

MIN_COMPONENT_AREA = 3

EXPECTED_JPCLN001 = {
    "hysteresis_candidates": 2242,
    "dark_profile_candidates": 1300,
    "bright_profile_candidates": 817,
    "accepted_one_to_one_pairs": 345,
}


def resolve_path(value):
    path = Path(str(value).replace("\\", os.sep))
    if path.is_absolute():
        return path
    return ROOT / path


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.shape != (256, 256):
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if mask.shape != (256, 256):
        mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def make_boundary_band(mask):
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = mask.astype(np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=3) > 0
    eroded = cv2.erode(binary, kernel, iterations=3) > 0
    return dilated & ~eroded


def bilinear_sample(array, x, y):
    """Same bilinear profile sampling used by the original V4 script."""
    height, width = array.shape

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    x0 = max(x0, 0)
    y0 = max(y0, 0)
