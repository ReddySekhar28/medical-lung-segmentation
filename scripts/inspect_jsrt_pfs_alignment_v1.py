
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Original files: read-only
image_path = Path("data/raw/jsrt/images/JPCLN001.jpg")
pfs_path = Path("data/raw/jsrt/points_download/points/JPCLN001.pfs")

# New diagnostic output
output_dir = Path("results/jsrt_pfs_alignment_v1")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "JPCLN001_pfs_overlay.png"

# Load the original image
image = Image.open(image_path).convert("RGB")
width, height = image.size

# Read PFS annotations
content = pfs_path.read_text(encoding="utf-8", errors="replace")

# Extract only the two lung contour blocks
blocks = re.finditer(
    r"\{\s*\[Label=([^\]]+)\](.*?)\n\}",
    content,
    re.S,
)

contours = {}

for match in blocks:
    label = match.group(1).strip()

    if label not in ("right lung", "left lung"):
        continue

    points = [
        (float(x), float(y))
        for x, y in re.findall(
            r"\{\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\}",
            match.group(2),
        )
    ]

    contours[label] = points

if set(contours) != {"right lung", "left lung"}:
    raise RuntimeError("Both lung contours were not found.")

# PFS coordinate range is approximately 1024 x 1024.
# This is a provisional scale conversion for visual inspection only.
scale_x = width / 1024
scale_y = height / 1024

overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)

colors = {
    "right lung": (255, 60, 60, 100),
    "left lung": (30, 220, 100, 100),
}

for label, points in contours.items():
    scaled = [
        (round(x * scale_x), round(y * scale_y))
        for x, y in points
    ]

    if len(scaled) < 3:
        raise RuntimeError(f"Insufficient points for {label}")

    draw.polygon(scaled, fill=colors[label])

    outline_color = colors[label][:3] + (255,)
    draw.line(scaled + [scaled[0]], fill=outline_color, width=2)

result = Image.alpha_composite(image.convert("RGBA"), overlay)
result.convert("RGB").save(output_path)

print("Original image size:", image.size)
print("Right lung contour points:", len(contours["right lung"]))
print("Left lung contour points:", len(contours["left lung"]))
print("Provisional scale:", scale_x, scale_y)
print("Diagnostic overlay saved:", output_path)
