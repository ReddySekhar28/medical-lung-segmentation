
import re
from pathlib import Path
from PIL import Image, ImageDraw

IMAGE_DIR = Path("data/raw/jsrt/images")
PFS_DIR = Path("data/raw/jsrt/points_download/points")
OUTPUT_DIR = Path("results/jsrt_pfs_alignment_v2")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

case_ids = [
    "JPCLN001",
    "JPCLN062",
    "JPCLN124",
    "JPCNN032",
    "JPCNN093",
]

def extract_contours(pfs_path):
    content = pfs_path.read_text(encoding="utf-8", errors="replace")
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
        raise ValueError(f"Missing contours: {pfs_path.name}")

    return contours


overlays = []

for case_id in case_ids:
    image_path = IMAGE_DIR / f"{case_id}.jpg"
    pfs_path = PFS_DIR / f"{case_id}.pfs"

    if not image_path.exists() or not pfs_path.exists():
        print("MISSING:", case_id)
        continue

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    contours = extract_contours(pfs_path)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    colors = {
        "right lung": (255, 60, 60, 90),
        "left lung": (30, 220, 100, 90),
    }

    for label, points in contours.items():
        scaled = [
            (round(x * width / 1024), round(y * height / 1024))
            for x, y in points
        ]

        if len(scaled) < 3:
            raise ValueError(f"Insufficient points: {case_id}, {label}")

        draw.polygon(scaled, fill=colors[label])
        draw.line(
            scaled + [scaled[0]],
            fill=colors[label][:3] + (255,),
            width=2,
        )

    result = Image.alpha_composite(image.convert("RGBA"), overlay)
    result = result.convert("RGB")

    output_path = OUTPUT_DIR / f"{case_id}_overlay.png"
    result.save(output_path)
    overlays.append((case_id, result))

    print(
        f"{case_id}: right={len(contours['right lung'])}, "
        f"left={len(contours['left lung'])}, saved={output_path}"
    )

if len(overlays) != 5:
    raise RuntimeError(f"Expected 5 overlays, generated {len(overlays)}")

# Create a single contact sheet for inspection.
cell_width, cell_height = 512, 290
sheet = Image.new("RGB", (cell_width * 2, cell_height * 3), "white")
draw = ImageDraw.Draw(sheet)

for index, (case_id, image) in enumerate(overlays):
    image = image.resize((512, 256))
    x = (index % 2) * cell_width
    y = (index // 2) * cell_height

    sheet.paste(image, (x, y + 30))
    draw.text((x + 8, y + 8), case_id, fill="black")

contact_path = OUTPUT_DIR / "five_case_contact_sheet.png"
sheet.save(contact_path)

print("\nContact sheet saved:", contact_path)
