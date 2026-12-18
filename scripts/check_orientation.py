
import cv2
import numpy as np
import pandas as pd

df = pd.read_csv("data/splits/jsrt_external_pfs.csv")

for _, row in df.head(10).iterrows():
    image = cv2.imread(row["image_path"], 0)
    mask = cv2.imread(row["mask_path"], 0)

    image = cv2.resize(image, (256, 256))
    mask = cv2.resize(
        mask, (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    # Foreground mask in each half
    left = mask[:, :128] > 127
    right = mask[:, 128:] > 127

    # Foreground bounding boxes
    ys_l, xs_l = np.where(left)
    ys_r, xs_r = np.where(right)

    print(f"\n{row['patient_id']}")
    print("Viewer-left mask pixels:", int(left.sum()))
    print("Viewer-right mask pixels:", int(right.sum()))

    if len(xs_l) and len(xs_r):
        print(
            "Left bbox:",
            (int(xs_l.min()), int(ys_l.min()),
             int(xs_l.max()), int(ys_l.max()))
        )
        print(
            "Right bbox:",
            (int(xs_r.min() + 128), int(ys_r.min()),
             int(xs_r.max() + 128), int(ys_r.max()))
        )
