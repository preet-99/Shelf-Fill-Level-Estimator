import csv
import os
import cv2
import numpy as np

IMAGE_PATH = "data/samples/half-2.jpg"
OUT_IMG = "outputs/annotated.jpg"
OUT_CSV = "outputs/report.csv"

SHELF_RATIOS = [
    ("Tier_1", 0.13, 0.21, 0.84, 0.14),
    ("Tier_2", 0.13, 0.39, 0.84, 0.14),
    ("Tier_3", 0.13, 0.57, 0.84, 0.14),
    ("Tier_4", 0.13, 0.75, 0.84, 0.13),
]

EMPTY_BASELINE_RATIO = 4.69

FULL_SPAN_RATIO = 14.0

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Image nahi mili: {IMAGE_PATH}")

os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

h_img, w_img = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 60, 160)

rows = []

for name, xf, yf, wf, hf in SHELF_RATIOS:
    x1 = max(0, int(w_img * xf))
    y1 = max(0, int(h_img * yf))
    x2 = min(w_img, int(w_img * (xf + wf)))
    y2 = min(h_img, int(h_img * (yf + hf)))

    roi_edges = edges[y1:y2, x1:x2]
    if roi_edges.size == 0:
        continue

    raw_ratio = (np.count_nonzero(roi_edges) / roi_edges.size) * 100.0
    adjusted = max(0.0, raw_ratio - EMPTY_BASELINE_RATIO)
    fill_pct = round(min(100.0, (adjusted / FULL_SPAN_RATIO) * 100.0), 1)

    if fill_pct >= 65:
        status, color = "OK", (0, 200, 0)
    elif fill_pct >= 30:
        status, color = "LOW", (0, 215, 255)
    else:
        status, color = "REFILL", (0, 0, 255)

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img,
        f"{name}: {fill_pct}% ({status})",
        (x1 + 6, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    rows.append([name, round(raw_ratio, 2), fill_pct, status])
    print(f"{name}: raw_edge={raw_ratio:.2f}% -> fill={fill_pct}% ({status})")

cv2.imwrite(OUT_IMG, img)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["shelf", "raw_edge_pct", "fill_pct", "status"])
    writer.writerows(rows)

print("Saved:", OUT_IMG, "and", OUT_CSV)
