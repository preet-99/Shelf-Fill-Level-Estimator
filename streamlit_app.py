import csv
import os
import cv2
import numpy as np
import streamlit as st

OUT_IMG = "outputs/annotated.jpg"
OUT_CSV = "outputs/report.csv"

SHELF_RATIOS = [
    ("Tier_1", 0.13, 0.21, 0.84, 0.14),
    ("Tier_2", 0.13, 0.39, 0.84, 0.14),
    ("Tier_3", 0.13, 0.57, 0.84, 0.14),
    ("Tier_4", 0.13, 0.75, 0.84, 0.13),
]

st.set_page_config(page_title="Shelf Fill Estimator", layout="wide")
st.title("Shelf Fill-Level Estimator")

uploaded = st.file_uploader("Upload shelf image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Pehle ek shelf image upload karo.")
    st.stop()

with st.sidebar:
    st.header("Calibration")
    empty_baseline = st.number_input("EMPTY_BASELINE_RATIO", value=4.69, step=0.1)
    full_span = st.number_input("FULL_SPAN_RATIO", value=14.0, step=0.5)

file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if img is None:
    st.error("Image decode nahi hui, doosri file try karo.")
    st.stop()

os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

h_img, w_img = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 60, 160)

annotated = img.copy()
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
    adjusted = max(0.0, raw_ratio - empty_baseline)
    fill_pct = round(min(100.0, (adjusted / max(0.1, full_span)) * 100.0), 1)

    if fill_pct >= 65:
        status, color = "OK", (0, 200, 0)
    elif fill_pct >= 30:
        status, color = "LOW", (0, 215, 255)
    else:
        status, color = "REFILL", (0, 0, 255)

    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    text_y = y1 + 20 if y1 < 28 else y1 - 8
    cv2.putText(
        annotated,
        f"{name}: {fill_pct}% ({status})",
        (x1 + 6, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    rows.append({"shelf": name, "raw_edge_pct": round(raw_ratio, 2), "fill_pct": fill_pct, "status": status})

cv2.imwrite(OUT_IMG, annotated)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["shelf", "raw_edge_pct", "fill_pct", "status"])
    for r in rows:
        writer.writerow([r["shelf"], r["raw_edge_pct"], r["fill_pct"], r["status"]])

col1, col2 = st.columns([2, 1])

with col1:
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated Output", use_container_width=True)

with col2:
    st.subheader("Report")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    with open(OUT_CSV, "rb") as f:
        st.download_button("Download report.csv", data=f.read(), file_name="report.csv", mime="text/csv")
