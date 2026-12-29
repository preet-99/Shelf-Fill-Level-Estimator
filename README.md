# Shelf Fill-Level Estimator

A lightweight, non-AI computer vision tool built with **Python**, **OpenCV**, and **Streamlit** to estimate shelf fill levels from retail/rack images and export a CSV report.

## How It Works

1. Convert the input image to grayscale and apply Gaussian blur (`5x5`) to reduce minor texture noise.
2. Run Canny edge detection (`60, 160`) to extract structural/product edges.
3. Crop each configured shelf tier using relative ROI ratios (`SHELF_RATIOS`).
4. Compute edge density (`raw_edge_pct`), subtract an empty-rack noise baseline (`EMPTY_BASELINE_RATIO`), and normalize against `FULL_SPAN_RATIO` to get `fill_pct` (`0–100%`).
5. Assign status labels and draw bounding boxes:
   - `OK` (`>= 65%`) — green
   - `LOW` (`30%` to `64.9%`) — yellow/amber
   - `REFILL` (`< 30%`) — red
6. Save the annotated image and CSV report (`outputs/annotated.jpg`, `outputs/report.csv`).

## Project Structure

```text
opencv-projects/
├── app.py                 # CLI script for static shelf image processing
├── streamlit_app.py       # Upload-based Streamlit UI
├── data/
│   └── samples/           # Optional sample images
├── outputs/
│   ├── annotated.jpg      # Generated output image
│   └── report.csv         # Generated fill-level report
└── README.md


## Example Output

![Annotated retail shelf example](assets/example_output.jpg)

Sample 4-tier run using the default calibration (`EMPTY_BASELINE_RATIO = 4.69`, `FULL_SPAN_RATIO = 14.0`):

| Tier | Status | Notes |
| :--- | :--- | :--- |
| `Tier_1` | `OK` | `93.5%` fill estimate |
| `Tier_2`–`Tier_4` | `OK` | Detected inside configured ROI bands (minor label overlap on dense shelves) |