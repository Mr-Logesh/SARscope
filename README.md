# SARscope — Satellite Image Segmentation & Change Detection

A Streamlit web app for analyzing satellite imagery using deep learning. Performs **semantic segmentation** (classifying each pixel into 6 land-cover classes) and **pixel-wise change detection** between "before" and "after" satellite images.

---

## Features

- **Semantic Segmentation** — DeepLabV3 (ResNet-50 backbone) trained to classify pixels into 6 classes:
  - Building, Land, Road, Vegetation, Water, Unlabeled
- **Change Detection** — upload a "before" and "after" image; the app highlights changed pixels in red and reports the percentage area changed
- **Auto-masking of overlay artifacts** — strips white text/arrows that satellite providers commonly burn into images
- **Downloadable change maps** as PNG
- **Class distribution charts** for segmentation results
- Simple session-based login (default credentials in `app.py`)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the trained model file in the project root
#    best_model.pth (~161 MB) — see "Model" section below

# 3. Run the Streamlit app
streamlit run app.py

# 4. Open http://localhost:8501 in a browser
#    Default login: admin / admin123  (change in app.py for production use)
```

## Project Structure

```
SARscope/
├── README.md              # This file
├── app.py                 # Streamlit application (segmentation + change detection)
├── requirements.txt       # Python dependencies
├── .gitignore
├── best_model.pth         # Trained DeepLabV3 weights (~161 MB, NOT in repo)
└── imagestoput/           # Sample satellite images for testing
```

## Model

The trained checkpoint `best_model.pth` (~161 MB) is **not included** in this repository because it exceeds GitHub's 100 MB file size limit. To run the app you need to either:

- **Train your own** — fine-tune `torchvision.models.segmentation.deeplabv3_resnet50` on a labelled satellite-imagery dataset (e.g., the Roboflow [HRSID_OPENSSDD](https://universe.roboflow.com/) dataset), with the final classifier replaced by a 6-class `Conv2d(256, 6, 1)` head, or
- Contact the author for the trained checkpoint.

## How It Works

**Segmentation pipeline:**
1. Image is resized to 256×256 and normalized with ImageNet mean/std
2. Passed through DeepLabV3-ResNet50 with a 6-channel classifier head
3. `argmax` over class dimension → per-pixel class predictions
4. Predictions are colorized using a fixed palette and displayed alongside a class-distribution bar chart

**Change detection pipeline:**
1. Both images are converted to grayscale after stripping bright overlays
2. Absolute pixel-wise difference computed
3. Thresholded by user-selected sensitivity (5–50)
4. Changed pixels overlaid in red on the "after" image
5. Summary statistics (% changed area) reported and the change map is downloadable

## Tech Stack

- **PyTorch** + **torchvision** — DeepLabV3-ResNet50 segmentation backbone
- **Streamlit** — web UI
- **Albumentations** — image preprocessing pipeline
- **OpenCV** — change detection and mask operations
- **Pillow** — image I/O
- **NumPy / Pandas** — array ops and tabular display

## License

Personal portfolio / educational project.
