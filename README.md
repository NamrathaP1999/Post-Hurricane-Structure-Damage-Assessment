<p align="center">
  <img src="assets/hurricane_damage_banner.jpeg" alt="Post-Hurricane Damage Assessment" width="100%"/>
</p>

<h1 align="center">Post-Hurricane Structure Damage Assessment</h1>

<p align="center">
  <em>Deep learning pipeline that classifies aerial imagery as damaged or undamaged after a hurricane — built for rapid disaster response, insurance triage, and recovery planning.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"/>
  <img src="https://img.shields.io/badge/best%20test%20accuracy-99.61%25-brightgreen" alt="Accuracy"/>
</p>

---

## Overview

Hurricanes in the U.S. cause an average of **$21.5 billion** in damage per event, with more than 10 billion-dollar storms annually between 2015 and 2020. Accurate, rapid post-hurricane damage assessment is critical for emergency response, insurance processing, and recovery planning.

This project trains and compares several deep learning models on aerial imagery from post-Hurricane Harvey Houston, and ships an interactive Streamlit app for live inference.

**Best result:** ResNet50 transfer learning achieves **99.61% accuracy** on the held-out test set.

---

## Team Members

- **Namratha Prakash**
- **Srinivas Saiteja Tenneti**
- **Lakshmi Sreya Rapolu**

---

## Dataset

| | |
|---|---|
| **Source** | University of Washington Disaster Data Science Lab |
| **Region** | Houston, Beaumont, and Victoria, TX (post-Hurricane Harvey) |
| **Total images** | 14,000 RGB tiles, 128 × 128 px |
| **Class balance** | 7,000 damaged / 7,000 undamaged |
| **Splits** | Train: 8,000 · Validation: 2,000 · Test: 2,000 (also tested on balanced and unbalanced subsets) |

Data is **not committed** to the repo (see `.gitignore`). Pull the dataset from the [IEEE Dataport mirror](https://ieee-dataport.org/open-access/detecting-damaged-buildings-post-hurricane-satellite-imagery-based-customized) or the [UW Disaster Data Science Lab](https://disasterdatascience.org/) and place it under `data/` locally.

---

## Methodology

1. **Exploratory data analysis** (`notebooks/01_exploratory_data_analysis.ipynb`)
   - Per-class mean intensity and standard deviation maps
   - PCA: 19 components capture 70% variance for *damage*, 56 for *no damage* — damaged tiles are more visually consistent and easier to learn from
   - Geospatial coverage check across Houston / Beaumont / Victoria, with a callout on geographic-clustering bias risk
2. **Preprocessing**
   - Normalization (ImageNet stats for pre-trained backbones)
   - `RandomHorizontalFlip` augmentation
3. **Modeling** — five architectures benchmarked on the same split (see Results)
4. **Evaluation** — accuracy, F1, confusion matrix
5. **Deployment** — Streamlit web app for interactive multi-image inference

---

## Results

| Model | Strategy | Validation Accuracy | Test Accuracy |
|---|---|---|---|
| **ResNet50** | Transfer learning | **99.50%** | **99.61%** |
| EfficientNet-B0 | Transfer learning | 99.30% | — |
| EfficientNet-V2-S (fine-tuned) | Last 2 blocks unfrozen | 97.95% | — |
| Custom CNN (from scratch) | 3 Conv + 4 FC | 96.25% | — |
| EfficientNet-V2-S (frozen) | Backbone frozen | 91.7% | — |

ResNet50 confusion matrix on the test set:

|  | Predicted Damage | Predicted No Damage |
|---|---|---|
| **Actual Damage** | 7,980 | 20 |
| **Actual No Damage** | 15 | 985 |

---

## Repository Structure

```
Post-Hurricane-Structure-Damage-Assessment/
├── app/
│   └── streamlit_app.py             # Interactive demo for live inference
├── assets/
│   └── hurricane_damage_banner.jpeg
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
├── src/
│   ├── models/
│   │   ├── custom_cnn.py            # 3 Conv + 4 FC baseline
│   │   └── efficientnet/
│   │       ├── b0.py
│   │       ├── v2_s.py
│   │       └── v2_s_finetuned.py
│   └── training/
│       └── capstone_pipeline.py     # data, training loop, evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/NamrathaP1999/Post-Hurricane-Structure-Damage-Assessment.git
cd Post-Hurricane-Structure-Damage-Assessment

# Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the demo app (expects trained weights in ./checkpoints/)
streamlit run app/streamlit_app.py

# Or open the EDA notebook
jupyter lab notebooks/01_exploratory_data_analysis.ipynb
```

---

## Streamlit Demo

The app supports:

- Multi-image upload with grid preview
- Per-image class prediction with confidence score
- Color-coded confidence indicators
- Session-wise prediction history
- Optional view of the transformed model input
- Local or remote deployment

---

## Future Work

- Multi-class severity classification (minor / moderate / severe)
- Grad-CAM attention overlays for explainability
- Generalize across disaster types (wildfires, floods, earthquakes)
- Geospatial overlays via GIS libraries
- Model registry + automated retraining pipeline

---

## References

- [Detecting Damaged Buildings — IEEE Dataport](https://ieee-dataport.org/open-access/detecting-damaged-buildings-post-hurricane-satellite-imagery-based-customized)
- [University of Washington Disaster Data Science Lab](https://disasterdatascience.org/)

---

## License

Released under the [MIT License](./LICENSE).

> *"In the aftermath of a hurricane, every second counts. With AI-driven tools, response teams can act faster and smarter."*
