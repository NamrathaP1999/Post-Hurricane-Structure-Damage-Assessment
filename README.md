<p align="center">
  <img src="assets/hurricane_damage_banner.jpeg" alt="Post-Hurricane Damage Assessment" width="100%"/>
</p>

<h1 align="center">Post-Hurricane Structure Damage Assessment</h1>

<p align="center">
  <em>An end-to-end deep learning pipeline that classifies aerial imagery as damaged or undamaged after a hurricane, built to support rapid disaster response, insurance triage, and recovery planning.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Jupyter-notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/License-MIT-1F2937?style=flat-square" alt="License: MIT"/>
  <img src="https://img.shields.io/badge/Test%20Accuracy-99.61%25-10B981?style=flat-square" alt="Accuracy"/>
</p>

---

## Summary

Hurricanes in the United States cause an average of **$21.5B** in damage per event, with more than ten billion-dollar storms annually between 2015 and 2020. Accurate and rapid post-hurricane damage assessment is critical for emergency response, insurance processing, and recovery planning.

This project trains and compares five deep-learning models on ~14,000 post-Hurricane Harvey aerial tiles, and ships a Streamlit application for live inference.

**Best result:** a fine-tuned **ResNet50** reaches **99.61% accuracy** on the held-out test set.

---

## Architecture

```mermaid
flowchart LR
    A[Raw aerial tiles<br/>128x128 RGB] --> B[Preprocessing<br/>resize, normalize,<br/>augment]
    B --> C{Model zoo}
    C --> D[Custom CNN<br/>3 Conv + 4 FC]
    C --> E[EfficientNet-B0]
    C --> F[EfficientNet-V2-S<br/>frozen and fine-tuned]
    C --> G[ResNet50<br/>transfer learning]
    D --> H[Evaluation harness<br/>accuracy, F1, confusion matrix]
    E --> H
    F --> H
    G --> H
    H --> I[Best model<br/>ResNet50 99.61%]
    I --> J[Streamlit app<br/>live inference]
```

---

## My Contributions

My specific work on this project:

- Designed and implemented the **end-to-end training pipeline** in PyTorch: dataset loaders with `RandomHorizontalFlip` augmentation, ImageNet-style normalization, training loop, and a reusable evaluation harness that reports accuracy, per-class F1, and the confusion matrix.
- Owned the **EfficientNet track** — wrote the training and inference code for `EfficientNet-B0`, `EfficientNet-V2-S` (fully frozen backbone), and `EfficientNet-V2-S` with the last two blocks unfrozen — and produced the ablation comparing them against the ResNet50 baseline.
- Ran the **exploratory data analysis** covering per-class mean intensity maps, pixel-wise standard deviation, PCA dimensionality estimates, raw-intensity distributions, and the geospatial distribution check across Houston / Beaumont / Victoria that surfaced the geographic-clustering bias risk.
- Built the **Streamlit inference application** — multi-image upload, per-image predictions with confidence scoring, session-wise history, and an optional view of the transformed model input.
- Led the **reproducibility story** — project layout (`src/`, `notebooks/`, `app/`, `assets/`), `requirements.txt`, MIT license, Ruff-based CI, and Dependabot configuration.

---

## Dataset

| | |
|---|---|
| **Source** | University of Washington Disaster Data Science Lab |
| **Region** | Houston, Beaumont, and Victoria, TX (post-Hurricane Harvey) |
| **Total images** | 14,000 RGB aerial tiles, 128 x 128 px |
| **Class balance** | 7,000 damaged / 7,000 undamaged |
| **Splits** | Train 8,000 / Validation 2,000 / Test 2,000 (also evaluated on balanced and unbalanced test subsets) |

Data is **not committed** to the repository. Pull the dataset from the [IEEE Dataport mirror](https://ieee-dataport.org/open-access/detecting-damaged-buildings-post-hurricane-satellite-imagery-based-customized) or the [UW Disaster Data Science Lab](https://disasterdatascience.org/) and place it under `data/` locally.

---

## Methodology

1. **Exploratory analysis** (`notebooks/01_exploratory_data_analysis.ipynb`)
   - Per-class mean intensity and standard-deviation maps
   - PCA dimensionality: 19 components explain 70% variance for *damage*, 56 for *no damage* — damaged tiles are visually more self-similar and therefore easier for a classifier to separate
   - Geospatial coverage check across Houston / Beaumont / Victoria, surfacing geographic-bias risk
2. **Preprocessing**
   - ImageNet-style normalization for pre-trained backbones
   - `RandomHorizontalFlip` augmentation
3. **Modeling** — five architectures benchmarked on the same splits (see Results)
4. **Evaluation** — accuracy, F1, confusion matrix, per-class recall
5. **Deployment** — Streamlit app for interactive multi-image inference

---

## Results

| Model | Strategy | Validation | Test |
|---|---|---|---|
| **ResNet50** | Transfer learning | **99.50%** | **99.61%** |
| EfficientNet-B0 | Transfer learning | 99.30% | — |
| EfficientNet-V2-S (fine-tuned) | Last two blocks unfrozen | 97.95% | — |
| Custom CNN (from scratch) | 3 Conv + 4 FC | 96.25% | — |
| EfficientNet-V2-S (frozen) | Backbone frozen | 91.70% | — |

ResNet50 confusion matrix on the test set:

|  | Predicted Damage | Predicted No Damage |
|---|---|---|
| **Actual Damage** | 7,980 | 20 |
| **Actual No Damage** | 15 | 985 |

---

## Repository Structure

```
Post-Hurricane-Structure-Damage-Assessment/
|-- .github/
|   |-- workflows/lint.yml
|   `-- dependabot.yml
|-- app/
|   `-- streamlit_app.py
|-- assets/
|   `-- hurricane_damage_banner.jpeg
|-- notebooks/
|   `-- 01_exploratory_data_analysis.ipynb
|-- src/
|   |-- models/
|   |   |-- custom_cnn.py
|   |   `-- efficientnet/
|   |       |-- b0.py
|   |       |-- v2_s.py
|   |       `-- v2_s_finetuned.py
|   `-- training/
|       `-- capstone_pipeline.py
|-- pyproject.toml
|-- requirements.txt
|-- LICENSE
`-- README.md
```

---

## Quick Start

```bash
git clone https://github.com/NamrathaP1999/Post-Hurricane-Structure-Damage-Assessment.git
cd Post-Hurricane-Structure-Damage-Assessment

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py
# or, open the EDA notebook:
jupyter lab notebooks/01_exploratory_data_analysis.ipynb
```

---

## Data Engineering Notes

This repository is ML-first, but several pieces are designed with production data engineering in mind:

- **Reproducibility** — all dependencies pinned to minimum versions, Python environment isolated in a venv, project layout follows the `src/` + `notebooks/` convention for clean packaging.
- **Data contract** — `data/` is explicitly ignored; consumers must mount a dataset with a documented structure. This keeps large binary files out of git and makes swapping datasets straightforward.
- **Model artifacts** — `checkpoints/`, `runs/`, `wandb/`, and `mlruns/` are ignored, keeping training outputs separate from source.
- **CI** — Ruff linting and format checks run on every push and pull request via GitHub Actions.
- **Dependency hygiene** — Dependabot opens weekly pull requests for outdated pip packages and GitHub Actions.

The next iteration would lift training onto a pipeline orchestrator (Dagster or Prefect) with an artifact store (S3 or GCS) and a model registry (MLflow).

---

## Limitations

- Trained on a single-event dataset (Harvey, TX). Generalization to other hurricane events, geographies, and image sensors is untested.
- The geographic-clustering check surfaced a real risk: models may be picking up location cues rather than true damage features. A cross-location holdout is a necessary next experiment.
- Not intended for operational use. This is a research prototype.

---

## Future Work

- Multi-class severity classification (minor / moderate / severe)
- Grad-CAM attention overlays for explainability
- Generalize across disaster types (wildfires, floods, earthquakes)
- Geospatial overlays via GIS libraries
- Containerize the inference app and add a REST endpoint alongside the Streamlit UI

---

## References

- [Detecting Damaged Buildings — IEEE Dataport](https://ieee-dataport.org/open-access/detecting-damaged-buildings-post-hurricane-satellite-imagery-based-customized)
- [University of Washington Disaster Data Science Lab](https://disasterdatascience.org/)

---

## Team and Attribution

This project was completed as a team capstone at The George Washington University. My individual contributions are listed above. The full team is credited in the [LICENSE](./LICENSE):

- Namratha Prakash
- Srinivas Saiteja Tenneti
- Lakshmi Sreya Rapolu

Released under the [MIT License](./LICENSE).
