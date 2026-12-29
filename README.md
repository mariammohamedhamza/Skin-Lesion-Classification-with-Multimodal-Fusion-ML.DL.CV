# DermaScan AI — Multimodal Skin Lesion Classification

An end-to-end **Computer Vision, Classical ML, Neural Networks, Deep Learning, and Explainable AI (XAI)** pipeline for **7-class dermatoscopic skin lesion classification** on the **HAM10000** dataset, combining visual representations with patient clinical metadata (`age`, `sex`, `localization`).

> **Disclaimer:** *This project is strictly for educational, research, and portfolio purposes. It is **not** a certified medical device and must **not** be used for clinical diagnosis or patient treatment.*

---

## Project Highlights

- **Zero-Leakage Evaluation Design:** Double `StratifiedGroupKFold` grouped strictly by `lesion_id` to eliminate duplicate-lesion leakage (`1,956` lesions — `26.2%` of unique lesions — have multiple images, up to `6` photos per lesion).
- **Multi-Paradigm Progression:** Benchmarks **5 classical ML models** on engineered CV + tabular features, a **Custom CNN built from scratch** (`1.21M` parameters), **Transfer Learning** (`EfficientNet-B0`), and a **Multimodal Late-Fusion Network (`MultimodalDermaNet`)**.
- **Imbalance-Aware Clinical Metrics:** Tracks **Macro-F1**, **Macro PR-AUC**, **Balanced Accuracy**, and **Melanoma (`mel`) Recall** rather than relying solely on misleading overall accuracy.
- **Reliability & Explainability:** Includes **One-vs-Rest ROC curves**, probability calibration (**ECE**), **Melanoma threshold tuning**, **error analysis**, **subgroup fairness audits** (`sex`, `age_group`), **Multimodal Grad-CAM** heatmaps, latency benchmarking, and a standalone single-patient prediction function.

---

## Pipeline Architecture

```text
HAM10000 Images (600x450 RGB) + Patient Metadata (age, sex, localization)
        │
        ▼
Double StratifiedGroupKFold (grouped by lesion_id, 0% leakage confirmed)
Train: 6,409 images (4,780 lesions) | Val: 1,592 (1,195) | Test: 2,014 (1,495)
        │
        ├──► Classical CV + ML (421 features: RGB/HSV Hist + Moments + HOG + GLCM + Tabular)
        │         └──► Logistic Regression | Random Forest | SVM-RBF | LightGBM | XGBoost
        │
        ├──► Custom CNN from Scratch (4 ConvBlocks + GAP, 1,207,015 trainable params)
        │
        ├──► Transfer Learning (Pretrained EfficientNet-B0 @ 224x224 + CosineAnnealingLR + AMP)
        │
        └──► Multimodal Late Fusion (MultimodalDermaNet)
                  ├── Image Branch: Fine-tuned EfficientNet-B0  ──► 1280-dim embedding
                  ├── Tabular Branch: LayerNorm MLP             ──►   32-dim embedding
                  └── Fusion Head: Concat(1312) → LN → Dropout  ──► 7-class logits
                                                                      │
                                                                      ▼
                        Clinical Evaluation, Calibration, Thresholding & Multimodal Grad-CAM
```

---

## Dataset Summary (HAM10000)

| Property | Value |
| :--- | :--- |
| Source | [Skin Cancer MNIST: HAM10000 (Kaggle)](https://www.google.com/search?q=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fkmader%2Fskin-cancer-mnist-ham10000) |
| Total Images | `10,015` (`600 × 450` RGB, `0` missing image paths) |
| Unique Lesions (`lesion_id`) | `7,470` (`1,956` lesions with `>1` image; max `6` images/lesion) |
| Missing Values | `age`: `57` (imputed using **train-only median** + `age_missing` flag) |
| Label Encoding | `akiec: 0`, `bcc: 1`, `bkl: 2`, `df: 3`, `mel: 4`, `nv: 5`, `vasc: 6` |

### Class Distribution

| Class | Images | Share (%) | Train (`n`) | Val (`n`) | Test (`n`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `nv` (Melanocytic Nevi) | 6,705 | 66.95% | 4,248 | 1,094 | 1,363 |
| `mel` (Melanoma) | 1,113 | 11.11% | 728 | 163 | 222 |
| `bkl` (Benign Keratosis) | 1,099 | 10.97% | 730 | 164 | 205 |
| `bcc` (Basal Cell Carcinoma) | 514 | 5.13% | 343 | 71 | 100 |
| `akiec` (Actinic Keratoses) | 327 | 3.27% | 208 | 51 | 68 |
| `vasc` (Vascular Lesions) | 142 | 1.42% | 73 | 35 | 34 |
| `df` (Dermatofibroma) | 115 | 1.15% | 79 | 14 | 22 |

---

## Verified Benchmark Results (Validation Set)

### 1. Classical ML Baseline (`401` CV features + `20` tabular features = `421` total)

| Model | Macro-F1 | Macro PR-AUC | Melanoma Recall | Accuracy | Balanced Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Img + Tab)** | **0.5135** | **0.5586** | 0.4663 | **0.7751** | **0.4879** |
| LightGBM (Img + Tab) | 0.4833 | 0.5483 | 0.4233 | 0.7707 | 0.4431 |
| SVM-RBF (Img + Tab) | 0.4130 | 0.4518 | 0.3190 | 0.7242 | 0.4543 |
| Logistic Regression | 0.4037 | 0.3915 | **0.4908** | 0.6646 | 0.4537 |
| Random Forest (Img + Tab) | 0.3245 | 0.4760 | 0.1656 | 0.7456 | 0.2904 |

*Key insight:* Standard accuracy masks minority-class collapse. Random Forest achieves `74.6%` overall accuracy while scoring `0.0%` F1 on rare classes (`df`, `vasc`) and only `16.6%` recall on Melanoma (`mel`).

### 2. Deep Learning & Multimodal Models *(Complete after Colab T4 GPU Run All)*

| Model | Macro-F1 | Macro PR-AUC | Melanoma Recall | Accuracy | Balanced Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CustomCNN (Scratch, `1.21M` params) | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* |
| EfficientNet-B0 (Transfer Learning) | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* |
| MultimodalDermaNet (Val) | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* |
| **MultimodalDermaNet (Hold-Out Test)** | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* | *Run on GPU* |

*(Once you run the notebook on Colab T4 GPU, copy the auto-generated table from `artifacts/results_table.md` directly into this section.)*

---

## Repository Structure

```text
DermaScan-AI/
├── DermaScan_AI_Multimodal_Skin_Lesion_Classification.ipynb   # Full end-to-end pipeline notebook
├── README.md                                                  # Project documentation (this file)
└── artifacts/                                                 # Exported after running on Colab GPU
    ├── model_comparison_leaderboard.csv
    ├── results_table.md
    └── experiment_manifest.json
```

---

## How to Run (Google Colab)

1. Open `DermaScan_AI_Multimodal_Skin_Lesion_Classification.ipynb` in **Google Colab**.
2. Enable GPU acceleration: **`Runtime → Change runtime type → T4 GPU`**.
3. Run all cells (**`Runtime → Run all`**). The notebook will:
   - Mount Google Drive (`/content/drive/MyDrive/DermaScan_AI`).
   - Download HAM10000 automatically via `kagglehub`.
   - Train and evaluate all 8 models with cached features and saved checkpoints.
   - Generate all EDA plots, ROC/PR curves, calibration plots, threshold sweeps, fairness audits, and Grad-CAM heatmaps.
   - Export `model_comparison_leaderboard.csv`, `results_table.md`, and `experiment_manifest.json`.

---

## Tech Stack

- **Computer Vision & Image Processing:** `OpenCV`, `scikit-image` (`HOG`, `GLCM`), `Pillow`
- **Classical Machine Learning:** `scikit-learn`, `XGBoost`, `LightGBM`
- **Deep Learning & XAI:** `PyTorch`, `torchvision` (`EfficientNet-B0`), Mixed Precision (`AMP`), custom hook-based **Multimodal Grad-CAM**
- **Data & Visualization:** `NumPy`, `Pandas`, `Matplotlib`, `Seaborn`, `kagglehub`

---

## Author

- **[Your Name]** — *[Your GitHub URL]* · *[Your LinkedIn URL]*
