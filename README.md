# Pneumonia Detection from Chest X-Rays

**Author:** Okurut Maurice Leonard

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![License](https://img.shields.io/badge/License-MIT-green)

Automated screening tool that classifies pediatric chest X-rays as **NORMAL** or **PNEUMONIA** using transfer learning with VGG16 and ResNet50. Includes Grad-CAM interpretability to show where the model focuses on each X-ray, threshold analysis for clinical sensitivity/specificity tradeoffs, and an honest discussion of the limitations of deploying medical AI responsibly.

**Dataset:** 5,863 chest X-ray images from Guangzhou Women and Children's Medical Center ([Kaggle](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia))

---

## Demo / Preview

![Class Distribution](./figures/class_distribution.png)

> Run the notebook to generate Grad-CAM overlays and evaluation plots. Output figures are saved to `/figures` and `/gradcam_outputs`.

---

## Results

| Model | Test Accuracy | Test AUC |
|-------|:---:|:---:|
| Baseline CNN (scratch) | — | — |
| VGG16 (feature extraction) | — | — |
| ResNet50 (feature extraction) | — | — |
| **Best model (fine-tuned)** | **—** | **—** |

*Run the notebook to populate actual metrics.*

---

## Project Structure

```
pneumonia-detection/
├── notebooks/
│   └── pneumonia_detection.ipynb  # Full analysis notebook
├── models/                        # Saved model weights (.h5)
├── figures/                       # All visualizations
├── gradcam_outputs/               # Grad-CAM heatmap overlays
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up Kaggle API credentials
# Get your API key at: https://www.kaggle.com/settings -> API -> Create New Token
# Place kaggle.json in ~/.kaggle/

# 3. Run the notebook
jupyter notebook notebooks/pneumonia_detection.ipynb
```

The notebook downloads the dataset automatically via kagglehub on first run. GPU recommended for training (CPU will work but slowly).

---

## Notebook Sections

1. **Setup & Data Loading** — Dependencies, Kaggle download, class distribution
2. **Preprocessing Pipeline** — Clinically-justified augmentation, class weights
3. **Quick EDA** — Sample images, distribution charts, clinical context
4. **Baseline CNN** — 3-block CNN from scratch as performance floor
5. **Transfer Learning** — VGG16 vs ResNet50 feature extraction comparison
6. **Fine-Tuning** — Unfreeze top layers with reduced LR and callbacks
7. **Evaluation** — Confusion matrix, ROC curves, threshold analysis
8. **Grad-CAM** — From-scratch interpretability with clinical discussion
9. **Clinical & Ethical Considerations** — Regulatory, bias, and deployment reality
10. **Deliverables Checklist**

---

## Key Design Decisions

- **GlobalAvgPool over Flatten**: 10-100x fewer parameters, acts as spatial regularizer
- **Class weights (not resampling)**: Handles 3:1 imbalance without synthetic data generation
- **No vertical flip augmentation**: Upside-down X-rays don't exist clinically
- **Grad-CAM from scratch**: Demonstrates understanding, not just library usage
- **Threshold analysis**: Clinical screening demands tunable sensitivity/specificity

---

## Tech Stack

Python - TensorFlow/Keras - NumPy - Matplotlib - Seaborn - scikit-learn - OpenCV - kagglehub

---

## License

MIT License - see [LICENSE](LICENSE).

## Responsible AI Note

This is a portfolio and learning project, not a clinical product. See [MODEL_CARD.md](MODEL_CARD.md) for intended use, limitations, evaluation scope, and responsible-use notes.
