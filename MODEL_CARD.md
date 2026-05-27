# Model Card: Pneumonia Detection from Chest X-Rays

## Model Overview

This project trains transfer-learning classifiers to distinguish pediatric chest X-rays labeled `NORMAL` or `PNEUMONIA`. The notebook compares VGG16 and ResNet50 feature extractors, evaluates classification performance, and uses Grad-CAM to visualize image regions that influence predictions.

## Intended Use

This repository is a learning and portfolio project. It is intended to demonstrate medical-image preprocessing, transfer learning, model evaluation, threshold analysis, and interpretability workflows.

It is not intended for clinical diagnosis, patient triage, or production medical use.

## Dataset

The project uses the public Kaggle Chest X-Ray Images dataset originally collected from Guangzhou Women and Children's Medical Center. The dataset is imbalanced toward pneumonia examples, so the notebook discusses class weighting and screening-focused evaluation tradeoffs.

## Evaluation Approach

The notebook evaluates:

- Accuracy and AUC during training.
- Confusion matrix results on held-out test data.
- Precision, recall, sensitivity, and specificity tradeoffs.
- ROC-based threshold behavior.
- Grad-CAM visual inspection for selected predictions.

## Limitations

- The dataset is not representative of all hospitals, geographies, age groups, or imaging devices.
- Labels are inherited from the public dataset and should not be treated as production-grade clinical ground truth.
- The model has not been externally validated.
- The repository does not include regulatory, privacy, monitoring, or medical-device safety controls.

## Responsible Use

For any real medical application, this work would need external validation, clinician review, prospective testing, bias analysis, model monitoring, and regulatory approval.

## Author

Maurice Leonard Okurut
