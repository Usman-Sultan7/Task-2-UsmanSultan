# Supervised Machine Learning: Iris Data Classification (Project 2)

A machine learning pipeline built as part of the DecodeLabs AI Engineering training program to demonstrate data preprocessing, scaling, and supervised classification.

## Implementation Details
- **Dataset:** Iris Benchmark (150 samples, 4 features, 3 target classes).
- **Preprocessing:** Applied `StandardScaler` (Mean = 0, Variance = 1) to eliminate feature scale bias.
- **Data Splitting:** 80% Training set / 20% Test set with class stratification.
- **Algorithm:** K-Nearest Neighbors (KNN) with K=5 optimal hyperparameter tuning.
- **Evaluation:** Evaluated performance via Confusion Matrix and F1 Score metrics.

## How to Run
```bash
py classification_model.py
