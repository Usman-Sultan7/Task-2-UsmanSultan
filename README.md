# 🌸 Iris Classification with K-Nearest Neighbors (scikit-learn)

A supervised machine-learning pipeline on the classic Iris dataset (150 samples, 4 features, 3 species). Built as Project 2 of the DecodeLabs AI Engineering internship (2026).

## Pipeline
1. Load the dataset with `sklearn.datasets.load_iris`.
2. Make a **stratified 80/20 train/test split** (`random_state=42`).
3. Scale the features with **`StandardScaler`** (fit on the training data only, to avoid data leakage).
4. Train **`KNeighborsClassifier(n_neighbors=5)`**.
5. Evaluate with a **confusion matrix** and a **classification report** (precision, recall, F1).

## Run it
```bash
pip install -r requirements.txt
python classification_model.py
```

## Next step
Choose `k` with cross-validation (`GridSearchCV`) instead of fixing it at 5, and plot the confusion matrix.

## Author
**Usman Sultan** · [LinkedIn](https://www.linkedin.com/in/usman-sultan-b16a53356/) · [Portfolio](https://usman-sultan7.github.io/)
