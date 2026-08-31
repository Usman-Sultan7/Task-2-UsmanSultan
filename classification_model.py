from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Step 1: Load Dataset
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

print(f"Dataset Loaded: {X.shape[0]} samples across {len(target_names)} classes.")

# Step 2: Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Instantiate & Train KNN Model (K=5)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# Step 5: Predict & Evaluate
y_pred = model.predict(X_test_scaled)

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Detailed Metrics ---")
print(classification_report(y_test, y_pred, target_names=target_names))