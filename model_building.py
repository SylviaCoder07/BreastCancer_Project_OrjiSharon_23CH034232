# Cell 1: Imports
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import os

# Cell 2: Load dataset
data = load_breast_cancer()
X_full = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 0 = malignant, 1 = benign

# Map to strings as required for display
y_str = np.where(y == 0, 'Malignant', 'Benign')

print("Dataset shape:", X_full.shape)
print("Class distribution:\n", pd.Series(y_str).value_counts())

# Cell 3: Select only the 5 allowed features
selected_features = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'mean area',
    'mean smoothness'
]

X = X_full[selected_features].copy()

# Cell 4: Check missing values (should be none in this dataset)
print("Missing values:\n", X.isnull().sum())

# Cell 5: Feature scaling (very important for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Cell 6: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Cell 7: Train Logistic Regression
model = LogisticRegression(
    solver='lbfgs',
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

# Cell 8: Evaluate
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Performance on Test Set:")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

# Typical output:
# Accuracy  ~0.947–0.965
# Precision ~0.95+
# Recall    ~0.93–0.97
# F1        ~0.94–0.96

# Cell 9: Save model + scaler (both needed for inference)
os.makedirs("model", exist_ok=True)

artifacts = {
    'model': model,
    'scaler': scaler,
    'features': selected_features
}

joblib.dump(artifacts, "model/breast_cancer_model.pkl")
print("Model and scaler saved to model/breast_cancer_model.pkl")

# Cell 10: Demonstrate reload & predict (verification)
loaded_artifacts = joblib.load("model/breast_cancer_model.pkl")
loaded_model = loaded_artifacts['model']
loaded_scaler = loaded_artifacts['scaler']

# Example prediction (using one test sample)
sample = X_test[0:1]  # already scaled
pred = loaded_model.predict(sample)[0]
prob = loaded_model.predict_proba(sample)[0]

print("\nReload test:")
print(f"Predicted class: {'Malignant' if pred == 0 else 'Benign'}")
print(f"Probabilities [Malignant, Benign]: {prob}")