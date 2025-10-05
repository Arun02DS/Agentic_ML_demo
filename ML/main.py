from sklearn.datasets import make_blobs, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import numpy as np
from pipeline import experiment_classifiers_cv_meanroc

# Real vs Fake data
X_real, _ = make_blobs(n_samples=500, centers=1, n_features=2, cluster_std=1.0, random_state=42)
X_fake = np.random.uniform(-6, 6, size=(500, 2))


X = np.vstack([X_real, X_fake])
y = np.hstack([np.ones(500), np.zeros(500)])

# Define classifiers
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM (RBF)": SVC(probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
}

# Run CV experiments with mean ROC plot
results_cv = experiment_classifiers_cv_meanroc(X, y, classifiers, n_splits=5, save_path="cv_results_meanroc.json")
print("\nSummary:", results_cv)
