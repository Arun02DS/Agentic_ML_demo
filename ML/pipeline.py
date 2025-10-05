import numpy as np
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)
from sklearn.preprocessing import StandardScaler


def experiment_classifiers_cv_meanroc(X, y, classifiers, n_splits=5, random_state=42, save_path="results_cv_meanroc.json"):
    """
    Run experiments with multiple classifiers using k-fold CV.
    Plots fold-wise ROC curves and the mean ROC curve with shaded std deviation.
    Stores metrics in JSON.
    """
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}

    for name, model in classifiers.items():
        acc_list = []
        auc_list = []
        fold_cms = []

        tprs = []
        mean_fpr = np.linspace(0, 1, 100)

        print(f"\n=== {name} ===")

        plt.figure(figsize=(7,6))

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Scale
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            # Fit
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_scores = model.decision_function(X_test)
                y_prob = (y_scores - y_scores.min()) / (y_scores.max() - y_scores.min() + 1e-9)

            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred)

            acc_list.append(acc)
            auc_list.append(auc)
            fold_cms.append(cm.tolist())

            # ROC per fold
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, alpha=0.3, label=f"Fold {fold} (AUC={auc:.2f})")

            # Interpolate TPR for mean ROC
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            tprs[-1][0] = 0.0

        # Compute mean and std ROC
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)
        mean_auc = np.mean(auc_list)

        plt.plot(mean_fpr, mean_tpr, color='b', label=f"Mean ROC (AUC={mean_auc:.2f})", lw=2)
        plt.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr, color='b', alpha=0.2, label="±1 std")
        plt.plot([0,1],[0,1],'--', color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{name} - ROC Curves")
        plt.legend(loc="lower right")
        plt.show()

        # Store metrics
        results[name] = {
            "Mean_Accuracy": round(np.mean(acc_list), 4),
            "Std_Accuracy": round(np.std(acc_list), 4),
            "Mean_ROC_AUC": round(np.mean(auc_list), 4),
            "Std_ROC_AUC": round(np.std(auc_list), 4),
            "Confusion_Matrices": fold_cms
        }

    # Save JSON
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nCross-validation results saved to {save_path}")
    return results
