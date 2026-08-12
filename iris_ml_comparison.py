"""
DEVELOPMENT OF A COMPARATIVE ANALYSIS OF MACHINE LEARNING ALGORITHMS
ON THE IRIS DATASET

Compares: K-Nearest Neighbors, Support Vector Machine, Decision Tree,
          Random Forest, Logistic Regression, Naive Bayes

Author: Samuel
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

RANDOM_STATE = 42
sns.set_style("whitegrid")

# --------------------------------------------------------------------------
# 1. LOAD AND EXPLORE THE DATASET
# --------------------------------------------------------------------------
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")
class_names = iris.target_names

print("=" * 70)
print("IRIS DATASET OVERVIEW")
print("=" * 70)
print(f"Samples: {X.shape[0]}  |  Features: {X.shape[1]}  |  Classes: {len(class_names)}")
print(f"Class names: {list(class_names)}")
print(f"Class distribution:\n{y.value_counts().sort_index().to_string()}")
print(f"\nFeature statistics:\n{X.describe().round(2)}")

# Correlation heatmap of features
plt.figure(figsize=(6, 5))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap - Iris Dataset")
plt.tight_layout()
plt.savefig("plot_correlation_heatmap.png", dpi=150)
plt.close()

# Pairplot of features colored by species
df_plot = X.copy()
df_plot["species"] = y.map(dict(enumerate(class_names)))
sns.pairplot(df_plot, hue="species", diag_kind="hist", palette="Set2")
plt.savefig("plot_pairplot.png", dpi=150)
plt.close()

# --------------------------------------------------------------------------
# 2. TRAIN / TEST SPLIT AND SCALING
# --------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------------------------------
# 3. DEFINE MODELS
#    (KNN, SVM and Logistic Regression are distance/gradient based and
#     benefit from scaled features; tree-based models do not need scaling
#     but scaled data does not hurt them either, so we use one scaled
#     pipeline for consistency and fair comparison)
# --------------------------------------------------------------------------
models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=4, random_state=RANDOM_STATE),
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=RANDOM_STATE),
    "Naive Bayes": GaussianNB(),
}

# --------------------------------------------------------------------------
# 4. TRAIN, PREDICT, EVALUATE
# --------------------------------------------------------------------------
results = []
confusion_matrices = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("\n" + "=" * 70)
print("TRAINING AND EVALUATING MODELS")
print("=" * 70)

for name, model in models.items():
    start = time.time()
    model.fit(X_train_scaled, y_train)
    train_time = time.time() - start

    start = time.time()
    y_pred = model.predict(X_test_scaled)
    predict_time = time.time() - start

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")

    results.append({
        "Model": name,
        "Test Accuracy": acc,
        "Precision (macro)": prec,
        "Recall (macro)": rec,
        "F1-score (macro)": f1,
        "CV Mean Accuracy": cv_scores.mean(),
        "CV Std": cv_scores.std(),
        "Train Time (s)": train_time,
        "Predict Time (s)": predict_time,
    })

    confusion_matrices[name] = confusion_matrix(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"Test Accuracy: {acc:.4f} | CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(classification_report(y_test, y_pred, target_names=class_names))

results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)

print("\n" + "=" * 70)
print("SUMMARY COMPARISON TABLE")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

results_df.to_csv("model_comparison_results.csv", index=False)

# --------------------------------------------------------------------------
# 5. VISUALIZATIONS
# --------------------------------------------------------------------------

# 5a. Bar chart comparing accuracy, precision, recall, f1
metrics_to_plot = ["Test Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]
plot_df = results_df.set_index("Model")[metrics_to_plot]

fig, ax = plt.subplots(figsize=(11, 6))
plot_df.plot(kind="bar", ax=ax, colormap="viridis")
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison on Iris Dataset")
ax.set_ylim(0.8, 1.02)
ax.legend(loc="lower right")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("plot_metrics_comparison.png", dpi=150)
plt.close()

# 5b. Cross-validation accuracy with error bars
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(results_df["Model"], results_df["CV Mean Accuracy"],
       yerr=results_df["CV Std"], capsize=5, color="teal", alpha=0.8)
ax.set_ylabel("5-Fold CV Accuracy")
ax.set_title("Cross-Validation Accuracy (mean ± std)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("plot_cv_accuracy.png", dpi=150)
plt.close()

# 5c. Confusion matrices grid
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, (name, cm) in zip(axes.flatten(), confusion_matrices.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax, cbar=False)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices for All Models", fontsize=14)
plt.tight_layout()
plt.savefig("plot_confusion_matrices.png", dpi=150)
plt.close()

# 5d. Training time comparison
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(results_df["Model"], results_df["Train Time (s)"], color="coral")
ax.set_ylabel("Training Time (seconds)")
ax.set_title("Model Training Time Comparison")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("plot_training_time.png", dpi=150)
plt.close()

print("\nAll plots saved. Best performing model:", results_df.iloc[0]["Model"],
      f"(Accuracy: {results_df.iloc[0]['Test Accuracy']:.4f})")