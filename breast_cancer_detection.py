# breast_cancer_detection.py
# -*- coding: utf-8 -*-
"""
Breast Cancer Detection - Logistic Regression, SVM, Random Forest
Refactored for VS Code (from Google Colab version)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import joblib

def main():
    # Create results folder if not exists
    os.makedirs("results", exist_ok=True)

    # === Load Dataset ===
    data_path = "data.csv"  # ensure your CSV file is in the same directory
    if not os.path.exists(data_path):
        raise FileNotFoundError("data.csv not found! Place it in the same folder as this script.")

    data = pd.read_csv(data_path)
    print("✅ Dataset loaded successfully!")
    print("Shape:", data.shape)

    # === Data Cleaning ===
    data.drop(["id", "Unnamed: 32"], axis=1, inplace=True, errors="ignore")
    data["diagnosis"] = LabelEncoder().fit_transform(data["diagnosis"])  # M=1, B=0

    X = data.drop("diagnosis", axis=1)
    y = data["diagnosis"]

    # === Feature Scaling & Selection ===
    X_scaled = StandardScaler().fit_transform(X)
    selector = SelectKBest(score_func=f_classif, k=24)
    X_selected = selector.fit_transform(X_scaled, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )

    # === Logistic Regression with Grid Search ===
    log_reg = LogisticRegression(max_iter=5000, n_jobs=-1)
    param_grid = {'C': [0.01, 0.1, 1, 10, 100], 'solver': ['liblinear', 'saga']}
    grid_lr = GridSearchCV(log_reg, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_lr.fit(X_train, y_train)

    y_pred_lr = grid_lr.predict(X_test)
    auc_lr = roc_auc_score(y_test, grid_lr.predict_proba(X_test)[:, 1])

    print("\n===== Logistic Regression Results =====")
    print("Best Params:", grid_lr.best_params_)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
    print(f"AUC Score: {auc_lr:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred_lr))

    # === ROC Curve ===
    y_probs = grid_lr.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc_lr:.2f})", color="blue")
    plt.plot([0,1], [0,1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Logistic Regression")
    plt.legend()
    plt.savefig("results/roc_curve.png")
    plt.close()
    print("ROC curve saved in results/ folder ✅")

    # === Save the Model ===
    joblib.dump(grid_lr.best_estimator_, "results/breast_cancer_model.pkl")
    print("Model saved in results/breast_cancer_model.pkl ✅")

if __name__ == "__main__":
    main()
