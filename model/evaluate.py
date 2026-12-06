"""
evaluate.py
-----------
Comprehensive model evaluation script for the Smart Fruit Quality System.

Evaluates the trained MobileNetV2 model on the strictly isolated TEST dataset.
Calculates and reports:
- Test Accuracy
- Per-Class Precision
- Per-Class Recall
- Per-Class F1-Score
- Confusion Matrix (tabular + visual heatmap plot)
- Per-Class Performance Bar Chart
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script plotting
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.preprocess import get_dataset_loaders, TARGET_SIZE, CLASS_NAMES

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "fruit_quality_model.keras")
CM_PLOT_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
METRICS_PLOT_PATH = os.path.join(MODEL_DIR, "classification_metrics.png")


def plot_confusion_matrix(cm, class_names, save_path=CM_PLOT_PATH):
    """Generates and saves a clean, publication-ready Confusion Matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Test Set Confusion Matrix",
        ylabel="True Label (Ground Truth)",
        xlabel="Predicted Label"
    )

    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    # Annotate matrix cells with numbers and percentages
    thresh = cm.max() / 2.0
    total_samples = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            color = "white" if count > thresh else "black"
            ax.text(
                j, i, f"{count}\n({count/total_samples:.1%})",
                ha="center", va="center", color=color, fontsize=10, fontweight="bold"
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Info] Confusion matrix plot saved to: {save_path}")


def plot_per_class_metrics(report_dict, class_names, save_path=METRICS_PLOT_PATH):
    """Plots a bar chart comparing Precision, Recall, and F1-score for each class."""
    precisions = [report_dict[cls]["precision"] for cls in class_names]
    recalls = [report_dict[cls]["recall"] for cls in class_names]
    f1s = [report_dict[cls]["f1-score"] for cls in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(x - width, precisions, width, label="Precision", color="#3b82f6")
    rects2 = ax.bar(x, recalls, width, label="Recall", color="#10b981")
    rects3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#f59e0b")

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11)
    ax.set_title("Per-Class Evaluation Metrics (Test Dataset)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_ylim([0, 1.15])
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    # Add numeric labels on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8, fontweight="bold"
            )

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Info] Per-class metrics plot saved to: {save_path}")


def evaluate_model():
    print("=" * 60)
    print(" SMART FRUIT QUALITY: MODEL EVALUATION (TEST DATASET)")
    print("=" * 60)

    # 1. Check Model Existence
    if not os.path.exists(MODEL_PATH):
        print(f"[Error] Trained model not found at: {MODEL_PATH}")
        print("Please train the model first by running model/train.py.")
        return None

    # 2. Load Model
    print(f"\n[Step 1/4] Loading trained model from: {os.path.basename(MODEL_PATH)}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")

    # 3. Load Test Dataset
    print("\n[Step 2/4] Loading isolated test dataset...")
    _, _, test_ds, class_names = get_dataset_loaders(
        DATASET_DIR, batch_size=16, target_size=TARGET_SIZE
    )
    print(f"Target classes: {class_names}")

    # 4. Predict on Test Set
    print("\n[Step 3/4] Running inference across all test samples...")
    y_true = []
    y_pred_probs = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_pred_probs.extend(probs)
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.argmax(np.array(y_pred_probs), axis=1)

    total_test_samples = len(y_true)
    print(f"Total test samples evaluated: {total_test_samples}")

    # 5. Calculate Metrics
    print("\n[Step 4/4] Calculating evaluation metrics...")
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro")
    rec_macro = recall_score(y_true, y_pred, average="macro")
    f1_macro = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    rep_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    rep_text = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )

    print("\n" + "=" * 60)
    print(f" OVERALL TEST ACCURACY: {acc:.2%}")
    print("=" * 60)
    print(f"Macro-Average Precision: {prec_macro:.4f}")
    print(f"Macro-Average Recall:    {rec_macro:.4f}")
    print(f"Macro-Average F1-Score:  {f1_macro:.4f}")
    print("-" * 60)
    print("\nCLASSIFICATION REPORT:")
    print(rep_text)

    print("\nCONFUSION MATRIX:")
    print(f"{'':<12}" + "".join([f"{c:<10}" for c in class_names]))
    for idx, row in enumerate(cm):
        row_str = "".join([f"{val:<10}" for val in row])
        print(f"{class_names[idx]:<12}{row_str}")

    # 6. Save Plots
    plot_confusion_matrix(cm, class_names, CM_PLOT_PATH)
    plot_per_class_metrics(rep_dict, class_names, METRICS_PLOT_PATH)

    print("\n" + "=" * 60)
    print(" EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    return {
        "accuracy": acc,
        "precision": prec_macro,
        "recall": rec_macro,
        "f1": f1_macro,
        "confusion_matrix": cm,
        "report_dict": rep_dict
    }


if __name__ == "__main__":
    evaluate_model()
