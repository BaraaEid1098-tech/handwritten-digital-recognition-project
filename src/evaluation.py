from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


MODELS = [
    ("knn", "KNN", "y_pred_knn"),
    ("svm", "SVM (RBF)", "y_pred_svm"),
    ("naive_bayes", "Naive Bayes", "y_pred_naive_bayes"),
]
LABELS = list(range(10))


def evaluate_models(base_dir=None):
    base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    pred_path = base_dir / "Dataset" / "classification_predictions.npz"
    reports_dir = base_dir / "Reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    with np.load(pred_path, allow_pickle=False) as data:
        y_test = data["y_test"].ravel()
        predictions = {key: data[col].ravel() for key, _, col in MODELS}

    results = {}
    summary_rows = []

    for key, name, _ in MODELS:
        y_pred = predictions[key]
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=LABELS)
        p_cls = precision_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0)
        r_cls = recall_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0)

        results[key] = {
            "name": name,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "correct": int(np.sum(y_test == y_pred)),
            "total": int(len(y_test)),
            "confusion_matrix": cm,
            "per_class_precision": p_cls,
            "per_class_recall": r_cls,
        }
        summary_rows.append({
            "Classifier": name,
            "Correct": f"{results[key]['correct']}/{results[key]['total']}",
            "Accuracy (%)": round(acc * 100, 2),
            "Precision (%)": round(prec * 100, 2),
            "Recall (%)": round(rec * 100, 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\nEvaluation Results:")
    print(summary_df.to_string(index=False))

    comp_path = reports_dir / "model_comparison.png"
    cm_path = reports_dir / "confusion_matrices_all.png"
    pdf_path = reports_dir / "Evaluation_Report.pdf"

    plot_comparison(summary_df, comp_path)
    plot_confusion_matrices(results, cm_path)
    save_pdf_report(results, summary_df, y_test, comp_path, cm_path, pdf_path)

    print(f"\nSaved plots and report to {reports_dir}")
    return results


def plot_comparison(summary_df, out_path):
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    names = summary_df["Classifier"].tolist()
    x = np.arange(len(names))
    w = 0.25

    b1 = ax.bar(x - w, summary_df["Accuracy (%)"], w, label="Accuracy", color="#2b5c8f")
    b2 = ax.bar(x, summary_df["Precision (%)"], w, label="Precision", color="#3a8c5c")
    b3 = ax.bar(x + w, summary_df["Recall (%)"], w, label="Recall", color="#d9822b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison (Accuracy, Precision, Recall)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(80, 102)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrices(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=160)
    for ax, (key, name, _) in zip(axes, MODELS):
        r = results[key]
        sns.heatmap(
            r["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            xticklabels=LABELS,
            yticklabels=LABELS,
            annot_kws={"size": 7.5},
            ax=ax,
        )
        ax.set_title(f"{name}\nAcc: {r['accuracy']*100:.2f}% | Prec: {r['precision']*100:.2f}% | Rec: {r['recall']*100:.2f}%", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_pdf_report(results, summary_df, y_test, comp_path, cm_path, pdf_path):
    with PdfPages(pdf_path) as pdf:
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig1.text(0.5, 0.94, "Handwritten Digit Recognition", ha="center", fontsize=17, fontweight="bold")
        fig1.text(0.5, 0.91, "Pattern Recognition | Stage 5: Evaluation", ha="center", fontsize=11, color="#444444")

        desc = (
            f"Test Set Size: {len(y_test):,} images (MNIST digits 0-9, 100 PCA features)\n"
            "Metrics: Accuracy, Macro Precision, Macro Recall, and Confusion Matrix\n"
            "Models Evaluated: KNN (K=5), SVM (RBF, C=1.0), Gaussian Naive Bayes"
        )
        fig1.text(0.08, 0.85, desc, ha="left", va="top", fontsize=10, linespacing=1.6)

        ax_tbl = fig1.add_axes([0.08, 0.56, 0.84, 0.18])
        ax_tbl.axis("off")
        rows = [
            [r["Classifier"], r["Correct"], f"{r['Accuracy (%)']:.2f}%", f"{r['Precision (%)']:.2f}%", f"{r['Recall (%)']:.2f}%"]
            for _, r in summary_df.iterrows()
        ]
        tbl = ax_tbl.table(
            cellText=rows,
            colLabels=["Classifier", "Correct / Total", "Accuracy", "Precision", "Recall"],
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.scale(1.0, 1.8)
        for (row_idx, _), cell in tbl.get_celld().items():
            if row_idx == 0:
                cell.set_facecolor("#2b5c8f")
                cell.set_text_props(color="white", fontweight="bold")
            elif row_idx % 2 == 1:
                cell.set_facecolor("#f4f6f9")
            cell.set_edgecolor("#cccccc")

        ax_img1 = fig1.add_axes([0.07, 0.12, 0.86, 0.40])
        ax_img1.imshow(plt.imread(comp_path))
        ax_img1.axis("off")
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig2.text(0.5, 0.94, "Confusion Matrices & Per-Class Metrics", ha="center", fontsize=15, fontweight="bold")

        ax_img2 = fig2.add_axes([0.04, 0.57, 0.92, 0.34])
        ax_img2.imshow(plt.imread(cm_path))
        ax_img2.axis("off")

        ax_cls = fig2.add_axes([0.06, 0.08, 0.88, 0.44])
        ax_cls.axis("off")
        cls_rows = []
        for d in LABELS:
            cls_rows.append([
                str(d),
                f"{results['knn']['per_class_precision'][d]*100:.2f}%",
                f"{results['knn']['per_class_recall'][d]*100:.2f}%",
                f"{results['svm']['per_class_precision'][d]*100:.2f}%",
                f"{results['svm']['per_class_recall'][d]*100:.2f}%",
                f"{results['naive_bayes']['per_class_precision'][d]*100:.2f}%",
                f"{results['naive_bayes']['per_class_recall'][d]*100:.2f}%",
            ])
        cls_cols = ["Digit", "KNN Prec", "KNN Rec", "SVM Prec", "SVM Rec", "NB Prec", "NB Rec"]
        tbl2 = ax_cls.table(cellText=cls_rows, colLabels=cls_cols, loc="center", cellLoc="center")
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(9)
        tbl2.scale(1.0, 1.75)
        for (row_idx, _), cell in tbl2.get_celld().items():
            if row_idx == 0:
                cell.set_facecolor("#2b5c8f")
                cell.set_text_props(color="white", fontweight="bold")
            elif row_idx % 2 == 1:
                cell.set_facecolor("#f4f6f9")
            cell.set_edgecolor("#cccccc")

        pdf.savefig(fig2)
        plt.close(fig2)


if __name__ == "__main__":
    evaluate_models()
