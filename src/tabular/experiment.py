from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve, roc_curve,
    f1_score, precision_score, recall_score, ConfusionMatrixDisplay, accuracy_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

DATA_DIR = Path("../data/processed")
RESULTS_DIR = Path("../results")
NON_FEATURES = ["user_id", "target", "split"]


def load_dataset(dataset, data_dir=DATA_DIR):

    d = pd.read_parquet(Path(data_dir) / f"tabular_{dataset}.parquet")
    features = [c for c in d.columns if c not in NON_FEATURES]
    dev = d[d["split"].isin(["train", "val"])]
    test = d[d["split"] == "test"]
    return (dev[features], dev["target"].to_numpy(),
            test[features], test["target"].to_numpy())


def get_scores(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def best_f1_threshold(y_true, scores):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return thr[np.argmax(f1[:-1])]


def run_experiment(model, dataset, model_name, n_splits=5, seed=42, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    (results_dir / "plots").mkdir(parents=True, exist_ok=True)
    X_dev, y_dev, X_test, y_test = load_dataset(dataset, data_dir)

    model = make_pipeline(StandardScaler(),model)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_dev))
    fold_pr, fold_roc = [], []
    for tr, va in skf.split(X_dev, y_dev):
        m = clone(model).fit(X_dev.iloc[tr], y_dev[tr])
        oof[va] = get_scores(m, X_dev.iloc[va])
        fold_pr.append(average_precision_score(y_dev[va], oof[va]))
        fold_roc.append(roc_auc_score(y_dev[va], oof[va]))

    threshold = best_f1_threshold(y_dev, oof)

    final = clone(model).fit(X_dev, y_dev)
    scores = get_scores(final, X_test)
    pred = (scores >= threshold).astype(int)

    row = {
        "dataset": dataset, "model": model_name,
        "cv_pr_auc_mean": np.mean(fold_pr), "cv_pr_auc_std": np.std(fold_pr),
        "cv_roc_auc_mean": np.mean(fold_roc), "cv_roc_auc_std": np.std(fold_roc),
        "threshold": threshold,
        "test_accuracy": accuracy_score(y_test, pred),
        "test_pr_auc": average_precision_score(y_test, scores),
        "test_roc_auc": roc_auc_score(y_test, scores),
        "test_f1": f1_score(y_test, pred),
        "test_precision": precision_score(y_test, pred, zero_division=0),
        "test_recall": recall_score(y_test, pred),
        "test_prevalence": y_test.mean(),
        "n_fit": len(y_dev), "n_test": len(y_test),
    }
    save_metrics(row, results_dir)
    save_plots(final, X_test, y_test, scores, pred, dataset, model_name, results_dir)
    print(f"[{dataset} | {model_name}] CV PR-AUC {row['cv_pr_auc_mean']:.3f}±{row['cv_pr_auc_std']:.3f}"
          f" | teste PR-AUC {row['test_pr_auc']:.3f}, ROC-AUC {row['test_roc_auc']:.3f},"
          f" F1 {row['test_f1']:.3f}, " f" ACC {row['test_accuracy']:.3f}")
    return row


def save_metrics(row, results_dir):
  
    path = Path(results_dir) / "metrics.csv"
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        keep = ~((old["dataset"] == row["dataset"]) & (old["model"] == row["model"]))
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False)


def save_plots(model, X_test, y_test, scores, pred, dataset, model_name, results_dir):
    out = Path(results_dir) / "plots"
    tag = f"{dataset}__{model_name}"

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    prec, rec, _ = precision_recall_curve(y_test, scores)
    ax[0].plot(rec, prec)
    ax[0].axhline(y_test.mean(), ls="--", color="gray", label="aleatório")
    ax[0].set(xlabel="Recall", ylabel="Precisão", title="Curva Precisão-Recall")
    ax[0].legend()
    fpr, tpr, _ = roc_curve(y_test, scores)
    ax[1].plot(fpr, tpr)
    ax[1].plot([0, 1], [0, 1], ls="--", color="gray")
    ax[1].set(xlabel="Taxa de falsos positivos", ylabel="Recall", title="Curva ROC")
    fig.suptitle(tag)
    fig.savefig(out / f"{tag}__curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["normal", "hateful"], ax=ax, colorbar=False)
    ax.set_title(tag)
    fig.savefig(out / f"{tag}__confusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        imp = np.abs(np.asarray(model.coef_)).ravel()
    else:
        return
    top = pd.Series(imp, index=X_test.columns).nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(6, 6))
    top.plot(kind="barh", ax=ax)
    ax.set_title(f"Top 20 features — {tag}")
    fig.savefig(out / f"{tag}__importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(results_dir=RESULTS_DIR, metric="test_pr_auc"):
    
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / "metrics.csv")
    pivot = df.pivot(index="model", columns="dataset", values=metric)
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    if "pr_auc" in metric:
        ax.axhline(df["test_prevalence"].iloc[0], ls="--", color="gray", label="aleatório")
    ax.set_ylabel(metric)
    ax.legend(title="dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    path = results_dir / "plots" / f"comparison_{metric}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()