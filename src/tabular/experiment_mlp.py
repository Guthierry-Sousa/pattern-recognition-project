import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
)

from .experiment import (
    DATA_DIR, RESULTS_DIR, NON_FEATURES, best_f1_threshold, save_metrics, save_plots,
)

from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_HPARAMS = dict(
    hidden=(128, 64, 32),     
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-2,    
    batch_size=128,
    max_epochs=200,
    patience=20,          
)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(128, 64), dropout=0.3):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)  


def load_splits(dataset, data_dir=DATA_DIR):

    d = pd.read_parquet(Path(data_dir) / f"tabular_{dataset}.parquet")
    features = [c for c in d.columns if c not in NON_FEATURES]
    return {s: (d.loc[d["split"] == s, features], d.loc[d["split"] == s, "target"].to_numpy())
            for s in ["train", "val", "test"]}


def train_one_seed(splits, hp, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    to_t = lambda a: torch.tensor(np.asarray(a, dtype="float32"), device=DEVICE)
    (X_tr, y_tr), (X_va, y_va), (X_te, _) = splits["train"], splits["val"], splits["test"]
    scaler = StandardScaler().fit(X_tr)
    Xtr, ytr, Xva, yva, Xte = to_t(scaler.transform(X_tr)), to_t(y_tr), to_t(scaler.transform(X_va)), to_t(y_va), to_t(scaler.transform(X_te))

    model = MLP(Xtr.shape[1], hp["hidden"], hp["dropout"]).to(DEVICE)
    pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=hp["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))

    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            val_logits = model(Xva)
            val_loss = loss_fn(val_logits, yva).item()
            val_scores = torch.sigmoid(val_logits).cpu().numpy()
        val_ap = average_precision_score(y_va, val_scores)
        history.append(dict(epoch=epoch, train_loss=total / len(Xtr),
                            val_loss=val_loss, val_pr_auc=val_ap))

        if val_ap > best_ap:
            best_ap, best_epoch, wait = val_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= hp["patience"]:
                break

    model.load_state_dict(best_state)  
    model.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(model(Xva)).cpu().numpy()
        test_scores = torch.sigmoid(model(Xte)).cpu().numpy()
    threshold = best_f1_threshold(y_va, val_scores)  

    return dict(model=model, history=pd.DataFrame(history), val_pr_auc=best_ap,
                best_epoch=best_epoch, threshold=threshold, test_scores=test_scores,
                pred=(test_scores >= threshold).astype(int))


def run_mlp_experiment(dataset, model_name="mlp", n_seeds=5, hparams=None,
                       data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    hp = {**DEFAULT_HPARAMS, **(hparams or {})}
    results_dir = Path(results_dir)
    (results_dir / "plots").mkdir(parents=True, exist_ok=True)

    splits = load_splits(dataset, data_dir)
    y_test = splits["test"][1]
    runs = [train_one_seed(splits, hp, seed) for seed in range(n_seeds)]

    per_seed = pd.DataFrame([{
        "val_pr_auc": r["val_pr_auc"],
        "test_accuracy": accuracy_score(y_test, r["pred"]),
        "test_pr_auc": average_precision_score(y_test, r["test_scores"]),
        "test_roc_auc": roc_auc_score(y_test, r["test_scores"]),
        "test_f1": f1_score(y_test, r["pred"]),
        "test_precision": precision_score(y_test, r["pred"], zero_division=0),
        "test_recall": recall_score(y_test, r["pred"]),
        "threshold": r["threshold"],
        "best_epoch": r["best_epoch"],
    } for r in runs])

    row = {"dataset": dataset, "model": model_name,
           "val_pr_auc_mean": per_seed["val_pr_auc"].mean(),
           "val_pr_auc_std": per_seed["val_pr_auc"].std(ddof=0)}
    for k in ["test_pr_auc", "test_roc_auc", "test_f1", "test_precision",
          "test_recall", "test_accuracy"]:
        row[k] = per_seed[k].mean()
        row[k + "_std"] = per_seed[k].std(ddof=0)
        row.update({
            "threshold": per_seed["threshold"].mean(),
            "threshold_source": "val",
            "test_prevalence": y_test.mean(),
            "n_fit": len(splits["train"][1]),        
            "n_val": len(splits["val"][1]),          
            "n_test": len(y_test),
            "n_seeds": n_seeds,
            "mean_best_epoch": per_seed["best_epoch"].mean(),
            "hparams": json.dumps(hp),
        })
    save_metrics(row, results_dir)

    first = runs[0]
    save_plots(first["model"], splits["test"][0], y_test, first["test_scores"],
               first["pred"], dataset, model_name, results_dir)
    plot_training(first["history"], f"{dataset}__{model_name}", results_dir)

    print(f"[{dataset} | {model_name}] val PR-AUC {row['val_pr_auc_mean']:.3f}±{row['val_pr_auc_std']:.3f}"
          f" | teste PR-AUC {row['test_pr_auc']:.3f}±{row['test_pr_auc_std']:.3f},"
          f" ROC-AUC {row['test_roc_auc']:.3f}, F1 {row['test_f1']:.3f}, ACC {row['test_accuracy']:.3f}"
          f" ({n_seeds} sementes)")
    return row


def plot_training(history, tag, results_dir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="treino")
    ax[0].plot(history["epoch"], history["val_loss"], label="validação")
    ax[0].set(xlabel="Época", ylabel="Loss", title="Loss")
    ax[0].legend()
    ax[1].plot(history["epoch"], history["val_pr_auc"])
    best = history["val_pr_auc"].idxmax()
    ax[1].axvline(history.loc[best, "epoch"], ls="--", color="gray", label="melhor época")
    ax[1].set(xlabel="Época", ylabel="PR-AUC (validação)", title="PR-AUC na validação")
    ax[1].legend()
    fig.suptitle(tag + " (semente 0)")
    fig.savefig(Path(results_dir) / "plots" / f"{tag}__training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)