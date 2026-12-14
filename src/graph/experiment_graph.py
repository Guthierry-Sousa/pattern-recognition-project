import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score, precision_score,
    recall_score, accuracy_score,
)

from src.tabular.experiment import DATA_DIR, RESULTS_DIR, best_f1_threshold, save_metrics, save_plots
from src.tabular.experiment_mlp import plot_training

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_HPARAMS = dict(
    hidden=128,
    dropout=0.2,
    lr=1e-2,
    weight_decay=1e-3,
    max_epochs=300,
    patience=30,
)


def build_mean_adj(edge_index, n):

    src, dst = edge_index
    keep = src != dst                                          
    src, dst = src[keep], dst[keep]
    both = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)  
    key = torch.unique(both[0] * n + both[1])                  
    row, col = key // n, key % n
    deg = torch.bincount(row, minlength=n).clamp(min=1).float()
    adj = torch.sparse_coo_tensor(torch.stack([row, col]), 1.0 / deg[row], (n, n),
                                  check_invariants=False).coalesce()
    return adj.to_sparse_csr()  


def load_graph(path, standardize=True):
    g = np.load(path)
    x = g["x"].astype("float32")
    train_mask, val_mask, test_mask = g["train_mask"], g["val_mask"], g["test_mask"]

    if standardize:  
        mu = x[train_mask].mean(0)
        sd = x[train_mask].std(0)
        sd[sd == 0] = 1.0
        x = np.clip((x - mu) / sd, -5, 5)

    n = x.shape[0]
    t = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=DEVICE)
    adj = build_mean_adj(torch.as_tensor(g["edge_index"], dtype=torch.long), n).to(DEVICE)
    return dict(
        x=t(x, torch.float32), adj=adj, y=t(g["y"], torch.float32),
        idx={s: torch.where(t(m, torch.bool))[0] for s, m in
             [("train", train_mask), ("val", val_mask), ("test", test_mask)]},
    )


class SAGELayer(nn.Module):
    
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h, adj):
        
        return self.lin_self(h) + torch.sparse.mm(adj, self.lin_neigh(h))


class GNN(nn.Module):

    def __init__(self, in_dim, hidden=128, dropout=0.3):
        super().__init__()
        if isinstance(hidden, int):
            hidden = (hidden, hidden)
        dims = [in_dim, *hidden]
        self.layers = nn.ModuleList(SAGELayer(dims[i], dims[i + 1]) for i in range(len(hidden)))
        self.out = nn.Linear(dims[-1], 1)
        self.dropout = dropout

    def forward(self, x, adj):
        h = x
        for layer in self.layers:
            h = F.dropout(F.relu(layer(h, adj)), self.dropout, self.training)
        return self.out(h).squeeze(-1)  


def train_one_seed(data, hp, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    x, adj, y, idx = data["x"], data["adj"], data["y"], data["idx"]
    tr, va, te = idx["train"], idx["val"], idx["test"]

    model = GNN(x.shape[1], hp["hidden"], hp["dropout"]).to(DEVICE)
    pos_weight = (y[tr] == 0).sum() / (y[tr] == 1).sum()        
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    y_va = y[va].cpu().numpy()

    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, hp["max_epochs"] + 1):

        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x, adj)[tr], y[tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, adj)
            val_loss = loss_fn(logits[va], y[va]).item()
            val_scores = torch.sigmoid(logits[va]).cpu().numpy()
        val_ap = average_precision_score(y_va, val_scores)
        history.append(dict(epoch=epoch, train_loss=loss.item(),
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
        probs = torch.sigmoid(model(x, adj)).cpu().numpy()
    val_scores, test_scores = probs[va.cpu().numpy()], probs[te.cpu().numpy()]
    threshold = best_f1_threshold(y_va, val_scores)              
    return dict(model=model, history=pd.DataFrame(history), val_pr_auc=best_ap,
                best_epoch=best_epoch, threshold=threshold, test_scores=test_scores,
                pred=(test_scores >= threshold).astype(int))


def run_gnn_experiment(model_name="gnn", dataset="individual", n_seeds=5, hparams=None,
                       graph_path=None, standardize=True, results_dir=RESULTS_DIR):

    hp = {**DEFAULT_HPARAMS, **(hparams or {})}
    graph_path = Path(graph_path) if graph_path else Path(DATA_DIR) / "graph.npz"
    results_dir = Path(results_dir)
    (results_dir / "plots").mkdir(parents=True, exist_ok=True)

    data = load_graph(graph_path, standardize)
    y_test = data["y"][data["idx"]["test"]].cpu().numpy().astype(int)
    runs = [train_one_seed(data, hp, seed) for seed in range(n_seeds)]

    per_seed = pd.DataFrame([{
        "val_pr_auc": r["val_pr_auc"],
        "test_pr_auc": average_precision_score(y_test, r["test_scores"]),
        "test_roc_auc": roc_auc_score(y_test, r["test_scores"]),
        "test_f1": f1_score(y_test, r["pred"]),
        "test_precision": precision_score(y_test, r["pred"], zero_division=0),
        "test_recall": recall_score(y_test, r["pred"]),
        "test_accuracy": accuracy_score(y_test, r["pred"]),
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
        "n_fit": len(data["idx"]["train"]), "n_val": len(data["idx"]["val"]),
        "n_test": len(y_test), "n_seeds": n_seeds,
        "mean_best_epoch": per_seed["best_epoch"].mean(),
        "hparams": json.dumps(hp),
    })
    save_metrics(row, results_dir)

    first = runs[0]  
    save_plots(first["model"], None, y_test, first["test_scores"], first["pred"],
               dataset, model_name, results_dir)
    plot_training(first["history"], f"{dataset}__{model_name}", results_dir)

    print(f"[{dataset} | {model_name}] val PR-AUC {row['val_pr_auc_mean']:.3f}±{row['val_pr_auc_std']:.3f}"
          f" | teste PR-AUC {row['test_pr_auc']:.3f}±{row['test_pr_auc_std']:.3f},"
          f" ROC-AUC {row['test_roc_auc']:.3f}, F1 {row['test_f1']:.3f},"
          f" ACC {row['test_accuracy']:.3f} ({n_seeds} sementes)")
    return row