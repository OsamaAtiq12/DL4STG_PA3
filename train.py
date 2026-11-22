"""Train the temporal-only model and the three graph variants.

Every run uses the same windows, the same normalization, the same
temporal encoder, the same forecasting head, MAE loss, and the same
optimizer schedule. Only the adjacency changes.
"""

import argparse
import json
import os
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import (
    ALPHA,
    BATCH_SIZE,
    CKPT,
    DATA_PROC,
    EPOCHS,
    GRAD_CLIP,
    HISTORY,
    HORIZON,
    LR,
    OUT,
    PATIENCE,
    SEED,
)
from model import STForecaster


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class WindowDataset(Dataset):
    def __init__(self, series, mean, std):
        norm = (series - mean) / std
        self.norm = torch.from_numpy(np.ascontiguousarray(norm, dtype=np.float32))
        self.n = series.shape[0] - HISTORY - HORIZON + 1

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        start = index
        mid = index + HISTORY
        end = mid + HORIZON
        return self.norm[start:mid], self.norm[mid:end]


def load_bundle():
    path = DATA_PROC / "sd_15min.npz"
    if not path.exists():
        raise FileNotFoundError(f"Run prepare_data.py first. Missing {path}.")
    data = np.load(path, allow_pickle=False)
    summary = json.loads((DATA_PROC / "summary.json").read_text(encoding="utf-8"))
    return data, summary


def make_loader(series, mean, std, shuffle):
    dataset = WindowDataset(series, mean, std)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        drop_last=False,
    )


def accumulate(pred, target, mean, std):
    pred_o = pred * std + mean
    true_o = target * std + mean
    err = pred_o - true_o
    abs_h = err.abs().sum(dim=(0, 2))
    sq_h = err.square().sum(dim=(0, 2))
    count_h = err.shape[0] * err.shape[2]
    return abs_h.detach(), sq_h.detach(), count_h


def scores_from(abs_h, sq_h, count):
    mae_h = (abs_h / count).tolist()
    rmse_h = torch.sqrt(sq_h / count).tolist()
    mae = float(abs_h.sum().item() / (count * len(mae_h)))
    rmse = float(torch.sqrt(sq_h.sum() / (count * len(rmse_h))).item())
    return {"mae": mae, "rmse": rmse, "mae_horizon": mae_h, "rmse_horizon": rmse_h}


@torch.no_grad()
def evaluate(model, loader, mean, std, device):
    model.eval()
    abs_h = torch.zeros(HORIZON, device=device)
    sq_h = torch.zeros(HORIZON, device=device)
    count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        a, s, c = accumulate(pred, y, mean, std)
        abs_h += a
        sq_h += s
        count += c
    return scores_from(abs_h, sq_h, count)


def train_one(graph, bundle, summary, epochs, device):
    set_seed(SEED)
    mean_np = bundle["mean"]
    std_np = bundle["std"]
    train_loader = make_loader(bundle["train"], mean_np, std_np, shuffle=True)
    val_loader = make_loader(bundle["val"], mean_np, std_np, shuffle=False)
    test_loader = make_loader(bundle["test"], mean_np, std_np, shuffle=False)

    model = STForecaster(n_nodes=bundle["train"].shape[1], graph=graph, alpha=ALPHA)
    if graph == "fixed":
        model.A_fixed.copy_(torch.from_numpy(bundle["A_hat"]))
    elif graph == "hybrid":
        model.A_fixed.copy_(torch.from_numpy(bundle["A_row"]))
    model.to(device)

    mean = torch.from_numpy(mean_np).to(device).view(1, 1, -1)
    std = torch.from_numpy(std_np).to(device).view(1, 1, -1)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_mae = float("inf")
    best_state = None
    best_epoch = -1
    wait = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        abs_h = torch.zeros(HORIZON, device=device)
        sq_h = torch.zeros(HORIZON, device=device)
        count = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            loss = (pred - y).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            a, s, c = accumulate(pred, y, mean, std)
            abs_h += a
            sq_h += s
            count += c
        train_scores = scores_from(abs_h, sq_h, count)
        val_scores = evaluate(model, val_loader, mean, std, device)
        scheduler.step(val_scores["mae"])
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_mae": train_scores["mae"],
            "val_mae": val_scores["mae"],
            "val_rmse": val_scores["rmse"],
        }
        history.append(row)
        print(
            f"{graph:9s} epoch {epoch:02d}  "
            f"train MAE {train_scores['mae']:.3f}  "
            f"val MAE {val_scores['mae']:.3f}  "
            f"val RMSE {val_scores['rmse']:.3f}",
            flush=True,
        )
        if val_scores["mae"] + 1e-4 < best_mae:
            best_mae = val_scores["mae"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"{graph}: early stop at epoch {epoch}", flush=True)
                break

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.to(device)
    val_scores = evaluate(model, val_loader, mean, std, device)
    test_scores = evaluate(model, test_loader, mean, std, device)
    CKPT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT / f"{graph}.pt"
    torch.save(
        {
            "graph": graph,
            "state_dict": best_state,
            "epoch": best_epoch,
            "alpha": ALPHA,
        },
        ckpt_path,
    )
    return {
        "graph": graph,
        "best_epoch": best_epoch,
        "epochs_ran": history[-1]["epoch"],
        "training_seconds": elapsed,
        "val": val_scores,
        "test": test_scores,
        "history": history,
        "checkpoint": str(ckpt_path),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def hardware():
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_name": "Intel Core i5-14400F",
        "ram_gb": 31.8,
        "gpu": "NVIDIA GeForce RTX 5070 installed, not used (training on CPU)",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["none", "fixed", "adaptive", "hybrid"], default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', os.cpu_count() or 8)))
    device = torch.device("cpu")
    bundle, summary = load_bundle()
    graphs = [args.only] if args.only else ["none", "fixed", "adaptive", "hybrid"]

    metrics_path = OUT / "metrics.json"
    if metrics_path.exists() and args.only:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "seed": SEED,
            "hardware": hardware(),
            "hyperparameters": {
                "hidden": 32,
                "embed_dim": 10,
                "history": HISTORY,
                "horizon": HORIZON,
                "batch_size": BATCH_SIZE,
                "max_epochs": args.epochs,
                "patience": PATIENCE,
                "lr": LR,
                "loss": "MAE",
                "optimizer": "Adam",
                "alpha": ALPHA,
                "normalization": summary["graph"]["normalization_formula"],
                "hybrid_fixed_component": "row-normalized (A+I)",
                "sparsification": "none; dense adaptive adjacency, gradients through the full row-wise softmax",
            },
            "models": {},
        }

    for graph in graphs:
        print(f"training {graph}", flush=True)
        result = train_one(graph, bundle, summary, args.epochs, device)
        if metrics_path.exists() and args.only:  # merge: parallel runs share this file
            payload["models"] = json.loads(metrics_path.read_text(encoding="utf-8"))["models"]
        payload["models"][graph] = result
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"saved {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
