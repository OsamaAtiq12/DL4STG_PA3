"""Question 5 and 6 figures, plus the learned-graph comparison."""

import utils.transport
import utils.session
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from config import ALPHA, DATA_PROC, FIG, HISTORY, HORIZON, OUT
from model import STForecaster

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 140, "savefig.dpi": 160})


def haversine_km(lat, lng):
    lat_r = np.radians(lat.astype(np.float64))
    lng_r = np.radians(lng.astype(np.float64))
    dlat = lat_r[:, None] - lat_r[None, :]
    dlng = lng_r[:, None] - lng_r[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * np.sin(dlng / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_model(graph, n_nodes, A_hat, A_row):
    model = STForecaster(n_nodes=n_nodes, graph=graph, alpha=ALPHA)
    if graph == "fixed":
        model.A_fixed.copy_(torch.from_numpy(A_hat))
    elif graph == "hybrid":
        model.A_fixed.copy_(torch.from_numpy(A_row))
    state = torch.load(OUT / "checkpoints" / f"{graph}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def learned_matrix(model):
    with torch.no_grad():
        return model.adaptive_adjacency().cpu().numpy()


def topk_indices(weights, k):
    masked = weights.copy()
    np.fill_diagonal(masked, -np.inf)
    return np.argpartition(-masked, kth=k - 1, axis=1)[:, :k]


def graph_stats(learned, road, dist, k=10):
    chosen = topk_indices(learned, k)
    rows = np.arange(learned.shape[0])[:, None]
    present = road[rows, chosen] > 0
    learned_dist = dist[rows, chosen]
    road_edges = np.argwhere(road > 0)
    road_dist = dist[road_edges[:, 0], road_edges[:, 1]]
    rng = np.random.default_rng(0)
    sample = rng.integers(0, learned.shape[0], size=(20000, 2))
    sample = sample[sample[:, 0] != sample[:, 1]]
    random_dist = dist[sample[:, 0], sample[:, 1]]
    off = ~np.eye(learned.shape[0], dtype=bool)
    rank_road = spearmanr(learned[off], road[off])
    rank_dist = spearmanr(learned[off], dist[off])
    return {
        "k": k,
        "fraction_of_top_k_present_in_road_graph": float(present.mean()),
        "fraction_of_top_k_absent_from_road_graph": float(1.0 - present.mean()),
        "median_km_top_k_learned": float(np.median(learned_dist)),
        "median_km_road_edges": float(np.median(road_dist)),
        "median_km_random_pairs": float(np.median(random_dist)),
        "spearman_learned_vs_road_weight": float(rank_road.statistic),
        "spearman_learned_vs_distance_km": float(rank_dist.statistic),
        "spearman_road_pvalue": float(rank_road.pvalue),
        "spearman_distance_pvalue": float(rank_dist.pvalue),
    }


def plot_learned(learned, road, lat):
    order = np.argsort(lat)
    learned_v = learned[np.ix_(order, order)]
    road_v = road[np.ix_(order, order)]
    top = np.zeros_like(learned_v)
    chosen = topk_indices(learned_v, 10)
    top[np.arange(top.shape[0])[:, None], chosen] = 1.0
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), constrained_layout=True)
    axes[0].imshow(road_v > 0, cmap="Greys", interpolation="nearest", aspect="auto")
    axes[0].set_title("Road graph, sensors ordered by latitude")
    axes[1].imshow(top, cmap="Greys", interpolation="nearest", aspect="auto")
    axes[1].set_title("Top-10 learned neighbours, same order")
    for ax in axes:
        ax.set_xlabel("Sensor (south to north)")
        ax.set_ylabel("Sensor (south to north)")
    path = FIG / "q5_learned_vs_road.png"
    fig.savefig(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    show = np.log10(learned + 1e-8)
    np.fill_diagonal(show, np.nan)
    image = ax.imshow(show, cmap="magma", interpolation="nearest", aspect="auto")
    ax.set_title("Learned adjacency, log10 weight")
    ax.set_xlabel("Sensor index")
    ax.set_ylabel("Sensor index")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="log10 softmax weight")
    heat_path = FIG / "q5_learned_heatmap.png"
    fig.savefig(heat_path)
    plt.close(fig)
    return str(path), str(heat_path)


def plot_curves(metrics):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for name, color in (
        ("none", "#7f7f7f"),
        ("fixed", "#1f4e79"),
        ("adaptive", "#c45911"),
        ("hybrid", "#2e7d32"),
    ):
        if name not in metrics["models"]:
            continue
        hist = metrics["models"][name]["history"]
        ax.plot(
            [row["epoch"] for row in hist],
            [row["val_mae"] for row in hist],
            color=color,
            lw=1.6,
            label=name,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (vehicles / 15 min)")
    ax.set_title("Validation error during training")
    ax.legend()
    path = FIG / "q6_validation_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def day_forecasts(model, series, mean, std, times, day):
    """Return positions plus horizon-1 and horizon-4 forecasts, shape (T_day, N)."""
    times = times.astype("datetime64[m]")
    day = np.datetime64(day)
    positions = np.flatnonzero((times >= day) & (times < day + np.timedelta64(1, "D")))
    if len(positions) < 90:
        raise RuntimeError(f"Not enough test steps on {day}.")
    norm = ((series - mean) / std).astype(np.float32)

    def predict_at(target_positions, horizon_index):
        out = np.full((len(positions), series.shape[1]), np.nan, dtype=np.float32)
        usable = []
        slots = []
        for slot, position in enumerate(positions):
            end = int(position) - horizon_index
            if end >= HISTORY:
                usable.append(norm[end - HISTORY : end])
                slots.append(slot)
        if not usable:
            return out
        batch = torch.from_numpy(np.stack(usable))
        with torch.no_grad():
            pred = model(batch).numpy()[:, horizon_index, :]
        pred = pred * std + mean
        out[np.array(slots)] = pred
        return out

    model.eval()
    return positions, predict_at(positions, 0), predict_at(positions, HORIZON - 1)


def plot_forecasts(bundle, summary, model, model_name, filename="q6_predicted_vs_actual.png"):
    sensors = summary["example_sensors"]
    day = "2021-06-15"
    positions, h1, h4 = day_forecasts(
        model, bundle["test"], bundle["mean"], bundle["std"], bundle["test_time"], day
    )
    clock = bundle["test_time"][positions].astype("datetime64[m]")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True, constrained_layout=True)
    for ax, sensor in zip(axes, sensors):
        index = sensor["index"]
        ax.plot(clock, bundle["test"][positions, index], color="black", lw=1.3, label="actual")
        ax.plot(clock, h1[:, index], color="#1f4e79", lw=1.1, label="predicted, +15 min")
        ax.plot(clock, h4[:, index], color="#c45911", lw=1.1, ls="--", label="predicted, +60 min")
        ax.set_ylabel("Flow")
        ax.set_title(f"Sensor {sensor['id']}  |  {sensor['fwy']} {sensor['direction']}")
    axes[0].legend(loc="upper right", ncol=3)
    nice = {
        "none": "temporal-only",
        "fixed": "STGNN, fixed adjacency",
        "adaptive": "STGNN, adaptive adjacency",
        "hybrid": "STGNN, hybrid adjacency",
    }.get(model_name, model_name)
    axes[-1].set_xlabel(f"15 June 2021, {nice}")
    fig.suptitle("Predicted and actual 15-minute flow")
    path = FIG / filename
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    bundle = np.load(DATA_PROC / "sd_15min.npz", allow_pickle=False)
    summary = json.loads((DATA_PROC / "summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    n_nodes = bundle["train"].shape[1]
    adaptive = load_model("adaptive", n_nodes, bundle["A_hat"], bundle["A_row"])
    learned = learned_matrix(adaptive)
    dist = haversine_km(bundle["lat"], bundle["lng"])
    stats = graph_stats(learned, bundle["A"], dist, k=10)
    compare_path, heat_path = plot_learned(learned, bundle["A"], bundle["lat"])
    curve_path = plot_curves(metrics)

    ranking = sorted(metrics["models"].items(), key=lambda item: item[1]["test"]["mae"])
    best_name = ranking[0][0]
    best = load_model(best_name, n_nodes, bundle["A_hat"], bundle["A_row"])
    forecast_path = plot_forecasts(bundle, summary, best, best_name)

    stgnn_path = plot_forecasts(
        bundle, summary, load_model("adaptive", n_nodes, bundle["A_hat"], bundle["A_row"]),
        "adaptive", "q6_predicted_vs_actual_adaptive.png",
    )
    payload = {
        "learned_graph": stats,
        "best_test_model": best_name,
        "figures": {
            "learned_vs_road": compare_path,
            "learned_heatmap": heat_path,
            "curves": curve_path,
            "forecast": forecast_path,
            "forecast_adaptive": stgnn_path,
        },
    }
    (OUT / "analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
