"""Question 2: a ring road and the direction of a moving slowdown."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIG, OUT

N_SENSORS = 40


def symmetric_step(x, a, b):
    return a * x + b * (np.roll(x, 1) + np.roll(x, -1))


def true_step(x):
    """Slowdown moves against the sensor index: x_i(t+1) = x_{i+1}(t)."""
    return np.roll(x, -1)


def fit_symmetric_impulse():
    """Least squares on the single-sensor impulse at index 20."""
    # Nonzero predictions are only at sensors 19, 20 and 21:
    # pred_19 = b, pred_20 = a, pred_21 = b. Target is (1, 0, 0).
    # SSE(a, b) = a^2 + (b - 1)^2 + b^2.
    a = 0.0
    b = 0.5
    sse = a**2 + (b - 1) ** 2 + b**2
    x = np.zeros(N_SENSORS)
    x[20] = 1.0
    pred = symmetric_step(x, a, b)
    target = true_step(x)
    numerical_sse = float(np.sum((pred - target) ** 2))
    return {
        "a": a,
        "b": b,
        "sse": sse,
        "numerical_sse": numerical_sse,
        "pred_19_20_21": pred[19:22].tolist(),
        "true_19_20_21": target[19:22].tolist(),
    }


def rollout(x0, n_steps, step_fn):
    frames = [x0.copy()]
    x = x0.copy()
    for _ in range(n_steps):
        x = step_fn(x)
        frames.append(x.copy())
    return np.stack(frames, axis=0)


def circular_centre(frame):
    """Sensor index of the circular mean. Index 0 and 39 are neighbours."""
    theta = 2 * np.pi * np.arange(frame.size) / frame.size
    angle = np.arctan2(np.sum(frame * np.sin(theta)), np.sum(frame * np.cos(theta)))
    index = (angle % (2 * np.pi)) * frame.size / (2 * np.pi)
    return float(index % frame.size)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    fit = fit_symmetric_impulse()
    a, b = fit["a"], fit["b"]

    idx = np.arange(N_SENSORS)
    x0 = np.exp(-((idx - 20) ** 2) / 8.0)
    sym = rollout(x0, 20, lambda x: symmetric_step(x, a, b))
    true = rollout(x0, 20, true_step)

    vmax = float(max(sym.max(), true.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    for ax, grid, title in (
        (axes[0], true, "True motion"),
        (axes[1], sym, "Symmetric layer"),
    ):
        image = ax.imshow(
            grid,
            origin="upper",
            aspect="auto",
            cmap="magma",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Sensor index")
        ax.set_ylabel("Time t")
        ax.set_xticks([0, 10, 20, 30, 39])
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="Slowdown")
    heatmap_path = FIG / "q2_bump_heatmaps.png"
    fig.savefig(heatmap_path)
    plt.close(fig)

    # Directional layer: copy the sensor ahead.
    directional = {"a": 0.0, "w_minus": 0.0, "w_plus": 1.0, "kernel": [0.0, 0.0, 1.0]}

    # History layer. Under either pure translation, x_i(t-1) equals the
    # current reading at the neighbour the pattern has just left.
    history = {"a": 0.0, "b": 1.0, "c": -1.0}

    def check_history(direction):
        rng = np.random.default_rng(0)
        x_prev = rng.normal(size=N_SENSORS)
        if direction == "backward":
            x_now = np.roll(x_prev, -1)
            x_next = np.roll(x_now, -1)
        else:
            x_now = np.roll(x_prev, 1)
            x_next = np.roll(x_now, 1)
        pred = (
            history["a"] * x_now
            + history["b"] * (np.roll(x_now, 1) + np.roll(x_now, -1))
            + history["c"] * x_prev
        )
        return float(np.max(np.abs(pred - x_next)))

    result = {
        "symmetric_fit": fit,
        "bump": {
            "true_centre_t0": circular_centre(true[0]),
            "true_centre_t20": circular_centre(true[20]),
            "sym_centre_t0": circular_centre(sym[0]),
            "sym_centre_t20": circular_centre(sym[20]),
            "true_max_t20": float(true[20].max()),
            "sym_max_t20": float(sym[20].max()),
            "true_peak_index_t20": int(np.argmax(true[20])),
            "sym_peak_index_t20": int(np.argmax(sym[20])),
        },
        "directional": directional,
        "history": history,
        "history_max_abs_error_backward": check_history("backward"),
        "history_max_abs_error_forward": check_history("forward"),
        "heatmap": str(heatmap_path),
    }
    path = OUT / "q2_results.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
