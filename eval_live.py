"""Re-score the saved checkpoints on all 716 sensors and on 'live' sensors only.

A sensor is 'dead' in a split when it has no reading at all in that split
(prepare_data.py fills such a sensor with 0). The assignment asks for
forecasts on all 716 sensors, so the headline numbers in metrics.json keep
every sensor. This script adds the same scores with dead sensors excluded,
so the effect of the 43 all-zero sensors is visible. Output: outputs/metrics_live.json
"""

import json

import numpy as np
import torch

from analyze import load_model
from config import DATA_PROC, HISTORY, HORIZON, OUT


def main():
    d = np.load(DATA_PROC / "sd_15min.npz", allow_pickle=False)
    mean, std = d["mean"], d["std"]
    out = {}
    torch.set_num_threads(8)
    for split in ("val", "test"):
        s = d[split]
        dead = np.flatnonzero((s == 0).all(axis=0))
        live = np.setdiff1d(np.arange(s.shape[1]), dead)
        norm = ((s - mean) / std).astype(np.float32)
        n = s.shape[0] - HISTORY - HORIZON + 1
        out[split] = {"n_dead_sensors": int(len(dead)), "n_live_sensors": int(len(live)), "models": {}}
        for g in ("none", "fixed", "adaptive", "hybrid"):
            m = load_model(g, s.shape[1], d["A_hat"], d["A_row"])
            ae = np.zeros(s.shape[1])
            se = np.zeros(s.shape[1])
            c = 0
            with torch.no_grad():
                for i in range(0, n, 512):
                    idx = range(i, min(i + 512, n))
                    x = torch.from_numpy(np.stack([norm[j : j + HISTORY] for j in idx]))
                    y = np.stack([s[j + HISTORY : j + HISTORY + HORIZON] for j in idx])
                    e = m(x).numpy() * std + mean - y
                    ae += np.abs(e).sum((0, 1))
                    se += (e ** 2).sum((0, 1))
                    c += e.shape[0] * HORIZON
            out[split]["models"][g] = {
                "mae_all": float(ae.sum() / (c * len(ae))),
                "rmse_all": float(np.sqrt(se.sum() / (c * len(ae)))),
                "mae_live": float(ae[live].sum() / (c * len(live))),
                "rmse_live": float(np.sqrt(se[live].sum() / (c * len(live)))),
                "mae_dead": float(ae[dead].sum() / (c * len(dead))) if len(dead) else None,
            }
            print(split, g, out[split]["models"][g], flush=True)
    (OUT / "metrics_live.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
