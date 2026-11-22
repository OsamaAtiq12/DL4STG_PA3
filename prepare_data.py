"""Build the San Diego 15-minute series and the road-distance graph.

LargeST publishes California flow as one HDF5 file per year, a sensor
metadata table, and an 8600 by 8600 road-distance adjacency matrix.
San Diego is PeMS District 11 (716 sensors). This script subsets that
district, resamples 5-minute flow to 15 minutes, and writes the arrays
the trainers read.
"""

import json
import shutil
import zipfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import AGGREGATION, DATA_PROC, DATA_RAW, FIG, N_NODES, OUT

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 140, "savefig.dpi": 160})


def unzip_raw():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name in ("ca_meta.zip", "ca_rn_adj.npy.zip", "ca_his_raw_2020.h5.zip", "ca_his_raw_2021.h5.zip"):
        path = DATA_RAW / name
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                target = DATA_RAW / Path(member.filename).name
                if target.exists() and target.stat().st_size == member.file_size:
                    continue
                print(f"extracting {target.name}", flush=True)
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)


def load_sd_meta():
    meta_path = DATA_RAW / "ca_meta.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Download ca_meta.zip into data/raw and rerun."
        )
    meta = pd.read_csv(meta_path)
    sd = meta[meta["District"] == 11].reset_index(drop=True)
    if len(sd) != N_NODES:
        raise RuntimeError(f"Expected {N_NODES} San Diego sensors, found {len(sd)}.")
    return sd


def _decode_labels(values):
    labels = []
    for value in values:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        labels.append(str(value).strip().strip("\x00"))
    return labels


def read_year(year, sensor_ids):
    """Read one CA year and keep only the San Diego columns.

    The California file is about 7 GB. Reading it in row chunks and
    keeping 716 columns avoids holding the full state array in memory.
    """
    path = DATA_RAW / f"ca_his_raw_{year}.h5"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. The 2020 and 2021 LargeST files are both required."
        )
    wanted = [str(sensor_id) for sensor_id in sensor_ids]
    with h5py.File(path, "r") as handle:
        columns = _decode_labels(handle["t/axis0"][:])
        lookup = {name: position for position, name in enumerate(columns)}
        missing = [sensor_id for sensor_id in wanted if sensor_id not in lookup]
        if missing:
            raise RuntimeError(f"{year}: {len(missing)} sensor ids are absent from the flow file.")
        positions = np.array([lookup[sensor_id] for sensor_id in wanted], dtype=int)
        values = handle["t/block0_values"]
        n_rows = int(values.shape[0])
        out = np.empty((n_rows, len(positions)), dtype=np.float32)
        for start in range(0, n_rows, 4096):
            stop = min(start + 4096, n_rows)
            out[start:stop] = values[start:stop][:, positions]
        timestamps = pd.to_datetime(np.asarray(handle["t/axis1"][:]))
    frame = pd.DataFrame(out, index=timestamps, columns=wanted)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_localize(None)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame


def describe_flow(frame):
    values = frame.to_numpy()
    finite = values[np.isfinite(values)]
    return {
        "n_rows": int(frame.shape[0]),
        "n_cols": int(frame.shape[1]),
        "n_missing": int(np.isnan(values).sum()),
        "missing_fraction": float(np.isnan(values).mean()),
        "min": float(np.min(finite)) if finite.size else None,
        "p50": float(np.median(finite)) if finite.size else None,
        "p95": float(np.quantile(finite, 0.95)) if finite.size else None,
        "max": float(np.max(finite)) if finite.size else None,
        "start": str(frame.index.min()),
        "end": str(frame.index.max()),
    }


def clean_and_resample(frame, how):
    """Interpolate inside this split only, then aggregate every three bins."""
    missing_before = int(frame.isna().sum().sum())
    cleaned = frame.interpolate(method="time", limit_direction="both")
    missing_after_interp = int(cleaned.isna().sum().sum())
    cleaned = cleaned.fillna(0.0)
    bin_sizes = cleaned.resample("15min").size()
    if how == "sum":
        out = cleaned.resample("15min").sum()
    elif how == "mean":
        out = cleaned.resample("15min").mean()
    else:
        raise ValueError(how)
    # Keep bins that contain the three original 5-minute samples.
    out = out.loc[bin_sizes == 3]
    return out.astype(np.float32), {
        "missing_before": missing_before,
        "missing_after_time_interpolation": missing_after_interp,
        "bins_not_equal_to_3": int((bin_sizes != 3).sum()),
        "n_15min": int(len(out)),
        "start": str(out.index.min()) if len(out) else None,
        "end": str(out.index.max()) if len(out) else None,
    }


def extract_adjacency(meta):
    path = DATA_RAW / "ca_rn_adj.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    full = np.load(path)
    index = meta["ID2"].to_numpy(dtype=int)
    adj = np.asarray(full[np.ix_(index, index)], dtype=np.float32)
    if adj.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"San Diego adjacency has shape {adj.shape}.")
    return adj


def normalize_adjacency(adj):
    """Return the matrix used by the fixed-graph model, plus diagnostics."""
    raw = np.array(adj, dtype=np.float64, copy=True)
    negative = int((raw < -1e-8).sum())
    raw = np.maximum(raw, 0.0)
    diag = raw.diagonal().copy()
    np.fill_diagonal(raw, 0.0)
    off = raw
    sym_err = float(np.max(np.abs(off - off.T)))
    symmetric = sym_err <= 1e-5
    tilde = off + np.eye(off.shape[0])
    degree = tilde.sum(axis=1)
    if symmetric:
        scale = np.zeros_like(degree)
        mask = degree > 0
        scale[mask] = 1.0 / np.sqrt(degree[mask])
        hat = (scale[:, None] * tilde * scale[None, :]).astype(np.float32)
        mode = "symmetric"
        formula = "D^{-1/2}(A+I)D^{-1/2}"
    else:
        scale = np.zeros_like(degree)
        mask = degree > 0
        scale[mask] = 1.0 / degree[mask]
        hat = (scale[:, None] * tilde).astype(np.float32)
        mode = "row"
        formula = "D_out^{-1}(A+I)"
    # Row-stochastic copy of the same self-looped road graph, used only
    # so the hybrid mix is a convex combination of two row-stochastic matrices.
    row_scale = np.zeros_like(degree)
    mask = degree > 0
    row_scale[mask] = 1.0 / degree[mask]
    row_hat = (row_scale[:, None] * tilde).astype(np.float32)
    neighbors = (off > 0).sum(axis=1)
    return {
        "A": off.astype(np.float32),
        "A_hat": hat,
        "A_row": row_hat,
        "info": {
            "negative_entries_clipped": negative,
            "diagonal_min": float(diag.min()),
            "diagonal_max": float(diag.max()),
            "diagonal_nonzero": int(np.count_nonzero(np.abs(diag) > 1e-8)),
            "off_diagonal_nonzero": int(np.count_nonzero(off)),
            "undirected_edges_if_symmetric": int(np.count_nonzero(off) // 2),
            "symmetric": bool(symmetric),
            "max_abs_asymmetry": sym_err,
            "normalization": mode,
            "normalization_formula": formula,
            "degree_min": int(neighbors.min()),
            "degree_max": int(neighbors.max()),
            "degree_mean": float(neighbors.mean()),
            "n_isolated": int(np.sum(neighbors == 0)),
            "A_min": float(off.min()),
            "A_max": float(off.max()),
        },
        "neighbors": neighbors,
    }


def choose_example_sensors(train, meta):
    means = train.mean(axis=0)
    order = np.argsort(means)
    # Low, typical, and high sensors that are not almost silent.
    picks = []
    for quantile in (0.15, 0.50, 0.90):
        position = int(np.clip(round(quantile * (len(order) - 1)), 0, len(order) - 1))
        picks.append(int(order[position]))
    return picks


def neighborhood_report(adj, meta, neighbors):
    target = int(np.argsort(np.abs(neighbors - np.median(neighbors)))[0])
    binary = adj > 0
    one = np.flatnonzero(binary[target])
    if len(one) == 0:
        two = np.array([], dtype=int)
    else:
        reachable = binary[one].any(axis=0)
        two = np.flatnonzero(reachable)
        two = np.setdiff1d(two, np.append(one, target), assume_unique=False)
    row = meta.iloc[target]
    return {
        "index": target,
        "id": str(row["ID"]),
        "lat": float(row["Lat"]),
        "lng": float(row["Lng"]),
        "fwy": str(row["Fwy"]),
        "direction": str(row["Direction"]),
        "lanes": int(row["Lanes"]) if not pd.isna(row["Lanes"]) else None,
        "n_one_hop": int(len(one)),
        "n_two_hop_only": int(len(two)),
        "n_within_two_hops": int(len(one) + len(two)),
        "fraction_of_network_within_two_hops": float((len(one) + len(two)) / adj.shape[0]),
        "one_hop_indices": one.tolist(),
        "two_hop_indices": two.tolist(),
    }


def plot_week(train, times, meta, sensor_idx):
    start = pd.Timestamp("2020-01-13 00:00:00")
    end = start + pd.Timedelta(days=7)
    mask = (times >= start) & (times < end)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, constrained_layout=True)
    for ax, index in zip(axes, sensor_idx):
        row = meta.iloc[index]
        ax.plot(times[mask], train[mask, index], color="#1f4e79", lw=0.8)
        ax.set_ylabel("Flow")
        ax.set_title(
            f"Sensor {row['ID']}  |  {row['Fwy']} {row['Direction']}  |  "
            f"({row['Lat']:.3f}, {row['Lng']:.3f})"
        )
    axes[-1].set_xlabel("Time (week of 13 January 2020)")
    fig.suptitle("15-minute traffic flow, three San Diego sensors")
    path = FIG / "q3_week_three_sensors.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_adjacency(adj):
    fig, ax = plt.subplots(figsize=(6.6, 5.4), constrained_layout=True)
    image = ax.imshow(adj, cmap="magma", interpolation="nearest", vmin=0, vmax=max(float(adj.max()), 1e-6))
    ax.set_title("San Diego road-distance adjacency")
    ax.set_xlabel("Sensor index")
    ax.set_ylabel("Sensor index")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Connection strength")
    path = FIG / "q3_adjacency_heatmap.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return str(path)


def plot_degree(neighbors):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.hist(neighbors, bins=30, color="#1f4e79", edgecolor="white")
    ax.axvline(neighbors.mean(), color="#c45911", lw=1.5, label=f"mean {neighbors.mean():.1f}")
    ax.set_xlabel("Number of neighbours")
    ax.set_ylabel("Number of sensors")
    ax.set_title("Degree distribution of the San Diego graph")
    ax.legend()
    path = FIG / "q3_degree_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_neighborhood(meta, report):
    lat = meta["Lat"].to_numpy()
    lng = meta["Lng"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    two = np.array(report["two_hop_indices"], dtype=int)
    one = np.array(report["one_hop_indices"], dtype=int)
    if len(two):
        ax.scatter(lng[two], lat[two], s=12, c="#9dc3e6", label="two-hop", zorder=2)
    if len(one):
        ax.scatter(lng[one], lat[one], s=22, c="#c45911", label="one-hop", zorder=3)
    ax.scatter(
        [report["lng"]],
        [report["lat"]],
        s=70,
        c="#1f4e79",
        marker="*",
        label="selected sensor",
        zorder=4,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Neighbourhood of sensor {report['id']}")
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    path = FIG / "q3_neighborhood_map.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    unzip_raw()
    meta = load_sd_meta()
    sensor_ids = meta["ID"].tolist()

    flow_stats = {}
    years = {}
    for year in (2020, 2021):
        frame = read_year(year, sensor_ids)
        flow_stats[str(year)] = describe_flow(frame)
        years[year] = frame
        by_hour = frame.groupby(frame.index.hour).mean().mean(axis=1).reindex(range(24))
        flow_stats[str(year)]["mean_by_hour"] = [None if pd.isna(by_hour.loc[hour]) else float(by_hour.loc[hour]) for hour in range(24)]
        print(year, {k: v for k, v in flow_stats[str(year)].items() if k != "mean_by_hour"})

    # The assignment asks for a sum when the series is an interval count.
    # LargeST stores PeMS flow. A 95th percentile of a few hundred vehicles
    # per 5 minutes is a count, not an hourly rate. Bail out if the file
    # looks like an hourly rate so the units are not silently wrong.
    p95 = max(flow_stats["2020"]["p95"], flow_stats["2021"]["p95"])
    if AGGREGATION == "sum" and p95 > 1500:
        raise RuntimeError(
            f"95th percentile is {p95:.1f}. That looks like an hourly rate; "
            "use mean aggregation instead of a sum."
        )

    combined = pd.concat([years[2020], years[2021]]).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    splits = {
        "train": combined.loc["2020-01-01":"2020-12-31 23:59:59"],
        "val": combined.loc["2021-01-01":"2021-03-31 23:59:59"],
        "test": combined.loc["2021-04-01":"2021-12-31 23:59:59"],
    }
    arrays = {}
    times = {}
    split_info = {}
    for name, frame in splits.items():
        if frame.empty:
            raise RuntimeError(f"{name} split is empty.")
        resampled, info = clean_and_resample(frame, AGGREGATION)
        arrays[name] = resampled.to_numpy(dtype=np.float32)
        times[name] = resampled.index.to_numpy(dtype="datetime64[ns]")
        split_info[name] = info
        print(name, info, "shape", arrays[name].shape)

    graph = normalize_adjacency(extract_adjacency(meta))
    sensor_idx = choose_example_sensors(arrays["train"], meta)
    example_sensors = []
    for index in sensor_idx:
        row = meta.iloc[index]
        example_sensors.append(
            {
                "index": int(index),
                "id": str(row["ID"]),
                "lat": float(row["Lat"]),
                "lng": float(row["Lng"]),
                "fwy": str(row["Fwy"]),
                "direction": str(row["Direction"]),
                "mean_train_flow": float(arrays["train"][:, index].mean()),
            }
        )
    neighbourhood = neighborhood_report(graph["A"], meta, graph["neighbors"])

    mean = arrays["train"].mean(axis=0).astype(np.float32)
    std = arrays["train"].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    np.savez_compressed(
        DATA_PROC / "sd_15min.npz",
        train=arrays["train"],
        val=arrays["val"],
        test=arrays["test"],
        train_time=times["train"],
        val_time=times["val"],
        test_time=times["test"],
        mean=mean,
        std=std,
        A=graph["A"],
        A_hat=graph["A_hat"],
        A_row=graph["A_row"],
        sensor_ids=np.array([str(s) for s in sensor_ids]),
        lat=meta["Lat"].to_numpy(dtype=np.float32),
        lng=meta["Lng"].to_numpy(dtype=np.float32),
    )
    meta.to_csv(DATA_PROC / "sd_meta.csv", index=False)

    week_path = plot_week(arrays["train"], pd.DatetimeIndex(times["train"]), meta, sensor_idx)
    released = np.array(graph["A"], copy=True)
    np.fill_diagonal(released, 1.0)
    adj_path = plot_adjacency(released)
    deg_path = plot_degree(graph["neighbors"])
    map_path = plot_neighborhood(meta, neighbourhood)

    summary = {
        "aggregation": AGGREGATION,
        "aggregation_reason": (
            "PeMS flow in LargeST is the vehicle count in each 5-minute bin. "
            "Summing the three bins produces the vehicle count in 15 minutes. "
            "An average would report a 5-minute count and would not match a "
            "15-minute physical total."
        ),
        "units": "vehicles per 15 minutes",
        "missing_value_handling": (
            "NaNs are counted on the raw 5-minute series. Each chronological "
            "split is interpolated along time on its own, so a gap is never "
            "filled from another split. Any sample that is still missing after "
            "that interpolation, including a sensor that is missing for the "
            "whole split, is set to 0. Zeros that were already present are "
            "kept, because a quiet night is a real count."
        ),
        "flow_5min": flow_stats,
        "splits": split_info,
        "graph": graph["info"],
        "normalization_statistics": "per-sensor mean and standard deviation from the 2020 training split only",
        "example_sensors": example_sensors,
        "neighbourhood": {
            key: value
            for key, value in neighbourhood.items()
            if key not in {"one_hop_indices", "two_hop_indices"}
        },
        "figures": {
            "week": week_path,
            "adjacency": adj_path,
            "degree": deg_path,
            "neighbourhood": map_path,
        },
    }
    # The index lists are useful for the map and are already plotted.
    (DATA_PROC / "neighbourhood.json").write_text(json.dumps(neighbourhood), encoding="utf-8")
    (DATA_PROC / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["graph"], indent=2))
    print("wrote", DATA_PROC / "sd_15min.npz")


if __name__ == "__main__":
    main()
