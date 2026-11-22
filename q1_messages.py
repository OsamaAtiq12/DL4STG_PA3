"""Question 1: what a sum aggregation can and cannot remember.

Part (b) checks a base-(K+1) place-value message on every admissible
count triple. Parts (a) and (c) are closed-form and are recorded here
so the report and the numerical check stay in one place.
"""

import json

import numpy as np

from config import OUT


def affine_examples():
    """Two neighbourhoods with the same size and the same total trend."""
    neighbourhoods = {
        "A": np.array([-1, 1], dtype=int),
        "B": np.array([0, 0], dtype=int),
    }
    summary = {}
    for name, trends in neighbourhoods.items():
        summary[name] = {
            "trends": trends.tolist(),
            "n_v": int(trends.size),
            "S_v": int(trends.sum()),
            "n_steady": int(np.sum(trends == 0)),
        }
    return summary


def place_value_message(k):
    """phi(-1), phi(0), phi(+1) that store the three counts without carry."""
    base = k + 1
    phi = {-1: 1, 0: base, 1: base ** 2}
    return base, phi


def recover_counts(total, base):
    n_slow = int(total % base)
    n_steady = int((total // base) % base)
    n_fast = int(total // (base ** 2))
    return n_slow, n_steady, n_fast


def verify_place_value(k=8):
    base, phi = place_value_message(k)
    totals = {}
    n_checked = 0
    for n_nodes in range(1, k + 1):
        for n_slow in range(n_nodes + 1):
            for n_steady in range(n_nodes - n_slow + 1):
                n_fast = n_nodes - n_slow - n_steady
                total = (
                    n_slow * phi[-1] + n_steady * phi[0] + n_fast * phi[1]
                )
                key = int(total)
                if key in totals:
                    raise RuntimeError(f"collision at sum {key}")
                got = recover_counts(total, base)
                if got != (n_slow, n_steady, n_fast):
                    raise RuntimeError(f"decode failed for {(n_slow, n_steady, n_fast)}")
                totals[key] = [n_slow, n_steady, n_fast]
                n_checked += 1

    # Simpler target: count neighbours that are not steady.
    simple_failures = 0
    for n_nodes in range(1, k + 1):
        for n_slow in range(n_nodes + 1):
            for n_steady in range(n_nodes - n_slow + 1):
                n_fast = n_nodes - n_slow - n_steady
                simple_sum = n_slow * 1 + n_steady * 0 + n_fast * 1
                if simple_sum != n_slow + n_fast:
                    simple_failures += 1
    return {
        "K": k,
        "base": base,
        "phi": {"-1": phi[-1], "0": phi[0], "+1": phi[1]},
        "n_triples": n_checked,
        "unique_sums": len(totals),
        "all_recovered": n_checked == len(totals),
        "simple_phi": {"-1": 1, "0": 0, "+1": 1},
        "simple_failures": simple_failures,
    }


def check_max_witnesses():
    """Both witnesses must share one max vector but have different answers."""
    onehot = {-1: (1, 0, 0), 0: (0, 1, 0), 1: (0, 0, 1)}

    def agg_max(hood):
        return tuple(np.max([onehot[x] for x in hood], axis=0))

    def majority_slowing(hood):
        return sum(1 for x in hood if x == -1) > len(hood) / 2

    for a, b in (([0], [0, 0]),):
        assert agg_max(a) == agg_max(b) and len(a) != len(b)
    a, b = [-1, 1], [-1, -1, 1]
    assert agg_max(a) == agg_max(b) == (1, 0, 1)
    assert majority_slowing(a) is False and majority_slowing(b) is True


def aggregation_table():
    check_max_witnesses()
    """Decisions for the one-hot message, with explicit witnesses for every No."""
    return {
        "messages": {
            "-1": [1, 0, 0],
            "0": [0, 1, 0],
            "+1": [0, 0, 1],
        },
        "rows": [
            {
                "task": "count_steady",
                "sum": {"possible": True},
                "mean": {
                    "possible": False,
                    "vector": [0, 1, 0],
                    "neighbourhoods": [[0], [0, 0]],
                    "answers": [1, 2],
                },
                "max": {
                    "possible": False,
                    "vector": [0, 1, 0],
                    "neighbourhoods": [[0], [0, 0]],
                    "answers": [1, 2],
                },
            },
            {
                "task": "majority_slowing",
                "sum": {"possible": True},
                "mean": {"possible": True},
                "max": {
                    "possible": False,
                    "vector": [1, 0, 1],
                    "neighbourhoods": [[-1, 1], [-1, -1, 1]],
                    "answers": [False, True],
                },
            },
            {
                "task": "any_slowing",
                "sum": {"possible": True},
                "mean": {"possible": True},
                "max": {"possible": True},
            },
        ],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "affine_neighbourhoods": affine_examples(),
        "place_value": verify_place_value(8),
        "one_hot": aggregation_table(),
    }
    path = OUT / "q1_results.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
