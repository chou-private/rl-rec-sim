"""Validation MAE for two decisions made from the same five star probabilities."""
import numpy as np

from .evaluation import evaluate_rows


def evaluate_readouts(rows, probabilities, original_user_ids=None):
    """Return {readout: (overall metrics, per-user metrics)} on aligned rows.

    The expectation exactly follows the original checkpoint selection rule.
    The median is the lowest star reaching half the row's total mass. Using
    the actual total handles the rounding of probabilities stored in float32.
    """
    rows = np.asarray(rows)
    p = np.asarray(probabilities, dtype=np.float64)
    expected_metrics, expected_users = evaluate_rows(rows, p, original_user_ids=original_user_ids)
    expectation = p @ np.arange(1, 6)
    cdf = np.cumsum(p, axis=1)
    median = 1 + (cdf < 0.5 * cdf[:, -1:]).sum(axis=1)
    error = np.abs(median - (rows[:, 2] + 1))

    user_ids, indices, counts = np.unique(rows[:, 0], return_inverse=True, return_counts=True)
    median_maes = np.bincount(indices, weights=error) / counts
    records = {"expectation": [], "median": []}
    for record, uid, median_mae in zip(expected_users, user_ids, median_maes):
        if record["user_index"] != uid:
            raise ValueError("User order differs between readouts")
        identity = {key: record[key] for key in ("user_index", "n_ratings", "target_sha256")}
        if original_user_ids is not None:
            identity["original_user_id"] = record["original_user_id"]
        records["expectation"].append(dict(identity, mae=record["mae"]))
        records["median"].append(dict(identity, mae=float(median_mae)))

    common = {"n_users": len(user_ids), "n_ratings": len(rows)}
    return {
        "expectation": (dict(common, mae=expected_metrics["mae"],
                             predicted_one_star_fraction=float(np.mean(expectation == 1))),
                        records["expectation"]),
        "median": (dict(common, mae=float(error.mean()),
                        median_star_counts=np.bincount(median, minlength=6)[1:].tolist(),
                        predicted_one_star_fraction=float(np.mean(median == 1))),
                   records["median"]),
    }


def paired_mae(left_users, right_users, *, seed=20261123, reps=2000):
    """User-paired MAE difference (left minus right) and percentile interval."""
    left = sorted(left_users, key=lambda row: row["user_index"])
    right = sorted(right_users, key=lambda row: row["user_index"])
    def identity(row):
        return (row["user_index"], row.get("original_user_id"), row["target_sha256"], row["n_ratings"])

    if (not left or len(left) != len(right) or reps < 1
            or len({row["user_index"] for row in left}) != len(left)
            or any(identity(a) != identity(b) for a, b in zip(left, right))):
        raise ValueError("Paired MAE requires matching users, songs, labels and positive repetitions")
    delta = np.array([a["mae"] - b["mae"] for a, b in zip(left, right)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for start in range(0, reps, 128):
        n = min(128, reps - start)
        means[start:start + n] = rng.choice(delta, (n, len(delta)), replace=True).mean(axis=1)
    return {"difference": float(delta.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "users": len(left)}
