"""Replay saved sparse-history checkpoints on their original validation users."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.yahoo_em.data import PREFIX
from .model import ContextDeepFM
from .profiles import ARMS, ProfilePriors
from .readout_metrics import evaluate_readouts, paired_mae
from .run import build_context, predict_rows


def load_validation_rows(raw_file, validation_ids, original_ids):
    ids = list(validation_ids)
    if len(set(ids)) != len(ids) or not set(ids).issubset(original_ids):
        raise ValueError("Invalid validation IDs")
    lookup = {uid: i for i, uid in enumerate(ids)}
    raw = np.loadtxt(raw_file, dtype=int)
    rows = sorted((lookup[u], i-1, y-1) for u, i, y in raw if u in lookup)
    rows = np.asarray(rows, dtype=int)
    if len(rows) != 10 * len(ids) or not np.all(np.bincount(rows[:, 0]) == 10):
        raise ValueError("Expected ten validation ratings per user")
    return rows


def check_replay(measured, stored, checkpoint):
    diff = abs(measured - stored)
    if not diff <= 1e-5:
        raise ValueError(f"{checkpoint}: validation MAE {measured} differs from saved {stored}")
    return diff


def run(root, data, device, out):
    cfg = json.loads((root / "config.json").read_text())
    args = cfg["args"]
    raw = Path(data or args["data"]) / (PREFIX + "test.txt")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != cfg["audit"]["sha256"]["test"]:
        raise ValueError("Random-song file differs from training")
    val = np.array(json.loads((root / "splits.json").read_text())["validation"])
    with np.load(root / "contexts.npz") as ctx:
        ids = ctx["original_ids"]
        rows = load_validation_rows(raw, val, ids)
        lookup = {uid: i for i, uid in enumerate(ids)}
        idx = [lookup[uid] for uid in val]
        items, stars = ctx["items"][idx], ctx["stars"][idx]
        profiles = ProfilePriors({a: ctx[a][idx] for a in ARMS}, ctx["strength"][idx],
                                 ctx["fold"][idx], ctx["donor_id"][idx], [])
    torch.set_num_threads(args["threads"])
    results, contrasts, summary = [], [], []
    for k in args["budgets"]:
        for seed in args["seeds"]:
            by_arm = {}
            for arm in ARMS:
                folder = root / f"seed_{seed}" / f"k_{k}" / arm
                ckpt = folder / "best.pt"
                model = ContextDeepFM(cfg["audit"]["n_items"], args["dim"], args["hidden"]).to(device)
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                context = build_context(items[:, :k], stars[:, :k], profiles.features(arm, stars[:, :k]), device)
                scores = evaluate_readouts(rows, predict_rows(model, context, rows, args["batch_users"]), val)
                stored = json.loads((folder / "selection.json").read_text())["validation_mae"]
                gap = check_replay(scores["expectation"][0]["mae"], stored, ckpt)
                by_arm[arm] = scores
                results.append(dict(k=k, seed=seed, arm=arm, replay_error=gap,
                                    **{rule: record[0] for rule, record in scores.items()}))
            for rule in ("expectation", "median"):
                for control in ("global", "shuffled"):
                    diff = paired_mae(by_arm["own"][rule][1], by_arm[control][rule][1], seed=seed)
                    contrasts.append(dict(k=k, seed=seed, readout=rule, control=control, **diff))
        for rule in ("expectation", "median"):
            means = {a: float(np.mean([r[rule]["mae"] for r in results if r["k"] == k and r["arm"] == a]))
                     for a in ARMS}
            summary.append(dict(k=k, readout=rule, **means))
            print(summary[-1], flush=True)
    report = dict(split="validation", smoke=bool(args["smoke_users_per_group"]),
                  constant_one_mae=float(rows[:, 2].mean()), users=len(val), ratings=len(rows),
                  mean_mae=summary, runs=results, own_minus_control=contrasts)
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Completed: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = p.parse_args()
    run(a.run_dir, a.data, a.device, a.output)
