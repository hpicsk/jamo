"""Aggregate the per-seed snap-to-training rate into mean +/- sd over the seed
set config.SEEDS, a companion to aggregate_seeds.py.

aggregate_seeds.py re-evaluates checkpoints to produce the exact-match spreads
and the per-type counts behind every interval. This script instead reads the
already-written per-seed recognizer_error_analysis_<model>.json files and
reports, for the slot-attention decoder and the sequence decoder, which
sec:ranking compares, the share of their wrong predictions on unseen combinations that name a
block type the training set contains, as a mean +/- sd across config.SEEDS. It
computes no paired comparison.

Writes results/seeds/diagnostics.json for the primary corpus, the only corpus
the paper reads it on. Run from the repository root:
    python src/analysis/aggregate_diagnostics.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import RESULT_DIR, SEEDS, DATASET

# The two decoders whose snap-to-training rates sec:ranking prints.
MODELS_EA = ("slotattn", "ids")


def spread(vals):
    """mean, sample sd (ddof=1), per-seed list -- mirrors aggregate_seeds.spread."""
    n = len(vals)
    mean = sum(vals) / n
    sd = (sum((x - mean) ** 2 for x in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "n": n, "per_seed": list(vals)}


def seed_dir(seed):
    return os.path.join(RESULT_DIR, "seeds", str(seed))


def load(seed, kind, model):
    return json.load(open(os.path.join(seed_dir(seed), f"recognizer_{kind}_{model}.json")))


def collect(getter, models):
    """getter(per_seed_json) -> float, aggregated across seeds per model."""
    return {m: spread([getter(m, s) for s in SEEDS]) for m in models}


def main():
    assert DATASET == "71295", (
        "the paper reads the snap-to-training rate on the primary corpus only")
    ea = {(m, s): load(s, "error_analysis", m) for m in MODELS_EA for s in SEEDS}
    snap = lambda m, s: ea[(m, s)]["snap_to_seen"]["pred_in_train_inventory_when_wrong"]
    out = {"dataset": DATASET, "seeds": list(SEEDS),
           "snap_when_wrong": collect(snap, MODELS_EA)}
    path = os.path.join(RESULT_DIR, "seeds", "diagnostics.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
