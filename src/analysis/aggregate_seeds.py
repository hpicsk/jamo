"""Aggregate the multi-seed sweep into per-model spreads and paired-seed CIs.
Reloads the checkpoints of every seed in config.SEEDS (results/seeds/<seed>/
recognizer_*.pt), re-evaluates on the unseen-type and seen-type sets, and reports BOTH
crop-weighted and type-averaged exact-match accuracy per model, plus the
paired-across-seeds 95% CI for each comparison in PAIRS. The type-averaged
number is the mean over unseen block types of each type's own crop accuracy
-- a macro-average, NOT a count of types recovered, since most per-type
accuracies lie strictly between 0 and 1. The crop-weighted number weights by
corpus frequency (180 unseen types vs ~108k unseen-type crops), so the two
answer different questions and both are published.

Writes results/seeds/aggregate.json, the canonical multi-seed result that
gen_params and test_assertions consume, and results/seeds/<seed>/per_type_<model>.parquet,
the count of exactly read crops of every evaluation block type within each title
(common.titles), from which the intervals that allow for the sampling of block
types and for the titles are formed. Run from the repository root, once
per dataset:
    python src/analysis/aggregate_seeds.py                    # primary 71295
    JAMO_DATASET=504 python src/analysis/aggregate_seeds.py   # second corpus 504
Under JAMO_SPLIT=titlefold it runs once per corpus and fold (JAMO_FOLD), on the arms
named after the script or else all three, and pool_titlefolds.py pools the
per-type counts that it writes over the folds.
"""
import os
import sys
import json
import math

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (RESULT_DIR, SEEDS, DATASET, PANEL_KEYS, panel_without,
                    probe_arms, SPLIT_UNIT)
from common.stats import t_crit, paired_interval
from common.titles import TITLE_OF
from train.train_recognizer import (load_set, slot_ids, predict_triples, architecture,
                         Holistic, Triple, SlotDecoder, IDSDecoder, CCRCLIP)

DEV = "cuda:0"
BASE_MODELS = PANEL_KEYS + probe_arms(("ccrclip",))
# The five decoder probe arms, run on both corpora. On the primary corpus the
# extended budget raises the slot-attention decoder's crop-weighted seen-type
# accuracy across the seeds (the seed-only interval of slotattn18-slotattn on
# test_seen excludes 0, whereas the paper's interval, which adds the block
# types and the titles, does not). The second corpus shows whether that budget
# effect reproduces.
PROBE_MODELS = probe_arms(panel_without("ccrclip"))
# The fixed-attention variant, the mechanism ablation that splits the
# slot-attention decoder's gain on unseen combinations over the grapheme-decomposition
# classifier into what moving attention buys and what fixed maps buy. It runs
# on both corpora. On the second corpus it was trained after the primary
# corpus's result was known, with the comparison and what each outcome means
# for the paper fixed here before the run (2026-11-16):
#   slotattn - slotattn_frozen, held-out, type-averaged, the paper's interval:
#     excludes 0 above -> moving attention raises type-averaged held-out
#       accuracy on both corpora, and the paper states the mechanism for both;
#     includes 0, or excludes 0 below -> the mechanism claim is narrowed to the
#       primary corpus in every statement of it, and the second-corpus result
#       is reported in Results as a finding against the claim's generality.
#   slotattn_frozen - triple (both weightings), slotattn - slotattn_frozen
#     crop-weighted and on test_seen: reported as measured, no threshold.
# No constant, seed or recipe differs from the primary corpus's run.
# slotattn_frozen18 is the variant at the 3x budget, compared with slotattn18
# and triple18, so that the ablation is also read at the budget at which the
# other arms were retrained.
ABLATION_MODELS = ("slotattn_frozen",) + probe_arms(("slotattn_frozen",))
# Under JAMO_SPLIT=titlefold (common.config) the runs are the five-fold split by
# title of sec:holdout, which trains only the three arms of the mechanism
# comparison.
TITLE_MODELS = ("triple", "slotattn", "slotattn_frozen")
assert sys.argv[1:] == [] or SPLIT_UNIT == "titlefold", (
    f"arms can be named only under JAMO_SPLIT=titlefold, got {sys.argv[1:]}")
assert set(sys.argv[1:]) <= set(TITLE_MODELS), f"unknown arms {sys.argv[1:]}"
MODELS = (BASE_MODELS + PROBE_MODELS + ABLATION_MODELS
          if SPLIT_UNIT == "publication"
          else tuple(m for m in TITLE_MODELS if m in sys.argv[1:]) if sys.argv[1:]
          else TITLE_MODELS)
# holistic is aggregated on both corpora, because on 504 the floor it supplies
# to sec:corpus is a number entering a comparison and so must carry a
# spread like every other one.
# The paired comparisons. Decisive weighting per claim: compositional-
# generalization claims are judged type-averaged; all are reported both ways.
# The ccrclip18 pairs ask whether the matcher was budget-limited on unseen
# combinations (ccrclip18-ccrclip) and whether the six-epoch slot-attention
# decoder still leads the matcher at 3x budget (slotattn-ccrclip18). The
# ccrclip-vs-triple/featural/ids pairs are descriptive CIs: prose may assert an
# ordering between those pairs only when its CI excludes 0.
#
# The decoder-budget pairs. slotattn18-slotattn asks whether the slot-attention
# decoder was budget-limited, judged type-averaged on the unseen-type set and
# crop-weighted on the seen set. The five slotattn18-vs-*18 pairs re-test the
# lead with every arm at the same extended budget. The four remaining
# *18-minus-6-epoch pairs are descriptive CIs: they say whether the shared
# budget undertrained the whole panel or only some of it, which is what the
# five slotattn18-vs-*18 pairs have to be read against.
#
# The last two pairs are both judged type-averaged on the unseen-type set: the
# slot-attention decoder minus its fixed-attention variant
# (slotattn_frozen) is what moving attention buys, and the variant minus
# triple what fixed maps buy over one pooled feature. Together they partition the published slotattn-minus-triple gain.
# The two 18-suffixed pairs make the same partition of slotattn18-minus-triple18.
PAIRS = [("slotattn", "triple"), ("slotattn", "featural"), ("slotattn", "ids"),
         ("triple", "ids"), ("triple", "featural"),
         ("slotattn", "ccrclip"), ("ccrclip", "triple"),
         ("ccrclip", "featural"), ("ccrclip", "ids"),
         ("slotattn", "ccrclip18"), ("ccrclip18", "ccrclip"),
         ("slotattn18", "slotattn"),
         ("slotattn18", "holistic18"), ("slotattn18", "triple18"),
         ("slotattn18", "featural18"), ("slotattn18", "ids18"),
         ("slotattn18", "ccrclip18"),
         ("holistic18", "holistic"), ("triple18", "triple"),
         ("featural18", "featural"), ("ids18", "ids"),
         ("slotattn", "slotattn_frozen"), ("slotattn_frozen", "triple"),
         ("slotattn18", "slotattn_frozen18"), ("slotattn_frozen18", "triple18")]
EVAL_SETS = ("holdout_unseen_pubs", "test_seen")


def build(name, types, vocabs):
    arch = architecture(name)   # a probe arm is its architecture at 3x budget
    if arch == "holistic":
        return Holistic(len(types))
    if arch == "triple":
        return Triple(*(len(v) for v in vocabs))
    if arch in ("slotattn", "featural", "slotattn_frozen"):
        return SlotDecoder(arch, vocabs)
    if arch == "ccrclip":
        return CCRCLIP(vocabs)
    return IDSDecoder(vocabs)


def spread(vals):
    a = np.asarray(vals, dtype=float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "sd": sd, "n": len(a),
            "per_seed": [float(x) for x in a]}


def paired(rec, cells, name, weighting, a, b):
    """Paired 95% intervals for acc(a) - acc(b) on one eval set: lo/hi across
    the seeds alone, and lo_ci/hi_ci allowing for the sampling of the
    evaluation block types and for the titles as well
    (common.stats.paired_interval), the interval the paper prints."""
    da = np.asarray(rec[name][a][weighting], dtype=float)
    db = np.asarray(rec[name][b][weighting], dtype=float)
    d = da - db
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    t = t_crit(n)
    lo, hi = d.mean() - t * se, d.mean() + t * se
    counts, n_cell, cell_type, cell_title = cells[name]
    diff2, se2, lo2, hi2 = paired_interval(counts[a], counts[b], n_cell,
                                           cell_type, cell_title, weighting)
    assert abs(diff2 - d.mean()) < 1e-9, (
        f"{name} {a}-{b} {weighting}: per-type counts give {diff2}, the "
        f"per-seed accuracies {d.mean()}")
    return {"diff": float(d.mean()), "sd": sd, "lo": float(lo), "hi": float(hi),
            "excludes_0": bool(lo * hi > 0), "per_seed": [float(x) for x in d],
            "se_ci": float(se2), "lo_ci": float(lo2), "hi_ci": float(hi2),
            "excludes_0_ci": bool(lo2 * hi2 > 0)}


def main():
    # vocabulary + class->triple map from the training set (seed-independent)
    _, train_idx = load_set("train")
    types = sorted(train_idx["nfd"].unique())
    vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                   for c in ("L", "V", "T"))
    ts = slot_ids(train_idx, vocabs)
    first = train_idx.assign(_s=list(map(tuple, ts))) \
                     .drop_duplicates("nfd").set_index("nfd")["_s"]
    class_triples = torch.tensor([first[t] for t in types], dtype=torch.long)

    # eval sets are fixed on disk (seed-independent) -> load once
    sets = {}
    for name in EVAL_SETS:
        arr, idx = load_set(name)
        sets[name] = (arr, slot_ids(idx, vocabs),
                      idx["nfd"].to_numpy().astype(str),
                      idx["publication"].astype(str)
                      .map(TITLE_OF[DATASET]).to_numpy())

    rec = {name: {m: {"crop": [], "type": []} for m in MODELS} for name in sets}
    # Per block type, title and seed, how many of the cell's crops each model
    # reads exactly: the input of the interval that allows for the sampling of
    # the evaluation block types and for the titles. Each (seed, model) pair
    # writes its counts to results/seeds/<seed>/per_type_<model>.parquet once,
    # and a later run reads that file instead of reloading the checkpoint, so
    # the aggregate can be assembled from runs that finished at different
    # times. Cells are the sorted unique (type, title) pairs of each set.
    cell_index = {name: pd.MultiIndex.from_frame(
                      pd.DataFrame({"nfd": nfd, "title": title})
                      .drop_duplicates().sort_values(["nfd", "title"]))
                  for name, (_, _, nfd, title) in sets.items()}
    n_cell = {name: pd.Series(1, index=pd.MultiIndex.from_arrays([nfd, title]))
              .groupby(level=[0, 1]).sum().reindex(cell_index[name])
              .to_numpy(dtype=float)
              for name, (_, _, nfd, title) in sets.items()}
    # the per-type view of the cells, for the per-seed accuracies
    type_of = {name: cell_index[name].get_level_values("nfd").to_numpy()
               for name in sets}
    type_keys = {name: np.unique(type_of[name]) for name in sets}
    to_type = {name: (lambda k, name=name: pd.Series(k).groupby(type_of[name])
                      .sum().reindex(type_keys[name]).to_numpy(dtype=float))
               for name in sets}
    n_crops = {name: to_type[name](n_cell[name]) for name in sets}
    correct = {name: {m: [] for m in MODELS} for name in sets}
    missing = []
    for seed in SEEDS:
        sd_dir = os.path.join(RESULT_DIR, "seeds", str(seed))
        for m in MODELS:
            cache = os.path.join(sd_dir, f"per_type_{m}.parquet")
            if not os.path.exists(cache):
                ckpt = os.path.join(sd_dir, f"recognizer_{m}.pt")
                if not os.path.exists(ckpt):
                    missing.append(ckpt)
                    continue
                model = build(m, types, vocabs).to(DEV)
                model.load_state_dict(torch.load(ckpt, map_location=DEV))
                frames = []
                for name, (arr, true, nfd, title) in sets.items():
                    pred = predict_triples(model, m, arr, class_triples, DEV)
                    ok = (pred == true).all(1)
                    k = (pd.Series(ok.astype(float),
                                   index=pd.MultiIndex.from_arrays([nfd, title]))
                         .groupby(level=[0, 1]).sum().reindex(cell_index[name])
                         .to_numpy(dtype=float))
                    frames.append(pd.DataFrame({
                        "set": name,
                        "nfd": cell_index[name].get_level_values("nfd"),
                        "title": cell_index[name].get_level_values("title"),
                        "n": n_cell[name].astype(int), "correct": k.astype(int)}))
                pd.concat(frames, ignore_index=True).to_parquet(cache, index=False)
                del model
                torch.cuda.empty_cache()
            if missing:
                continue
            pt = pd.read_parquet(cache)
            assert "title" in pt.columns, (
                f"{cache} predates the title column; delete it so that this "
                f"script re-scores the checkpoint")
            for name in sets:
                d = (pt[pt["set"] == name].set_index(["nfd", "title"])
                     .reindex(cell_index[name]))
                assert (d["n"].to_numpy(dtype=float) == n_cell[name]).all(), (
                    f"{cache}: crop counts disagree with the evaluation set "
                    f"{name} on disk")
                k_cell = d["correct"].to_numpy(dtype=float)
                correct[name][m].append(k_cell)
                k = to_type[name](k_cell)
                rec[name][m]["crop"].append(float(k.sum() / n_crops[name].sum()))
                rec[name][m]["type"].append(float((k / n_crops[name]).mean()))
        print(f"seed {seed} done", flush=True)
    assert not missing, (
        "these checkpoints are missing, so their counts could not be formed; "
        "run the sweep first: " + ", ".join(missing))

    cells = {name: ({m: np.stack(correct[name][m]) for m in MODELS},
                    n_cell[name], type_of[name],
                    cell_index[name].get_level_values("title").to_numpy())
             for name in sets}

    out = {
        "dataset": DATASET, "seeds": list(SEEDS),
        "models": {name: {m: {w: spread(rec[name][m][w]) for w in ("crop", "type")}
                          for m in MODELS} for name in sets},
        "pairs": {name: {f"{a}-{b}": {w: paired(rec, cells, name, w, a, b)
                                      for w in ("crop", "type")}
                         for a, b in PAIRS if a in MODELS and b in MODELS}
                  for name in sets},
    }
    path = os.path.join(RESULT_DIR, "seeds", "aggregate.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)

    for name in sets:
        print(f"\n== {name} ({DATASET}) ==")
        for m in MODELS:
            c = out["models"][name][m]["crop"]
            t = out["models"][name][m]["type"]
            print(f"  {m:9s} crop {c['mean']*100:5.2f}+/-{c['sd']*100:.2f}   "
                  f"type {t['mean']*100:5.2f}+/-{t['sd']*100:.2f}")
        for key, pv in out["pairs"][name].items():
            for w in ("crop", "type"):
                p = pv[w]
                flag = "excl0" if p["excludes_0_ci"] else "CROSSES0"
                print(f"    {key:20s} {w:4s} {p['diff']*100:+6.2f} "
                      f"[{p['lo_ci']*100:+6.2f},{p['hi_ci']*100:+6.2f}] {flag}")


if __name__ == "__main__":
    main()
