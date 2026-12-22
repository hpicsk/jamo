"""Pool the five-fold split by title over its folds, for one corpus.

Each title is tested in exactly one fold, so the folds' (block type, title)
cells of the unseen-type set are disjoint. For each seed they are concatenated,
and common.stats.paired_interval then forms the paper's interval (seeds, block
types, delete-one-title jackknife over every title of the corpus). Pooled, the
unseen-type set is every manuscript crop of the scored types, each read by a
recognizer that did not train on its title.

Scored types are the published unseen-type list (copied into every fold by
build_splits.py) less two groups. One is every type ineligible in some fold's
training publications (that fold's titlefold.json). The other is every type
with a yesieung initial (U+114C): on the second corpus every arm reads seen
yesieung types at about a quarter of the rate of other seen types, so the image
does not carry the label. The reading that keeps the yesieung types is reported
beside the decisive one.

For each pair of named arms the script prints both weightings and both readings
under two intervals: the paper's, and the paper's with the fourth variance
term of app:intervals, a delete-one-group jackknife over the group of each type
(its medial if the medial is obsolete, else its initial). The output keys name
that reading the family reading. The reference lead L of a
pair is its type-averaged difference on the publication split over the same
scored types. Each type-averaged decisive interval is read as one of four
outcomes: (a) the lower limit exceeds 0; (d) the upper limit lies below 0;
(b) otherwise, the upper limit lies below L; (c) otherwise.

Run from the repository root, once per corpus, after aggregate_seeds.py has
written the per-type counts of every named arm in every fold:
    python src/analysis/pool_titlefolds.py slotattn slotattn_frozen
    JAMO_DATASET=504 python src/analysis/pool_titlefolds.py slotattn slotattn_frozen
Writes titlefold/pooled.json under the corpus's data directory.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (DATA_DIR, SEEDS, TITLE_FOLDS, TITLE_FOLD_SUBDIR,
                           PUBLISHED_SPLIT_DIR, fold_root)
from common.jamo_norm import obsolete_group
from common.stats import t_crit, paired_interval, group_term

UNSEEN = "holdout_unseen_pubs"
YESIEUNG = "ᅌ"
ARMS = ("triple", "slotattn", "slotattn_frozen")
# Pairs in the order of the run's note: the decisive one, then the one that
# decides only the lead over the classifier, then the one reported as measured.
PAIRS = (("slotattn", "slotattn_frozen"), ("slotattn", "triple"),
         ("slotattn_frozen", "triple"))


def read_counts(seed_dir, arm):
    """(nfd, title) cells of the unseen-type set: crops n and exactly read crops."""
    p = pd.read_parquet(os.path.join(seed_dir, f"per_type_{arm}.parquet"))
    return p[p["set"] == UNSEEN].set_index(["nfd", "title"]).sort_index()


def stack(dirs_of_seed, arm):
    """Cells concatenated over the given result directories, (seeds, cells)
    correct counts, and the crop count of each cell."""
    frames = []
    for seed in SEEDS:
        parts = [read_counts(os.path.join(d, str(seed)), arm)
                 for d in dirs_of_seed]
        f = pd.concat(parts)
        assert not f.index.duplicated().any(), (
            f"{arm} seed {seed}: a (type, title) cell occurs in two folds")
        frames.append(f.sort_index())
    idx = frames[0].index
    for f in frames[1:]:
        assert f.index.equals(idx) and (f["n"] == frames[0]["n"]).all(), (
            f"{arm}: evaluation cells differ between seeds")
    return idx, frames[0]["n"].to_numpy(float), np.stack(
        [f["correct"].to_numpy(float) for f in frames])


def interval(ca, cb, n, types, titles, weighting, keep):
    """The paper's interval and the family reading on the kept cells, in points."""
    ca, cb, n, types, titles = ca[:, keep], cb[:, keep], n[keep], types[keep], titles[keep]
    diff, se, lo, hi = paired_interval(ca, cb, n, types, titles, weighting)
    groups = np.array([obsolete_group(t) for t in types])
    se4 = (se ** 2 + group_term(ca, cb, n, types, groups, weighting)) ** 0.5
    t = t_crit(ca.shape[0])
    return {"diff": 100 * diff, "lo": 100 * lo, "hi": 100 * hi, "se": 100 * se,
            "lo_family": 100 * (diff - t * se4), "hi_family": 100 * (diff + t * se4),
            "se_family": 100 * se4, "types": int(len(np.unique(types))),
            "titles": int(len(np.unique(titles)))}


def outcome(lo, hi, ref):
    assert ref > 0, f"reference lead {ref:+.2f} is not a lead; no outcome is read"
    return "a" if lo > 0 else "d" if hi < 0 else "b" if hi < ref else "c"


def main():
    arms = sys.argv[1:]
    assert arms and set(arms) <= set(ARMS), f"name arms from {ARMS}, got {arms}"
    folds = [fold_root(k) for k in range(TITLE_FOLDS)]
    records = [json.load(open(os.path.join(r, "splits", "titlefold.json")))
               for r in folds]
    held = json.load(open(os.path.join(PUBLISHED_SPLIT_DIR, "holdout_types.json")))["held"]
    for r in folds:
        assert json.load(open(os.path.join(r, "splits", "holdout_types.json")))["held"] == held, (
            f"{r}: unseen-type list differs from the published one")
    listed = {h["nfd"] for h in held}
    ineligible = set().union(*(r["ineligible_unseen_types"] for r in records))
    yesieung = {t for t in listed if YESIEUNG in t}
    readings = {"decisive": listed - ineligible - yesieung,
                "with_yesieung": listed - ineligible}

    cells = {}
    for arm in arms:
        cells[arm] = stack([os.path.join(r, "results", "seeds") for r in folds], arm)
        idx = cells[arm][0]
        for k, rec in enumerate(records):
            assert set(read_counts(os.path.join(folds[k], "results", "seeds", str(SEEDS[0])),
                                   arm).index.get_level_values("title")) <= set(rec["test_titles"]), (
                f"fold {k}: unseen-type cells of titles outside the fold's test titles")
        assert set(idx.get_level_values("nfd")) <= listed
    idx0, n0, _ = cells[arms[0]]
    for arm in arms[1:]:
        assert cells[arm][0].equals(idx0) and (cells[arm][1] == n0).all(), (
            f"{arm} and {arms[0]} were scored on different cells")
    types = idx0.get_level_values("nfd").to_numpy().astype(str)
    titles = idx0.get_level_values("title").to_numpy().astype(str)

    pub_dir = os.path.join(DATA_DIR, "results", "seeds")
    out = {"dataset_dir": DATA_DIR, "arms": arms, "seeds": list(SEEDS),
           "listed": len(listed), "ineligible": sorted(ineligible),
           "yesieung": len(yesieung), "titles": int(len(np.unique(titles))),
           "crops": {name: int(n0[np.isin(types, list(keep))].sum())
                     for name, keep in readings.items()},
           "pairs": {}}
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        ca, cb = cells[a][2], cells[b][2]
        pa, pb = stack([pub_dir], a), stack([pub_dir], b)
        assert pa[0].equals(pb[0])
        p_types = pa[0].get_level_values("nfd").to_numpy().astype(str)
        p_titles = pa[0].get_level_values("title").to_numpy().astype(str)
        res = {}
        for name, keep_types in readings.items():
            keep = np.isin(types, list(keep_types))
            p_keep = np.isin(p_types, list(keep_types))
            for w in ("type", "crop"):
                r = interval(ca, cb, n0, types, titles, w, keep)
                ref = interval(pa[2], pb[2], pa[1], p_types, p_titles, w, p_keep)
                r["published_split"] = ref
                if w == "type" and ref["diff"] > 0:
                    r["outcome"] = outcome(r["lo"], r["hi"], ref["diff"])
                    r["outcome_family"] = outcome(r["lo_family"], r["hi_family"], ref["diff"])
                res[f"{name}/{w}"] = r
        out["pairs"][f"{a}-{b}"] = res

    path = os.path.join(DATA_DIR, TITLE_FOLD_SUBDIR, "pooled.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{DATA_DIR}: {out['titles']} titles; scored types "
          f"{len(readings['decisive'])} (decisive), {len(readings['with_yesieung'])} "
          f"(with yesieung); ineligible {sorted(ineligible)}")
    for key, res in out["pairs"].items():
        for name, r in res.items():
            ref = r["published_split"]
            tag = (f"  outcome ({r['outcome']}) / family ({r['outcome_family']})"
                   if "outcome" in r else "")
            print(f"  {key:26s} {name:20s} {r['diff']:+6.2f} [{r['lo']:+6.2f}, {r['hi']:+6.2f}]"
                  f"  family [{r['lo_family']:+6.2f}, {r['hi_family']:+6.2f}]"
                  f"  L {ref['diff']:+6.2f}{tag}")
    print("wrote", path)


if __name__ == "__main__":
    main()
