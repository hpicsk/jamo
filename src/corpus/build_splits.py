"""Construct the publication-disjoint split and the compositional holdout.

Implements both halves of sec:holdout:
- the publication-disjoint train/val/test (the official split shares all
  validation publications with training);
- unseen obsolete-jamo *combinations* whose *components* remain in
  training, stratified by combination frequency.

Scope is the manuscript (필사본) subset (sec:corpus). Under JAMO_SPLIT=titlefold the titles are dealt into common.config.TITLE_FOLDS
folds, fold JAMO_FOLD is the test set, validation publications come from the
other folds, and the published unseen-type list is copied rather than drawn
(titlefold_split below).
"""

import json
import os
import random
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CHAR_TABLE, SPLIT_DIR, SEED, PUB_SPLIT_FRACTIONS,
                    HOLDOUT_BANDS, HOLDOUT_PER_BAND,
                    MIN_COMPONENT_TYPES, MIN_COMPONENT_TOKENS, DATASET, SPLIT_UNIT,
                    TITLE_FOLDS, PUBLISHED_SPLIT_DIR)
from common.titles import TITLE_OF


def components(nfd):
    return [c for c in nfd]


def titlefold_split(ms, pub_tokens):
    """Fold common.config.FOLD of the five-fold split by title, and its unseen
    types. Titles go, in descending order of manuscript block tokens, into the
    fold that holds the fewest tokens so far, so the deal draws nothing. The
    fold's titles are the test set. The other folds' publications are shuffled
    with SEED and split into training and validation by the largest-relative-
    deficit rule at the published train:val ratio, so validation shares titles
    with training. The unseen types are the published list, copied: a type whose
    components are no longer attested in this fold's training publications once
    every listed type is removed stays excluded from training and is recorded as
    ineligible, and a component absent from training altogether fails loudly."""
    from common.config import FOLD
    title_of = TITLE_OF[DATASET]
    pubs = sorted(pub_tokens.index.tolist())
    tokens_of_title = {}
    for pub in pubs:
        t = title_of(pub)
        tokens_of_title[t] = tokens_of_title.get(t, 0) + int(pub_tokens[pub])
    load = [0] * TITLE_FOLDS
    fold_of = {}
    for t in sorted(tokens_of_title, key=lambda t: (-tokens_of_title[t], t)):
        k = min(range(TITLE_FOLDS), key=lambda k: load[k])
        fold_of[t] = k
        load[k] += tokens_of_title[t]
    pub_split = {p: "test" for p in pubs if fold_of[title_of(p)] == FOLD}
    rest = [p for p in pubs if p not in pub_split]
    rng = random.Random(SEED)
    rng.shuffle(rest)
    frac = {s: PUB_SPLIT_FRACTIONS[s] / (PUB_SPLIT_FRACTIONS["train"]
                                         + PUB_SPLIT_FRACTIONS["val"])
            for s in ("train", "val")}
    rest_total = sum(int(pub_tokens[p]) for p in rest)
    assigned = {"train": 0, "val": 0}
    for pub in rest:
        s = max(assigned, key=lambda s: frac[s] - assigned[s] / rest_total)
        pub_split[pub] = s
        assigned[s] += int(pub_tokens[pub])

    published = json.load(open(os.path.join(PUBLISHED_SPLIT_DIR,
                                            "holdout_types.json")))
    assert published["seed"] == SEED, published["seed"]
    held = published["held"]
    held_types = {h["nfd"] for h in held}
    assert len(held_types) == len(held) == len(HOLDOUT_BANDS) * HOLDOUT_PER_BAND, (
        f"published unseen-type list has {len(held)} entries")
    ms_train = ms[ms["publication"].isin(
        {p for p, s in pub_split.items() if s == "train"})]
    freq = Counter(t for t in ms_train["nfd"].tolist() if t not in held_types)
    comp_types, comp_tokens = Counter(), Counter()
    for t, n in freq.items():
        for c in components(t):
            comp_types[c] += 1
            comp_tokens[c] += n
    absent = sorted({c for t in held_types for c in components(t)
                     if comp_types[c] == 0})
    assert not absent, (
        f"fold {FOLD}: components {absent!r} of listed unseen types never occur "
        f"in this fold's training publications")
    ineligible = sorted(t for t in held_types
                        if not all(comp_types[c] >= MIN_COMPONENT_TYPES
                                   and comp_tokens[c] >= MIN_COMPONENT_TOKENS
                                   for c in components(t)))
    total = int(pub_tokens.sum())
    fractions = {s: sum(int(pub_tokens[p]) for p, v in pub_split.items() if v == s)
                 / total for s in ("train", "val", "test")}
    record = {"fold": FOLD, "folds": TITLE_FOLDS,
              "fold_of_title": fold_of,
              "test_titles": sorted(t for t, k in fold_of.items() if k == FOLD),
              "fractions": fractions,
              "ineligible_unseen_types": ineligible}
    print(f"fold {FOLD}: test titles {record['test_titles']}; token fractions "
          f"{fractions}; listed unseen types ineligible here: {len(ineligible)}")
    return pub_split, fractions, held, record


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    df = pd.read_parquet(
        CHAR_TABLE,
        columns=["media", "publication", "nfd", "category", "obsolete"])
    ms = df[(df["media"] == "필사본") & (df["category"] == "block")]

    # --- Publication-disjoint split (greedy by token count) ---------------
    pub_tokens = ms.groupby("publication", observed=True).size()
    if SPLIT_UNIT == "titlefold":
        pub_split, fractions, held, record = titlefold_split(ms, pub_tokens)
        write(pub_split, fractions, held)
        with open(os.path.join(SPLIT_DIR, "titlefold.json"), "w") as f:
            json.dump(record, f, ensure_ascii=False, indent=1)
        return
    pubs = sorted(pub_tokens.index.tolist())
    rng = random.Random(SEED)
    rng.shuffle(pubs)
    total = int(pub_tokens.sum())
    assigned = {"train": 0, "val": 0, "test": 0}
    pub_split = {}
    for pub in pubs:
        # assign to the split with the largest relative deficit
        deficits = {s: PUB_SPLIT_FRACTIONS[s] - assigned[s] / total
                    for s in assigned}
        s = max(deficits, key=deficits.get)
        pub_split[pub] = s
        assigned[s] += int(pub_tokens[pub])
    fractions = {s: assigned[s] / total for s in assigned}
    print("pub-split token fractions:", fractions)

    # --- Compositional holdout over manuscript TRAIN publications ---------
    # The obsolete flag excludes the two Unicode fillers (sec:norm), so neither
    # can enter a band of unseen combinations. Both corpora are built under that rule.
    train_pubs = {p for p, s in pub_split.items() if s == "train"}
    ms_train = ms[ms["publication"].isin(train_pubs)]
    type_freq = Counter(ms_train["nfd"].tolist())
    obs_types = set(ms_train.loc[ms_train["obsolete"], "nfd"].unique())

    # component attestation over the training types outside the unseen combinations
    comp_types = Counter()
    comp_tokens = Counter()
    for t, n in type_freq.items():
        for c in components(t):
            comp_types[c] += 1
            comp_tokens[c] += n

    held = []
    for lo, hi in HOLDOUT_BANDS:
        band = sorted(t for t in obs_types
                      if type_freq[t] >= lo and (hi is None or type_freq[t] <= hi))
        rng.shuffle(band)
        taken = 0
        for t in band:
            if taken >= HOLDOUT_PER_BAND:
                break
            ok = all(comp_types[c] - 1 >= MIN_COMPONENT_TYPES and
                     comp_tokens[c] - type_freq[t] >= MIN_COMPONENT_TOKENS
                     for c in components(t))
            if not ok:
                continue
            held.append({"nfd": t, "band": f"{lo}-{hi or 'inf'}",
                         "train_freq": type_freq[t]})
            for c in components(t):
                comp_types[c] -= 1
                comp_tokens[c] -= type_freq[t]
            taken += 1
        print(f"band {lo}-{hi}: excluded {taken} types")

    write(pub_split, fractions, held)
    print(f"publications: {len(pubs)}  unseen types: {len(held)}  "
          f"unseen train tokens: {sum(h['train_freq'] for h in held)}")


def write(pub_split, fractions, held):
    with open(os.path.join(SPLIT_DIR, "pub_split.json"), "w") as f:
        json.dump({"seed": SEED, "fractions": fractions,
                   "pub_split": pub_split}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(SPLIT_DIR, "holdout_types.json"), "w") as f:
        json.dump({"seed": SEED, "held": held}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
