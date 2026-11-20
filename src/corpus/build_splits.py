"""Construct the publication-disjoint split and the compositional holdout.

Implements both halves of sec:holdout:
- the publication-disjoint train/val/test (the official split shares all
  validation publications with training);
- held-out obsolete-jamo *combinations* whose *components* remain in
  training, stratified by combination frequency.

Scope is the manuscript (필사본) subset (sec:corpus).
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
                    MIN_COMPONENT_TYPES, MIN_COMPONENT_TOKENS)


def components(nfd):
    return [c for c in nfd]


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    df = pd.read_parquet(
        CHAR_TABLE,
        columns=["media", "publication", "nfd", "category", "obsolete"])
    ms = df[(df["media"] == "필사본") & (df["category"] == "block")]

    # --- Publication-disjoint split (greedy by token count) ---------------
    pub_tokens = ms.groupby("publication", observed=True).size()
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
    # can enter a held-out band. Both corpora are built under that rule.
    train_pubs = {p for p, s in pub_split.items() if s == "train"}
    ms_train = ms[ms["publication"].isin(train_pubs)]
    type_freq = Counter(ms_train["nfd"].tolist())
    obs_types = set(ms_train.loc[ms_train["obsolete"], "nfd"].unique())

    # component attestation over non-held-out training types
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
        print(f"band {lo}-{hi}: held out {taken} types")

    with open(os.path.join(SPLIT_DIR, "pub_split.json"), "w") as f:
        json.dump({"seed": SEED, "fractions": fractions,
                   "pub_split": pub_split}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(SPLIT_DIR, "holdout_types.json"), "w") as f:
        json.dump({"seed": SEED, "held": held}, f, ensure_ascii=False, indent=1)
    print(f"publications: {len(pubs)}  held-out types: {len(held)}  "
          f"held-out train tokens: {sum(h['train_freq'] for h in held)}")


if __name__ == "__main__":
    main()
