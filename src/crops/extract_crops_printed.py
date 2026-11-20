"""Extract printed-media (목판본/활자본) crops for the media-transfer arm.

Implements sec:transfer, the media-transfer arm ("train {printed}/{synthetic}/
{manuscript} x test {manuscript}"): a publication-disjoint
printed train/val pair pooled over both printed media. The 180 manuscript
holdout combinations (sec:holdout) are excluded from printed training too, so
evaluating a printed-trained model on the manuscript holdout sets still
measures compositional generalization, now across media. Evaluation targets
stay the manuscript memmaps from extract_crops.py; media is per-publication
in this corpus, so printed->manuscript is publication-disjoint by
construction.

  printed_train — printed pubs (train side), holdout types excluded, capped
  printed_val   — printed pubs (val side), types in the printed train
                  inventory, capped (the in-medium reference point)
"""

import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CHAR_TABLE, SPLIT_DIR, SEED, CAP_TRAIN_PER_TYPE,
                    CAP_EVAL_PER_TYPE, PRINTED_SPLIT_FRACTIONS)
from crops.extract_crops import cap_per_type, extract


def build_selection():
    df = pd.read_parquet(CHAR_TABLE)
    pr = df[(df["media"] != "필사본") & (df["category"] == "block")].copy()
    held_types = {h["nfd"] for h in json.load(
        open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]}

    # publication-disjoint train/val over printed pubs, greedy by token
    # count — same construction as build_splits.py for the manuscript side
    pub_tokens = pr.groupby("publication", observed=True).size()
    pubs = sorted(str(p) for p in pub_tokens.index)
    rng = random.Random(SEED)
    rng.shuffle(pubs)
    total = int(pub_tokens.sum())
    assigned = {s: 0 for s in PRINTED_SPLIT_FRACTIONS}
    pub_split = {}
    for pub in pubs:
        deficits = {s: PRINTED_SPLIT_FRACTIONS[s] - assigned[s] / total
                    for s in assigned}
        s = max(deficits, key=deficits.get)
        pub_split[pub] = s
        assigned[s] += int(pub_tokens[pub])
    fractions = {s: assigned[s] / total for s in assigned}
    print("printed pub-split token fractions:", fractions)
    with open(os.path.join(SPLIT_DIR, "printed_pub_split.json"), "w") as f:
        json.dump({"seed": SEED, "fractions": fractions,
                   "pub_split": pub_split}, f, ensure_ascii=False, indent=1)

    pr["pub_split"] = pr["publication"].astype(str).map(pub_split)
    pr["nfd"] = pr["nfd"].astype(str)
    is_held = pr["nfd"].isin(held_types)
    train = cap_per_type(pr[(pr["pub_split"] == "train") & ~is_held],
                         CAP_TRAIN_PER_TYPE)
    inventory = set(train["nfd"].unique())
    val = cap_per_type(pr[(pr["pub_split"] == "val") & ~is_held
                          & pr["nfd"].isin(inventory)], CAP_EVAL_PER_TYPE)
    return {"printed_train": train, "printed_val": val}


def main():
    extract(build_selection(),
            keep=["page", "publication", "media", "x", "y", "w", "h",
                  "nfd", "L", "V", "T", "obsolete"])


if __name__ == "__main__":
    main()
