"""Snap-to-training rate of a trained crop recognizer on unseen combinations.

Measures, for the slot-attention decoder or the sequence decoder, the share of
its wrong predictions on unseen-type crops that name a block type the training set
contains (sec:ranking). aggregate_diagnostics.py averages the rate over
config.SEEDS. The file also records, for each unseen block type within each
title (common.titles), the wrong predictions and how many of them name a
training type, from which test_assertions.py forms the comparison of the two
decoders' rates with the interval of app:intervals, over the seeds, the unseen
block types and the titles.

Run from the repository root:
    python src/analysis/analyze_errors.py {slotattn|ids} cuda:0
Writes RUN_DIR/recognizer_error_analysis_{model}.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import RUN_DIR, DATASET
from common.titles import TITLE_OF
from train.train_recognizer import (SlotDecoder, IDSDecoder, load_set,
                         predict_triples, slot_ids)


def main():
    assert len(sys.argv) == 3 and sys.argv[1] in ("slotattn", "ids"), (
        "usage: analyze_errors.py {slotattn|ids} {cuda:0|cuda:1}")
    model_name, device = sys.argv[1], sys.argv[2]

    _, train_idx = load_set("train")
    vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                   for c in ("L", "V", "T"))
    # vocab ids enumerate sorted codepoints, so the inverse is the sorted array
    inv = [np.array(sorted(voc)) for voc in vocabs]
    train_triples = set(map(tuple, train_idx[["L", "V", "T"]].to_numpy()))

    model = (IDSDecoder(vocabs) if model_name == "ids"
             else SlotDecoder(model_name, vocabs)).to(device)
    model.load_state_dict(torch.load(
        os.path.join(RUN_DIR, f"recognizer_{model_name}.pt"), map_location=device))

    arr, idx = load_set("holdout_unseen_pubs")
    true = slot_ids(idx, vocabs)
    pred = predict_triples(model, model_name, arr, None, device)
    exact = (pred == true).all(1)

    # how often does a prediction name a block type that training contains?
    # (every true holdout triple is outside the training set by construction;
    # a row with an unparseable ids slot is not a triple at all, so not seen)
    valid = (pred >= 0).all(1)
    pred_cps = np.stack([inv[j][np.clip(pred[:, j], 0, None)]
                         for j in range(3)], 1)
    in_train = valid & np.fromiter((tuple(r) in train_triples for r in pred_cps),
                                   bool, len(pred_cps))
    assert not in_train[exact].any(), "an exact prediction cannot be a train type"

    title = idx["publication"].astype(str).map(TITLE_OF[DATASET]).to_numpy()
    wrong = (pd.DataFrame({"nfd": idx["nfd"].to_numpy(), "title": title,
                           "wrong": ~exact, "snap": in_train & ~exact})
             .groupby(["nfd", "title"])[["wrong", "snap"]].sum())
    out = {"snap_to_seen": {
        "pred_in_train_inventory_when_wrong": float(in_train[~exact].mean())},
        "per_cell": [[t, u, int(r.wrong), int(r.snap)]
                     for (t, u), r in wrong.iterrows()]}
    path = os.path.join(RUN_DIR, f"recognizer_error_analysis_{model_name}.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
