"""Media-transfer experiment, synthetic supervision (sec:transfer): train
{synthetic} x test {manuscript}, how far synthetic training falls short of
manuscript training.

Trains the adopted slot-attention recognizer (train_recognizer.SlotDecoder mode
'slotattn') on a rendered synthetic training set of the manuscript training set
(render_synth.py) under the identical protocol, then evaluates on the
manuscript evaluation memmaps. The synthetic set preserves the manuscript training
inventory exactly, so the strict component-attestation mapper applies
unchanged and the residual gap to the manuscript-trained model is
attributable to appearance alone.

The arm selects which synthetic set to train on: `multi` is the all-composing
set whose rates sec:transfer reports, `single` the one-family set that
sec:transfer compares with it. Both run the
identical protocol on identical crop counts, so the only difference between the
two is how many faces drew each block -- which is what isolates font diversity
as the cause of any change in the synthetic rate.

Run from the repository root:
    python src/train/train_transfer_synth.py {single|multi} {cuda:0|cuda:1}
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (SPLIT_DIR, RUN_DIR, SEED, RUN_SEED, BATCH_SIZE,
                    EPOCHS, LR, WEIGHT_DECAY)
from train.train_recognizer import CropSet, SlotDecoder, load_set, predict_triples, \
    slot_ids, leaf

# Size of the in-domain reference sample, the "sample of that render" of
# sec:transfer. CHOSEN: at this size the binomial 95% interval on a rate near 99%
# is under a fifth of a percentage point, so the reference cannot be confused
# with the transfer rates it is read against, which differ from it by tens of
# points.
DOMAIN_SAMPLE = 20000


def main():
    assert len(sys.argv) == 3 and sys.argv[1] in ("single", "multi"), \
        "usage: train_transfer_synth.py {single|multi} {cuda:0|cuda:1}"
    arm, device = sys.argv[1], sys.argv[2]
    torch.manual_seed(RUN_SEED)
    os.makedirs(RUN_DIR, exist_ok=True)

    stem = "synth_train" if arm == "single" else "synth_multi_train"
    train_arr, train_idx = load_set(stem)
    types = sorted(train_idx["nfd"].unique())
    vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                   for c in ("L", "V", "T"))
    labels = torch.from_numpy(slot_ids(train_idx, vocabs))

    model = SlotDecoder("slotattn", vocabs).to(device)
    dl = torch.utils.data.DataLoader(
        CropSet(train_arr, labels), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=8, pin_memory=True, drop_last=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(RUN_SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS * len(dl))
    ce = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sum(ce(o, y[:, j]) for j, o in enumerate(model(x)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        print(f"epoch {epoch + 1}/{EPOCHS} loss={running / len(dl):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(),
               os.path.join(RUN_DIR, f"transfer_{stem}.pt"))

    held = json.load(open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]
    band_of = {h["nfd"]: h["band"] for h in held}
    metrics = {"model": "slotattn", "train_source": "synthetic", "arm": arm,
               "seed": RUN_SEED,
               "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
               "weight_decay": WEIGHT_DECAY,
               "train_crops": int(len(train_idx)),
               "n_block_types": len(types),
               "n_fonts": int(train_idx["font"].nunique()),
               "vocab_sizes": {c: len(v) for c, v in zip("LVT", vocabs)}}

    # in-domain reference on a seeded subsample of the training render (the
    # synthetic source has no unseen-render set): distinguishes a transfer
    # collapse from an unfitted model. Keyed to SEED, not RUN_SEED, so every
    # seed and both arms read the same crops.
    rng = np.random.default_rng(SEED)
    sub = np.sort(rng.choice(len(train_arr), DOMAIN_SAMPLE, replace=False))
    pred = predict_triples(model, "slotattn", train_arr[sub], None, device)
    metrics["synth_domain_sample"] = leaf(pred,
                                          slot_ids(train_idx.iloc[sub], vocabs))
    print("synth_domain_sample", json.dumps(metrics["synth_domain_sample"]),
          flush=True)

    for name in ("val", "test_seen", "holdout_unseen_pubs",
                 "holdout_seen_pubs"):
        arr, idx = load_set(name)
        true = slot_ids(idx, vocabs)
        pred = predict_triples(model, "slotattn", arr, None, device)
        if name.startswith("holdout"):
            bands = idx["nfd"].map(band_of)
            assert not bands.isna().any(), f"{name}: crop of a non-held type"
            metrics[name] = {
                "overall": leaf(pred, true),
                "by_band": {b: leaf(pred[m.to_numpy()], true[m.to_numpy()])
                            for b, m in ((b, bands == b)
                                         for b in sorted(bands.unique()))}}
        else:
            obs = idx["obsolete"].to_numpy(dtype=bool)
            metrics[name] = {
                "overall": leaf(pred, true),
                "obsolete_types": leaf(pred[obs], true[obs]),
                "modern_types": leaf(pred[~obs], true[~obs])}
        print(name, json.dumps(metrics[name]["overall"]), flush=True)

    out_path = os.path.join(RUN_DIR, f"transfer_{stem}_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
