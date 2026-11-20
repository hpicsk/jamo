"""Media-transfer experiment, printed supervision (sec:sources, sec:transfer:
train {printed} x test {manuscript}).

Trains the adopted slot-attention recognizer (train_recognizer.SlotDecoder mode
'slotattn') on printed-media crops (extract_crops_printed.py) under the
identical protocol, then evaluates on the in-medium printed_val set and on
every manuscript evaluation memmap. A manuscript block whose component jamo
are not all in the printed training vocabulary is unreachable for this model;
each manuscript set therefore also reports accuracy restricted to the shared
inventory plus the unreachable share, which sec:sources reports as the printed
vocabulary covering every manuscript evaluation component.

Run from the repository root:
    python src/train/train_transfer_printed.py {cuda:0|cuda:1}
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (SPLIT_DIR, RUN_DIR, RUN_SEED, BATCH_SIZE,
                    EPOCHS, LR, WEIGHT_DECAY)
from train.train_recognizer import CropSet, SlotDecoder, load_set, predict_triples, \
    slot_ids, leaf


def slot_ids_tolerant(idx, vocabs):
    """Like train_recognizer.slot_ids but maps components absent from the
    training vocabulary to -1 (unreachable -> never matches a prediction).
    Cross-media evaluation is not covered by the component-attestation
    guarantee of sec:holdout, so absence is a reportable outcome here, not
    a bug."""
    out = np.empty((len(idx), 3), dtype=np.int64)
    for j, (col, voc) in enumerate(zip(("L", "V", "T"), vocabs)):
        out[:, j] = idx[col].map(voc).fillna(-1).to_numpy(dtype=np.int64)
    return out


def main():
    assert len(sys.argv) == 2, \
        "usage: train_transfer_printed.py {cuda:0|cuda:1}"
    device = sys.argv[1]
    torch.manual_seed(RUN_SEED)
    os.makedirs(RUN_DIR, exist_ok=True)

    train_name, inmedium_name, stem = "printed_train", "printed_val", "printed"
    train_arr, train_idx = load_set(train_name)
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

    # --- Evaluation: in-medium reference + manuscript transfer targets ----
    held = json.load(open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]
    band_of = {h["nfd"]: h["band"] for h in held}
    metrics = {"model": "slotattn", "train_source": stem, "seed": RUN_SEED,
               "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
               "weight_decay": WEIGHT_DECAY,
               "train_crops": int(len(train_idx)),
               "train_pubs": int(train_idx["publication"].nunique()),
               "n_block_types": len(types),
               "vocab_sizes": {c: len(v) for c, v in zip("LVT", vocabs)}}

    for name in (inmedium_name, "val", "test_seen", "holdout_unseen_pubs",
                 "holdout_seen_pubs"):
        arr, idx = load_set(name)
        if name == inmedium_name:
            # in-medium: restricted to the train inventory at extraction,
            # so the strict mapper's attestation assert must hold
            true = slot_ids(idx, vocabs)
        else:
            true = slot_ids_tolerant(idx, vocabs)
        pred = predict_triples(model, "slotattn", arr, None, device)
        reach = (true >= 0).all(1)
        metrics[name] = {"overall": leaf(pred, true),
                         "shared_inventory": leaf(pred[reach], true[reach]),
                         "unreachable_share": float((~reach).mean())}
        if name.startswith("holdout"):
            bands = idx["nfd"].map(band_of)
            assert not bands.isna().any(), f"{name}: crop of a non-held type"
            metrics[name]["by_band"] = {
                b: leaf(pred[m.to_numpy()], true[m.to_numpy()])
                for b, m in ((b, bands == b) for b in sorted(bands.unique()))}
        print(name, json.dumps(metrics[name]["overall"]),
              f"unreachable={metrics[name]['unreachable_share']:.4f}",
              flush=True)

    out_path = os.path.join(RUN_DIR, f"transfer_{stem}_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
