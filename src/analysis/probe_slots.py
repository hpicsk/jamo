"""Measure what the three slot queries attend to, from committed checkpoints.

SlotDecoder.forward discards the attention weights, so the decoder's spatial
behavior was never written out and sec:mechanism rested on outcome margins
alone. This script re-runs the committed recognizer_slotattn.pt checkpoints with the
weights retained and writes every statistic sec:mechanism cites, plus the
manipulation check on the fixed-attention variant: whether its attention maps
stay the same from crop to crop.

No training and no fitting: every number is a contrast within a trained model's
own output, or -- for the image-independent prior -- a function of the learned
weights alone, so none of them needs a hand-drawn ground-truth region.

Four families of statistic, all reported as mean +/- sd over config.SEEDS:

  separation   between-slot total variation and mean centroids. Answers
               "do the three queries read different places at all".
  position     softmax over the image-independent half of the attention logit.
               The logit decomposes exactly and linearly,
                   q.W_k(f_i + pos_i) = q.W_k f_i + q.W_k pos_i,
               so the second term is the prior the queries hold before any
               image is seen, and its ordering (or absence of one) says whether
               the separation above is positional or driven by content.
  movement     per-crop centroid spread, per-crop total variation against the
               set-mean map, and the fraction of each slot centroid's variance
               explained by each slot's jamo label (eta^2). Answers "do the
               maps move, and does a slot move with its own jamo or with the
               co-occurring one that fixes its position".
  layout       the two direct contrasts eta^2 points at, each carrying the sign
               Hangul block composition predicts a priori (sec:norm): a
               right-set medial confines the initial to the left of the block,
               and a final lifts the medial off the baseline.

Degrees of freedom:
  MEASURED  every statistic written here, from the committed checkpoints.
  CHOSEN    the medial placement classes below, which are the standard
            composition of the modern jungseong and are not tuned to anything;
            the 8x8 token grid, fixed by the backbone's three stride-2 stages.
  FITTED    none.

Post-hoc: the layout contrasts were selected after an earlier pass
tested the medial's own placement against its own attention and found it null.
The eta^2 table is what redirected them, and it is written out here beside them
so the selection is visible rather than tidied away.

Writes results/seeds/slot_attention.json, which gen_params and test_assertions
consume. Run after the sweep, on the primary corpus, from the repository root:
    python src/analysis/probe_slots.py
"""
import os
import sys
import json
import statistics as st

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import RESULT_DIR, SEEDS, FEAT_GRID, ATTN_HEADS, FEAT_DIM
from train.train_recognizer import SlotDecoder, load_set

DEV = "cuda:0"
GRID = FEAT_GRID
N_HEADS, EMBED = ATTN_HEADS, FEAT_DIM   # SlotDecoder's nn.MultiheadAttention
SETS = ("test_seen", "holdout_unseen_pubs")
SLOTS = "LVT"

# Standard placement of the modern jungseong (sec:norm): these medials set to
# the right of the initial, those below it. Conjoining-jamo codepoints.
V_RIGHT = (0x1161, 0x1162, 0x1163, 0x1164, 0x1165, 0x1166, 0x1167, 0x1168,
           0x1175)
V_BOTTOM = (0x1169, 0x116D, 0x116E, 0x1172, 0x1173)


def spread(v):
    return {"mean": float(st.mean(v)), "sd": float(st.stdev(v)),
            "per_seed": [float(x) for x in v]}


def build_vocabs():
    _, tr = load_set("train")
    return tuple({int(v): i for i, v in enumerate(sorted(tr[c].unique()))}
                 for c in ("L", "V", "T"))


def load_model(mode, seed, vocabs):
    m = SlotDecoder(mode, vocabs).to(DEV).eval()
    m.load_state_dict(torch.load(
        os.path.join(RESULT_DIR, "seeds", str(seed), f"recognizer_{mode}.pt"),
        map_location=DEV))
    return m


@torch.no_grad()
def attn_maps(model, arr, bs=1024):
    """(N, 3, GRID*GRID) head-averaged attention weights over the crops."""
    out = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.asarray(arr[i:i + bs], dtype=np.float32))
        x = (1.0 - x / 255.0).unsqueeze(1).to(DEV)     # as CropSet
        f = model.stem(x).flatten(2).transpose(1, 2)
        q = model.queries.expand(len(x), -1, -1)
        k = model.pos.expand(len(x), -1, -1) if model.frozen else f + model.pos
        _, w = model.attn(q, k, f, need_weights=True,
                          average_attn_weights=True)
        out.append(w.float().cpu())
    return torch.cat(out).numpy()


def centroid(w):
    """(..., GRID*GRID) -> (..., 2) centroid as (row, col) in grid cells."""
    m = w.reshape(*w.shape[:-1], GRID, GRID)
    return np.stack([(m.sum(-1) * np.arange(GRID)).sum(-1),
                     (m.sum(-2) * np.arange(GRID)).sum(-1)], -1)


def tv(a, b):
    """Total variation between two distributions over the token grid."""
    return 0.5 * np.abs(a - b).sum(-1)


def eta2(y, g):
    """Fraction of var(y) lying between the groups g."""
    df = pd.DataFrame({"y": y, "g": g})
    gm = df.groupby("g")["y"]
    between = (gm.count() * (gm.mean() - df["y"].mean()) ** 2).sum()
    return float(between / ((df["y"] - df["y"].mean()) ** 2).sum())


def position_only(seed):
    """Softmax over the image-independent half of the attention logit.

    The key projection is linear, so W_k(f + pos) = W_k f + W_k pos and the
    positional half is exact rather than an approximation. The key bias is
    common to every token and cancels in the softmax, so it is dropped.
    """
    sd = torch.load(os.path.join(RESULT_DIR, "seeds", str(seed),
                                 "recognizer_slotattn.pt"), map_location="cpu")
    W, b = sd["attn.in_proj_weight"].float(), sd["attn.in_proj_bias"].float()
    q = sd["queries"].float() @ W[:EMBED].T + b[:EMBED]
    kpos = sd["pos"].float() @ W[EMBED:2 * EMBED].T
    dh = EMBED // N_HEADS
    logit = torch.einsum("jhd,ihd->jhi", q.reshape(3, N_HEADS, dh),
                         kpos.reshape(-1, N_HEADS, dh)) / dh ** 0.5
    return torch.softmax(logit, -1).mean(1).numpy()    # (3, GRID*GRID)


def probe_set(name, vocabs):
    """Every per-set statistic, for the published slot-attention arm."""
    arr, idx = load_set(name)
    arr = np.asarray(arr)
    V, T = idx["V"].to_numpy(), idx["T"].to_numpy()
    lab = {c: idx[c].to_numpy() for c in SLOTS}
    right, bottom = np.isin(V, V_RIGHT), np.isin(V, V_BOTTOM)
    has_t, no_t = T != 0, T == 0
    acc = {}

    maps = {}

    def add(k, v):
        acc.setdefault(k, []).append(v)

    for seed in SEEDS:
        w = attn_maps(load_model("slotattn", seed, vocabs), arr)  # (N,3,64)
        c = centroid(w)                                      # (N, 3, 2)
        # The set mean is taken in float64: a float32 mean over ~10^5 crops
        # carries rounding error of the size of the per-crop TV it is compared
        # with, which reads as movement in maps that do not move.
        mean_map, mean_c = w.mean(0, dtype=np.float64), c.mean(0)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            add(f"tv_{SLOTS[a]}{SLOTS[b]}", float(tv(w[:, a], w[:, b]).mean()))
        for j, s in enumerate(SLOTS):
            maps.setdefault(s, []).append(mean_map[j])
            add(f"centroid_{s}_row", float(mean_c[j, 0]))
            add(f"centroid_{s}_col", float(mean_c[j, 1]))
            add(f"percrop_sd_{s}_row", float(c[:, j, 0].std()))
            add(f"percrop_sd_{s}_col", float(c[:, j, 1].std()))
            add(f"percrop_tv_{s}", float(tv(w[:, j], mean_map[j]).mean()))
            for ax, axis in enumerate(("row", "col")):
                for by in SLOTS:
                    add(f"eta2_{s}_{axis}_by_{by}", eta2(c[:, j, ax], lab[by]))
        # The two layout contrasts, both predicted negative (module docstring).
        add("d1_initial_col",
            float(c[right, 0, 1].mean() - c[bottom, 0, 1].mean()))
        add("d2_medial_row",
            float(c[has_t, 1, 0].mean() - c[no_t, 1, 0].mean()))
        print(f"  {name} seed {seed} done", flush=True)

    out = {k: spread(v) for k, v in acc.items()}
    # Seed-averaged mean map per slot, for fig:attention. The per-seed
    # centroids agree to about a tenth of a cell, so the average is the typical
    # map rather than a blur of five different ones.
    out["maps"] = {s: np.mean(v, 0).reshape(GRID, GRID).round(5).tolist()
                   for s, v in maps.items()}
    out["n"] = {"crops": int(len(idx)),
                "medial_right": int(right.sum()),
                "medial_bottom": int(bottom.sum()),
                "final_present": int(has_t.sum()),
                "final_absent": int(no_t.sum())}
    return out


def probe_frozen(vocabs):
    """Manipulation check: the fixed-attention variant's maps must not move per crop."""
    seed_dir = os.path.join(RESULT_DIR, "seeds", str(SEEDS[0]))
    if not os.path.exists(os.path.join(seed_dir, "recognizer_slotattn_frozen.pt")):
        return None
    arr, _ = load_set("test_seen")
    arr = np.asarray(arr)
    acc = {}
    maps = {}
    for seed in SEEDS:
        w = attn_maps(load_model("slotattn_frozen", seed, vocabs), arr)
        # float64 set mean, as in probe_set: the variant's maps are identical
        # on every crop, so a float32 mean would put its rounding into TV.
        mean_map = w.mean(0, dtype=np.float64)
        c = centroid(mean_map)
        for j, s in enumerate(SLOTS):
            maps.setdefault(s, []).append(mean_map[j])
            acc.setdefault(f"percrop_tv_{s}", []).append(
                float(tv(w[:, j], mean_map[j]).mean()))
            acc.setdefault(f"centroid_{s}_row", []).append(float(c[j, 0]))
            acc.setdefault(f"centroid_{s}_col", []).append(float(c[j, 1]))
        print(f"  fixed-attention seed {seed} done", flush=True)
    out = {k: spread(v) for k, v in acc.items()}
    out["maps"] = {s: np.mean(v, 0).reshape(GRID, GRID).round(5).tolist()
                   for s, v in maps.items()}
    return out


def n_params(mode, seed):
    """Tensor count of a committed checkpoint, including buffers.

    The fixed-attention variant is the published decoder with its attention keys changed and
    nothing else, so its count must equal the published arm's; recording it
    here lets test_assertions check that premise without importing torch.
    """
    sd = torch.load(os.path.join(RESULT_DIR, "seeds", str(seed),
                                 f"recognizer_{mode}.pt"), map_location="cpu")
    return int(sum(v.numel() for v in sd.values()))


def main():
    vocabs = build_vocabs()

    pos, pos_maps = {}, {}
    for seed in SEEDS:
        pm = position_only(seed)
        c = centroid(pm)
        for j, s in enumerate(SLOTS):
            pos_maps.setdefault(s, []).append(pm[j])
            pos.setdefault(f"centroid_{s}_row", []).append(float(c[j, 0]))
            pos.setdefault(f"centroid_{s}_col", []).append(float(c[j, 1]))
        pos.setdefault("row_order_LVT", []).append(
            float(c[0, 0] < c[1, 0] < c[2, 0]))
    position = {k: spread(v) for k, v in pos.items()}
    position["n_seeds_ordered"] = int(sum(pos["row_order_LVT"]))
    position["maps"] = {s: np.mean(v, 0).reshape(GRID, GRID).round(5).tolist()
                        for s, v in pos_maps.items()}

    out = {"seeds": list(SEEDS), "grid": GRID,
           "position_only": position,
           "sets": {name: probe_set(name, vocabs) for name in SETS}}
    frozen = probe_frozen(vocabs)
    if frozen is not None:
        out["frozen_test_seen"] = frozen
        out["n_params"] = {m: n_params(m, SEEDS[0])
                           for m in ("slotattn", "slotattn_frozen")}

    path = os.path.join(RESULT_DIR, "seeds", "slot_attention.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {path}")
    s = out["sets"]["test_seen"]
    print(f"  separation TV(L,T) {s['tv_LT']['mean']:.3f}   "
          f"per-crop TV(L) {s['percrop_tv_L']['mean']:.3f}")
    print(f"  position-only row order in {position['n_seeds_ordered']}"
          f"/{len(SEEDS)} seeds")
    print(f"  D1 {s['d1_initial_col']['mean']:+.3f}   "
          f"D2 {s['d2_medial_row']['mean']:+.3f}")


if __name__ == "__main__":
    main()
