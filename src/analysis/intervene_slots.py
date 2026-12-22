"""Alter the input crops and read where the slot-attention decoder's maps go.

probe_slots.py measures the maps on the crops as they are. On an unaltered crop
a map that follows the block's ink and a map that follows its own jamo put
their centroids in the same place, so those measurements cannot tell the two
readings apart. This script alters the seen-type test crops of the primary
corpus, re-runs the committed recognizer_slotattn.pt checkpoints on them, and
reads the same centroids and layout shifts (probe_slots.py) as on the crops as
they are:

  moved     the ink moved one grid cell (CROP_SIZE // FEAT_GRID pixels) right
            or down, the vacated border filled with blank paper. Maps that
            follow the ink move about one cell with it.
  flipped   each crop flipped top to bottom, which puts the final above the
            medial. Maps that follow each jamo reverse the
            initial-medial-final order of the centroid rows and the sign of
            the medial query's layout shift.
  mirrored  each crop mirrored left to right, which puts the initial to the
            right of a right-set medial. Maps that follow each jamo reverse
            the sign of the initial query's layout shift. Each shift under the
            other alteration is its control.
  blank     one crop of blank paper: whether the order needs ink at all.

Mirrored and flipped crops are unlike any crop in training.

Degrees of freedom:
  MEASURED  every statistic written here, from the committed checkpoints.
  CHOSEN    a move of one grid cell, the smallest that moves the ink by one
            token of F; the alterations, each the simplest that separates the
            two readings above.
  FITTED    none.

Writes results/seeds/slot_interventions.json, which gen_params and
test_assertions consume. Run after probe_slots.py, on the primary corpus, from
the repository root:
    python src/analysis/intervene_slots.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import RESULT_DIR, SEEDS, FEAT_GRID, CROP_SIZE, V_RIGHT, V_BOTTOM
from train.train_recognizer import load_set
from analysis.probe_slots import build_vocabs, load_model, attn_maps, centroid, spread

PAPER = 255                     # a blank pixel of the stored crops
CELL = CROP_SIZE // FEAT_GRID   # pixels per token of F
SLOTS = "LVT"


def moved(arr, axis):
    """The crops with their ink moved CELL pixels along axis (1 down, 2 right)."""
    out = np.full_like(arr, PAPER)
    if axis == 1:
        out[:, CELL:, :] = arr[:, :-CELL, :]
    else:
        out[:, :, CELL:] = arr[:, :, :-CELL]
    return out


def main():
    vocabs = build_vocabs()
    arr, idx = load_set("test_seen")
    arr = np.asarray(arr)
    assert arr.shape[1:] == (CROP_SIZE, CROP_SIZE), arr.shape
    V, T = idx["V"].to_numpy(), idx["T"].to_numpy()
    right, bottom = np.isin(V, V_RIGHT), np.isin(V, V_BOTTOM)
    has_t = T != 0
    variants = {"original": lambda: arr,
                "moved_right": lambda: moved(arr, 2),
                "moved_down": lambda: moved(arr, 1),
                "mirrored": lambda: np.ascontiguousarray(arr[:, :, ::-1]),
                "flipped": lambda: np.ascontiguousarray(arr[:, ::-1, :])}
    blank = np.full((1, CROP_SIZE, CROP_SIZE), PAPER, dtype=arr.dtype)
    acc = {}

    def add(k, v):
        acc.setdefault(k, []).append(float(v))

    for seed in SEEDS:
        model = load_model("slotattn", seed, vocabs)
        c = {name: centroid(attn_maps(model, make())) for name, make in variants.items()}
        base = c["original"].mean(0)
        for j, s in enumerate(SLOTS):
            add(f"move_right_{s}_col", c["moved_right"].mean(0)[j, 1] - base[j, 1])
            add(f"move_down_{s}_row", c["moved_down"].mean(0)[j, 0] - base[j, 0])
        for name in ("original", "mirrored", "flipped"):
            add(f"d1_initial_col_{name}",
                c[name][right, 0, 1].mean() - c[name][bottom, 0, 1].mean())
            add(f"d2_medial_row_{name}",
                c[name][has_t, 1, 0].mean() - c[name][~has_t, 1, 0].mean())
        rows = {"flipped": c["flipped"].mean(0)[:, 0],
                "blank": centroid(attn_maps(model, blank))[0, :, 0]}
        for name, r in rows.items():
            add(f"ordered_{name}", r[0] < r[1] < r[2])
            for j, s in enumerate(SLOTS):
                add(f"centroid_{s}_row_{name}", r[j])
        print(f"  seed {seed} done", flush=True)

    out = {k: spread(v) for k, v in acc.items() if not k.startswith("ordered_")}
    out["n_seeds_ordered"] = {name: int(sum(acc[f"ordered_{name}"]))
                              for name in ("flipped", "blank")}
    out["n"] = {"crops": int(len(idx)), "medial_right": int(right.sum()),
                "medial_bottom": int(bottom.sum()), "final_present": int(has_t.sum())}
    # The unaltered shifts are probe_slots.py's, recomputed: a disagreement
    # means the two scripts read different crops or checkpoints.
    probe = json.load(open(os.path.join(RESULT_DIR, "seeds", "slot_attention.json")))
    for key in ("d1_initial_col", "d2_medial_row"):
        a = out[f"{key}_original"]["mean"]
        b = probe["sets"]["test_seen"][key]["mean"]
        assert abs(a - b) < 1e-3, f"{key}: {a} here against {b} in probe_slots.py"
    path = os.path.join(RESULT_DIR, "seeds", "slot_interventions.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {path}")
    for k in sorted(out):
        if isinstance(out[k], dict) and "mean" in out[k]:
            print(f"  {k:28s} {out[k]['mean']:+.3f} (sd {out[k]['sd']:.3f})")
    print(f"  ordered: {out['n_seeds_ordered']}")


if __name__ == "__main__":
    main()
