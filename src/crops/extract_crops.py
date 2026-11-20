"""Extract axis-aligned character crops for the recognizers.

Implements sec:setup (crops are axis-aligned as annotated, resized to
CROP_SIZE with aspect-preserving padding, capped per block type) for the
manuscript subset. Produces one packed uint8 memmap
(N, CROP_SIZE, CROP_SIZE) plus an index parquet per evaluation set:

  train                — train pubs, holdout types excluded, capped per type
  val                  — val pubs, holdout types excluded, capped per type
  test_seen            — test pubs, types in the training inventory, capped
  holdout_unseen_pubs  — test pubs, held-out combination types (sec:ranking)
  holdout_seen_pubs    — train+val pubs, held-out types. The leakage
                         comparison behind sec:holdout's "The provider's
                         official split is such a page-level split ... so it
                         would overstate generalization". Not aggregated across seeds and
                         not published: it varies publication membership,
                         which is the wrong counterfactual for a page-level
                         split of one book, and its sign reverses between
                         rarity bands.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CHAR_TABLE, SPLIT_DIR, CROP_DIR, data_root, SEED,
                    CROP_SIZE, CAP_TRAIN_PER_TYPE, CAP_EVAL_PER_TYPE)

Image.MAX_IMAGE_PIXELS = None


def cap_per_type(df, cap):
    # seeded shuffle then head(cap) == sample cap per type without replacement
    return (df.sample(frac=1, random_state=SEED)
              .groupby("nfd", observed=True).head(cap))


def build_selection():
    df = pd.read_parquet(CHAR_TABLE)
    ms = df[(df["media"] == "필사본") & (df["category"] == "block")].copy()
    pub_split = json.load(open(os.path.join(SPLIT_DIR, "pub_split.json")))["pub_split"]
    held = json.load(open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]
    held_types = {h["nfd"] for h in held}
    ms["pub_split"] = ms["publication"].astype(str).map(pub_split)
    ms["nfd"] = ms["nfd"].astype(str)
    is_held = ms["nfd"].isin(held_types)

    train = cap_per_type(ms[(ms["pub_split"] == "train") & ~is_held],
                         CAP_TRAIN_PER_TYPE)
    train_inventory = set(train["nfd"].unique())
    val = cap_per_type(ms[(ms["pub_split"] == "val") & ~is_held
                          & ms["nfd"].isin(train_inventory)], CAP_EVAL_PER_TYPE)
    test_seen = cap_per_type(ms[(ms["pub_split"] == "test") & ~is_held
                                & ms["nfd"].isin(train_inventory)],
                             CAP_EVAL_PER_TYPE)
    holdout_unseen = ms[(ms["pub_split"] == "test") & is_held]
    holdout_seen = ms[(ms["pub_split"] != "test") & is_held]
    return {"train": train, "val": val, "test_seen": test_seen,
            "holdout_unseen_pubs": holdout_unseen,
            "holdout_seen_pubs": holdout_seen}


def crop_to_canvas(img, x, y, w, h):
    """Aspect-preserving resize into a white CROP_SIZE canvas."""
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img.width), min(y + h, img.height)
    if x1 <= x0 or y1 <= y0:
        return np.full((CROP_SIZE, CROP_SIZE), 255, dtype=np.uint8)
    c = img.crop((x0, y0, x1, y1))
    scale = CROP_SIZE / max(c.width, c.height)
    nw, nh = max(1, round(c.width * scale)), max(1, round(c.height * scale))
    c = c.resize((nw, nh), Image.BILINEAR)
    canvas = np.full((CROP_SIZE, CROP_SIZE), 255, dtype=np.uint8)
    ox, oy = (CROP_SIZE - nw) // 2, (CROP_SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(c)
    return canvas


def worker(args):
    page, jobs = args  # jobs: list of (set_name, row_offset, x, y, w, h)
    img = Image.open(os.path.join(data_root(), page)).convert("L")
    out = []
    for set_name, off, x, y, w, h in jobs:
        out.append((set_name, off, crop_to_canvas(img, x, y, w, h)))
    return out


def extract(sel, keep):
    """Crop every selection into a packed memmap + index parquet per set."""
    os.makedirs(CROP_DIR, exist_ok=True)
    mmaps = {}
    by_page = {}
    for name, sdf in sel.items():
        sdf = sdf.sort_values(["page", "x", "y"]).reset_index(drop=True)
        sdf["page"] = sdf["page"].astype(str)
        sdf[keep].to_parquet(os.path.join(CROP_DIR, f"{name}_index.parquet"))
        mmaps[name] = np.lib.format.open_memmap(
            os.path.join(CROP_DIR, f"{name}.npy"), mode="w+",
            dtype=np.uint8, shape=(len(sdf), CROP_SIZE, CROP_SIZE))
        for off, r in enumerate(sdf.itertuples()):
            by_page.setdefault(r.page, []).append(
                (name, off, r.x, r.y, r.w, r.h))
        print(f"{name}: {len(sdf)} crops", flush=True)

    items = sorted(by_page.items())
    done = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for out in ex.map(worker, items, chunksize=8):
            for set_name, off, arr in out:
                mmaps[set_name][off] = arr
            done += 1
            if done % 2000 == 0:
                print(f"{done}/{len(items)} pages", flush=True)
    for m in mmaps.values():
        m.flush()
    print("done")


def main():
    extract(build_selection(), keep=["page", "publication", "x", "y", "w", "h",
                                     "nfd", "L", "V", "T", "obsolete"])


if __name__ == "__main__":
    main()
