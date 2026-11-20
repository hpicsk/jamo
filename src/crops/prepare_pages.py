"""Cache downscaled manuscript pages for the KuroNet-style detector
(sec:detection, page-level detect-and-recognize).

Every 필사본 page is grayscaled, aspect-preservingly scaled so its longer
side is at most PAGE_SIDE, placed at the canvas origin, and white-padded —
box coordinates then transform by the single per-page scale factor stored in
the index. The publication-disjoint split (pub_split.json) is carried onto
each page so the detector trains/validates/tests on the same publication
partition as the recognizers.

Run from the repository root:  python src/crops/prepare_pages.py
Writes PAGE_DIR/pages.npy + pages_index.parquet.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import CHAR_TABLE, SPLIT_DIR, PAGE_DIR, data_root, PAGE_SIDE

Image.MAX_IMAGE_PIXELS = None


def worker(args):
    off, page = args
    img = Image.open(os.path.join(data_root(), page)).convert("L")
    scale = min(1.0, PAGE_SIDE / max(img.size))
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)),
                          max(1, round(img.height * scale))), Image.BILINEAR)
    canvas = np.full((PAGE_SIDE, PAGE_SIDE), 255, dtype=np.uint8)
    canvas[: img.height, : img.width] = np.asarray(img)
    return off, scale, canvas


def main():
    os.makedirs(PAGE_DIR, exist_ok=True)
    df = pd.read_parquet(CHAR_TABLE, columns=["media", "page", "publication"])
    ms = df[df["media"] == "필사본"]
    pages = (ms.drop_duplicates("page")[["page", "publication"]]
               .sort_values("page").reset_index(drop=True))
    pub_split = json.load(open(os.path.join(SPLIT_DIR,
                                            "pub_split.json")))["pub_split"]
    pages["split"] = pages["publication"].astype(str).map(pub_split)
    assert not pages["split"].isna().any(), "page with unsplit publication"
    print(f"{len(pages)} pages", pages["split"].value_counts().to_dict(),
          flush=True)

    mmap = np.lib.format.open_memmap(
        os.path.join(PAGE_DIR, "pages.npy"), mode="w+", dtype=np.uint8,
        shape=(len(pages), PAGE_SIDE, PAGE_SIDE))
    scales = np.empty(len(pages), dtype=np.float64)
    jobs = list(enumerate(pages["page"].astype(str)))
    done = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for off, scale, canvas in ex.map(worker, jobs, chunksize=8):
            mmap[off] = canvas
            scales[off] = scale
            done += 1
            if done % 2000 == 0:
                print(f"{done}/{len(jobs)} pages", flush=True)
    mmap.flush()
    pages["scale"] = scales
    pages.to_parquet(os.path.join(PAGE_DIR, "pages_index.parquet"))
    print("done")


if __name__ == "__main__":
    main()
