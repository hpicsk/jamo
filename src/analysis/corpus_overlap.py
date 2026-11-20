"""Find the documents whose transcribed text the two corpora share (sec:corpus).

The provider states that the primary corpus was built from source documents
that do not overlap those of the second. This script checks that statement on
the delivered transcriptions: it joins each manuscript page's characters in
reading order (column, then character) into NFD text, collects every run of
config.OVERLAP_SHINGLE code points, and counts, for each pair of a primary
publication and a second-corpus document, the runs that both contain. A pair
sharing at least config.OVERLAP_MIN_SHARED runs repeats the same text; the
threshold and its measured margin are documented in config.py.

Writes results/corpus_overlap.json: every repeating pair with its shared-run
count and the split that each side falls in, and the largest count among the
pairs below the threshold. Run from the repository root (CPU, a few minutes):
    python src/analysis/corpus_overlap.py
"""
import collections
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import PROJECT_ROOT, OVERLAP_SHINGLE, OVERLAP_MIN_SHARED

PRIMARY = os.path.join(PROJECT_ROOT, "data")
SECOND = os.path.join(PROJECT_ROOT, "data", "rep504")
OUT = os.path.join(PRIMARY, "results", "corpus_overlap.json")


def page_texts(root):
    """(publication, page) -> NFD text of the page's manuscript characters."""
    d = pd.read_parquet(os.path.join(root, "char_table.parquet"),
                        columns=["media", "publication", "page", "col_seq",
                                 "char_seq", "nfd"])
    d = d[d["media"] == "필사본"].sort_values(
        ["publication", "page", "col_seq", "char_seq"])
    return {key: "".join(g["nfd"].astype(str))
            for key, g in d.groupby(["publication", "page"], sort=False)}


def shingles(text):
    return {text[i:i + OVERLAP_SHINGLE]
            for i in range(len(text) - OVERLAP_SHINGLE + 1)}


def main():
    second = page_texts(SECOND)
    owner = collections.defaultdict(set)
    for (pub, _), text in second.items():
        for s in shingles(text):
            owner[s].add(pub)
    shared = collections.Counter()
    for (pub, _), text in page_texts(PRIMARY).items():
        for s in shingles(text):
            for other in owner.get(s, ()):
                shared[(pub, other)] += 1
    split = json.load(open(os.path.join(PRIMARY, "splits", "pub_split.json")))["pub_split"]
    split2 = json.load(open(os.path.join(SECOND, "splits", "pub_split.json")))["pub_split"]
    repeats = [{"primary": a, "second": b, "shared_runs": n,
                "primary_split": split[a], "second_split": split2[b]}
               for (a, b), n in sorted(shared.items())
               if n >= OVERLAP_MIN_SHARED]
    below = max((n for n in shared.values() if n < OVERLAP_MIN_SHARED), default=0)
    with open(OUT, "w") as f:
        json.dump({"shingle": OVERLAP_SHINGLE, "min_shared": OVERLAP_MIN_SHARED,
                   "repeats": repeats, "max_shared_below_threshold": below},
                  f, ensure_ascii=False, indent=1)
    print(f"{len(repeats)} repeating pair(s); largest count below the "
          f"threshold {below}; wrote {OUT}")


if __name__ == "__main__":
    main()
