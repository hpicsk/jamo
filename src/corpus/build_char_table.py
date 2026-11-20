"""Build the per-character table from the released label JSONs.

Implements sec:corpus: parse the \\releasedPairs released JSON files into a
character table with
(image, x, y, w, h, column_seq, char_seq, annotate, publication, difficulty,
media), extended with the jamo-triple decomposition jamo_norm.py applies.
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import data_root, DATA_DIR, CHAR_TABLE
from common.jamo_norm import decompose, is_obsolete_triple, roundtrip_ok


def label_files():
    for split in ("Training", "Validation"):
        lab_root = os.path.join(data_root(), split, "02.라벨링데이터")
        for folder in sorted(os.listdir(lab_root)):
            pub = folder.split("_", 1)[1]  # strip TL_/VL_ prefix
            fdir = os.path.join(lab_root, folder)
            for fn in sorted(os.listdir(fdir)):
                if fn.endswith(".json"):
                    yield split, pub, os.path.join(fdir, fn), fn[:-5]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    norm_cache = {}  # unique annotate string -> decomposition
    cols = {k: [] for k in
            ("split_official", "media", "publication", "difficulty", "page",
             "img_w", "img_h", "x", "y", "w", "h", "col_seq", "char_seq",
             "nfd", "category", "L", "V", "T", "obsolete", "roundtrip_ok")}
    n_files = 0
    for split, pub, path, stem in label_files():
        n_files += 1
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        img_dir = "TS_" if split == "Training" else "VS_"
        page = os.path.join(split, "01.원천데이터", img_dir + pub, stem + ".png")
        if not os.path.exists(os.path.join(data_root(), page)):
            raise FileNotFoundError(page)  # fail loud, never fake
        media = d["Publication_format"]
        diff = d.get("Publication_difficulty", "미상")
        iw, ih = d["Image_width"], d["Image_height"]
        for tc in d["Text_Coord"]:
            x, y, w, h, col_seq, char_seq = tc["Bbox"]
            ann = tc["annotate"]
            if ann not in norm_cache:
                cat, L, V, T, nfd = decompose(ann)
                norm_cache[ann] = (cat, L, V, T, nfd,
                                   is_obsolete_triple(L, V, T) if cat == "block" else False,
                                   roundtrip_ok(cat, L, V, T))
            cat, L, V, T, nfd, obs, rt = norm_cache[ann]
            cols["split_official"].append(split)
            cols["media"].append(media)
            cols["publication"].append(pub)
            cols["difficulty"].append(diff)
            cols["page"].append(page)
            cols["img_w"].append(iw)
            cols["img_h"].append(ih)
            cols["x"].append(x)
            cols["y"].append(y)
            cols["w"].append(w)
            cols["h"].append(h)
            cols["col_seq"].append(col_seq)
            cols["char_seq"].append(char_seq)
            cols["nfd"].append(nfd)
            cols["category"].append(cat)
            cols["L"].append(L)
            cols["V"].append(V)
            cols["T"].append(T)
            cols["obsolete"].append(obs)
            cols["roundtrip_ok"].append(rt)
        if n_files % 5000 == 0:
            print(f"{n_files} files parsed", flush=True)

    df = pd.DataFrame(cols)
    for c in ("split_official", "media", "publication", "difficulty", "page",
              "category", "nfd"):
        df[c] = df[c].astype("category")
    for c in ("img_w", "img_h", "x", "y", "w", "h", "col_seq", "char_seq",
              "L", "V", "T"):
        df[c] = df[c].astype("int32")
    df.to_parquet(CHAR_TABLE, index=False)
    print(f"files={n_files} rows={len(df)}")
    print(df["category"].value_counts().to_string())
    print("roundtrip failures:", int((~df["roundtrip_ok"]).sum()))


if __name__ == "__main__":
    main()
