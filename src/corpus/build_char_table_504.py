"""Build the per-character table for the sibling dataset AI Hub 504.

The compositional protocol re-run on the second corpus (sec:corpus): parse
the released 필사본 (manuscript) label JSONs of dataset
504 ("132.옛한글 문자인식(OCR)") into the *same* char-table schema that
build_char_table.py produces for the primary dataset 71295, so the identical
downstream pipeline (build_splits → extract_crops → train_recognizer →
analyze_errors) runs unchanged. Enabled by JAMO_DATASET=504 (see config.py).

504's labels differ from 71295's only in surface form, not content:
  - metadata keys are `Typeface`/`Difficulty`/`Image_Width`/`Image_Height`
    (vs `Publication_format`/`Publication_difficulty`/`Image_width`/`_height`);
  - per-character boxes are `bbox` (vs `Bbox`), same [x,y,w,h,col,char] layout;
  - `annotate` is stored already NFD-decomposed as conjoining jamo (vs
    precomposed syllables) — but jamo_norm.decompose() NFD-normalizes its
    input, so the (L,V,T) triple is identical either way (verified 0
    roundtrip failures on the 504 sample);
  - files are laid out <split>/<genre>/<document>/<page>.json with the page
    image as the .png sibling (vs 71295's separate 원천/라벨링 trees).

The document folder name is the publication grouping key for the
publication-disjoint split (sec:holdout).
"""

import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import data_root, DATA_DIR, CHAR_TABLE, DATASET
from common.jamo_norm import decompose, is_obsolete_triple, roundtrip_ok


def label_files():
    for split in ("Training", "Validation"):
        root = os.path.join(data_root(), split)
        for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.json"))):
            pub = os.path.basename(os.path.dirname(path))  # document folder
            yield split, pub, path


def main():
    assert DATASET == "504", (
        "build_char_table_504.py requires JAMO_DATASET=504 (config.py); "
        f"got {DATASET!r}. The primary dataset uses build_char_table.py.")
    os.makedirs(DATA_DIR, exist_ok=True)
    norm_cache = {}  # unique annotate string -> decomposition
    cols = {k: [] for k in
            ("split_official", "media", "publication", "difficulty", "page",
             "img_w", "img_h", "x", "y", "w", "h", "col_seq", "char_seq",
             "nfd", "category", "L", "V", "T", "obsolete", "roundtrip_ok")}
    n_files = 0
    for split, pub, path in label_files():
        n_files += 1
        with open(path, encoding="utf-8-sig") as f:  # 504 JSONs carry a BOM
            d = json.load(f)
        # page image is the .png sibling of the label; store path relative to
        # the archive root so extract_crops opens <root>/page exactly as for 71295.
        # 504 ships 64 images (document 낙성비룡) with an uppercase .PNG
        # extension, so resolve case-insensitively; fail loud if neither exists.
        stem = path[:-len(".json")]
        for ext in (".png", ".PNG"):
            if os.path.exists(stem + ext):
                page = os.path.relpath(stem + ext, data_root())
                break
        else:
            raise FileNotFoundError(stem + ".png")  # fail loud, never fake
        media = d["Typeface"]
        diff = d.get("Difficulty", "미상")
        iw, ih = d["Image_Width"], d["Image_Height"]
        for tc in d["Text_Coord"]:
            x, y, w, h, col_seq, char_seq = tc["bbox"]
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
    print("publications:", df["publication"].nunique())
    print("roundtrip failures:", int((~df["roundtrip_ok"]).sum()))


if __name__ == "__main__":
    main()
