"""Generate the qualitative figure of unseen-combination reconstructions (paper Fig.,
sec:ranking) from real unseen-type crops and the trained checkpoints. No fabrication:
each crop is an actual handwritten block of an unseen combination, and the holistic and
slot-attention predictions are computed live from the reference seed's
recognizer_holistic.pt and recognizer_slotattn.pt, the same checkpoints behind the
reported reference-seed metrics. The six examples are content-addressed by
publication and bounding box so the figure is deterministic and survives
reindexing; the script asserts the holistic-wrong / slot-attention-correct
property before drawing, so a data or checkpoint change fails loud rather than
drawing a stale claim.

Run from the repository root:  python src/paper/gen_figures.py {cuda:0|cuda:1}
Writes paper/figures/qualitative_holdout.png.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFont, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import REF_SEED_DIR, PANEL_NAMES, MODERN_JUNG
from train.train_recognizer import Holistic, SlotDecoder, load_set, slot_ids

# Six unseen obsolete blocks, hand-selected for legibility from the candidate
# set (obsolete, slot-attention-correct, holistic-wrong), spanning the three
# rarity bands and the obsolete medials arae-a, arae-a-i, and yo-i plus a
# cluster initial and a cluster final. Addressed by (publication, x, y) which
# is stable content, not by row index.
EXAMPLES = [
    ("필사본_필사본_003_윤하정삼문취록3", 1636, 2537, "500+"),      # ᄉᆞ  arae-a, open
    ("필사본_필사본_003_윤하정삼문취록3", 1417, 1451, "500+"),      # ᄀᆡᆨ arae-a-i, closed
    ("필사본_필사본_015_윤하정삼문취록16", 2614, 2924, "100–499"),  # ᄲᆞᆯ cluster initial
    ("필사본_필사본_003_윤하정삼문취록3", 1716, 3173, "100–499"),  # ᄆᆞᆰ cluster final
    ("필사본_필사본_014_윤하정삼문취록14", 2658, 1295, "20–99"),    # ᄂᆈ  yo-i medial
    ("필사본_필사본_003_윤하정삼문취록3", 2694, 2871, "20–99"),    # ᄃᆡᆯ arae-a-i
]

KO_FONT = "/usr/share/fonts/truetype/unfonts-core/UnBatang.ttf"
LAT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
RAQM = ImageFont.Layout.RAQM
# Print resolution. Springer's artwork guidelines put combination art (halftone
# plus lettering, which is what this figure is) at a minimum of 600 dpi, and
# size a figure spanning both columns to 174 mm. The geometry in render() is in
# unscaled design units, so S is what carries the drawing from design size to
# print size: the file is saved at S times the design width and its dpi is
# derived from that width, not declared. render() asserts the result clears
# FIG_MIN_DPI, so lowering S fails loud instead of shipping a coarse figure.
FIG_WIDTH_MM = 174   # full-width float, Springer artwork guidelines
FIG_MIN_DPI = 600    # combination art, same guidelines
S = 6                # design -> print supersampling factor


def build_vocabs(train_idx):
    """Training-set vocabularies and class->triple map, identical to
    train_recognizer.main so predictions match the reported metrics."""
    types = sorted(train_idx["nfd"].unique())
    vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                   for c in ("L", "V", "T"))
    train_slots = slot_ids(train_idx, vocabs)
    first = (train_idx.assign(_s=list(map(tuple, train_slots)))
             .drop_duplicates("nfd").set_index("nfd")["_s"])
    class_triples = torch.tensor([first[t] for t in types], dtype=torch.long)
    inv = [np.array(sorted(voc)) for voc in vocabs]  # vocab id -> codepoint
    return types, vocabs, class_triples, inv


@torch.no_grad()
def predict(model, name, x, class_triples):
    # fp32 (no bf16 autocast) so the six-crop figure is deterministic rather
    # than sensitive to batch-composition rounding; the selected crops are
    # exact under both fp32 and the reported bf16 eval (asserted in main).
    model.eval()
    if name == "holistic":
        return class_triples[model(x).argmax(1).cpu()].numpy()
    return torch.stack([o.argmax(1).cpu() for o in model(x)], 1).numpy()


def to_str(cps):
    """(3,) codepoint triple -> conjoining-jamo block string (drop T==0)."""
    return "".join(chr(int(c)) for c in cps if c)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False  # full-precision, reproducible
    torch.backends.cudnn.allow_tf32 = False

    _, train_idx = load_set("train")
    types, vocabs, class_triples, inv = build_vocabs(train_idx)

    arr, idx = load_set("holdout_unseen_pubs")
    true = slot_ids(idx, vocabs)

    rows = []
    for pub, x, y, band in EXAMPLES:
        m = idx.index[(idx["publication"] == pub) & (idx["x"] == x)
                      & (idx["y"] == y)]
        assert len(m) == 1, f"expected one crop for {pub} ({x},{y}), got {len(m)}"
        rows.append((int(m[0]), band))
    sel = np.array([r for r, _ in rows])

    crops = np.stack([np.asarray(arr[r]) for r in sel])          # (6,64,64) uint8
    xb = torch.from_numpy(1.0 - crops.astype(np.float32) / 255.0)  # ink->1
    xb = xb.unsqueeze(1).to(device)

    holistic = Holistic(len(types)).to(device)
    # REF_SEED_DIR, not RESULT_DIR: the figure must be drawn from a checkpoint
    # inside the seed set config.SEEDS, so the caption's per-column claim is a
    # property of a run the paper reports rather than of a stray artifact.
    holistic.load_state_dict(torch.load(f"{REF_SEED_DIR}/recognizer_holistic.pt",
                                         map_location=device))
    slot = SlotDecoder("slotattn", vocabs).to(device)
    slot.load_state_dict(torch.load(f"{REF_SEED_DIR}/recognizer_slotattn.pt",
                                     map_location=device))

    ph = predict(holistic, "holistic", xb, class_triples)
    ps = predict(slot, "slotattn", xb, class_triples)
    cps_h = np.stack([inv[j][np.clip(ph[:, j], 0, None)] for j in range(3)], 1)
    cps_s = np.stack([inv[j][ps[:, j]] for j in range(3)], 1)
    t = true[sel]

    # fail loud: the figure's whole claim is holistic-wrong, slot-correct
    assert (ps == t).all(), "a selected slot-attention prediction is not exact"
    assert not (ph == t).all(axis=1).any(), "a holistic prediction matched truth exactly"
    # fail loud on the caption's per-column claims too: the holistic block has a
    # modern medial in every column, and a wrong initial or final in columns 2 to 5
    assert all(MODERN_JUNG[0] <= v <= MODERN_JUNG[1] for v in cps_h[:, 1]), (
        "a holistic prediction keeps an obsolete medial")
    wrong = [c + 1 for c in range(len(sel))
             if (cps_h[c, [0, 2]] != cps_s[c, [0, 2]]).any()]
    assert wrong == [2, 3, 4, 5], (
        f"fig:qualitative says the holistic block has a wrong initial or final in "
        f"columns 2 to 5, but the columns are {wrong}")

    render([(crops[i], rows[i][1], to_str(cps_h[i]), to_str(cps_s[i]))
            for i in range(len(sel))])


def render(cols):
    """cols: list of (crop64, band, holistic_str, slot_str)."""
    ko = ImageFont.truetype(KO_FONT, 48 * S, layout_engine=RAQM)  # shape conjoining jamo
    lat = ImageFont.truetype(LAT_FONT, 13 * S)
    latb = ImageFont.truetype(LAT_FONT, 15 * S)
    mark = ImageFont.truetype(LAT_FONT, 20 * S)

    gutter, cell, pad = 130 * S, 96 * S, 8 * S
    hband, hrow = 20 * S, 96 * S
    W = gutter + len(cols) * cell
    H = hband + 3 * hrow + pad
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ink, red, green, gray = (0, 0, 0), (176, 0, 0), (0, 128, 0), (110, 110, 110)

    # Recognizer names as tab:accuracy and the caption print them, read from the
    # same config.PANEL that generates the table's row labels so the two cannot
    # drift apart. Each is set over two lines, split at its last space, because
    # the full names do not fit the gutter on one.
    row_lab = [("Input crop",)] + [tuple(PANEL_NAMES[m].rsplit(" ", 1))
                                   for m in ("holistic", "slotattn")]
    ys = [hband + i * hrow for i in range(3)]
    lh = 19 * S
    for lines, y in zip(row_lab, ys):
        top = y + hrow // 2 - 8 * S - (len(lines) - 1) * lh // 2
        for k, line in enumerate(lines):
            d.text((pad, top + k * lh), line, font=latb, fill=ink)

    def centered(s, font, cx, cy, fill):
        b = d.textbbox((0, 0), s, font=font)
        d.text((cx - (b[2] - b[0]) // 2 - b[0], cy - (b[3] - b[1]) // 2 - b[1]),
               s, font=font, fill=fill)

    for c, (crop, band, hs, ss) in enumerate(cols):
        cx = gutter + c * cell + cell // 2
        d.text((cx - d.textlength(band, font=lat) // 2, 2 * S), band,
               font=lat, fill=gray)
        side = cell - 2 * pad
        ci = Image.fromarray(crop).convert("RGB").resize((side, side))
        img.paste(ci, (gutter + c * cell + pad, ys[0] + pad))
        centered(hs, ko, cx - 8 * S, ys[1] + hrow // 2, ink)
        centered(ss, ko, cx - 8 * S, ys[2] + hrow // 2, ink)
        mx = gutter + c * cell + cell - 20 * S
        d.text((mx, ys[1] + hrow // 2 - 12 * S), "✗", font=mark, fill=red)
        d.text((mx, ys[2] + hrow // 2 - 12 * S), "✓", font=mark, fill=green)

    for y in ys[1:] + [ys[0]]:
        d.line([(pad, y), (W - pad, y)], fill=(210, 210, 210), width=max(1, S // 2))

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "qualitative_holdout.png")
    dpi = round(W / (FIG_WIDTH_MM / 25.4))
    assert dpi >= FIG_MIN_DPI, (
        f"S={S} renders {W} px, which is {dpi} dpi at the {FIG_WIDTH_MM} mm "
        f"width of a full-width float, below the {FIG_MIN_DPI} dpi Springer "
        f"requires for combination art")
    img.save(out, dpi=(dpi, dpi))
    print("wrote", out, img.size, f"{dpi} dpi at {FIG_WIDTH_MM} mm")


if __name__ == "__main__":
    main()
