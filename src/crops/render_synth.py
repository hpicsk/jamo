"""Render the synthetic training sets of the manuscript training set
(sec:transfer): train {synthetic} x test {manuscript}, how far synthetic training
falls short of manuscript training.

Matches train_index.parquet type-for-type and count-for-count — same block
types, same per-type crop counts, holdout combinations excluded because the
manuscript training set excludes them — so the synthetic training source differs from the
manuscript source in appearance only. Blocks are shaped from conjoining-jamo
strings by raqm/HarfBuzz and pass through the same ink-bbox -> crop_to_canvas
pipeline as the real crops.

Two arms, both published:

  single  the one-family set (tab:transfer) -- UnBatang/UnBatangBold, the only
          family that composes *every* training type into a single block
          advance, selected by an all-or-nothing test enforced at startup.
  multi   the all-composing set, which sec:transfer reports in its text and
          sec:transfer compares with the one-family set -- every installed
          font that composes a given type is a candidate for that type's
          crops, so the all-composing set carries the maximum font diversity this host
          can supply instead of the maximum a single family can.

BASELINE: font inventory of the synthetic training set | obvious alternative: a
referee names "you rejected UnDotum for failing 6% of types instead of
rendering the 94% it composes" -- pixel-verified on this host, UnDotum
genuinely composes 94.2% of obsolete training types and UnTaza 89.6%, so font
diversity does exist below the all-or-nothing bar | tuning: two inventories,
the single family and every composing face on this host (39 overall, 10 on
obsolete blocks); both rendered, trained and reported |
discharge: sec:transfer. Both arms were trained over the seed set
config.SEEDS: the `multi` arm renders each type in every font that composes it
(39 faces overall, 10 on obsolete blocks, 2.9 per obsolete type on average) and
is trained and reported beside the single-font arm. With the interval of
app:intervals (seeds, block types and titles), multi minus single crosses 0
on seen types (+6.9 points, CI [-0.5, +14.3]) and on unseen combinations
(+0.0, CI [-1.1, +1.1]), so sec:transfer reports no detected difference
between the inventories, the higher multi-font seen rate bounds what
synthetic training reached, and the compositional bound survives the
inventory. The media-transfer ordering on seen types (manuscript
supervision above printed above multi-font synthetic) is intact under the
widest synthetic set this host renders.

BASELINE: degradation model of the synthetic training set (FONT_SIZE, CANVAS,
INK_MAX, MARGIN_MAX, BLUR_MAX, INK_THRESH and ADVANCE_TOL below) | obvious
alternative: a referee names "your 9.2% synthetic rate is your rasterizer, not
synthetic data" | tuning: none -- one setting of the seven constants, never
swept | discharge: sec:transfer, by argument from evidence in hand rather
than by a sweep of those constants. Two measurements bound the
appearance model rather than only its font inventory. The multi arm fits a sample of its
own render at 99.0% while transferring to manuscript seen types at 9.2%, so
what separates the two is the distance between rendered and handwritten
appearance, not capacity and not training signal; and widening appearance
variation to every composing face on this host left the compositional rate
unmoved (+0.0, CI [-1.1, +1.1]), which bounds what further variation of
this kind can buy. What is NOT discharged is a different class of render, and
sec:conclusion scopes the claim to renders of outline fonts: the published rate holds for geometric outlines with
additive ink, margin and blur jitter, not for synthetic training data in
general.

Advance width alone cannot qualify a font: a face with no Hangul renders every
character as .notdef at one uniform advance and passes vacuously. Measured
here, NanumBarunGothicBold clears the advance test on 74.4% of obsolete types
while rendering all of them byte-identical to .notdef, and Padauk-Bold clears
it on 100% while having no Hangul at all. `composable` therefore pixel-verifies
each type: the render must differ from .notdef, must actually carry ink -- some
faces map an unsupported block to a blank outline with a set advance rather
than to .notdef -- and, for a block carrying obsolete jamo, must differ from the
same block with those jamo stripped, which is what catches a face that silently
drops the jamo and composes the modern remainder.

Run from the repository root:  python src/crops/render_synth.py {single|multi}
Writes CROP_DIR/{synth,synth_multi}_train.npy + _index.parquet.
"""

import glob
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CROP_DIR, SEED, CROP_SIZE, MODERN_CHO, MODERN_JUNG,
                    MODERN_JONG, FILLER_CHO, FILLER_JUNG)
from crops.extract_crops import crop_to_canvas

# The single arm's family, and the roots the multi arm scans for candidates.
FONT_PATHS = ("/usr/share/fonts/truetype/unfonts-core/UnBatang.ttf",
              "/usr/share/fonts/truetype/unfonts-core/UnBatangBold.ttf")
FONT_ROOT = "/usr/share/fonts"
# Renderer values defining the appearance model. These are the constants the
# BASELINE tag above names; the bound they support is discharged by argument in
# sec:transfer, not by a sweep over them, and sec:transfer states the
# residual scope that leaves.
FONT_SIZE = 72     # render size; downstream resize matches real crops
CANVAS = 160       # render canvas, large enough that no block clips at 72px
INK_MAX = 80       # ink gray-level ceiling: real ink density varies
MARGIN_MAX = 0.15  # per-side bbox margin: annotated boxes are loose
BLUR_MAX = 1.0     # Gaussian sigma ceiling: digitization / ink-spread blur
INK_THRESH = 250   # antialiased-edge cutoff when finding the ink bbox
ADVANCE_TOL = 2    # px slack on the single-block advance: hinting rounds
                   # advances by up to a pixel at FONT_SIZE
HAN = "한"     # 한, a modern block every Hangul face carries
NOTDEF = "\uE000"  # private use, unassigned in every face: the .notdef render

# Set by main() before the worker pool forks, so workers inherit both.
_ARM_FONTS = None   # paths in use for this arm, sorted
_TYPE_FONTS = None  # nfd -> indices into _ARM_FONTS that compose it
_fonts = None


def fonts():
    global _fonts
    if _fonts is None:
        _fonts = [ImageFont.truetype(p, FONT_SIZE,
                                     layout_engine=ImageFont.Layout.RAQM)
                  for p in _ARM_FONTS]
    return _fonts


def _ink(font, s):
    """(md5, has_ink) of the raw render of `s`.

    The hash supports identity comparisons between glyphs; has_ink separates a
    blank glyph -- an unsupported block mapped to an empty outline with a set
    advance, distinct from .notdef -- from one that actually draws.
    """
    img = Image.new("L", (CANVAS, CANVAS), 255)
    ImageDraw.Draw(img).text((CANVAS // 2, CANVAS // 2), s, font=font, fill=0,
                             anchor="mm")
    a = np.asarray(img)
    return hashlib.md5(a.tobytes()).hexdigest(), bool((a < INK_THRESH).any())


def _strip_obsolete(nfd):
    """The block with its obsolete jamo removed (sec:norm's modern ranges)."""
    return "".join(
        c for c in nfd
        if any(lo <= ord(c) <= hi
               for lo, hi in (MODERN_CHO, MODERN_JUNG, MODERN_JONG))
        or ord(c) in (FILLER_CHO, FILLER_JUNG))


def composable(path, types):
    """The types `path` genuinely composes into one block, pixel-verified.

    See the module docstring for why the advance test alone is not enough.
    """
    font = ImageFont.truetype(path, FONT_SIZE,
                              layout_engine=ImageFont.Layout.RAQM)
    if font.getlength(HAN) <= 0:
        return ()
    notdef, _ = _ink(font, NOTDEF)
    if _ink(font, HAN)[0] == notdef:
        return ()                       # no Hangul: every glyph is .notdef
    w1 = font.getlength(HAN)
    ok = []
    for t in types:
        if abs(font.getlength(t) - w1) > ADVANCE_TOL:
            continue
        h, inked = _ink(font, t)
        if h == notdef or not inked:
            continue                    # missing glyph, or a blank outline
        bare = _strip_obsolete(t)
        if bare != t and _ink(font, bare)[0] == h:
            continue                    # obsolete jamo silently dropped
        ok.append(t)
    return tuple(ok)


def render_one(nfd, off):
    # per-crop rng keyed by global offset: deterministic under any chunking
    rng = np.random.default_rng((SEED, off))
    cand = _TYPE_FONTS[nfd]
    fi = cand[int(rng.integers(len(cand)))]
    img = Image.new("L", (CANVAS, CANVAS), 255)
    ImageDraw.Draw(img).text((CANVAS // 2, CANVAS // 2), nfd,
                             font=fonts()[fi],
                             fill=int(rng.integers(0, INK_MAX + 1)),
                             anchor="mm")
    sigma = float(rng.uniform(0.0, BLUR_MAX))
    if sigma > 0:
        img = img.filter(ImageFilter.GaussianBlur(sigma))
    a = np.asarray(img)
    ys, xs = np.nonzero(a < INK_THRESH)
    assert len(xs), f"no ink rendered for {nfd!r}"
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx = (x1 - x0) * rng.uniform(0.0, MARGIN_MAX, 2)
    my = (y1 - y0) * rng.uniform(0.0, MARGIN_MAX, 2)
    x0, y0 = int(x0 - mx[0]), int(y0 - my[0])
    w, h = int(x1 + mx[1]) - x0, int(y1 + my[1]) - y0
    return fi, crop_to_canvas(img, x0, y0, w, h)


def worker(args):
    start, nfds = args
    return [(start + i, *render_one(nfd, start + i))
            for i, nfd in enumerate(nfds)]


def build_font_table(arm, types):
    """Fill _ARM_FONTS / _TYPE_FONTS for `arm`. Must run before the pool forks."""
    global _ARM_FONTS, _TYPE_FONTS
    if arm == "single":
        cov = {p: composable(p, types) for p in FONT_PATHS}
        for p, ok in cov.items():
            assert len(ok) == len(types), (
                f"{len(types) - len(ok)} training types do not compose to a "
                f"single block advance in {p}: "
                f"{[t for t in types if t not in set(ok)][:5]}")
    else:
        cov = {}
        for p in sorted(glob.glob(os.path.join(FONT_ROOT, "**", "*.ttf"),
                                  recursive=True)):
            ok = composable(p, types)
            if ok:
                cov[p] = ok
    _ARM_FONTS = tuple(sorted(cov))
    _TYPE_FONTS = {}
    for i, p in enumerate(_ARM_FONTS):
        for t in cov[p]:
            _TYPE_FONTS.setdefault(t, []).append(i)
    missing = [t for t in types if t not in _TYPE_FONTS]
    assert not missing, (
        f"{len(missing)} training types compose in no installed font, so the "
        f"synthetic set would not match the manuscript inventory: {missing[:5]}")
    per = np.array([len(_TYPE_FONTS[t]) for t in types])
    print(f"{arm}: {len(_ARM_FONTS)} fonts, {len(types)} types, "
          f"fonts per type min={per.min()} median={int(np.median(per))} "
          f"max={per.max()}", flush=True)


def main():
    assert len(sys.argv) == 2 and sys.argv[1] in ("single", "multi"), \
        "usage: render_synth.py {single|multi}"
    arm = sys.argv[1]
    stem = "synth_train" if arm == "single" else "synth_multi_train"

    idx = pd.read_parquet(os.path.join(CROP_DIR, "train_index.parquet"),
                          columns=["nfd", "L", "V", "T", "obsolete"])
    idx = idx.sort_values("nfd", kind="stable").reset_index(drop=True)
    types = idx["nfd"].unique()
    build_font_table(arm, types)

    mmap = np.lib.format.open_memmap(
        os.path.join(CROP_DIR, f"{stem}.npy"), mode="w+",
        dtype=np.uint8, shape=(len(idx), CROP_SIZE, CROP_SIZE))
    font_col = np.empty(len(idx), dtype=np.int64)
    nfds = idx["nfd"].tolist()
    chunks = [(s, nfds[s:s + 2048]) for s in range(0, len(nfds), 2048)]
    done = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for out in ex.map(worker, chunks):
            for off, fi, arr in out:
                mmap[off] = arr
                font_col[off] = fi
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(chunks)} chunks", flush=True)
    mmap.flush()

    idx["font"] = pd.Series(font_col).map(
        {i: os.path.basename(p) for i, p in enumerate(_ARM_FONTS)})
    idx[["font", "nfd", "L", "V", "T", "obsolete"]].to_parquet(
        os.path.join(CROP_DIR, f"{stem}_index.parquet"))
    print(f"done: {len(idx)} synthetic crops ({arm})")


if __name__ == "__main__":
    main()
