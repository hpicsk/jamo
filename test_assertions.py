"""Executable assertions backing the quantitative claims of paper/main.tex.

Every quantitative claim in the manuscript is asserted against
the actual produced data files, and each failure message quotes the sentence
it falsifies plus the \\label slug of the section holding it, so a failure
names the paragraph to fix. paper/main.tex is the specification; the few
checks below that guard corpus structure the manuscript never claims say so
explicitly and are integrity guards, not claim tests.

Each claim is one test function, so a regenerated result reports every
sentence it broke instead of only the first: re-running this belongs to the
same commit as the regeneration, and stopping at the first failure turns one
commit into one round trip per stale sentence. Run either:
    python test_assertions.py
    pytest test_assertions.py
The functions are pytest's by name; the __main__ runner at the bottom is what
keeps the suite runnable in the locked environment of requirements.txt, which
pins the published run and carries no test runner.
"""

import ast
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from common.config import (CHAR_TABLE, CROP_DIR, SPLIT_DIR, RESULT_DIR, REF_SEED_DIR,
                           PAGE_DIR, PUB_SPLIT_FRACTIONS, MODERN_CHO, MODERN_JUNG,
                           MODERN_JONG, FILLER_CHO, FILLER_JUNG,
                           MIN_COMPONENT_TYPES, MIN_COMPONENT_TOKENS,
                           CAP_TRAIN_PER_TYPE, CAP_EVAL_PER_TYPE, SEEDS, EPOCHS,
                           CROP_SIZE, HOLDOUT_BANDS, HOLDOUT_PER_BAND,
                           IOU_THRESH, PANEL, PANEL_KEYS,
                           panel_without, probe_arms, TITLE_FOLD_SUBDIR, TITLE_FOLDS,
                           V_RIGHT, V_BOTTOM)
from common.stats import t_crit
from paper import gen_params

df = pd.read_parquet(
    CHAR_TABLE,
    columns=["media", "publication", "page", "nfd", "category", "obsolete",
             "roundtrip_ok", "L", "V", "T"])


# sec:corpus — "\releasedPairs image and label pairs and \releasedChars
# annotated characters"
def test_corpus_released_pairs():
    n_pages = df["page"].nunique()
    assert n_pages == 40586, (
        f"Manuscript claims '\\releasedPairs image and label pairs' = 40,586 "
        f"(sec:corpus) but table has {n_pages}")
    assert len(df) == 8888210, (
        f"Manuscript claims '\\releasedChars annotated characters' = 8,888,210 "
        f"(sec:corpus) but table has {len(df)}")


# sec:corpus — the medium breakdown behind \manuscriptChars and \manuscriptPct:
# "Handwritten manuscripts supply \manuscriptPct% of the released characters,
# and woodblock and movable-type prints the rest."
# sec:intro — the long tail, as a number: "the median one of those block types
# occurs \msObsoleteTypeMedian times across those manuscripts". The check is on the
# median of the same set \msObsoleteTypes counts.
def test_intro_obsolete_type_median():
    freq = (df[(df["category"] == "block") & (df["media"] == "필사본")
               & df["obsolete"]]["nfd"].astype(str).value_counts())
    got = int(freq.median())
    assert got == 12, (
        f"Manuscript claims 'the median one of those types occurs "
        f"\\msObsoleteTypeMedian times' = 12 (sec:intro) but the "
        f"{len(freq)} manuscript obsolete block types have median {got}")


def test_corpus_manuscript_chars():
    media = df.groupby("media", observed=True).size()
    assert int(media["필사본"]) == 5943634, (
        f"Manuscript reports \\manuscriptChars = 5,943,634 manuscript characters "
        f"(sec:corpus) but data shows {int(media['필사본']):,}")
    assert set(media.index) == {"필사본", "목판본", "활자본"}, (
        f"Manuscript claims 'woodblock and movable-type prints the rest' "
        f"(sec:corpus) but the media are {sorted(media.index)}")


# INTEGRITY GUARD, not a manuscript claim. paper/main.tex states nothing about
# the corpus difficulty grades; these four checks pin the medium/difficulty
# confound in the source annotation -- difficulty is graded per publication
# rather than per character, and the grades are near-disjoint by medium --
# because a regrade would silently change what a publication-disjoint split
# controls for. They quote the corpus deliberately: there is no manuscript
# sentence to quote.
diff = pd.read_parquet(CHAR_TABLE, columns=["media", "difficulty", "publication"])


def test_integrity_guard():
    per_pub_grades = diff.groupby("publication", observed=True)["difficulty"].nunique()
    assert (per_pub_grades == 1).all(), (
        f"Source annotation grades difficulty per publication, not per "
        f"character (no manuscript claim), but "
        f"{int((per_pub_grades > 1).sum())} publications carry multiple grades")


pub_diff = diff.drop_duplicates("publication")[["media", "difficulty"]]


def test_integrity_guard_2():
    ms_grades = set(pub_diff.loc[pub_diff["media"] == "필사본", "difficulty"])
    assert ms_grades == {"C", "D", "E"}, (
        f"Source annotation gives 필사본 publications only C/D/E "
        f"(no manuscript claim), but "
        f"manuscript publication grades are {sorted(ms_grades)}")


printed_pubs = pub_diff[pub_diff["media"] != "필사본"]


def test_integrity_guard_3():
    n_ab = int(printed_pubs["difficulty"].isin(["A", "B"]).sum())
    assert len(printed_pubs) == 249 and n_ab == 242, (
        f"Source annotation makes printed publications almost exclusively "
        f"A/B, 242 of 249 (no manuscript claim), but data "
        f"shows {n_ab} of {len(printed_pubs)}")


def test_integrity_guard_4():
    exc = printed_pubs[~printed_pubs["difficulty"].isin(["A", "B"])]
    exc_counts = {(m, d): int(n) for (m, d), n in
                  exc.groupby(["media", "difficulty"], observed=True).size().items()}
    assert exc_counts == {("목판본", "C"): 1, ("목판본", "미상"): 6}, (
        f"Source annotation gives the printed exceptions as one 목판본 "
        f"publication graded C and six graded 미상 (no manuscript "
        f"claim), but data shows {exc_counts}")


# sec:norm — "The check records \roundtripFailures failures across the
# \roundtripBlocks blocks that it examines. Outside those blocks, \junkLabels
# labels are not Korean text, ... so they cannot be mapped to a triple. Another
# \bareLetters labels are single letters rather than blocks. The corpus writes \compatJamo of those labels as
# compatibility jamo ..." and app:labels: "Blocks with the initial filler
# (U+115F) or the medial filler (U+1160) stay in the data."
def test_norm_roundtrip_failures():
    assert int((~df["roundtrip_ok"]).sum()) == 0, (
        "Manuscript claims '\\roundtripFailures failures' = 0 (sec:norm) but the "
        "triple->block->triple round-trip failed on at least one block")


def test_norm_roundtrip_failures_2():
    cat = df["category"].value_counts()
    assert int(cat.get("junk", 0)) == 8, (
        f"Manuscript claims '\\junkLabels labels are not Korean text' "
        f"= 8 (sec:norm) but data shows {int(cat.get('junk', 0))}")
    assert int(cat.get("single_letter", 0)) == 2721, (
        f"Manuscript claims 'Another \\bareLetters labels are single letters' "
        f"= 2,721 "
        f"(sec:norm) but data shows "
        f"{int(cat.get('single_letter', 0))}")


# sec:norm — the \compatJamo split of \bareLetters: 2,720 compatibility jamo
# and 1 conjoining ᅀ
def test_norm_roundtrip_failures_3():
    sl_rows = df.loc[df["category"] == "single_letter", "nfd"].astype(str)
    n_compat = int(sl_rows.map(lambda s: len(s) == 1 and 0x3130 <= ord(s) <= 0x318F).sum())
    n_pansios = int((sl_rows == "ᅀ").sum())
    assert n_compat == 2720 and n_pansios == 1 and n_compat + n_pansios == len(sl_rows), (
        f"Manuscript claims 'one conjoining jamo (U+1140, PANSIOS) and "
        f"\\compatJamo compatibility jamo' "
        f"= 2,720 of 2,721 (sec:norm) but data shows {n_compat} compatibility / "
        f"{n_pansios} conjoining ᅀ of {len(sl_rows)}")


blocks = df[df["category"] == "block"]


def test_norm_roundtrip_failures_4():
    n_filler = int(blocks["nfd"].astype(str).str.startswith("ᅟ").sum())
    n_filler_v = int((blocks["V"] == FILLER_JUNG).sum())
    assert n_filler > 0 and n_filler_v > 0, (
        f"Manuscript claims 'Blocks with the initial filler (U+115F) or the "
        f"medial filler (U+1160) stay in the data' (app:labels) but the blocks "
        f"hold {n_filler:,} and {n_filler_v:,} of them")


# sec:intro — "Obsolete jamo appear in \obsoletePct% of the corpus's syllable
# blocks." The fillers are excluded
# from the obsolete test (sec:norm), so a block written with a filler in an
# empty slot is not obsolete on that ground alone.
def test_corpus_obsolete_blocks():
    n_obs = int(blocks["obsolete"].sum())
    assert n_obs == 1655581, (
        f"Integrity guard behind \\obsoletePct (no manuscript sentence prints "
        f"the count): 1,655,581 obsolete blocks, but data shows {n_obs:,}")
    assert math.isclose(n_obs / len(blocks), 0.186, abs_tol=0.0005), (
        f"Manuscript claims 'Obsolete jamo appear in \\obsoletePct% of the "
        f"corpus's syllable blocks' = 18.6% (sec:intro) but "
        f"data shows {100 * n_obs / len(blocks):.2f}%")


def test_corpus_obsolete_blocks_2():
    obs_types = blocks.loc[blocks["obsolete"], "nfd"].nunique()
    assert obs_types == 2876, (
        f"gen_params publishes \\obsoleteTypes = 2,876 distinct obsolete block "
        f"types (sec:corpus) but data shows {obs_types}")


def test_corpus_obsolete_blocks_3():
    FILLERS = (FILLER_CHO, FILLER_JUNG)
    obs_jamo = set()
    for L, V, T in blocks.loc[blocks["obsolete"], ["L", "V", "T"]].drop_duplicates().itertuples(index=False):
        for cp, modern_check in ((L, MODERN_CHO), (V, MODERN_JUNG),
                                 (T, MODERN_JONG)):
            if cp in FILLERS:
                continue
            if cp != 0 and not (modern_check[0] <= cp <= modern_check[1]):
                obs_jamo.add(cp)
    assert len(obs_jamo) == 129, (
        f"gen_params publishes \\obsoleteJamo = 129 distinct obsolete jamo "
        f"(sec:corpus) but data shows {len(obs_jamo)}")
    # sec:norm — the fillers must never be counted as obsolete jamo
    assert not (set(FILLERS) & obs_jamo), (
        "Manuscript claims a block counts as obsolete only when a jamo lies "
        "'when any of its jamo other than a filler lies outside the modern "
        "inventory' (sec:norm) but a filler is being counted as an obsolete jamo")


# sec:holdout — "\obsoleteTrainTypes obsolete types occur in those publications
# and \holdoutEligibleTypes obsolete types meet this condition." The predicate
# and its scope are build_splits.py:76-78: component attestation counted over
# manuscript TRAINING publications, the pool the holdout is drawn from.
_ps = json.load(open(os.path.join(SPLIT_DIR, "pub_split.json")))["pub_split"]
_train_pubs = {p for p, s in _ps.items() if s == "train"}
_ms = blocks[blocks["media"] == "필사본"]
_ms_train = _ms[_ms["publication"].isin(_train_pubs)]
_type_freq = Counter(_ms_train["nfd"].astype(str).tolist())
_obs_train = set(_ms_train.loc[_ms_train["obsolete"], "nfd"].astype(str).unique())
_comp_types, _comp_tokens = Counter(), Counter()


def test_holdout_obsolete_train_types():
    for _t, _n in _type_freq.items():
        for _c in _t:
            _comp_types[_c] += 1
            _comp_tokens[_c] += _n
    assert len(_obs_train) == 484, (
        f"Manuscript claims \\obsoleteTrainTypes = 484 obsolete types attested "
        f"in manuscript training publications (sec:holdout) but data shows "
        f"{len(_obs_train)}")


def test_holdout_obsolete_train_types_2():
    n_eligible = sum(
        all(_comp_types[c] - 1 >= MIN_COMPONENT_TYPES and
            _comp_tokens[c] - _type_freq[t] >= MIN_COMPONENT_TOKENS for c in t)
        for t in _obs_train)
    assert n_eligible == 442, (
        f"Manuscript claims '\\obsoleteTrainTypes obsolete types occur in those "
        f"publications and \\holdoutEligibleTypes obsolete types meet this "
        f"condition' (sec:holdout) but data shows "
        f"{n_eligible}")


# sec:holdout — publication-disjoint split: no publication crosses splits, and
# token fractions approximate the configured 70/10/20
ps = json.load(open(os.path.join(SPLIT_DIR, "pub_split.json")))
ms = df[(df["media"] == "필사본") & (df["category"] == "block")]


def test_setup_publication_disjoint():
    frac = {s: 0 for s in PUB_SPLIT_FRACTIONS}
    pub_tokens = ms.groupby("publication", observed=True).size()
    for pub, n in pub_tokens.items():
        frac[ps["pub_split"][pub]] += int(n)
    total = sum(frac.values())
    for s, target in PUB_SPLIT_FRACTIONS.items():
        got = frac[s] / total
        assert abs(got - target) < 0.02, (
            f"Manuscript prints the train/val/test split as '\\pubTrainPct / "
            f"\\pubValPct / \\pubTestPct\\%' of manuscript tokens (tab:setup), "
            f"targeting {target:.0%} in '{s}', but split delivers "
            f"{got:.1%}")


# sec:holdout — "the provider's official page-level split shares all of its
# validation publications with training". This is the premise the whole re-split rests on
# (a premise is a claim about the data), and the released table
# carries the provider's own split label, so it is checkable rather than
# assumed. train_detector.py's header makes the same publication-sharing point
# about the corpus the provider's reference detector was trained on.
def test_setup_official_page():
    _offdf = pd.read_parquet(
        CHAR_TABLE, columns=["media", "publication", "split_official", "category"])
    _offdf = _offdf[(_offdf["media"] == "필사본") & (_offdf["category"] == "block")]
    _off = _offdf.groupby("split_official", observed=True)["publication"].apply(
        lambda s: set(s.astype(str)))
    _off_val, _off_train = _off["Validation"], _off["Training"]
    assert _off_val and _off_val <= _off_train, (
        f"Manuscript claims 'The provider's official split divides publications "
        f"by page' (sec:holdout), so each official validation publication also "
        f"has pages in training, but "
        f"{len(_off_val - _off_train)} of {len(_off_val)} official validation "
        f"publications are absent from the official training split")


# sec:holdout — unseen types: components remain attested after removal
held = json.load(open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]
held_types = {h["nfd"] for h in held}
train_pubs = {p for p, s in ps["pub_split"].items() if s == "train"}
ms_train = ms[ms["publication"].isin(train_pubs)]


def test_holdout_held_out():
    remaining = set(ms_train.loc[~ms_train["nfd"].isin(held_types), "nfd"].unique())
    remaining_jamo = {c for t in remaining for c in t}
    for h in held:
        for c in h["nfd"]:
            assert c in remaining_jamo, (
                f"Manuscript claims 'training still shows each jamo of an "
                f"unseen combination in several blocks' (sec:holdout) but "
                f"component U+{ord(c):04X} of unseen block {h['nfd']!r} is "
                f"unattested in remaining training types")


def assert_holdout_current(corpus, held_rows, ms_train_blocks):
    """The committed holdout must still derive from the char table on disk.

    Regenerating a char table without re-running build_splits is the
    ground-truth drift that silently invalidates every downstream number: the
    obsolescence rule changed once already (the filler correction in sec:norm)
    and reshuffled 39 of the 504 corpus's 180 unseen types. Rather than
    duplicate build_splits' selection logic here, this checks the two
    properties selection recorded -- each held type is obsolete under the
    current rule, and its train_freq matches the current count.
    """
    freq = ms_train_blocks["nfd"].value_counts()
    obs = set(ms_train_blocks.loc[ms_train_blocks["obsolete"], "nfd"].unique())
    stale = [h["nfd"] for h in held_rows if h["nfd"] not in obs]
    assert not stale, (
        f"Manuscript claims the {corpus} unseen combinations are 'obsolete block "
        f"types' (sec:holdout) under the obsolescence rule of sec:norm, "
        f"but {len(stale)} committed unseen types are not obsolete against "
        f"the char table on disk: {stale[:5]} -- the split is stale, re-run "
        f"src/corpus/build_splits.py and retrain")
    drifted = [(h["nfd"], h["train_freq"], int(freq.get(h["nfd"], 0)))
               for h in held_rows if int(freq.get(h["nfd"], 0)) != h["train_freq"]]
    assert not drifted, (
        f"The {corpus} holdout's recorded training frequencies no longer match "
        f"the char table on disk, so the rarity bands sec:holdout stratifies by "
        f"are stale: {drifted[:5]} (nfd, recorded, actual)")


def test_holdout_held_out_2():
    assert_holdout_current("primary", held, ms_train)


# tab:setup — "Training crops \trainCrops of \trainCropsUncapped" and "Block
# types \trainTypes"; sec:holdout — "removes \holdoutTotal obsolete block types
# from training ... with \holdoutPerBand combinations per band"
tri = json.load(open(os.path.join(REF_SEED_DIR, "recognizer_metrics_triple.json")))
hol = json.load(open(os.path.join(REF_SEED_DIR, "recognizer_metrics_holistic.json")))


def test_setup_train_crops():
    assert tri["train_crops"] == 568949 and hol["train_crops"] == 568949, (
        f"Manuscript prints 'Training crops \\trainCrops' = 568,949 (tab:setup) "
        f"but results show "
        f"{tri['train_crops']:,} / {hol['train_crops']:,}")
    assert tri["n_block_types"] == 1573, (
        f"Manuscript prints 'Block types \\trainTypes' = 1,573 (tab:setup) "
        f"but results show "
        f"{tri['n_block_types']}")


# tab:setup — "Training crops \trainCrops of \trainCropsUncapped"; sec:setup —
# "unseen combinations are not
# capped". Pins both the post-cap count the manuscript prints and the pre-cap
# pool it is quoted against, so the cap cannot silently change size.
def test_setup_train_crops_2():
    _uncapped = int((~_ms_train["nfd"].astype(str).isin(
        {h["nfd"] for h in held})).sum())
    assert _uncapped == 3782336, (
        f"Manuscript claims \\trainCropsUncapped = 3,782,336 manuscript training "
        f"crops available before the per-type cap (tab:setup) but data shows "
        f"{_uncapped:,}")
    assert tri["train_crops"] < _uncapped, (
        f"Manuscript claims a training cap of {CAP_TRAIN_PER_TYPE} crops per type "
        f"reduces the pool (tab:setup) but the post-cap count "
        f"{tri['train_crops']:,} is not below the pre-cap {_uncapped:,}")


# The asymmetry the manuscript discloses: unseen-type crops are uncapped, so at
# least one unseen type exceeds the evaluation cap that binds test_seen.
def test_setup_train_crops_3():
    _held_freq = Counter(_ms[_ms["nfd"].astype(str).isin(
        {h["nfd"] for h in held})]["nfd"].astype(str).tolist())
    assert max(_held_freq.values()) > CAP_EVAL_PER_TYPE, (
        f"tab:setup prints 'Unseen combinations \\holdoutTotal, crops uncapped' "
        f"while "
        f"evaluation crops are capped at {CAP_EVAL_PER_TYPE} per type "
        f"(sec:setup) but no unseen type exceeds that cap, so the stated "
        f"asymmetry has no effect and the sentence overclaims")


def test_setup_train_crops_4():
    band_counts = pd.Series([h["band"] for h in held]).value_counts()
    assert len(held) == 180 and (band_counts == 60).all(), (
        f"Manuscript claims 'We exclude from training \\holdoutTotal "
        f"obsolete block types' = 180 (sec:holdout), and that each band 'contributes "
        f"\\holdoutPerBand unseen combinations' = 60 (app:labels) but "
        f"split has {len(held)} ({band_counts.to_dict()})")


# ---------------------------------------------------------------------------
# Descriptive diagnostics — every number the
# manuscript prints from these is a mean over config.SEEDS, aggregated by
# src/analysis/aggregate_diagnostics.py into results/seeds/diagnostics.json. The sequence
# decoder is run-to-run unstable, so these were moved off the reference seed;
# each assertion loads the 5-seed mean and checks the printed value.
# ---------------------------------------------------------------------------
DIAG = json.load(open(os.path.join(RESULT_DIR, "seeds", "diagnostics.json")))


def _t_two_sided_p(t, df):
    """Two-sided Student t p-value, the regularized incomplete beta
    I_x(df/2, 1/2) at x = df / (df + t^2), by its continued fraction. The suite
    carries no scipy, because requirements.txt pins the published run."""
    a, b, x = df / 2, 0.5, df / (df + t * t)
    if x <= 0.0:
        return 0.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1 - x))
    if x >= (a + 1) / (a + b + 2):
        a, b, x, flip = b, a, 1 - x, True
    else:
        flip = False
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / d
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 / (1 + num * d)
            c = 1 + num / c
            h *= d * c
    tail = front * h / a
    return 1 - tail if flip else tail


def test_mechanism_featural_base_letters():
    fe = json.load(open(os.path.join(REF_SEED_DIR, "recognizer_metrics_featural.json")))
    assert fe["n_base_letters"] == 41, (
        f"Manuscript claims 'The base letters are the \\featuralBaseLetters "
        f"letters whose names compose the Unicode names of the training jamo' "
        f"= 41 "
        f"(sec:recognizers) but data shows {fe['n_base_letters']}")


# tab:ports — the sequence decoder's alphabet: "An alphabet of \idsTokens
# symbols, one per base letter other than the filler and one each for the
# initial and medial fillers".
def test_mechanism_ids_tokens():
    ids = json.load(open(os.path.join(REF_SEED_DIR, "recognizer_metrics_ids.json")))
    assert ids["n_base_letters"] == 42, (
        f"tab:ports claims 'An alphabet of \\idsTokens symbols, one per base "
        f"letter other than the filler and one each for the initial and medial "
        f"fillers' = 42 = 40 + 2 but data shows "
        f"{ids['n_base_letters']}")


def seed_runs(fname):
    """One model's run under every seed of config.SEEDS, read from the sweep."""
    return [json.load(open(os.path.join(RESULT_DIR, "seeds", str(s), fname)))
            for s in SEEDS]


def per_seed(runs, *keys):
    out = []
    for r in runs:
        d = r
        for k in keys:
            d = d[k]
        out.append(d)
    return out


def mean(v):
    return sum(v) / len(v)


def sd(v):
    """Sample sd (n-1), the convention aggregate_seeds and gen_params use."""
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


# sec:transfer — "Trained on \printedTrainCrops printed-media crops, the decoder
# reaches \printedSeen% on manuscript seen types and \printedHeld% on unseen
# combinations ... The same printed training reaches \printedVal% on printed
# pages of publications outside its training set", with sec:sources stating that the printed vocabulary "contains
# every jamo of the manuscript test sets" (the vocabulary and unreachable-share
# checks are what make that clause true, so they guard the sentence, not a
# separate claim).
# The arm is swept over SEEDS like the manuscript and synthetic arms it sits
# between in the media-transfer ordering, so every accuracy below is a seed mean and the
# structural facts are asserted across all runs.
PR = seed_runs("transfer_printed_metrics.json")


def test_rq2_printed_train_crops():
    ms_train = json.load(open(os.path.join(REF_SEED_DIR,
                                           "recognizer_metrics_slotattn.json")))["train_crops"]
    assert all(v > ms_train for v in per_seed(PR, "train_crops")), (
        f"Manuscript claims the printed source gives '\\printedTrainCrops crops, "
        f"more than the \\trainCrops crops of manuscript training' (sec:sources) "
        f"but manuscript training has {ms_train:,}")
    assert set(per_seed(PR, "train_crops")) == {705172}, (
        f"Manuscript claims '\\printedTrainCrops printed-media crops' = 705,172 "
        f"(sec:transfer) but runs show {sorted(set(per_seed(PR, 'train_crops')))}")
    assert all(v == {"L": 67, "V": 74, "T": 53}
               for v in per_seed(PR, "vocab_sizes")), (
        f"Manuscript claims the printed training vocabulary 'contains every jamo "
        f"of the manuscript test sets' (sec:sources), which rests on vocabulary "
        f"sizes L 67 / V 74 / T 53, but runs show {per_seed(PR, 'vocab_sizes')}")
    # Size is necessary and not sufficient: a larger printed vocabulary can still
    # miss a manuscript component, and composition can change at constant size.
    # unreachable_share is the containment the sentence actually claims, so it is
    # asserted on each of the four manuscript evaluation sets.
    for _s in ("val", "test_seen", "holdout_unseen_pubs", "holdout_seen_pubs"):
        assert set(per_seed(PR, _s, "unreachable_share")) == {0.0}, (
            f"Manuscript claims the printed training vocabulary 'contains every "
            f"jamo of the manuscript test sets' (sec:sources) but {_s} shows "
            f"unreachable shares {per_seed(PR, _s, 'unreachable_share')}")


# sec:transfer / sec:transfer — the two synthetic arms, both swept over
# config.SEEDS. The all-composing set is the rate sec:transfer publishes and
# the one-family set is reported beside it in sec:transfer; the
# all-composing set is the ablation that discharges render_synth.py's
# BASELINE tag.
SYNTH_STEM = {"single": "synth_train", "multi": "synth_multi_train"}
SY = {arm: seed_runs(f"transfer_{stem}_metrics.json")
      for arm, stem in SYNTH_STEM.items()}


def sy_vals(arm, *keys):
    return per_seed(SY[arm], *keys)


def sy_mean(arm, *keys):
    return mean(sy_vals(arm, *keys))


# The premise the synthetic source rests on: the arms differ in appearance only,
# so every run of both arms matches the manuscript training set crop-for-crop
# (promoted regardless of the ablation's verdict).
def test_premise_synthetic():
    for arm in SYNTH_STEM:
        got = sy_vals(arm, "train_crops")
        assert set(got) == {568949} == {tri["train_crops"]}, (
            f"Manuscript claims 'The synthetic source renders font outlines into "
            f"one crop for each manuscript training crop' (sec:sources), so every "
            f"{arm}-arm run must have "
            f"\\trainCrops = 568,949 crops, but runs show {got} vs manuscript "
            f"{tri['train_crops']:,}")


# The same premise at the render, not just the run: each synthetic set reproduces the
# manuscript training set type-for-type and count-for-count, so the arms differ
# in appearance alone. Ink is guarded where it is produced -- render_one asserts
# every crop carries ink -- so it is not re-scanned here.
# value_counts orders by frequency, and the synthetic sets are written sorted by type,
# so both sides are sorted by index before comparison.
ms_idx = pd.read_parquet(os.path.join(CROP_DIR, "train_index.parquet"),
                         columns=["nfd"])["nfd"].value_counts().sort_index()
SY_IDX = {arm: pd.read_parquet(
    os.path.join(CROP_DIR, f"{stem}_index.parquet"),
    columns=["font", "nfd", "obsolete"]) for arm, stem in SYNTH_STEM.items()}


def test_premise_render():
    for arm, sidx in SY_IDX.items():
        got = sidx["nfd"].value_counts().sort_index()
        assert got.equals(ms_idx), (
            f"Manuscript claims each synthetic set 'renders font outlines into one "
            f"crop for each manuscript training crop of the same block type' "
            f"(sec:sources), but the "
            f"{arm} arm differs on "
            f"{int((got != ms_idx.reindex(got.index)).sum())} of "
            f"{len(ms_idx)} block types")


# sec:transfer — the inventory the ablation actually varied. \synthFonts /
# \synthMultiFonts / \synthMultiObsoleteFonts are tab:transfer(b) cells.
def test_fontablation_synth_fonts():
    syf = {arm: sidx["font"].nunique() for arm, sidx in SY_IDX.items()}
    syo = {arm: sidx.loc[sidx["obsolete"], "font"].nunique()
           for arm, sidx in SY_IDX.items()}
    assert syf == {"single": 2, "multi": 39} and syo == {"single": 2, "multi": 10}, (
        f"Manuscript claims 'the all-composing set draws each type's crops from "
        f"every available face that does so' (sec:sources), \\synthFonts = 2 "
        f"against \\synthMultiFonts = 39, with 10 faces on obsolete blocks, "
        f"but the indexes show {syf} / {syo}")
    assert set(SY_IDX["single"]["font"]) < set(SY_IDX["multi"]["font"]), (
        f"The ablation must widen the published inventory, not replace it "
        f"(sec:transfer), but the single arm's fonts "
        f"{sorted(set(SY_IDX['single']['font']))} are not a subset of the multi "
        f"arm's")


# sec:detection — the detector is "trained on \pageTrain manuscript pages with
# its operating threshold set on \pageVal validation pages. On \pageTest test
# pages, the detector reaches an F1 of \detFscore ..., counting a predicted box as
# found when its intersection over union with an annotated box exceeds
# \iouThresh. It misses \detMissPct% of the annotated characters". Swept over
# SEEDS, and each seed re-selects its own operating threshold on the validation
# pages, so the mean covers the whole train-and-threshold procedure.
DET = seed_runs("detector_metrics.json")


def test_detection_page_train():
    assert (set(per_seed(DET, "iou_threshold")) == {0.5}
            and set(per_seed(DET, "train_pages")) == {15593}), (
        f"Manuscript claims the detector is 'trained on \\pageTrain manuscript "
        f"pages' = 15,593 and counts a box when its intersection over union "
        f"'exceeds \\iouThresh' = 0.5 (sec:detection) but runs show IoU "
        f"{set(per_seed(DET, 'iou_threshold'))}, "
        f"{set(per_seed(DET, 'train_pages'))} pages")


def test_detection_page_train_2():
    page_split = (pd.read_parquet(os.path.join(PAGE_DIR, "pages_index.parquet"))
                  ["split"].value_counts().to_dict())
    assert (page_split.get("train") == 15593 and page_split.get("test") == 4549
            and page_split.get("val") == 2022), (
        f"Manuscript claims 'On \\pageTest test pages, the detector reaches an F1 of "
        f"\\detFscore' with 4,549 test and 2,022 validation pages "
        f"(sec:detection) but the page split is {page_split}")
    got = mean(per_seed(DET, "test", "f1"))
    assert math.isclose(got, 0.975, abs_tol=5e-4), (
        f"Manuscript claims the detector 'reaches an F1 of \\detFscore' = 0.975 "
        f"(sec:detection) but the {len(SEEDS)}-seed mean is {got:.4f}")
    miss = 100 * (1 - mean(per_seed(DET, "test", "recall")))
    assert math.isclose(miss, 2.2, abs_tol=0.05 + 1e-9), (
        f"Manuscript claims the detector 'misses \\detMissPct% of the annotated "
        f"characters' = 2.2 (sec:detection) but the {len(SEEDS)}-seed mean is "
        f"{miss:.3f}")


def test_detection_page_train_4():
    assert all(d["test"]["threshold"] == d["val"]["threshold"] for d in DET), (
        f"Manuscript claims the detector has 'its operating threshold set on "
        f"\\pageVal validation pages' (sec:detection) but some run tested at a "
        f"different threshold: "
        f"{[(d['val']['threshold'], d['test']['threshold']) for d in DET]}")


# No assertion compares the detector against the provider's own published
# detection F1, and sec:detection makes no such comparison, because it is
# unverifiable in both directions: the provider's test split is withheld, and
# their reference model's weights were trained on publications this study's
# pages come from. The printed F1 stays pinned above.

# ---------------------------------------------------------------------------
# Second corpus (sibling dataset 504) — the identical
# protocol re-run on the 필사본 arm of AI Hub 504, whose source documents do
# not overlap the primary corpus (sec:corpus).
# Results live under data/rep504/ (produced with JAMO_DATASET=504); read that
# subtree directly, since this suite otherwise runs against the primary 71295
# dataset that the env-var-driven RESULT_DIR points at.
# ---------------------------------------------------------------------------
REP504 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "data", "rep504", "results")
REP504_SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "rep504", "splits")
REP504_SEEDS = os.path.join(REP504, "seeds", "20260706")
# Read from the committed 504 sweep under seeds/<seed>/, not from the results
# root, which holds no metrics: the train_crops and eval sizes checked below
# describe the holdout the sweep was run under (sec:corpus).
r5 = {m: json.load(open(os.path.join(REP504_SEEDS, f"recognizer_metrics_{m}.json")))
      for m in panel_without("ccrclip")}

# tab:setup, second-corpus rows — "Documents \repDocs, split \repTrainDocs /
# \repValDocs / \repTestDocs" and "Training crops \repTrainCrops over
# \repTypes types", which sec:corpus cites for the split of the second
# corpus's documents
ps5 = json.load(open(os.path.join(REP504_SPLITS, "pub_split.json")))["pub_split"]


def test_replication_rep_docs():
    doc_counts5 = pd.Series(list(ps5.values())).value_counts().to_dict()
    assert len(ps5) == 566 and doc_counts5 == {"train": 405, "test": 114, "val": 47}, (
        f"Manuscript prints 'Documents \\repDocs, split \\repTrainDocs / "
        f"\\repValDocs / \\repTestDocs' = 566 as 405/47/114 "
        f"(tab:setup) but split shows {len(ps5)} {doc_counts5}")
    assert (r5["slotattn"]["train_crops"] == 603704
            and r5["holistic"]["train_crops"] == 603704), (
        f"Manuscript prints 'Training crops \\repTrainCrops' = 603,704 "
        f"(tab:setup) but results show "
        f"{r5['slotattn']['train_crops']:,}")
    assert r5["slotattn"]["n_block_types"] == 2159, (
        f"Manuscript prints 'over \\repTypes types' = 2,159 "
        f"(tab:setup) but results show {r5['slotattn']['n_block_types']}")


# sec:corpus — the same holdout design as sec:holdout, \holdoutTotal
# combinations at \holdoutPerBand per rarity band
held5 = json.load(open(os.path.join(REP504_SPLITS, "holdout_types.json")))["held"]


def test_replication_holdout_total():
    band5 = pd.Series([h["band"] for h in held5]).value_counts()
    assert len(held5) == 180 and (band5 == 60).all(), (
        f"Manuscript claims 'The second corpus's \\holdoutTotal unseen "
        f"combinations are drawn under the same condition from the same three "
        f"bands' (sec:holdout), so 180 at "
        f"\\holdoutPerBand = 60 per band, but split has {len(held5)} "
        f"({band5.to_dict()})")


# The drift guard that matters most on this corpus: the filler correction in
# sec:norm reshuffled 39 of these 180 types, so a char table regenerated
# without re-running build_splits would leave every \rep* number describing a
# holdout the data no longer defines.
def test_replication_holdout_total_2():
    ct5 = pd.read_parquet(
        os.path.join(os.path.dirname(REP504), "char_table.parquet"),
        columns=["media", "publication", "nfd", "category", "obsolete"])
    ct5 = ct5[(ct5["media"] == "필사본") & (ct5["category"] == "block")]
    assert_holdout_current(
        "504", held5,
        ct5[ct5["publication"].isin({p for p, s in ps5.items() if s == "train"})])


# sec:discussion, budget limitation: "The shared budget stops five recognizers
# before their seen-type validation accuracy peaks, whereas no run records that
# accuracy for the sixth, the contrastive matcher". Measured on the per-epoch val curve the extended-budget
# runs record, read at the shared budget: no recorded arm
# has peaked by then. The five are these; the matcher's extended-budget runs
# predate the per-epoch recording, which is why the sentence is scoped to the
# runs that record that accuracy, and why ccrclip18 is absent from this loop.
def test_discussion_fourth_limitation():
    for _a in probe_arms(panel_without("ccrclip")):
        _curves = [r["val_curve"] for r in seed_runs(f"recognizer_metrics_{_a}.json")]
        _peaked = [c for c in _curves if max(c) <= c[EPOCHS - 1]]
        assert not _peaked, (
            f"Manuscript claims the shared length 'also stops the five output "
            f"stages other than the contrastive matcher before their seen-type "
            f"validation accuracy peaks' (sec:limitations) "
            f"but {_a} "
            f"peaks at or before "
            f"epoch {EPOCHS} in {len(_peaked)} of {len(_curves)} seeds")
    assert "val_curve" not in seed_runs("recognizer_metrics_ccrclip18.json")[0], (
        "Manuscript says 'the matcher's peak is unknown, because no run "
        "records its validation accuracy' "
        "(sec:limitations), but recognizer_metrics_ccrclip18.json now "
        "carries val_curve -- widen the loop above and state the limit for all six")


# sec:discussion, same limitation: "The peaks fall at epochs \stopEpochMin to \stopEpochMax on the primary corpus and at
# epochs \repStopEpochMin to \repStopEpochMax on the second", and "On the second
# corpus, the peaks of the grapheme-decomposition classifier and of the
# slot-attention decoder each range over \repStopEpochSpread epochs across
# seeds". The peak epoch is the most generous such criterion (a patience rule
# fires no later), and it selects, re-weights and filters nothing. Both
# corpora, same five recognizers as the loop above.
_STOP_ARMS = probe_arms(panel_without("ccrclip"))


def stop_epochs(root):
    """Peak-val epoch per seed for each recorded arm, 1-indexed."""
    out = {}
    for a in _STOP_ARMS:
        curves = [json.load(open(os.path.join(
            root, "seeds", str(s), f"recognizer_metrics_{a}.json")))["val_curve"]
            for s in SEEDS]
        out[a] = [c.index(max(c)) + 1 for c in curves]
    return out


_stop = stop_epochs(RESULT_DIR)
_stop5 = stop_epochs(REP504)


def test_discussion_stop_epoch_min():
    _flat, _flat5 = ([e for v in s.values() for e in v] for s in (_stop, _stop5))
    assert (min(_flat), max(_flat)) == (15, 18), (
        f"Manuscript claims the validation peaks fall at "
        f"'epochs \\stopEpochMin=15 to \\stopEpochMax=18 on the primary corpus' "
        f"(sec:discussion) but the recorded peaks span {min(_flat)} to {max(_flat)}")
    assert (min(_flat5), max(_flat5)) == (7, 18), (
        f"Manuscript claims 'epochs \\repStopEpochMin=7 to \\repStopEpochMax=18 on "
        f"the second' corpus (sec:discussion) but the recorded peaks span "
        f"{min(_flat5)} to {max(_flat5)}")


# sec:holdout: "A publication is one volume or one letter, however, so
# \testPubsSharedTitle of the \testPubs test publications share their title,
# apart from a volume or letter number, with a training publication", and "All
# \repTestDocs test documents of the second corpus share their title with a
# training document in the same way". Derived here from the two
# split files with this file's own reading of the providers' names, so the
# generator's reading is not checked against itself.
def _title_primary(pub):
    m = re.match(r"^필사본_필사본_\d+[-_](.*)$", pub)
    assert m, f"unexpected primary publication name {pub!r}"
    return re.sub(r"[\d_\- ]+$", "", m.group(1))


def _title_second(doc):
    m = re.match(r"^필사본_\d+_[^_]+_(.*?)\d*_\d+$", doc)
    assert m, f"unexpected second-corpus document name {doc!r}"
    return m.group(1)


def test_holdout_test_publications_share_titles():
    split = json.load(open(os.path.join(SPLIT_DIR, "pub_split.json")))["pub_split"]
    split5 = json.load(open(os.path.join(REP504_SPLITS, "pub_split.json")))["pub_split"]
    for _split, _title, _total, _shared in ((split, _title_primary, 107, 106),
                                            (split5, _title_second, 114, 114)):
        _train = {_title(p) for p, s in _split.items() if s == "train"}
        _test = [p for p, s in _split.items() if s == "test"]
        _n = sum(_title(p) in _train for p in _test)
        assert len(_test) == _total and _n == _shared, (
            f"Manuscript claims '\\testPubsSharedTitle of the \\testPubs test "
            f"publications share their title' (106 of 107), and 'all "
            f"\\repTestDocs test documents of the second corpus share a title "
            f"with a training document' (114) "
            f"(sec:holdout) but the split holds {_n} of {len(_test)}")
    assert len(split) == 494, (
        f"Manuscript prints '\\msPubs manuscript publications' = 494 "
        f"(sec:corpus) but the split holds {len(split)}")


# sec:corpus: "Nonetheless, \corpusSharedPubs of the \msPubs manuscript
# publications repeats the text of a personal letter in the second corpus, a
# letter whose two copies both fall in training splits." src/analysis/corpus_overlap.py writes
# the repeating pairs; the split each side falls in is read from the split
# files here rather than from that file's own record of it.
def test_corpus_shared_letter():
    overlap = json.load(open(os.path.join(RESULT_DIR, "corpus_overlap.json")))
    split = json.load(open(os.path.join(SPLIT_DIR, "pub_split.json")))["pub_split"]
    split5 = json.load(open(os.path.join(REP504_SPLITS, "pub_split.json")))["pub_split"]
    reps = overlap["repeats"]
    assert len(reps) == 1 and all(
        split[r["primary"]] == "train" and split5[r["second"]] == "train"
        and "편지" in r["primary"] for r in reps), (
        f"Manuscript claims '\\corpusSharedPubs of the primary corpus's \\msPubs "
        f"manuscript publications repeats the text of a personal letter in the "
        f"second corpus. Both copies fall in training splits' = 1 "
        f"(sec:corpus) but corpus_overlap.json lists "
        f"{reps}")
    assert overlap["max_shared_below_threshold"] * 2 < overlap["min_shared"], (
        f"config.py places the overlap threshold inside a gap, but the largest "
        f"pair below it shares {overlap['max_shared_below_threshold']} runs "
        f"against a threshold of {overlap['min_shared']}")

# ---------------------------------------------------------------------------
# Results. Every exact-match number is a mean over config.SEEDS from the
# aggregate that src/analysis/aggregate_seeds.py writes. Every comparison the
# manuscript prints is the mean of the per-seed differences with a 95% interval
# whose variance adds the variance across evaluation block types and the
# delete-one-title jackknife variance across the titles of the test crops to the
# variance across seeds (app:intervals). The suite forms that interval here
# from the per_type_<model>.parquet counts with its own code, so the
# generator's computation is not checked against itself.
# ---------------------------------------------------------------------------
AGG = json.load(open(os.path.join(RESULT_DIR, "seeds", "aggregate.json")))
AGG5 = json.load(open(os.path.join(REP504, "seeds", "aggregate.json")))
AGGS = {"primary": AGG, "second": AGG5}
def _per_type(root):
    frames = []
    for s in SEEDS:
        for path in sorted(glob.glob(os.path.join(root, "seeds", str(s),
                                                  "per_type_*.parquet"))):
            d = pd.read_parquet(path)
            d["model"] = os.path.basename(path)[len("per_type_"):-len(".parquet")]
            d["seed"] = s
            frames.append(d)
    assert frames, f"no per-type counts under {root}"
    return pd.concat(frames, ignore_index=True)


PT = {"primary": _per_type(RESULT_DIR), "second": _per_type(REP504)}
# The five-fold split by title (common.config, JAMO_SPLIT=titlefold): the
# three recognizers of the ablation, trained on four folds and scored on the
# fifth. Each title is tested in one fold only, so the five folds' counts
# concatenate into one evaluation set per seed. sec:holdout: the split scores
# the publication split's unseen combinations except those that one fold's
# training publications leave ineligible.
def _title_folds(data_dir):
    folds = [os.path.join(data_dir, TITLE_FOLD_SUBDIR, f"fold{k}")
             for k in range(TITLE_FOLDS)]
    ineligible = set().union(*(json.load(open(os.path.join(
        f, "splits", "titlefold.json")))["ineligible_unseen_types"] for f in folds))
    d = pd.concat([_per_type(os.path.join(f, "results")) for f in folds],
                  ignore_index=True)
    assert not d.duplicated(["set", "model", "seed", "nfd", "title"]).any(), (
        f"{data_dir}: a (block type, title) cell is scored in two folds")
    return d[~d["nfd"].isin(ineligible)], ineligible


PT["primary_title"], _INELIGIBLE_PRIMARY = _title_folds(os.path.dirname(RESULT_DIR))
PT["second_title"], _INELIGIBLE_SECOND = _title_folds(os.path.dirname(REP504))


def test_title_split_folds_and_unscored_combinations():
    assert TITLE_FOLDS == 5, (
        f"Manuscript claims the split by title deals whole titles 'into five "
        f"folds' (sec:holdout) but config.TITLE_FOLDS is {TITLE_FOLDS}")
    assert not _INELIGIBLE_PRIMARY and len(_INELIGIBLE_SECOND) == 2, (
        f"Manuscript claims the split by title scores the unseen combinations "
        f"'except two on the second corpus' (tab:budget) but the folds leave "
        f"{sorted(_INELIGIBLE_PRIMARY)} and {sorted(_INELIGIBLE_SECOND)} ineligible")
BAND_OF = {"primary": {h["nfd"]: h["band"] for h in json.load(open(
               os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]},
           "second": {h["nfd"]: h["band"] for h in json.load(open(
               os.path.join(REP504_SPLITS, "holdout_types.json")))["held"]}}
_SET = {"held": "holdout_unseen_pubs", "seen": "test_seen"}
CORPORA = ("primary", "second")
COMPOSITIONAL = panel_without("holistic")


def hmean(agg, m, w):
    return agg["models"]["holdout_unseen_pubs"][m][w]["mean"]


def smean(agg, m, w):
    return agg["models"]["test_seen"][m][w]["mean"]


def _cells(corpus, s, m, band=None):
    """Model m's counts on eval set s, one row per seed, block type and title."""
    d = PT[corpus]
    d = d[(d["set"] == _SET[s]) & (d["model"] == m)]
    if band is not None:
        d = d[d["nfd"].map(BAND_OF[corpus]) == band]
    assert len(d) and "title" in d.columns, (
        f"{corpus} {s} {m} {band}: no per-type counts by title")
    return d[["seed", "nfd", "title", "n", "correct"]]


def _acc(corpus, s, m, band=None):
    """(seeds x types) per-type accuracy and per-type crop counts."""
    d = (_cells(corpus, s, m, band).groupby(["seed", "nfd"], as_index=False)
         [["n", "correct"]].sum())
    acc = d.pivot(index="seed", columns="nfd", values="correct")
    n = d.groupby("nfd")["n"].first().reindex(acc.columns)
    assert sorted(acc.index) == sorted(SEEDS) and acc.notna().all().all(), (
        f"{corpus} {s} {m}: per-type counts do not cover every seed and type")
    return acc.sort_index().to_numpy(float) / n.to_numpy(float), n.to_numpy(float)


def _title_var(frame, estimate):
    """Delete-one-title jackknife variance of estimate(frame without the rows
    of one title), over the titles in frame."""
    titles = sorted(frame["title"].unique())
    if len(titles) < 2:
        return 0.0
    th = np.array([estimate(frame[frame["title"] != u]) for u in titles])
    return (len(th) - 1) / len(th) * float(((th - th.mean()) ** 2).sum())


def _frames_contrast(ca, cb, w):
    """acc(a) - acc(b) in points, (diff, se, lo, hi), from two count frames with
    the columns seed, nfd, title, n and correct over the same cells. The
    variance is the across-seed variance of the per-seed differences over the
    seed count, plus the across-type variance of the seed-averaged per-type
    differences, weighted as the measure weights the types, plus the
    delete-one-title jackknife variance of the mean difference; t keeps
    df = seeds - 1."""
    m = ca.merge(cb, on=["seed", "nfd", "title", "n"], suffixes=("_a", "_b"),
                 validate="one_to_one")
    assert len(m) == len(ca) == len(cb), "the two count frames differ in cells"

    def per_seed(frame):
        g = frame.groupby(["seed", "nfd"])[["n", "correct_a", "correct_b"]].sum()
        g["d"] = (g["correct_a"] - g["correct_b"]) / g["n"]
        if w == "crop":
            tot = g.groupby(level="seed")[["n", "correct_a", "correct_b"]].sum()
            return (tot["correct_a"] - tot["correct_b"]) / tot["n"], g
        return g["d"].groupby(level="seed").mean(), g

    ps, g = per_seed(m)
    S = len(ps)
    assert sorted(ps.index) == sorted(SEEDS), f"seeds {list(ps.index)}"
    diff = float(ps.mean())
    dbar = g["d"].groupby(level="nfd").mean()
    n_t = g["n"].groupby(level="nfd").first()
    w_c = n_t / n_t.sum() if w == "crop" else pd.Series(1 / len(n_t), n_t.index)
    v = (float(ps.var(ddof=1)) / S
         + len(n_t) / (len(n_t) - 1) * float((w_c ** 2 * (dbar - diff) ** 2).sum())
         + _title_var(m, lambda f: float(per_seed(f)[0].mean())))
    se = math.sqrt(v)
    t = t_crit(S)
    return 100 * diff, 100 * se, 100 * (diff - t * se), 100 * (diff + t * se)


def contrast(corpus, s, a, b, w, band=None):
    """acc(a) - acc(b) in points: (diff, se, lo, hi), with the interval of
    _frames_contrast."""
    return _frames_contrast(_cells(corpus, s, a, band), _cells(corpus, s, b, band), w)


def transfer_cells(stem, s, corpus="primary"):
    """A primary-corpus run's counts on eval set s of the corpus under every
    seed, one row per seed, block type and title
    (src/analysis/score_transfer.py). On the primary corpus the counts are
    checked against the run's recorded exact accuracy; on the second no run has
    one."""
    frames = []
    for seed in SEEDS:
        sd_dir = os.path.join(RESULT_DIR, "seeds", str(seed))
        root = sd_dir if corpus == "primary" else os.path.join(REP504, "seeds", str(seed))
        d = pd.read_parquet(os.path.join(root, f"transfer_{stem}_counts.parquet"))
        d = d[d["set"] == _SET[s]].assign(seed=seed)
        assert len(d), f"transfer_{stem} seed {seed}: no {_SET[s]} counts on the {corpus} corpus"
        if corpus == "primary":
            rec = json.load(open(os.path.join(sd_dir, f"transfer_{stem}_metrics.json")))
            assert math.isclose(d["correct"].sum() / d["n"].sum(),
                                rec[_SET[s]]["overall"]["exact"], abs_tol=1e-12), (
                f"transfer_{stem} seed {seed}: the counts do not reproduce the "
                f"recorded exact accuracy on {_SET[s]}")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)[["seed", "nfd", "title", "n", "correct"]]


def bounded_contrast(d, type_var):
    """Mean of the per-seed differences d in points, with the interval of
    _frames_contrast whose second and third terms are replaced by type_var. A
    difference between two evaluation sets pairs no block types, so an upper
    bound on each set's across-type variance, with the title term of a set
    that has titles, stands in for those terms. Returns (diff, lo, hi)."""
    d = np.asarray(d, dtype=float)
    se = math.sqrt(d.var(ddof=1) / len(d) + type_var)
    t = t_crit(len(d))
    return 100 * d.mean(), 100 * (d.mean() - t * se), 100 * (d.mean() + t * se)


def set_type_bound(acc, largest_share):
    """Upper bound on the across-type variance of one evaluation set's
    accuracy, for a difference between runs scored on two different sets. The
    weighted variance of per-type accuracies in [0, 1] about their mean A is at
    most A (1 - A), and C / (C - 1) is at most 2."""
    a = mean(acc)
    return 2 * largest_share * a * (1 - a)


def ratio_contrast(a, b):
    """The difference between two recognizers' shares of their wrong unseen
    predictions that name a training block type, in points, with the interval
    of _frames_contrast. A share is a ratio of sums over the unseen types, so a
    type's term in the across-type variance is its linearized contribution,
    the type's such predictions minus the share times its wrong predictions,
    over all wrong predictions. When both recognizers err equally often on
    every type, the contribution is the w_c (d_c - D) of _frames_contrast. The
    title term is the delete-one-title jackknife variance of the mean
    difference of the shares. Returns (diff, lo, hi)."""
    cells = pd.concat([
        pd.DataFrame(json.load(open(os.path.join(
            RESULT_DIR, "seeds", str(s), f"recognizer_error_analysis_{m}.json")))
            ["per_cell"], columns=["nfd", "title", "wrong", "snap"])
        .assign(model=m, seed=s)
        for m in (a, b) for s in SEEDS], ignore_index=True)
    by_type = cells.groupby(["model", "seed", "nfd"])[["wrong", "snap"]].sum()
    types = sorted(by_type.loc[a].index.get_level_values("nfd").unique())
    assert all(sorted(by_type.loc[(m, s)].index) == types
               for m in (a, b) for s in SEEDS), (
        "the error analyses do not cover the same unseen types")

    def linearized(m):
        x = np.stack([by_type.loc[(m, s)].reindex(types).to_numpy(dtype=float)
                      for s in SEEDS])
        wrong, snap = x[..., 0], x[..., 1]
        total = wrong.sum(1, keepdims=True)
        share = snap.sum(1, keepdims=True) / total
        return share[:, 0], (snap - share * wrong) / total

    def mean_diff(frame):
        tot = frame.groupby(["model", "seed"])[["wrong", "snap"]].sum()
        share = tot["snap"] / tot["wrong"]
        return float((share.loc[a] - share.loc[b]).mean())

    ra, ua = linearized(a)
    rb, ub = linearized(b)
    for m, r in ((a, ra), (b, rb)):
        assert np.allclose(r, DIAG["snap_when_wrong"][m]["per_seed"], atol=1e-12), (
            f"the per-type counts of {m} do not sum to its recorded rates")
    d = ra - rb
    z = (ua - ub).mean(0)
    se = math.sqrt(d.var(ddof=1) / len(d) + len(z) / (len(z) - 1) * (z ** 2).sum()
                   + _title_var(cells, mean_diff))
    t = t_crit(len(d))
    return 100 * d.mean(), 100 * (d.mean() - t * se), 100 * (d.mean() + t * se)


def holm_both(tests, alpha=0.05):
    """Holm's step-down test over a set of contrasts that one sentence
    quantifies over, each a (diff, se) in points with df = seeds - 1. Returns
    the members that do not survive, a wrong-signed difference included."""
    ps = {k: (1.0 if d <= 0 else _t_two_sided_p(d / se, len(SEEDS) - 1))
          for k, (d, se) in tests.items()}
    order = sorted(ps, key=ps.get)
    for rank, k in enumerate(order):
        if ps[k] > alpha / (len(order) - rank):
            return order[rank:]
    return []


def _close(got, printed, what, quote, slug):
    assert math.isclose(got, printed, abs_tol=0.05 + 1e-9), (
        f"Manuscript prints {what} = {printed} in '{quote}' ({slug}) but the "
        f"data give {got:.3f}")


# sec:mechanism and the abstract: "On Unseen_t, the slot-attention decoder
# reads the unseen combinations more accurately than the grapheme-decomposition
# classifier by \slotTripleGainType points on the primary corpus and by
# \repSlotTripleGainType on the second. On Unseen_f, however, no difference is
# detected on either corpus after \epochs epochs."
def test_mechanism_decoder_leads_classifier():
    both = {c: contrast(c, "held", "slotattn", "triple", "type")[:2] for c in CORPORA}
    assert not holm_both(both), (
        f"Manuscript claims the decoder 'reads the unseen combinations more "
        f"accurately than the grapheme-decomposition classifier' on Unseen_t on "
        f"both corpora (sec:mechanism), but "
        f"{holm_both(both)} do not survive Holm's correction over the two")
    for corpus, printed in (("primary", 7.2), ("second", REP_SLOT_TRIPLE_TYPE)):
        d, _, lo, hi = contrast(corpus, "held", "slotattn", "triple", "type")
        assert lo > 0, (
            f"Manuscript claims 'the slot-attention decoder reads the unseen "
            f"combinations more accurately than the grapheme-decomposition "
            f"classifier' (sec:mechanism) but on the {corpus} corpus the Unseen_t "
            f"interval is [{lo:+.2f}, {hi:+.2f}]")
        _close(d, printed, f"the decoder's Unseen_t lead on the {corpus} corpus",
               "more accurately than the grapheme-decomposition classifier",
               "sec:mechanism")
        _, _, lo, hi = contrast(corpus, "held", "slotattn", "triple", "crop")
        assert lo < 0 < hi, (
            f"Manuscript claims 'On Unseen_f, however, no difference is detected on either "
            f"corpus' (sec:mechanism) but on the {corpus} corpus the "
            f"interval is [{lo:+.2f}, {hi:+.2f}]")


REP_SLOT_TRIPLE_TYPE = 3.1   # \repSlotTripleGainType, sec:mechanism


# sec:mechanism: "On the primary corpus, the fixed-attention variant reaches
# \frozenHeldType% Unseen_t and \frozenHeld% Unseen_f, \reaimGainType and
# \reaimGainCrop points below the decoder, whereas on seen block types its
# difference from the decoder, \reaimSeen points, is not detected."
def test_mechanism_fixing_maps_costs_held_out():
    _close(100 * hmean(AGG, "slotattn_frozen", "type"), 50.1, "\\frozenHeldType",
           "the fixed-attention variant reaches", "sec:mechanism")
    _close(100 * hmean(AGG, "slotattn_frozen", "crop"), 37.3, "\\frozenHeld",
           "the fixed-attention variant reaches", "sec:mechanism")
    for w, printed in (("type", 9.0), ("crop", 10.2)):
        d, _, lo, hi = contrast("primary", "held", "slotattn", "slotattn_frozen", w)
        assert lo > 0, (
            f"Manuscript claims 'Fixing the attention maps lowers the decoder's "
            f"Unseen_t' with the variant 'points below the decoder' "
            f"(sec:mechanism) but the {w} interval is [{lo:+.2f}, {hi:+.2f}]")
        _close(d, printed, f"the variant's {w} cost", "points below the decoder",
               "sec:mechanism")
    ds, _, slo, shi = contrast("primary", "seen", "slotattn", "slotattn_frozen", "crop")
    assert math.isclose(ds, 0.15, abs_tol=0.005) and slo < 0 < shi, (
        f"Manuscript claims 'on seen block types its difference from the "
        f"decoder, \\reaimSeen points, is not detected' (sec:mechanism) but the "
        f"difference is {ds:.3f} [{slo:+.2f}, {shi:+.2f}]")


# sec:mechanism: "The 95% interval of the variant's difference from the
# grapheme-decomposition classifier on Unseen_t runs from \fixedTripleLoType
# points below to \fixedTripleHiType points above on the primary corpus and from
# \repFixedTripleLoType to \repFixedTripleHiType points on the second, so
# attention maps that stay fixed do not reproduce the decoder's lead on either
# corpus." The first
# contribution: "leaves it no detected lead over the grapheme-decomposition
# classifier".
def test_mechanism_fixed_maps_against_classifier():
    d, _, lo, hi = contrast("primary", "held", "slotattn_frozen", "triple", "type")
    assert lo < 0 < hi, (
        f"Manuscript claims fixing the maps 'leaves it no detected lead over the "
        f"grapheme-decomposition classifier' (sec:intro) and that the interval "
        f"'runs from' below 0 to above 0 (sec:mechanism) but the interval is "
        f"[{lo:+.2f}, {hi:+.2f}]")
    _close(-lo, 5.9, "\\fixedTripleLoType", "runs from", "sec:mechanism")
    _close(hi, 2.4, "\\fixedTripleHiType", "runs from", "sec:mechanism")
    lead_lo = contrast("primary", "held", "slotattn", "triple", "type")[2]
    assert hi < lead_lo, (
        f"Manuscript claims 'attention maps that stay fixed do not reproduce "
        f"the decoder's lead' (sec:mechanism) but the variant's bound above the "
        f"classifier, {hi:+.2f}, reaches the decoder's lead, whose interval "
        f"starts at {lead_lo:+.2f}")


# sec:mechanism: "The medial of \araeTypes unseen combinations on the primary
# corpus and of \repAraeTypes on the second is arae-a or arae-a-i. On both corpora
# after \epochs epochs, the decoder's Unseen_t lead over the variant is detected
# on these combinations and on the others, whereas its lead over the classifier
# is detected only on the others, by \otherLeadType points on the primary corpus
# and \repOtherLeadType on the second (tab:budget)."
def _arae_medial(nfd):
    return unicodedata.name(nfd[1]) in ("HANGUL JUNGSEONG ARAEA",
                                        "HANGUL JUNGSEONG ARAEA-I")


for _c in CORPORA:
    _m = PT[_c]["nfd"].map(_arae_medial)
    PT[_c + "_arae"], PT[_c + "_noarae"] = PT[_c][_m], PT[_c][~_m]


def test_mechanism_by_medial():
    for corpus, types, printed in (("primary", 108, 15.1), ("second", 98, 6.0)):
        n = sum(map(_arae_medial, BAND_OF[corpus]))
        assert n == types, (
            f"Manuscript claims 'The medial of {types} unseen combinations' is "
            f"arae-a or arae-a-i (sec:mechanism) but the {corpus} corpus's list "
            f"holds {n}")
        for part in ("_arae", "_noarae"):
            _, _, lo, hi = contrast(corpus + part, "held", "slotattn",
                                    "slotattn_frozen", "type")
            assert lo > 0, (
                f"Manuscript claims 'the decoder's Unseen_t lead over the variant "
                f"is detected on these combinations and on the others' "
                f"(sec:mechanism) but on {corpus}{part} the interval is "
                f"[{lo:+.2f}, {hi:+.2f}]")
        d, _, lo, _ = contrast(corpus + "_noarae", "held", "slotattn", "triple", "type")
        _, _, lo_a, hi_a = contrast(corpus + "_arae", "held", "slotattn", "triple", "type")
        assert lo > 0 and lo_a < 0 < hi_a, (
            f"Manuscript claims 'its lead over the classifier is detected only on "
            f"the others' (sec:mechanism) but on the {corpus} corpus the interval "
            f"starts at {lo:+.2f} on the others and is [{lo_a:+.2f}, {hi_a:+.2f}] "
            f"with arae-a or arae-a-i")
        _close(d, printed, f"the lead on the {corpus} corpus's other combinations",
               "detected only on the others", "sec:mechanism")


# sec:mechanism: "Retrained for \budgetEpochs epochs, and trained on the split by
# title, the decoder keeps its leads over the classifier and the variant on
# Unseen_t on both corpora, and the variant never leads the classifier. On
# Unseen_f, the longer training adds a lead over the classifier on the second
# corpus, whereas on the split by title only the decoder's lead over the variant
# on the primary corpus is detected." tab:budget (b) prints the intervals. The
# first sentence ranges over eight leads, so Holm's correction runs over the
# eight. The second names the only detected difference among the six
# comparisons on the split by title, so every other interval there crosses 0.
CHECK_CELLS = {("primary", "18"): ("primary", "18"), ("second", "18"): ("second", "18"),
               ("primary", "title"): ("primary_title", ""),
               ("second", "title"): ("second_title", "")}
def test_mechanism_checks():
    leads, fixed = {}, {}
    for key, (corpus, sfx) in CHECK_CELLS.items():
        for b in ("triple", "slotattn_frozen"):
            leads[key + (b,)] = contrast(corpus, "held", "slotattn" + sfx,
                                         b + sfx, "type")[:2]
        _, _, lo, hi = contrast(corpus, "held", "slotattn_frozen" + sfx,
                                "triple" + sfx, "type")
        fixed[key] = (lo, hi)
    assert not holm_both(leads), (
        f"Manuscript claims 'the decoder keeps its leads over the classifier and "
        f"the variant on Unseen_t on both corpora' (sec:mechanism) but the leads "
        f"{holm_both(leads)} do not survive Holm's correction over the eight")
    assert all(lo <= 0 for lo, hi in fixed.values()), (
        f"Manuscript claims 'the variant never leads the classifier' "
        f"(sec:mechanism) but the intervals are {fixed}")
    _, _, lo, hi = contrast("second", "held", "slotattn18", "triple18", "crop")
    assert lo > 0, (
        f"Manuscript claims 'On Unseen_f, the longer training adds a lead over "
        f"the classifier on the second corpus' (sec:mechanism) but the interval "
        f"is [{lo:+.2f}, {hi:+.2f}]")
    found = {(c, a, b): contrast(c, "held", a, b, "crop")[2:]
             for c in ("primary_title", "second_title")
             for a, b in (("slotattn", "triple"), ("slotattn", "slotattn_frozen"),
                          ("slotattn_frozen", "triple"))}
    found = {k: v for k, v in found.items() if not v[0] < 0 < v[1]}
    lead = found.get(("primary_title", "slotattn", "slotattn_frozen"))
    assert set(found) == {("primary_title", "slotattn", "slotattn_frozen")} and lead[0] > 0, (
        f"Manuscript claims 'on the split by title only the decoder's lead over "
        f"the variant on the primary corpus is detected' on Unseen_f "
        f"(sec:mechanism) but the intervals that exclude 0 are {found}")


def _group(nfd):
    """The group of an unseen block type (app:intervals): its obsolete medial
    or, if its medial is modern, its obsolete initial."""
    def obsolete(kind, filler, modern):
        return [c for c in nfd if unicodedata.name(c).startswith(f"HANGUL {kind} ")
                and ord(c) != filler and not modern[0] <= ord(c) <= modern[1]]
    out = (obsolete("JUNGSEONG", FILLER_JUNG, MODERN_JUNG)
           or obsolete("CHOSEONG", FILLER_CHO, MODERN_CHO))
    assert len(out) == 1, f"{nfd!r}: no single obsolete medial or initial"
    return out[0]


def group_contrast(corpus, a, b):
    """The Unseen_t difference of a and b in points with the interval of
    tab:budget (c): the variance of _frames_contrast plus the delete-one-group
    jackknife variance over the groups of _group. Returns (diff, lo, hi)."""
    ca, cb = _cells(corpus, "held", a), _cells(corpus, "held", b)
    diff, se, _, _ = _frames_contrast(ca, cb, "type")
    m = ca.merge(cb, on=["seed", "nfd", "title", "n"], suffixes=("_a", "_b"),
                 validate="one_to_one")
    m = m.assign(title=m["nfd"].map(_group))

    def type_mean(frame):
        g = frame.groupby(["seed", "nfd"])[["n", "correct_a", "correct_b"]].sum()
        d = (g["correct_a"] - g["correct_b"]) / g["n"]
        return float(d.groupby(level="seed").mean().mean())

    half = 100 * t_crit(len(SEEDS)) * math.sqrt((se / 100) ** 2 + _title_var(m, type_mean))
    return diff, diff - half, diff + half


# sec:mechanism: "An interval that also allows for the choice of obsolete jamo
# (tab:budget) detects the decoder's lead over the variant on Unseen_t after
# \epochs and \budgetEpochs epochs and on the split by title on both corpora,
# whereas it detects the lead over the classifier only after the longer
# training on the second corpus."
def test_mechanism_group_interval():
    cells = {**{(c, "6"): (c, "") for c in CORPORA}, **CHECK_CELLS}
    variant = {k: group_contrast(c, "slotattn" + sfx, "slotattn_frozen" + sfx)[1:]
               for k, (c, sfx) in cells.items()}
    assert all(lo > 0 for lo, _ in variant.values()), (
        f"Manuscript claims the interval that also allows for the choice of "
        f"obsolete jamo 'detects the decoder's lead over the variant' in every "
        f"condition on both corpora (sec:mechanism) but the intervals are {variant}")
    classifier = {k: group_contrast(c, "slotattn" + sfx, "triple" + sfx)[1:]
                  for k, (c, sfx) in cells.items()}
    detected = {k for k, (lo, _) in classifier.items() if lo > 0}
    assert detected == {("second", "18")}, (
        f"Manuscript claims that interval 'detects the lead over the classifier "
        f"only after the longer training on the second corpus' (sec:mechanism) "
        f"but it detects that lead in {sorted(detected)}: {classifier}")


# sec:mechanism: "The initial and final queries attend to regions that barely
# overlap, and the centroids of the three maps follow the
# initial--medial--final order down the block."
ATTN = json.load(open(os.path.join(RESULT_DIR, "seeds", "slot_attention.json")))
SEEN_A = ATTN["sets"]["test_seen"]
HELD_A = ATTN["sets"]["holdout_unseen_pubs"]


def test_mechanism_queries_separate_and_order():
    assert SEEN_A["tv_LT"]["mean"] > 0.99 and HELD_A["tv_LT"]["mean"] > 0.98, (
        f"Manuscript claims 'The initial and final queries attend to regions "
        f"that barely overlap' (sec:mechanism) but the TV distances are "
        f"{SEEN_A['tv_LT']['mean']:.3f} and {HELD_A['tv_LT']['mean']:.3f}")
    rows = [SEEN_A[f"centroid_{s}_row"]["mean"] for s in "LVT"]
    assert rows == sorted(rows), (
        f"Manuscript claims 'the centroids of the three maps follow the "
        f"initial--medial--final order down the block' (sec:mechanism) but the "
        f"centroid rows are {rows}")
    for key, printed in (("tv_LT", 0.997),):
        assert math.isclose(SEEN_A[key]["mean"], printed, abs_tol=5e-4)


# sec:mechanism: "The part of the attention logit that does not depend on the
# image produces three weak maps without that order"; app:supporting: "whose
# centroid rows fall in the initial--medial--final order in \attnPosOrdered of
# \nSeeds seeds".
def test_mechanism_image_independent_term_unordered():
    pos = ATTN["position_only"]
    assert pos["n_seeds_ordered"] == 0, (
        f"Manuscript claims the image-independent term produces 'three weak "
        f"maps without that order' (sec:mechanism) but its centroid rows fall "
        f"in order in {pos['n_seeds_ordered']} of {len(SEEDS)} seeds")
    peak_pos = max(max(map(max, m)) for m in pos["maps"].values())
    peak_full = max(max(map(max, m)) for m in SEEN_A["maps"].values())
    assert peak_pos < peak_full / 4, (
        f"Manuscript calls the image-independent maps 'three weak maps' "
        f"(sec:mechanism) but their peak weight {peak_pos:.3f} is not a small "
        f"fraction of the full attention's {peak_full:.3f}")


# sec:mechanism: "The label of the medial explains \attnEtaInitByMedPct% of the
# variance of the initial query's centroid column, against
# \attnEtaInitByInitPct% for the label of the initial itself, whereas on unseen
# combinations the two labels explain \attnEtaInitByMedHeldPct% and
# \attnEtaInitByInitHeldPct%. On seen-type crops, a right-set medial moves the
# initial query's centroid \attnShiftInitSeenAbs cells to the left ..., and a final consonant moves the medial query's centroid
# \attnShiftMedSeenAbs cells up. Both movements keep their direction on unseen
# combinations, the first on the \attnRightBottomHeldPct% whose medial is a
# modern right-set or bottom-set vowel." The first contrast exists only on those
# crops (src/analysis/probe_slots.py).
def test_mechanism_maps_move_with_layout():
    h = PT["primary"]
    h = h[(h["set"] == _SET["held"]) & (h["model"] == "slotattn")
          & (h["seed"] == SEEDS[0])]
    rb = h["nfd"].map(lambda t: ord(t[1]) in V_RIGHT + V_BOTTOM)
    _close(100 * h["n"][rb].sum() / h["n"].sum(), 7.9, "\\attnRightBottomHeldPct",
           "the first on the", "sec:mechanism")
    _close(100 * SEEN_A["eta2_L_col_by_V"]["mean"], 79.9, "\\attnEtaInitByMedPct",
           "The label of the medial explains", "sec:mechanism")
    _close(100 * SEEN_A["eta2_L_col_by_L"]["mean"], 1.7, "\\attnEtaInitByInitPct",
           "for the label of the initial itself", "sec:mechanism")
    _close(100 * HELD_A["eta2_L_col_by_V"]["mean"], 43.7, "\\attnEtaInitByMedHeldPct",
           "on unseen combinations the two labels explain", "sec:mechanism")
    _close(100 * HELD_A["eta2_L_col_by_L"]["mean"], 45.5, "\\attnEtaInitByInitHeldPct",
           "on unseen combinations the two labels explain", "sec:mechanism")
    for key, printed in (("d1_initial_col", 1.50), ("d2_medial_row", 0.81)):
        got = SEEN_A[key]["mean"]
        assert got < 0 and math.isclose(-got, printed, abs_tol=0.005), (
            f"Manuscript claims 'A right-set medial moves the initial query's "
            f"centroid' to the left and 'a final consonant moves the medial "
            f"query's centroid' up (sec:mechanism), {printed} cells, but "
            f"{key} = {got:.3f}")
        assert HELD_A[key]["mean"] < 0 and all(
            v < 0 for v in HELD_A[key]["per_seed"]), (
            f"Manuscript claims 'Both movements keep their direction on unseen "
            f"combinations' (sec:mechanism) but {key} on unseen-type crops is "
            f"{HELD_A[key]['per_seed']}")


# sec:mechanism: "a blank crop gives that order in only \attnBlankOrdered of
# \nSeeds seeds, so the order needs the ink of a block"; "Moving each crop's
# ink one grid cell to the right or down moves the three centroids
# \attnMoveMin to \attnMoveMax cells the same way. Flipping the crops top to
# bottom puts the final above the medial, yet the centroid rows keep the
# initial--medial--final order in \attnFlipOrdered of \nSeeds seeds.
# Mirroring the crops shrinks the initial query's shift to
# \attnShiftInitMirror cells instead of reversing it, and flipping shrinks the
# medial query's to \attnShiftMedFlip cells" (src/analysis/intervene_slots.py).
INT = json.load(open(os.path.join(RESULT_DIR, "seeds", "slot_interventions.json")))


def test_mechanism_interventions():
    moves = {k: v for k, v in INT.items() if k.startswith("move_")}
    assert len(moves) == 6 and all(min(v["per_seed"]) > 0 for v in moves.values()), (
        f"Manuscript claims 'Moving each crop's ink one grid cell to the right or "
        f"down moves the three centroids' the same way (sec:mechanism) but the "
        f"moves are {moves}")
    for got, printed in ((min(v["mean"] for v in moves.values()), 0.47),
                         (max(v["mean"] for v in moves.values()), 0.91)):
        assert math.isclose(got, printed, abs_tol=0.005), (
            f"Manuscript prints the moves as \\attnMoveMin to \\attnMoveMax "
            f"cells (sec:mechanism) but the data give {got:.3f}")
    for alt, printed in (("flipped", 5), ("blank", 1)):
        assert INT["n_seeds_ordered"][alt] == printed, (
            f"Manuscript claims the {alt} crops keep the initial--medial--final "
            f"order in {printed} of {len(SEEDS)} seeds (sec:mechanism) but they "
            f"keep it in {INT['n_seeds_ordered'][alt]}")
    for key, alt, printed in (("d1_initial_col", "mirrored", -0.10),
                              ("d2_medial_row", "flipped", -0.33)):
        got = INT[f"{key}_{alt}"]
        assert (math.isclose(got["mean"], printed, abs_tol=0.005)
                and all(SEEN_A[key]["mean"] < v < 0 for v in got["per_seed"])), (
            f"Manuscript claims 'Mirroring the crops shrinks the initial query's "
            f"shift' and that flipping 'shrinks the medial query's', each "
            f"'instead of reversing it' (sec:mechanism), to {printed} cells, but "
            f"{key} on the {alt} crops is {got['per_seed']}")


# fig:attention and tab:attention: the fixed-attention variant's maps are the
# same for every crop, its attention keys being the positional embeddings alone.
def test_mechanism_fixed_maps_are_fixed():
    froz = ATTN["frozen_test_seen"]
    tv = max(froz[f"percrop_tv_{s}"]["mean"] for s in "LVT")
    assert tv < 1e-3, (
        f"Manuscript claims the fixed-attention variant takes 'its attention "
        f"keys from P alone, so that its attention weights are the same for "
        f"every crop' (sec:recognizers) but a crop's map differs from the set "
        f"mean by TV {tv:.4f}")


# sec:measures: "Every recognizer trains under one set of five seeds, which
# vary only the randomness of training." Every metrics and per-type count file
# of both corpora is a run under one of config.SEEDS, and every arm has a run
# under each of them, so no arm was given more seeds or fewer than another.
def test_measures_one_seed_set():
    for root in (RESULT_DIR, REP504):
        arms = {}
        for path in (glob.glob(os.path.join(root, "seeds", "*", "*metrics*.json"))
                     + glob.glob(os.path.join(root, "seeds", "*", "per_type_*.parquet"))):
            seed = int(os.path.basename(os.path.dirname(path)))
            arms.setdefault(os.path.basename(path), set()).add(seed)
        assert len(SEEDS) == 5 and arms, f"no metrics under {root}"
        uneven = {a: sorted(s) for a, s in arms.items() if s != set(SEEDS)}
        assert not uneven, (
            f"Manuscript claims 'Every recognizer trains under one set of five "
            f"seeds' (sec:measures) but under {root} these runs cover other "
            f"seeds: {uneven}")


# sec:ranking: "Every compositional output stage reads some unseen
# combinations, which the holistic classifier cannot"; "On seen block types,
# however, the holistic classifier reads \slotHolisticSeenAbs points more
# accurately than the slot-attention decoder."
def test_ranking_holistic_floor_and_seen_cost():
    for corpus in CORPORA:
        agg = AGGS[corpus]
        assert hmean(agg, "holistic", "crop") == 0 == hmean(agg, "holistic", "type"), (
            f"Manuscript claims the holistic classifier 'scores zero on unseen "
            f"combinations by construction' (sec:recognizers) but on the "
            f"{corpus} corpus it reads some")
        low = [m for m in COMPOSITIONAL
               if min(agg["models"]["holdout_unseen_pubs"][m]["crop"]["per_seed"]) <= 0]
        assert not low, (
            f"Manuscript claims 'Every compositional output stage reads some "
            f"unseen combinations' (sec:ranking) but on the {corpus} corpus "
            f"{low} read none under some seed")
    d, _, lo, hi = contrast("primary", "seen", "holistic", "slotattn", "crop")
    assert lo > 0, (
        f"Manuscript claims 'On seen block types, however, the holistic "
        f"classifier reads \\slotHolisticSeenAbs points more accurately' "
        f"(sec:ranking) but the "
        f"interval is [{lo:+.2f}, {hi:+.2f}]")
    _close(d, 0.7, "\\slotHolisticSeenAbs", "points more accurately than the "
           "slot-attention decoder", "sec:ranking")
    # sec:practice: "should prefer the slot-attention decoder to a holistic
    # classifier, at a cost of \slotHolisticSeenAbs points on seen block types",
    # the same detected difference


# sec:ranking, heading: "No output stage has a detectably higher Unseen_t than
# the decoder"; text: "The slot-attention decoder reaches \slotHeldType% Unseen_t
# on the primary corpus and \repSlotHeldType% on the second. On both corpora, it
# leads the
# grapheme-decomposition classifier and the featural-tying decoder on Unseen_t.
# It also leads the contrastive matcher on the primary corpus and the sequence
# decoder on the second, whereas its difference from the sequence decoder on the
# primary corpus and from the matcher on the second is not detected." Each of the two
# sentences ranges over four contrasts, so Holm's correction runs over each set.
def test_ranking_decoder_held_type():
    for corpus, agg, printed in (("primary", AGG, 59.1), ("second", AGG5, 40.2)):
        above = [m for m in panel_without("slotattn")
                 if contrast(corpus, "held", "slotattn", m, "type")[3] < 0]
        assert not above, (
            f"Manuscript claims 'No output stage has a detectably higher' Unseen_t "
            f"'than the decoder' (sec:ranking) but on the {corpus} "
            f"corpus {above} is detectably higher")
        _close(100 * hmean(agg, "slotattn", "type"), printed,
               f"the decoder's {corpus} Unseen_t",
               "The slot-attention decoder reaches", "sec:ranking")
    first = {(c, m): contrast(c, "held", "slotattn", m, "type")[:2]
             for c in CORPORA for m in ("triple", "featural")}
    assert not holm_both(first), (
        f"Manuscript claims 'On both corpora, it leads the "
        f"grapheme-decomposition classifier and the featural-tying decoder' "
        f"(sec:ranking) but {holm_both(first)} do not survive Holm's correction")
    second = {(c, m): contrast(c, "held", "slotattn", m, "type")[:2]
              for c in CORPORA for m in ("ids", "ccrclip")}
    failed = set(holm_both(second))
    assert failed == {("primary", "ids"), ("second", "ccrclip")}, (
        f"Manuscript claims 'It also leads the contrastive matcher on the "
        f"primary corpus and the sequence decoder on the second, whereas its "
        f"difference from the sequence decoder on the primary corpus and from "
        f"the matcher on the second is not detected' (sec:ranking) but Holm's "
        f"correction over "
        f"the four leaves {sorted(failed)} undetected")
    d, *_ = contrast("primary", "held", "slotattn", "featural", "type")
    _close(d, 15.9, "\\slotFeaturalGainType", "trails it by", "sec:ranking")


# sec:ranking: "On the primary corpus, the decoder's lead over the contrastive
# matcher on Unseen_t is not detected on Unseen_f, where the matcher reaches
# \matcherHeld% and the decoder \slotHeld%. On the second corpus,
# the matcher's Unseen_f is \repMatcherSlotGainCrop points above the decoder's, a
# difference that is not detected either." The Unseen_t lead is asserted in
# test_ranking_decoder_held_type.
def test_ranking_matcher_crop_weighted():
    _close(100 * hmean(AGG, "ccrclip", "crop"), 48.8, "\\matcherHeld",
           "the matcher reaches", "sec:ranking")
    _close(100 * hmean(AGG, "slotattn", "crop"), 47.5, "\\slotHeld",
           "the matcher reaches", "sec:ranking")
    _, _, lo, hi = contrast("primary", "held", "slotattn", "ccrclip", "crop")
    assert lo < 0 < hi, (
        f"Manuscript claims the decoder's lead over the contrastive matcher on "
        f"Unseen_t 'is not detected on Unseen_f' (sec:ranking) but the "
        f"interval is [{lo:+.2f}, {hi:+.2f}]")
    d, _, lo, hi = contrast("second", "held", "slotattn", "ccrclip", "crop")
    assert lo < 0 < hi, (
        f"Manuscript claims the matcher's second-corpus Unseen_f difference is "
        f"'a difference that is not detected either' (sec:ranking) but the "
        f"interval is [{lo:+.2f}, {hi:+.2f}]")
    _close(-d, 16.7, "\\repMatcherSlotGainCrop",
           "points above the decoder's", "sec:ranking")


# Abstract: "On each corpus, the decoder's type-averaged difference from one other
# stage is not detected." The Conclusion: "although the decoder's type-averaged
# difference from one stage on each corpus is not detected". The third
# contribution: "After six epochs, the decoder's type-averaged difference from
# one other output stage on each corpus is not detected." No stage's being
# detectably higher on Unseen_t is asserted in test_ranking_decoder_held_type.
def test_ranking_one_lead_undetected_per_corpus():
    for corpus in CORPORA:
        missed = [m for m in PANEL_KEYS if m != "slotattn"
                  and contrast(corpus, "held", "slotattn", m, "type")[2] <= 0]
        assert len(missed) == 1, (
            f"Manuscript claims 'the decoder's type-averaged difference from one "
            f"stage on each corpus is not detected' (sec:conclusion) but on the {corpus} "
            f"corpus the difference is not detected from {missed}")


# sec:ranking: "On the primary corpus, the matcher falls furthest short of the
# decoder in the rarest band, by \matcherBandRareGap points, whereas in the most
# frequent band it reaches \matcherBandFreq% against \slotBandFreq% for the
# decoder". tab:bands prints the levels and the per-band contrasts.
def test_ranking_matcher_bands():
    gaps = {b: contrast("primary", "held", "slotattn", "ccrclip", "crop", b)
            for b in ("20-99", "100-499", "500-inf")}
    assert gaps["20-99"][2] > 0 and max(gaps, key=lambda b: gaps[b][0]) == "20-99", (
        f"Manuscript claims 'the matcher falls furthest short of the decoder in "
        f"the rarest band' (sec:ranking) but the per-band gaps are {gaps}")
    _close(gaps["20-99"][0], 21.0, "\\matcherBandRareGap",
           "falls furthest short of the decoder in the rarest band", "sec:ranking")
    for m, printed in (("ccrclip", 48.8), ("slotattn", 46.7)):
        x, n = _acc("primary", "held", m, "500-inf")
        _close(100 * float((x @ (n / n.sum())).mean()), printed,
               f"the {m} most-frequent-band Unseen_f",
               "whereas in the most frequent band it reaches", "sec:ranking")


# sec:ranking: "The matcher also reads seen block types least accurately of
# the six, \slotMatcherSeen points below the decoder on the primary corpus and
# \repSlotMatcherSeen points below on the second."
def test_ranking_matcher_seen():
    for corpus, printed in (("primary", 3.9), ("second", 14.4)):
        agg = AGGS[corpus]
        lowest = min(PANEL_KEYS, key=lambda m: smean(agg, m, "crop"))
        assert lowest == "ccrclip", (
            f"Manuscript claims 'The matcher also reads seen block types least "
            f"accurately of the six' (sec:ranking) but on the {corpus} corpus "
            f"{lowest} is lowest")
        tests = {m: contrast(corpus, "seen", m, "ccrclip", "crop")[:2]
                 for m in panel_without("ccrclip")}
        assert not holm_both(tests), (
            f"Manuscript claims the matcher reads seen block types 'least "
            f"accurately of the six' (sec:ranking) but on the {corpus} corpus "
            f"{holm_both(tests)} are not ahead of it after Holm's correction")
        d, *_ = contrast(corpus, "seen", "slotattn", "ccrclip", "crop")
        _close(d, printed, "the decoder's seen lead over the matcher",
               "points below the decoder on the primary corpus", "sec:ranking")


# sec:ranking: "On the primary corpus, the sequence
# decoder's Unseen_t is \slotIdsGapType points below the slot-attention decoder's
# Unseen_t, a difference that is not detected, whereas the sequence decoder's Unseen_f
# is \slotIdsGap points lower. The Unseen_f difference lies in the most frequent
# band, where the sequence decoder falls \seqBandFreqGap points short, whereas on
# each rarer band no difference between the two decoders is detected"
def test_ranking_sequence_decoder():
    d, *_ = contrast("primary", "held", "slotattn", "ids", "type")
    _, _, _lo, _hi = contrast("primary", "held", "slotattn", "ids", "type")
    assert _lo < 0 < _hi, (
        f"Manuscript claims the sequence decoder's Unseen_t gap is 'a difference "
        f"that is not detected' (sec:ranking) but the interval is "
        f"[{_lo:+.2f}, {_hi:+.2f}]")
    _close(d, 3.0, "\\slotIdsGapType", "points below the slot-attention decoder's Unseen_t",
           "sec:ranking")
    d, _, lo, _ = contrast("primary", "held", "slotattn", "ids", "crop")
    assert lo > 0, f"sequence decoder's Unseen_f shortfall not established ({lo})"
    _close(d, 17.8, "\\slotIdsGap", "reaches an Unseen_f", "sec:ranking")
    d, _, lo, _ = contrast("primary", "held", "slotattn", "ids", "crop", "500-inf")
    assert lo > 0, (
        f"Manuscript claims 'The Unseen_f difference lies in the most frequent "
        f"band' (sec:ranking) but "
        f"the interval's lower end is {lo:+.2f}")
    _close(d, 18.7, "\\seqBandFreqGap", "on the most frequent band",
           "sec:ranking")
    for b in ("20-99", "100-499"):
        _, _, lo, hi = contrast("primary", "held", "slotattn", "ids", "crop", b)
        assert lo < 0 < hi, (
            f"Manuscript claims 'on each rarer band no difference between the two "
            f"decoders is detected' (sec:ranking) but on band {b} the interval is "
            f"[{lo:+.2f}, {hi:+.2f}]")


# sec:ranking: "Of the sequence decoder's wrong predictions on unseen-type crops,
# \snapIds% name a block type that training contains, against \snapSlot% for the
# slot-attention decoder."
def test_ranking_snap_to_training():
    for m, printed in (("ids", 97.5), ("slotattn", 90.4)):
        _close(100 * DIAG["snap_when_wrong"][m]["mean"], printed,
               f"the {m} snap-to-training rate",
               "name a block type that training contains", "sec:ranking")
    _, lo, hi = ratio_contrast("ids", "slotattn")
    assert lo > 0, (
        f"Manuscript sets the sequence decoder's share of wrong predictions that "
        f"'name a block type that training contains' above the slot-attention "
        f"decoder's (sec:ranking) but the interval of the difference is "
        f"[{lo:+.2f}, {hi:+.2f}]")


# sec:ranking: "Retrained for \budgetEpochs epochs, the decoder still leads the
# grapheme-decomposition classifier and the featural-tying decoder on
# Unseen_t on both corpora, by \matchedLeadMin to \matchedLeadMax points." The
# third contribution: "No other output stage is detectably more accurate on either
# corpus when every unseen type counts once, before or after three times longer
# training."
def test_ranking_longer_training():
    assert all(json.load(open(os.path.join(root, "seeds", str(s),
               f"recognizer_metrics_{m}.json")))["epochs"] == 18
               for root in (RESULT_DIR, REP504) for s in SEEDS
               for m in probe_arms(PANEL_KEYS)), (
        "Manuscript claims the output stages were 'Retrained for \\budgetEpochs "
        "epochs' (sec:ranking) but some longer run trained otherwise")
    tests = {(c, m): contrast(c, "held", "slotattn18", m + "18", "type")
             for c in CORPORA for m in ("triple", "featural")}
    assert not holm_both({k: v[:2] for k, v in tests.items()}), (
        f"Manuscript claims 'Retrained for \\budgetEpochs epochs, the decoder "
        f"still leads the grapheme-decomposition classifier and the "
        f"featural-tying decoder on Unseen_t on both corpora' (sec:ranking) but "
        f"Holm's "
        f"correction leaves "
        f"{holm_both({k: v[:2] for k, v in tests.items()})}")
    leads = [v[0] for v in tests.values()]
    _close(min(leads), 4.0, "\\matchedLeadMin", "by", "sec:ranking")
    _close(max(leads), 10.3, "\\matchedLeadMax", "by", "sec:ranking")
    for corpus in CORPORA:
        above = [m for m in probe_arms(panel_without("slotattn"))
                 if contrast(corpus, "held", "slotattn18", m, "type")[3] < 0]
        assert not above, (
            f"Manuscript claims 'No other output stage is detectably more "
            f"accurate on either corpus when every unseen type counts once, "
            f"before or after three times longer training' (sec:intro) but "
            f"after the longer training on the {corpus} corpus {above} is "
            f"detectably more accurate")


# sec:ranking: "On seen types of the second corpus, no output stage reads more
# than \repYesSeenMax% of the crops labeled with an initial yesieung, whereas each
# reads at least \repOtherSeenMin% of the other crops. On that corpus, the same differences
# between recognizers are detected without the \repYesTypes unseen combinations
# that have this initial (tab:budget)."
def _yesieung_initial(nfd):
    return unicodedata.name(nfd[0]) == "HANGUL CHOSEONG YESIEUNG"


for _c in ("second", "second_title"):
    PT[_c + "_other"] = PT[_c][~PT[_c]["nfd"].map(_yesieung_initial)]


def test_ranking_yesieung_initial():
    held = [t for t in BAND_OF["second"] if _yesieung_initial(t)]
    assert len(held) == 32, (
        f"Manuscript claims 'the 32 unseen combinations that have this initial' "
        f"(sec:ranking) but the second corpus's list holds {len(held)}")

    def level(m, s, yesieung):
        d = _cells("second", s, m)
        k = (d[d["nfd"].map(_yesieung_initial) == yesieung]
             .groupby("seed")[["n", "correct"]].sum())
        return 100 * float((k["correct"] / k["n"]).mean())

    _close(max(level(m, "seen", True) for m in PANEL_KEYS), 30.6, "\\repYesSeenMax",
           "no output stage reads more than", "sec:ranking")
    _close(min(level(m, "seen", False) for m in PANEL_KEYS), 79.1,
           "\\repOtherSeenMin", "whereas each reads at least", "sec:ranking")

    def sign(lo, hi):
        return (lo > 0) - (hi < 0)

    ablation = [(c, a + sfx, b + sfx) for c, sfx in (
                    ("second", ""), ("second", "18"), ("second_title", ""))
                for a, b in (("slotattn", "slotattn_frozen"),
                             ("slotattn_frozen", "triple"), ("slotattn", "triple"))]
    stages = [("second", "slotattn" + sfx, m + sfx) for sfx in ("", "18")
              for m in panel_without("slotattn", "triple")]
    changed = [(c, a, b, w) for c, a, b in ablation + stages for w in ("type", "crop")
               if sign(*contrast(c, "held", a, b, w)[2:])
               != sign(*contrast(c + "_other", "held", a, b, w)[2:])]
    changed += [(c, a, b, "group interval") for c, a, b in ablation
                if sign(*group_contrast(c, a, b)[1:])
                != sign(*group_contrast(c + "_other", a, b)[1:])]
    assert not changed, (
        f"Manuscript claims 'On that corpus, the same differences between "
        f"recognizers are detected without the 32 unseen combinations that have "
        f"this initial' (sec:ranking) but leaving them out changes {changed}")


# sec:transfer: "Trained on printed crops, the decoder reaches \printedSeen% on
# manuscript seen types and \printedHeld% on unseen combinations, against
# \slotSeen% and \slotHeld% after manuscript training, although the same printed
# training reads printed pages of test publications at \printedVal%."
def test_transfer_printed():
    for key, printed, quote in (
            (("test_seen", "overall", "exact"), 43.2, "the decoder reaches"),
            (("holdout_unseen_pubs", "overall", "exact"), 20.7, "on unseen combinations"),
            (("printed_val", "overall", "exact"), 97.6,
             "reads printed pages of test publications")):
        _close(100 * mean(per_seed(PR, *key)), printed, f"printed {key[0]}",
               quote, "sec:transfer")
    _close(100 * smean(AGG, "slotattn", "crop"), 95.8, "\\slotSeen",
           "after manuscript training", "sec:transfer")


# sec:transfer: "Trained on the all-composing synthetic set, the decoder fits a
# sample of its own renders at \synthMultiDomain% but reaches \synthMultiSeen%
# on manuscript seen types and \synthMultiHeld% on unseen combinations.
# Trained on the one-family set, the decoder reaches \synthSeen% on seen types and
# \synthHeld% on unseen combinations, and no difference from the all-composing
# set is detected on either"
def test_transfer_synthetic():
    for arm, key, printed in (("multi", ("synth_domain_sample", "exact"), 99.0),
                              ("multi", ("test_seen", "overall", "exact"), 9.2),
                              ("multi", ("holdout_unseen_pubs", "overall", "exact"), 0.5),
                              ("single", ("test_seen", "overall", "exact"), 2.3),
                              ("single", ("holdout_unseen_pubs", "overall", "exact"), 0.5)):
        _close(100 * sy_mean(arm, *key), printed, f"the {arm} synthetic {key[0]}",
               "Trained on the all-composing synthetic set", "sec:transfer")
    for s in ("seen", "held"):
        _, _, lo, hi = _frames_contrast(transfer_cells("synth_multi_train", s),
                                        transfer_cells("synth_train", s), "crop")
        assert lo < 0 < hi, (
            f"Manuscript claims of the two synthetic sets that 'no difference "
            f"from the all-composing set is detected on either' (sec:transfer) "
            f"but on the {s} set the interval is [{lo:+.2f}, {hi:+.2f}]")


# sec:transfer: "Trained on the all-composing synthetic set, the decoder fits a
# sample of its own renders at \synthMultiDomain% but reaches \synthMultiSeen% on
# seen types". The render sample
# and the seen-type test crops are two evaluation sets, so each adds its own
# across-type variance. No file records the sample's per-type counts, so its
# largest type share is bounded by one. The renders have no titles, so the title
# term is that of the run's seen-type accuracy.
def test_transfer_renders_against_manuscripts():
    dom = sy_vals("multi", "synth_domain_sample", "exact")
    seen = sy_vals("multi", "test_seen", "overall", "exact")
    _, n = _acc("primary", "seen", "slotattn")
    cells = transfer_cells("synth_multi_train", "seen")
    title_var = _title_var(cells, lambda f: float(
        (f.groupby("seed")["correct"].sum() / f.groupby("seed")["n"].sum()).mean()))
    _, lo, hi = bounded_contrast(
        [a - b for a, b in zip(dom, seen)],
        set_type_bound(dom, 1.0) + set_type_bound(seen, n.max() / n.sum())
        + title_var)
    assert lo > 0, (
        f"Manuscript claims the decoder 'fits a sample of its own renders at' a "
        f"higher rate 'but reaches' a lower one 'on seen types' (sec:transfer) "
        f"but the interval is [{lo:+.2f}, {hi:+.2f}]")


# The fourth contribution and sec:transfer order the three
# sources on manuscript seen types: manuscript, then printed, then synthetic,
# each far below the one before. Each step of the order is a paired comparison
# on the same seen-type test crops, whose interval also allows for the
# sampling of the block types.
def test_transfer_ordering():
    ms = AGG["models"]["test_seen"]["slotattn"]["crop"]["per_seed"]
    ms_seen = mean(ms)
    pr = per_seed(PR, "test_seen", "overall", "exact")
    sy = sy_vals("multi", "test_seen", "overall", "exact")
    assert ms_seen - max(pr) > 0.5 and min(pr) - max(sy) > 0.3, (
        f"Manuscript claims 'Printed pages and font renders fall far short of "
        f"manuscripts as training data' (sec:transfer) but the seen rates are "
        f"{ms_seen:.3f}, {pr}, {sy}")
    ms_c = _cells("primary", "seen", "slotattn")
    for upper, lower, step in ((ms_c, transfer_cells("printed", "seen"),
                                "manuscript over printed"),
                               (transfer_cells("printed", "seen"),
                                transfer_cells("synth_multi_train", "seen"),
                                "printed over synthetic"),
                               (ms_c, transfer_cells("synth_train", "seen"),
                                "manuscript over the one-family set")):
        _, _, lo, hi = _frames_contrast(upper, lower, "crop")
        assert lo > 0, (
            f"Manuscript claims 'Printed pages and font renders fall far short "
            f"of manuscripts as training data' (sec:transfer) but the interval of "
            f"{step} is [{lo:+.2f}, {hi:+.2f}]")


# sec:transfer: "On the seen-type test crops of the second corpus, printed
# training reaches \repPrintedSeen% and synthetic training at most
# \repSynthMultiSeen%, against \repCrossSlotSeen% after training on the primary
# corpus's manuscripts and \repSlotSeen% after training on the second
# corpus's." The fourth contribution: "On the second corpus, both sources stay
# below half of manuscript training's accuracy." The Conclusion: "Training on
# printed pages or on renders of outline fonts leaves the decoder at a fraction
# of manuscript training's accuracy on both corpora". Each source's shortfall
# from either manuscript-trained decoder is a paired comparison on the same
# crops, whose interval also allows for the sampling of the block types and the
# titles.
def test_transfer_second_corpus():
    def rate(f):
        g = f.groupby("seed")[["correct", "n"]].sum()
        return 100 * float((g["correct"] / g["n"]).mean())
    manuscript = {"the primary corpus's": transfer_cells("manuscript", "seen", "second"),
                  "the second corpus's": _cells("second", "seen", "slotattn")}
    sources = {stem: transfer_cells(stem, "seen", "second")
               for stem in ("printed", "synth_train", "synth_multi_train")}
    for frame, printed, what in (
            (sources["printed"], 39.2, "\\repPrintedSeen"),
            (sources["synth_multi_train"], 2.2, "\\repSynthMultiSeen"),
            (manuscript["the primary corpus's"], 84.9, "\\repCrossSlotSeen"),
            (manuscript["the second corpus's"], 93.1, "\\repSlotSeen")):
        _close(rate(frame), printed, what, "printed training reaches", "sec:transfer")
    assert rate(sources["synth_multi_train"]) >= rate(sources["synth_train"]), (
        f"Manuscript claims 'synthetic training at most \\repSynthMultiSeen%' "
        f"(sec:transfer) but the one-family set reaches more")
    for whose, upper in manuscript.items():
        for stem, lower in sources.items():
            _, _, lo, hi = _frames_contrast(upper, lower, "crop")
            assert lo > 0 and rate(lower) < rate(upper) / 2, (
                f"Manuscript claims 'On the second corpus, both sources stay below "
                f"half of manuscript training's accuracy' (sec:intro) but {stem} "
                f"reaches {rate(lower):.1f}% against {rate(upper):.1f}% after "
                f"training on {whose} manuscripts, difference [{lo:+.2f}, {hi:+.2f}]")


# ---------------------------------------------------------------------------
# Parameter-file integrity.
#
# The checks above quote manuscript sentences and re-derive the numbers inside
# them. That covers the claims the argument leans on, and it leaves a class no
# assertion above can reach: a macro that main.tex publishes, that no sentence
# above quotes, and whose value drifts when the data are regenerated. It is a
# large minority of what main.tex prints and it grows whenever a macro is added
# without a quoting assertion, so a count here would be stale by the next
# commit. Enumerating the members one by one would restate gen_params.py in a
# second file and rot the same way, so the two checks below close the class at
# its two sources instead.
#
#   generated region — regenerate it from the current data and require the
#     committed file and every table and figure body it wrote to match byte for
#     byte, the set enumerated from the run rather than listed here. A
#     regeneration that skips the parameter generator
#     becomes a test failure rather than a step someone has to remember.
#   manual region — hand-edited, so no generator can check it. Every macro
#     there that mirrors a locked constant is tied back to src/common/config.py. The
#     two external dataset facts are the provider's declarations and have no
#     in-repo source; they are listed as unpinnable rather than skipped.
PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper")


def _read(path):
    with open(path) as f:
        return f.read()


def test_parameter_file():
    _tmp = tempfile.mkdtemp(prefix="params_check_")
    try:
        _keep = (gen_params.PAPER, gen_params.TABLES, gen_params.FIGURES)
        gen_params.PAPER = _tmp
        gen_params.TABLES = os.path.join(_tmp, "tables")
        gen_params.FIGURES = os.path.join(_tmp, "figures")
        try:
            gen_params.main()
        finally:
            gen_params.PAPER, gen_params.TABLES, gen_params.FIGURES = _keep
        _regen = [("params_generated.tex", os.path.join(_tmp, "params_generated.tex"),
                   os.path.join(PAPER, "params_generated.tex"))]
        # Enumerate what the GENERATOR wrote, never a list of filenames kept here:
        # a check written around remembered names passes the moment a new table or
        # figure is added, which is the failure it exists to prevent.
        for _sub in ("tables", "figures"):
            _regen += [(f"{_sub}/{n}", os.path.join(_tmp, _sub, n),
                        os.path.join(PAPER, _sub, n))
                       for n in sorted(os.listdir(os.path.join(_tmp, _sub)))]
        for _name, _fresh, _committed in _regen:
            assert os.path.exists(_committed), (
                f"src/paper/gen_params.py writes paper/{_name} but the repo has no such "
                f"file, so main.tex is typesetting against nothing")
            assert _read(_fresh) == _read(_committed), (
                f"paper/{_name} is not what src/paper/gen_params.py produces from the "
                f"current data. Every number main.tex prints from "
                f"this file is stale. Re-run src/paper/gen_params.py, then re-read the "
                f"prose around any macro whose rounded value moved")
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)


# --- Populations ------------------------------------------------
# Every macro declares the set it is measured over. The declarations live in
# the two parameter files -- a DECLARE line per population at the head of
# params_generated.tex, then a POPULATION line opening each block and a POP
# line overriding it for one macro -- and the three checks below read them from
# there rather than from the generator's own table, so a file edited out of
# step with the generator fails instead of being trusted.
#
# A size collision between two populations should warn, a warning discharged
# by naming both artifacts. The declaration format names an artifact for every
# population, so the discharge holds for every pair by construction and there
# is no state left for a warning to report.
_PARAMS = {"generated": os.path.join(PAPER, "params_generated.tex"),
           "manual": os.path.join(PAPER, "params_manual.tex")}


def _declared_populations():
    """name -> (artifact, unit noun or None), from params_generated.tex."""
    out = {}
    for line in _read(_PARAMS["generated"]).splitlines():
        m = re.match(r"% DECLARE: (\S+) \| (.+?) \| (.+)$", line)
        if m:
            out[m.group(1)] = (m.group(2).strip(),
                               None if m.group(3).strip() == "--"
                               else m.group(3).strip())
    return out


def _macro_populations():
    """macro name -> (population, source file), from the block and POP lines."""
    out = {}
    for tag, path in _PARAMS.items():
        block = None
        override = None
        for line in _read(path).splitlines():
            m = re.match(r"% POPULATION: (\S+)\s*$", line)
            if m:
                block, override = m.group(1), None
                continue
            m = re.match(r"% POP: (\S+)\s*$", line)
            if m:
                override = m.group(1)
                continue
            m = re.match(r"\\newcommand\{\\(\w+)\}", line)
            if m:
                out[m.group(1)] = (override or block, tag)
                override = None
    return out


def _tex_sentences():
    """main.tex as sentences, comments stripped and line breaks flattened."""
    body = _strip_tex_comments(_read(os.path.join(PAPER, "main.tex")))
    return re.split(r"(?<=[.:;])\s+", re.sub(r"\s+", " ", body))


def _is_count(name):
    """True where the macro body is a whole number of members."""
    body = _macro_bodies().get(name, "")
    return bool(re.fullmatch(r"\d+", body.replace("\\xspace", "")
                             .replace("{,}", "").strip()))


def _macro_bodies():
    out = {}
    for path in _PARAMS.values():
        out.update(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}", _read(path),
                              re.M))
    return out


def test_every_macro_declares_a_population():
    declared = _declared_populations()
    assert declared, (
        "params_generated.tex carries no DECLARE lines, so the "
        "population check has no input and would pass having read nothing")
    undeclared = sorted(
        f"\\{name} ({tag})" for name, (pop, tag) in _macro_populations().items()
        if pop not in declared)
    assert not undeclared, (
        "these macros are measured over a population no DECLARE line names, so "
        "nothing says which set the number came from: "
        + ", ".join(undeclared))


def test_no_two_populations_name_one_set():
    by_artifact = {}
    for name, (artifact, _unit) in _declared_populations().items():
        by_artifact.setdefault(artifact, []).append(name)
    collisions = {a: n for a, n in by_artifact.items() if len(n) > 1}
    assert not collisions, (
        "two population names resolve to one set, so one of them is a stale "
        "name for the other and the macros under it are bound to the wrong "
        "thing: "
        + "; ".join(f"{a} <- {', '.join(n)}" for a, n in collisions.items()))


# A count prints its own population's unit noun, so a macro moved
# into a sentence that names a different set is a grep rather than a sentence a
# reader has to catch. The rule is about counts, so the check reads the macro
# body and skips anything that is not a whole number: a rate or a share is
# measured over a population but counts none of it.
#
# A sentence that deliberately prints a count without its population's noun is
# registered here with its reason, which is where the check reads it. The set
# is empty: every count in the manuscript currently names what it counts.
_NOUN_CROSSINGS = {}


def test_counts_print_their_populations_noun():
    declared = _declared_populations()
    body = _tex_sentences()
    missing = []
    for name, (pop, _tag) in _macro_populations().items():
        unit = declared.get(pop, (None, None))[1]
        if unit is None or name in _NOUN_CROSSINGS or not _is_count(name):
            continue
        sents = [t for t in body if re.search(r"\\" + name + r"(?![A-Za-z])", t)]
        # The noun matches on its head word, singular or plural, in either
        # case: a table row label carries it capitalised. Control sequences go
        # first, because a macro named after what it counts would otherwise
        # satisfy the check by its own name.
        noun = re.compile(unit.split()[-1].rstrip("s") + r"s?\b", re.I)
        prose = [re.sub(r"\\[A-Za-z]+", " ", t) for t in sents]
        if sents and not any(noun.search(t) for t in prose):
            missing.append(f"\\{name} (population {pop}, noun '{unit}')")
    assert not missing, (
        "these counts are printed with no noun of their own population beside "
        "them, so the sentence does not say what the number counts and a macro "
        "from another set would read the same: " + ", ".join(missing))


# Design constants: each macro that mirrors a locked constant, against config.py.
# The generator now reads these constants, so the binding is structural; the
# check stays because its failure message names the manuscript sentence, which
# a diff of the regenerated file does not.
_manual = dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}",
                          _read(_PARAMS["generated"]) + "\n"
                          + _read(_PARAMS["manual"]), re.M))


def _num(name):
    """The macro body as a number, stripping \\xspace and LaTeX digit grouping."""
    return float(_manual[name].replace("\\xspace", "").replace("{,}", ""))


def test_design_constants_match_config():
    for _macro, _const, _value in (
            ("cropSize", "CROP_SIZE", CROP_SIZE),
            ("holdoutPerBand", "HOLDOUT_PER_BAND", HOLDOUT_PER_BAND),
            ("holdoutTotal", "HOLDOUT_PER_BAND x 3 bands",
             HOLDOUT_PER_BAND * len(HOLDOUT_BANDS)),
            ("minComponentTypes", "MIN_COMPONENT_TYPES", MIN_COMPONENT_TYPES),
            ("minComponentTokens", "MIN_COMPONENT_TOKENS", MIN_COMPONENT_TOKENS),
            ("capTrainPerType", "CAP_TRAIN_PER_TYPE", CAP_TRAIN_PER_TYPE),
            ("capEvalPerType", "CAP_EVAL_PER_TYPE", CAP_EVAL_PER_TYPE),
            ("iouThresh", "IOU_THRESH", IOU_THRESH),
            ("pubTrainPct", "PUB_SPLIT_FRACTIONS['train']",
             100 * PUB_SPLIT_FRACTIONS["train"]),
            ("pubValPct", "PUB_SPLIT_FRACTIONS['val']",
             100 * PUB_SPLIT_FRACTIONS["val"]),
            ("pubTestPct", "PUB_SPLIT_FRACTIONS['test']",
             100 * PUB_SPLIT_FRACTIONS["test"])):
        assert _macro in _manual, (
            f"the parameter files no longer define \\{_macro}, which main.tex "
            f"prints for config.{_const}")
        assert math.isclose(_num(_macro), _value), (
            f"main.tex prints \\{_macro} = {_manual[_macro]} but src/common/config.py "
            f"runs on {_const} = {_value}. The paper is describing a configuration "
            f"the code does not use (one source of truth)")


# --- Every sentence a failure message quotes is still in the manuscript ----
# A failure message quotes the sentence it falsifies, and a quoted
# sentence is a string literal: no comparison holds it against the paper, so a
# reworded sentence leaves the quote naming a claim the manuscript no longer
# makes while every other check here stays green. This is the gate for a
# quoted claim that goes stale silently.
#
# The scan set is derived from this file's own source: every single-quoted span
# of five words or more inside a message, which is the form the messages use
# for a quotation. Spans carrying an interpolation or a macro-equals-value
# notation are not quotations and are skipped.
# The opening quote may not follow a letter, or a possessive apostrophe inside
# a comment would open a span of its own.
_QUOTE = re.compile(r"(?<![A-Za-z0-9])'([A-Za-z][^'\n]{24,300})'")


def _manuscript_prose():
    """main.tex with its inputs pulled in, macros expanded, down to words."""
    text = _expanded_manuscript()
    text = text.replace("{,}", "").replace(",", "")
    return " " + " ".join(re.sub(r"[^A-Za-z0-9]+", " ", text.lower()).split()) + " "


def _expanded_manuscript():
    body = _strip_tex_comments(_read(os.path.join(PAPER, "main.tex")))
    for name in re.findall(r"\\input\{([^}]+)\}", body):
        path = os.path.join(PAPER, name if name.endswith(".tex") else name + ".tex")
        if os.path.exists(path):
            body += "\n" + _strip_tex_comments(_read(path))
    # Longest name first: \detFscore is a prefix of \detFscoreSd, and a
    # shortest-first pass would leave the suffix behind as text.
    bodies = _macro_bodies()
    for name in sorted(bodies, key=len, reverse=True):
        body = body.replace("\\" + name, bodies[name].replace("\\xspace", ""))
    return re.sub(r"\\[A-Za-z]+\*?", " ", body)


def test_quoted_manuscript_sentences_are_current():
    prose = _manuscript_prose()
    # Message text only: a comment's possessive apostrophe opens a span that is
    # prose about the paper rather than prose from it.
    source = _read(os.path.abspath(__file__))
    body = "\n".join(l for l in source.splitlines()
                     if not l.lstrip().startswith("#"))
    # A quotation that a message splits across two string literals lies on no
    # single line, so the scan of lines alone cannot see it. Join each assert
    # message's literal parts, an interpolation standing as braces, and scan
    # the joined text as well, its backslashes doubled back to the source form
    # that the macro lookup below reads.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assert) and node.msg is not None:
            body += "\n" + "".join(
                part.value.replace("\\", "\\\\")
                if isinstance(part, ast.Constant) else "{}"
                for part in ast.walk(node.msg)
                if isinstance(part, (ast.Constant, ast.FormattedValue))
                and not (isinstance(part, ast.Constant)
                         and not isinstance(part.value, str)))
    stale = []
    for m in _QUOTE.finditer(body):
        span = m.group(1)
        if "{" in span or "}" in span or "=" in span:
            continue
        bodies = {k: v.replace("\\xspace", "").replace("{,}", "")
                  for k, v in _macro_bodies().items()}
        span = re.sub(r"\\\\+([A-Za-z]+)",
                      lambda m: bodies.get(m.group(1), m.group(1)), span)
        words = re.sub(r"[^A-Za-z0-9]+", " ",
                       span.replace(",", "")).lower().split()
        if len(words) < 5:
            continue
        if " " + " ".join(words) + " " not in prose:
            stale.append(span)
    assert not stale, (
        "these failure messages quote a sentence the manuscript no longer "
        "prints, so a failure would name a claim the paper does not make "
        "(a quoted claim goes stale silently): "
        + "; ".join(f"\"{q}\"" for q in sorted(stale)))


# --- Every \label slug a repo file cites must resolve -----------
# A slug is a pointer and nothing dereferences it: the typesetter reports a
# dangling \Cref inside the document, and a script header, a docstring, or a
# failure message here naming a section that was merged or renamed leaves the
# pointer dangling with every other check green. Both ends are derived -- the
# defined set from the manuscript sources, the citing set from the tracked
# files -- so a slug written into a new script joins the scan by being
# committed.
_SLUG = re.compile(r"\b((?:sec|tab|fig|eq|app):[A-Za-z0-9_-]+)")


def test_cited_label_slugs_resolve():
    defined = set()
    for path in _document_closure():
        defined |= set(re.findall(r"\\(?:label|phantomsection\\label)\{([^}]*)\}",
                                  _read(path)))
    assert defined, (
        "no \\label in the manuscript sources, so this check has no defined set "
        "and would pass having resolved nothing")
    dangling = []
    for rel in _tracked_text_files():
        if rel.startswith("paper/"):
            continue
        for i, line in enumerate(_read(os.path.join(ROOT, rel)).splitlines(), 1):
            for slug in _SLUG.findall(line):
                if slug not in defined:
                    dangling.append(f"{rel}:{i} cites {slug}")
    assert not dangling, (
        "these repo files point at a manuscript section that no longer exists "
        "under that name, so a reader following the pointer lands on nothing "
        "(every name a repo file uses must resolve): "
        + "; ".join(dangling))


# --- Every arm the results data holds reaches the reader ----
# Methods-against-code catches a step the code skips. It says nothing about a
# step the code ran and no section reports: an arm sitting in the committed
# results under a name the manuscript never prints. That arm reads as
# suppression, and no assertion above can see it, because every assertion above
# starts from a sentence.
#
# The set is derived from the committed result files rather than listed, so an
# arm trained tomorrow joins it by writing its metrics. Each must be read by
# the generator or by this suite -- the two readers whose output the reader
# receives -- and every recognizer in the panel must also reach the page under
# its manuscript name, which is what the comparison tables print.
def test_every_scored_arm_reaches_the_reader():
    stems = set()
    for root in (REF_SEED_DIR, os.path.join(REP504, "seeds", "20260706")):
        for path in glob.glob(os.path.join(root, "*_metrics.json")):
            stems.add(os.path.basename(path))
    assert stems, (
        "no metrics file under the reference seed directories, so this check "
        "read nothing and would report green having verified no arm")
    readers = (_read(os.path.join(ROOT, "src", "paper", "gen_params.py"))
               + _read(os.path.abspath(__file__)))
    def named(basename):
        """A reader may compose the filename, so try the arm token too."""
        stem = basename[:-len("_metrics.json")]
        for form in (basename, stem,
                     re.sub(r"^(transfer|recognizer)_", "", stem)):
            if form in readers:
                return True
        return False

    unread = sorted(n for n in stems if not named(n))
    assert not unread, (
        "these arms were scored and their metrics committed, and neither the "
        "parameter generator nor this suite opens them, so nothing the reader "
        "receives carries their numbers: "
        + ", ".join(unread))
    page = "".join(_read(p) for p in _document_closure())
    absent = sorted(name for _key, name in PANEL if name not in page)
    assert not absent, (
        "these recognizers were scored and the manuscript never names them, "
        "so the comparison the paper reports is over a smaller panel than the "
        "one that ran: " + ", ".join(absent))


# --- Every fixed choice carries a complete baseline tag -------
# A fixed architecture, encoder, optimizer or reference implementation is a
# CHOSEN parameter, and the tag recording it owes four fields: what was fixed,
# the alternative a referee names, the tuning the scripts actually ran, and
# where the choice is discharged. A tag missing one is an audit finding, and so
# is a tag left at "discharge: pending" under a published claim.
#
# The scan set is every tracked Python file, so a tag written into a new script
# joins it by being committed. A hand-listed set would pass the first time a
# script is added, which is the failure this check exists to prevent.
_TAG_FIELDS = ("obvious alternative:", "tuning:", "discharge:")


def _baseline_tags():
    """(file, line, body) for every BASELINE tag in the tracked Python."""
    out = []
    for rel in _tracked_text_files():
        if not rel.endswith(".py"):
            continue
        text = _read(os.path.join(ROOT, rel))
        for m in re.finditer(r"^BASELINE: ", text, re.M):
            tail = text[m.start():]
            end = tail.find("\n\n")
            out.append((rel, text[:m.start()].count("\n") + 1,
                        tail[:end if end > 0 else len(tail)]))
    return out


def test_every_baseline_tag_is_complete():
    tags = _baseline_tags()
    assert tags, (
        "no BASELINE tag in the tracked Python, so this check read nothing: "
        "either every fixed choice lost its tag or the scan set is wrong")
    bad = []
    for rel, line, body in tags:
        # The tag is wrapped prose, so a field name can straddle a line break.
        flat = re.sub(r"\s+", " ", body)
        missing = [f for f in _TAG_FIELDS if f not in flat]
        if missing:
            bad.append(f"{rel}:{line} has no {' or '.join(missing)}")
        if re.search(r"discharge:\s*pending", flat):
            bad.append(f"{rel}:{line} is still discharge: pending")
    assert not bad, (
        "these fixed choices are recorded with an incomplete tag, so what a "
        "referee would name, what was actually swept, or where the choice is "
        "answered is not on record: " + "; ".join(bad))


# --- Every script path a repo document names must resolve -----------------
# The paths in README's commands, the manual macro file's comments, .gitignore's
# rationale, and this file's own failure messages are string literals. Nothing
# compares them against the tree, so a script that moves or is renamed leaves
# them naming a file that is not there while every other check here stays green.
# It is the stale quotation one level over, with a path in place of the
# sentence, and the reader following the README is the one who
# finds it.
#
# The scan set is derived from git rather than listed here. A hand-picked list
# is the failure this check exists to prevent -- it passes the moment a path is
# written somewhere the list does not name.
ROOT = os.path.dirname(os.path.abspath(__file__))
_PY_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./*-]*\.py\b")
_URL = re.compile(r"https?://\S+")


def _tracked_text_files():
    """Every tracked file git can hand back as text.
    A missing git is an error, not a reason to pass: a check that skips its
    own input reports green having read nothing."""
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"],
                         capture_output=True)
    assert out.returncode == 0, (
        f"git ls-files failed in {ROOT}, so this check has no scan set and "
        f"cannot report on anything: {out.stderr.decode(errors='replace')}")
    paths = []
    for rel in out.stdout.decode().split("\0"):
        if not rel:
            continue
        try:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                f.read()
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        paths.append(rel)
    return paths


def test_named_script_paths_resolve():
    _files = _tracked_text_files()
    assert _files, "no tracked text files to scan"
    _basenames = {os.path.basename(p) for p in _files if p.endswith(".py")}
    _broken = []
    for _rel in _files:
        for _i, _line in enumerate(_read(os.path.join(ROOT, _rel)).splitlines(), 1):
            for _tok in _PY_TOKEN.findall(_URL.sub(" ", _line)):
                if "/" in _tok:
                    # A path in a document is read relative to that document or
                    # to the repository root. Nothing else is a path claim.
                    _bases = (os.path.dirname(os.path.join(ROOT, _rel)), ROOT)
                    _ok = any(glob.glob(os.path.join(_b, _tok)) for _b in _bases)
                elif "*" in _tok:
                    _ok = any(glob.fnmatch.fnmatch(_b, _tok) for _b in _basenames)
                else:
                    _ok = _tok in _basenames
                if not _ok:
                    _broken.append(f"{_rel}:{_i} names {_tok}")
    assert not _broken, (
        f"{len(_broken)} references name a Python file the repository does not "
        f"have, so a reader following them lands on nothing (stale "
        f"documentation is a bug of the same severity as a stale formula):\n    "
        + "\n    ".join(_broken))


# --- The rendered delta columns say what their values say ------------------
# gen_params.delta_d gives each delta column of tab:contrasts, tab:bands and
# tab:budget the fewest decimals at which no cell prints an interval excluding
# zero as touching zero, or an estimate at its own bound.
# That is a property of the typeset page, not of the data -- every value can be
# bound to the right artifact and the row still display the opposite of its
# verdict, which is how "+0.1 [+0.0, +0.1]" once stood for a difference whose
# interval excludes zero. Read off the committed table bodies, since it is the
# rendering that is under test (the check reads the artifact).
_DELTA = re.compile(r"\\ensuremath\{([+-][\d.]+)\}\s*&?\s*"
                    r"\\ensuremath\{\[([+-][\d.]+),\\, ([+-][\d.]+)\]\}")


def test_delta_columns_render_their_verdicts():
    _tables = os.path.join(PAPER, "tables")
    for _name in sorted(os.listdir(_tables)):
        _rows = [_l for _l in _read(os.path.join(_tables, _name)).splitlines()
                 if not _l.startswith("%")]
        _cols = {}
        for _line in _rows:
            for _k, (_d, _lo, _hi) in enumerate(_DELTA.findall(_line)):
                _cols.setdefault(_k, []).append((_d, _lo, _hi))
        for _k, _cells in _cols.items():
            _dec = {len(_v.partition(".")[2]) for _c in _cells for _v in _c}
            assert len(_dec) == 1, (
                f"paper/tables/{_name} delta column {_k + 1} prints {sorted(_dec)} "
                f"decimals down its rows, whereas a generated column prints "
                f"one precision (a generated column takes its precision from "
                f"its source)")
            for _d, _lo, _hi in _cells:
                _fd, _fl, _fh = float(_d), float(_lo), float(_hi)
                assert _fl == _fd == _fh or _fl < _fd < _fh, (
                    f"paper/tables/{_name} prints {_d} [{_lo}, {_hi}], an "
                    f"estimate at or outside its own interval, so the row "
                    f"displays something other than the verdict its values "
                    f"carry. Raise that column's precision in "
                    f"src/paper/gen_params.py (delta_d)")


# --- Every macro a generator writes is printed by the document or deleted ---
# The mirror of the check above: that one follows a path a document names out
# to the tree, this one follows a macro the parameter files define back to the
# page. A generated macro nobody prints is a number the pipeline still computes
# and the paper never shows -- the value drifts with every regeneration and no
# reader ever sees it drift, so the rule that every artifact a generator writes
# is read by the document or deleted is the only thing standing over it.
#
# The consumer set is the recursive \input closure of main.tex, computed here
# rather than listed: a table added tomorrow joins the closure by being loaded.
# paper/submission.tex is outside it because src/paper/flatten_tex.py builds
# that file by inlining exactly these inputs, so counting it as a reader would
# make every macro its own consumer.


def _strip_tex_comments(_text):
    return re.sub(r"(?<!\\)%.*", "", _text)


def _document_closure():
    """Every .tex main.tex loads, transitively."""
    _seen, _stack = [], [os.path.join(PAPER, "main.tex")]
    while _stack:
        _path = _stack.pop()
        if _path in _seen:
            continue
        assert os.path.exists(_path), (
            f"main.tex loads {os.path.relpath(_path, ROOT)} transitively but the "
            f"repository has no such file, so the document typesets against "
            f"nothing")
        _seen.append(_path)
        for _name in re.findall(r"\\input\{([^}]+)\}",
                                _strip_tex_comments(_read(_path))):
            _stack.append(os.path.join(
                PAPER, _name if _name.endswith(".tex") else _name + ".tex"))
    return _seen


def test_every_generated_macro_reaches_the_page():
    _files = _document_closure()
    _defined = {}
    _used = set()
    for _path in _files:
        _body = _strip_tex_comments(_read(_path))
        for _name in re.findall(r"\\newcommand\{\\(\w+)\}", _body):
            _defined[_name] = os.path.relpath(_path, PAPER)
        # Drop the \newcommand heads, so defining a macro is not using it. What
        # survives includes the macro bodies, where one parameter may print
        # another.
        _used |= set(re.findall(r"\\(\w+)",
                                re.sub(r"\\newcommand\{\\(\w+)\}", " ", _body)))
    _orphans = sorted(_n for _n in _defined if _n not in _used)
    assert not _orphans, (
        f"{len(_orphans)} macros are defined and never printed, so "
        f"src/paper/gen_params.py computes numbers the manuscript does not show "
        f"and a regeneration can move them unseen. Delete the "
        f"emission in the generator, or print the value:\n    "
        + "\n    ".join(f"\\{_n}  ({_defined[_n]})" for _n in _orphans))


# --- fig:arch's panels against the modules they draw ----------------------
# The figure states, per recognizer, which backbone output its stage reads: the
# spatial map F that the last convolutional stage produces, or z, the global
# average pool of it that the backbone returns. That is a claim about
# train_recognizer.py which no number in the paper depends on, so every other
# check here stays green when a head moves from one to the other and the figure
# goes on printing the old tap (a caption binds as tightly as a body claim).
#
# Both ends are derived. The roster and the names come from config.PANEL, the
# module each name dispatches to from the dispatch itself, the tap from the
# module body, and the tags from the figure source. Nothing below is a list of
# what the figure currently says.
_RECOGNIZER_SRC = os.path.join(ROOT, "src", "train", "train_recognizer.py")
_ARCH_FIG = os.path.join(PAPER, "figures", "architecture.tex")


def _module_taps():
    """Module class -> the backbone output it reads, "F" or "z"."""
    _src = _read(_RECOGNIZER_SRC)
    _blocks = re.split(r"^class ", _src, flags=re.M)[1:]
    _taps = {}
    for _block in _blocks:
        _name = _block.split("(", 1)[0].split(":", 1)[0].strip()
        _map, _pooled = "self.stem(" in _block, "self.backbone(" in _block
        if _map != _pooled:
            _taps[_name] = "F" if _map else "z"
    return _taps


def _panel_modules():
    """Panel key -> the module its arch name constructs."""
    _src = _read(_RECOGNIZER_SRC)
    _out = {}
    # An arch name is compared in several places, so take the comparison whose
    # own branch constructs the module rather than the first one in the file.
    for _key in PANEL_KEYS:
        for _guard in re.finditer(r'arch == "%s"' % re.escape(_key), _src):
            _ctor = re.match(r"[^\n]*\n\s*model = (\w+)\(",
                             _src[_guard.end():_guard.end() + 200])
            if _ctor:
                _out[_key] = _ctor.group(1)
                break
    # The keys with no guard of their own fall through to the one constructor
    # that takes the arch name and branches on it internally.
    _fall = re.search(r"model = (\w+)\(arch,", _src)
    for _key in PANEL_KEYS:
        if _key not in _out and _fall:
            _out[_key] = _fall.group(1)
    return _out


def _figure_panels():
    """Panel title -> the tap the figure prints beside it."""
    _body = _read(_ARCH_FIG)
    _out = {}
    for _chunk in _body.split(r"\begin{scope}")[1:]:
        _title = re.search(r"\\node\[ttl[^\]]*\][^{]*\{\(\d\)\s*([^}]+)\}", _chunk)
        _tag = re.search(r"\\node\[tag[ZF][^\]]*\][^{]*\{reads \$([zF])\$\}", _chunk)
        if _title and _tag:
            _out[re.sub(r"\s+", " ", _title.group(1)).strip()] = _tag.group(1)
    return _out


def test_fig_arch_panels_read_what_the_modules_read():
    _taps, _modules, _panels = _module_taps(), _panel_modules(), _figure_panels()
    assert len(_panels) == len(PANEL), (
        f"fig:arch draws {len(_panels)} panels but the comparison has "
        f"{len(PANEL)} recognizers, so the figure either dropped one or drew "
        f"a stage the paper does not report, and either way the figure and\n"
        f"the results roster disagree")
    _bad = []
    for _key, _name in PANEL:
        _module = _modules.get(_key)
        assert _module in _taps, (
            f"the arch name {_key!r} resolves to {_module!r}, which this check "
            f"cannot read a backbone tap from, so fig:arch is unverified")
        if _name not in _panels:
            _bad.append(f"fig:arch has no panel titled {_name!r}")
        elif _panels[_name] != _taps[_module]:
            _bad.append(
                f"fig:arch says the {_name.lower()} reads "
                f"${_panels[_name]}$ but {_module} reads ${_taps[_module]}$")
    assert not _bad, (
        "the figure's panels print which tap each recognizer reads, and its "
        "caption says 'The three decoders that read $F$ add a learned "
        "positional embedding $P$ to it' (fig:arch), which the code no longer "
        "supports: "
        + "; ".join(_bad))


if __name__ == "__main__":
    # Report every broken claim, not the first. AssertionError is a manuscript
    # sentence that no longer holds and there are usually several; anything
    # else is a broken pipeline, which propagates immediately because one fix
    # answers all of it.
    _tests = [(_n, _f) for _n, _f in list(globals().items())
              if _n.startswith("test_") and callable(_f)]
    _failed = []
    for _name, _fn in _tests:
        try:
            _fn()
        except AssertionError as _e:
            _failed.append(f"FAILED {_name}\n    {_e}")
    if _failed:
        print("\n".join(_failed))
        print(f"{len(_failed)} of {len(_tests)} claim checks FAILED")
        sys.exit(1)
    print("all assertions passed")
