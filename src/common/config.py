"""Locked configuration for the obsolete-jamo study (sec:setup).

All researcher-chosen values live here as hardcoded constants per the repo's
locked-configuration rule. Each constant references the manuscript section it
implements by \\label slug.
"""

import os

# --- Dataset selector -----------------------------------------------------
# The published primary study is AI Hub 71295 (default). Setting the
# environment variable JAMO_DATASET=504 redirects all I/O to the sibling
# dataset (AI Hub 504, "132.옛한글 문자인식(OCR)") to re-run the identical
# protocol on the second corpus (sec:corpus). Only
# the input corpus and the output subtree change; every hyperparameter below
# (SEED, split fractions, holdout bands, crop caps, optimizer) is shared
# verbatim across both datasets — running identical code on a second corpus of
# non-overlapping source documents is what makes it a re-run rather than a
# retune, so this selector is not a tunable knob and the locked-config rule
# is preserved.
DATASET = os.environ.get("JAMO_DATASET", "71295")
assert DATASET in ("71295", "504"), f"unknown JAMO_DATASET={DATASET!r}"

# --- Paths ---------------------------------------------------------------
# The AI Hub archive is not in this tree and sits at a different place on every
# machine, so its directory comes from the environment. The lookup is hard and
# happens inside data_root(): a default would point at whoever wrote it and be
# used whenever the variable is forgotten, and resolving at import would make
# every script that wants a constant below need the corpus. The 504 archive
# holds extracted <split>/<genre>/<document>/<page>.{png,json}.
_DATA_ROOT_VAR = ("JAMO_DATA_ROOT_71295" if DATASET == "71295"
                  else "JAMO_DATA_ROOT_504")
_DATA_SUBDIR = "data" if DATASET == "71295" else os.path.join("data", "rep504")


def data_root():
    """Directory holding the AI Hub archive selected by JAMO_DATASET.

    Raises KeyError naming the variable to set when it is unset.
    """
    return os.environ[_DATA_ROOT_VAR]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, _DATA_SUBDIR)
CHAR_TABLE = os.path.join(DATA_DIR, "char_table.parquet")

# --- Split selector -------------------------------------------------------
# The published split assigns whole publications (sec:holdout). Setting
# JAMO_SPLIT=titlefold with JAMO_FOLD=k selects fold k of the five-fold split by
# title: the titles are dealt into TITLE_FOLDS folds, fold k is the test set,
# and the published unseen-type list is kept rather than drawn again
# (build_splits.py). Its subtree is titlefold/fold<k>/ of the corpus's data
# directory. Every constant below is shared with the published split.
SPLIT_UNIT = os.environ.get("JAMO_SPLIT", "publication")
assert SPLIT_UNIT in ("publication", "titlefold"), (
    f"unknown JAMO_SPLIT={SPLIT_UNIT!r}")
# CHOSEN: five folds test every title once at 5/16 (primary) and 5/17 (second
# corpus) of the cost of leaving one title out; fixed before any fold ran.
TITLE_FOLDS = 5
TITLE_FOLD_SUBDIR = "titlefold"


def fold_root(fold):
    """The subtree of one fold of the five-fold split by title."""
    assert 0 <= fold < TITLE_FOLDS, f"fold {fold} outside 0..{TITLE_FOLDS - 1}"
    return os.path.join(DATA_DIR, TITLE_FOLD_SUBDIR, f"fold{fold}")


# Under titlefold the split's directories depend on the fold, which only a
# per-fold script sets: the sweep driver and the pooling script span the folds
# and import this module without JAMO_FOLD. Those directories, and FOLD,
# therefore resolve when a script first uses them (__getattr__ at the end of
# this file), and a missing JAMO_FOLD is the error.
_FOLD_DEPENDENT = ("FOLD", "SPLIT_DIR", "CROP_DIR", "RESULT_DIR", "REF_SEED_DIR",
                   "RUN_DIR")
_SPLIT_ROOT = None if SPLIT_UNIT == "titlefold" else DATA_DIR
# The published split's own directory, from which the title folds copy the
# unseen-type list.
PUBLISHED_SPLIT_DIR = os.path.join(DATA_DIR, "splits")
if _SPLIT_ROOT is not None:
    SPLIT_DIR = os.path.join(_SPLIT_ROOT, "splits")
    CROP_DIR = os.path.join(_SPLIT_ROOT, "crops")
    RESULT_DIR = os.path.join(_SPLIT_ROOT, "results")

# --- Medial placement --------------------------------------------------------
# Standard placement of the modern jungseong (sec:norm): these medials set to
# the right of the initial, those below it. Conjoining-jamo codepoints.
V_RIGHT = (0x1161, 0x1162, 0x1163, 0x1164, 0x1165, 0x1166, 0x1167, 0x1168,
           0x1175)
V_BOTTOM = (0x1169, 0x116D, 0x116E, 0x1172, 0x1173)

# --- Reproducibility -----------------------------------------------------
SEED = 20260706  # locked; seed drift is reproducibility failure
# Multi-seed comparison set: every superiority claim between models is
# reported as a spread over these seeds, not asserted from one run. Splits and
# crops are materialized on disk at SEED (build_splits/extract_crops) and are
# NOT regenerated per seed, so varying JAMO_SEED perturbs only training
# randomness (weight init, batch-shuffle order) -- exactly the run-to-run noise
# that a reported margin has to clear. SEED stays the data-prep / published-
# artifact seed; RUN_SEED is the training seed for the variance sweep.
SEEDS = (20260706, 20260707, 20260708, 20260709, 20260710)
RUN_SEED = int(os.environ.get("JAMO_SEED", SEED))
assert RUN_SEED in SEEDS, f"JAMO_SEED={RUN_SEED} not in SEEDS {SEEDS}"
# Every run lives under results/seeds/<seed>/, so the writer and reader roles
# split by name rather than by whether JAMO_SEED happens to be set. Writers take
# RUN_DIR, seed-aware unconditionally: a bare invocation writes to the reference
# seed's directory, never to the results root. Readers take RESULT_DIR, the root
# they join seeds/<seed>/ onto. REF_SEED_DIR names the reference seed absolutely,
# so a reader that wants it does not depend on JAMO_SEED being unset: it is the
# one source of truth for reference-seed values.
if _SPLIT_ROOT is not None:
    REF_SEED_DIR = os.path.join(RESULT_DIR, "seeds", str(SEED))
    RUN_DIR = os.path.join(RESULT_DIR, "seeds", str(RUN_SEED))

# --- Unicode jamo ranges (sec:norm) ---------------------------------------
# Conjoining jamo blocks: U+1100–U+11FF, extensions A (U+A960–) / B (U+D7B0–).
CHO_RANGES = ((0x1100, 0x115F), (0xA960, 0xA97C))   # incl. choseong filler U+115F
JUNG_RANGES = ((0x1160, 0x11A7), (0xD7B0, 0xD7C6))  # incl. jungseong filler U+1160
JONG_RANGES = ((0x11A8, 0x11FF), (0xD7CB, 0xD7FB))
# Modern inventories (19 + 21 + 27 = the modern inventory of sec:norm; the
# empty jongseong is not a position). Anything outside these is an obsolete
# jamo (sec:norm),
# except the two fillers below.
MODERN_CHO = (0x1100, 0x1112)
MODERN_JUNG = (0x1161, 0x1175)
MODERN_JONG = (0x11A8, 0x11C2)
# The two Unicode fillers mark an *absent* slot, not an obsolete letter, so a
# block is not obsolete merely for carrying one (sec:norm). They lie outside
# MODERN_CHO/MODERN_JUNG and would otherwise be counted as obsolete jamo.
FILLER_CHO = 0x115F   # HANGUL CHOSEONG FILLER
FILLER_JUNG = 0x1160  # HANGUL JUNGSEONG FILLER

# --- Publication-disjoint split (sec:holdout) -----------------------------
# Fractions of manuscript (필사본) character tokens, assigned greedily at the
# publication level so no publication crosses splits.
# CHOSEN: the conventional 70/10/20 split. Not tuned -- the split is fixed
# before any model is trained, and no result below was used to revise it.
PUB_SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}

# --- Compositional holdout (sec:holdout) ----------------------------------
# Unseen obsolete block types stratified by manuscript token frequency.
# The 20-token floor and the quota are derived, not free: gen_params emits the
# per-band eligible pools (67/63/83 types) and sec:holdout states that the
# quota is the largest round number every band can fill, plus how many obsolete
# training types the floor puts outside the benchmark. CHOSEN: the two inner
# edges, 100 and 500 tokens, which space the bands by a factor of five; fixed
# before any result on unseen combinations and not tuned.
HOLDOUT_BANDS = ((20, 99), (100, 499), (500, None))
HOLDOUT_PER_BAND = 60
# A type may be excluded from training only if each of its component jamo remains attested
# in >= MIN_COMPONENT_TYPES other manuscript block types with
# >= MIN_COMPONENT_TOKENS total remaining tokens, which is what makes
# "components seen, combination unseen" true of every unseen type
# (sec:holdout).
# CHOSEN, and deliberately loose: they are a floor on residual attestation,
# not a tuned threshold. Raising them shrinks the eligible pool (gen_params
# publishes it per band) and can only make the holdout harder to populate;
# they are never relaxed to admit a type. 442 of 484 obsolete training types
# clear them, so the benchmark is not built on the margin of this choice.
MIN_COMPONENT_TYPES = 3
MIN_COMPONENT_TOKENS = 100

# --- Media-transfer arm (sec:sources) ---------------------------------------
# Printed-media (목판본/활자본) pool is split publication-disjoint into
# train/val only — every manuscript set already serves as the transfer
# target. CHOSEN: the val fraction matches PUB_SPLIT_FRACTIONS["val"].
PRINTED_SPLIT_FRACTIONS = {"train": 0.90, "val": 0.10}

# --- Text shared by the two corpora (sec:corpus) --------------------------
# Two pages share text when they share a run of OVERLAP_SHINGLE code points of
# NFD text in reading order, and a publication of the primary corpus repeats a
# second-corpus document when the two share at least OVERLAP_MIN_SHARED such
# runs. CHOSEN: 45 code points span at least fifteen syllable blocks, longer
# than the stock phrases that recur across different novels. MEASURED gap
# (data/results/corpus_overlap.json): every other pair shares at most 12 runs,
# and the one repeating pair shares 380, so the threshold sits inside a gap of
# more than an order of magnitude.
OVERLAP_SHINGLE = 45
OVERLAP_MIN_SHARED = 100

# --- Crop extraction (the recognizers operate on crops; sec:setup) --------
# CHOSEN: px, aspect-preserving resize + white padding, larger than the
# longer side of the median manuscript block box (50 px, MEASURED from the
# character table), so the median crop is enlarged rather than reduced.
CROP_SIZE = 64

# --- Recognizer architecture (sec:recognizers) ----------------------------
# FEAT_DIM is ResNet-18's last-stage width, fixed by the backbone choice that
# train_recognizer.py's first BASELINE tag records rather than set here.
FEAT_DIM = 512
# CHOSEN: the stem of He et al.'s ResNets for 32x32 CIFAR images, a 3x3
# convolution of stride 1 with no max-pool, so that only the three stride-2
# residual stages downsample and a CROP_SIZE crop keeps a FEAT_GRID x FEAT_GRID
# feature map rather than the ImageNet stem's 2x2.
STEM_KERNEL = 3
STEM_STRIDE = 1
BACKBONE_STRIDE = 8     # derived: three stride-2 stages after the stem above
FEAT_GRID = CROP_SIZE // BACKBONE_STRIDE
# CHOSEN: the base Transformer's head count and feedforward width at this
# model width (Vaswani et al., FEAT_DIM = 512), for every attention stage. Not
# swept.
ATTN_HEADS = 8
FFN_DIM = 2048
# CHOSEN: the depth of the sequence decoder and of the matcher's letter
# encoder, one value for both (train_recognizer.py's sequence-decoder BASELINE
# tag records "one decoder depth"). Not swept.
TRANSFORMER_LAYERS = 2
# CHOSEN: the standard deviation of the normal initialization of every learned
# query, positional embedding and output table. Not swept.
PARAM_INIT_STD = 0.02
# Class-imbalance / efficiency caps, disclosed in sec:setup. Measured effect of
# the train cap: 425 of 1,573 train types are capped; crops fall 3,782,336 ->
# 568,949 (85.0%) and obsolete tokens 340,507 -> 23,986 (93.0%), leaving 4.2% of
# train crops obsolete. The cap therefore bites HARDEST on the obsolete signal
# the compositional claim rests on -- rarity concentrates those tokens in a few
# very frequent types -- so it is not a neutral efficiency knob. Unseen-type sets
# are deliberately uncapped, so seen-type and unseen-type evaluation crops are sampled
# under different rules (sec:setup states the asymmetry). CHOSEN, both caps;
# not swept.
CAP_TRAIN_PER_TYPE = 1000
CAP_EVAL_PER_TYPE = 200

# --- Recognizer training (sec:setup, fixed configuration) -----------------
# Degrees of freedom. None of these is FITTED: no value below was
# selected by looking at a result on unseen combinations, so the comparison spends no dof on
# them. All four are CHOSEN and shared identically by all six recognizers, so
# they cannot move the ordering the paper claims -- only its absolute level.
# CHOSEN: largest power-of-two batch fitting 64x64 crops in one GPU's memory.
BATCH_SIZE = 512
# CHOSEN: fixed shared budget, not a per-model convergence criterion; see the
# two BASELINE tags in train_recognizer.py and the 3x probe below. Both are now
# discharged: the first ("you undertrained the matcher") by the matcher probe,
# the second (the shared budget itself) by the panel-wide probe, which leaves
# the compositional result and the ordering intact on both corpora and finds
# only the primary corpus's seen-type rate budget-limited (sec:ranking,
# sec:corpus).
EPOCHS = 6
# CHOSEN: AdamW defaults for a from-scratch ResNet at this batch size, cosine-
# annealed to zero (sec:setup). Not swept -- a per-model sweep would break the
# one-fixed-configuration premise that makes the comparison controlled.
LR = 3e-4
WEIGHT_DECAY = 0.05

# --- Budget probe, the point by which the recognizers converge
# Every recognizer trains at EPOCHS; that parity is what makes the comparison of
# the slot-attention decoder with the contrastive matcher a controlled one.
# Parity alone, however, cannot separate "the matcher's deficit is a property of
# matching-vs-decoding" from "the matcher had not converged at the shared
# budget". The `ccrclip18` model name retrained the matcher at 3x budget with
# the cosine schedule re-annealed over the longer run, so the probe measures a
# properly scheduled 3x run rather than a truncated one; the matcher gained
# from it.
#
# Any name suffixed 18 now selects this budget, because the same question is
# owed to the arms whose lead the paper reports. Equal epochs is equal budget,
# not equal convergence, and the one-sided argument that carried the matcher
# probe -- budget handed to a baseline can only make this paper's claim harder
# to defend -- does not cover a bounding claim about the slot-attention
# decoder's own level on unseen combinations. The
# probe is therefore panel-wide: probing slotattn alone would hand it an
# advantage over five arms left at six epochs.
#
# EPOCHS stays 6: the published comparison is unchanged and the probe arms are
# reported beside it, never in place of it. The multiplier is CHOSEN, not
# fitted.
EPOCHS_BUDGET_PROBE = 18   # the "18" suffix on a probe model name

# --- The recognizer panel (sec:recognizers) -------------------------------
# The six designs the paper evaluates, ordered as tab:accuracy prints them. Left is
# the frozen results-data key -- it names recognizer_metrics_<key>.json, the
# aggregate.json and diagnostics.json entries, and the \<key>* macros -- and
# right is the manuscript's name for that design. The keys survive renames on
# purpose: "triple" predates the grapheme-decomposition classifier's name and
# "ids" predates the drop of the IDS-style nickname, so results committed under
# the old names stay readable. Every roster downstream is derived from this one
# tuple, so a rename or a seventh recognizer reaches the sweep, the aggregates,
# the generated tables, the figure labels, and the assertion suite together
# instead of one file at a time.
PANEL = (("holistic", "Holistic classifier"),
         ("triple", "Grapheme-decomposition classifier"),
         ("slotattn", "Slot-attention decoder"),
         ("featural", "Featural-tying decoder"),
         ("ids", "Sequence decoder"),
         ("ccrclip", "Contrastive matcher"))
PANEL_KEYS = tuple(k for k, _ in PANEL)
PANEL_NAMES = dict(PANEL)
# A model name carrying this suffix trains at EPOCHS_BUDGET_PROBE instead of
# EPOCHS (train_recognizer.architecture strips it before dispatch). The suffix
# is the budget, so the two cannot drift apart.
PROBE_SUFFIX = str(EPOCHS_BUDGET_PROBE)


def panel_without(*keys):
    """The panel keys minus `keys`, in tab:accuracy order.

    Most rosters in the pipeline are the panel minus whichever arm is under
    test -- "the other five recognizers", "the remaining three" -- so they are
    derived from the exclusion rather than retyped with it left implicit."""
    for k in keys:
        assert k in PANEL_KEYS, f"{k!r} is not a panel key; PANEL has {PANEL_KEYS}"
    return tuple(k for k in PANEL_KEYS if k not in keys)


def probe_arms(keys):
    """The budget-probe arm names for `keys`."""
    return tuple(k + PROBE_SUFFIX for k in keys)


# --- KuroNet-style detector (sec:detection) --------------------------------
PAGE_DIR = os.path.join(DATA_DIR, "pages")
PAGE_SIDE = 1536    # cached page canvas: median 필사본 page is 2560x2800 and
                    # median box 36x50 px, so the median character stays
                    # ~20x28 px — resolvable at DET_STRIDE. CHOSEN, from
                    # that arithmetic.
DET_STRIDE = 4      # CHOSEN: CornerNet's heatmap output stride (Law and Deng 2018)
# The detection-match criterion of sec:detection, the PASCAL VOC value
# (Everingham et al. 2010, IJCV 88:303-338). The
# provider's own reference detector is not the anchor: its construction guide
# reports Precision, Recall, mAP and F1-Score for that model (구축·활용
# 가이드라인 sec. 7.2) without stating an IoU, and neither provider document
# gives one anywhere. CHOSEN, the PASCAL VOC value.
IOU_THRESH = 0.5
DET_BATCH_SIZE = 8  # CHOSEN: full-page 1536^2 batches; fits 32 GB in bf16


def __getattr__(name):
    """The fold-dependent directories under JAMO_SPLIT=titlefold, resolved at
    use from JAMO_FOLD (see _FOLD_DEPENDENT)."""
    if SPLIT_UNIT != "titlefold" or name not in _FOLD_DEPENDENT:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    fold = int(os.environ["JAMO_FOLD"])
    root = fold_root(fold)
    results = os.path.join(root, "results")
    return {"FOLD": fold, "SPLIT_DIR": os.path.join(root, "splits"),
            "CROP_DIR": os.path.join(root, "crops"), "RESULT_DIR": results,
            "REF_SEED_DIR": os.path.join(results, "seeds", str(SEED)),
            "RUN_DIR": os.path.join(results, "seeds", str(RUN_SEED))}[name]
