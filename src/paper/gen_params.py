"""Generate the LaTeX parameter macros and result-table bodies for the paper.

LaTeX parameter discipline: every experimental number in the manuscript is a
generated macro, produced here from the single source of truth (the results
JSONs and the character table) — never hand-typed. This script writes two
artifacts that main.tex \\input's:

  paper/params_generated.tex  — scalar \\newcommand macros (DO NOT EDIT)
  paper/tables/*.tex          — tabular row bodies for the results floats

The manual counterpart is paper/params_manual.tex, hand-edited and reviewed in
PRs, holding what no artifact here can pin: the provider's declared totals and
numbers a cited paper reports. A design constant fixed in src/common/config.py
belongs in neither region -- the generator below reads the constant and the
prose follows it.

Every computation here mirrors an assertion in test_assertions.py, so the
generator and the claim-tests agree on each value by construction. Run:
    python src/paper/gen_params.py
"""

import glob
import json
import math
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CHAR_TABLE, SPLIT_DIR, RESULT_DIR, REF_SEED_DIR,
                    PAGE_DIR, MODERN_CHO, MODERN_JUNG, MODERN_JONG,
                    HOLDOUT_BANDS, MIN_COMPONENT_TYPES, MIN_COMPONENT_TOKENS,
                    FILLER_CHO, FILLER_JUNG, SEEDS,
                    PANEL, panel_without, probe_arms,
                    CROP_SIZE, HOLDOUT_PER_BAND, PUB_SPLIT_FRACTIONS,
                    CAP_TRAIN_PER_TYPE, CAP_EVAL_PER_TYPE, IOU_THRESH, FEAT_DIM, FEAT_GRID, STEM_KERNEL,
                    STEM_STRIDE, ATTN_HEADS, TRANSFORMER_LAYERS,
                    TITLE_FOLD_SUBDIR, TITLE_FOLDS, V_RIGHT, V_BOTTOM)
from common.jamo_norm import obsolete_group
from common.stats import paired_interval, group_term, t_crit
from common.titles import title_71295, title_504

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
PAPER = os.path.join(ROOT, "paper")
TABLES = os.path.join(PAPER, "tables")
FIGURES = os.path.join(PAPER, "figures")
REP504 = os.path.join(ROOT, "data", "rep504", "results")
REP504_SPLITS = os.path.join(ROOT, "data", "rep504", "splits")
REP504_SEEDS = os.path.join(REP504, "seeds", "20260706")


# --- formatting helpers ---------------------------------------------------
def ci(n):
    """Integer with LaTeX-safe thousands separators: 8888210 -> 8{,}888{,}210."""
    return f"{int(n):,}".replace(",", "{,}")


# Decimals of a percentage in the tables and the prose.
PCT_DECIMALS = 1


def pct(x, d=PCT_DECIMALS):
    """Fraction -> percentage string with d decimals: 0.4713 -> 47.1."""
    return f"{100 * x:.{d}f}"


def f3(x):
    """Fraction -> 0.xxx (three decimals), for detection F1/P/R."""
    return f"{x:.3f}"


def signed(x, d=2):
    """A value that can be negative, in math mode so the sign is a real minus
    and not a hyphen. Prose prints these beside \\ensuremath CIs, and the two
    must not disagree typographically in the same sentence."""
    return f"\\ensuremath{{{x:+.{d}f}}}"


def load(path):
    with open(path) as f:
        return json.load(f)


def obsolete_jamo(blocks):
    """Distinct obsolete jamo attested among the obsolete blocks of `blocks`.

    Mirrors jamo_norm.is_obsolete_triple: a codepoint counts when it lies
    outside its modern range and is not one of the two fillers, which mark an
    absent slot rather than an obsolete letter (sec:norm). The filler test is
    needed here and not only in is_obsolete_triple, because a block flagged
    obsolete for its vowel may still carry a filler in another slot.
    """
    out = set()
    for L, V, T in blocks.loc[blocks["obsolete"],
                              ["L", "V", "T"]].drop_duplicates().itertuples(index=False):
        for cp, rng in ((L, MODERN_CHO), (V, MODERN_JUNG), (T, MODERN_JONG)):
            if cp in (FILLER_CHO, FILLER_JUNG):
                continue
            if cp != 0 and not (rng[0] <= cp <= rng[1]):
                out.add(cp)
    return out


YESIEUNG = chr(0x114C)   # HANGUL CHOSEONG YESIEUNG
ARAE = (chr(0x119E), chr(0x11A1))   # HANGUL JUNGSEONG ARAEA, ARAEA-I


# --- macro accumulator ----------------------------------------------------
_lines = []


# --- Populations ------------------------------------------------
# Every macro is measured over one of these. The key is the name the parameter
# file prints, the first field is the set the number was taken over, and the
# second is the word the prose uses for one of its members, or None where the
# population is not something the prose counts (a rate, a hyperparameter, a
# vocabulary size). test_assertions.py reads these declarations back out of the
# two parameter files and checks that no two name one set, and that a count's
# own noun is the noun beside it in the manuscript.
POPULATIONS = {
    "catalogPairs": ("AI Hub 71295 dataset page, declared pair total",
                     "image and label pairs"),
    "catalogChars": ("AI Hub 71295 dataset page, declared character total",
                     "annotated characters"),
    "diskPages": ("data/char_table.parquet, distinct page",
                  "image and label pairs"),
    "tableChars": ("data/char_table.parquet, every row",
                   "annotated characters"),
    "msChars": ("data/char_table.parquet, rows with media=필사본",
                "annotated characters"),
    "blocks": ("data/char_table.parquet, rows with category=block", "blocks"),
    "residueLabels": ("data/char_table.parquet, rows the triple form rejects",
                      "labels"),
    "msTypes": ("data/char_table.parquet, distinct nfd among manuscript blocks",
                "block types"),
    "msTrainTypes": ("data/char_table.parquet, distinct nfd among manuscript "
                     "training-publication blocks", "obsolete types"),
    "heldTypes": ("data/splits/holdout_types.json", "combinations"),
    "repHeldTypes": ("data/rep504/splits/holdout_types.json", "combinations"),
    "detPages": ("data/pages/pages_index.parquet", "pages"),
    "msCrops": ("data/crops/, manuscript pool", "crops"),
    "printedCrops": ("data/crops/, full printed pool", "printed-media crops"),
    "synthCrops": ("data/crops/, synthetic training sets", None),
    "repDocs": ("data/rep504/splits/pub_split.json", "documents"),
    "msPubs": ("data/splits/pub_split.json, manuscript publications",
               "publications"),
    "repCrops": ("data/rep504/crops/", "training crops"),
    "repTypes": ("data/rep504/char_table.parquet, distinct nfd", "block types"),
    "jamoInventory": ("Unicode conjoining jamo code points (config.py ranges)",
                      "conjoining jamo"),
    "msJamo": ("data/char_table.parquet, distinct jamo in manuscript blocks",
               "jamo"),
    "msTypeFreq": ("data/char_table.parquet, token counts of the manuscript "
                   "obsolete block types", None),
    "vocab": ("data/splits/, the training jamo vocabularies", None),
    "seenCrops": ("results seen-type evaluation set, frequency-weighted", None),
    "heldCrops": ("results unseen-type evaluation set, frequency-weighted", None),
    "heldTypeAvg": ("results unseen-type evaluation set, type-averaged", None),
    "printedEval": ("results printed-transfer evaluation sets", None),
    "repEval": ("data/rep504 results evaluation sets", None),
    "attnCrops": ("results attention probe, unseen-type and seen-type crops", None),
    "detEval": ("data/pages/, detector test pages", None),
    "config": ("src/common/config.py", None),
}

# Macros whose population differs from their group's marker (a block-level
# marker, overridable per line).
MACRO_POP = {
    "releasedPairs": "diskPages", "manuscriptChars": "msChars",
    "manuscriptPct": "tableChars",
    "obsoletePct": "blocks",
    "modernJamo": "jamoInventory", "msObsoleteJamo": "msJamo",
    "msObsoleteTypes": "msTypes", "msObsoleteTypeMedian": "msTypeFreq",
    "obsoleteTrainTypes": "msTrainTypes",
    "holdoutEligibleTypes": "msTrainTypes", "holdoutFloor": "msTrainTypes",
    "holdoutPoolOne": "msTrainTypes", "holdoutPoolTwo": "msTrainTypes",
    "holdoutPoolThree": "msTrainTypes", "obsoleteBelowFloor": "msTrainTypes",
    "roundtripFailures": "blocks", "roundtripBlocks": "blocks",
    "bandOne": "config", "bandTwo": "config", "bandThree": "config",
    "seed": "config", "epochs": "config", "batchSize": "config",
    "learningRate": "config", "weightDecay": "config",
    "trainCrops": "msCrops", "trainCropsUncapped": "msCrops",
    "trainTypes": "msTypes",
    "vocabL": "vocab", "vocabV": "vocab", "vocabT": "vocab",
    "nSeeds": "config", "budgetEpochs": "config", "budgetMultiple": "config",
    "slotSeen": "seenCrops", "slotHolisticSeenAbs": "seenCrops",
    "reaimSeen": "seenCrops", "slotMatcherSeen": "seenCrops",
    "repSlotMatcherSeen": "seenCrops", "attnRightBottomHeldPct": "heldCrops",
    "matcherGrid": "vocab", "featuralBaseLetters": "vocab",
    "idsTokens": "vocab",
    "slotHeldType": "heldTypeAvg", "repSlotHeldType": "heldTypeAvg",
    "slotTripleGainType": "heldTypeAvg", "repSlotTripleGainType": "heldTypeAvg",
    "frozenHeldType": "heldTypeAvg", "repFrozenHeldType": "heldTypeAvg",
    "reaimGainType": "heldTypeAvg", "repReaimGainType": "heldTypeAvg",
    "fixedTripleLoType": "heldTypeAvg", "fixedTripleHiType": "heldTypeAvg",
    "frozenHeld": "heldCrops", "reaimGainCrop": "heldCrops",
    "repFixedTripleLoType": "heldTypeAvg",
    "repFixedTripleHiType": "heldTypeAvg",
    "slotFeaturalGainType": "heldTypeAvg",
    "matcherBandFreq": "heldCrops", "slotBandFreq": "heldCrops",
    "matchedLeadMin": "heldTypeAvg", "matchedLeadMax": "heldTypeAvg",
    "slotIdsGapType": "heldTypeAvg",
    "printedTrainCrops": "printedCrops",
    "synthFonts": "synthCrops", "synthMultiFonts": "synthCrops",
    "repDocs": "repDocs", "repTrainDocs": "repDocs", "repValDocs": "repDocs",
    "repTestDocs": "repDocs", "repTrainCrops": "repCrops",
    "repTypes": "repTypes", "repYesTypes": "repHeldTypes",
    "araeTypes": "heldTypes", "repAraeTypes": "repHeldTypes",
    "otherLeadType": "heldTypeAvg", "repOtherLeadType": "heldTypeAvg",
    "repStopEpochMin": "repEval", "repStopEpochMax": "repEval",
    "repCrossSlotSeen": "repEval", "repPrintedSeen": "repEval",
    "repSynthMultiSeen": "repEval",
    "repSlotSeen": "repEval",
    "stopEpochMin": "config", "stopEpochMax": "config",
    "cropSize": "config", "holdoutPerBand": "config", "holdoutTotal": "config",
    "pubTrainPct": "config", "pubValPct": "config", "pubTestPct": "config",
    "minComponentTypes": "config", "minComponentTokens": "config",
    "capTrainPerType": "config", "capEvalPerType": "config",
    "iouThresh": "config",
    "featDim": "config", "featGrid": "config", "stemKernel": "config",
    "stemStride": "config", "attnHeads": "config", "transformerLayers": "config",
}

_group_pop = None


def macro(name, body, comment=None):
    pop = MACRO_POP.get(name, _group_pop)
    assert pop in POPULATIONS, f"{name}: population {pop!r} is not declared"
    if comment:
        _lines.append(f"% {comment}")
    if pop != _group_pop:
        _lines.append(f"% POP: {pop}")
    _lines.append(f"\\newcommand{{\\{name}}}{{{body}\\xspace}}")


def group(title, pop):
    """Open a macro block. `pop` is the block's population marker."""
    global _group_pop
    assert pop in POPULATIONS, f"{title}: population {pop!r} is not declared"
    _group_pop = pop
    _lines.append("")
    _lines.append(f"% ===== {title} =====")
    _lines.append(f"% POPULATION: {pop}")


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    # ---------------------------------------------------------------- corpus
    df = pd.read_parquet(
        CHAR_TABLE,
        columns=["media", "publication", "page", "nfd", "category", "obsolete",
                 "roundtrip_ok", "L", "V", "T"])
    blocks = df[df["category"] == "block"]
    n_blocks = len(blocks)

    group("Corpus (generated from char_table.parquet)", "tableChars")
    macro("releasedPairs", ci(df["page"].nunique()),
          "released image/JSON pairs on disk")
    macro("releasedChars", ci(len(df)), "released annotated characters")
    media = df.groupby("media", observed=True).size()
    macro("manuscriptChars", ci(int(media["필사본"])),
          "released manuscript characters")
    macro("manuscriptPct", pct(media["필사본"] / len(df)))

    n_obs = int(blocks["obsolete"].sum())
    macro("obsoletePct", pct(n_obs / n_blocks))
    # The size of the modern inventory, from the same code-point ranges the
    # obsolescence test applies: sec:norm defines a block as obsolete when a
    # component falls outside this inventory, so the number in the definition
    # and the number the test runs on are one value.
    macro("modernJamo",
          ci(sum(hi - lo + 1
                 for lo, hi in (MODERN_CHO, MODERN_JUNG, MODERN_JONG))),
          "modern conjoining jamo positions, L+V+T")

    # The study corpus is the manuscript (필사본) subset, so the intro's
    # inventory figures are scoped to it (sec:intro); the all-media counts
    # above stay where sec:corpus says "of all blocks".
    ms_blocks = blocks[blocks["media"] == "필사본"]
    macro("msObsoleteJamo", ci(len(obsolete_jamo(ms_blocks))),
          "distinct obsolete jamo in the manuscript subset")
    macro("msObsoleteTypes",
          ci(ms_blocks.loc[ms_blocks["obsolete"], "nfd"].nunique()),
          "distinct obsolete block types in the manuscript subset")
    # The long tail sec:intro rests on, as a number rather than as "most of
    # them are rare": the median type's token count over the same set.
    macro("msObsoleteTypeMedian",
          int(ms_blocks.loc[ms_blocks["obsolete"], "nfd"].astype(str)
              .value_counts().median()),
          "median token count of a manuscript obsolete block type")

    # Holdout eligibility by the rule that governs the split
    # (build_splits.py:76-78), in the scope that governs it: component
    # attestation is counted over manuscript TRAINING publications, the pool
    # the holdout is drawn from (sec:holdout).
    pub_split = load(os.path.join(SPLIT_DIR, "pub_split.json"))["pub_split"]
    train_pubs = {p for p, s in pub_split.items() if s == "train"}
    ms_train = ms_blocks[ms_blocks["publication"].isin(train_pubs)]
    type_freq = Counter(ms_train["nfd"].astype(str).tolist())
    obs_train_types = set(
        ms_train.loc[ms_train["obsolete"], "nfd"].astype(str).unique())
    comp_types, comp_tokens = Counter(), Counter()
    for t, n in type_freq.items():
        for c in t:
            comp_types[c] += 1
            comp_tokens[c] += n

    def eligible(t):
        return all(comp_types[c] - 1 >= MIN_COMPONENT_TYPES and
                   comp_tokens[c] - type_freq[t] >= MIN_COMPONENT_TOKENS
                   for c in t)

    n_eligible = sum(eligible(t) for t in obs_train_types)
    macro("obsoleteTrainTypes", ci(len(obs_train_types)),
          "obsolete types attested in manuscript training publications")
    macro("holdoutEligibleTypes", ci(n_eligible))
    # The per-band eligible pools are what bounds HOLDOUT_PER_BAND: the quota
    # cannot exceed the scarcest band's pool, so sec:holdout derives the quota
    # from these three numbers instead of asserting it.
    floor = HOLDOUT_BANDS[0][0]
    macro("holdoutFloor", ci(floor), "token floor of the rarest band")
    for name, (lo, hi) in zip(("holdoutPoolOne", "holdoutPoolTwo",
                               "holdoutPoolThree"), HOLDOUT_BANDS):
        pool = [t for t in obs_train_types
                if type_freq[t] >= lo and (hi is None or type_freq[t] <= hi)
                and eligible(t)]
        macro(name, ci(len(pool)), f"eligible pool, band {lo}-{hi or 'inf'}")
    macro("obsoleteBelowFloor",
          ci(sum(type_freq[t] < floor for t in obs_train_types)),
          "obsolete training types under the rarest band's floor")

    # ------------------------------------------------ normalization residue
    group("Unicode normalization residue (generated)", "residueLabels")
    # Counted over blocks: only a block carries the triple the round-trip
    # tests, and jamo_norm.roundtrip_ok returns True for everything else, so
    # counting over all labels would pad the denominator with rows the test
    # never examined (sec:norm).
    macro("roundtripFailures", int((~blocks["roundtrip_ok"]).sum()))
    macro("roundtripBlocks", ci(n_blocks), "blocks the round-trip examines")
    cat = df["category"].value_counts()
    macro("junkLabels", int(cat.get("junk", 0)))
    macro("bareLetters", ci(int(cat.get("single_letter", 0))))
    sl = df.loc[df["category"] == "single_letter", "nfd"].astype(str)
    macro("compatJamo",
          ci(int(sl.map(lambda s: len(s) == 1 and 0x3130 <= ord(s) <= 0x318F).sum())))

    # ---------------------------------------------------------------- splits
    group("Splits (generated)", "detPages")
    pg = pd.read_parquet(os.path.join(PAGE_DIR, "pages_index.parquet"))
    ps = pg["split"].value_counts().to_dict()
    macro("pageTrain", ci(ps["train"]))
    macro("pageVal", ci(ps["val"]))
    macro("pageTest", ci(ps["test"]))
    # rarity-band column labels for the per-band table, from config.HOLDOUT_BANDS
    band_names = ("bandOne", "bandTwo", "bandThree")
    for name, (lo, hi) in zip(band_names, HOLDOUT_BANDS):
        lbl = f"{lo}\\text{{--}}{hi}" if hi is not None else f"{lo}+"
        macro(name, f"\\ensuremath{{{lbl}}}")

    # A publication is one volume of a work or one letter, so a test
    # publication can share its title, apart from the volume or letter number,
    # with a training publication (sec:holdout). common.titles states the rule.
    group("Publications sharing a title across the split (sec:holdout)", "msPubs")

    def shared_title(split, name_of):
        train_titles = {name_of(p) for p, s in split.items() if s == "train"}
        test = [p for p, s in split.items() if s == "test"]
        return len(test), sum(name_of(p) in train_titles for p in test)

    n_test, n_shared = shared_title(pub_split, title_71295)
    macro("msPubs", len(pub_split))
    macro("testPubs", n_test)
    macro("testPubsSharedTitle", n_shared)
    _n5, _s5 = shared_title(
        load(os.path.join(REP504_SPLITS, "pub_split.json"))["pub_split"], title_504)
    assert _s5 == _n5, (
        f"sec:holdout says all {_n5} second-corpus test documents share a title "
        f"with a training document, but {_s5} do")
    # Primary publications repeating a second-corpus document's text
    # (src/analysis/corpus_overlap.py; the run length and threshold are in
    # config.py).
    _overlap = load(os.path.join(RESULT_DIR, "corpus_overlap.json"))
    macro("corpusSharedPubs", len(_overlap["repeats"]))

    # -------------------------------------------- primary recognizer metrics
    # Read from the committed sweep. REF_SEED_DIR is the one source of truth
    # for reference-seed values. The pre-sweep single-run artifacts that used to
    # sit at the two results roots disagreed with the sweep (ids by 1.02 points)
    # and are deleted, so do not reintroduce a read from the root.
    M = {m: load(os.path.join(REF_SEED_DIR, f"recognizer_metrics_{m}.json"))
         for m in panel_without("ccrclip")}
    # The contrastive matcher's seed-independent architecture facts are read
    # from the reference seed, as the other recognizers' are.
    CC = load(os.path.join(REF_SEED_DIR, "recognizer_metrics_ccrclip.json"))
    # The budget probe is the same matcher retrained at EPOCHS_BUDGET_PROBE epochs, so only its budget is
    # read from here; every other configuration value is the locked one.
    CC18 = load(os.path.join(REF_SEED_DIR, "recognizer_metrics_ccrclip18.json"))

    # ---- multi-seed aggregate: every exact-match number is a mean over
    # config.SEEDS, produced by src/analysis/aggregate_seeds.py, which also
    # writes per_type_<model>.parquet, the counts of each block type within
    # each title. Every comparison the paper prints is formed here from those
    # counts by common.stats.paired_interval, so its interval allows for the
    # seeds, for the sampling of the evaluation block types and for the titles
    # (app:intervals). Both weightings are published: "crop" weights
    # unseen-type crops by corpus frequency, "type" averages over the unseen
    # block types.
    AGG = load(os.path.join(RESULT_DIR, "seeds", "aggregate.json"))
    AGG5 = load(os.path.join(REP504, "seeds", "aggregate.json"))
    def per_type(root):
        """Every (seed, model) count file aggregate_seeds.py wrote, as one
        frame with the seed and the model as columns."""
        frames = []
        for s in SEEDS:
            for path in sorted(glob.glob(os.path.join(
                    root, "seeds", str(s), "per_type_*.parquet"))):
                d = pd.read_parquet(path)
                d["model"] = os.path.basename(path)[len("per_type_"):-len(".parquet")]
                d["seed"] = s
                frames.append(d)
        assert frames, f"no per-type counts under {root}; run aggregate_seeds.py"
        return pd.concat(frames, ignore_index=True)

    PT = {"primary": per_type(RESULT_DIR), "second": per_type(REP504)}
    AGGS = {"primary": AGG, "second": AGG5}
    # sec:ranking: the second corpus without the block types whose initial is
    # yesieung, which enter tab:budget (b) as one more corpus.
    yes5 = PT["second"]["nfd"].str.contains(YESIEUNG)
    PT["second_no_yesieung"] = PT["second"][~yes5]
    # sec:mechanism: each corpus's block types with the medial arae-a or
    # arae-a-i and its other block types, two more corpora of tab:budget (b)
    for c in ("primary", "second"):
        arae = PT[c]["nfd"].str[1].isin(ARAE)
        PT[f"{c}_arae"], PT[f"{c}_noarae"] = PT[c][arae], PT[c][~arae]
    # The five-fold split by title (common.config, JAMO_SPLIT=titlefold): the
    # three recognizers of the ablation, trained on four folds and scored on
    # the fifth, enter tab:budget (b) as two more corpora. Each title is tested
    # in one fold only, so the folds' (block type, title) cells are disjoint and
    # their counts concatenate seed by seed. A listed type that some fold's
    # training publications leave ineligible (titlefold.json) is scored in no
    # fold. src/analysis/pool_titlefolds.py pooled the same counts first.
    POOLED = {}
    for corpus, root in (("primary_title", os.path.join(ROOT, "data")),
                         ("second_title", os.path.join(ROOT, "data", "rep504"))):
        folds = [os.path.join(root, TITLE_FOLD_SUBDIR, f"fold{k}")
                 for k in range(TITLE_FOLDS)]
        ineligible = set().union(*(
            load(os.path.join(f, "splits", "titlefold.json"))["ineligible_unseen_types"]
            for f in folds))
        pt = pd.concat([per_type(os.path.join(f, "results")) for f in folds],
                       ignore_index=True)
        PT[corpus] = pt[~pt["nfd"].isin(ineligible)]
        POOLED[corpus] = load(os.path.join(root, TITLE_FOLD_SUBDIR, "pooled.json"))
    # The descriptive error-analysis scalars (snap-to-training), a mean over
    # config.SEEDS from src/analysis/aggregate_diagnostics.py.
    DIAG = load(os.path.join(RESULT_DIR, "seeds", "diagnostics.json"))
    BAND_OF = {"primary": {h["nfd"]: h["band"] for h in load(
                   os.path.join(SPLIT_DIR, "holdout_types.json"))["held"]},
               "second": {h["nfd"]: h["band"] for h in load(
                   os.path.join(REP504_SPLITS, "holdout_types.json"))["held"]}}
    BANDS = ("20-99", "100-499", "500-inf")
    EVAL = {"held": "holdout_unseen_pubs", "seen": "test_seen"}

    def hmean(agg, m, w):
        return agg["models"]["holdout_unseen_pubs"][m][w]["mean"]

    def smean(agg, m, w):
        return agg["models"]["test_seen"][m][w]["mean"]

    def acc_matrix(corpus, s, m, band=None):
        """(seeds, types) per-type accuracy of model m on eval set s, and the
        per-type crop counts, restricted to one frequency band if given."""
        pt = PT[corpus]
        d = pt[(pt["set"] == EVAL[s]) & (pt["model"] == m)]
        if band is not None:
            d = d[d["nfd"].map(BAND_OF[corpus]) == band]
        assert len(d), f"{corpus} {s} {m} {band}: no per-type counts"
        d = d.groupby(["seed", "nfd"], as_index=False)[["n", "correct"]].sum()
        wide = d.pivot(index="seed", columns="nfd", values="correct")
        n = d.drop_duplicates("nfd").set_index("nfd")["n"].reindex(wide.columns)
        assert list(wide.index) == list(SEEDS), (
            f"{corpus} {s} {m}: seeds {list(wide.index)} are not config.SEEDS")
        return wide.to_numpy(dtype=float) / n.to_numpy(dtype=float), \
            n.to_numpy(dtype=float)

    def cell_matrix(corpus, s, m, band=None):
        """(seeds, cells) counts of exactly read crops of model m on eval set
        s, one cell per block type and title, with the cells' crop counts,
        types and titles, restricted to one frequency band if given."""
        pt = PT[corpus]
        d = pt[(pt["set"] == EVAL[s]) & (pt["model"] == m)]
        if band is not None:
            d = d[d["nfd"].map(BAND_OF[corpus]) == band]
        assert len(d), f"{corpus} {s} {m} {band}: no per-type counts"
        wide = d.pivot(index="seed", columns=["nfd", "title"], values="correct")
        n = (d.drop_duplicates(["nfd", "title"]).set_index(["nfd", "title"])["n"]
             .reindex(wide.columns))
        assert list(wide.index) == list(SEEDS), (
            f"{corpus} {s} {m}: seeds {list(wide.index)} are not config.SEEDS")
        return (wide.to_numpy(dtype=float), n.to_numpy(dtype=float),
                wide.columns.get_level_values("nfd").to_numpy(),
                wide.columns.get_level_values("title").to_numpy())

    def pair(corpus, s, a, b, w, band=None):
        """acc(a) - acc(b), paired by seed and by block type, with the 95%
        interval of app:intervals. s is "held" or "seen", w "crop" or "type"."""
        ca, n, types, titles = cell_matrix(corpus, s, a, band)
        cb, nb, types_b, titles_b = cell_matrix(corpus, s, b, band)
        assert (n == nb).all() and (types == types_b).all() and (
            titles == titles_b).all(), f"{corpus} {s} {a}/{b}: cells differ"
        diff, _, lo, hi = paired_interval(ca, cb, n, types, titles, w)
        if band is None and corpus in POOLED:
            # the pooled counts reproduce pool_titlefolds.py's difference over
            # every listed type that each fold leaves eligible
            ref_d = POOLED[corpus]["pairs"][f"{a}-{b}"][f"with_yesieung/{w}"]["diff"] / 100
            assert s == "held" and abs(ref_d - diff) < 1e-9, (
                f"{corpus} {s} {a}-{b} {w}: pooled counts give {diff}, "
                f"pooled.json {ref_d}")
        elif band is None and corpus in AGGS:
            # the per-type counts reproduce the aggregate's own per-seed means
            key = "holdout_unseen_pubs" if s == "held" else "test_seen"
            ref_d = (AGGS[corpus]["models"][key][a][w]["mean"]
                     - AGGS[corpus]["models"][key][b][w]["mean"])
            assert abs(ref_d - diff) < 1e-9, (
                f"{corpus} {s} {a}-{b} {w}: per-type counts give {diff}, "
                f"aggregate.json {ref_d}")
        return {"diff": diff, "lo": lo, "hi": hi}

    def band_level(corpus, m, band, w):
        """Per-seed accuracy of m in one band under weighting w."""
        x, n = acc_matrix(corpus, "held", m, band)
        wts = n / n.sum() if w == "crop" else [1 / len(n)] * len(n)
        return [float(v) for v in x @ pd.Series(wts).to_numpy()]

    def mean(v):
        return sum(v) / len(v)

    def sd(v):
        m = mean(v)
        return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5

    def cistr(p, d=1):
        """95% interval in points as a math-mode-safe '[+1.4,\\, +4.6]'."""
        return f"\\ensuremath{{[{100 * p['lo']:+.{d}f},\\, {100 * p['hi']:+.{d}f}]}}"

    def honest_at(p, dec):
        """Whether rounding this difference and its interval to dec decimals
        still says what the values say. Two properties have to survive: an
        interval that excludes 0 must not print as touching it, and an estimate
        strictly inside its interval must not print at or outside a bound."""
        d, lo, hi = (100 * p[k] for k in ("diff", "lo", "hi"))
        fl, fd, fh = (float(f"{v:.{dec}f}") for v in (lo, d, hi))
        if (lo > 0 or hi < 0) and min(abs(fl), abs(fh)) == 0.0:
            return False
        return fl < fd < fh if lo < d < hi else True

    def delta_d(ps):
        """One precision for a whole column of differences: the fewest decimals
        at which every cell in it is still honest."""
        ps = list(ps)
        return next((dec for dec in range(1, 5)
                     if all(honest_at(p, dec) for p in ps)), 4)

    def delta_cell(p, d):
        return f"{signed(100 * p['diff'], d)} {cistr(p, d)}"

    group("Locked configuration (generated from config.py and the results "
          "JSON)", "config")
    # Design constants whose source of truth is src/common/config.py. The
    # generator reads the constant and the prose follows it, so neither
    # parameter region decides the value and \holdoutTotal cannot survive a
    # change to the quota it is computed from.
    macro("cropSize", CROP_SIZE, "px, aspect-preserving crop")
    macro("holdoutPerBand", HOLDOUT_PER_BAND)
    macro("holdoutTotal", HOLDOUT_PER_BAND * len(HOLDOUT_BANDS))
    macro("pubTrainPct", round(100 * PUB_SPLIT_FRACTIONS["train"]))
    macro("pubValPct", round(100 * PUB_SPLIT_FRACTIONS["val"]))
    macro("pubTestPct", round(100 * PUB_SPLIT_FRACTIONS["test"]))
    macro("minComponentTypes", MIN_COMPONENT_TYPES)
    macro("minComponentTokens", MIN_COMPONENT_TOKENS)
    macro("capTrainPerType", ci(CAP_TRAIN_PER_TYPE))
    macro("capEvalPerType", ci(CAP_EVAL_PER_TYPE))
    macro("iouThresh", IOU_THRESH)
    macro("featDim", FEAT_DIM, "backbone width, channels of F")
    macro("featGrid", FEAT_GRID, "side of F in positions, CROP_SIZE / BACKBONE_STRIDE")
    macro("stemKernel", STEM_KERNEL)
    macro("stemStride", STEM_STRIDE)
    macro("attnHeads", ATTN_HEADS)
    macro("transformerLayers", TRANSFORMER_LAYERS)
    ref = M["slotattn"]
    macro("seed", ref["seed"])
    macro("epochs", ref["epochs"])
    macro("batchSize", ref["batch_size"])
    _mant, _exp = f"{ref['lr']:.0e}".split("e")
    macro("learningRate", f"${_mant}\\times10^{{{int(_exp)}}}$")
    macro("weightDecay", ref["weight_decay"])
    macro("trainCrops", ci(ref["train_crops"]))
    macro("trainTypes", ci(ref["n_block_types"]))
    # Pre-cap size of the manuscript training pool: every training-publication
    # crop of a type outside the unseen combinations, before CAP_TRAIN_PER_TYPE is applied
    # (src/crops/extract_crops.py). tab:setup prints it against \trainCrops.
    held_types = {h["nfd"] for h in
                  load(os.path.join(SPLIT_DIR, "holdout_types.json"))["held"]}
    macro("trainCropsUncapped",
          ci(int((~ms_train["nfd"].astype(str).isin(held_types)).sum())))
    macro("vocabL", ref["vocab_sizes"]["L"])
    macro("vocabV", ref["vocab_sizes"]["V"])
    macro("vocabT", ref["vocab_sizes"]["T"])
    macro("budgetEpochs", CC18["epochs"],
          "epochs of the longer retraining (config.EPOCHS_BUDGET_PROBE)")
    macro("budgetMultiple", CC18["epochs"] // ref["epochs"],
          "the longer retraining's multiple of the shared training length")

    group("Headline scalars (multi-seed mean; comparisons carry 95% CI)",
          "heldCrops")
    macro("nSeeds", len(AGG["seeds"]))
    macro("slotSeen", pct(smean(AGG, "slotattn", "crop")))
    macro("matcherGrid", ci(CC["grid_size"]),
          "L x V x T recombination grid the matcher retrieves over")
    macro("slotHeld", pct(hmean(AGG, "slotattn", "crop")))
    macro("matcherHeld", pct(hmean(AGG, "ccrclip", "crop")))
    macro("slotHeldType", pct(hmean(AGG, "slotattn", "type")))
    macro("repSlotHeldType", pct(hmean(AGG5, "slotattn", "type")))
    macro("featuralBaseLetters", M["featural"]["n_base_letters"])
    macro("idsTokens", M["ids"]["n_base_letters"])

    # ---- tab:contrasts: every paired comparison sec:mechanism and
    # sec:ranking state a verdict for, on both corpora.
    MEASURE = {("held", "type"): "$\\text{Unseen}_t$",
               ("held", "crop"): "$\\text{Unseen}_f$",
               ("seen", "crop"): "Seen"}
    CONTRASTS = [
        ("Slot-attention $-$ grapheme-decomposition", "slotattn", "triple",
         (("held", "type"), ("held", "crop"), ("seen", "crop"))),
        ("Slot-attention $-$ fixed attention", "slotattn", "slotattn_frozen",
         (("held", "type"), ("held", "crop"), ("seen", "crop"))),
        ("Fixed attention $-$ grapheme-decomposition", "slotattn_frozen",
         "triple", (("held", "type"), ("held", "crop"))),
        ("Slot-attention $-$ featural-tying", "slotattn", "featural",
         (("held", "type"), ("held", "crop"))),
        ("Slot-attention $-$ sequence", "slotattn", "ids",
         (("held", "type"), ("held", "crop"))),
        ("Slot-attention $-$ contrastive matcher", "slotattn", "ccrclip",
         (("held", "type"), ("held", "crop"), ("seen", "crop"))),
        ("Slot-attention $-$ holistic", "slotattn", "holistic",
         (("seen", "crop"),)),
    ]
    C = {}   # (a, b, s, w, corpus) -> pair
    for _lbl, a, b, measures in CONTRASTS:
        for s, w in measures:
            for corpus in ("primary", "second"):
                C[(a, b, s, w, corpus)] = pair(corpus, s, a, b, w)

    # sec:mechanism: the decoder against the grapheme-decomposition classifier,
    # and what fixing the attention maps does.
    macro("slotTripleGainType",
          pct(C[("slotattn", "triple", "held", "type", "primary")]["diff"]))
    macro("repSlotTripleGainType",
          pct(C[("slotattn", "triple", "held", "type", "second")]["diff"]))
    macro("frozenHeldType", pct(hmean(AGG, "slotattn_frozen", "type")))
    macro("frozenHeld", pct(hmean(AGG, "slotattn_frozen", "crop")))
    macro("repFrozenHeldType", pct(hmean(AGG5, "slotattn_frozen", "type")))
    macro("reaimGainType", pct(
        C[("slotattn", "slotattn_frozen", "held", "type", "primary")]["diff"]))
    macro("reaimGainCrop", pct(
        C[("slotattn", "slotattn_frozen", "held", "crop", "primary")]["diff"]))
    macro("repReaimGainType", pct(
        C[("slotattn", "slotattn_frozen", "held", "type", "second")]["diff"]))
    # two decimals: the seen-type cost of fixing the maps is a fraction of a
    # point, and one decimal would rescale it by rounding
    macro("reaimSeen", pct(
        C[("slotattn", "slotattn_frozen", "seen", "crop", "primary")]["diff"], 2))
    _ft = C[("slotattn_frozen", "triple", "held", "type", "primary")]
    macro("fixedTripleLoType", pct(-_ft["lo"]))
    macro("fixedTripleHiType", pct(_ft["hi"]))
    _ft5 = C[("slotattn_frozen", "triple", "held", "type", "second")]
    macro("repFixedTripleLoType", signed(100 * _ft5["lo"], 1))
    macro("repFixedTripleHiType", signed(100 * _ft5["hi"], 1))
    # sec:ranking
    macro("slotFeaturalGainType", pct(
        C[("slotattn", "featural", "held", "type", "primary")]["diff"]))
    macro("repMatcherSlotGainCrop", pct(
        -C[("slotattn", "ccrclip", "held", "crop", "second")]["diff"]))
    macro("slotMatcherSeen", pct(
        C[("slotattn", "ccrclip", "seen", "crop", "primary")]["diff"]))
    macro("repSlotMatcherSeen", pct(
        C[("slotattn", "ccrclip", "seen", "crop", "second")]["diff"]))
    macro("slotIdsGap", pct(
        C[("slotattn", "ids", "held", "crop", "primary")]["diff"]))
    macro("slotIdsGapType", pct(
        C[("slotattn", "ids", "held", "type", "primary")]["diff"]))
    macro("slotHolisticSeenAbs", pct(
        -C[("slotattn", "holistic", "seen", "crop", "primary")]["diff"]))

    # Per-band comparisons on crops weighted equally (tab:bands c): where the
    # matcher's and the sequence decoder's shortfalls lie.
    BANDC = {(a, b, band): pair("primary", "held", a, b, "crop", band)
             for a, b in (("slotattn", "ccrclip"), ("slotattn", "ids"))
             for band in BANDS}
    macro("matcherBandRareGap", pct(BANDC[("slotattn", "ccrclip", "20-99")]["diff"]))
    # The most frequent band's two levels, which tab:bands (a) prints: the
    # matcher's shortfall there is not detected, so the prose gives the levels.
    macro("matcherBandFreq", pct(mean(band_level("primary", "ccrclip", "500-inf", "crop"))))
    macro("slotBandFreq", pct(mean(band_level("primary", "slotattn", "500-inf", "crop"))))
    macro("seqBandFreqGap", pct(BANDC[("slotattn", "ids", "500-inf")]["diff"]))

    # The longer retraining (tab:budget): every output stage for
    # EPOCHS_BUDGET_PROBE epochs, and the decoder's lead over each on Unseen_t.
    slot18 = probe_arms(("slotattn",))[0]
    LEAD = {(corpus, m): pair(corpus, "held", slot18, probe_arms((m,))[0], "type")
            for corpus in ("primary", "second")
            for m in panel_without("slotattn")}
    # sec:ranking states the leads over the two per-slot classifiers after the
    # longer retraining, on both corpora, as one range
    _l = [LEAD[(corpus, m)]["diff"] for corpus in ("primary", "second")
          for m in ("triple", "featural")]
    macro("matchedLeadMin", pct(min(_l)))
    macro("matchedLeadMax", pct(max(_l)))

    # Where a target-free criterion would have stopped each arm, from the
    # per-epoch validation curve the longer runs record. sec:limitations
    # reports the range over the five arms that record it and config.SEEDS.
    def stop_epochs(root):
        out = {}
        for a in probe_arms(panel_without("ccrclip")):
            curves = [load(os.path.join(root, "seeds", str(s),
                                        f"recognizer_metrics_{a}.json"))["val_curve"]
                      for s in SEEDS]
            out[a] = [c.index(max(c)) + 1 for c in curves]
        return out

    se = stop_epochs(RESULT_DIR)
    macro("stopEpochMin", min(e for v in se.values() for e in v))
    macro("stopEpochMax", max(e for v in se.values() for e in v))
    se5 = stop_epochs(REP504)
    macro("repStopEpochMin", min(e for v in se5.values() for e in v))
    macro("repStopEpochMax", max(e for v in se5.values() for e in v))

    # error-analysis scalars, mean over seeds (sec:ranking)
    macro("snapSlot", pct(DIAG["snap_when_wrong"]["slotattn"]["mean"]))
    macro("snapIds", pct(DIAG["snap_when_wrong"]["ids"]["mean"]))

    # ------------------------------------------------- where the slots look
    group("Slot-attention spatial behavior (sec:mechanism)", "attnCrops")
    # src/analysis/probe_slots.py, on the committed slotattn checkpoints. Every number
    # is a contrast within a trained model's own output, or -- for the
    # image-independent term -- a function of the learned weights alone.
    ATTN = load(os.path.join(RESULT_DIR, "seeds", "slot_attention.json"))
    SEEN, HELD = ATTN["sets"]["test_seen"], ATTN["sets"]["holdout_unseen_pubs"]

    def cells(d, dec=2):
        """Signed grid-cell shift with its across-seed sd. The shift can be
        negative and the sd cannot, so only the shift goes into math mode."""
        return signed(d["mean"], dec), f"{d['sd']:.{dec}f}"

    macro("attnTvInitFinal", f"{SEEN['tv_LT']['mean']:.3f}")
    macro("attnTvInitFinalSd", f"{SEEN['tv_LT']['sd']:.3f}")
    macro("attnTvInitFinalHeld", f"{HELD['tv_LT']['mean']:.3f}")
    macro("attnTvInitFinalHeldSd", f"{HELD['tv_LT']['sd']:.3f}")
    for slot, name in (("L", "Init"), ("V", "Med"), ("T", "Fin")):
        macro(f"attnRow{name}", f"{SEEN[f'centroid_{slot}_row']['mean']:.2f}")
        macro(f"attnRow{name}Sd", f"{SEEN[f'centroid_{slot}_row']['sd']:.2f}")
    POS = ATTN["position_only"]
    for slot, name in (("L", "Init"), ("V", "Med"), ("T", "Fin")):
        macro(f"attnPosRow{name}", f"{POS[f'centroid_{slot}_row']['mean']:.2f}")
        macro(f"attnPosRow{name}Sd", f"{POS[f'centroid_{slot}_row']['sd']:.2f}")
    macro("attnPosOrdered", str(POS["n_seeds_ordered"]))
    macro("attnCropTvInit", f"{SEEN['percrop_tv_L']['mean']:.2f}")
    macro("attnCropTvInitSd", f"{SEEN['percrop_tv_L']['sd']:.2f}")
    for tag, src in (("", SEEN), ("Held", HELD)):
        for key, name in (("eta2_L_col_by_V", "InitByMed"), ("eta2_L_col_by_L", "InitByInit")):
            macro(f"attnEta{name}{tag}", f3(src[key]["mean"]))
            macro(f"attnEta{name}{tag}Sd", f3(src[key]["sd"]))
            # sec:mechanism prints the two initial-column shares as percentages
            macro(f"attnEta{name}{tag}Pct", pct(src[key]["mean"]))
    # The right-set against bottom-set contrast of the initial query exists
    # only on crops whose medial is one of those modern vowels; sec:mechanism
    # prints their share of the unseen-type crops on the primary corpus.
    _h = PT["primary"][(PT["primary"]["set"] == EVAL["held"])
                       & (PT["primary"]["model"] == "slotattn")
                       & (PT["primary"]["seed"] == SEEDS[0])]
    _rb = _h["nfd"].map(lambda t: ord(t[1]) in V_RIGHT + V_BOTTOM)
    macro("attnRightBottomHeldPct", pct(_h["n"][_rb].sum() / _h["n"].sum()))
    for tag, src in (("Seen", SEEN), ("Held", HELD)):
        for key, name in (("d1_initial_col", "Init"), ("d2_medial_row", "Med")):
            m, sdv = cells(src[key])
            macro(f"attnShift{name}{tag}", m)
            macro(f"attnShift{name}{tag}Sd", sdv)
            if tag == "Seen":
                # sec:mechanism states the direction in words, so the prose
                # prints the size of the shift
                macro(f"attnShift{name}{tag}Abs", f"{abs(src[key]['mean']):.2f}")
    FROZ = ATTN["frozen_test_seen"]
    macro("attnFrozenTv", f"{max(FROZ[f'percrop_tv_{s}']['mean'] for s in 'LVT'):.4f}")
    macro("attnFrozenTvSd", f"{max(FROZ[f'percrop_tv_{s}']['sd'] for s in 'LVT'):.4f}")
    # src/analysis/intervene_slots.py: the same centroids and shifts on altered
    # seen-type crops (sec:mechanism, tab:attention)
    INT = load(os.path.join(RESULT_DIR, "seeds", "slot_interventions.json"))
    _moves = []
    for slot, name in (("L", "Init"), ("V", "Med"), ("T", "Fin")):
        # tab:attention's caption states the direction of every move, so the
        # table prints its size
        for key, move in ((f"move_right_{slot}_col", "Right"),
                          (f"move_down_{slot}_row", "Down")):
            macro(f"attnMove{move}{name}", f"{INT[key]['mean']:.2f}")
            macro(f"attnMove{move}{name}Sd", f"{INT[key]['sd']:.2f}")
            _moves.append(INT[key]["mean"])
        macro(f"attnFlipRow{name}", f"{INT[f'centroid_{slot}_row_flipped']['mean']:.2f}")
        macro(f"attnFlipRow{name}Sd", f"{INT[f'centroid_{slot}_row_flipped']['sd']:.2f}")
    # sec:mechanism states the direction of the moves in words
    macro("attnMoveMin", f"{min(_moves):.2f}")
    macro("attnMoveMax", f"{max(_moves):.2f}")
    for key, name in (("d1_initial_col", "Init"), ("d2_medial_row", "Med")):
        for alt, tag in (("mirrored", "Mirror"), ("flipped", "Flip")):
            m, sdv = cells(INT[f"{key}_{alt}"])
            macro(f"attnShift{name}{tag}", m)
            macro(f"attnShift{name}{tag}Sd", sdv)
    macro("attnFlipOrdered", str(INT["n_seeds_ordered"]["flipped"]))
    macro("attnBlankOrdered", str(INT["n_seeds_ordered"]["blank"]))

    # -------------------------------------------------------- media transfer
    group("Media-transfer scalars (generated)", "printedEval")

    def seed_runs(fname):
        """One model's run under every seed of config.SEEDS, read from the sweep."""
        return [load(os.path.join(RESULT_DIR, "seeds", str(s), fname))
                for s in SEEDS]

    def per_seed(runs, *keys):
        out = []
        for r in runs:
            d = r
            for k in keys:
                d = d[k]
            out.append(d)
        return out

    PR = seed_runs("transfer_printed_metrics.json")
    macro("printedTrainCrops", ci(PR[0]["train_crops"]))
    macro("printedVal", pct(mean(per_seed(PR, "printed_val", "overall", "exact"))))
    macro("printedSeen", pct(mean(per_seed(PR, "test_seen", "overall", "exact"))))
    macro("printedHeld",
          pct(mean(per_seed(PR, "holdout_unseen_pubs", "overall", "exact"))))

    def synth_arm(stem):
        runs = seed_runs(f"transfer_{stem}_metrics.json")
        return {"domain": per_seed(runs, "synth_domain_sample", "exact"),
                "seen": per_seed(runs, "test_seen", "overall", "exact"),
                "held": per_seed(runs, "holdout_unseen_pubs", "overall", "exact"),
                "n_fonts": runs[0]["n_fonts"]}

    SY = {a: synth_arm(s) for a, s in (("single", "synth_train"),
                                       ("multi", "synth_multi_train"))}
    for arm, stem in (("single", "synth"), ("multi", "synthMulti")):
        for key, name in (("seen", "Seen"), ("held", "Held")):
            macro(stem + name, pct(mean(SY[arm][key])))
    macro("synthMultiDomain", pct(mean(SY["multi"]["domain"])))
    macro("synthFonts", SY["single"]["n_fonts"])
    macro("synthMultiFonts", SY["multi"]["n_fonts"])

    def rep_seen(stem):
        """A primary-corpus run's exact accuracy on the second corpus's
        seen-type test crops under every seed (score_transfer.py)."""
        out = []
        for s in SEEDS:
            d = pd.read_parquet(os.path.join(REP504, "seeds", str(s),
                                             f"transfer_{stem}_counts.parquet"))
            out.append(d["correct"].sum() / d["n"].sum())
        return out

    REPTR = {stem: rep_seen(stem) for stem in
             ("manuscript", "printed", "synth_train", "synth_multi_train")}
    for stem, name in (("manuscript", "repCrossSlotSeen"), ("printed", "repPrintedSeen"),
                       ("synth_multi_train", "repSynthMultiSeen")):
        macro(name, pct(mean(REPTR[stem])))
    macro("repSlotSeen", pct(smean(AGG5, "slotattn", "crop")))

    # -------------------------------------------------------------- detector
    group("Detector scalars (generated)", "detEval")
    # macro names must be letters only, so F1 -> Fscore. Swept over
    # config.SEEDS like every other trained model; each seed re-selects its own
    # operating threshold on the validation pages.
    DET = seed_runs("detector_metrics.json")
    macro("detFscore", f3(mean(per_seed(DET, "test", "f1"))))
    # sec:detection: the share of annotated test characters that no predicted
    # box finds, one minus the recall
    macro("detMissPct", pct(1 - mean(per_seed(DET, "test", "recall"))))

    # ------------------------------------------------------- 504 second corpus
    group("The second corpus, AI Hub Old Hangul OCR (generated)", "repEval")
    # One reference-seed metrics file, read only for the structural facts that
    # are seed-independent by construction. Every accuracy on this corpus comes
    # from AGG5 and the per-type counts instead.
    r5 = load(os.path.join(REP504_SEEDS, "recognizer_metrics_slotattn.json"))
    ps5 = load(os.path.join(REP504_SPLITS, "pub_split.json"))["pub_split"]
    dc5 = pd.Series(list(ps5.values())).value_counts().to_dict()
    macro("repDocs", ci(len(ps5)))
    macro("repTrainDocs", dc5["train"])
    macro("repValDocs", dc5["val"])
    macro("repTestDocs", dc5["test"])
    macro("repTrainCrops", ci(r5["train_crops"]))
    macro("repTypes", ci(r5["n_block_types"]))
    # sec:ranking: the crops labeled with an initial yesieung. The unseen
    # combinations with that initial, and the output stages' highest accuracy on
    # the seen-type crops with it against their lowest on the other seen-type
    # crops, each a mean over config.SEEDS.
    macro("repYesTypes", PT["second"][yes5 & (PT["second"]["set"] == EVAL["held"])]
          ["nfd"].nunique())

    def seen_level(m, rows):
        d = PT["second"][rows & (PT["second"]["set"] == EVAL["seen"])
                         & (PT["second"]["model"] == m)]
        k = d.groupby("seed")[["n", "correct"]].sum()
        return float((k["correct"] / k["n"]).mean())

    # sec:mechanism: the unseen combinations with the medial arae-a or arae-a-i,
    # and the decoder's Unseen_t lead over the classifier on the other ones
    for name, c in (("araeTypes", "primary"), ("repAraeTypes", "second")):
        macro(name, PT[f"{c}_arae"][PT[f"{c}_arae"]["set"] == EVAL["held"]]
              ["nfd"].nunique())
    for name, c in (("otherLeadType", "primary"), ("repOtherLeadType", "second")):
        macro(name, pct(pair(f"{c}_noarae", "held", "slotattn", "triple",
                             "type")["diff"]))

    macro("repYesSeenMax", pct(max(seen_level(m, yes5) for m, _ in PANEL)))
    macro("repOtherSeenMin", pct(min(seen_level(m, ~yes5) for m, _ in PANEL)))

    # ----------------------------------------------------------- write files
    reg = ["", "% ===== Populations =====",
           "% Each macro below is measured over one of these. A POPULATION "
           "line opens a block;",
           "% a POP line overrides it for the macro that follows. Fields: "
           "name | the set the",
           "% number was taken over | the noun the prose uses for one member, "
           "or -- where the",
           "% population is not something the prose counts.",
           "% test_assertions.py reads these lines back.", ""]
    for name, (artifact, unit) in POPULATIONS.items():
        reg.append(f"% DECLARE: {name} | {artifact} | {unit or '--'}")
    header = ("% AUTO-GENERATED by src/paper/gen_params.py -- DO NOT EDIT.\n"
              "% Regenerate: python src/paper/gen_params.py.\n"
              "% Every value mirrors an assertion in test_assertions.py.\n"
              + "\n".join(reg) + "\n")
    with open(os.path.join(PAPER, "params_generated.tex"), "w") as f:
        f.write(header + "\n".join(_lines) + "\n")

    # ---- attention-map figure (fig:attention) ------------------------------
    # Nine 8x8 heatmaps on ONE shared scale, so the flat panels read as flat.
    # Per-panel normalization would amplify the image-independent term's noise into
    # apparent structure and show the reader the opposite of the finding.
    def attn_panel(m, vmax, x, y, title):
        cell, out = 0.17, []
        out.append(f"\\begin{{scope}}[shift={{({x},{y})}}]")
        for r, row in enumerate(m):
            for c, v in enumerate(row):
                out.append(f"  \\fill[black!{100 * v / vmax:.0f}] "
                           f"({c * cell:.3f},{-r * cell:.3f}) rectangle "
                           f"+({cell:.3f},{-cell:.3f});")
        w = 8 * cell
        out.append(f"  \\draw[gray!60] (0,0) rectangle ({w:.3f},{-w:.3f});")
        out.append(f"  \\node[anchor=south, font=\\scriptsize] at "
                   f"({w / 2:.3f},0.04) {{{title}}};")
        out.append(f"  \\node[anchor=north, font=\\tiny, gray] at "
                   f"({w / 2:.3f},{-w - 0.04:.3f}) {{max {max(map(max, m)):.3f}}};")
        out.append("\\end{scope}")
        return out

    ROWS = (("Trained decoder", ATTN["sets"]["test_seen"]["maps"]),
            ("Image-independent term", ATTN["position_only"]["maps"]),
            ("Fixed-attention variant", ATTN["frozen_test_seen"]["maps"]))
    VMAX = max(max(map(max, m)) for _, ms in ROWS for m in ms.values())
    SLOTNAME = {"L": "Initial", "V": "Medial", "T": "Final"}
    fig = ["% generated by src/paper/gen_params.py", "\\begin{tikzpicture}"]
    for row_i, (rowlab, ms) in enumerate(ROWS):
        y = -row_i * 1.85
        fig.append(f"\\node[anchor=east, font=\\small] at (-0.15,{y - 0.68:.2f}) "
                   f"{{{rowlab}}};")
        for col_i, slot in enumerate("LVT"):
            fig += attn_panel(ms[slot], VMAX, 0.15 + col_i * 1.75, y,
                              SLOTNAME[slot] if row_i == 0 else "")
    fig.append("\\end{tikzpicture}")
    with open(os.path.join(FIGURES, "attention_maps.tex"), "w") as f:
        f.write("\n".join(fig) + "\n")


    # ---- result-table bodies (numbers never hand-typed) --------------------
    # A row file is \input inside a tabular. Its rows must be separated by \\,
    # but the file must NOT end with \\: a trailing \\ as the last token before
    # the file boundary misplaces the following \noalign (\bottomrule). main.tex
    # supplies the final \\ after each \input. So rows carry no \\ here.
    def write_rows(name, rows):
        with open(os.path.join(TABLES, name), "w") as f:
            f.write("% generated by src/paper/gen_params.py\n"
                    + " \\\\\n".join(rows) + "\n")

    def ms(vals):
        """mean +/- sd over seeds of per-seed fractions, via the \\ms macro"""
        return f"\\ms{{{pct(mean(vals))}}}{{{pct(sd(vals))}}}"

    def acc_cells(agg, m):
        return " & ".join(
            ms(agg["models"][key][m][w]["per_seed"])
            for key, w in (("test_seen", "crop"), ("holdout_unseen_pubs", "crop"),
                           ("holdout_unseen_pubs", "type")))

    # Row labels and their order come from config.PANEL, which is also what
    # gen_figures.py labels its rows from, so a table and a figure cannot print
    # two different names for one recognizer.
    order = [(name, key) for key, name in PANEL]
    rows_acc = order + [("Fixed-attention variant", "slotattn_frozen")]
    write_rows("accuracy.tex",
               [f"{lbl} & {acc_cells(AGG, m)} & {acc_cells(AGG5, m)}"
                for lbl, m in rows_acc])

    # tab:contrasts: each corpus column picks its own precision over its cells
    _rows = [(lbl, a, b, s, w) for lbl, a, b, measures in CONTRASTS
             for s, w in measures]
    _dec = {corpus: delta_d(C[(a, b, s, w, corpus)] for _, a, b, s, w in _rows)
            for corpus in ("primary", "second")}
    write_rows("contrasts.tex",
               [f"{lbl} & {MEASURE[(s, w)]} & "
                + " & ".join(delta_cell(C[(a, b, s, w, corpus)], _dec[corpus])
                             for corpus in ("primary", "second"))
                for lbl, a, b, s, w in _rows])

    # tab:transfer: the media-transfer sources on the manuscript test sets
    # The second corpus has no run trained on its own manuscripts that the
    # primary corpus's test sets read, so that row's primary cells are empty.
    write_rows("transfer.tex", [
        f"Manuscripts, primary & "
        f"{ms(AGG['models']['test_seen']['slotattn']['crop']['per_seed'])}"
        f" & {ms(AGG['models']['holdout_unseen_pubs']['slotattn']['crop']['per_seed'])}"
        f" & {ms(REPTR['manuscript'])}",
        f"Manuscripts, second & -- & -- & "
        f"{ms(AGG5['models']['test_seen']['slotattn']['crop']['per_seed'])}",
        f"Printed & {ms(per_seed(PR, 'test_seen', 'overall', 'exact'))} & "
        f"{ms(per_seed(PR, 'holdout_unseen_pubs', 'overall', 'exact'))} & "
        f"{ms(REPTR['printed'])}",
        f"Synthetic, one family & {ms(SY['single']['seen'])} & "
        f"{ms(SY['single']['held'])} & {ms(REPTR['synth_train'])}",
        f"Synthetic, all composing & {ms(SY['multi']['seen'])} & "
        f"{ms(SY['multi']['held'])} & {ms(REPTR['synth_multi_train'])}"])

    # tab:bands: accuracy on unseen combinations by frequency band on the primary corpus, crops
    # weighted equally, and the two per-band comparisons sec:ranking reads
    write_rows("bands_crop.tex", [f"{lbl} & " + " & ".join(
        ms(band_level("primary", m, band, "crop")) for band in BANDS)
        for lbl, m in order])
    _bd = delta_d(BANDC.values())
    write_rows("bands_contrasts.tex", [
        f"{lbl} & " + " & ".join(delta_cell(BANDC[(a, b, band)], _bd)
                                 for band in BANDS)
        for lbl, a, b in (("Slot-attention $-$ contrastive matcher", "slotattn",
                           "ccrclip"),
                          ("Slot-attention $-$ sequence", "slotattn", "ids"))])

    # tab:budget: every output stage after the longer retraining, both corpora
    _ld = delta_d(LEAD.values())

    def budget_cells(corpus, m):
        agg = AGGS[corpus]
        probe = probe_arms((m,))[0]
        lead = ("---" if m == "slotattn" else
                delta_cell(LEAD[(corpus, m)], _ld))
        return f"{acc_cells(agg, probe)} & {lead}"

    write_rows("budget.tex",
               [f"{lbl} & {budget_cells('primary', m)} & "
                f"{budget_cells('second', m)}" for lbl, m in order])

    # tab:budget (b): the three comparisons of sec:mechanism after the longer
    # retraining and on the five-fold split by title, both corpora, and at the
    # shared length on each corpus's unseen types with and without the medial
    # arae-a or arae-a-i, and without the second corpus's yesieung initials; one
    # row per condition, one column per contrast and measure
    p18 = lambda m: probe_arms((m,))[0]
    _chk = [(a, b, w) for a, b in (("slotattn", "slotattn_frozen"),
                                   ("slotattn_frozen", "triple"),
                                   ("slotattn", "triple"))
            for w in ("type", "crop")]
    _cond = (("\\budgetEpochs\\ epochs, primary corpus", "primary"),
             ("\\budgetEpochs\\ epochs, second corpus", "second"),
             ("Split by title, primary corpus", "primary_title"),
             ("Split by title, second corpus", "second_title"),
             ("Arae-a or arae-a-i, primary corpus", "primary_arae"),
             ("Arae-a or arae-a-i, second corpus", "second_arae"),
             ("Other medials, primary corpus", "primary_noarae"),
             ("Other medials, second corpus", "second_noarae"),
             ("No initial yesieung, second corpus", "second_no_yesieung"))
    CHK = {(a, b, w, col): (pair(col, "held", p18(a), p18(b), w)
                            if col in ("primary", "second")
                            else pair(col, "held", a, b, w))
           for a, b, w in _chk for _, col in _cond}
    _cd = delta_d(CHK.values())
    write_rows("checks.tex",
               [f"{lbl} & " + " & ".join(delta_cell(CHK[(a, b, w, col)], _cd)
                                         for a, b, w in _chk)
                for lbl, col in _cond])

    # tab:budget (c): the three Unseen_t comparisons of sec:mechanism with the
    # interval of app:intervals that adds a fourth term, a delete-one-group
    # jackknife over the group of each unseen type (jamo_norm.obsolete_group),
    # at the shared length, after the longer retraining and on the split by
    # title, both corpora
    def pair_group(corpus, a, b):
        ca, n, types, titles = cell_matrix(corpus, "held", a)
        cb, nb, types_b, titles_b = cell_matrix(corpus, "held", b)
        assert (n == nb).all() and (types == types_b).all() and (
            titles == titles_b).all(), f"{corpus} {a}/{b}: cells differ"
        diff, se, _, _ = paired_interval(ca, cb, n, types, titles, "type")
        groups = pd.Series(types).map(obsolete_group).to_numpy()
        half = t_crit(ca.shape[0]) * (
            se ** 2 + group_term(ca, cb, n, types, groups, "type")) ** 0.5
        if corpus in POOLED:
            # pool_titlefolds.py formed the same interval from the same counts
            ref = POOLED[corpus]["pairs"][f"{a}-{b}"]["with_yesieung/type"]
            assert (abs(100 * (diff - half) - ref["lo_family"]) < 1e-7
                    and abs(100 * (diff + half) - ref["hi_family"]) < 1e-7), (
                f"{corpus} {a}-{b}: group interval differs from pooled.json")
        return {"diff": diff, "lo": diff - half, "hi": diff + half}

    _fcond = (("\\epochs\\ epochs, primary corpus", "primary", False),
              ("\\epochs\\ epochs, second corpus", "second", False),
              ("\\budgetEpochs\\ epochs, primary corpus", "primary", True),
              ("\\budgetEpochs\\ epochs, second corpus", "second", True),
              ("Split by title, primary corpus", "primary_title", False),
              ("Split by title, second corpus", "second_title", False))
    _fpairs = [(a, b) for a, b, w in _chk if w == "type"]
    GRP = {(a, b, col, longer): (pair_group(col, p18(a), p18(b)) if longer
                                else pair_group(col, a, b))
           for a, b in _fpairs for _, col, longer in _fcond}
    _gd = delta_d(GRP.values())
    write_rows("groups.tex",
               [f"{lbl} & " + " & ".join(delta_cell(GRP[(a, b, col, longer)], _gd)
                                         for a, b in _fpairs)
                for lbl, col, longer in _fcond])

    print(f"wrote params_generated.tex ({len(_lines)} lines), "
          f"{len(os.listdir(TABLES))} table bodies to {TABLES}, "
          f"and attention_maps.tex to {FIGURES}")


if __name__ == "__main__":
    main()
