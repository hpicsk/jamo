# Block-Dependent Attention on Obsolete-Jamo Hangul

Code and derived benchmark artifacts for *Attention That Changes from Block to
Block Raises a Jamo Decoder's Mean Accuracy over Unseen Obsolete-Jamo Block Types in
Hangul Manuscripts*.

The study asks which part of a recognizer lets it read a Hangul syllable block
that it never saw in training, when the block is built from obsolete jamo that
it did see. Six output stages on one backbone, and a variant of the
slot-attention decoder whose attention maps are the same for every block, are
compared on the manuscript portion of the AI Hub Large-scale Old Korean OCR
dataset under a publication-disjoint split, with a set of unseen obsolete
block combinations whose components stay attested in training. Every accuracy
is a mean over five training seeds, and the comparison is repeated on a second
manuscript corpus.

## What is here

| Path | Role |
|------|------|
| `src/` | the pipeline, one directory per stage — `corpus/`, `crops/`, `train/`, `analysis/`, `paper/` — over the shared modules in `common/` |
| `test_assertions.py` | executable assertions backing every quantitative claim in the paper |
| `data/splits/`, `data/rep504/splits/` | the publication-disjoint split lists and the unseen-combination lists |
| `data/results/`, `data/rep504/results/` | per-seed metrics and per-type counts, the multi-seed aggregate of each corpus, and the primary corpus's diagnostics; `data/results/corpus_overlap.json`, the text the two corpora share |
| `data/titlefold/`, `data/rep504/titlefold/` | the five-fold split by title: each fold's split lists, unseen-combination list and fold record, the per-seed metrics, per-type counts and aggregate of the three recognizers trained on its other four folds, and `pooled.json`, the comparisons pooled over the five folds |
| `paper/` | the manuscript, its generated macros and tables, and its own README |

## What is not here

The two source corpora were constructed as results of the Intelligent
Information Industry Infrastructure Development project of the Korean Ministry
of Science and ICT and the National Information Society Agency (NIA), and NIA
distributes them through AI Hub under an access procedure with applicant
identity verification. They are not redistributable. The derived artifacts
released here are keyed to the provider's own file identifiers rather than
shipped as redistributed images.

The character tables are excluded on the same ground rather than for their size.
`data/char_table.parquet` and its 504 counterpart hold the provider's
per-character annotations, and the usage policy bars showing or handing those to
parties the operating agencies have not approved. Both are rebuilt by
`build_char_table*.py`.

Three further outputs are excluded for size alone: the crop memmaps (13 GB and
7 GB) and the cached page canvases (49 GB), rebuilt by `extract_crops*.py` and
`prepare_pages.py`, and the model checkpoints (140 files, 7.4 GB), rebuilt by
the training stage. `.gitignore` says which is which.

One consequence is worth stating plainly, because a clone alone does not make
it visible. **`gen_params.py` and `test_assertions.py` read the character table
and the crop indexes, so neither runs from a fresh clone.** Both need stage 0
and stage 2 below, which need AI Hub access. Everything they *consume* from the
results side is committed, so the gap is the corpus, not the results, and
tracking the character table is not a way to close it: that is the annotation
the policy above governs.

## Licensing

`LICENSE` covers the code — `src/` and `test_assertions.py` — under MIT. It
covers nothing else, and the file says so in its own first section, because two
parts of this repository are not the author's to license. `data/` derives from
the two AI Hub corpora and stays under the AI Hub usage policy; it is published
so the paper's results can be checked, and reuse carries the NIA attribution
that policy requires. `paper/` and the Markdown documents at the root are the
author's writing, all rights reserved.

## Environment

```
pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.12.1 torchvision==0.27.1
pip install -r requirements.txt
```

Training used two GPUs, and three later steps re-run inference on the trained
checkpoints, so they need one: `aggregate_seeds.py`, `analyze_errors.py`, and
`gen_figures.py`. Everything else is CPU-only, including `gen_params.py` and
`test_assertions.py`.

## Pipeline

Every script is run by path from the repository root, as below. `common/`
holds the modules nothing runs directly; each entry point puts `src/` on the
import path itself, so no environment variable is needed to find them.

Hyperparameters, seeds, split fractions, and holdout bands are hardcoded in
`src/common/config.py`. There are no command-line overrides, because seed
drift is reproducibility failure. Four environment variables select what to
run against: `JAMO_DATASET=504` redirects all I/O to the second corpus,
`JAMO_SEED=<seed>` selects one of the five training seeds, and
`JAMO_SPLIT=titlefold` with `JAMO_FOLD=<k>` selects fold k of the five-fold
split by title rather than the publication split. Its splits, crops and results
sit under a `titlefold/fold<k>/` subtree of the corpus's data directory, and
tab:budget (b) prints the five folds pooled.

Two more name the AI Hub archives, which are not in this tree and sit
somewhere different on every machine. `JAMO_DATA_ROOT_71295` is the directory
holding the `Training/` and `Validation/` folders of AI Hub 71295, and
`JAMO_DATA_ROOT_504` the same for AI Hub 504. Neither has a default: a script
that opens a page image stops with the name of the variable to set, rather than
reading a path belonging to whoever wrote the file. Stages 0 and 2 below read
the archives; Stages 1, 3 and 4 read only what those two wrote.

### Stage 0 — corpus tables (needs AI Hub access)

```
JAMO_DATA_ROOT_71295=<archive> python src/corpus/build_char_table.py
JAMO_DATA_ROOT_504=<archive> JAMO_DATASET=504 python src/corpus/build_char_table_504.py
```

### Stage 1 — splits and compositional holdout

```
python src/corpus/build_splits.py
JAMO_DATASET=504 python src/corpus/build_splits.py
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k python src/corpus/build_splits.py; done
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k JAMO_DATASET=504 python src/corpus/build_splits.py; done
```

Outputs are committed, so this stage reproduces what is already in the
repository rather than producing something new.

### Stage 2 — crops, synthetic training sets, page canvases

```
JAMO_DATA_ROOT_71295=<archive> python src/crops/extract_crops.py
JAMO_DATA_ROOT_71295=<archive> python src/crops/extract_crops_printed.py
python src/crops/render_synth.py single   # one-family synthetic set
python src/crops/render_synth.py multi    # all-composing synthetic set
JAMO_DATA_ROOT_71295=<archive> python src/crops/prepare_pages.py # detector pages
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k JAMO_DATA_ROOT_71295=<archive> python src/crops/extract_crops.py; done
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k JAMO_DATASET=504 JAMO_DATA_ROOT_504=<archive> python src/crops/extract_crops.py; done
```

`extract_crops_printed.py` draws the printed training pool of the
media-transfer comparison.

### Stage 3 — training (needs GPUs)

`run_seed_sweep.py` is the driver. It holds the full job matrix across models,
seeds, and both corpora, and skips runs already on disk, so it is safe to
resume.

```
python src/train/run_seed_sweep.py --dry-run # print the matrix, run nothing
python src/train/run_seed_sweep.py
JAMO_SPLIT=titlefold python src/train/run_seed_sweep.py # the five-fold split by title
```

The individual entry points it calls, for a single run:

```
python src/train/train_recognizer.py {holistic|triple|slotattn|featural|ids|ccrclip}[18] cuda:0
python src/train/train_recognizer.py slotattn_frozen cuda:0 # fixed-attention variant
JAMO_DATASET=504 python src/train/train_recognizer.py slotattn_frozen cuda:0 # on the second corpus
python src/train/train_transfer_printed.py cuda:0
python src/train/train_transfer_synth.py {single|multi} cuda:0
python src/train/train_detector.py cuda:0
python src/analysis/analyze_errors.py {slotattn|ids} cuda:0
python src/analysis/probe_slots.py # attention weights (fig:attention), primary corpus
python src/analysis/intervene_slots.py # the same maps on altered crops (tab:attention)
```

The `18` suffix selects the budget probe, the same architecture at three times
the locked horizon. Each run writes to `results/seeds/<seed>/`. Training is not
bitwise deterministic (bf16 autocast and multi-worker loading), and the
checkpoints are not shipped, so a retrained run does not reproduce the committed
per-seed metrics exactly. Stages 1 and 5, and `aggregate_diagnostics.py` in
stage 4, reproduce their committed outputs exactly.

### Stage 4 — aggregation

```
python src/analysis/aggregate_seeds.py
JAMO_DATASET=504 python src/analysis/aggregate_seeds.py
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k python src/analysis/aggregate_seeds.py; done
for k in 0 1 2 3 4; do JAMO_SPLIT=titlefold JAMO_FOLD=$k JAMO_DATASET=504 python src/analysis/aggregate_seeds.py; done
python src/analysis/pool_titlefolds.py slotattn slotattn_frozen triple
JAMO_DATASET=504 python src/analysis/pool_titlefolds.py slotattn slotattn_frozen triple
python src/analysis/aggregate_diagnostics.py
python src/analysis/score_transfer.py cuda:0  # per-title counts of the transfer runs
JAMO_DATASET=504 python src/analysis/score_transfer.py cuda:0  # the same runs on the second corpus
python src/analysis/corpus_overlap.py   # text the two corpora share
```

`corpus_overlap.py` reads both character tables, so it needs stage 0 for both
corpora, and reproduces its committed output exactly.

`aggregate_seeds.py` produces the per-model spreads and, in
`results/seeds/<seed>/per_type_<model>.parquet`, how many crops of each
evaluation block type within each title each model reads under each seed,
from which `gen_params.py` forms every interval the paper prints.
`score_transfer.py` writes the same counts for the transfer runs, which
`test_assertions.py` reads. On the second corpus it scores the seen-type test
crops only, with the primary corpus's manuscript-trained decoder beside the
transfer runs. Both reload the checkpoints, so they need stage 3
on disk and a GPU.
`aggregate_diagnostics.py` reads the per-seed error analyses only, and
reproduces its committed output byte-for-byte. Both outputs are committed.

### Stage 5 — manuscript

```
python src/paper/gen_params.py         # paper/params_generated.tex + paper/tables/
python test_assertions.py              # every claim, against the produced data
python src/paper/gen_figures.py cuda:0 # the qualitative figure of unseen combinations
cd paper && latexmk
python src/paper/flatten_tex.py        # paper/submission.tex, one file for upload
```

`src/common/jamo_norm.py` holds the decomposition and round-trip used by every
stage, and `src/common/stats.py` the interval that allows for the seeds, the
sampling of block types and the titles of the test crops; neither is run
directly.

## Verifying the paper against the data

`test_assertions.py` is the harness. Every quantitative and directional claim
in `paper/main.tex` is asserted against the actual result files, and each
failure message quotes the manuscript sentence it falsifies together with the
`\label` of the section holding it, so a failure names the paragraph to fix.
Each claim is one test function, so a run reports every sentence a regenerated
result broke rather than stopping at the first. The functions are pytest's by
name, but `requirements.txt` pins the published run and carries no test runner,
so `python test_assertions.py` runs them itself.
It also re-runs `gen_params.py` into a temporary tree and diffs the output, so
a macro that no longer regenerates fails there rather than silently reaching
the PDF.

`src/paper/gen_params.py` is the only writer of `paper/params_generated.tex` and
`paper/tables/`. Neither is hand-edited.

## Conventions

One invariant organizes the repository: the manuscript, the data, and the code
must tell the same story, and a change to any one requires verifying the other
two. In practice the manuscript is the specification, every claim has an
assertion, every number in the prose is a macro rather than a typed figure,
and every researcher-chosen value carries a justification or is cut.
`paper/README.md` covers the manuscript side.
