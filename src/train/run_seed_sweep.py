"""Multi-seed variance sweep for the recognizer comparison of sec:ranking.

Every superiority/ordering claim between models must be reported as a spread over
the seed set config.SEEDS, not asserted from one run. This driver trains each
compared model across config.SEEDS on the primary corpus (71295) and the second
corpus (504), writing each run to results/seeds/<seed>/ so gen_params can
aggregate mean +/- CI and test_assertions can check the paired-seed margin.

On the primary corpus the slot-attention decoder is compared with holistic and
with each of the other three compositional decoders, whereas on rep504 the four
compositional decoders are ranked against one another. rep504 holistic is swept
over the same seed set rather than left at one run, so the floor it supplies to
sec:corpus carries a spread like every other number in that comparison: a
number entering a comparison without a spread is unfalsifiable.
The contrastive matcher (ccrclip) runs on both corpora against the
slot-attention decoder. ccrclip18, the same matcher retrained at 3x budget,
also runs on both corpora (10 more jobs), against the six-epoch matcher and the
six-epoch slot-attention decoder. Runs already on disk are skipped by
idempotency.

holistic18, triple18, slotattn18, featural18 and ids18 carry the 3x-budget
retraining to the rest of the panel. They are the same five architectures at the
same budget (25 more jobs). Each is compared with its six-epoch run, and
slotattn18 is compared with the other 3x arms. Probing slotattn alone would have
handed this paper's own model a budget advantage over the arms it is compared
against, which is why the whole panel moves. On the primary corpus the
extra budget moves the slot-attention decoder's seen-type accuracy. The same
five names run on the second corpus too.

The two transfersynth_* pseudo-models are the synthetic media-transfer source, run by
train_transfer_synth.py rather than train_recognizer.py and only on the primary corpus,
which is the only one with a rendered synthetic training set. They are swept for the same reason
as rep504 holistic: sec:transfer compares the single-font rate against
the multi-font one, and neither side of that comparison may be a single run.

The transferprinted and detector pseudo-models were the last two to run once.
transferprinted is the printed-media source (train_transfer_printed.py) and supplies the
middle level of the media-transfer ordering in sec:transfer, a level compared
against two sources that already carry a spread; detector is the page-level localizer
(train_detector.py) behind the F1 of sec:detection. Both are swept on the primary
corpus alone -- neither has a 504 counterpart.

slotattn_frozen is the slot-attention decoder with its attention keys taken
from the positional embeddings alone, so the weights cannot depend on the crop
(5 more jobs on each corpus). It is the mechanism ablation of the comparison
with the grapheme-decomposition classifier, run on both corpora.

Two GPUs run in parallel, jobs sequential per GPU. Idempotent: a run whose
metrics JSON already exists is skipped, so an interrupted sweep resumes without
recompute. Failures are recorded and reported at the end, never swallowed.

Usage, from the repository root:
    python src/train/run_seed_sweep.py            # the full sweep on cuda:0,cuda:1
    python src/train/run_seed_sweep.py --dry-run  # print the job plan and exit
"""
import os
import sys
import queue
import threading
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import SEEDS, PROJECT_ROOT, PANEL_KEYS, panel_without, probe_arms

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICES = ("cuda:0", "cuda:1")
# The recognizer panel, then the matcher budget probe, then the five decoder
# probe arms; the primary corpus adds the media-transfer and detector arms,
# which are run there only, and both corpora run the fixed-attention arm.
RECOGNIZER_MODELS = (PANEL_KEYS + probe_arms(("ccrclip",))
                     + probe_arms(panel_without("ccrclip")))
PRIMARY_MODELS = RECOGNIZER_MODELS + (
    "transfersynth_single", "transfersynth_multi", "transferprinted",
    "detector", "slotattn_frozen")
REP_MODELS = RECOGNIZER_MODELS + ("slotattn_frozen",)
LOG_DIR = os.path.join(PROJECT_ROOT, "data", "results", "seeds", "sweep_logs")


def synth_stem(model):
    """render_synth/train_transfer_synth stem for a transfersynth_* model."""
    return "synth_train" if model == "transfersynth_single" else "synth_multi_train"


def metrics_path(dataset, model, seed):
    """Where the training script writes its metrics JSON for (dataset, seed)."""
    sub = "data" if dataset == "71295" else os.path.join("data", "rep504")
    base = os.path.join(PROJECT_ROOT, sub, "results", "seeds", str(seed))
    if model.startswith("transfersynth_"):
        return os.path.join(base, f"transfer_{synth_stem(model)}_metrics.json")
    if model == "transferprinted":
        return os.path.join(base, "transfer_printed_metrics.json")
    if model == "detector":
        return os.path.join(base, "detector_metrics.json")
    return os.path.join(base, f"recognizer_metrics_{model}.json")


def build_jobs():
    """Flat job list, interleaved by seed so the two GPUs stay balanced."""
    jobs = []
    for seed in SEEDS:
        for m in PRIMARY_MODELS:
            jobs.append(("71295", m, seed))
        for m in REP_MODELS:
            jobs.append(("504", m, seed))
    return jobs


def run_job(dataset, model, seed, device):
    env = dict(os.environ, JAMO_SEED=str(seed))
    if dataset != "71295":
        env["JAMO_DATASET"] = dataset
    if model.startswith("transfersynth_"):
        cmd = [sys.executable, "train_transfer_synth.py",
               model[len("transfersynth_"):], device]
    elif model == "transferprinted":
        cmd = [sys.executable, "train_transfer_printed.py", device]
    elif model == "detector":
        cmd = [sys.executable, "train_detector.py", device]
    else:
        cmd = [sys.executable, "train_recognizer.py", model, device]
    log = os.path.join(LOG_DIR, f"{dataset}_{model}_{seed}.log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=HERE, env=env, stdout=f,
                             stderr=subprocess.STDOUT)
    return rc, log


def worker(device, jobq, failures, lock):
    while True:
        try:
            dataset, model, seed = jobq.get_nowait()
        except queue.Empty:
            return
        tag = f"[{device}] {dataset}/{model}/seed{seed}"
        out = metrics_path(dataset, model, seed)
        if os.path.exists(out):
            print(f"{tag} SKIP (exists)", flush=True)
            jobq.task_done()
            continue
        print(f"{tag} START", flush=True)
        rc, log = run_job(dataset, model, seed, device)
        if rc == 0 and os.path.exists(out):
            print(f"{tag} DONE", flush=True)
        else:
            with lock:
                failures.append((dataset, model, seed, rc, log))
            print(f"{tag} FAIL rc={rc} (see {log})", flush=True)
        jobq.task_done()


def main():
    jobs = build_jobs()
    if "--dry-run" in sys.argv:
        todo = [j for j in jobs if not os.path.exists(metrics_path(*j))]
        print(f"{len(jobs)} jobs total, {len(todo)} remaining:")
        for d, m, s in jobs:
            mark = "done" if os.path.exists(metrics_path(d, m, s)) else "TODO"
            print(f"  {mark}  {d:5s} {m:9s} {s}")
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    jobq = queue.Queue()
    for j in jobs:
        jobq.put(j)
    failures, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(dev, jobq, failures, lock))
               for dev in DEVICES]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    done = sum(os.path.exists(metrics_path(*j)) for j in jobs)
    print(f"\nsweep complete: {done}/{len(jobs)} metrics present, "
          f"{len(failures)} failures")
    for dataset, model, seed, rc, log in failures:
        print(f"  FAIL {dataset}/{model}/seed{seed} rc={rc} {log}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
