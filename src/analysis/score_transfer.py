"""Per-cell counts of the media-transfer runs on the manuscript test sets.

The transfer runs (train_transfer_printed.py, train_transfer_synth.py) record
overall accuracies only. This script reloads each run's checkpoint under every
seed of config.SEEDS and counts, for each block type within each title
(common.titles), the crops of the seen-type and unseen-type test sets that the
run reads exactly. The counts are the input of the interval of app:intervals
for the transfer comparisons of sec:transfer, and on the primary corpus each
run's counts reproduce its recorded exact accuracy, which the script asserts.

With JAMO_DATASET=504 the same checkpoints, trained on the primary corpus's
printed and rendered crops, read the second corpus's seen-type test set, which
tests the claim of sec:transfer on manuscripts that played no part in choosing
its analysis. The primary corpus's manuscript-trained decoder reads the same
crops, so that the transfer runs can also be compared with manuscript training
under the same change of corpus. No run here has a recorded accuracy on that
corpus, and every run scores a jamo outside its training vocabulary as wrong.
The second corpus's unseen-type test set is not read: its types were excluded
from that corpus's training, not from these runs' training sets, and 65 of the
180 occur in the printed one.

Run from the repository root:
    python src/analysis/score_transfer.py cuda:0
    JAMO_DATASET=504 python src/analysis/score_transfer.py cuda:0
Writes results/seeds/<seed>/transfer_<stem>_counts.parquet under the corpus's
data directory.
"""
import json
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import RESULT_DIR, SEEDS, DATASET, PROJECT_ROOT
from common.titles import TITLE_OF
from train.train_recognizer import SlotDecoder, load_set, predict_triples, slot_ids
from train.train_transfer_printed import slot_ids_tolerant

# The transfer runs trained on the primary corpus, whatever corpus they read.
PRIMARY = os.path.join(PROJECT_ROOT, "data")

# The stem of each transfer run, its training set and its checkpoint. The
# printed run scores a manuscript jamo outside its training vocabulary as
# wrong, as its own evaluation does.
RUNS = {stem: (train, f"transfer_{stem}.pt")
        for stem, train in (("printed", "printed_train"),
                            ("synth_train", "synth_train"),
                            ("synth_multi_train", "synth_multi_train"))}
# The primary corpus's manuscript-trained decoder, read on the second corpus only
CROSS = {"manuscript": ("train", "recognizer_slotattn.pt")}


def main():
    assert len(sys.argv) == 2, "usage: score_transfer.py {cuda:0|cuda:1}"
    device = sys.argv[1]
    primary = DATASET == "71295"
    sets = {name: load_set(name) for name in
            (("test_seen", "holdout_unseen_pubs") if primary else ("test_seen",))}
    for stem, (train_name, ckpt) in (RUNS if primary else {**RUNS, **CROSS}).items():
        train_idx = pd.read_parquet(os.path.join(PRIMARY, "crops",
                                                 f"{train_name}_index.parquet"))
        vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                       for c in ("L", "V", "T"))
        truth = slot_ids if primary and stem != "printed" else slot_ids_tolerant
        for seed in SEEDS:
            run_dir = os.path.join(PRIMARY, "results", "seeds", str(seed))
            sd_dir = os.path.join(RESULT_DIR, "seeds", str(seed))
            model = SlotDecoder("slotattn", vocabs).to(device)
            model.load_state_dict(torch.load(
                os.path.join(run_dir, ckpt), map_location=device))
            frames = []
            for name, (arr, idx) in sets.items():
                ok = (predict_triples(model, "slotattn", arr, None, device)
                      == truth(idx, vocabs)).all(1)
                if primary:
                    recorded = json.load(open(os.path.join(
                        run_dir, f"transfer_{stem}_metrics.json")))[name]["overall"]["exact"]
                    assert abs(ok.mean() - recorded) < 1e-12, (
                        f"{stem} seed {seed} {name}: re-scored exact accuracy "
                        f"{ok.mean()} differs from the recorded {recorded}")
                g = (pd.DataFrame({
                        "nfd": idx["nfd"].astype(str).to_numpy(),
                        "title": idx["publication"].astype(str)
                                 .map(TITLE_OF[DATASET]).to_numpy(),
                        "ok": ok})
                     .groupby(["nfd", "title"])["ok"]
                     .agg(n="size", correct="sum").reset_index())
                g.insert(0, "set", name)
                frames.append(g)
            out = os.path.join(sd_dir, f"transfer_{stem}_counts.parquet")
            pd.concat(frames, ignore_index=True).astype(
                {"n": int, "correct": int}).to_parquet(out, index=False)
            print("wrote", out, flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
