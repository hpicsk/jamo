"""Crop recognizers: the six designs compared in sec:recognizers.

Holistic classifier, the reference floor (holistic): one softmax over the
training block-type inventory. By construction it cannot name an unseen
combination; its per-slot scores are obtained by decomposing its predicted
type into (L, V, T).
Grapheme-decomposition classifier (triple): three heads over the
choseong/jungseong/jongseong vocabularies of the training set — it can name
any recombination of seen components. The slot-attention decoder's lead on
unseen combinations is measured against that classifier's exact-triple accuracy on
holdout_unseen_pubs (unseen combinations, unseen publications).
Slot-attention and featural-tying decoders (slotattn / featural): one query
per slot decodes the backbone's spatial map by 2D-positional cross-attention;
'featural' additionally ties each output entry to shared base-letter
embeddings (see SlotDecoder).
Motivated by the error analysis (analyze_errors.py): 92% of the
grapheme-decomposition classifier's errors on unseen combinations land on
a training-inventory block — slot decisions co-adapt to the joint train
distribution instead of localizing each slot.
Sequence decoder (ids): slot-free autoregressive letter-sequence decoder
ported from Chinese zero-shot CCR (sec:recognizers; see IDSDecoder).
Contrastive matcher (ccrclip): contrastive image--letter-sequence matcher
ported from the image--IDS alignment paradigm of Chinese zero-shot CCR,
retrieving over the full recombination grid (see CCRCLIP).
Probe (any name suffixed 18): the same recognizer retrained at 3x budget
(EPOCHS_BUDGET_PROBE) as an under-training stress test -- not
extra recognizers, the same six at a longer budget. ccrclip18 came first;
the remaining five arms probe the whole panel at the extended budget, because
probing only the slot-attention decoder would hand it a budget advantage over
the arms it is compared against.

BASELINE: ResNet-18 backbone, identical across all six recognizers | obvious
alternative: a referee names "a ViT or a modern CNN would not collapse the way
your holistic baseline does, so the floor is your encoder, not the output
stage" | tuning: none -- one backbone, in every job run_seed_sweep.py builds;
no second encoder was trained | discharge: sec:recognizers and
sec:limitations -- the backbone is held fixed by design and the comparison
varies only the output stage, so the manuscript states its ranking as a
ranking of output stages on one backbone and one recipe, not of the published
systems. The holistic floor is
definitional, not empirical: a softmax over the training block-type inventory
has no output symbol for an unseen combination and scores 0 at any encoder
strength, which is why the negative claim does not rest on the encoder.

BASELINE: the six-epoch shared training budget (config.EPOCHS) | obvious
alternative: a referee names "the contrastive matcher is undertrained at six
epochs, so your superiority claim beats a straw man" | tuning: two budgets, 6
and EPOCHS_BUDGET_PROBE=18 epochs; every panel arm trained at both on both
corpora (run_seed_sweep.py, probe_arms) | discharge: sec:ranking -- every
output stage was retrained at 3x on both corpora; the slot-attention decoder
still leads the grapheme-decomposition classifier and the featural-tying
decoder on Unseen_t on both corpora, and the matcher's Unseen_f lead on the second
corpus is no longer detected, which the section reports.

BASELINE: a fixed shared budget rather than per-model early stopping
(config.EPOCHS) | obvious alternative: a referee names "you stopped every model
at the same arbitrary epoch instead of training each to convergence, so your
accuracy on unseen combinations is a budget artifact, not a bound" | tuning: the same two fixed
budgets; no early-stopping configuration was trained, and the per-epoch
validation curves of the 18-epoch runs are what sec:discussion reads the
peak-validation epoch off | discharge: sec:ranking and sec:limitations --
every panel arm was retrained at 3x on both corpora, and the decoder's Unseen_t
lead over the two per-slot output stages holds there on both corpora;
sec:limitations
states that the shared length stops five arms before their seen-type
validation peak and gives the peak epochs. No arm was trained to convergence
under its own tuned recipe, which sec:limitations states as the scope of the
ranking.

Five of the six output stages are ports, not the published systems they come
from. Each keeps the output stage its source contributes and runs on the shared
backbone at the shared budget, so no arm reproduces its source's architecture or
its published numbers; the comparison's unit is the output stage. sec:recognizers
says so and tab:ports lists what each port keeps and changes; the manuscript
never sets a source's own result beside an arm's number. The five tags below
record what each port drops.

BASELINE: the whole-character floor as a flat softmax over training block types,
where kuronet and hisdocb classify at page scale | obvious alternative: a
referee names "your floor is not KuroNet, and a real page-level system would not
score zero" | tuning: none -- one output stage, at both budgets | discharge:
sec:recognizers, on the definitional ground the
backbone tag above gives -- an inventory softmax carries no output symbol for an
unseen combination at any backbone or pipeline.

BASELINE: three slot heads on one pooled backbone feature, where hangulfonts
trains a separate network per slot | obvious alternative: a referee names "the
source gives each slot its own network, so your port has a fraction of its
capacity and the mechanism claim beats a thinned baseline" | tuning: none --
one head arrangement, at both budgets; no per-slot backbone was trained |
discharge: sec:recognizers -- one backbone is the controlled variable, and the sentence
after that citation states the shared pooled feature as this study's own
architecture rather than the source's.

BASELINE: learned slot queries, where grapheme_hangul's Eq. 2 queries are
position encodings and slotattention's slots are samples refined by iterative
competition | obvious alternative: a referee names "your winning arm is neither
HangulNet nor slot attention, and it is named after both" | tuning: two query
parameterizations, learned and position-only (slotattn, slotattn_frozen), five
seeds each on both corpora | discharge: sec:recognizers states both
deltas in the manuscript's own words, learned queries against HangulNet's
position-encoding queries and one pass of fixed queries against slot
attention's refined ones, and sec:mechanism measures the mechanism rather
than the queries' parameterization: attention weights that vary with the crop
(the slotattn-minus-slotattn_frozen and slotattn_frozen-minus-triple pairs of
aggregate_seeds.PAIRS).

BASELINE: a 42-token base-letter alphabet decoded by a 2-layer transformer,
where strokeccr decodes a five-stroke alphabet with its own decoder | obvious
alternative: a referee names "you beat your own port of Chen et al., not their
system" | tuning: none -- one alphabet and one decoder depth, at both budgets |
discharge: sec:recognizers -- the alphabet follows from the script
being read rather than being chosen, and the claim ranges over the output stage
under one backbone and one budget, never over the published system.

BASELINE: single-stage contrastive training with retrieval over the full
recombination grid, where ccrclip stages its published pipeline differently |
obvious alternative: a referee names "you beat your own port of Yu et al., not
their system" | tuning: two budgets (ccrclip, ccrclip18), five seeds each on
both corpora; no alternative staging was trained | discharge: sec:recognizers,
on the same ground as the sequence decoder. The source is "a two-stage
framework": a contrastive stage aligning printed character images with
Ideographic Description Sequences, whose learned representations then supervise
a separate text-line recognizer (Yu et al., ICCV 2023, Sec. 1). This port keeps
the contrastive stage alone, trains it on manuscript crops, and retrieves with
it directly. No claim here ranges over the published pipeline.

Run one model per GPU, from the repository root:
    python src/train/train_recognizer.py
        {holistic|triple|slotattn|featural|ids|ccrclip|slotattn_frozen}[18]
        {cuda:0|cuda:1}
"""

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CROP_DIR, SPLIT_DIR, RUN_DIR, RUN_SEED,
                    FEAT_DIM, STEM_KERNEL, STEM_STRIDE, FEAT_GRID, ATTN_HEADS,
                    FFN_DIM, TRANSFORMER_LAYERS, PARAM_INIT_STD,
                    BATCH_SIZE, EPOCHS, EPOCHS_BUDGET_PROBE, LR, WEIGHT_DECAY,
                    PANEL_KEYS, PROBE_SUFFIX)
from common.jamo_norm import base_letters

# CHOSEN: the contrastive matcher's learnable temperature follows CLIP's
# convention (Radford et al., sec:recognizers cites it): the logit scale starts
# at 1 / CLIP_TEMP_INIT and is clamped at CLIP_LOGIT_CAP. Not swept.
CLIP_TEMP_INIT = 0.07
CLIP_LOGIT_CAP = 100


def load_set(name):
    arr = np.load(os.path.join(CROP_DIR, f"{name}.npy"), mmap_mode="r")
    idx = pd.read_parquet(os.path.join(CROP_DIR, f"{name}_index.parquet"))
    assert len(arr) == len(idx), f"{name}: memmap/index length mismatch"
    return arr, idx


class CropSet(torch.utils.data.Dataset):
    def __init__(self, arr, labels):
        self.arr = arr
        self.labels = labels  # (N,) type ids or (N, 3) slot ids

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        x = torch.from_numpy(np.asarray(self.arr[i], dtype=np.float32))
        x = 1.0 - x / 255.0  # ink -> 1, paper -> 0
        return x.unsqueeze(0), self.labels[i]


def make_backbone():
    # weights=None is load-bearing, not a default: sec:setup states that every
    # recognizer trains from random initialization, which is what lets the
    # media-transfer rates of sec:transfer bound what printed or synthetic
    # supervision supplies alone rather than what it adds to pretrained
    # features. Loading pretrained weights here falsifies that sentence.
    m = torchvision.models.resnet18(weights=None)
    # single-channel crops: the CIFAR stem, no max-pool downsampling
    m.conv1 = nn.Conv2d(1, 64, kernel_size=STEM_KERNEL, stride=STEM_STRIDE,
                        padding=STEM_KERNEL // 2, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m


class Holistic(nn.Module):
    def __init__(self, n_types):
        super().__init__()
        self.backbone = make_backbone()
        self.head = nn.Linear(FEAT_DIM, n_types)

    def forward(self, x):
        return self.head(self.backbone(x))


class Triple(nn.Module):
    def __init__(self, n_l, n_v, n_t):
        super().__init__()
        self.backbone = make_backbone()
        self.head_l = nn.Linear(FEAT_DIM, n_l)
        self.head_v = nn.Linear(FEAT_DIM, n_v)
        self.head_t = nn.Linear(FEAT_DIM, n_t)

    def forward(self, x):
        f = self.backbone(x)
        return self.head_l(f), self.head_v(f), self.head_t(f)


def featural_table(vocabs):
    """Multi-hot base-letter matrix per slot vocabulary (sec:recognizers)."""
    per_slot = [[base_letters(cp) for cp in sorted(v)] for v in vocabs]
    letters = sorted({l for slot in per_slot for entry in slot for l in entry})
    lut = {l: i for i, l in enumerate(letters)}
    mats = []
    for slot in per_slot:
        mat = torch.zeros(len(slot), len(letters))
        for row, entry in enumerate(slot):
            for l in entry:
                mat[row, lut[l]] += 1.0
        mats.append(mat)
    return letters, mats


class SlotDecoder(nn.Module):
    """Slot-attention decoder (sec:recognizers): three slot queries decode
    the backbone's spatial feature map by 2D-positional cross-attention, so each
    slot's decision localizes its own region of the block. Output tables:
      'slotattn' — an independent embedding table per slot (isolates the
                   contribution of positional attention);
      'featural' — each entry is the sum of its base-letter embeddings
                   (Unicode-name-derived, shared across slots and clusters;
                   jamo_norm.base_letters) plus a slot embedding, so a
                   rare jamo shares its base letters' embeddings.
      'slotattn_frozen' — the 'slotattn' tables with the attention keys taken
                   from the positional embeddings alone, so the weights carry
                   no dependence on the crop and every image receives the same
                   three maps. Values still come from the image, so the slot
                   reads the block but its maps cannot move within it. This
                   is the fixed-attention variant, the ablation that separates
                   moving attention from fixed maps as the source of the gain on
                   unseen combinations over the grapheme-decomposition classifier.
    """

    def __init__(self, mode, vocabs):
        super().__init__()
        m = make_backbone()
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                                  m.layer1, m.layer2, m.layer3, m.layer4)
        n_tokens = FEAT_GRID ** 2
        self.pos = nn.Parameter(torch.randn(n_tokens, FEAT_DIM) * PARAM_INIT_STD)
        self.queries = nn.Parameter(torch.randn(3, FEAT_DIM) * PARAM_INIT_STD)
        self.attn = nn.MultiheadAttention(FEAT_DIM, ATTN_HEADS, batch_first=True)
        self.mode = mode
        # Fixed attention drops the feature map out of the key, never out of
        # the value; parameter count and every other path are unchanged.
        self.frozen = mode == "slotattn_frozen"
        self.biases = nn.ParameterList(
            nn.Parameter(torch.zeros(len(v))) for v in vocabs)
        if mode.startswith("slotattn"):
            self.tables = nn.ParameterList(
                nn.Parameter(torch.randn(len(v), FEAT_DIM) * PARAM_INIT_STD)
                for v in vocabs)
        else:
            letters, mats = featural_table(vocabs)
            self.n_letters = len(letters)
            for j, mat in enumerate(mats):
                self.register_buffer(f"mat{j}", mat)
            self.letter_emb = nn.Parameter(
                torch.randn(len(letters), FEAT_DIM) * PARAM_INIT_STD)
            self.role_emb = nn.Parameter(torch.randn(3, FEAT_DIM) * PARAM_INIT_STD)

    def table(self, j):
        if self.mode.startswith("slotattn"):
            return self.tables[j]
        return getattr(self, f"mat{j}") @ self.letter_emb + self.role_emb[j]

    def forward(self, x):
        f = self.stem(x).flatten(2).transpose(1, 2)  # (B, n_tokens, FEAT_DIM)
        q = self.queries.expand(len(x), -1, -1)
        k = self.pos.expand(len(x), -1, -1) if self.frozen else f + self.pos
        s, _ = self.attn(q, k, f)                    # (B, 3, FEAT_DIM)
        return tuple(s[:, j] @ self.table(j).T + self.biases[j]
                     for j in range(3))


def letter_seqs(vocabs):
    """Per-slot base-letter decomposition shared by the sequence decoder and
    the contrastive matcher.

    Returns (per_slot, letters, lut): per_slot[j] lists, for slot j's entries
    in sorted-codepoint order (the slot_ids order), the tuple of base-letter
    names; letters is the sorted global letter vocabulary and lut its index.
    The two zero-width fillers (U+115F choseong / U+1160 jungseong) share the
    base-letter name FILLER but stay distinct tokens — as distinct codepoints
    would in a radical inventory — else a vowel-run parse over the letter
    string is ill-defined (IDSDecoder.parse). IDSDecoder (sequence decoder)
    and CCRCLIP (contrastive matcher) both read this one table, so the two
    ports spell every block identically by construction (sec:recognizers).
    """
    per_slot = [[tuple(f"{l}#{'LVT'[j]}" if l == "FILLER" else l
                       for l in base_letters(cp)) for cp in sorted(v)]
                for j, v in enumerate(vocabs)]
    letters = sorted({l for slot in per_slot for e in slot for l in e})
    lut = {l: i for i, l in enumerate(letters)}
    return per_slot, letters, lut


class IDSDecoder(nn.Module):
    """Sequence decoder (sec:recognizers): a block is a flat
    spelling-order sequence of slot-free base letters — the Hangul
    analogue of the radical/IDS sequences used by Chinese zero-shot CCR
    (STAR-like) — decoded autoregressively by a 2-layer transformer decoder
    cross-attending over the same backbone map as SlotDecoder. Compositional
    (unseen combinations are reachable as new letter sequences) but with no
    slot structure; the contrast against SlotDecoder measures what
    featural slotting adds over generic component decomposition. Decoded
    sequences parse back into slot ids; an unparseable slot scores -1
    (never correct). Letter tokenization (incl. the slot-tagged fillers)
    lives in letter_seqs, shared with CCRCLIP.
    """

    def __init__(self, vocabs):
        super().__init__()
        per_slot, letters, lut = letter_seqs(vocabs)
        self.n_letters = len(letters)
        self.bos, self.eos = len(letters), len(letters) + 1
        # per slot: entry id -> letter-id tuple, and its inverse for parsing
        self.id_seqs, self.parse_lut = [], []
        for entries in per_slot:
            seqs = {i: tuple(lut[l] for l in e) for i, e in enumerate(entries)}
            inv = {s: i for i, s in seqs.items()}
            assert len(inv) == len(seqs), (
                "two slot entries share a letter sequence — parse ambiguous")
            self.id_seqs.append(seqs)
            self.parse_lut.append(inv)
        self.vowel_ids = {t for s in self.id_seqs[1].values() for t in s}
        cons = {t for j in (0, 2) for s in self.id_seqs[j].values() for t in s}
        assert not (self.vowel_ids & cons), (
            "a base letter serves both vowel and consonant slots — parse "
            "by vowel run is ill-defined")
        self.max_len = sum(max(len(s) for s in seqs.values())
                           for seqs in self.id_seqs) + 1  # + EOS

        m = make_backbone()
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                                  m.layer1, m.layer2, m.layer3, m.layer4)
        n_tokens = FEAT_GRID ** 2
        self.pos = nn.Parameter(torch.randn(n_tokens, FEAT_DIM) * PARAM_INIT_STD)
        self.tok = nn.Embedding(self.n_letters + 2, FEAT_DIM)
        self.tpos = nn.Parameter(
            torch.randn(self.max_len, FEAT_DIM) * PARAM_INIT_STD)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(FEAT_DIM, ATTN_HEADS,
                                       dim_feedforward=FFN_DIM,
                                       batch_first=True), TRANSFORMER_LAYERS)
        self.out = nn.Linear(FEAT_DIM, self.n_letters + 2)

    def sequences(self, slots):
        """(N, 3) slot ids -> (N, max_len) teacher-forcing targets: the
        block's letter sequence + EOS, right-padded with the CE ignore
        index (-100)."""
        out = np.full((len(slots), self.max_len), -100, dtype=np.int64)
        for i, (l, v, t) in enumerate(np.asarray(slots)):
            seq = (self.id_seqs[0][l] + self.id_seqs[1][v]
                   + self.id_seqs[2][t] + (self.eos,))
            out[i, :len(seq)] = seq
        return torch.from_numpy(out)

    def encode(self, x):
        return self.stem(x).flatten(2).transpose(1, 2) + self.pos

    def decode(self, f, prev):
        t = self.tok(prev) + self.tpos[: prev.shape[1]]
        mask = nn.Transformer.generate_square_subsequent_mask(
            prev.shape[1], device=prev.device)
        return self.out(self.dec(t, f, tgt_mask=mask, tgt_is_causal=True))

    def forward(self, x, prev):
        return self.decode(self.encode(x), prev)

    def parse(self, seq):
        """Letter-id sequence -> slot ids: maximal consonant prefix =
        choseong, first vowel run = jungseong, remainder = jongseong; a part
        not attested as a slot entry scores -1."""
        isv = [t in self.vowel_ids for t in seq]
        if True not in isv:
            return (-1, -1, -1)
        i0 = isv.index(True)
        i1 = i0
        while i1 < len(seq) and isv[i1]:
            i1 += 1
        parts = (tuple(seq[:i0]), tuple(seq[i0:i1]), tuple(seq[i1:]))
        return tuple(self.parse_lut[j].get(p, -1) for j, p in enumerate(parts))

    @torch.no_grad()
    def greedy_triples(self, x):
        f = self.encode(x)
        prev = torch.full((len(x), 1), self.bos, dtype=torch.long,
                          device=x.device)
        for _ in range(self.max_len):
            nxt = self.decode(f, prev)[:, -1].argmax(-1, keepdim=True)
            prev = torch.cat([prev, nxt], 1)
        out = torch.full((len(x), 3), -1, dtype=torch.long)
        for i, row in enumerate(prev[:, 1:].tolist()):
            seq = row[:row.index(self.eos)] if self.eos in row else row
            out[i] = torch.tensor(self.parse(seq))
        return out


class CCRCLIP(nn.Module):
    """Contrastive matcher (sec:recognizers): a port of the image--IDS
    alignment paradigm of Chinese zero-shot CCR (CCR-CLIP, Yu et al.,
    ICCV 2023) to jamo letter sequences. An image encoder (the shared
    backbone) and a letter-sequence encoder are aligned by a symmetric
    InfoNCE loss (CLIP), and recognition retrieves the nearest candidate
    over the full L x V x T recombination grid of the training
    vocabularies — the same output space the parallel decoders range over,
    so unseen combinations stay reachable as unseen letter sequences. The
    matcher spells each candidate through the same letter table as the
    sequence decoder (letter_seqs), so the contrast against IDSDecoder
    isolates retrieval vs autoregressive decoding and the contrast against
    SlotDecoder isolates retrieval vs slot-conditioned parallel prediction.
    """

    def __init__(self, vocabs):
        super().__init__()
        per_slot, letters, lut = letter_seqs(vocabs)
        self.n_letters = len(letters)
        id_seqs = [{i: tuple(lut[l] for l in e) for i, e in enumerate(entries)}
                   for entries in per_slot]
        self.sizes = tuple(len(v) for v in vocabs)
        self.max_len = sum(max(len(s) for s in seqs.values())
                           for seqs in id_seqs) + 1  # + CLS
        self.cls, self.pad = self.n_letters, self.n_letters + 1
        # Candidate grid: every (l, v, t) over the training vocabularies at
        # row index (l * |V| + v) * |T| + t. Rows are unique as letter
        # strings: L/T letters are consonants and V letters vowels (the
        # IDSDecoder disjointness assert), so the three parts re-segment and
        # distinct triples never collide. Non-persistent: derived data, not
        # weights, so it stays out of the checkpoint.
        n_l, n_v, n_t = self.sizes
        seqs = torch.full((n_l * n_v * n_t, self.max_len), self.pad,
                          dtype=torch.long)
        seqs[:, 0] = self.cls
        for l in range(n_l):
            for v in range(n_v):
                for t in range(n_t):
                    s = id_seqs[0][l] + id_seqs[1][v] + id_seqs[2][t]
                    row = (l * n_v + v) * n_t + t
                    seqs[row, 1:1 + len(s)] = torch.tensor(s, dtype=torch.long)
        assert len({tuple(r) for r in seqs.tolist()}) == len(seqs), (
            "two candidate triples share a letter sequence — retrieval "
            "over the grid is ambiguous")
        self.register_buffer("grid_seqs", seqs, persistent=False)
        self._grid_emb = None  # retrieval cache, built on first retrieve

        self.backbone = make_backbone()
        self.img_proj = nn.Linear(FEAT_DIM, FEAT_DIM, bias=False)
        self.tok = nn.Embedding(self.n_letters + 2, FEAT_DIM)
        self.tpos = nn.Parameter(
            torch.randn(self.max_len, FEAT_DIM) * PARAM_INIT_STD)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(FEAT_DIM, ATTN_HEADS,
                                       dim_feedforward=FFN_DIM,
                                       batch_first=True), TRANSFORMER_LAYERS,
            enable_nested_tensor=False)
        self.txt_proj = nn.Linear(FEAT_DIM, FEAT_DIM, bias=False)
        # learnable temperature, CLIP convention (see CLIP_TEMP_INIT)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / CLIP_TEMP_INIT)))

    def encode_image(self, x):
        z = self.img_proj(self.backbone(x))
        return z / z.norm(dim=-1, keepdim=True)

    def encode_text(self, seqs):
        h = self.tok(seqs) + self.tpos[: seqs.shape[1]]
        h = self.enc(h, src_key_padding_mask=seqs.eq(self.pad))
        z = self.txt_proj(h[:, 0])
        return z / z.norm(dim=-1, keepdim=True)

    def loss(self, x, slots):
        """Symmetric InfoNCE between crops and the letter sequences of the
        unique block types in the batch. Image-to-text is a softmax over the
        batch's unique candidates; text-to-image spreads each candidate's
        target mass uniformly over its own crops — the multi-positive
        generalization of the CLIP loss to batches with repeated labels
        (many crops share one block type here, unlike CLIP's unique
        captions)."""
        n_l, n_v, n_t = self.sizes
        gidx = (slots[:, 0] * n_v + slots[:, 1]) * n_t + slots[:, 2]
        uniq, inv = torch.unique(gidx, return_inverse=True)
        txt = self.encode_text(self.grid_seqs[uniq])
        img = self.encode_image(x)
        scale = self.logit_scale.clamp(max=math.log(CLIP_LOGIT_CAP)).exp()
        logits = scale * img @ txt.T
        i2t = nn.functional.cross_entropy(logits, inv)
        p = nn.functional.one_hot(inv, len(uniq)).T.float()
        p = p / p.sum(1, keepdim=True)
        t2i = -(p * nn.functional.log_softmax(logits.T, dim=-1)).sum(1).mean()
        return (i2t + t2i) / 2

    @torch.no_grad()
    def retrieve(self, x):
        """(B, 1, H, W) crops -> (B, 3) slot ids of the nearest-cosine grid
        candidate. Grid embeddings are encoded once and cached."""
        if self._grid_emb is None:
            self._grid_emb = torch.cat(
                [self.encode_text(self.grid_seqs[i:i + 8192])
                 for i in range(0, len(self.grid_seqs), 8192)])
        idx = (self.encode_image(x) @ self._grid_emb.T).argmax(-1).cpu()
        n_l, n_v, n_t = self.sizes
        return torch.stack(
            [idx // (n_v * n_t), (idx // n_t) % n_v, idx % n_t], 1)


def slot_ids(idx, vocabs):
    """Map an index frame's (L, V, T) codepoints to vocab ids — fail loud on
    out-of-vocabulary components (sec:holdout guarantees attestation)."""
    out = np.empty((len(idx), 3), dtype=np.int64)
    for j, (col, voc) in enumerate(zip(("L", "V", "T"), vocabs)):
        mapped = idx[col].map(voc)
        assert not mapped.isna().any(), (
            f"eval slot {col} contains components missing from the training "
            f"vocabulary — violates the component-attestation guarantee "
            f"(sec:holdout)")
        out[:, j] = mapped.to_numpy(dtype=np.int64)
    return out


def architecture(model_name):
    """The architecture a model name selects. A trailing PROBE_SUFFIX is the
    extended budget, not a different model, so it is stripped before any
    dispatch."""
    return (model_name[:-len(PROBE_SUFFIX)]
            if model_name.endswith(PROBE_SUFFIX) else model_name)


def predict_triples(model, model_name, arr, class_triples, device):
    """Return (N, 3) predicted slot ids for either model. The name is normalized
    here, so callers may pass a probe name or a bare architecture."""
    arch = architecture(model_name)
    ds = CropSet(arr, torch.zeros(len(arr), dtype=torch.long))
    dl = torch.utils.data.DataLoader(ds, batch_size=1024, num_workers=6,
                                     pin_memory=True)
    preds = []
    model.eval()
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if arch == "ids":
                pred = model.greedy_triples(x)
            elif arch == "ccrclip":
                pred = model.retrieve(x)
            elif arch == "holistic":
                pred = class_triples[model(x).argmax(1).cpu()]
            else:
                pred = torch.stack([o.argmax(1).cpu() for o in model(x)], 1)
        preds.append(pred)
    return torch.cat(preds).numpy()


def leaf(pred, true):
    ok = pred == true
    return {"n": int(len(true)),
            "exact": float(ok.all(1).mean()),
            "L": float(ok[:, 0].mean()),
            "V": float(ok[:, 1].mean()),
            "T": float(ok[:, 2].mean())}


# The six of config.PANEL plus the fixed-attention variant, which is an arm of
# the mechanism test rather than a seventh design the paper compares.
ARCHITECTURES = PANEL_KEYS + ("slotattn_frozen",)


def main():
    model_name = sys.argv[1] if len(sys.argv) == 3 else ""
    # A trailing PROBE_SUFFIX selects the extended budget for the
    # architecture it is suffixed to; every other name trains at the locked
    # EPOCHS. Artifact names keep the suffix so a probe never overwrites a
    # published run.
    probe = model_name.endswith(PROBE_SUFFIX)
    arch = architecture(model_name)
    assert arch in ARCHITECTURES, (
        "usage: train_recognizer.py "
        f"{{{'|'.join(ARCHITECTURES)}}}[{PROBE_SUFFIX}] "
        "{cuda:0|cuda:1}")
    device = sys.argv[2]
    epochs = EPOCHS_BUDGET_PROBE if probe else EPOCHS
    torch.manual_seed(RUN_SEED)
    os.makedirs(RUN_DIR, exist_ok=True)

    train_arr, train_idx = load_set("train")

    # vocabularies from the training set only
    types = sorted(train_idx["nfd"].unique())
    type_to_id = {t: i for i, t in enumerate(types)}
    vocabs = tuple({int(v): i for i, v in enumerate(sorted(train_idx[c].unique()))}
                   for c in ("L", "V", "T"))
    train_slots = slot_ids(train_idx, vocabs)
    # class id -> slot-id triple, for decomposing holistic predictions
    first = train_idx.assign(_s=list(map(tuple, train_slots))) \
                     .drop_duplicates("nfd").set_index("nfd")["_s"]
    class_triples = torch.tensor([first[t] for t in types], dtype=torch.long)

    if arch == "holistic":
        model = Holistic(len(types)).to(device)
        labels = torch.tensor(train_idx["nfd"].map(type_to_id).to_numpy(),
                              dtype=torch.long)
    elif arch == "ids":
        model = IDSDecoder(vocabs).to(device)
        labels = model.sequences(train_slots)
    elif arch == "ccrclip":
        model = CCRCLIP(vocabs).to(device)
        labels = torch.from_numpy(train_slots)
    else:
        if arch == "triple":
            model = Triple(*(len(v) for v in vocabs)).to(device)
        else:
            model = SlotDecoder(arch, vocabs).to(device)
        labels = torch.from_numpy(train_slots)

    dl = torch.utils.data.DataLoader(
        CropSet(train_arr, labels), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=8, pin_memory=True, drop_last=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(RUN_SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * len(dl))
    ce = nn.CrossEntropyLoss()

    # Probe arms record seen-type val accuracy after every epoch, so the epoch
    # a target-free early-stopping criterion would have chosen is measured
    # rather than argued. val is
    # the publication-disjoint seen-type split, so it is target-free with
    # respect to every statistic on unseen combinations that this paper reports. Published
    # six-epoch runs skip it and stay unperturbed.
    val_curve = []
    if probe:
        val_arr, val_idx = load_set("val")
        val_true = slot_ids(val_idx, vocabs)

    for epoch in range(epochs):
        model.train()
        t0, running = time.time(), 0.0
        for step, (x, y) in enumerate(dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if arch == "ids":
                    inp = torch.cat([torch.full((len(y), 1), model.bos,
                                                dtype=y.dtype, device=y.device),
                                     y[:, :-1]], 1)
                    inp = torch.where(inp >= 0, inp, model.eos)  # pad filler
                    logits = model(x, inp)
                    loss = ce(logits.reshape(-1, logits.shape[-1]),
                              y.reshape(-1))
                elif arch == "ccrclip":
                    loss = model.loss(x, y)
                elif arch == "holistic":
                    loss = ce(model(x), y)
                else:
                    loss = sum(ce(o, y[:, j])
                               for j, o in enumerate(model(x)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        print(f"epoch {epoch + 1}/{epochs} loss={running / len(dl):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if probe:
            val_pred = predict_triples(model, arch, val_arr, class_triples,
                                       device)
            val_curve.append(leaf(val_pred, val_true)["exact"])
            print(f"  val exact={val_curve[-1]:.4f}", flush=True)

    torch.save(model.state_dict(),
               os.path.join(RUN_DIR, f"recognizer_{model_name}.pt"))

    # --- Evaluation (sec:setup) -------------------------------------------
    held = json.load(open(os.path.join(SPLIT_DIR, "holdout_types.json")))["held"]
    band_of = {h["nfd"]: h["band"] for h in held}
    metrics = {"model": model_name, "seed": RUN_SEED, "epochs": epochs,
               "batch_size": BATCH_SIZE, "lr": LR,
               "weight_decay": WEIGHT_DECAY,
               "train_crops": int(len(train_idx)),
               "n_block_types": len(types),
               "vocab_sizes": {c: len(v) for c, v in zip("LVT", vocabs)}}
    if probe:
        metrics["val_curve"] = val_curve
    if arch == "featural":
        metrics["n_base_letters"] = model.n_letters
    elif arch == "ids":
        metrics["n_base_letters"] = model.n_letters
        metrics["max_seq_len"] = model.max_len
    elif arch == "ccrclip":
        metrics["n_base_letters"] = model.n_letters
        metrics["max_seq_len"] = model.max_len
        metrics["grid_size"] = int(len(model.grid_seqs))

    for name in ("val", "test_seen", "holdout_unseen_pubs",
                 "holdout_seen_pubs"):
        arr, idx = load_set(name)
        true = slot_ids(idx, vocabs)
        pred = predict_triples(model, arch, arr, class_triples, device)
        if name.startswith("holdout"):
            bands = idx["nfd"].map(band_of)
            assert not bands.isna().any(), f"{name}: crop of a non-held type"
            metrics[name] = {
                "overall": leaf(pred, true),
                "by_band": {b: leaf(pred[m.to_numpy()], true[m.to_numpy()])
                            for b, m in ((b, bands == b)
                                         for b in sorted(bands.unique()))}}
        else:
            obs = idx["obsolete"].to_numpy(dtype=bool)
            metrics[name] = {
                "overall": leaf(pred, true),
                "obsolete_types": leaf(pred[obs], true[obs]),
                "modern_types": leaf(pred[~obs], true[~obs])}
        print(name, json.dumps(metrics[name]["overall"]), flush=True)

    out_path = os.path.join(RUN_DIR, f"recognizer_metrics_{model_name}.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
