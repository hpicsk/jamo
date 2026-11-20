"""KuroNet-style page-level character detector (sec:detection).

A U-Net (ResNet-18 encoder, skip-connected decoder to stride DET_STRIDE)
predicts a character-center heatmap plus per-center size and sub-cell offset
— the center-point decode of Zhou et al. 2019. The penalty-reduced focal loss
on Gaussian-splatted centers and the radius formula come from CornerNet (Law &
Deng 2018) and are used verbatim; the L1 loss weights 1 / 0.1 / 1 and the
center-and-size heads are the center-point paper's. sec:detection cites
CornerNet, which has a peer-reviewed record where the center-point paper has
none, and describes the center and size heads rather than attributing them.
Class-agnostic, one "character" class, as in
KuroNet's detection stage. Ground truth is every annotated 필사본 character
except the 3 category="junk" labels (single_letter entries are visible
characters and stay in). Trains on the publication-disjoint train pages; the
operating threshold is the F1-maximizing point on the val pages; the
reported number is F1 at IoU IOU_THRESH on the test pages at that threshold
(sec:detection). No comparison against the provider's reference model is made.
Its weights were trained on this corpus, which shares publications with these
test pages.

Run from the repository root:  python src/train/train_detector.py {cuda:0|cuda:1}
Writes RUN_DIR/detector.pt + detector_metrics.json.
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
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.config import (CHAR_TABLE, RUN_DIR, PAGE_DIR, PAGE_SIDE, DET_STRIDE,
                    DET_BATCH_SIZE, RUN_SEED, EPOCHS, LR, WEIGHT_DECAY,
                    IOU_THRESH)

# The operating threshold of sec:detection is selected on the validation pages
# by sweeping the detector's own score. CHOSEN: the grid spans the score range
# between the two ends at which F1 is zero by construction -- every detection
# kept, and none -- at a step finer than the third decimal the paper prints.
SCORE_GRID = (0.05, 0.96, 0.01)
# Below this a decode is an unfilled top-k slot rather than a detection, so it
# enters neither the sweep nor the reported counts.
SCORE_FLOOR = 0.01

S = PAGE_SIDE // DET_STRIDE  # heatmap side
# CHOSEN, each the published value of the method it implements, used verbatim
# and not swept: CornerNet's Gaussian radius criterion and its penalty-reduced
# focal loss exponents (Law and Deng, cited in sec:detection), and the
# center-point detector's heatmap bias initialization and size-loss weight.
GAUSS_MIN_OVERLAP = 0.7
FOCAL_ALPHA = 2
FOCAL_BETA = 4
HEAT_BIAS_INIT = -2.19
SIZE_LOSS_WEIGHT = 0.1
# Peaks decoded per page. Not a tuned value: it exceeds the densest page
# (880 characters), so no page loses a detection to the cap.
DECODE_TOPK = 1000


def gaussian_radius(h, w, min_overlap=GAUSS_MIN_OVERLAP):
    """Official CornerNet radius (used verbatim by CenterNet)."""
    a1, b1 = 1, h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return max(0, int(min(r1, r2, r3)))


def load_boxes():
    """page -> (N, 4) float32 [x, y, w, h] in original page coordinates."""
    df = pd.read_parquet(CHAR_TABLE,
                         columns=["media", "category", "page",
                                  "x", "y", "w", "h"])
    ms = df[(df["media"] == "필사본") & (df["category"] != "junk")]
    cols = ms[["x", "y", "w", "h"]].to_numpy(dtype=np.float32)
    out = {}
    for page, grp in ms.groupby("page", observed=True).indices.items():
        out[str(page)] = cols[grp]
    return out


class PageSet(torch.utils.data.Dataset):
    def __init__(self, arr, index, boxes, train):
        self.arr = arr
        self.index = index.reset_index(drop=True)
        self.boxes = boxes
        self.train = train

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        row = self.index.iloc[i]
        x = torch.from_numpy(np.asarray(self.arr[row["mmap_row"]],
                                        dtype=np.float32))
        x = (1.0 - x / 255.0).unsqueeze(0)
        if not self.train:
            return x, i
        b = self.boxes[row["page"]] * (row["scale"] / DET_STRIDE)
        heat = np.zeros((S, S), dtype=np.float32)
        wh = np.zeros((2, S, S), dtype=np.float32)
        off = np.zeros((2, S, S), dtype=np.float32)
        mask = np.zeros((S, S), dtype=np.float32)
        for bx, by, bw, bh in b:
            cx, cy = bx + bw / 2, by + bh / 2
            # some raw boxes overhang the page edge (crop_to_canvas clamps
            # for the same reason); clamp centers into the heatmap
            ci = min(max(int(cx), 0), S - 1)
            cj = min(max(int(cy), 0), S - 1)
            r = gaussian_radius(math.ceil(bh), math.ceil(bw))
            sigma = (2 * r + 1) / 6
            x0, x1 = max(ci - r, 0), min(ci + r + 1, S)
            y0, y1 = max(cj - r, 0), min(cj + r + 1, S)
            gy, gx = np.ogrid[y0 - cj: y1 - cj, x0 - ci: x1 - ci]
            g = np.exp(-(gx * gx + gy * gy) / (2 * sigma * sigma))
            np.maximum(heat[y0:y1, x0:x1], g, out=heat[y0:y1, x0:x1])
            heat[cj, ci] = 1.0
            wh[:, cj, ci] = bw, bh
            off[:, cj, ci] = cx - ci, cy - cj
            mask[cj, ci] = 1.0
        return (x, torch.from_numpy(heat)[None], torch.from_numpy(wh),
                torch.from_numpy(off), torch.from_numpy(mask))


def up_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNetDet(nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.u3, self.u2, self.u1 = (up_block(512 + 256, 256),
                                     up_block(256 + 128, 128),
                                     up_block(128 + 64, 64))
        self.heat = nn.Conv2d(64, 1, 1)
        self.heat.bias.data.fill_(HEAT_BIAS_INIT)
        self.wh = nn.Conv2d(64, 2, 1)
        self.off = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        f1 = self.l1(self.stem(x))                    # s4, 64
        f2 = self.l2(f1)                              # s8, 128
        f3 = self.l3(f2)                              # s16, 256
        f4 = self.l4(f3)                              # s32, 512
        u = lambda t, size: F.interpolate(t, size=size, mode="nearest")
        d3 = self.u3(torch.cat([u(f4, f3.shape[2:]), f3], 1))
        d2 = self.u2(torch.cat([u(d3, f2.shape[2:]), f2], 1))
        d1 = self.u1(torch.cat([u(d2, f1.shape[2:]), f1], 1))
        return self.heat(d1), self.wh(d1), self.off(d1)


def focal_loss(logits, gt):
    """CornerNet penalty-reduced pixelwise focal loss (FOCAL_ALPHA, FOCAL_BETA)."""
    p = torch.sigmoid(logits.float())
    pos = gt.eq(1.0)
    pos_loss = -((1 - p) ** FOCAL_ALPHA * torch.log(p.clamp(min=1e-6)))[pos].sum()
    neg_loss = -((1 - gt) ** FOCAL_BETA * p ** FOCAL_ALPHA
                 * torch.log((1 - p).clamp(min=1e-6)))[~pos].sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


@torch.no_grad()
def decode_page(heat, wh, off, k=DECODE_TOPK):
    """Top-k peak decode (3x3 max-pool NMS); k exceeds the densest page
    (max 880 chars). Returns (k, 5) [score, x, y, w, h] in heatmap units."""
    p = torch.sigmoid(heat.float())
    keep = (F.max_pool2d(p, 3, stride=1, padding=1) == p).float()
    scores, idx = (p * keep).flatten(1).topk(k)
    cj, ci = idx // S, idx % S
    b = torch.arange(len(heat), device=heat.device)[:, None]
    ox, oy = off[b, 0, cj, ci], off[b, 1, cj, ci]
    bw, bh = wh[b, 0, cj, ci], wh[b, 1, cj, ci]
    cx, cy = ci + ox, cj + oy
    return torch.stack([scores, cx - bw / 2, cy - bh / 2, bw, bh], -1)


def match_dets(dets, gt, iou_thr=IOU_THRESH):
    """Greedy score-descending IoU matching. Returns per-detection matched
    flags; dets already score-sorted by decode_page's topk."""
    matched = np.zeros(len(dets), dtype=bool)
    if not len(gt):
        return matched
    gx0, gy0 = gt[:, 0], gt[:, 1]
    gx1, gy1 = gt[:, 0] + gt[:, 2], gt[:, 1] + gt[:, 3]
    garea = gt[:, 2] * gt[:, 3]
    free = np.ones(len(gt), dtype=bool)
    for i, (_, x, y, w, h) in enumerate(dets):
        ix = np.minimum(gx1, x + w) - np.maximum(gx0, x)
        iy = np.minimum(gy1, y + h) - np.maximum(gy0, y)
        inter = np.clip(ix, 0, None) * np.clip(iy, 0, None)
        iou = inter / (garea + w * h - inter + 1e-9)
        iou[~free] = 0.0
        j = int(iou.argmax())
        # PASCAL VOC requires the overlap to exceed the threshold, not to reach
        # it. The 1e-9 guard above puts a true ratio of exactly iou_thr below
        # it, so >= and > select the same matches at this threshold.
        if iou[j] >= iou_thr:
            matched[i] = True
            free[j] = False
    return matched


@torch.no_grad()
def evaluate(model, arr, index, boxes, device):
    """Fixed-match PR sweep: each detection's matched flag is decided once
    at full recall (standard PR-curve construction), then F1(t) counts
    detections with score >= t."""
    model.eval()
    dl = torch.utils.data.DataLoader(
        PageSet(arr, index, boxes, train=False), batch_size=DET_BATCH_SIZE,
        num_workers=6, pin_memory=True)
    all_scores, all_matched, n_gt = [], [], 0
    for x, rows in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heat, wh, off = model(x)
        dets = decode_page(heat, wh, off).float().cpu().numpy()
        for d, i in zip(dets, rows.tolist()):
            row = index.iloc[i]
            gt = boxes[row["page"]] * (row["scale"] / DET_STRIDE)
            d = d[d[:, 0] > SCORE_FLOOR]
            all_scores.append(d[:, 0])
            all_matched.append(match_dets(d, gt))
            n_gt += len(gt)
    scores = np.concatenate(all_scores)
    matched = np.concatenate(all_matched)
    best = None
    for t in np.arange(*SCORE_GRID):
        keep = scores >= t
        tp = int(matched[keep].sum())
        fp = int(keep.sum()) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, n_gt)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if best is None or f1 > best["f1"]:
            best = {"threshold": round(float(t), 2), "f1": f1,
                    "precision": prec, "recall": rec}
    return best, scores, matched, n_gt


def f1_at(scores, matched, n_gt, t):
    keep = scores >= t
    tp = int(matched[keep].sum())
    prec = tp / max(1, int(keep.sum()))
    rec = tp / max(1, n_gt)
    return {"threshold": t, "f1": 2 * prec * rec / max(1e-9, prec + rec),
            "precision": prec, "recall": rec}


def main():
    assert len(sys.argv) == 2, "usage: train_detector.py {cuda:0|cuda:1}"
    device = sys.argv[1]
    torch.manual_seed(RUN_SEED)
    os.makedirs(RUN_DIR, exist_ok=True)

    arr = np.load(os.path.join(PAGE_DIR, "pages.npy"), mmap_mode="r")
    index = pd.read_parquet(os.path.join(PAGE_DIR, "pages_index.parquet"))
    assert len(arr) == len(index), "pages memmap/index length mismatch"
    index["mmap_row"] = np.arange(len(index))
    index["page"] = index["page"].astype(str)
    boxes = load_boxes()

    model = UNetDet().to(device)
    train_idx = index[index["split"] == "train"]
    dl = torch.utils.data.DataLoader(
        PageSet(arr, train_idx, boxes, train=True),
        batch_size=DET_BATCH_SIZE, shuffle=True, num_workers=8,
        pin_memory=True, drop_last=True, persistent_workers=True,
        generator=torch.Generator().manual_seed(RUN_SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS * len(dl))

    for epoch in range(EPOCHS):
        model.train()
        t0, running = time.time(), 0.0
        for x, heat_gt, wh_gt, off_gt, mask in dl:
            x = x.to(device, non_blocking=True)
            heat_gt = heat_gt.to(device, non_blocking=True)
            wh_gt = wh_gt.to(device, non_blocking=True)
            off_gt = off_gt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                heat, wh, off = model(x)
                m = mask.unsqueeze(1)
                n = mask.sum().clamp(min=1)
                loss = (focal_loss(heat, heat_gt)
                        + SIZE_LOSS_WEIGHT * (F.l1_loss(wh * m, wh_gt * m,
                                           reduction="sum") / n)
                        + (F.l1_loss(off * m, off_gt * m,
                                     reduction="sum") / n))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        print(f"epoch {epoch + 1}/{EPOCHS} loss={running / len(dl):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), os.path.join(RUN_DIR, "detector.pt"))

    best_val, *_ = evaluate(model, arr, index[index["split"] == "val"],
                            boxes, device)
    print("val", json.dumps(best_val), flush=True)
    _, scores, matched, n_gt = evaluate(
        model, arr, index[index["split"] == "test"], boxes, device)
    test = f1_at(scores, matched, n_gt, best_val["threshold"])
    print("test", json.dumps(test), flush=True)

    metrics = {"model": "unet_centernet", "seed": RUN_SEED, "epochs": EPOCHS,
               "batch_size": DET_BATCH_SIZE, "lr": LR,
               "weight_decay": WEIGHT_DECAY, "page_side": PAGE_SIDE,
               "stride": DET_STRIDE, "iou_threshold": IOU_THRESH,
               "train_pages": int(len(train_idx)),
               "val": best_val, "test": test}
    out_path = os.path.join(RUN_DIR, "detector_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
