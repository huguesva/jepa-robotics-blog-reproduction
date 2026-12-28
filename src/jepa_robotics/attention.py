"""How much of the encoder's CLS attention falls on moving pixels.

    python -m jepa_robotics.attention dump  --ckpt RUN/ckpt/step30000.pt --selection data/kitchen.jsonl.gz
    python -m jepa_robotics.attention score --dump RUN/attention_step30000.npz --selection data/kitchen.jsonl.gz

dump   CLS-to-patch attention of every layer and head on the first 120 frames of each panel episode
       (explicit fp32 softmax, stored as float16 arrays (frames, layers, heads, patches)).
score  For each frame, a pixel is moving if its 3x3-blurred grey value changes by more than 0.08 within 2 kept
       frames (0.27 s) before or after. Per 16x16 patch we compute the moving and static coverage. The density of a
       region is the attention mass it receives divided by its area (uniform attention has density 1), using the
       head mean of the last four layers, averaged over frames. The contrast is log2(moving / static density).
       Part of any contrast is a fixed spatial habit (the arm usually enters from the top of the image). We
       remove it by subtracting the contrast obtained with the run's average attention map over all other panel
       episodes (leave-one-episode-out): corrected = contrast - habit. Writes RUN/attention_step30000.json.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch

from jepa_robotics import data as D
from jepa_robotics.model import load_model

MAX_FRAMES, N_LAST, THR, LAG, MIN_AREA, TOK = 120, 4, 0.08, 2, 0.005, 16


def panel_store(selection, prep_dir):
    return D.EpisodeStore(prep_dir, [e for e in D.read_selection(selection) if e.get("panel")])


@torch.no_grad()
def dump(model, store, device, bs=128):
    out = {}
    for e in range(len(store)):
        n = min(int(store.n_frames[e]), MAX_FRAMES)
        maps = [model.encoder(store.frames(e, range(i, min(n, i + bs)), device).float(), return_attn=True)["cls_attn"]
                .half().cpu() for i in range(0, n, bs)]
        out[store.episodes[e]["uuid"]] = torch.cat(maps).numpy()  # (n, layers, heads, patches)
    return out


def _blur3(g):
    p = np.pad(g, [(0, 0), (1, 1), (1, 1)], mode="edge")
    H, W = g.shape[-2:]
    return sum(p[..., i:i + H, j:j + W] for i in range(3) for j in range(3)) / 9.0


def motion_coverage(store, e, n):
    """(n, 2, patches) fraction of each patch that is moving / static in frames 0..n-1."""
    from torchvision.io import decode_jpeg
    img = np.stack([decode_jpeg(store.frame_bytes(e, t)).float().numpy() / 255.0 for t in range(n)])
    g = _blur3((0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]).astype(np.float32))
    idx = np.arange(n)
    moving = np.maximum(np.abs(g - g[np.clip(idx - LAG, 0, n - 1)]), np.abs(g[np.clip(idx + LAG, 0, n - 1)] - g)) > THR
    H, W = moving.shape[1:]

    def cov(m):
        return m.reshape(n, H // TOK, TOK, W // TOK, TOK).mean((2, 4)).reshape(n, -1).astype(np.float32)
    return np.stack([cov(moving), cov(~moving)], 1)


def _rows(a):
    return a / np.clip(a.sum(-1, keepdims=True), 1e-12, None)


def contrast(attn, cov):
    """log2(moving / static density) of attention (n, L, H, N) against coverage (n, 2, N), or None."""
    a = _rows(attn)
    area = cov.sum(-1) / a.shape[-1]
    d = np.einsum("nlhk,nrk->nlhr", a, cov) / np.clip(area, 1e-12, None)[:, None, None, :]
    d[np.broadcast_to((area < MIN_AREA)[:, None, None, :], d.shape)] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without moving pixels give empty means
        prim = np.nanmean(d[:, -N_LAST:].mean(2), axis=1)  # head mean, then mean over the last layers
        mv, st = (float(np.nanmean(prim[:, i])) if np.isfinite(prim[:, i]).any() else None for i in (0, 1))
    return float(np.log2(mv / st)) if mv and st else None


def score(maps, store):
    """Per episode: contrast, habit (leave-one-out average map) and corrected contrast."""
    idx = {e["uuid"]: i for i, e in enumerate(store.episodes)}
    attn, cov = {}, {}
    for u, a in maps.items():
        n = min(len(a), int(store.n_frames[idx[u]]), MAX_FRAMES)
        attn[u], cov[u] = a[:n].astype(np.float32), motion_coverage(store, idx[u], n)
    sums = {u: _rows(a).sum(0) for u, a in attn.items()}
    total, count = sum(sums.values()), sum(len(a) for a in attn.values())
    out = {}
    for u, a in attn.items():
        habit_map = (total - sums[u]) / (count - len(a))
        c, h = contrast(a, cov[u]), contrast(np.broadcast_to(habit_map, a.shape), cov[u])
        out[u] = {"scene": store.episodes[idx[u]]["scene_key"], "contrast": c, "habit": h,
                  "corrected": None if c is None or h is None else c - h}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dump", "score"))
    ap.add_argument("--ckpt", help="dump: checkpoint")
    ap.add_argument("--dump", help="score: attention file written by dump")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--prep-dir", default=os.environ.get("DROID_PREP"))
    ap.add_argument("--device", default="cpu", help="dump: cpu reproduces the published maps exactly; cuda is faster")
    a = ap.parse_args()
    store = panel_store(a.selection, a.prep_dir)
    if a.cmd == "dump":
        device = torch.device(a.device)
        ckpt = Path(a.ckpt)
        model, _ = load_model(ckpt, device)
        dest = ckpt.parent.parent / f"attention_{ckpt.stem}.npz"
        np.savez_compressed(dest, **dump(model, store, device))
        print("wrote", dest)
    else:
        with np.load(a.dump) as z:
            maps = {u: z[u] for u in z.files}
        res = score(maps, store)
        dest = Path(a.dump).with_suffix(".json")
        dest.write_text(json.dumps(res, indent=1))
        print("wrote", dest)


if __name__ == "__main__":
    main()
