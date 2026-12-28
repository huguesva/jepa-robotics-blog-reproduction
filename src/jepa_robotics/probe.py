"""What the frozen patch tokens of frame t still encode, read out with an attentive probe.

    python -m jepa_robotics.probe kitchen --ckpt RUN/ckpt/step30000.pt     ->  RUN/probe_kitchen.json
    python -m jepa_robotics.probe droid   --ckpt RUN/ckpt/step30000.pt     ->  RUN/probe_droid_step30000.json

The probe (AttnProbe) is one learned query cross-attending over the patch tokens, followed by a small MLP. Targets
are standardised with training statistics; the training epoch is chosen on 20% of the training episodes; R^2 is
computed on held-out data.

kitchen  The 114 held-out kitchen-panel episodes with an object track (data/object_tracks.npz). One joint probe
         predicts the object position (u, v), the object displacement to t + 0.27 s and the gripper image position
         (u, v). 5-fold episode cross-validation (folds stratified by lab), two probe seeds. Reported: R^2 on the
         training kitchen (lab RPL) for frames where the object is more than 32 px away from the gripper, so that its
         position is not the robot's position.
droid    Gripper position on held-out DROID sessions: one joint probe predicts the 3D camera-frame position, the
         image position and the opening, fitted on 1500 training episodes. Reported: mean R^2 of the 3D position on
         held-out sessions of known scenes (val_kind "session"). The probe seed is the training seed of the run.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from jepa_robotics import data as D
from jepa_robotics.model import load_model

W, H, STEP = 256, 144, 2
AC = dict(device_type="cuda", dtype=torch.bfloat16)


class AttnProbe(torch.nn.Module):
    def __init__(self, d_in, n_tok, n_out, d=256):
        super().__init__()
        self.inp = torch.nn.Sequential(torch.nn.LayerNorm(d_in), torch.nn.Linear(d_in, d))
        self.pos = torch.nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        self.q = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = torch.nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, d), torch.nn.GELU(),
                                        torch.nn.Linear(d, n_out))

    def forward(self, t):
        h = self.inp(t) + self.pos
        o, _ = self.attn(self.q.expand(len(h), -1, -1), h, h, need_weights=False)
        return self.head(o[:, 0])


@torch.no_grad()
def tokens(model, store, frames, device, bs=256):
    """Final patch tokens (len(frames), patches, width) of each (episode, t) frame, float16 on the CPU."""
    out = []
    for i in range(0, len(frames), bs):
        x = D.decode([store.frame_bytes(e, t) for e, t in frames[i: i + bs]], device)
        with torch.autocast(**AC, enabled=device.type == "cuda"):
            out.append(model.encoder(x)["tokens"].to(torch.float16).cpu())
    return torch.cat(out)


def masked_r2(Y, P, M, min_n=0):
    Y, P, M = (np.asarray(a, np.float64) for a in (Y, P, M))
    n = M.sum(0)
    mu = (Y * M).sum(0) / np.maximum(n, 1)
    r = 1 - (((Y - P) ** 2) * M).sum(0) / np.maximum((((Y - mu) ** 2) * M).sum(0), 1e-12)
    return np.where(n >= min_n, r, np.nan)


def fit_probe(T, Y, M, ep, fit_rows, seed, device, epochs=40, bs=256, global_perm=False, val_min_n=0):
    """Fit AttnProbe on rows fit_rows of (T, Y, M) and return a predictor: token tensor -> predictions in original
    units. Targets are standardised; the epoch is chosen on 20% of the episodes of fit_rows (rng seed; rng 0 and the
    global torch generator for the batch order when global_perm), by the mean R^2 over targets with at least
    val_min_n valid frames."""
    Yt, Mt = torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(M, dtype=torch.float32)
    mu = (Yt[fit_rows] * Mt[fit_rows]).sum(0) / Mt[fit_rows].sum(0).clamp_min(1)
    sd = (((Yt[fit_rows] - mu) ** 2 * Mt[fit_rows]).sum(0) / Mt[fit_rows].sum(0).clamp_min(1)).sqrt() + 1e-6
    Ys = (Yt - mu) / sd
    va_seed = 0 if global_perm else seed
    ueps = np.unique(ep[fit_rows])
    va_eps = set(np.random.default_rng(va_seed).choice(ueps, max(1, len(ueps) // 5), replace=False).tolist())
    is_va = np.array([e in va_eps for e in ep[fit_rows]])
    tr, va = fit_rows[~is_va], fit_rows[is_va]
    torch.manual_seed(seed)
    net = AttnProbe(T.shape[-1], T.shape[1], Y.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * ((len(tr) + bs - 1) // bs))
    ac = dict(**AC, enabled=device.type == "cuda")

    def predict(Tx):
        net.eval()
        with torch.no_grad(), torch.autocast(**ac):
            P = torch.cat([net(Tx[i: i + 2048].to(device).float()).float().cpu() for i in range(0, len(Tx), 2048)])
        net.train()
        return P

    g = None if global_perm else torch.Generator().manual_seed(seed)
    best, state = -np.inf, None
    for _ in range(epochs):
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), bs):
            idx = torch.as_tensor(perm[i: i + bs])
            with torch.autocast(**ac):
                P = net(T[idx].to(device).float()).float()
            m = Mt[idx].to(device)
            loss = (((P - Ys[idx].to(device)) ** 2) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        r = masked_r2(Ys[va].numpy(), predict(T[torch.as_tensor(va)]).numpy(), Mt[va].numpy(), val_min_n)
        s = float(np.nanmean(r)) if np.isfinite(r).any() else -1e9
        if s > best:
            best, state = s, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return lambda Tx: (predict(Tx) * sd + mu).numpy()


# ---------------------------------------------------------------- kitchen: object and gripper position

def kitchen_panel(selection, tracks_path, prep_dir, t0=8, stride=2, min_px=20):
    """Frames, targets Y (obj_u, obj_v, obj_du, obj_dv, ee_u, ee_v), validity M, episode index, lab and 'away'."""
    tracks = np.load(tracks_path)
    sel = [e for e in D.read_selection(selection) if e.get("panel") and f"{e['uuid']}/centroid" in tracks]
    store = D.EpisodeStore(prep_dir, sel, load_state=True)
    assert store.missing == 0
    frames, pos, okp, disp, okd = [], [], [], [], []
    for e, rec in enumerate(store.episodes):
        c, area = tracks[f"{rec['uuid']}/centroid"].astype(np.float64), tracks[f"{rec['uuid']}/area"]
        n = min(len(c), int(store.n_frames[e]))
        ts = np.arange(t0, n - STEP, stride)
        ok = area >= min_px
        pos.append(c[ts]); okp.append(ok[ts]); disp.append(c[ts + STEP] - c[ts]); okd.append(ok[ts] & ok[ts + STEP])
        frames += [(e, int(t)) for t in ts]
    pos, okp, disp, okd = (np.concatenate(v) for v in (pos, okp, disp, okd))
    L = D.robot_labels(store, frames)
    ee = L["ee_uv"].astype(np.float64)
    ee_in = np.isfinite(ee).all(1) & ((ee >= 0) & (ee <= 1)).all(1)
    Y = np.concatenate([pos, disp, np.nan_to_num(ee)], 1)
    M = np.stack([okp, okp, okd, okd, ee_in, ee_in], 1).astype(np.float32)
    Y = np.where(M > 0, Y, 0.0)
    away = okp & ee_in & (np.hypot((pos[:, 0] - ee[:, 0]) * W, (pos[:, 1] - ee[:, 1]) * H) > 32.0)
    labs = np.array([store.episodes[e]["lab"] for e in L["ep"]])
    return store, frames, Y, M, L["ep"], labs, away


def kitchen_folds(store, k=5):
    """Episode -> fold, stratified by lab, from a fixed permutation of the sorted uuids."""
    rng = np.random.default_rng(0)
    labs = [e["lab"] for e in store.episodes]
    out = {}
    for g in sorted(set(labs)):
        us = sorted(e["uuid"] for e, gg in zip(store.episodes, labs) if gg == g)
        for i, j in enumerate(rng.permutation(len(us))):
            out[us[j]] = i % k
    return np.array([out[e["uuid"]] for e in store.episodes])


def probe_kitchen(model, panel, device, seeds=(0, 1), k=5, lab="RPL"):
    store, frames, Y, M, ep, labs, away = panel
    T = tokens(model, store, frames, device)
    fold = kitchen_folds(store, k)[ep]
    rows = (labs == lab) & away
    res = {}
    for ps in seeds:
        P = np.zeros_like(Y)
        for f in range(k):
            predict = fit_probe(T, Y, M, ep, np.nonzero(fold != f)[0], 1000 * ps + f, device, val_min_n=20)
            te = np.nonzero(fold == f)[0]
            P[te] = predict(T[torch.as_tensor(te)])
        r = masked_r2(Y[rows], P[rows], M[rows], min_n=20)
        res[str(ps)] = {"object": float(r[:2].mean()), "gripper": float(r[4:].mean())}
    return {"object": float(np.mean([v["object"] for v in res.values()])),
            "gripper": float(np.mean([v["gripper"] for v in res.values()])), "per_probe_seed": res}


# ---------------------------------------------------------------- DROID: 3D gripper position

def droid_frames(store, context=3, stride=4, max_frames=32):
    fr = []
    for e in range(len(store)):
        ts = np.arange((context - 1) * STEP, store.n_frames[e] - STEP, stride)
        if len(ts) > max_frames:
            ts = ts[np.linspace(0, len(ts) - 1, max_frames).astype(int)]
        fr += [(e, int(t)) for t in ts]
    return fr[::2]  # tokens of every second frame


def droid_targets(store, frames):
    L = D.robot_labels(store, frames)
    grip = np.stack([store.state[e]["gripper"][t, :1] for e, t in frames])
    Y = np.concatenate([L["ee_cam"], L["ee_uv"], grip], 1)
    inside = ((L["ee_uv"] >= 0) & (L["ee_uv"] <= 1)).all(1)  # the gripper must be in view
    return Y, np.repeat(inside[:, None], Y.shape[1], 1).astype(np.float32), L["ep"]


def probe_droid(model, seed, selection, prep_dir, device, n_train=1500):
    sel = D.read_selection(selection)
    tr_all = [e for e in sel if e["split"] == "train"]
    pick = sorted(np.random.default_rng(4242).choice(len(tr_all), min(n_train, len(tr_all)), replace=False))
    tr_store = D.EpisodeStore(prep_dir, [tr_all[i] for i in pick], load_state=True)
    te_store = D.EpisodeStore(prep_dir, [e for e in sel if e["split"] == "val_traj"], load_state=True)
    tr_frames, te_frames = droid_frames(tr_store), droid_frames(te_store)
    Ttr, Tte = tokens(model, tr_store, tr_frames, device), tokens(model, te_store, te_frames, device)
    Ytr, Mtr, eptr = droid_targets(tr_store, tr_frames)
    Yte, Mte, _ = droid_targets(te_store, te_frames)
    predict = fit_probe(Ttr, Ytr, Mtr, eptr, np.arange(len(Ytr)), seed, device, bs=512, global_perm=True)
    session = np.array([te_store.episodes[e].get("val_kind") == "session" for e, _ in te_frames])
    P = predict(Tte)
    r = masked_r2(Yte[session], P[session], Mte[session])
    return {"gripper_3d": float(r[:3].mean()), "r2": dict(zip(["x", "y", "z", "u", "v", "opening"], r.tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=("kitchen", "droid"))
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--selection", default=None, help="default: data/kitchen.jsonl.gz or data/droid.jsonl.gz")
    ap.add_argument("--tracks", default="data/object_tracks.npz")
    ap.add_argument("--prep-dir", default=os.environ.get("DROID_PREP"))
    ap.add_argument("--device", default=None,
                    help="default: cpu for kitchen and cuda for droid, the devices used for the published values")
    a = ap.parse_args()
    device = torch.device(a.device or ("cpu" if a.panel == "kitchen" else "cuda"))
    selection = a.selection or f"data/{a.panel}.jsonl.gz"
    panel = kitchen_panel(selection, a.tracks, a.prep_dir) if a.panel == "kitchen" else None
    for c in map(Path, a.ckpt):
        model, s = load_model(c, device)
        if a.panel == "kitchen":
            res, dest = probe_kitchen(model, panel, device), c.parent.parent / "probe_kitchen.json"
        else:
            res = probe_droid(model, int(s["cfg"]["seed"]), selection, a.prep_dir, device)
            dest = c.parent.parent / f"probe_droid_{c.stem}.json"
        dest.write_text(json.dumps({"ckpt": str(c), **res}, indent=1))
        print(dest, json.dumps(res))


if __name__ == "__main__":
    main()
