"""Train one world model on DROID videos.

    python -m jepa_robotics.train --config configs/jepa.json --prep-dir $DROID_PREP --out runs/jepa-s0 --seed 0

Writes to --out: config.json, train_log.jsonl, val_log.jsonl (held-out losses every val_every steps),
ckpt/step<N>.pt at the milestones ({"model", "cfg", "step"}), ckpt/last.pt (full state for resuming) and
summary.json. Training resumes from ckpt/last.pt when it exists.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from jepa_robotics import data as D
from jepa_robotics.config import load_config
from jepa_robotics.model import WorldModel, init_from_dino


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lr_at(step, cfg):
    """Linear warmup, then cosine decay to min_lr."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, p)))


def param_groups(model, wd, enc_lr_mult=1.0, split_enc=False):
    """AdamW groups: no weight decay on biases, norms, positional embeddings and queries; the encoder gets its own
    groups when its learning rate is scaled or frozen at the start."""
    split = float(enc_lr_mult) != 1.0 or split_enc
    groups = {}
    for n, p in model.named_parameters():
        nd = p.ndim < 2 or n.endswith(".pos") or n.endswith(".cls") or "queries" in n
        enc = split and n.startswith("encoder.")
        groups.setdefault((nd, enc), []).append(p)
    return [{"params": ps, "weight_decay": 0.0 if nd else wd, "lr_mult": float(enc_lr_mult) if enc else 1.0, "enc": enc}
            for (nd, enc), ps in sorted(groups.items())]


def group_lr(lr, g, step, cfg):
    """Learning rate of one group: the encoder is frozen (lr 0) during the first enc_freeze_steps."""
    if g["enc"] and step < cfg["enc_freeze_steps"]:
        return 0.0
    return lr * g["lr_mult"]


def save_atomic(obj, path: Path):
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    torch.load(tmp, map_location="cpu", weights_only=False)  # readable before it replaces the previous copy
    if path.exists() and path.name == "last.pt":
        os.replace(path, path.with_name("prev.pt"))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="recipe file (configs/*.json)")
    ap.add_argument("--prep-dir", default=os.environ.get("DROID_PREP"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    over = {"prep_dir": a.prep_dir} | ({"seed": a.seed} if a.seed is not None else {})
    cfg = load_config(a.config, over)
    if (out / "config.json").exists():  # resuming: keep the saved config (it holds the command statistics)
        cfg = load_config(out / "config.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # Episodes: train split for training; fixed subsets of the held-out splits for monitoring losses only.
    sel = D.read_selection(cfg["selection"])
    tr_eps = [e for e in sel if e["split"] == "train"]
    rng = np.random.default_rng(12345)
    va_all = [e for e in sel if e["split"] == "val_traj"]
    te_all = [e for e in sel if e["split"] == "test_scene"]
    va_eps = [va_all[i] for i in sorted(rng.choice(len(va_all), min(400, len(va_all)), replace=False))]
    te_eps = [te_all[i] for i in sorted(rng.choice(len(te_all), min(200, len(te_all)), replace=False))]
    use_inv = cfg["inv_weight"] > 0
    train = D.EpisodeStore(cfg["prep_dir"], tr_eps, load_actions=use_inv)
    val = D.EpisodeStore(cfg["prep_dir"], va_eps, load_actions=use_inv)
    test = D.EpisodeStore(cfg["prep_dir"], te_eps, load_actions=use_inv)
    assert train.missing == 0, f"{train.missing} training episodes are not prepared"
    log(f"train {len(train)} episodes ({train.n_frames.sum()} frames), val {len(val)}, test {len(test)}")
    C, step_sz = cfg["context"], cfg["step"]
    if use_inv:  # standardise the commands with training-set statistics (saved in config.json)
        cfg["inv_norm"] = cfg.get("inv_norm") or D.action_norm_stats(train, step_sz)
        inv_mu = np.asarray(cfg["inv_norm"]["mean"], np.float32)
        inv_sd = np.asarray(cfg["inv_norm"]["std"], np.float32)

    def actions_for(store, eps, t0s):
        if not use_inv:
            return None, None
        act, ok = store.interval_actions(np.asarray(eps), np.asarray(t0s), C, step_sz)
        return torch.from_numpy((act - inv_mu) / inv_sd).to(device), torch.from_numpy(ok).to(device)

    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    model = WorldModel(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg["wd"], cfg["enc_lr_mult"], cfg["enc_freeze_steps"] > 0),
                            lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=device.type == "cuda")
    sampler = D.ClipSampler(train, cfg["batch"], C, step_sz, seed)
    step, last = 0, out / "ckpt" / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sampler.load_state_dict(s["sampler"])
        torch.set_rng_state(s["torch_rng"]); np.random.set_state(s["np_rng"]); random.setstate(s["py_rng"])
        if device.type == "cuda" and s["cuda_rng"] is not None:
            torch.cuda.set_rng_state(s["cuda_rng"])
        step = s["step"]
        log(f"resumed from {last} at step {step}")
    elif cfg["init_from"]:
        log("encoder initialised from", init_from_dino(model.encoder, cfg["init_from"], cfg["init_revision"]))
    if step == 0 and 0 in cfg["milestones"]:
        torch.save({"model": model.state_dict(), "cfg": cfg, "step": 0}, out / "ckpt" / "step0.pt")
    val_clips = D.fixed_clips(val, 512, C, step_sz, 777)
    test_clips = D.fixed_clips(test, 256, C, step_sz, 778)

    def evaluate_losses():
        model.eval()
        res = {}
        with torch.no_grad():
            for name, store, clips in (("val", val, val_clips), ("test", test, test_clips)):
                agg = {}
                for i in range(0, len(clips), 128):
                    ch = clips[i: i + 128]
                    x = D.decode([store.frame_bytes(e, t + k * step_sz) for e, t in ch for k in range(C + 1)], device)
                    x = x.view(len(ch), C + 1, *x.shape[1:])
                    act, ok = actions_for(store, [e for e, _ in ch], [t for _, t in ch])
                    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
                        o, _ = model.loss(x, act, ok)
                    for k, v in o.items():
                        agg[k] = agg.get(k, 0.0) + float(v) * len(x)
                res.update({f"{name}_{k}": v / len(clips) for k, v in agg.items()})
        model.train()
        return res

    def checkpoint():
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sampler": sampler.state_dict(),
                     "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(), "py_rng": random.getstate(),
                     "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                     "step": step, "cfg": cfg}, last)

    tlog, vlog = open(out / "train_log.jsonl", "a"), open(out / "val_log.jsonl", "a")
    if step == 0:
        vlog.write(json.dumps({"step": 0, **evaluate_losses()}) + "\n"); vlog.flush()
    milestones = set(cfg["milestones"]) | {cfg["steps"]}
    sampler.start()
    model.train()
    t_start = t_ckpt = time.time()
    while step < cfg["steps"]:
        blist, eps, t0s = sampler.next()
        x = D.decode(blist, device)
        x = x.view(cfg["batch"], C + 1, *x.shape[1:])
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = group_lr(lr, g, step, cfg)
        act, ok = actions_for(train, eps, t0s)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            o, _ = model.loss(x, act, ok)
        opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        step += 1
        if not torch.isfinite(o["loss"]):
            checkpoint()
            raise SystemExit("non-finite loss")
        if step % cfg["log_every"] == 0:
            row = {"step": step, "lr": lr, "grad_norm": float(gn), **{k: float(v.detach()) for k, v in o.items()}}
            tlog.write(json.dumps(row) + "\n"); tlog.flush()
        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            r = {"step": step, **evaluate_losses()}
            vlog.write(json.dumps(r) + "\n"); vlog.flush()
            log(json.dumps(r))
        if step in milestones:
            torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, out / "ckpt" / f"step{step}.pt")
        if time.time() - t_ckpt > cfg["ckpt_minutes"] * 60 or step == cfg["steps"]:
            checkpoint()
            t_ckpt = time.time()
    sampler.stop()
    (out / "summary.json").write_text(json.dumps({"steps": step, "seconds": time.time() - t_start,
                                                  "n_train_episodes": len(train)}, indent=1))


if __name__ == "__main__":
    main()
