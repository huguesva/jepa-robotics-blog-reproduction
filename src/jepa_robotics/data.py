"""DROID episodes in memory, clip sampling and robot-state labels.

Prepared episodes (see prepare.py) are single .npz files holding the JPEG bytes of every kept frame
(256x144, 7.5 Hz) and the trajectory.h5 arrays. A store keeps the JPEG bytes of all its episodes in one
array; frames are decoded on the GPU when available.

A training clip holds C context frames and one target frame spaced by `step` kept frames:
t0, t0 + step, ..., t0 + C * step. With step 2 the prediction lag is 0.27 s.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch

STATE_KEYS = {
    "cartesian": "h5/observation/robot_state/cartesian_position",
    "gripper": "h5/observation/robot_state/gripper_position",
}
# Recorded commands (15 Hz rows): Cartesian velocity (6) and gripper position (1). Row t is issued after
# observation t. Only the inverse dynamics term uses them.
ACTION_KEYS = (("h5/action/cartesian_velocity", 6), ("h5/action/gripper_position", 1))
SKIP_KEY = "h5/observation/timestamp/skip_action"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
# DROID does not ship camera intrinsics; we use the nominal ZED 2 focal length at 1280x720.
ZED2_F_720 = 530.0


def read_selection(path, splits=None):
    """Episode records (one JSON object per line, optionally gzipped), sorted by uuid."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        sel = [json.loads(line) for line in f]
    if splits is not None:
        sel = [e for e in sel if e["split"] in splits]
    return sorted(sel, key=lambda e: e["uuid"])


def euler_xyz_to_rmat(e):
    """Extrinsic x-y-z Euler angles to a rotation matrix, as DROID stores camera poses."""
    a, b, c = e
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def ee_in_camera(p_base, extrinsics):
    """(n, 3) robot-base points to the camera frame (x right, y down, z forward)."""
    R, t = euler_xyz_to_rmat(extrinsics[3:6]), np.asarray(extrinsics[:3])
    return (np.asarray(p_base, np.float64) - t) @ R


def project_uv(p_cam, img_w=256, img_h=144, f720=ZED2_F_720):
    """Pinhole projection with nominal intrinsics, in [0, 1] image units (u right, v down)."""
    s = img_w / 1280.0
    z = np.maximum(p_cam[:, 2], 1e-3)
    u = (f720 * s * p_cam[:, 0] / z + img_w / 2) / img_w
    v = (f720 * s * p_cam[:, 1] / z + img_h / 2) / img_h
    return np.stack([u, v], 1)


def _load_actions(z, n_kept):
    """Cumulative sums of the command rows, so that interval means are O(1)."""
    nsrc = int(z["n_src"])
    src = z["src_idx"][:n_kept].astype(np.int64)
    cols = []
    for key, d in ACTION_KEYS:
        if key not in z.files:
            return {"cs": None, "src": src}
        cols.append(np.asarray(z[key], np.float64).reshape(len(z[key]), -1)[:, :d])
    L = min(len(c) for c in cols)
    if abs(L - nsrc) > 3:  # video and trajectory are not index-aligned
        return {"cs": None, "src": src}
    A = np.concatenate([c[:L] for c in cols], 1)
    bad = ~np.isfinite(A).all(1)
    if SKIP_KEY in z.files:
        sk = np.asarray(z[SKIP_KEY]).astype(bool).reshape(-1)[:L]
        bad[: len(sk)] |= sk
    A[bad] = 0.0
    cs = np.concatenate([np.zeros((1, A.shape[1])), np.cumsum(A, 0)])
    bad_cs = np.concatenate([[0], np.cumsum(bad.astype(np.int64))])
    return {"cs": cs, "bad_cs": bad_cs, "src": src}


class EpisodeStore:
    """JPEG bytes of a list of episodes, with optional robot state (probes) and commands (inverse term)."""

    def __init__(self, prep_dir, episodes, load_state=False, load_actions=False, threads=16):
        prep_dir = Path(prep_dir)
        eps = [e for e in episodes if (prep_dir / f"{e['uuid']}.npz").exists()]
        self.missing = len(episodes) - len(eps)

        def load(e):
            with np.load(prep_dir / f"{e['uuid']}.npz") as z:
                jp, off = z["jpeg"], z["offsets"]
                n = len(off) - 1
                st = {}
                if load_actions:
                    st["act"] = _load_actions(z, n)
                if load_state:
                    src, nsrc = z["src_idx"][:n], int(z["n_src"])
                    for k, key in STATE_KEYS.items():
                        if key in z.files:
                            a = z[key]
                            if abs(a.shape[0] - nsrc) <= 3:  # one video frame per control step
                                idx = np.minimum(src, a.shape[0] - 1)
                            else:  # proportional alignment
                                idx = np.minimum((src * a.shape[0] / max(1, nsrc)).astype(int), a.shape[0] - 1)
                            st[k] = a[idx].astype(np.float32).reshape(n, -1)
                return np.array(jp), np.array(off), st

        with cf.ThreadPoolExecutor(threads) as ex:
            loaded = list(ex.map(load, eps))
        self.episodes = eps
        self.jpeg = np.empty(sum(len(jp) for jp, _, _ in loaded), np.uint8)
        self.ep_frame0 = np.zeros(len(eps) + 1, np.int64)
        offs, pos = [], 0
        for i, (jp, off, _) in enumerate(loaded):
            self.jpeg[pos: pos + len(jp)] = jp
            offs.append(off[:-1] + pos)
            pos += len(jp)
            self.ep_frame0[i + 1] = self.ep_frame0[i] + len(off) - 1
        offs.append(np.array([pos]))
        self.offsets = np.concatenate(offs)
        self.n_frames = np.diff(self.ep_frame0)
        self.state = [st for _, _, st in loaded]

    def __len__(self):
        return len(self.episodes)

    def frame_bytes(self, ep: int, t: int) -> torch.Tensor:
        g = self.ep_frame0[ep] + t
        return torch.from_numpy(self.jpeg[self.offsets[g]: self.offsets[g + 1]])

    def frames(self, ep: int, ts, device) -> torch.Tensor:
        return decode([self.frame_bytes(ep, t) for t in ts], device)

    def interval_actions(self, eps, t0s, n_steps: int, step: int):
        """Mean recorded command over each transition t0 + k*step -> t0 + (k+1)*step of a clip.
        Returns (B, n_steps, 7) and a validity mask (B, n_steps)."""
        out = np.zeros((len(eps), n_steps, 7), np.float32)
        ok = np.zeros((len(eps), n_steps), bool)
        for i, (e, t0) in enumerate(zip(eps, t0s)):
            a = self.state[e].get("act")
            if a is None or a["cs"] is None:
                continue
            src = a["src"]
            for k in range(n_steps):
                r0, r1 = int(src[t0 + k * step]), int(src[t0 + (k + 1) * step])
                if r1 <= r0 or r1 > len(a["cs"]) - 1 or a["bad_cs"][r1] - a["bad_cs"][r0] > 0:
                    continue
                out[i, k] = (a["cs"][r1] - a["cs"][r0]) / (r1 - r0)
                ok[i, k] = True
        return out, ok


def action_norm_stats(store, step: int):
    """Mean and std of the interval-mean commands over all valid transitions of the store (training set)."""
    vals = []
    for e in range(len(store)):
        n = int(store.n_frames[e])
        if n <= step:
            continue
        t0 = np.arange(0, n - step)
        a, ok = store.interval_actions(np.full(len(t0), e), t0, 1, step)
        vals.append(a[ok[:, 0], 0])
    V = np.concatenate(vals) if vals else np.zeros((0, 7), np.float32)
    return {"mean": V.mean(0).tolist(), "std": (V.std(0) + 1e-6).tolist()}


def robot_labels(store, frames):
    """Gripper (end-effector) position of each (episode, t) frame: camera frame (m) and image position."""
    ep = np.array([e for e, _ in frames])
    t = np.array([t for _, t in frames])
    cam = np.zeros((len(frames), 3))
    for e in set(ep.tolist()):
        m = ep == e
        cam[m] = ee_in_camera(store.state[e]["cartesian"][t[m], :3], store.episodes[e]["extrinsics"])
    return {"ep": ep, "ee_cam": cam.astype(np.float32), "ee_uv": project_uv(cam).astype(np.float32)}


def decode(byte_list, device):
    """JPEG bytes to a float (N, 3, H, W) tensor with ImageNet normalisation."""
    from torchvision.io import decode_jpeg
    if device.type == "cuda":
        imgs = decode_jpeg(byte_list, device=device)
    else:
        imgs = [decode_jpeg(b) for b in byte_list]
    x = torch.stack(imgs).float()
    return (x - MEAN.to(x.device)) / STD.to(x.device)


class ClipSampler:
    """Background thread producing training batches. Each batch holds `batch` distinct episodes, drawn without
    replacement with probability proportional to their number of valid clip starts; the start is uniform."""

    def __init__(self, store: EpisodeStore, batch: int, context: int, step: int, seed: int, prefetch: int = 6):
        self.store, self.batch, self.C, self.step = store, batch, context, step
        valid = np.maximum(store.n_frames - context * step, 0)
        self.eligible = np.nonzero(valid > 0)[0]
        assert batch <= len(self.eligible), "every batch needs distinct episodes"
        w = valid[self.eligible].astype(np.float64)
        self.weights = torch.from_numpy(w / w.sum())
        self.valid = valid
        self.gen = torch.Generator().manual_seed(seed)
        self.q = queue.Queue(prefetch)
        self._stop = False
        self._lock = threading.Lock()
        self.thread = None
        self.error = None

    def state_dict(self):
        with self._lock:
            return {"gen": self.gen.get_state()}

    def load_state_dict(self, s):
        self.gen.set_state(s["gen"])

    def sample(self):
        with self._lock:
            ei = torch.multinomial(self.weights, self.batch, replacement=False, generator=self.gen).numpy()
            u = torch.rand(self.batch, generator=self.gen).numpy()
        eps = self.eligible[ei]
        t0 = np.floor(u * self.valid[eps]).astype(np.int64)
        blist = [self.store.frame_bytes(e, t + k * self.step) for e, t in zip(eps, t0) for k in range(self.C + 1)]
        return blist, eps, t0

    def _run(self):
        try:
            while not self._stop:
                item = self.sample()
                while not self._stop:
                    try:
                        self.q.put(item, timeout=1)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # surfaced by next()
            self.error = e

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def next(self):
        while True:
            try:
                return self.q.get(timeout=5)
            except queue.Empty:
                if self.error is not None:
                    raise RuntimeError("clip sampler failed") from self.error

    def stop(self):
        self._stop = True
        if self.thread is not None:
            self.thread.join(timeout=5)


def fixed_clips(store: EpisodeStore, n: int, context: int, step: int, seed: int):
    """Deterministic (episode, t0) clips for validation losses."""
    rng = np.random.default_rng(seed)
    valid = np.maximum(store.n_frames - context * step, 0)
    elig = np.nonzero(valid > 0)[0]
    eps = rng.choice(elig, size=min(n, len(elig)), replace=False)
    t0 = (rng.random(len(eps)) * valid[eps]).astype(np.int64)
    return list(zip(eps.tolist(), t0.tolist()))
