"""Download the selected DROID episodes and write compact frame files.

    python -m jepa_robotics.prepare --selection data/kitchen.jsonl.gz --raw-dir $DROID_RAW --out $DROID_PREP

For each episode, the exterior-camera MP4 and trajectory.h5 of the DROID raw release (1.0.1) are downloaded from
the public bucket and verified (md5). Every second frame is kept (the MP4s hold one frame per 15 Hz control step,
so this gives 7.5 Hz), resized to 256x144 with area interpolation (no crop) and JPEG-encoded (quality 90).
Output <out>/<uuid>.npz: jpeg (concatenated bytes), offsets, src_idx (source frame of each kept frame), n_src and
every numeric trajectory.h5 dataset whose first axis has the episode length, stored as h5/<path>.
Episodes can be split over jobs with --shard k --n-shards N.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import multiprocessing as mp
import os
import time
import urllib.parse
from pathlib import Path

import numpy as np
from PIL import Image

from jepa_robotics.data import read_selection

BUCKET = "https://storage.googleapis.com/gresearch/"
PREFIX = "robotics/droid_raw/1.0.1/"
WIDTH, HEIGHT, QUALITY, SRC_HZ, HZ = 256, 144, 90, 15.0, 7.5


def fetch(obj: dict, dest: Path):
    """Download one bucket object unless a copy of the right size exists; verify its md5."""
    if dest.exists() and dest.stat().st_size == obj["size"]:
        return
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = BUCKET + urllib.parse.quote(obj["name"], safe="/")
    for attempt in range(6):
        tmp = dest.with_name(f".{dest.name}.part.{os.getpid()}")
        try:
            r = requests.get(url, stream=True, timeout=300)
            r.raise_for_status()
            md5 = hashlib.md5()
            with open(tmp, "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
                    md5.update(b)
            if base64.b64encode(md5.digest()).decode() != obj["md5"]:
                raise IOError(f"md5 mismatch for {url}")
            os.replace(tmp, dest)
            return
        except (requests.RequestException, IOError) as e:
            tmp.unlink(missing_ok=True)
            print(f"retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(min(5 * 2 ** attempt, 120))
    raise RuntimeError(f"failed to download {url}")


def h5_arrays(path: Path, lengths: set):
    import h5py
    out = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.dtype.kind in "fiub" and obj.shape[0] in lengths:
            out["h5/" + name] = obj[()]
    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return out


def process(args):
    e, raw_dir, out_dir = args
    out = Path(out_dir) / f"{e['uuid']}.npz"
    if out.exists():
        return e["uuid"], "cached"
    import av
    mp4 = Path(raw_dir) / e["mp4"]["name"][len(PREFIX):]
    h5 = Path(raw_dir) / e["h5"]["name"][len(PREFIX):]
    fetch(e["mp4"], mp4)
    fetch(e["h5"], h5)
    stride = round(SRC_HZ / HZ)
    blobs, offsets, src_idx, n = [], [0], [], 0
    with av.open(str(mp4)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        for fr in c.decode(st):
            if n % stride == 0:
                try:
                    arr = fr.reformat(width=WIDTH, height=HEIGHT, format="rgb24", interpolation="AREA").to_ndarray()
                except (TypeError, ValueError, AttributeError):
                    arr = np.asarray(fr.to_image().resize((WIDTH, HEIGHT), Image.BOX))
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG", quality=QUALITY)
                blobs.append(buf.getvalue())
                offsets.append(offsets[-1] + len(blobs[-1]))
                src_idx.append(n)
            n += 1
    tmp = out.with_name(f".{e['uuid']}.{os.getpid()}.tmp.npz")
    np.savez(tmp, jpeg=np.frombuffer(b"".join(blobs), np.uint8), offsets=np.asarray(offsets, np.int64),
             src_idx=np.asarray(src_idx, np.int64), n_src=np.int64(n), **h5_arrays(h5, {e["traj_len"], n}))
    os.replace(tmp, out)
    return e["uuid"], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--raw-dir", default=os.environ.get("DROID_RAW"))
    ap.add_argument("--out", default=os.environ.get("DROID_PREP"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    eps = [e for i, e in enumerate(read_selection(a.selection)) if i % a.n_shards == a.shard]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for k, (uuid, status) in enumerate(pool.imap_unordered(process, [(e, a.raw_dir, a.out) for e in eps])):
            if k % 100 == 0:
                print(f"{k + 1}/{len(eps)} {uuid} {status}", flush=True)
    print(json.dumps({"episodes": len(eps), "out": a.out}))


if __name__ == "__main__":
    main()
