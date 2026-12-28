"""Result plots, attention GIFs and the statistics quoted in the post.

    python -m jepa_robotics.figures collect --runs runs --results results/blog_results.json
    python -m jepa_robotics.figures stats   --results results/blog_results.json
    python -m jepa_robotics.figures plots   --results results/blog_results.json --out figures
    python -m jepa_robotics.figures gifs    --runs runs --out figures

Runs are expected under runs/<recipe>/seed<k>/ (see README).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

KITCHEN = [("jepa", "JEPA"), ("vae", "VAE"), ("jepa_reconstruction", "JEPA + reconstruction term"),
           ("jepa_inverse", "JEPA + inverse dynamics term"), ("jepa_masking", "JEPA + context masking"),
           ("jepa_masking_inverse", "JEPA + context masking\n+ inverse dynamics term")]
KITCHEN_SCENE = "RPL|AHG kitchen floor 1|1656877278"
# Training seeds of the published runs.
SEEDS = (0, 1, 2, 3, 4)
RECIPE_SEEDS = {"vae": (0, 1, 2, 4, 5), "jepa_inverse": (0, 1, 3, 4, 5)}


# ---------------------------------------------------------------- collect

def _median(attn_json, scene=None):
    v = [e["corrected"] for e in json.loads(Path(attn_json).read_text()).values()
         if (scene is None or e["scene"] == scene) and e["corrected"] is not None and np.isfinite(e["corrected"])]
    return float(np.median(v))


def collect(runs: Path):
    res = {"kitchen": {}, "dino": {"pretrained": [], "jepa": []}}
    for recipe, _ in KITCHEN:
        res["kitchen"][recipe] = []
        for s in RECIPE_SEEDS.get(recipe, SEEDS):
            r = runs / recipe / f"seed{s}"
            p = json.loads((r / "probe_kitchen.json").read_text())
            attn = _median(r / "attention_step30000.json", KITCHEN_SCENE)
            res["kitchen"][recipe].append({"seed": s, "attention": attn,
                                           "object": p["object"], "gripper": p["gripper"]})
    for s in SEEDS:
        r = runs / "dino_jepa" / f"seed{s}"
        for tag, step in (("pretrained", "step0"), ("jepa", "step30000")):
            probe = json.loads((r / f"probe_droid_{step}.json").read_text())
            res["dino"][tag].append({"seed": s, "attention": _median(r / f"attention_{step}.json"),
                                     "gripper_3d": probe["gripper_3d"]})
    return res


# ---------------------------------------------------------------- statistics quoted in the post

def stats(res):
    K = res["kitchen"]
    lines = ["| recipe | attention | object R2 | gripper R2 |", "|---|---|---|---|"]
    for recipe, name in KITCHEN:
        rows = K[recipe]
        ms = {m: (np.mean([r[m] for r in rows]), np.std([r[m] for r in rows], ddof=1))
              for m in ("attention", "object", "gripper")}
        lines.append(f"| {name.replace(chr(10), ' ')} | " + " | ".join(f"{m:+.2f} ± {s:.2f}" for m, s in ms.values())
                     + " |")
    lines += ["", "Seed pairs in which a recipe beats JEPA:", ""]
    jepa = K["jepa"]
    for recipe, name in KITCHEN[1:]:
        rows = K[recipe]
        pairs = {m: f"{sum(a[m] > b[m] for a in rows for b in jepa)}/{len(rows) * len(jepa)}"
                 for m in ("object", "gripper")}
        lines.append(f"- {name.replace(chr(10), ' ')}: object {pairs['object']}, gripper {pairs['gripper']}")
    D = res["dino"]
    lines += ["", "DINO fine-tuning (mean over seeds):", ""]
    for tag in ("pretrained", "jepa"):
        lines.append(f"- {tag}: attention {np.mean([r['attention'] for r in D[tag]]):+.2f}, "
                     f"3D gripper R2 {np.mean([r['gripper_3d'] for r in D[tag]]):.2f}")
    drop = [a["gripper_3d"] < b["gripper_3d"] for a, b in zip(D["jepa"], D["pretrained"])]
    lines.append(f"- gripper readout lower after fine-tuning in {sum(drop)}/{len(drop)} seeds")
    return "\n".join(lines)


# ---------------------------------------------------------------- dot plots

INK, INK2, GRID, BAND = "#1f1f1f", "#6f6f6f", "#e6e6e6", "#f5f5f4"
ORANGE, BLUE, GREY = "#f06a28", "#2f7fd8", "#8a8a8a"
XA, XO, XG, XG3 = (-2.2, 1.5), (-0.12, 0.62), (-0.16, 0.9), (0.0, 0.62)


def plots(res, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory as blend
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": "#c8c8c8",
                         "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 10,
                         "axes.titlesize": 11.5})
    rng = np.random.default_rng(3)
    out.mkdir(parents=True, exist_ok=True)

    def panel(a, title, sub, xlim, ticks, n):
        a.set_xlim(*xlim); a.set_xticks(ticks); a.set_ylim(-0.6, n - 0.4)
        for y in range(0, n, 2):
            a.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, lw=0)
        a.grid(axis="x", color=GRID, lw=0.8, zorder=0.5); a.set_axisbelow(True)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(length=0, pad=4)
        a.set_title(title, loc="left", fontweight="bold", color=INK, pad=22)
        a.text(0, 1.015, sub, transform=a.transAxes, fontsize=9.3, color=INK2, va="bottom")

    def row(a, y, vals, color, fmt):
        vals = np.asarray(vals, float)
        m, sd = vals.mean(), (vals.std(ddof=1) if vals.size > 1 else 0.0)
        if sd > 0:
            a.plot([m - sd, m + sd], [y, y], color=color, alpha=0.22, lw=9, solid_capstyle="round", zorder=1)
        jit = rng.uniform(-0.17, 0.17, vals.size)
        a.scatter(vals, y + jit, s=40, color=color, edgecolor="white", lw=0.9, alpha=0.95, zorder=3)
        a.plot([m, m], [y - 0.3, y + 0.3], color=INK, lw=2.4, solid_capstyle="round", zorder=4)
        a.text(1.03, y, fmt.format(m).replace("-", "\u2212"), transform=blend(a.transAxes, a.transData), ha="left",
               va="center", fontsize=10, fontweight="bold", color=INK, clip_on=False)

    def attn_axis(a):
        a.axvline(0, color="#9a9a9a", lw=1.0, zorder=0.8)
        tr = blend(a.transData, a.transAxes)
        a.annotate("\u2190 background", xy=(-0.1, 0), xycoords=tr, xytext=(0, -24), textcoords="offset points",
                   fontsize=9, color=INK2, ha="right", va="top")
        a.annotate("moving \u2192", xy=(0.1, 0), xycoords=tr, xytext=(0, -24), textcoords="offset points",
                   fontsize=9, color=INK2, ha="left", va="top")

    def save(fig, name, height, left):
        fig.subplots_adjust(left=left, right=0.955, top=1 - 0.78 / height, bottom=0.62 / height)
        fig.savefig(out / name, dpi=200, facecolor="white")
        plt.close(fig)

    def kitchen(recipes, name, height, left):
        n = len(recipes)
        fig, ax = plt.subplots(1, 3, figsize=(10.2, height), sharey=True, gridspec_kw={"wspace": 0.3})
        panel(ax[0], "Attention on moving pixels", "log\u2082 moving vs static, habit removed", XA, [-2, -1, 0, 1], n)
        panel(ax[1], "Object position R\u00b2", "held-out kitchen episodes", XO, [0, 0.2, 0.4, 0.6], n)
        panel(ax[2], "Gripper position R\u00b2", "held-out kitchen episodes", XG, [0, 0.2, 0.4, 0.6, 0.8], n)
        for i, (recipe, _) in enumerate(recipes):
            rows = res["kitchen"][recipe]
            color = ORANGE if recipe == "jepa" else GREY if recipe == "vae" else BLUE
            metrics = ((ax[0], "attention", "{:+.1f}"), (ax[1], "object", "{:.2f}"), (ax[2], "gripper", "{:.2f}"))
            for a, m, fmt in metrics:
                row(a, n - 1 - i, [r[m] for r in rows], color, fmt)
        ax[0].set_yticks(range(n)); ax[0].set_yticklabels([nm for _, nm in recipes][::-1], fontsize=10.5)
        attn_axis(ax[0])
        save(fig, name, height, left)

    kitchen(KITCHEN, "results-kitchen.png", 4.9, 0.25)
    kitchen(KITCHEN[:2], "results-jepa-vae.png", 2.35, 0.085)
    D = res["dino"]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 2.35), sharey=True, gridspec_kw={"wspace": 0.22})
    panel(ax[0], "Attention on moving pixels", "log\u2082 moving vs static, habit removed", XA, [-2, -1, 0, 1], 2)
    panel(ax[1], "Gripper position R\u00b2", "3D position, held-out DROID sessions", XG3, [0, 0.2, 0.4, 0.6], 2)
    # The pretrained encoder is the same in every seed, so its attention is one value; the probe fits differ.
    row(ax[0], 1, [D["pretrained"][0]["attention"]], GREY, "{:+.1f}")
    row(ax[1], 1, [r["gripper_3d"] for r in D["pretrained"]], GREY, "{:.2f}")
    row(ax[0], 0, [r["attention"] for r in D["jepa"]], ORANGE, "{:+.1f}")
    row(ax[1], 0, [r["gripper_3d"] for r in D["jepa"]], ORANGE, "{:.2f}")
    ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["After JEPA fine-tuning", "Pretrained DINO"], fontsize=10.5)
    attn_axis(ax[0])
    save(fig, "results-dino.png", 2.35, 0.205)


# ---------------------------------------------------------------- attention GIFs

GIF_KITCHEN = ["RPL+32cba90c+2023-11-30-21h-03m-14s", "RPL+32cba90c+2023-11-30-21h-27m-32s",
               "RPL+32cba90c+2023-11-30-21h-31m-53s"]
GIF_DROID = ["AUTOLab+5d05c5aa+2023-10-14-18h-59m-38s", "AUTOLab+5d05c5aa+2023-10-15-20h-08m-01s",
             "AUTOLab+5d05c5aa+2023-11-17-22h-58m-23s"]
NF, TW, TH, VMAX = 75, 256, 144, 4.0


def density_frames(attn, n_last=4):
    """(n, L, H, N) -> (n, N) attention density relative to uniform (head mean of the last layers)."""
    a = attn[:, -n_last:].astype(np.float32)
    a = (a / np.clip(a.sum(-1, keepdims=True), 1e-12, None)).mean((1, 2))
    return a / np.clip(a.sum(-1, keepdims=True), 1e-12, None) * a.shape[-1]


def heat_tile(img, g, vmax=VMAX, alpha=0.6):
    from matplotlib import colormaps
    from PIL import Image
    up = np.array(Image.fromarray(g.astype(np.float32)).resize(img.shape[1::-1], Image.BILINEAR))
    heat = (colormaps["magma"](np.clip(up / vmax, 0, 1))[..., :3] * 255).astype(np.float32)
    return ((1 - alpha) * img + alpha * heat).astype(np.uint8)


def attention_gif(dest, uuids, store, columns, row_label):
    """columns: (title, attention file or None for the video). Rows are episodes, all synchronised."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    from torchvision.io import decode_jpeg
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 16)

    def wrap(text):
        lines, cur = [], ""
        for w in text.split(" "):
            t = (cur + " " + w).strip()
            if font.getlength(t) <= TW - 14 or not cur:
                cur = t
            else:
                lines.append(cur); cur = w
        return lines + [cur]
    heads = [wrap(c[0]) for c in columns]
    hh = 12 + 20 * max(len(h) for h in heads)
    idx = {e["uuid"]: i for i, e in enumerate(store.episodes)}
    imgs = {u: [decode_jpeg(store.frame_bytes(idx[u], t)).permute(1, 2, 0).numpy() for t in range(NF)] for u in uuids}
    att = {}
    for title, path in columns:
        if path is not None:
            with np.load(path) as z:
                for u in uuids:
                    att[u, title] = density_frames(z[u])[:NF]
    W, H = TW * len(columns), hh + len(uuids) * (24 + TH)
    frames = []
    for t in range(NF):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        for i, h in enumerate(heads):
            for j, line in enumerate(h):
                d.text((i * TW + 8, 8 + 20 * j), line, font=font, fill="black")
        for r, u in enumerate(uuids):
            top = hh + r * (24 + TH)
            d.text((8, top + 3), f"{row_label} {r + 1}", font=font, fill="#4b5563")
            for i, (title, path) in enumerate(columns):
                img = imgs[u][t]
                tile = img if path is None else heat_tile(img.astype(np.float32), att[u, title][t].reshape(9, 16))
                im.paste(Image.fromarray(tile), (i * TW, top + 24))
        frames.append(im)
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=130, loop=0)


def gifs(runs: Path, out: Path, prep_dir):
    from jepa_robotics.attention import panel_store
    out.mkdir(parents=True, exist_ok=True)
    k = lambda recipe, step="step30000": runs / recipe / "seed0" / f"attention_{step}.npz"  # noqa: E731
    store = panel_store("data/kitchen.jsonl.gz", prep_dir)
    row = "Held-out demonstration"
    attention_gif(out / "comparison-vae.gif", GIF_KITCHEN, store,
                  [("Video", None), ("JEPA", k("jepa")), ("VAE", k("vae"))], row)
    attention_gif(out / "recovery-losses.gif", GIF_KITCHEN, store,
                  [("Video", None), ("JEPA", k("jepa")), ("+ reconstruction term", k("jepa_reconstruction")),
                   ("+ inverse dynamics term", k("jepa_inverse"))], row)
    attention_gif(out / "recovery-masking.gif", GIF_KITCHEN, store,
                  [("Video", None), ("JEPA", k("jepa")), ("+ context masking", k("jepa_masking")),
                   ("+ context masking + inverse dynamics term", k("jepa_masking_inverse"))], row)
    store = panel_store("data/droid.jsonl.gz", prep_dir)
    attention_gif(out / "dino-warmstart.gif", GIF_DROID, store,
                  [("Video", None), ("Pretrained DINO", k("dino_jepa", "step0")),
                   ("After JEPA fine-tuning", k("dino_jepa"))], "Held-out session")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("collect", "stats", "plots", "gifs"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--results", type=Path, default=Path("results/blog_results.json"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--prep-dir", default=os.environ.get("DROID_PREP"))
    a = ap.parse_args()
    if a.cmd == "collect":
        a.results.parent.mkdir(parents=True, exist_ok=True)
        a.results.write_text(json.dumps(collect(a.runs), indent=1))
    elif a.cmd == "stats":
        print(stats(json.loads(a.results.read_text())))
    elif a.cmd == "plots":
        plots(json.loads(a.results.read_text()), a.out)
    else:
        gifs(a.runs, a.out, a.prep_dir)


if __name__ == "__main__":
    main()
