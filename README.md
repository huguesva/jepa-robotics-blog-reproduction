# JEPA's Bias Toward the Background, and How to Counter It

Code for the blog post [JEPA's Bias Toward the Background, and How to Counter It](https://huguesva.github.io/blog/2026/jepa-robotics/).

We train small world models on robot videos from [DROID](https://droid-dataset.github.io/) and ask two questions:
where does the encoder look, and how much does it know about the manipulated object and the gripper? A plain JEPA
mostly looks at the static background. Adding a reconstruction term or an inverse dynamics term moves its attention
back to the arm and the objects.

## Install

```bash
pip install -e .
python -m unittest discover -s tests      # a few seconds on CPU
```

Tested with Python 3.11 and torch 2.10.

## Redraw the figures

`results/blog_results.json` holds the numbers of every run in the post, so the figures can be redrawn without
training:

```bash
python -m jepa_robotics.figures plots --results results/blog_results.json --out figures
python -m jepa_robotics.figures stats --results results/blog_results.json    # numbers quoted in the text
```

## Recipes

Each file in `configs/` is one training recipe. It lists only what differs from the defaults in
`src/jepa_robotics/config.py`.

| Config | Model | Post |
|---|---|---|
| `jepa` | temporal JEPA: predicts the embedding of a future frame from three context frames | Sections 1 and 2 |
| `vae` | variational autoencoder with the same encoder | Section 1 |
| `jepa_reconstruction` | JEPA + reconstruction term | Section 2 |
| `jepa_inverse` | JEPA + inverse dynamics term (predicts the robot command from consecutive embeddings) | Section 2 |
| `jepa_masking` | JEPA with half of the context patches hidden | Section 2 |
| `jepa_masking_inverse` | context masking + inverse dynamics term | Section 2 |
| `dino_jepa` | pretrained DINO ViT-S/16 fine-tuned with JEPA on all of DROID | Section 3 |

## Train from scratch

**1. Prepare the data.** The lists in `data/` name the DROID 1.0.1 episodes we use. `prepare.py` downloads them and
writes small frames (256x144 at 7.5 Hz):

```bash
export DROID_RAW=/path/to/droid_raw      # downloads: 12 GB for the kitchen, 130 GB in total
export DROID_PREP=/path/to/droid_prep    # prepared frames: 3 GB for the kitchen, 30 GB in total
python -m jepa_robotics.prepare --selection data/kitchen.jsonl.gz    # Sections 1 and 2
python -m jepa_robotics.prepare --selection data/droid.jsonl.gz      # Section 3
```

**2. Train and evaluate one run** (about an hour on one B200 GPU):

```bash
R=runs/jepa/seed0
python -m jepa_robotics.train --config configs/jepa.json --out $R --seed 0
python -m jepa_robotics.attention dump  --ckpt $R/ckpt/step30000.pt --selection data/kitchen.jsonl.gz
python -m jepa_robotics.attention score --dump $R/attention_step30000.npz --selection data/kitchen.jsonl.gz
python -m jepa_robotics.probe kitchen --ckpt $R/ckpt/step30000.pt
```

`attention` measures how much more the encoder attends to moving pixels than to static ones, and `probe` measures
how well the object and gripper positions can be read from the frozen features. The docstrings of `attention.py` and
`probe.py` give the exact definitions. We ran these evaluations on CPU, the default; another device changes the probe
R² by about 0.05.

**3. Run everything.** `scripts/reproduce.sh` trains and evaluates every run of the post, then collects the results
and draws the figures. On a cluster, submit each run as its own job.

## Data files

- `kitchen.jsonl.gz`: 384 training demonstrations from one kitchen and the held-out episodes used for evaluation.
- `droid.jsonl.gz`: about 9,000 training demonstrations from all of DROID, with held-out episodes.
- `object_tracks.npz`: the position of the manipulated object in 114 held-out kitchen episodes, segmented with
  Grounding DINO and SAM 2.1 and checked by eye.

## Citation

```bibtex
@misc{vanassel2026background,
  author = {Van Assel, Hugues},
  title  = {{JEPA}'s Bias Toward the Background, and How to Counter It},
  year   = {2026},
  url    = {https://huguesva.github.io/blog/2026/jepa-robotics/},
  note   = {Blog post}
}
```

## License

The code is released under the [MIT License](LICENSE). The DROID data, the DINO weights and the segmentation models
keep their own licenses. Trained checkpoints are not distributed.
