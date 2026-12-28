#!/usr/bin/env bash
# Every experiment of the post, in order. Each training run takes 45 to 90 minutes on one GPU; on a cluster, submit
# the body of each loop iteration as its own job. Run from the repository root with DROID_RAW and DROID_PREP set.
set -euo pipefail
: "${DROID_RAW:?set DROID_RAW (raw DROID downloads)}" "${DROID_PREP:?set DROID_PREP (prepared frames)}"
# Training seeds of the published runs
SEEDS="0 1 2 3 4"
VAE_SEEDS="0 1 2 4 5"
INVERSE_SEEDS="0 1 3 4 5"

# Data
python -m jepa_robotics.prepare --selection data/kitchen.jsonl.gz
python -m jepa_robotics.prepare --selection data/droid.jsonl.gz

# Sections 1 and 2: six recipes trained from scratch on one kitchen
for recipe in jepa vae jepa_reconstruction jepa_inverse jepa_masking jepa_masking_inverse; do
  case $recipe in vae) seeds=$VAE_SEEDS ;; jepa_inverse) seeds=$INVERSE_SEEDS ;; *) seeds=$SEEDS ;; esac
  for seed in $seeds; do
    R=runs/$recipe/seed$seed
    python -m jepa_robotics.train --config configs/$recipe.json --out $R --seed $seed
    python -m jepa_robotics.attention dump  --ckpt $R/ckpt/step30000.pt --selection data/kitchen.jsonl.gz
    python -m jepa_robotics.attention score --dump $R/attention_step30000.npz --selection data/kitchen.jsonl.gz
    python -m jepa_robotics.probe kitchen --ckpt $R/ckpt/step30000.pt
  done
done

# Section 3: DINO fine-tuned with JEPA on all of DROID, evaluated before (step 0) and after fine-tuning
for seed in $SEEDS; do
  R=runs/dino_jepa/seed$seed
  python -m jepa_robotics.train --config configs/dino_jepa.json --out $R --seed $seed
  for step in step0 step30000; do
    python -m jepa_robotics.attention dump  --ckpt $R/ckpt/$step.pt --selection data/droid.jsonl.gz
    python -m jepa_robotics.attention score --dump $R/attention_$step.npz --selection data/droid.jsonl.gz
  done
  python -m jepa_robotics.probe droid --ckpt $R/ckpt/step0.pt $R/ckpt/step30000.pt
done

# Figures and the numbers quoted in the text
python -m jepa_robotics.figures collect --runs runs --results runs/results.json
python -m jepa_robotics.figures stats   --results runs/results.json
python -m jepa_robotics.figures plots   --results runs/results.json --out figures
python -m jepa_robotics.figures gifs    --runs runs --out figures
