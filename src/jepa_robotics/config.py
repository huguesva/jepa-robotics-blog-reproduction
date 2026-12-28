"""Training configuration. A recipe file (configs/*.json) lists only the values that differ from DEFAULTS."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = dict(
    # objective
    objective="jepa",       # "jepa" or "vae"
    sigreg_weight=0.09,     # lambda_SIG (JEPA only)
    rec_weight=0.0,         # lambda_rec: reconstruction term
    inv_weight=0.0,         # lambda_inv: inverse dynamics term
    mask_ratio=0.0,         # fraction of patches hidden from the context frames
    vae_beta=1.0,           # KL weight of the VAE
    # architecture
    size="tiny",            # encoder: "tiny" (ViT-Ti/16) or "small" (ViT-S/16)
    emb_dim=192, proj_hidden=2048, pred_dim=384, pred_depth=6, pred_heads=6,
    dec_dim=256, dec_depth=4, dec_heads=4, dec_tokens=0, inv_hidden=512,
    init_from=None,         # "dino-vits16": initialise the encoder from DINO ViT-S/16
    init_revision="",
    # data
    selection=None,         # episode list (data/*.jsonl.gz)
    prep_dir=None,          # prepared episodes (prepare.py)
    context=3, step=2,      # 3 context frames, lag of 2 kept frames (0.27 s at 7.5 Hz)
    # optimisation
    batch=256, steps=30000, lr=3e-4, min_lr=1e-6, wd=0.05, warmup=2000, betas=(0.9, 0.95), clip=1.0,
    enc_lr_mult=1.0, enc_freeze_steps=0, seed=0,
    # logging and checkpoints
    log_every=50, val_every=2000, ckpt_minutes=20, milestones=[2000, 10000, 30000],
)


def load_config(*sources) -> dict:
    """DEFAULTS updated by each source in turn (a JSON file path or a dict)."""
    cfg = dict(DEFAULTS)
    for s in sources:
        d = json.loads(Path(s).read_text()) if isinstance(s, (str, Path)) else s
        unknown = set(d) - set(DEFAULTS) - {"inv_norm"}
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        cfg.update(d)
    return cfg
