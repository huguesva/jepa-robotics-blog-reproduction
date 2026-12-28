"""ViT frame encoder, causal latent predictor and the training objectives.

Every frame is encoded independently; the projector maps the CLS token to the embedding z (dimension 192).

JEPA  a causal transformer predicts z_{k+1} from z_0..z_k (teacher forcing over the clip);
      loss = mean ||zhat_{k+1} - z_{k+1}||^2 + sigreg_weight * SIGReg(z).
      Targets receive gradients (no stop-gradient, no EMA encoder), as in LeWorldModel.
Optional terms on top of JEPA:
      rec_weight   a pixel decoder reconstructs x_{k+1} from zhat_{k+1} and x_k from z_k (MSE on normalised pixels);
      inv_weight   an MLP predicts the standardised mean command between consecutive frames from (z_k, z_{k+1});
      mask_ratio   the context frames are encoded from a random subset of patches (the same subset for every frame
                   of a clip); targets, SIGReg and the inverse head use the full frames.
VAE   the projector outputs a diagonal Gaussian posterior and the decoder reconstructs the current frame from a sample;
      loss = per-pixel negative ELBO. z is the posterior mean. The predictor is built but unused, so that every
      recipe shares one parameter layout and initialisation.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"tiny": (192, 12, 3), "small": (384, 12, 6)}  # (width, depth, heads)
IMG_HW, PATCH = (144, 256), 16


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, return_attn=False, causal=False):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = None
        if return_attn:  # explicit fp32 softmax, used to read attention maps
            s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
            if causal:
                s = s.masked_fill(torch.ones(N, N, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
            a = s.softmax(-1)
            o = (a @ v.float()).to(v.dtype)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(o.transpose(1, 2).reshape(B, N, D)), a


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x, return_attn=False, causal=False):
        y, a = self.attn(self.norm1(x), return_attn, causal)
        x = x + y
        return x + self.mlp(self.norm2(x)), a


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class ViT(nn.Module):
    def __init__(self, img_hw=IMG_HW, patch=PATCH, dim=192, depth=12, heads=3):
        super().__init__()
        self.grid = (img_hw[0] // patch, img_hw[1] // patch)
        self.n_patches = self.grid[0] * self.grid[1]
        self.patch, self.dim = patch, dim
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.n_patches, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.apply(_init)

    def forward(self, x, return_attn=False, keep=None):
        """x (M, 3, H, W). keep: optional (M, K) indices of the visible patches (context masking).
        With return_attn, cls_attn (M, layers, heads, patches) holds the CLS-query attention over patches."""
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        if keep is not None:
            vis = torch.gather(x[:, 1:], 1, keep[..., None].expand(-1, -1, x.shape[-1]))
            x = torch.cat([x[:, :1], vis], 1)
        cls_attn = []
        for b in self.blocks:
            x, a = b(x, return_attn)
            if return_attn:
                cls_attn.append(a[:, :, 0, 1:])
        x = self.norm(x)
        out = {"cls": x[:, 0], "tokens": x[:, 1:]}
        if return_attn:
            out["cls_attn"] = torch.stack(cls_attn, 1)
        return out


class MLPHead(nn.Module):
    """Linear -> BatchNorm1d -> GELU -> Linear, applied to the last axis."""

    def __init__(self, din, dhid, dout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, dhid), nn.BatchNorm1d(dhid), nn.GELU(), nn.Linear(dhid, dout))

    def forward(self, x):
        return self.net(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)


@contextlib.contextmanager
def frozen_bn_stats(module):
    """Train-mode BatchNorm still normalises with batch statistics but leaves its running statistics unchanged."""
    bns = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [(b.momentum, b.num_batches_tracked.clone()) for b in bns]
    for b in bns:
        b.momentum = 0.0
    try:
        yield
    finally:
        for b, (mom, nbt) in zip(bns, saved):
            b.momentum = mom
            b.num_batches_tracked.copy_(nbt)


class CausalPredictor(nn.Module):
    def __init__(self, emb_dim, dim, depth, heads, max_len):
        super().__init__()
        self.inp = nn.Linear(emb_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.out = nn.Linear(dim, emb_dim)
        self.apply(_init)

    def forward(self, z):  # (B, T, E) -> (B, T, E); output k predicts frame k+1 from frames <= k
        x = self.inp(z) + self.pos[:, : z.shape[1]]
        for b in self.blocks:
            x, _ = b(x, causal=True)
        return self.out(self.norm(x))


class PixelDecoder(nn.Module):
    """Transformer decoder from an embedding to normalised pixels. The embedding is layer-normalised and added to
    learned per-patch queries (tokens=0), or mapped to `tokens` conditioning tokens prepended to the queries."""

    def __init__(self, emb_dim, grid, patch=PATCH, dim=256, depth=4, heads=4, tokens=0):
        super().__init__()
        self.grid, self.patch, self.tokens = grid, patch, int(tokens)
        n = grid[0] * grid[1]
        self.cond_norm = nn.LayerNorm(emb_dim, elementwise_affine=False, eps=1e-6)
        self.inp = nn.Linear(emb_dim, dim * max(1, self.tokens))
        if self.tokens:
            self.cond_pos = nn.Parameter(torch.zeros(1, self.tokens, dim))
            nn.init.trunc_normal_(self.cond_pos, std=0.02)
        self.queries = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.out = nn.Linear(dim, patch * patch * 3)
        self.apply(_init)

    def forward(self, z):  # (M, E) -> (M, 3, H, W)
        M = len(z)
        if self.tokens:
            c = self.inp(self.cond_norm(z)).view(M, self.tokens, -1) + self.cond_pos
            x = torch.cat([c, self.queries.expand(M, -1, -1).to(c.dtype)], 1)
        else:
            x = self.queries + self.inp(self.cond_norm(z))[:, None]
        for b in self.blocks:
            x, _ = b(x)
        p = self.out(self.norm(x[:, self.tokens:]))
        gh, gw = self.grid
        p = p.view(M, gh, gw, self.patch, self.patch, 3).permute(0, 5, 1, 3, 2, 4)
        return p.reshape(M, 3, gh * self.patch, gw * self.patch)


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regulariser (LeJEPA): the Epps-Pulley statistic of random 1D projections against a
    standard Gaussian (trapezoid rule on [0, 3]). proj: (T, B, D); averaged over directions and time steps."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", w * window)

    def forward(self, proj):
        proj = proj.float()
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A / A.norm(dim=0)
        xt = (proj @ A).unsqueeze(-1) * self.t
        err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()


class WorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        assert cfg["objective"] in ("jepa", "vae"), cfg["objective"]
        self.vae = cfg["objective"] == "vae"
        dim, depth, heads = SIZES[cfg["size"]]
        E = self.E = cfg["emb_dim"]
        self.encoder = ViT(IMG_HW, PATCH, dim, depth, heads)
        self.projector = MLPHead(dim, cfg["proj_hidden"], 2 * E if self.vae else E)
        self.predictor = CausalPredictor(E, cfg["pred_dim"], cfg["pred_depth"], cfg["pred_heads"], cfg["context"] + 1)
        self.pred_proj = MLPHead(E, cfg["proj_hidden"], E)
        self.sigreg = SIGReg()
        self.rec_weight = float(cfg["rec_weight"])
        self.inv_weight = float(cfg["inv_weight"])
        self.mask_ratio = float(cfg["mask_ratio"])
        assert not self.vae or self.rec_weight == self.inv_weight == self.mask_ratio == 0
        if self.vae or self.rec_weight > 0:
            self.decoder = PixelDecoder(E, self.encoder.grid, PATCH, cfg["dec_dim"], cfg["dec_depth"],
                                        cfg["dec_heads"], cfg["dec_tokens"])
        if self.inv_weight > 0:
            h = cfg["inv_hidden"]
            self.inv_head = nn.Sequential(nn.Linear(3 * E, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7))
            self.inv_head.apply(_init)

    def encode(self, x, return_attn=False):
        """x (B, T, 3, H, W) -> dict with z (B, T, E), cls, tokens and, for the VAE, z_logvar."""
        B, T = x.shape[:2]
        out = {k: v.unflatten(0, (B, T)) for k, v in self.encoder(x.flatten(0, 1), return_attn=return_attn).items()}
        p = self.projector(out["cls"])
        if self.vae:
            out["z"] = p[..., : self.E]
            out["z_logvar"] = p[..., self.E:].float().clamp(-30.0, 20.0)
        else:
            out["z"] = p
        return out

    def predict(self, z):
        return self.pred_proj(self.predictor(z))

    def inverse(self, za, zb):
        return self.inv_head(torch.cat([za, zb, zb - za], -1))

    def context_keep(self, B, T, device):
        """Visible patch indices (B * T, K): K = round(N * (1 - mask_ratio)) random patches per clip, shared by its
        T context frames."""
        N = self.encoder.n_patches
        K = max(1, int(round(N * (1 - self.mask_ratio))))
        keep = torch.rand(B, N).argsort(1)[:, :K].sort(1).values
        return keep.repeat_interleave(T, 0).to(device)

    def loss(self, x, act=None, act_ok=None):
        """x (B, T, 3, H, W) normalised frames. act (B, T-1, 7) standardised mean commands of the T-1 transitions and
        act_ok (B, T-1) their validity (inverse dynamics term only). Returns (dict of losses, encoder outputs)."""
        enc = self.encode(x)
        if self.vae:
            return self._vae_loss(x, enc), enc
        z = enc["z"]
        B, T = x.shape[:2]
        if self.mask_ratio > 0 and self.training:
            keep = self.context_keep(B, T - 1, x.device)
            oc = self.encoder(x[:, :-1].flatten(0, 1), keep=keep)
            # Running statistics of the projector must describe clean frames only (they are used in evaluation).
            with frozen_bn_stats(self.projector):
                zc = self.projector(oc["cls"]).unflatten(0, (B, T - 1))
            zhat = self.predict(zc)
        else:
            zhat = self.predict(z[:, :-1])
        reg = self.sigreg(z.transpose(0, 1))
        pred = (zhat.float() - z[:, 1:].float()).square().mean()
        out = {"pred": pred.detach(), "sigreg": reg.detach()}
        loss = pred + self.cfg["sigreg_weight"] * reg
        if self.inv_weight > 0 and act is not None:
            a_hat = self.inverse(z[:, :-1], z[:, 1:]).float()
            m = act_ok.to(a_hat.dtype).unsqueeze(-1)
            l_inv = ((a_hat - act.float()).square() * m).sum() / (m.sum() * a_hat.shape[-1]).clamp_min(1.0)
            out["inv"] = l_inv.detach()
            loss = loss + self.inv_weight * l_inv
        if self.rec_weight > 0:
            l_fut = (self.decoder(zhat.flatten(0, 1)).float() - x[:, 1:].flatten(0, 1).float()).square().mean()
            l_cur = (self.decoder(z.flatten(0, 1)).float() - x.flatten(0, 1).float()).square().mean()
            out["rec_future"], out["rec_current"] = l_fut.detach(), l_cur.detach()
            loss = loss + self.rec_weight * (l_fut + l_cur)
        out["loss"] = loss
        return out, enc

    def _vae_loss(self, x, enc):
        """Negative ELBO per pixel value: ||x - xhat||^2 / 2 + beta * KL / D with D = 3 H W."""
        z, lv = enc["z"], enc["z_logvar"]
        zd = z + torch.exp(0.5 * lv).to(z.dtype) * torch.randn_like(z) if self.training else z
        kl = 0.5 * (z.float().square() + lv.exp() - 1.0 - lv).sum(-1)
        rec = (self.decoder(zd.flatten(0, 1)).float() - x.flatten(0, 1).float()).square().mean()
        D = x.shape[2] * x.shape[3] * x.shape[4]
        return {"loss": rec / 2 + self.cfg["vae_beta"] * kl.mean() / D, "rec_current": rec.detach(),
                "kl": kl.mean().detach()}


def load_model(ckpt_path, device="cpu"):
    """Model of a checkpoint written by train.py ({"model": state_dict, "cfg": config}), in eval mode."""
    s = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = WorldModel(s["cfg"])
    model.load_state_dict(s["model"])
    return model.to(device).eval(), s


# ---------------------------------------------------------------- pretrained DINO initialisation

DINO = {"dino-vits16": "facebook/dino-vits16"}  # DINO ViT-S/16 (Caron et al., 2021), HF ViTModel layout


def _resize_pos(pos, grid):
    """(1, 1 + n*n, D) square-grid positional embedding -> (1, 1 + gh*gw, D), bicubic on the patch part."""
    cls, patch = pos[:, :1], pos[:, 1:]
    n = int(round(patch.shape[1] ** 0.5))
    p = patch.reshape(1, n, n, -1).permute(0, 3, 1, 2).float()
    p = F.interpolate(p, size=tuple(grid), mode="bicubic", align_corners=False)
    return torch.cat([cls, p.permute(0, 2, 3, 1).reshape(1, grid[0] * grid[1], -1).to(pos.dtype)], 1)


def init_from_dino(encoder: ViT, name: str, revision: str) -> dict:
    """Copy DINO ViT-S/16 weights into the encoder (same shape: width 384, depth 12, 6 heads, patch 16); only the
    positional embedding is resampled from the 14x14 pretraining grid to the 9x16 grid of 144x256 frames."""
    from transformers import ViTModel
    m = ViTModel.from_pretrained(DINO[name], revision=revision or None, add_pooling_layer=False)
    hf = {k: v.detach().clone() for k, v in m.state_dict().items()}
    sd = {"patch_embed.weight": hf["embeddings.patch_embeddings.projection.weight"],
          "patch_embed.bias": hf["embeddings.patch_embeddings.projection.bias"],
          "cls": hf["embeddings.cls_token"],
          "pos": _resize_pos(hf["embeddings.position_embeddings"], encoder.grid),
          "norm.weight": hf["layernorm.weight"], "norm.bias": hf["layernorm.bias"]}
    for i in range(len(encoder.blocks)):
        h, b = f"encoder.layer.{i}.", f"blocks.{i}."
        for p in ("weight", "bias"):
            qkv = [hf[h + f"attention.attention.{n}.{p}"] for n in ("query", "key", "value")]
            sd[b + f"attn.qkv.{p}"] = torch.cat(qkv)
            sd[b + f"attn.proj.{p}"] = hf[h + f"attention.output.dense.{p}"]
            sd[b + f"norm1.{p}"] = hf[h + f"layernorm_before.{p}"]
            sd[b + f"norm2.{p}"] = hf[h + f"layernorm_after.{p}"]
            sd[b + f"mlp.0.{p}"] = hf[h + f"intermediate.dense.{p}"]
            sd[b + f"mlp.2.{p}"] = hf[h + f"output.dense.{p}"]
    encoder.load_state_dict(sd, strict=True)
    return {"init_from": name, "repo": DINO[name], "revision": revision}
