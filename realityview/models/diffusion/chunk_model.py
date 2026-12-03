"""The stage-2 model with the fixed time structure: it draws the chase view chunk by chunk (8 frames = 2 latent
frames), starting each chunk from the previous one with noise added.

Inputs of a chunk that ends at frame c (see ``data/chunk_dataset.py`` for the 17-frame sample):
    camera features   8 feature moments (c-14 .. c, every 2 frames; the last 4 are "current", the first 4
                      "history"), each the 7 cameras of that moment through the frozen stage-1 network. They
                      are placed on the picture position by position (``canvas.py``) and added to the tokens.
    the history image the previous chunk (frames c-15 .. c-8) as latents, with noise added: the state the
                      denoising of the current chunk starts from. The first chunk of a drive has none and
                      starts from pure noise.
    optional          a rendering of the current frames laid over the input (``paste``); the old feature
                      cross-attention (``cross_attention``); earlier latent frames kept in the sequence as
                      reference frames (``context``). All off by default.

How the previous chunk is the starting point. With z the latents of the current chunk, p those of the previous
chunk, e noise and s the history noise level (0 < s <= 1):

    start     x_s = (1 - s) p + s e                    the previous chunk with noise added, noise level s
    path      x_sigma = (1 - sigma / s) z + (sigma / s) x_s        for sigma from s down to 0
    target    (x_s - z) / s                            what the network predicts, d x / d sigma

The network is told sigma, the true noise level of its input, as its time step, and s through a small extra
embedding that is zero at s = 1. With s = 1 (no history) all of this is exactly the flow matching of Wan2.1: x_sigma =
(1 - sigma) z + sigma e, target e - z. Sampling is Wan's own Euler sampler, only that it starts at noise level
s from the noised previous chunk instead of at 1 from pure noise: x <- x + (sigma' - sigma) * prediction.
Compared with standard training, the only thing that changes is the "signal" part of the noisy input: it
moves on a straight line from the previous chunk (at sigma = s) to the current one (at sigma = 0).

Latent frames. Of the 17-frame sample [lead | previous chunk | current chunk] = latent frames 0 | 1 2 | 3 4
the diffusion backbone sees only the current chunk (2 latent frames, 3,120 tokens at 832 x 480); the lead
frame and the previous chunk are needed to encode and decode it (the autoencoder is causal in time), and the
previous chunk is the starting point. ``context`` = "prev" or "lead+prev" also keeps these latent frames in
the sequence, shown at noise level ``context_sigma`` and not changed by the sampler. A first chunk is the 9
frames [lead | chunk] encoded on their own: 3 latent frames, all generated from pure noise.

The "role" of a latent frame is where it ends in the 17-frame clip (frame 0, 4, 8, 12 or 16 -> role 0 .. 4);
the lead frame of a first chunk has role 2 (frame 8).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from . import schedule
from .canvas import CanvasConditioner, cell_flags, landing, normalise_levels, patch_points, splat
from .condition import Conditioner, pool_features, target_rays, token_geometry, token_log_depth
from .model import PASTE_MAPS, SCOPES, frame_pool
from .wan_dit import CONFIGS, WanDiT

CLIP_FRAMES = 17
CHUNK_FRAMES = 8
MOMENT_FRAMES = (2, 4, 6, 8, 10, 12, 14, 16)        # frame of every feature moment within the clip
ROLE_FRAME = (0, 4, 8, 12, 16)                      # last frame of every latent frame of the clip
ROLE_MOMENT = (0, 1, 3, 5, 7)                       # the feature moment at the end of a latent frame (role 0: the first)
FIRST_FRAMES = 1 + CHUNK_FRAMES                     # a first chunk: lead + chunk
FIRST_ROLES = (2, 3, 4)
CONTEXTS = {"none": (), "prev": (1, 2), "lead+prev": (0, 1, 2)}
ALIGNS = ("ego_motion", "own_time")


def latent_maps(x: torch.Tensor, roles, first: bool) -> torch.Tensor:
    """Per-frame maps of the 17-frame clip (B, 17, h, w) -> the maps of the latent frames ``roles``
    (B, J, h, w). In a first chunk the lead frame is frame 8 on its own."""
    pooled = frame_pool(x.float())
    if first:
        return torch.cat([x[:, CLIP_FRAMES - FIRST_FRAMES:CLIP_FRAMES - CHUNK_FRAMES].float(), pooled[:, 3:5]], dim=1)
    return pooled[:, list(roles)]


def subset(batch: dict, idx: torch.Tensor) -> dict:
    """The samples ``idx`` of a batch (tensors with a batch dimension are indexed, lists too)."""
    B = batch["images"].shape[0]
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == B:
            out[key] = value[idx.to(value.device)]
        elif isinstance(value, (list, tuple)) and len(value) == B:
            out[key] = [value[int(i)] for i in idx]
        else:
            out[key] = value
    return out


class ChunkModel(nn.Module):
    """
    Args:
        stage1: a ``Stage1Model`` (backbone + depth head); frozen here.
        dit: the diffusion backbone (``WanDiT``); vae: the video autoencoder; text: (L, text_dim) prompt.
        scope: which parameters train, one of ``SCOPES``.
        reduce_dim: channels a patch feature is reduced to before it is placed on the picture.
        init_scale: size of what the new input layers add at the start, relative to the patch embedding.
        align: "ego_motion" (every feature moment is moved to the time of the latent frame) | "own_time".
        context: "none" | "prev" | "lead+prev": earlier latent frames kept in the sequence as reference.
        context_sigma: noise level at which the reference frames are shown (0 = clean).
        paste: the model takes a pasted rendering of the current frames as another input.
        cross_attention: the old feature cross-attention is used as well (the ``dit`` must have it).
        use_features: False = the model gets no camera features at all (a baseline).
    """

    def __init__(self, stage1: nn.Module, dit: WanDiT, vae: Optional[nn.Module], text: torch.Tensor, *,
                 scope: str = "adapters+self_attn", amp_dtype: Optional[torch.dtype] = torch.bfloat16,
                 moment_chunk: int = 2, reduce_dim: int = 192, init_scale: float = 0.1, align: str = "ego_motion",
                 context: str = "none", context_sigma: float = 0.0, paste: bool = False,
                 paste_init_scale: float = 0.1, paste_init_noise: float = 0.1, cross_attention: bool = False,
                 use_depth: bool = True, n_cams: int = 7, n_slots: int = 2):
        super().__init__()
        if align not in ALIGNS:
            raise ValueError(f"align must be one of {ALIGNS}")
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {sorted(CONTEXTS)}")
        self.stage1 = stage1.requires_grad_(False).eval()
        self.dit = dit
        self.vae = vae
        self.register_buffer("text", text.float(), persistent=False)
        bb = stage1.backbone
        self.align, self.context, self.context_sigma = align, context, float(context_sigma)
        self.paste = bool(paste)
        self.paste_channels = dit.out_dim + PASTE_MAPS if self.paste else 0
        self.cell = self.vae_stride * dit.patch_size[1]
        self.cond = CanvasConditioner(2 * bb.embed_dim * len(bb.out_layers), dit.dim, len(MOMENT_FRAMES), reduce_dim,
                                      self.paste_channels, dit.patch_size)
        self.cond.init_from(dit.patch_embedding, dit.time_embedding[-1], init_scale, paste_init_scale, paste_init_noise)
        self.cross_attention = bool(cross_attention)
        if self.cross_attention and dit.blocks[0].feat_attn is None:
            raise ValueError("cross_attention needs a diffusion backbone built with the feature attention")
        self.tokens = (Conditioner(2 * bb.embed_dim, len(bb.out_layers), dit.dim, n_cams=n_cams, n_slots=n_slots,
                                   use_depth=use_depth) if self.cross_attention else None)
        self.amp_dtype = amp_dtype
        self.moment_chunk = int(moment_chunk)
        self.scope = None
        self.set_scope(scope)

    # ------------------------------------------------------------------ what trains
    def set_scope(self, scope: str) -> None:
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        self.scope = scope
        self.dit.requires_grad_(scope == "full")
        for name, p in self.dit.named_parameters():
            if ".feat_attn." in name or ".norm_feat." in name:
                p.requires_grad_(self.cross_attention)
            elif scope == "adapters+self_attn" and ".self_attn." in name:
                p.requires_grad_(True)
        self.cond.requires_grad_(True)
        if self.tokens is not None:
            self.tokens.requires_grad_(True)
            self.tokens.target.requires_grad_(False)        # the target rays are those of ``self.cond``

    def param_groups(self) -> dict:
        """Trainable parameters by part: ``new`` (the conditioners, the feature cross-attention if used) and
        ``pretrained`` (whatever of the original diffusion backbone trains)."""
        new = [p for p in self.cond.parameters() if p.requires_grad]
        if self.tokens is not None:
            new += [p for p in self.tokens.parameters() if p.requires_grad]
        pre = []
        for name, p in self.dit.named_parameters():
            if p.requires_grad:
                (new if ".feat_attn." in name or ".norm_feat." in name else pre).append(p)
        return {"new": new, "pretrained": pre}

    def frozen_prefixes(self) -> tuple:
        frozen = ["stage1.", "vae."]
        frozen += ["dit." + name for name, p in self.dit.named_parameters() if not p.requires_grad]
        return tuple(frozen)

    def train(self, mode: bool = True):
        super().train(mode)
        self.stage1.eval()
        if self.vae is not None:
            self.vae.eval()
        return self

    @property
    def vae_stride(self) -> int:
        return getattr(self.vae, "space_stride", 8)

    def _autocast(self, device):
        on = self.amp_dtype is not None and device.type == "cuda"
        return torch.autocast(device.type, dtype=self.amp_dtype if on else None, enabled=on)

    # ------------------------------------------------------------------ latents
    @torch.no_grad()
    def latents(self, batch: dict, first: bool) -> dict:
        """The latents of a batch whose samples are all first chunks or all chunks with a history.

            z       (B, 16, J, h, w) the latent frames of the sequence: reference frames, then the generated ones
            roles   their roles (J,);  gen (J,) bool: generated (the rest are reference frames)
            prev    (B, 16, 2, h, w) the previous chunk (None for a first chunk)
            prefix  the latent frames that come before the generated ones when decoding
            clip    the latents of the whole 17-frame target (None for a first chunk)
        """
        if first:
            z = self.vae.encode(batch["target"][:, CLIP_FRAMES - FIRST_FRAMES:])
            return {"first": True, "roles": list(FIRST_ROLES), "gen": [True] * 3, "z": z, "prev": None,
                    "prefix": z[:, :, :0], "clip": None}
        clip = self.vae.encode(batch["target"])
        hist = self.vae.encode(batch["history"]) if "history" in batch else clip[:, :, :3]
        ctx = list(CONTEXTS[self.context])
        z = torch.cat([hist[:, :, ctx], clip[:, :, 3:5]], dim=2)
        return {"first": False, "roles": ctx + [3, 4], "gen": [False] * len(ctx) + [True, True], "z": z,
                "prev": hist[:, :, 1:3], "prefix": hist, "clip": clip}

    @torch.no_grad()
    def decode_chunk(self, prefix: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        """Generated latent frames -> their frames, uint8 (B, n, 3, H, W): decoded behind ``prefix`` (the
        latent frames before them; empty for a first chunk, whose 9 frames all come back)."""
        video = self.vae.decode(torch.cat([prefix, gen], dim=2))
        return video if prefix.shape[2] == 0 else video[:, -4 * gen.shape[2]:]

    # ------------------------------------------------------------------ camera features
    @torch.no_grad()
    def features(self, batch: dict, b: int = 0) -> dict:
        """The camera features of sample ``b`` and where they are: the stage-1 network on its 8 moments.

        Image part: ``feats`` (M, P, C) normalised levels of the 7 views of each moment itself (and
        ``pooled`` for the cross-attention). Geometry part: ``points`` (M, P, 3) the patches as 3-D points in
        the clip frame, ``frame_clip_T_cam`` (and what the cross-attention tokens need). The two parts of
        two clips can be mixed to check which of them the model uses."""
        images = batch["images"][b]
        M = images.shape[0]
        cur = (batch["slot"][b, 0] == 0).nonzero().squeeze(1)
        feats, points, pooled, log_depth = [], [], [], []
        for s in range(0, M, self.moment_chunk):
            sl = slice(s, s + self.moment_chunk)
            out = self.stage1(images[sl], batch["ref_T_cam"][b, sl], batch["K"][b, sl], batch["dt"][b, sl],
                              with_reference=False, return_backbone_features=True)
            patch_hw = tuple(out["patch_hw"])
            feats.append(normalise_levels(out["backbone_feats"], cur))
            points.append(patch_points(out["depth"][:, cur].float(), batch["K"][b, sl][:, cur],
                                       batch["clip_T_cam"][b, sl][:, cur], patch_hw))
            if self.tokens is not None:
                pooled.append(pool_features(out["backbone_feats"], patch_hw, torch.float16))
                log_depth.append(token_log_depth(out["depth"], patch_hw))
            del out
        f = {"feats": torch.cat(feats), "points": torch.cat(points), "frame_clip_T_cam": batch["frame_clip_T_cam"][b],
             "patch_hw": patch_hw, "image_hw": tuple(images.shape[-2:])}
        if self.tokens is not None:
            f.update(pooled=torch.cat(pooled), log_depth=torch.cat(log_depth), K=batch["K"][b],
                     clip_T_cam=batch["clip_T_cam"][b], src_time=batch["src_time"][b], cam_id=batch["cam_id"][b],
                     slot=batch["slot"][b], frame_time=batch["frame_time"][b])
        return f

    IMAGE_PARTS = ("feats", "pooled")

    @classmethod
    def mix_features(cls, image: dict, geometry: dict) -> dict:
        """The image part of one clip's features with the geometry part of another's."""
        return {**geometry, **{k: image[k] for k in cls.IMAGE_PARTS if k in image}}

    def canvas(self, f: Optional[dict], tgt_K, tgt_hw, roles, shuffle: bool = False) -> torch.Tensor:
        """The features ``f`` (``features``; None = no features given) placed on the picture of the latent
        frames ``roles``: (J * cells, dim). ``shuffle``: the features are handed to the wrong patches (a
        random permutation within every moment), so only "what there is somewhere" stays."""
        J = len(roles)
        M = len(MOMENT_FRAMES)
        gh, gw = tgt_hw[0] // self.cell, tgt_hw[1] // self.cell
        dev = self.cond.mix_bias.device
        if f is None:
            with self._autocast(dev):
                canvas = torch.zeros(J, M, gh * gw, self.cond.reduce_dim, device=dev)
                flags = torch.zeros(J, M, gh * gw, 4, device=dev)
                # every parameter takes part in the graph, whatever the sample is given (distributed training)
                return (self.cond.canvas_embedding(canvas, flags, roles).float()
                        + 0.0 * (self.cond.reduce.weight.sum() + self.cond.reduce.bias.sum()).float())
        cam_T_clip = torch.linalg.inv(f["frame_clip_T_cam"].double()).float()            # (17, 4, 4)
        if self.align == "ego_motion":
            T = cam_T_clip[[ROLE_FRAME[r] for r in roles]][:, None].expand(J, M, 4, 4)
        else:
            T = cam_T_clip[list(MOMENT_FRAMES)][None].expand(J, M, 4, 4)
        land = landing(f["points"], T, tgt_K, tgt_hw, self.cell)
        feats = f["feats"]
        if shuffle:
            g = torch.Generator().manual_seed(0)
            feats = torch.stack([x[torch.randperm(x.shape[0], generator=g).to(x.device)] for x in feats])
        with self._autocast(dev):
            reduced = self.cond.reduce_features(feats)
            return self.cond.canvas_embedding(splat(reduced, land), cell_flags(land), roles).float()

    def feature_tokens(self, f: Optional[dict], batch: dict, b: int, tgt_hw, roles):
        """The tokens of the old feature cross-attention for sample ``b``: (J, N * L, dim). Every latent
        frame looks at the views of one moment, the one at its end."""
        dev = self.tokens.null_token.device
        mof = torch.tensor([ROLE_MOMENT[r] for r in roles], device=dev)
        frames = [ROLE_FRAME[r] for r in roles]
        null = self.tokens.null_token.float()
        if f is None:
            L = self.tokens.tokens_per_view * batch["images"].shape[2]
            touch = sum(p.sum() for p in self.tokens.parameters() if p.requires_grad)
            return null.expand(len(roles), L, -1) + 0.0 * touch.float()
        geom = token_geometry(f["log_depth"], f["K"], f["clip_T_cam"], f["src_time"], f["frame_clip_T_cam"][frames],
                              batch["tgt_K"][b], tgt_hw, f["frame_time"][frames], mof, f["image_hw"], f["patch_hw"],
                              use_depth=self.tokens.use_depth)
        with self._autocast(dev):
            tok = self.tokens.feature_tokens(f["pooled"], f["cam_id"], f["slot"])
            tok = self.tokens.frame_tokens(tok, geom, mof).float()
        return tok + 0.0 * null.sum()

    # ------------------------------------------------------------------ the pasted rendering
    @torch.no_grad()
    def paste_input(self, batch: dict, lat: dict, drop: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The pasted rendering on the latent frames of the sequence: (B, 16 + PASTE_MAPS, J, h, w).
        ``drop`` (B,) bool: samples that get zeros everywhere (no pasted image)."""
        first, roles = lat["first"], lat["roles"]
        same = batch.get("paste_is_target")
        same = same is not None and bool(same.all())
        if first:
            z = lat["z"] if same else self.vae.encode(batch["paste"][:, CLIP_FRAMES - FIRST_FRAMES:])
        else:
            clip = lat["clip"] if same else self.vae.encode(batch["paste"])
            z = clip[:, :, list(roles)]
        maps = [torch.ones_like(z[:, 0]), latent_maps(batch["paste_content"], roles, first),
                latent_maps(batch["paste_conf"], roles, first)]
        x = torch.cat([z.float(), torch.stack(maps, dim=1).to(z.dtype)], dim=1)
        if drop is not None:
            x = x * (~drop.to(x.device)).to(x.dtype).view(-1, 1, 1, 1, 1)
        return x

    # ------------------------------------------------------------------ conditions
    def conditions(self, batch: dict, sources: list, lat: dict, paste_input: Optional[torch.Tensor] = None,
                   shuffle: bool = False) -> dict:
        """Everything the denoiser gets besides the noisy latents, for the samples of ``batch`` (all first
        chunks or all with a history, as ``lat`` says).

            sources      one entry per sample: its features (``features``), or None = no features given
            paste_input  from ``paste_input``; None = no pasted image (zeros)
        Returns {"extra" (B, J * cells, dim), "feat_tokens", "feat_mask"}."""
        roles = lat["roles"]
        J = len(roles)
        B = batch["tgt_K"].shape[0]
        h, w = lat["z"].shape[-2:]
        tgt_hw = (h * self.vae_stride, w * self.vae_stride)
        rays = target_rays(batch["tgt_K"], batch["tgt_ego_T_cam"], tgt_hw, patch_px=self.cell)
        with self._autocast(rays.device):
            extra = self.cond.target_embedding(rays, J).float()
        extra = extra + torch.stack([self.canvas(sources[b], batch["tgt_K"][b], tgt_hw, roles, shuffle) for b in range(B)])
        if self.paste:
            if paste_input is None:
                paste_input = torch.zeros(B, self.paste_channels, J, h, w, device=rays.device)
            with self._autocast(rays.device):
                extra = extra + self.cond.paste_embedding(paste_input).float()
        tokens = None
        if self.tokens is not None:
            tokens = torch.stack([self.feature_tokens(sources[b], batch, b, tgt_hw, roles) for b in range(B)])
        return {"extra": extra, "feat_tokens": tokens, "feat_mask": None}

    # ------------------------------------------------------------------ noising and denoising
    def noisy(self, lat: dict, tau: torch.Tensor, s: torch.Tensor, noise: torch.Tensor,
              ctx_noise: Optional[torch.Tensor] = None):
        """The network input and target for training (see the module text).

            tau (B,) in 0..1: where on the path, sigma = tau * s;  s (B,) history noise (taken as 1 for a
            first chunk);  noise like the generated latent frames;  ctx_noise like the reference frames
        Returns (x (B, 16, J, h, w), sigma (B, J) noise level of every latent frame, target like x, s (B,))."""
        gen = torch.tensor(lat["gen"], device=lat["z"].device)
        zg, zc = lat["z"][:, :, gen], lat["z"][:, :, ~gen]

        def v(a):
            return a.view(-1, 1, 1, 1, 1).to(zg.dtype)

        if lat["prev"] is None:
            s = torch.ones_like(tau)
            start = noise
        else:
            start = (1 - v(s)) * lat["prev"] + v(s) * noise
        x = (1 - v(tau)) * zg + v(tau) * start
        target = (start - zg) / v(s)
        sigma = (tau * s)[:, None].expand(-1, zg.shape[2])
        if zc.shape[2]:
            c = self.context_sigma
            if ctx_noise is None:
                ctx_noise = torch.randn_like(zc)
            x = torch.cat([(1 - c) * zc + c * ctx_noise, x], dim=2)
            target = torch.cat([ctx_noise - zc, target], dim=2)
            sigma = torch.cat([torch.full((zc.shape[0], zc.shape[2]), c, device=sigma.device), sigma], dim=1)
        return x, sigma, target, s

    def denoise(self, x: torch.Tensor, sigma: torch.Tensor, s: torch.Tensor, cond: dict) -> torch.Tensor:
        """x (B, 16, J, h, w); sigma (B, J) noise level per latent frame; s (B,) history noise level."""
        t = sigma * schedule.NUM_TRAIN_STEPS
        if bool((t == t[:, :1]).all()):
            t = t[:, 0]
        with torch.autocast(x.device.type, enabled=False):
            time_extra = self.cond.noise_embedding(s)
        with self._autocast(x.device):
            return self.dit(x, t, self.text, cond["feat_tokens"], cond["extra"], cond["feat_mask"], time_extra).float()

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict, tau: torch.Tensor, s: torch.Tensor, first: torch.Tensor,
                drop: Optional[torch.Tensor] = None, drop_paste: Optional[torch.Tensor] = None) -> list:
        """One training pass. tau, s (B,); first (B,) bool: samples trained as first chunks (no history);
        drop / drop_paste (B,) bool: samples that get no camera features / no pasted image.

        First chunks and chunks with a history have sequences of different length, so they go through the
        network as two groups. Returns one dict per group: index (which samples), pred, target
        (b, 16, J, h, w), roles, gen (which latent frames are generated), first."""
        B = batch["images"].shape[0]
        dev = batch["images"].device
        out = []
        for flag in (False, True):
            idx = (first.to(dev) == flag).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            sub = subset(batch, idx) if idx.numel() < B else batch
            lat = self.latents(sub, flag)
            sources = [None if drop is not None and bool(drop[int(i)]) else self.features(sub, n) for n, i in enumerate(idx)]
            paste = self.paste_input(sub, lat, None if drop_paste is None else drop_paste.to(dev)[idx]) if self.paste else None
            cond = self.conditions(sub, sources, lat, paste)
            gen = torch.tensor(lat["gen"], device=dev)
            x, sigma, target, s_used = self.noisy(lat, tau[idx], s[idx], torch.randn_like(lat["z"][:, :, gen]))
            out.append({"index": idx, "pred": self.denoise(x, sigma, s_used, cond), "target": target,
                        "roles": lat["roles"], "gen": lat["gen"], "first": flag})
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def sample(self, cond: dict, shape, prev: Optional[torch.Tensor] = None, ctx: Optional[torch.Tensor] = None,
               s: float = 0.7, steps: int = 20, shift: float = 5.0, noise: Optional[torch.Tensor] = None,
               generator=None, null_cond: Optional[dict] = None, guidance: float = 1.0) -> torch.Tensor:
        """The generated latent frames, (B, 16, Jg, h, w) = ``shape``.

            prev   (B, 16, Jg, h, w) the previous chunk: the start is (1 - s) prev + s noise and the sampler
                   runs from noise level s to 0. None = a first chunk: from pure noise, noise level 1 to 0.
            ctx    reference latent frames in front of the generated ones (``context``), or None
            null_cond, guidance   guidance > 1: null + guidance * (conditioned - null)
        """
        dev = cond["extra"].device
        if noise is None:
            noise = torch.randn(shape, generator=generator, device=generator.device if generator is not None else "cpu")
        noise = noise.to(dev).float()
        s = 1.0 if prev is None else float(s)
        x = noise if prev is None else (1 - s) * prev.float() + s * noise
        B, n_gen = x.shape[0], x.shape[2]
        s_vec = torch.full((B,), s, device=dev)
        levels = schedule.sampling_levels(steps, shift).to(dev) * s
        n_ctx = 0 if ctx is None else ctx.shape[2]
        if n_ctx:
            c = self.context_sigma
            ctx = (1 - c) * ctx.float() + c * torch.randn(ctx.shape, generator=generator).to(dev)
        for i in range(steps):
            sigma = torch.full((B, n_gen), float(levels[i]), device=dev)
            seq = x
            if n_ctx:
                seq = torch.cat([ctx, x], dim=2)
                sigma = torch.cat([torch.full((B, n_ctx), self.context_sigma, device=dev), sigma], dim=1)
            v = self.denoise(seq, sigma, s_vec, cond)
            if null_cond is not None and guidance != 1.0:
                v0 = self.denoise(seq, sigma, s_vec, null_cond)
                v = v0 + guidance * (v - v0)
            x = x + (levels[i + 1] - levels[i]) * v[:, :, n_ctx:]
        return x


def build_chunk_dit(name: str = "wan2.1-t2v-1.3b", weights: Optional[str] = None, grad_checkpoint: bool = True,
                    cross_attention: bool = False) -> WanDiT:
    """The diffusion backbone, without the feature cross-attention unless asked for."""
    dit = WanDiT(**CONFIGS[name], grad_checkpoint=grad_checkpoint, feature_attention=cross_attention)
    if weights:
        dit.load_pretrained(weights)
    else:
        dit.init_feature_attention()
    return dit
