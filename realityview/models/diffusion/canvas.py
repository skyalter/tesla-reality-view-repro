"""Camera features placed on the picture of the target camera, position by position.

Every backbone patch of an input image has a depth (from the stage-1 depth head), so it is a 3-D point. The
point is projected into the target camera and its feature is put into the cell of the picture it lands in
(a cell is one token of the diffusion backbone, 16 x 16 pixels). Per cell only the layer nearest to the
camera counts (points up to 15 % + 0.5 m behind the nearest one); their features are averaged. A cell that
nothing lands in gets zeros and a flag that says so.

    patches are not merged (28 x 37 per image);
    the four feature levels are normalised one by one before they are joined, so that the deep levels do
    not drown the shallow ones (which carry more of the colour);
    the new input layer starts small but not at zero.

One "canvas" is made per (latent frame of the picture, feature moment): all 8 feature moments of a sample go
to every latent frame as 8 groups of channels. With ``align="ego_motion"`` the points of a moment are moved to
the time of the latent frame by the ego motion (as if the world stood still), so that the static scene is in
the same cells in all 8 groups; with ``align="own_time"`` each moment is drawn as the target camera sees it
at the moment's own time (no pose between moments is used).

Shapes: M moments, P = views x patches points per moment, J latent frames, cells = (Ht / 16) x (Wt / 16).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .condition import TARGET_RAY_DIM

CELL_FLAGS = 4              # given at all, something landed, log depth of the nearest layer, how many patches
N_ROLES = 5                 # where a latent frame ends: frame 0, 4, 8, 12 or 16 of the 17-frame clip
S_FREQS = 4


@torch.no_grad()
def normalise_levels(feats, views=None) -> torch.Tensor:
    """Backbone feature levels, each (M, N, L, D) -> (M, n * L, levels * D) in half precision: every level is
    normalised over its channels (zero mean, unit variance per patch), then the levels are concatenated.
    ``views``: indices of the views to keep (None = all)."""
    out = []
    for f in feats:
        if views is not None:
            f = f[:, views]
        f = F.layer_norm(f.float(), (f.shape[-1],))
        out.append(f.reshape(f.shape[0], -1, f.shape[-1]).half())
    return torch.cat(out, dim=-1)


@torch.no_grad()
def patch_points(depth: torch.Tensor, K: torch.Tensor, clip_T_cam: torch.Tensor, patch_hw) -> torch.Tensor:
    """The 3-D point of every backbone patch, in the clip reference frame.

        depth (M, N, H, W) metres along the optical axis;  K (M, N, 3, 3);  clip_T_cam (M, N, 4, 4)
    The point is on the ray through the patch centre at the mean log depth of the patch. Returns (M, N * L, 3)."""
    M, N, H, W = depth.shape
    ph, pw = patch_hw
    sy, sx = H // ph, W // pw
    logd = F.avg_pool2d(depth.clamp(min=1e-3).log().reshape(M * N, 1, H, W), (sy, sx)).reshape(M, N, ph * pw)
    v = torch.arange(ph, device=depth.device, dtype=torch.float32) * sy + (sy - 1) / 2
    u = torch.arange(pw, device=depth.device, dtype=torch.float32) * sx + (sx - 1) / 2
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uu, vv = uu.reshape(-1), vv.reshape(-1)
    rays = torch.stack([(uu - K[..., 0, 2, None]) / K[..., 0, 0, None], (vv - K[..., 1, 2, None]) / K[..., 1, 1, None],
                        torch.ones(M, N, uu.numel(), device=depth.device)], dim=-1)
    pts = rays * logd.exp().unsqueeze(-1)                                       # (M, N, L, 3) in the camera
    T = clip_T_cam.float()
    pts = pts @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]
    return pts.reshape(M, -1, 3)


@torch.no_grad()
def landing(points: torch.Tensor, cam_T_clip: torch.Tensor, tgt_K: torch.Tensor, tgt_hw, cell: int = 16,
            rel: float = 0.15, margin_m: float = 0.5) -> dict:
    """Which cell of the target picture every point lands in.

        points      (M, P, 3) in the clip reference frame
        cam_T_clip  (J, M, 4, 4) clip reference -> target camera, for every latent frame and moment
        tgt_K       (3, 3) at ``tgt_hw`` = (height, width), integer pixel centres
    Returns src (n,) index into the M * P points, dst (n,) index into the J * M * cells cells (only the
    points of the nearest layer of their cell), count (J, M, cells) points per cell, depth (J, M, cells) of
    the nearest point (0 where nothing landed), grid = (rows, columns)."""
    J, M = cam_T_clip.shape[:2]
    P = points.shape[1]
    gh, gw = tgt_hw[0] // cell, tgt_hw[1] // cell
    cells = gh * gw
    T = cam_T_clip.float()
    p = points[None] @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]   # (J, M, P, 3)
    z = p[..., 2]
    zs = z.clamp(min=0.1)
    u = tgt_K[0, 0] * p[..., 0] / zs + tgt_K[0, 2]
    v = tgt_K[1, 1] * p[..., 1] / zs + tgt_K[1, 2]
    cx, cy = torch.floor((u + 0.5) / cell).long(), torch.floor((v + 0.5) / cell).long()
    ok = (z > 0.1) & (cx >= 0) & (cx < gw) & (cy >= 0) & (cy < gh)
    group = torch.arange(J * M, device=points.device).view(J, M, 1)
    dst = (group * cells + cy * gw + cx)[ok]
    src = (torch.arange(M, device=points.device).view(1, M, 1) * P + torch.arange(P, device=points.device))
    src = src.expand(J, M, P)[ok]
    zk = z[ok]
    zmin = torch.full((J * M * cells,), float("inf"), device=points.device).scatter_reduce(0, dst, zk, "amin")
    front = zk <= zmin[dst] * (1.0 + rel) + margin_m
    src, dst = src[front], dst[front]
    count = torch.zeros(J * M * cells, device=points.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    depth = torch.where(count > 0, zmin, torch.zeros_like(zmin))
    return {"src": src, "dst": dst, "count": count.view(J, M, cells), "depth": depth.view(J, M, cells),
            "grid": (gh, gw)}


def splat(values: torch.Tensor, land: dict) -> torch.Tensor:
    """values (M, P, d) per point -> (J, M, cells, d): the mean over the points that count in every cell
    (zeros where there are none). Gradients flow back to ``values``."""
    J, M, cells = land["count"].shape
    d = values.shape[-1]
    flat = values.reshape(-1, d).float()
    out = torch.zeros(J * M * cells, d, device=values.device, dtype=flat.dtype).index_add_(0, land["dst"], flat[land["src"]])
    return (out / land["count"].reshape(-1, 1).clamp(min=1.0)).view(J, M, cells, d)


def cell_flags(land: dict, given: bool = True) -> torch.Tensor:
    """(J, M, cells, CELL_FLAGS): given at all, something landed, log depth / 5, log(1 + count) / 3."""
    hit = (land["count"] > 0).float()
    flags = torch.stack([torch.ones_like(hit), hit, land["depth"].clamp(min=1e-3).log() / 5.0 * hit,
                         torch.log1p(land["count"]) / 3.0], dim=-1)
    return flags if given else torch.zeros_like(flags)


def fourier_scalar(x: torch.Tensor, n_freqs: int = S_FREQS) -> torch.Tensor:
    """(B,) in 0..1 -> (B, 1 + 2 n)."""
    ang = x[:, None] * (2.0 ** torch.arange(n_freqs, device=x.device, dtype=x.dtype)) * math.pi
    return torch.cat([x[:, None], ang.sin(), ang.cos()], dim=1)


class CanvasConditioner(nn.Module):
    """The trainable part of the position-aligned conditions.

    Args:
        feat_dim: channels of the joined, normalised feature levels (levels x 2 x backbone width)
        dim: width of the diffusion backbone
        n_moments: feature moments per sample (8)
        reduce_dim: channels a patch feature is reduced to before it is placed
        paste_channels: channels of the optional pasted rendering (0 = none)
        ref: (patch embedding, last layer of the time embedding) of the diffusion backbone; the new layers
            start at ``init_scale`` x the size of what these two produce
    """

    def __init__(self, feat_dim: int, dim: int = 1536, n_moments: int = 8, reduce_dim: int = 192,
                 paste_channels: int = 0, patch_size=(1, 2, 2)):
        super().__init__()
        self.n_moments, self.reduce_dim, self.dim = int(n_moments), int(reduce_dim), int(dim)
        self.reduce = nn.Linear(feat_dim, reduce_dim)
        width = n_moments * (reduce_dim + CELL_FLAGS)
        # one first layer per role of the latent frame (where it ends in the clip): the same 8 moments are
        # earlier or later for it depending on the role
        self.mix_weight = nn.Parameter(torch.empty(N_ROLES, width, dim))
        self.mix_bias = nn.Parameter(torch.zeros(N_ROLES, dim))
        self.mix_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mix_out = nn.Linear(dim, dim)
        self.target = nn.Sequential(nn.Linear(TARGET_RAY_DIM, dim), nn.SiLU(),
                                    nn.LayerNorm(dim, elementwise_affine=False), nn.Linear(dim, dim))
        self.noise_embed = nn.Sequential(nn.Linear(1 + 2 * S_FREQS, dim), nn.SiLU(),
                                         nn.LayerNorm(dim, elementwise_affine=False), nn.Linear(dim, dim))
        self.paste_channels = int(paste_channels)
        self.paste = (nn.Conv3d(self.paste_channels, dim, kernel_size=tuple(patch_size), stride=tuple(patch_size))
                      if self.paste_channels else None)
        nn.init.normal_(self.mix_weight, std=1.0 / math.sqrt(width))

    def init_from(self, patch_embedding: nn.Conv3d, time_out: nn.Linear, scale: float = 0.1,
                  paste_scale: float = 0.1, paste_noise: float = 0.1) -> None:
        """Start the new layers small but not at zero, relative to the pretrained network.

        What the canvas and the target rays add to a token has ``scale`` x the size of the patch embedding
        of a unit-variance latent; what the history-noise embedding adds to the time embedding has ``scale``
        x the size of a row of the time embedding's last layer applied to a unit vector. The pasted-image
        convolution starts as in ``Conditioner.init_paste``."""
        w = patch_embedding.weight.detach().float()
        token_rms = float(w.flatten(1).pow(2).sum(dim=1).mean().sqrt())            # output size for a unit-variance input
        time_rms = float(time_out.weight.detach().float().pow(2).sum(dim=1).mean().sqrt())
        with torch.no_grad():
            for layer, size in ((self.mix_out, token_rms), (self.target[-1], token_rms), (self.noise_embed[-1], time_rms)):
                nn.init.normal_(layer.weight, std=scale * size / math.sqrt(layer.in_features))
                nn.init.zeros_(layer.bias)
            if self.paste is not None:
                n = min(w.shape[1], self.paste.weight.shape[1])
                nn.init.normal_(self.paste.weight, std=float(w.std()) * paste_noise)
                self.paste.weight[:, :n] += w[:, :n].to(self.paste.weight.dtype) * paste_scale
                nn.init.zeros_(self.paste.bias)

    def reduce_features(self, feats: torch.Tensor) -> torch.Tensor:
        """Normalised features (M, P, feat_dim) -> (M, P, reduce_dim)."""
        return self.reduce(feats.to(self.reduce.weight.dtype))

    def canvas_embedding(self, canvas: torch.Tensor, flags: torch.Tensor, roles) -> torch.Tensor:
        """canvas (J, M, cells, reduce_dim), flags (J, M, cells, CELL_FLAGS), roles (J,) -> (J * cells, dim)."""
        J, M, cells, _ = canvas.shape
        x = torch.cat([canvas, flags.to(canvas.dtype)], dim=-1).permute(0, 2, 1, 3).reshape(J, cells, -1)
        roles = torch.as_tensor(roles, device=canvas.device)
        w = self.mix_weight[roles].to(x.dtype)                                      # (J, width, dim)
        x = torch.bmm(x, w) + self.mix_bias[roles].to(x.dtype)[:, None]
        return self.mix_out(self.mix_norm(F.silu(x).float()).to(x.dtype)).reshape(J * cells, -1)

    def target_embedding(self, rays: torch.Tensor, n_frames: int) -> torch.Tensor:
        """rays (B, cells, TARGET_RAY_DIM) -> (B, n_frames * cells, dim): the same for every latent frame."""
        dt = self.target[0].weight.dtype
        x = self.target[1](self.target[0](rays.to(dt)))
        x = self.target[3](self.target[2](x.float()).to(dt))
        return x.unsqueeze(1).expand(-1, n_frames, -1, -1).reshape(x.shape[0], -1, x.shape[-1])

    def noise_embedding(self, s: torch.Tensor) -> torch.Tensor:
        """History noise level s (B,) in 0..1 (1 = no history, pure noise) -> (B, dim), single precision.

        Multiplied by (1 - s): without a history it is exactly zero, so a first chunk sees the time embedding
        of the pretrained network unchanged whatever this layer has learned. (Without the factor the value at
        s = 1, trained by the few first-chunk samples only, ran away within 300 steps and broke first chunks.)"""
        s = s.float()
        x = self.noise_embed[1](self.noise_embed[0](fourier_scalar(s)))
        return self.noise_embed[3](self.noise_embed[2](x)) * (1.0 - s).clamp(min=0.0)[:, None]

    def paste_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, paste_channels, J, h, w) on the latent grid -> (B, J * h/2 * w/2, dim)."""
        return self.paste(x.to(self.paste.weight.dtype)).flatten(2).transpose(1, 2)
