"""The loss of the stage-2 diffusion model: a weighted mean squared error in latent space.

The targets rendered from the Gaussian model are only partly trustworthy, so every latent position has a
weight derived from the confidence of the pixels it covers; photos have weight 1. The ego vehicle is never
supervised (weight 0).

Where the rendering has no content at all (outside the kept region, or a hole) the image shows the plain
background colour. Two ways to treat these positions (``EMPTY_MODES``):
    blank   they are supervised: the model learns to leave them in the background colour
    fill    they get weight 0: the model is free there and fills them in by itself
A latent position covers 8 x 8 pixels of 4 frames and can be empty in part: "fill" scales its weight by the
share that has content, "blank" adds the empty share.

Two more switches, for a model that gets a rendering pasted onto its input:
    mode "full"   every position counts in full, whatever its confidence (only the ego vehicle does not):
                  the copy experiment, where the pasted image is the target itself
    future        share of a position that the target shows but the pasted image cannot know (content that
                  only later moments saw); its weight is scaled by (1 - future)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def temporal_pool(x: torch.Tensor, stride: int = 4) -> torch.Tensor:
    """Per-frame maps (B, T, h, w) with T = 1 + stride * k -> per-latent-frame maps (B, 1 + k, h, w):
    the first frame alone, then the mean of every ``stride`` frames (as the video autoencoder groups them)."""
    B, T, h, w = x.shape
    if (T - 1) % stride:
        raise ValueError(f"{T} frames do not fit 1 + {stride} k")
    rest = x[:, 1:].reshape(B, (T - 1) // stride, stride, h, w).mean(dim=2)
    return torch.cat([x[:, :1], rest], dim=1)


def spatial_pool(x: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """(B, T, H, W) -> (B, T, H / factor, W / factor), mean of every block."""
    B, T, H, W = x.shape
    return F.avg_pool2d(x.reshape(B * T, 1, H, W), factor).reshape(B, T, H // factor, W // factor)


EMPTY_MODES = ("blank", "fill")


WEIGHT_MODES = ("confidence", "full")


def confidence_weight(conf: torch.Tensor, supervise: torch.Tensor, w_min: float = 0.0, c_ref: float = 0.5,
                      empty: torch.Tensor | None = None, empty_mode: str = "fill",
                      future: torch.Tensor | None = None, mode: str = "confidence") -> torch.Tensor:
    """Loss weight of every latent position.

        conf        (B, F, h, w) confidence in 0..1, already pooled to the latent grid
        supervise   (B, F, h, w) share of the position that is supervised at all (0 on the ego vehicle)
        empty       (B, F, h, w) share of the position without rendered content (0 for photos), or None
    With base = w_min + (1 - w_min) * min(1, conf / c_ref):
        blank   weight = supervise * min(1, base + empty)
        fill    weight = supervise * base * (1 - empty)
    A photo has conf = 1 everywhere and nothing empty: weight = supervise in both. ``w_min`` > 0 keeps a
    little supervision where the rendering has content but is not trusted; with the default 0 only trusted
    positions (and, for "blank", empty ones) count.

    ``mode`` "full": weight = supervise, nothing else. ``future`` (B, F, h, w), with either mode: the
    weight is multiplied by (1 - future)."""
    if empty_mode not in EMPTY_MODES:
        raise ValueError(f"empty_mode must be one of {EMPTY_MODES}")
    if mode not in WEIGHT_MODES:
        raise ValueError(f"mode must be one of {WEIGHT_MODES}")
    if mode == "full":
        weight = torch.ones_like(conf)
    else:
        weight = w_min + (1.0 - w_min) * (conf / c_ref).clamp(max=1.0)
        if empty is not None:
            weight = (weight + empty).clamp(max=1.0) if empty_mode == "blank" else weight * (1.0 - empty)
    if future is not None:
        weight = weight * (1.0 - future)
    return supervise * weight


def weighted_error_sums(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor):
    """(sum of weight * squared error, sum of weight), each (B,): the two halves of ``weighted_flow_loss``,
    for means over several clips in which a region (objects, say) can be missing from some."""
    err = (pred.float() - target.float()).pow(2).mean(dim=1)
    w = weight.float()
    return (err * w).flatten(1).sum(dim=1), w.flatten(1).sum(dim=1)


def weighted_flow_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
                       sample_weight: torch.Tensor | None = None):
    """pred, target (B, C, F, h, w); weight (B, F, h, w); sample_weight (B,) or None.

    Per sample: sum(weight * squared error) / (sum(weight) * C); then the (weighted) mean over the batch.
    Returns (loss, per-sample losses detached)."""
    err = (pred.float() - target.float()).pow(2).mean(dim=1)            # (B, F, h, w)
    w = weight.float()
    per = (err * w).flatten(1).sum(dim=1) / w.flatten(1).sum(dim=1).clamp(min=1e-6)
    if sample_weight is None:
        return per.mean(), per.detach()
    return (per * sample_weight.float()).mean(), per.detach()
