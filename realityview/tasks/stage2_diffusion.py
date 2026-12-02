"""Stage 2: the video diffusion model that draws the view of a target camera from the camera features.

    model   frozen stage-1 network (backbone + depth head), frozen video autoencoder, Wan2.1 diffusion
            backbone with a feature cross-attention per block, conditioner (see models/diffusion/)
    data    a clip of 41 frames from the chase camera (rendered by the Gaussian model, with confidence) or
            from one of the real cameras (photos; that camera is removed from the inputs), plus the inputs
            of 6 conditioning moments (see data/stage2_dataset.py)
    step    encode the clip to latents, add noise, predict the denoising direction, weighted squared error

What trains (``model.scope``): the new modules (conditioner, feature cross-attention) and, by default, the
self-attention of the diffusion backbone; "adapters" trains the new modules only, "full" everything.

The chase images have no content outside the region kept by the renderer (they show the background colour
there). ``loss.empty`` says what the model is asked to do with these places: "blank" = draw the background
colour (they are supervised), "fill" = no loss there, the model fills them in by itself.

Evaluation: on a few fixed clips, half from the chase camera and half from real cameras (the control: a
real camera is removed from the inputs and drawn from the others), the loss at three fixed noise levels and
a sampled video. Numbers and pictures are kept apart for the two kinds: <run_dir>/samples/step_<n>/chase/
and .../real/ hold, per clip, an .mp4 and a .jpg sheet of four frames with the panels
[front-center photo | target | sample] (the photo only when the video frames are there).

Pasted input (``model.paste.enabled``, chase samples only, ``data.paste_root``): a rendering of the chase view
is laid over the model's input position by position; the camera features stay. Three set-ups share it:
    copy             the pasted image is the target (paste_root = chase_root), ``loss.mode: full``
    inpaint, blank   the pasted image is rendered from the present and the past only, the target from two
                     more seconds; ``loss.empty: blank``; places only the future saw are not scored
    inpaint, fill    the same with ``loss.empty: fill``

The check that every evaluation makes (``condition_check``): on clips in which the vehicle moves, the loss
at fixed noise with the right conditions, without them, and with those of another place (a partner clip
chosen by distance driven), the pasted image and the camera features each on their own; the same on object
boxes only. And, per sampled clip, a second sample with the partner's pasted image: it has to follow that
image, not the camera features. Keys in ``eval_log.jsonl``:
    loss_chase                 right conditions, noise 0.3 / 0.6 / 0.9 (the levels of earlier runs; the clips
                               are theirs too unless data.eval_moving is on)
    chk/<condition>            the same noise levels; conditions: right, no_feat, other_feat and, with a
                               pasted input, no_paste, other_paste, none
    chk_hi/<condition>         noise 0.98
    chk_obj/<condition>        all four noise levels, object boxes only
    psnr_chase                 sample against target, trusted places
    psnr_seen_chase            the same without the places only the future saw
    psnr_all_chase             everything but the ego vehicle
    psnr_input_chase           the pasted image against the target, trusted places (what doing nothing gives)
    psnr_input_seen_chase      the same without the places only the future saw (compare with psnr_seen_chase)
    psnr_vae_chase             the target through the autoencoder and back, trusted places (the ceiling)
    swap_to_other, swap_to_own the sample made with the partner's pasted image against the partner's target
                               and against the clip's own, everything but the ego vehicle
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch
from torch.utils.data import Subset

from ..data.config import CAMS
from ..engine.config import merge
from ..losses import diffusion as D
from ..models.diffusion import schedule
from .stage1_backbone import REPO, Retry, read_logs

DEFAULTS = {
    "model": {
        "dit": "wan2.1-t2v-1.3b",       # or "tiny" (random small network for tests; needs no weights)
        "weights_root": None,           # holds wan2.1-t2v-1.3b/ and <stage1 name>/model.safetensors
        "prompt": "assets/stage2_prompt.safetensors",   # scripts/encode_prompt.py; relative to the repository
        "stage1": {
            "name": "da3-large-1.1",    # or da3-base (debugging)
            "head_checkpoint": None,    # last.pt of a stage1_head run: backbone + trained depth head (the normal case)
            "backbone_checkpoint": None,  # or last.pt of a stage1_backbone run; neither = the original DA3 weights
            "pose_scale": 20.0,
            "kappa": 1.0,               # global depth factor when there is no checkpoint
        },
        "cond_every": 2,                # one conditioning moment per this many latent frames
        "use_depth": True,              # token geometry uses the depth head; False = rays only
        "scope": "adapters+self_attn",  # adapters | adapters+self_attn | full
        "grad_checkpoint": True,
        "amp": True,                    # bf16 autocast on the GPU
        "lr_new": 1.0e-4,
        "lr_pretrained": 1.0e-5,
        "drop_prob": 0.1,               # share of samples trained without the feature tokens (for guidance)
        "paste": {
            "enabled": False,           # the model takes a pasted rendering as a second input
            "init_scale": 0.1,          # the pasted latents start with the patch-embedding weights times this
            "init_noise": 0.1,          # ... plus, like the maps, random weights of this relative size
            "lr": None,                 # learning rate of the new input layer; None = lr_new
            "drop_prob": 0.1,           # share of samples trained without the pasted image
            "drop_both": 0.05,          # share trained with neither (part of both shares above)
        },
        "shift": 5.0,                   # noise-level shift of training
        "sigma_weighting": "bell",      # bell | none
    },
    "data": {
        "root": None,                   # processed root (.../av2_v1)
        "chase_root": None,             # output of scripts/render_targets.py
        "video_root": None,             # output of scripts/make_video_frames.py
        "paste_root": None,             # output of scripts/render_targets.py whose images are pasted (model.paste)
        "eval_moving": False,           # evaluation clips only from those in which the vehicle moves
        "min_travel_m": 3.0,            # ... at least this far over the clip
        "min_shift_m": 15.0,            # evaluation: "another place" starts at least this far away
        "kinds": "both",                # both | chase | real
        "train_split": "train",
        "train_logs": "data_lists/av2_train_stage1.txt",
        "train_first": None,
        "eval_split": "val",
        "eval_logs": None,              # None = no evaluation
        "eval_first": None,
        "eval_clips": 4,                # evaluation clips in total (spread over the logs; chase and one real camera)
        "clip_frames": 41,
        "size": [832, 480],
        "start_stride": 1,
        "input_offsets": None,          # input moments per conditioning moment, as the stage-1 network was
                                        # trained: None = read from its checkpoint ([0] = the moment alone,
                                        # [0, -10] = with the moment 0.5 s earlier; [0] without a checkpoint)
        "front_center_mode": "crop",
        "retries": 3,
    },
    "loss": {
        "empty": "fill",        # blank | fill: places of a chase image without content (see the module text)
        "confidence": "soft",   # soft (soft_confidence, the default) | product (alpha * V * D)
        "w_min": 0.0,           # weight floor everywhere on a chase image; 0 = only trusted places count
        "c_ref": 0.5,           # confidence at which the weight reaches 1
        "alpha_min": 0.5,       # rendered opacity below this = not trusted (confidence 0)
        "empty_alpha": 0.05,    # rendered opacity below this = no content (the plain background colour)
        "mode": "confidence",   # confidence | full (every place counts in full, only the ego vehicle does not)
        "future": "skip",       # skip | keep: places the target shows but the pasted image cannot know
    },
    # clips: how many evaluation clips get a sampled video (None = all); swap_clips: how many of them also
    # get a sample with the partner's pasted image
    "sample": {"steps": 30, "guidance": 3.0, "shift": 5.0, "enabled": True, "clips": None, "swap_clips": 2},
}


def write_video(path: str, frames: np.ndarray, fps: int = 20) -> str:
    """frames (T, H, W, 3) uint8 RGB -> an .mp4 (or, without a video writer, a .jpg sheet of 6 frames)."""
    try:
        import imageio.v2 as imageio

        imageio.mimwrite(path, list(frames), fps=fps, quality=8, macro_block_size=1)
        return path
    except Exception as error:  # noqa: BLE001 - a missing encoder must not end a run
        import cv2

        pick = np.linspace(0, len(frames) - 1, 6).round().astype(int)
        sheet = np.concatenate([frames[i] for i in pick], axis=1)
        alt = os.path.splitext(path)[0] + "_strip.jpg"       # not <name>.jpg: that is the sheet of write_sheet
        cv2.imwrite(alt, sheet[:, :, ::-1])
        print(f"WARNING: no video written ({error!r}); frame sheet {alt}", flush=True)
        return alt


def write_sheet(path: str, frames: np.ndarray, n: int = 4) -> str:
    """frames (T, H, W, 3) uint8 RGB -> a .jpg with ``n`` frames spread over the clip, one below the other."""
    import cv2

    pick = np.linspace(0, len(frames) - 1, n).round().astype(int)
    cv2.imwrite(path, np.concatenate([frames[i] for i in pick], axis=0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def to_pixels(x: torch.Tensor, n_frames: int, hw) -> torch.Tensor:
    """A map on the latent grid, (T, h, w) per frame or (h, w) for all frames, -> (T, H, W) (nearest)."""
    if x.dim() == 2:
        x = x[None].expand(n_frames, -1, -1)
    return torch.nn.functional.interpolate(x[:, None].float(), size=tuple(hw), mode="nearest")[:, 0]


CHECK_SIGMAS = (0.3, 0.6, 0.9, 0.98)     # the first three are the levels of ``loss_chase``; the last is "hi"


def psnr_where(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor):
    """PSNR of two uint8 videos (T, 3, H, W) over the pixels of ``mask`` (T, H, W) bool; None if empty."""
    if not bool(mask.any()):
        return None
    err = (a.float() - b.float()).pow(2).mean(dim=1)[mask].mean()
    return float(10.0 * torch.log10(255.0 ** 2 / err.clamp(min=1e-6)))


def picture_metrics(video: torch.Tensor, target: torch.Tensor, conf: torch.Tensor, empty: torch.Tensor,
                    supervise: torch.Tensor, chase: bool, c_ref: float = 0.5, future: torch.Tensor | None = None) -> dict:
    """Numbers of one sampled clip against its target, in pixels.

        video, target  (T, 3, H, W) uint8
        conf, empty    (T, h, w) on the latent grid, per frame (as the dataset gives them)
        supervise      (h, w)
    Real camera: psnr over everything but the ego vehicle.
    Chase camera: psnr over the trusted places (confidence >= ``c_ref``); ``empty_share`` = share of the
    picture without content; ``empty_dist`` = mean absolute difference, in grey levels of 255, between the
    sample and the background colour there (the median colour of the target in these places): near 0 when
    the model leaves them blank, large when it draws something."""
    T, _, H, W = target.shape
    keep = to_pixels(supervise, T, (H, W)) > 0.999
    v, t = video.float(), target.float()
    err = (v - t).pow(2).mean(dim=1)                                    # (T, H, W)

    def psnr(mask):
        return float(10.0 * torch.log10(255.0 ** 2 / err[mask].mean().clamp(min=1e-6))) if bool(mask.any()) else None

    if not chase:
        out = {"psnr": psnr(keep)}
    else:
        trusted = keep & (to_pixels(conf, T, (H, W)) >= c_ref)
        blank = keep & (to_pixels(empty, T, (H, W)) > 0.999)
        out = {"psnr": psnr(trusted), "psnr_all": psnr(keep), "empty_share": float(blank.float().mean())}
        if future is not None:
            out["psnr_seen"] = psnr(trusted & (to_pixels(future, T, (H, W)) < 0.001))
        if bool(blank.any()):
            where = blank[:, None].expand(-1, 3, -1, -1)
            colour = torch.stack([t[:, c][blank].median() for c in range(3)])
            out["empty_dist"] = float((v - colour[None, :, None, None]).abs()[where].mean())
            out["background"] = [round(float(c), 1) for c in colour]
    return {k: x for k, x in out.items() if x is not None}


class Stage2DiffusionTask:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.m = merge(DEFAULTS["model"], cfg.get("model") or {})
        self.d = merge(DEFAULTS["data"], cfg.get("data") or {})
        self.l = merge(DEFAULTS["loss"], cfg.get("loss") or {})
        self.s = merge(DEFAULTS["sample"], cfg.get("sample") or {})
        if self.l["empty"] not in D.EMPTY_MODES:
            raise ValueError(f"loss.empty must be one of {D.EMPTY_MODES}, not {self.l['empty']!r}")
        if self.l["mode"] not in D.WEIGHT_MODES:
            raise ValueError(f"loss.mode must be one of {D.WEIGHT_MODES}, not {self.l['mode']!r}")
        if self.l["future"] not in ("skip", "keep"):
            raise ValueError(f"loss.future must be skip or keep, not {self.l['future']!r}")
        self.paste = bool(self.m["paste"]["enabled"])
        if self.paste and (self.d["kinds"] != "chase" or not self.d["paste_root"]):
            raise ValueError("model.paste.enabled needs data.kinds=chase and data.paste_root")
        if not self.paste:
            self.d["paste_root"] = None
        if not self.d["root"]:
            raise ValueError("data.root is not set")
        if self.m["dit"] != "tiny" and not self.m["weights_root"]:
            raise ValueError("model.weights_root is not set")
        self.seed = int(cfg.get("seed", 0))
        self.run_dir = cfg.get("run_dir")
        self.checkpoint_skip = ()
        self.stage1_info = None
        self.step = 0
        self._input_offsets = tuple(int(o) for o in self.d["input_offsets"]) if self.d["input_offsets"] else None

    # ------------------------------------------------------------------ model
    def input_offsets(self) -> tuple:
        """The input moments of one conditioning moment: ``data.input_offsets``, or what the stage-1
        checkpoint was trained with (a checkpoint that does not say: [0, -10] if its backbone has a time
        encoding, else [0])."""
        if self._input_offsets is None:
            s = self.m["stage1"]
            path = s["head_checkpoint"] or s["backbone_checkpoint"]
            offsets = [0]
            if path:
                from ..models.stage1 import has_time_encoding

                state = torch.load(path, map_location="cpu", weights_only=False)
                offsets = ((state.get("cfg") or {}).get("data") or {}).get("input_offsets")
                if offsets is None:
                    offsets = [0, -10] if has_time_encoding(state["model"]) else [0]
                del state
            self._input_offsets = tuple(int(o) for o in offsets)
        return self._input_offsets

    def build_stage1(self):
        from ..models.gs_head import Stage1HeadModel

        s = self.m["stage1"]
        if s["head_checkpoint"]:
            from .stage1_head import load_trained_model

            model, head_task = load_trained_model(s["head_checkpoint"], self.m["weights_root"], self.d["root"])
            if self._input_offsets is None:
                self._input_offsets = tuple(int(o) for o in head_task.d["input_offsets"])
            self.stage1_info = {"head_checkpoint": str(s["head_checkpoint"])}
            return model.stage1
        weights = os.path.join(self.m["weights_root"], s["name"], "model.safetensors") if self.m["weights_root"] else None
        model = Stage1HeadModel(s["name"], weights, load_weights=weights is not None,
                                backbone_checkpoint=s["backbone_checkpoint"] or None, pose_scale=s["pose_scale"],
                                kappa=s["kappa"], exposure=False)
        self.stage1_info = {"backbone_checkpoint": model.backbone_checkpoint, "name": s["name"]}
        return model.stage1

    def build_model(self):
        from ..models.diffusion.model import Stage2Model, VideoVAE, build_dit
        from ..models.diffusion.wan_dit import CONFIGS

        m = self.m
        if m["dit"] == "tiny":
            dit = build_dit("tiny", None, m["grad_checkpoint"])
            text = torch.zeros(4, CONFIGS["tiny"]["text_dim"])
            vae = self.tiny_vae()
        else:
            from safetensors.torch import load_file

            folder = os.path.join(m["weights_root"], m["dit"])
            dit = build_dit(m["dit"], os.path.join(folder, "diffusion_pytorch_model.safetensors"), m["grad_checkpoint"])
            prompt = m["prompt"] if os.path.isabs(m["prompt"]) else os.path.join(REPO, m["prompt"])
            text = load_file(prompt)["prompt"].float()
            vae = VideoVAE(os.path.join(folder, "Wan2.1_VAE.pth"))
        model = Stage2Model(self.build_stage1(), dit, vae, text, cond_every=m["cond_every"], use_depth=m["use_depth"],
                            scope=m["scope"], amp_dtype=torch.bfloat16 if m["amp"] else None,
                            paste=self.paste, paste_init_scale=float(m["paste"]["init_scale"]),
                            paste_init_noise=float(m["paste"]["init_noise"]))
        self.checkpoint_skip = model.frozen_prefixes()
        return model

    @staticmethod
    def tiny_vae():
        from ..models.diffusion.toy_vae import ToyVAE

        return ToyVAE()

    def param_groups(self, model):
        parts = model.param_groups()
        paste = list(model.cond.paste.parameters()) if model.cond.paste is not None else []
        if paste and self.m["paste"]["lr"]:
            ids = {id(p) for p in paste}
            parts["new"] = [p for p in parts["new"] if id(p) not in ids]
        else:
            paste = []
        groups = [{"name": "new", "params": parts["new"], "lr": self.m["lr_new"]},
                  {"name": "paste", "params": paste, "lr": self.m["paste"]["lr"]},
                  {"name": "pretrained", "params": parts["pretrained"], "lr": self.m["lr_pretrained"]}]
        return [g for g in groups if g["params"]]

    # ------------------------------------------------------------------ data
    def _dataset(self, split, logs, **over):
        from ..data.stage2_dataset import Stage2Dataset

        d = self.d
        args = dict(chase_root=d["chase_root"], video_root=d["video_root"], clip_frames=d["clip_frames"],
                    cond_every_frames=4 * int(self.m["cond_every"]), size=tuple(d["size"]),
                    start_stride=d["start_stride"], kinds=d["kinds"], alpha_min=self.l["alpha_min"],
                    empty_alpha=self.l["empty_alpha"], confidence=self.l["confidence"],
                    paste_root=d["paste_root"], min_travel_m=d["min_travel_m"], min_shift_m=d["min_shift_m"],
                    input_offsets=self.input_offsets(), front_center_mode=d["front_center_mode"])
        args.update(over)
        return Stage2Dataset(d["root"], split, logs, **args)

    def train_logs(self) -> list:
        return read_logs(self.d["train_logs"], self.d["train_first"])

    def eval_logs(self) -> list:
        return read_logs(self.d["eval_logs"], self.d["eval_first"]) if self.d["eval_logs"] else []

    def build_train_dataset(self):
        dataset = self._dataset(self.d["train_split"], self.train_logs())
        if dataset.skipped:
            raise RuntimeError(f"training logs that are not ready: {dataset.skipped}")
        if len(dataset) == 0:
            raise RuntimeError("no training clips: are the chase targets and the video frames complete?")
        return Retry(dataset, self.d["retries"])

    def build_eval_dataset(self):
        if not self.d["eval_logs"]:
            return None
        dataset = self._dataset(self.d["eval_split"], self.eval_logs(), start_stride=1,
                                with_context=bool(self.d["video_root"]), with_objects=True, with_other=True)
        if dataset.skipped:
            raise RuntimeError(f"evaluation logs that are not ready: {dataset.skipped}")
        if not dataset.starts:
            raise RuntimeError("no evaluation clips: are the chase targets and the video frames complete?")
        starts = self.eval_starts(dataset, self.d["eval_clips"], bool(self.d["eval_moving"]))
        return Subset(dataset, self.eval_choice(dataset.variants, starts))

    @staticmethod
    def eval_starts(dataset, n: int, moving: bool = True) -> list:
        """``n`` clip starts spread evenly over all clips or, with ``moving``, over the clips in which the
        vehicle moves (all clips if it never does): a clip at a standstill says nothing about whether the
        model follows its conditions. Without ``moving`` the choice is that of the runs made before the
        pasted input existed, so their numbers stay comparable."""
        pool = (dataset.moving_starts() if moving else []) or list(range(len(dataset.starts)))
        if not moving:
            n = max(1, int(n))
        else:
            n = max(1, min(int(n), len(pool)))
        return [pool[i] for i in np.linspace(0, len(pool) - 1, n + 2)[1:-1].round().astype(int)]

    @staticmethod
    def eval_choice(variants: list, starts) -> list:
        """Sample indices of the evaluation clips: the chase camera and a real camera in turn when both
        exist (the real camera changes from clip to clip), otherwise the first variant."""
        n_var = len(variants)
        real = [k for k, v in enumerate(variants) if v >= 0]
        chase = [k for k, v in enumerate(variants) if v < 0]
        chosen = []
        for k, s in enumerate(starts):
            if chase and real:
                variant = chase[0] if k % 2 == 0 else real[(k // 2) % len(real)]
            else:
                variant = (real[(k) % len(real)] if real else chase[0])
            chosen.append(int(s) * n_var + variant)
        return chosen

    def checkpoint_extra(self) -> dict:
        def digest(ids):
            return hashlib.sha256("\n".join(ids).encode()).hexdigest()

        train = self.train_logs()
        return {"data_lists": {"train_split": self.d["train_split"], "train_logs": len(train),
                               "train_sha256": digest(train)}, "stage1": self.stage1_info}

    # ------------------------------------------------------------------ training
    def loss_weight(self, batch, empty_mode: str | None = None) -> torch.Tensor:
        """The weight of every latent position; ``empty_mode`` None = that of the run (``loss.empty``)."""
        conf = D.temporal_pool(batch["conf"].float())
        supervise = batch["supervise"].float()[:, None].expand_as(conf)
        empty = D.temporal_pool(batch["empty"].float()) if "empty" in batch else None
        future = (D.temporal_pool(batch["future"].float())
                  if "future" in batch and self.l["future"] == "skip" else None)
        return D.confidence_weight(conf, supervise, self.l["w_min"], self.l["c_ref"], empty, empty_mode or self.l["empty"],
                                   future, self.l["mode"])

    def draw_drops(self, B: int):
        """Which samples train without the camera features and which without the pasted image: (drop,
        drop_paste), each (B,) bool on the CPU; drop_paste is None for a model without a pasted input.
        One number per sample decides: below ``paste.drop_both`` neither is given, then the rest of
        ``drop_prob`` loses the features only, then the rest of ``paste.drop_prob`` the pasted image only."""
        u = torch.rand(B)
        p_feat = float(self.m["drop_prob"])
        if not self.paste:
            return u < p_feat, None
        both = min(float(self.m["paste"]["drop_both"]), p_feat, float(self.m["paste"]["drop_prob"]))
        p_paste = float(self.m["paste"]["drop_prob"])
        return u < p_feat, (u < both) | ((u >= p_feat) & (u < p_feat + p_paste - both))

    def training_step(self, model, batch, step):
        B = batch["images"].shape[0]
        dev = batch["images"].device
        sigma, level_weight = schedule.draw_levels(B, self.m["shift"], self.m["sigma_weighting"], device=dev)
        drop, drop_paste = self.draw_drops(B)
        drop = drop.to(dev)
        out = model(batch, sigma, None, drop, None if drop_paste is None else drop_paste.to(dev))
        weight = self.loss_weight(batch)
        loss, per = D.weighted_flow_loss(out["pred"], out["target"], weight, level_weight)
        logs = {"mean_weight": float(weight.mean()), "sigma": float(sigma.mean())}
        for name, kind in (("chase", 0), ("real", 1)):
            pick = batch["kind"] == kind
            if bool(pick.any()):
                logs[f"loss_{name}"] = float(per[pick].mean())
                logs[f"weight_{name}"] = float(weight[pick].mean())
        self.step = step + 1
        return loss, logs

    # ------------------------------------------------------------------ evaluation
    def summary(self, m: dict) -> str:
        head = "  ".join(f"{k} {v:.4f}" for k, v in m.items() if isinstance(v, float) and "/" not in k)
        check = "  ".join(f"{k} {v:.4f}" for k, v in m.items() if isinstance(v, float) and k.startswith("chk/"))
        return head + ("\n    check (noise 0.3 / 0.6 / 0.9): " + check if check else "")

    @staticmethod
    def other_batch(batch: dict, keys) -> dict:
        """``batch`` with the entries ``keys`` replaced by those of the partner clip (``other_<key>``)."""
        return {**batch, **{key: batch[f"other_{key}"] for key in keys if f"other_{key}" in batch}}

    @torch.no_grad()
    def condition_check(self, model, batch: dict, latents: torch.Tensor, noise: torch.Tensor, weight: torch.Tensor,
                        sigmas=CHECK_SIGMAS) -> dict:
        """The loss of one clip (a batch of 1 with the ``other_`` entries of the dataset) under every
        combination of conditions that says whether the model uses them.

        Returns {condition: {sigma: (weighted error sum, weight sum, the same on object boxes)}} as floats.
        Conditions: right; no_feat (null tokens), other_feat (the partner's camera inputs); with a pasted
        input also no_paste (zeros), other_paste (the partner's rendering) and none (neither). Target and
        noise are the same in all of them. The conditions are computed once and combined, so the stage-1
        network runs twice per clip, not once per number."""
        from ..data.stage2_dataset import FEATURE_KEYS, PASTE_KEYS

        dev = latents.device
        F_lat = latents.shape[2]
        tgt_hw = (latents.shape[-2] * model.vae_stride, latents.shape[-1] * model.vae_stride)
        has_other = bool(batch["has_other"][0]) if "has_other" in batch else False
        one = torch.ones(latents.shape[0], dtype=torch.bool, device=dev)
        feats = {"right": model.feature_conditions(batch, F_lat, tgt_hw),
                 "none": model.feature_conditions(batch, F_lat, tgt_hw, one)}
        if has_other:
            feats["other"] = model.feature_conditions(self.other_batch(batch, FEATURE_KEYS), F_lat, tgt_hw)
        if model.paste:
            pastes = {"right": model.paste_input(batch, latents), "none": None}
            if has_other:
                pastes["other"] = model.paste_input(self.other_batch(batch, PASTE_KEYS))
        else:
            pastes = {"right": None}
        extras = {k: model.extra_embedding(batch, F_lat, tgt_hw, v) for k, v in pastes.items()}
        combos = {"right": ("right", "right"), "no_feat": ("none", "right"), "other_feat": ("other", "right")}
        if model.paste:
            combos.update({"no_paste": ("right", "none"), "other_paste": ("right", "other"), "none": ("none", "none")})
        objects = weight * D.temporal_pool(batch["objects"].float()) if "objects" in batch else None
        target = schedule.velocity_target(latents, noise)
        out = {}
        for name, (f, p) in combos.items():
            if f not in feats or p not in extras:
                continue
            out[name] = {}
            for s in sigmas:
                sigma = torch.full((latents.shape[0],), float(s), device=dev)
                pred = model.denoise(schedule.add_noise(latents, noise, sigma), sigma, *feats[f], extras[p])
                num, den = D.weighted_error_sums(pred, target, weight)
                row = [float(num.sum()), float(den.sum())]
                if objects is not None:
                    num, den = D.weighted_error_sums(pred, target, objects)
                    row += [float(num.sum()), float(den.sum())]
                out[name][float(s)] = tuple(row)
        return out

    @staticmethod
    def check_numbers(checks: list) -> dict:
        """Means over clips of what ``condition_check`` returned: chk/<c> (noise up to 0.9), chk_hi/<c>
        (above), chk_obj/<c> (all levels, object boxes). A mean over clips and levels of per-clip losses,
        like ``loss_chase``; for objects the sums are pooled first, since a clip may show none. Only clips
        that have every condition count (one without a partner has no "other"), so that all conditions are
        means over the same clips; chk_clips says how many those are."""
        out = {}
        names = sorted({name for c in checks for name in c})
        checks = [c for c in checks if all(name in c for name in names)]
        if checks:
            out["chk_clips"] = float(len(checks))
        for name in names:
            rows = [c[name] for c in checks if name in c]
            for key, pick in (("chk", lambda s: s <= 0.9), ("chk_hi", lambda s: s > 0.9)):
                values = [r[s][0] / max(r[s][1], 1e-6) for r in rows for s in r if pick(s)]
                if values:
                    out[f"{key}/{name}"] = float(np.mean(values))
            per_level = {}
            for r in rows:
                for s, v in r.items():
                    if len(v) == 4:
                        acc = per_level.setdefault(s, [0.0, 0.0])
                        acc[0] += v[2]
                        acc[1] += v[3]
            values = [n / d for n, d in per_level.values() if d > 1e-3]
            if values:
                out[f"chk_obj/{name}"] = float(np.mean(values))
        return out

    @torch.no_grad()
    def evaluate(self, model, loader, device) -> dict:
        """One clip at a time (the trainer's ``eval_batch_size`` 1). The keys are listed in the module text.

        The losses here always use the "fill" weights (trusted places only; everything but the ego vehicle
        for ``loss.mode: full``), whatever ``loss.empty`` is, so that they mean the same in a "blank" and in
        a "fill" run and can be compared between them."""
        sums, counts = {}, {}

        def add(key, value):
            if value is None:
                return
            sums[key] = sums.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1

        out_dir = os.path.join(self.run_dir, "samples", f"step_{self.step:08d}") if self.run_dir else None
        checks = []
        n_sample = self.s["clips"]
        for n, batch in enumerate(loader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if batch["images"].shape[0] != 1:
                raise ValueError("stage-2 evaluation takes one clip at a time (eval_batch_size: 1)")
            gen = torch.Generator().manual_seed(1000 + n)
            latents = model.latents_of(batch)
            weight = self.loss_weight(batch, "fill")
            noise = torch.randn(latents.shape, generator=gen).to(device)
            chase = int(batch["kind"][0]) == 0
            name = "chase" if chase else "real"
            check = self.condition_check(model, batch, latents, noise, weight)
            if chase:
                checks.append(check)
            for s, row in check["right"].items():
                if s <= 0.9:
                    add("loss", row[0] / max(row[1], 1e-6))
                    add(f"loss_{name}", row[0] / max(row[1], 1e-6))
            if not (out_dir and self.s["enabled"]) or (n_sample is not None and n >= int(n_sample)):
                continue
            T = batch["target"].shape[1]
            hw = tuple(batch["target"].shape[-2:])
            settings = dict(steps=self.s["steps"], guidance=self.s["guidance"], shift=self.s["shift"])
            start = torch.randn(latents.shape, generator=gen)
            video = model.decode(model.sample(batch, T, hw, noise=start, **settings))[0]
            target = batch["target"][0]
            numbers = picture_metrics(video, target, batch["conf"][0], batch["empty"][0], batch["supervise"][0],
                                      chase, self.l["c_ref"], batch["future"][0] if "future" in batch else None)
            for key, value in numbers.items():
                if key == "background":
                    continue
                add(key if key.startswith("empty") else f"{key}_{name}", value)
            keep = to_pixels(batch["supervise"][0], T, hw) > 0.999
            trusted = keep & (to_pixels(batch["conf"][0], T, hw) >= self.l["c_ref"])
            panels = [batch["context"][0]] if "context" in batch else []
            if chase:
                add("psnr_vae_chase", psnr_where(model.decode(latents)[0], target, trusted))
            if model.paste and chase:
                add("psnr_input_chase", psnr_where(batch["paste"][0], target, trusted))
                if "future" in batch:
                    seen = trusted & (to_pixels(batch["future"][0], T, hw) < 0.001)
                    add("psnr_input_seen_chase", psnr_where(batch["paste"][0], target, seen))
                panels.append(batch["paste"][0])
            panels += [target, video]
            if (model.paste and chase and bool(batch["has_other"][0]) and n < int(self.s["swap_clips"])):
                from ..data.stage2_dataset import PASTE_KEYS

                swapped = model.decode(model.sample(self.other_batch(batch, PASTE_KEYS), T, hw, noise=start, **settings))[0]
                add("swap_to_other", psnr_where(swapped, batch["other_target"][0], keep))
                add("swap_to_own", psnr_where(swapped, target, keep))
                panels += [batch["other_paste"][0], swapped]
            frames = np.concatenate([p.permute(0, 2, 3, 1).cpu().numpy() for p in panels], axis=2)
            folder = os.path.join(out_dir, name)
            os.makedirs(folder, exist_ok=True)
            cam = "chase" if chase else CAMS[int(batch["tgt_cam"][0])]
            tag = f"{n:02d}_{cam}_{str(batch['log_id'][0])[:8]}_{int(batch['moment'][0]):04d}"
            write_video(os.path.join(folder, tag + ".mp4"), frames)
            write_sheet(os.path.join(folder, tag + ".jpg"), frames)
        out = {k: sums[k] / counts[k] for k in sorted(sums)}
        out.update(self.check_numbers(checks))
        return out


def load_trained_model(checkpoint: str, overrides: dict | None = None):
    """Rebuild the model of a stage2_diffusion run from its checkpoint (``last.pt``).

    Returns (model in evaluation mode on the CPU, task). The checkpoint holds the trained parts only; the
    frozen ones (stage-1 network, video autoencoder, text tokens) are built again from their own files, so
    ``overrides`` ({"model": {...}, "data": {...}}, merged over the stored configuration) must point at them
    when the paths of the machine the run was made on do not exist here.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = merge(dict(state["cfg"]), overrides or {})
    task = Stage2DiffusionTask(cfg)
    model = task.build_model()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    missing = [k for k in missing if not k.startswith(tuple(task.checkpoint_skip))]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    task.step = int(state.get("step", 0))
    return model.eval(), task
