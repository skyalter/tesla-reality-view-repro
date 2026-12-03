"""Stage 2 with the fixed time structure: the chase view is drawn chunk by chunk (8 frames), each chunk
starting from the previous one with noise added, from camera features placed on the picture.

    model   ``models/diffusion/chunk_model.py`` (frozen stage-1 network, frozen video autoencoder, Wan2.1
            diffusion backbone, the position-aligned conditioner of ``canvas.py``)
    data    ``data/chunk_dataset.py``: 17 frames [lead | previous chunk | current chunk], 8 feature moments
    step    draw where on the path (tau), the history noise (s) and which samples are first chunks (no
            history); predict; squared error on the current chunk, weighted by the confidence of the target

Every evaluation makes one table (``<run_dir>/samples/step_<n>/check_table.md``, the numbers also in
``eval_log.jsonl``). On fixed clips in which the vehicle moves, with fixed noise:

  the error of the clean latents the prediction implies (sigma^2 x the loss: comparable between noise levels
  and between rows), at four places of the denoising path (tau = 1 is the start), for
    right        everything as it should be
    no_feat      no camera features
    other_image  the features (image content) of another place, the geometry (depth, poses) of this clip
    other_pose   the features of this clip, the geometry of another place
    shuffled     the features of this clip handed to the wrong patches
    no_hist      no previous chunk: generated as a first chunk (at the same noise levels; its input then
                 still holds part of the clean answer, so this row says little here: see its PSNR below)
    other_hist   the previous chunk of another place
    no_paste, other_paste   with a pasted input only
    copy_prev    not the model: the previous chunk taken as the answer (no noise level)
  each over three regions: the trusted places, moving objects (annotated boxes that move), and what is new
  against the previous chunk (the target has content where the previous chunk, moved by the poses, has none);

  PSNR in pixels of the 8 frames of the current chunk, same regions, for
    model        sampled from the noised previous chunk
    no_hist      sampled as a first chunk
    other_feat   sampled with the camera features of another place (also against that place's target)
    copy_prev, warp_prev, paste   baselines through the same autoencoder path as the model output: the
                 previous chunk as it is, the previous chunk moved to the present by the poses (road-plane
                 assumption), and the pasted rendering (with a pasted input)
    ceiling      the target itself through the autoencoder.

"Another place" is a partner clip chosen by distance driven (``pick_partner``).
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset

from ..engine.config import merge
from ..losses import diffusion as D
from ..models.diffusion import schedule
from .stage1_backbone import REPO, Retry, read_logs
from .stage2_diffusion import Stage2DiffusionTask, psnr_where, to_pixels, write_sheet, write_video

DEFAULTS = {
    "model": {
        "dit": "wan2.1-t2v-1.3b",       # or "tiny" (random small network for tests; needs no weights)
        "weights_root": None,
        "prompt": "assets/stage2_prompt.safetensors",
        "stage1": {"name": "da3-large-1.1", "head_checkpoint": None, "backbone_checkpoint": None,
                   "pose_scale": 20.0, "kappa": 1.0},
        "scope": "adapters+self_attn",  # adapters | adapters+self_attn | full
        "grad_checkpoint": True,
        "amp": True,
        "lr_new": 1.0e-4,
        "lr_pretrained": 1.0e-4,
        "shift": 5.0,                   # shift of the places on the path drawn in training
        "features": {
            "align": "ego_motion",      # ego_motion: every feature moment is moved to the time of the latent
                                        # frame | own_time: each moment as seen at its own time
            "reduce_dim": 192,          # channels of a patch feature when it is placed on the picture
            "init_scale": 0.1,          # size of the new input at the start, relative to the patch embedding
            "drop_prob": 0.1,           # share of samples trained without camera features
            "cross_attention": False,   # also the old feature cross-attention
            "use_depth": True,          # (cross-attention only) its token geometry uses the depth head
        },
        "history": {
            "sigma": [0.7, 0.7],        # noise added to the previous chunk in training: uniform in this range
            "first_prob": 0.2,          # share of samples trained as first chunks (no history, pure noise)
            "context": "none",          # none | prev | lead+prev: earlier latent frames kept as reference frames
            "context_sigma": 0.0,       # noise level at which the reference frames are shown
        },
        "paste": {"enabled": False, "init_scale": 0.1, "init_noise": 0.1, "drop_prob": 0.0},
    },
    "data": {
        "root": None,
        "chase_root": None,             # the targets (output of scripts/render_targets.py)
        "history_root": None,           # where the previous chunk is read from; None = chase_root
        "paste_root": None,             # the pasted rendering (model.paste); may be chase_root
        "video_root": None,             # front-center photos next to the samples (pictures only)
        "train_split": "train",
        "train_logs": "data_lists/av2_train_stage1.txt",
        "train_first": None,
        "eval_split": "val",
        "eval_logs": None,              # None = no evaluation
        "eval_first": None,
        "eval_clips": 8,                # evaluation clips from the evaluation logs
        "eval_train_clips": 0,          # ... and from the training logs (reported apart, suffix _train)
        "size": [832, 480],
        "start_stride": 1,
        "min_travel_m": 1.2,            # evaluation: a clip (0.85 s) counts as moving from this distance on
        "min_shift_m": 15.0,            # evaluation: "another place" starts at least this far away
        "road_z": -0.33,                # height of the road in the ego frame, for the moved previous chunk
        "input_offsets": None,
        "front_center_mode": "crop",
        "retries": 3,
    },
    "loss": {
        "empty": "fill", "confidence": "soft", "w_min": 0.0, "c_ref": 0.5, "alpha_min": 0.5, "empty_alpha": 0.05,
        "mode": "confidence",           # confidence | full
        "future": "skip",
        "frames": "current",            # current | all: with reference frames shown with noise, score them too
    },
    "sample": {"steps": 20, "shift": 5.0, "history_sigma": None,    # None = the middle of model.history.sigma
               "guidance": 1.0, "enabled": True, "clips": 4},
}

CHECK_TAUS = (0.25, 0.5, 0.75, 1.0)
REGIONS = ("", "_mov", "_new")          # trusted places, moving objects, new against the previous chunk
REGION_NAMES = {"": "trusted", "_mov": "moving objects", "_new": "new against the previous chunk"}


class Stage2ChunkTask(Stage2DiffusionTask):
    def __init__(self, cfg: dict):          # noqa: D107 - does not call the parent's: other defaults and checks
        self.cfg = cfg
        self.m = merge(DEFAULTS["model"], cfg.get("model") or {})
        self.d = merge(DEFAULTS["data"], cfg.get("data") or {})
        self.l = merge(DEFAULTS["loss"], cfg.get("loss") or {})
        self.s = merge(DEFAULTS["sample"], cfg.get("sample") or {})
        if self.l["empty"] not in D.EMPTY_MODES or self.l["mode"] not in D.WEIGHT_MODES:
            raise ValueError("loss.empty or loss.mode has an unknown value")
        if self.l["frames"] not in ("current", "all"):
            raise ValueError("loss.frames must be current or all")
        self.paste = bool(self.m["paste"]["enabled"])
        if self.paste and not self.d["paste_root"]:
            raise ValueError("model.paste.enabled needs data.paste_root")
        if not self.paste:
            self.d["paste_root"] = None
        lo, hi = (float(x) for x in self.m["history"]["sigma"])
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError("model.history.sigma must be a range within (0, 1]")
        self.sigma_range = (lo, hi)
        if not self.d["root"] or not self.d["chase_root"]:
            raise ValueError("data.root and data.chase_root must be set")
        if self.m["dit"] != "tiny" and not self.m["weights_root"]:
            raise ValueError("model.weights_root is not set")
        self.seed = int(cfg.get("seed", 0))
        self.run_dir = cfg.get("run_dir")
        self.checkpoint_skip = ()
        self.stage1_info = None
        self.step = 0
        self.eval_groups = []               # (name, number of clips) in the order of the evaluation dataset
        self._input_offsets = tuple(int(o) for o in self.d["input_offsets"]) if self.d["input_offsets"] else None

    def sample_sigma(self) -> float:
        s = self.s["history_sigma"]
        return float(s) if s is not None else 0.5 * (self.sigma_range[0] + self.sigma_range[1])

    # ------------------------------------------------------------------ model
    def build_model(self):
        from ..models.diffusion.chunk_model import ChunkModel, build_chunk_dit
        from ..models.diffusion.model import VideoVAE
        from ..models.diffusion.wan_dit import CONFIGS

        m, f, h = self.m, self.m["features"], self.m["history"]
        if m["dit"] == "tiny":
            dit = build_chunk_dit("tiny", None, m["grad_checkpoint"], f["cross_attention"])
            text = torch.zeros(4, CONFIGS["tiny"]["text_dim"])
            vae = self.tiny_vae()
        else:
            from safetensors.torch import load_file

            folder = os.path.join(m["weights_root"], m["dit"])
            dit = build_chunk_dit(m["dit"], os.path.join(folder, "diffusion_pytorch_model.safetensors"),
                                  m["grad_checkpoint"], f["cross_attention"])
            prompt = m["prompt"] if os.path.isabs(m["prompt"]) else os.path.join(REPO, m["prompt"])
            text = load_file(prompt)["prompt"].float()
            vae = VideoVAE(os.path.join(folder, "Wan2.1_VAE.pth"))
        model = ChunkModel(self.build_stage1(), dit, vae, text, scope=m["scope"],
                           amp_dtype=torch.bfloat16 if m["amp"] else None, reduce_dim=int(f["reduce_dim"]),
                           init_scale=float(f["init_scale"]), align=f["align"], context=h["context"],
                           context_sigma=float(h["context_sigma"]), paste=self.paste,
                           paste_init_scale=float(m["paste"]["init_scale"]),
                           paste_init_noise=float(m["paste"]["init_noise"]), cross_attention=bool(f["cross_attention"]),
                           use_depth=bool(f["use_depth"]))
        self.checkpoint_skip = model.frozen_prefixes()
        return model

    def param_groups(self, model):
        parts = model.param_groups()
        groups = [{"name": "new", "params": parts["new"], "lr": self.m["lr_new"]},
                  {"name": "pretrained", "params": parts["pretrained"], "lr": self.m["lr_pretrained"]}]
        return [g for g in groups if g["params"]]

    # ------------------------------------------------------------------ data
    def _dataset(self, split, logs, **over):
        from ..data.chunk_dataset import ChunkDataset

        d = self.d
        args = dict(chase_root=d["chase_root"], history_root=d["history_root"], paste_root=d["paste_root"],
                    video_root=d["video_root"], size=tuple(d["size"]), start_stride=d["start_stride"],
                    alpha_min=self.l["alpha_min"], empty_alpha=self.l["empty_alpha"], confidence=self.l["confidence"],
                    min_travel_m=d["min_travel_m"], min_shift_m=d["min_shift_m"], road_z=d["road_z"],
                    input_offsets=self.input_offsets(), front_center_mode=d["front_center_mode"])
        args.update(over)
        return ChunkDataset(d["root"], split, logs, **args)

    def build_train_dataset(self):
        dataset = self._dataset(self.d["train_split"], self.train_logs())
        if dataset.skipped:
            raise RuntimeError(f"training logs that are not ready: {dataset.skipped}")
        if len(dataset) == 0:
            raise RuntimeError("no training clips: are the chase targets (and history images) complete?")
        return Retry(dataset, self.d["retries"])

    def build_eval_dataset(self):
        if not self.d["eval_logs"]:
            return None
        parts, self.eval_groups = [], []
        todo = [("", self.d["eval_split"], self.eval_logs(), int(self.d["eval_clips"])),
                ("_train", self.d["train_split"], self.train_logs(), int(self.d["eval_train_clips"]))]
        for name, split, logs, n in todo:
            if n <= 0:
                continue
            dataset = self._dataset(split, logs, start_stride=1, with_objects=True, with_other=True,
                                    with_baseline=True, with_context=bool(self.d["video_root"]))
            if dataset.skipped:
                raise RuntimeError(f"evaluation logs that are not ready: {dataset.skipped}")
            if not dataset.starts:
                raise RuntimeError("no evaluation clips: are the chase targets complete?")
            starts = self.eval_starts(dataset, n, True)
            parts.append(Subset(dataset, starts))
            self.eval_groups.append((name, len(starts)))
        return ConcatDataset(parts)

    # ------------------------------------------------------------------ training
    def loss_weight(self, batch: dict, roles, first: bool, gen, empty_mode: str | None = None) -> torch.Tensor:
        """The weight of every position of the latent frames of a sequence, (B, J, h, w). Reference frames
        count only with ``loss.frames: all`` and only when they are shown with noise."""
        from ..models.diffusion.chunk_model import latent_maps

        conf = latent_maps(batch["conf"], roles, first)
        supervise = batch["supervise"].float()[:, None].expand_as(conf)
        empty = latent_maps(batch["empty"], roles, first) if "empty" in batch else None
        future = (latent_maps(batch["future"], roles, first)
                  if "future" in batch and self.l["future"] == "skip" else None)
        weight = D.confidence_weight(conf, supervise, self.l["w_min"], self.l["c_ref"], empty,
                                     empty_mode or self.l["empty"], future, self.l["mode"])
        keep = [bool(g) or (self.l["frames"] == "all" and float(self.m["history"]["context_sigma"]) > 0) for g in gen]
        return weight * torch.tensor(keep, device=weight.device, dtype=weight.dtype).view(1, -1, 1, 1)

    def draw(self, B: int):
        """What is random in a step, per sample: (tau, s, first, drop, drop_paste), on the CPU."""
        tau, _ = schedule.draw_levels(B, self.m["shift"], "none")
        lo, hi = self.sigma_range
        s = lo + (hi - lo) * torch.rand(B)
        first = torch.rand(B) < float(self.m["history"]["first_prob"])
        drop = torch.rand(B) < float(self.m["features"]["drop_prob"])
        drop_paste = (torch.rand(B) < float(self.m["paste"]["drop_prob"])) if self.paste else None
        return tau, s, first, drop, drop_paste

    def training_step(self, model, batch, step):
        from ..models.diffusion.chunk_model import subset

        B = batch["images"].shape[0]
        dev = batch["images"].device
        tau, s, first, drop, drop_paste = self.draw(B)
        groups = model(batch, tau.to(dev), s.to(dev), first.to(dev), drop.to(dev),
                       None if drop_paste is None else drop_paste.to(dev))
        loss, logs, weights = 0.0, {}, 0.0
        for g in groups:
            sub = subset(batch, g["index"])
            weight = self.loss_weight(sub, g["roles"], g["first"], g["gen"])
            part, per = D.weighted_flow_loss(g["pred"], g["target"], weight)
            n = g["index"].numel()
            loss = loss + part * (n / B)
            weights += float(weight.mean()) * n / B
            logs["loss_first" if g["first"] else "loss_hist"] = float(per.mean())
        logs.update(mean_weight=weights, tau=float(tau.mean()), first=float(first.float().mean()))
        self.step = step + 1
        return loss, logs

    # ------------------------------------------------------------------ evaluation
    def summary(self, m: dict) -> str:
        def pick(keys):
            return "  ".join(f"{k} {m[k]:.4f}" for k in keys if k in m)

        rows = ("right", "no_feat", "other_image", "other_pose", "shuffled", "no_hist", "other_hist", "copy_prev")
        return (pick(["loss"] + [f"psnr/{v}" for v in ("model", "no_hist", "copy_prev", "warp_prev", "paste", "ceiling")])
                + "\n    error at the start (tau 1): " + pick([f"err/{r}@1.00" for r in rows[:-1]] + ["err/copy_prev"]))

    @staticmethod
    def other_batch(batch: dict, keys) -> dict:
        return {**batch, **{key: batch[f"other_{key}"] for key in keys if f"other_{key}" in batch}}

    @torch.no_grad()
    def check_clip(self, model, batch: dict, seed: int, sample: bool) -> dict:
        """Everything the table needs from one clip (a batch of 1 from the evaluation dataset).

        Returns {"err": {row: {tau: [(error sum, weight sum) per region]}}, "psnr": {video: [per region]},
        "more": {name: number}, "videos": {name: uint8 (8, 3, H, W)}}."""
        from ..data.chunk_dataset import FEATURE_KEYS, PASTE_KEYS
        from ..models.diffusion.chunk_model import CHUNK_FRAMES, latent_maps

        dev = batch["images"].device
        s = self.sample_sigma()
        gen_cpu = torch.Generator().manual_seed(seed)
        has_other = bool(batch["has_other"][0]) if "has_other" in batch else False
        lat, lat1 = model.latents(batch, False), model.latents(batch, True)
        gen = torch.tensor(lat["gen"], device=dev)
        own = model.features(batch, 0)
        other = model.features(self.other_batch(batch, FEATURE_KEYS), 0) if has_other else None
        paste = model.paste_input(batch, lat) if model.paste else None
        conds = {"right": model.conditions(batch, [own], lat, paste),
                 "no_feat": model.conditions(batch, [None], lat, paste),
                 "shuffled": model.conditions(batch, [own], lat, paste, shuffle=True)}
        if has_other:
            conds["other_image"] = model.conditions(batch, [model.mix_features(other, own)], lat, paste)
            conds["other_pose"] = model.conditions(batch, [model.mix_features(own, other)], lat, paste)
            conds["other_feat"] = model.conditions(batch, [other], lat, paste)
        if model.paste:
            conds["no_paste"] = model.conditions(batch, [own], lat, None)
            if has_other:
                swapped = {**self.other_batch(batch, PASTE_KEYS), "paste_is_target": torch.zeros(1, dtype=torch.bool)}
                conds["other_paste"] = model.conditions(batch, [own], lat, model.paste_input(swapped, lat))
        cond1 = model.conditions(batch, [own], lat1, model.paste_input(batch, lat1) if model.paste else None)
        lats = {"right": lat}
        if has_other:
            frames = batch["other_history"] if "other_history" in batch else batch["other_target"][:, :1 + CHUNK_FRAMES]
            lats["other_hist"] = {**lat, "prev": model.vae.encode(frames)[:, :, 1:3]}

        # regions on the two latent frames of the current chunk
        cur = [3, 4]
        trusted = self.loss_weight(batch, cur, False, [True, True], "fill")
        content = batch["supervise"].float()[:, None] * (1.0 - latent_maps(batch["empty"], cur, False))
        regions = [trusted,
                   content * latent_maps(batch["moving"], cur, False) if "moving" in batch else torch.zeros_like(trusted),
                   content * latent_maps(batch["revealed"], cur, False) if "revealed" in batch else torch.zeros_like(trusted)]

        def sums(err):                                              # err (1, 2, h, w)
            return [(float((err * w).sum()), float(w.sum())) for w in regions]

        noise = torch.randn(lat["z"][:, :, gen].shape, generator=gen_cpu).to(dev)
        noise1 = torch.randn(lat1["z"].shape, generator=gen_cpu).to(dev)
        ctx_noise = torch.randn(lat["z"][:, :, ~gen].shape, generator=gen_cpu).to(dev)
        rows = [(name, lat, cond) for name, cond in conds.items() if name != "other_feat"]
        rows += [(name, lv, conds["right"]) for name, lv in lats.items() if name != "right"]
        out = {"err": {}, "psnr": {}, "more": {}, "videos": {}}
        one = torch.ones(1, device=dev)
        for name, lv, cond in rows:
            out["err"][name] = {}
            for tau in CHECK_TAUS:
                x, sigma, target, s_used = model.noisy(lv, one * tau, one * s, noise, ctx_noise)
                pred = model.denoise(x, sigma, s_used, cond)
                err = (pred - target).pow(2).mean(dim=1)[:, gen] * (tau * s) ** 2
                out["err"][name][tau] = sums(err)
        out["err"]["no_hist"] = {}
        for tau in CHECK_TAUS:                                      # a first chunk at the same noise levels
            x, sigma, target, s_used = model.noisy(lat1, one * tau * s, one, noise1)
            pred = model.denoise(x, sigma, s_used, cond1)
            out["err"]["no_hist"][tau] = sums((pred - target).pow(2).mean(dim=1)[:, 1:] * (tau * s) ** 2)
        zg = lat["z"][:, :, gen]
        out["err"]["copy_prev"] = {0.0: sums((lat["prev"] - zg).pow(2).mean(dim=1))}

        # how large the new input is next to the patch embedding, and how much of it follows the image
        x, *_ = model.noisy(lat, one, one * s, noise, ctx_noise)
        tgt_hw = (x.shape[-2] * model.vae_stride, x.shape[-1] * model.vae_stride)
        with model._autocast(dev):
            base = model.dit.patch_embedding(x[:, :, gen].to(model.dit.patch_embedding.weight.dtype)).float()
        canvas = model.canvas(own, batch["tgt_K"][0], tgt_hw, cur)
        out["more"]["canvas_rel"] = float(canvas.pow(2).mean().sqrt() / base.pow(2).mean().sqrt().clamp(min=1e-8))
        if has_other:
            swapped = model.canvas(model.mix_features(other, own), batch["tgt_K"][0], tgt_hw, cur)
            out["more"]["canvas_change"] = float((swapped - canvas).pow(2).mean().sqrt() / canvas.pow(2).mean().sqrt().clamp(min=1e-8))
        if not sample:
            return out

        # pixels: the 8 frames of the current chunk
        n = CHUNK_FRAMES
        target = batch["target"][0, -n:]
        hw = tuple(target.shape[-2:])

        def frames_of(x):                                           # per-frame maps (1, 17, h, w) -> (8, H, W)
            return to_pixels(x[0, -n:], n, hw)

        keep = to_pixels(batch["supervise"][0], n, hw) > 0.999
        masks = [keep & (frames_of(batch["conf"]) >= self.l["c_ref"]),
                 keep & (frames_of(batch["moving"]) > 0.5) if "moving" in batch else torch.zeros_like(keep),
                 keep & (frames_of(batch["revealed"]) > 0.5) if "revealed" in batch else torch.zeros_like(keep)]
        past = batch["history"] if "history" in batch else batch["target"][:, :1 + n]

        def through_codec(frames):                                  # (8, 3, H, W) put behind the history frames
            video = torch.cat([past, frames[None]], dim=1)
            return model.decode_chunk(lat["prefix"], model.vae.encode(video)[:, :, 3:5])[0]

        settings = dict(steps=int(self.s["steps"]), shift=float(self.s["shift"]))
        start = torch.randn(zg.shape, generator=gen_cpu)
        ctx = lat["z"][:, :, ~gen] if bool((~gen).any()) else None
        videos = {"model": model.decode_chunk(lat["prefix"], model.sample(conds["right"], zg.shape, lat["prev"], ctx, s,
                                                                         noise=start, **settings))[0]}
        start1 = torch.randn(lat1["z"].shape, generator=gen_cpu)
        videos["no_hist"] = model.decode_chunk(lat1["prefix"], model.sample(cond1, lat1["z"].shape, None, None,
                                                                           noise=start1, **settings))[0, -n:]
        if has_other:
            videos["other_feat"] = model.decode_chunk(lat["prefix"], model.sample(conds["other_feat"], zg.shape, lat["prev"],
                                                                                  ctx, s, noise=start, **settings))[0]
        videos["copy_prev"] = through_codec(past[0, 1:])
        if "warp_prev" in batch:
            videos["warp_prev"] = through_codec(batch["warp_prev"][0])
        if model.paste:
            videos["paste"] = through_codec(batch["paste"][0, -n:])
        videos["ceiling"] = model.decode_chunk(lat["prefix"], zg)[0]
        for name, video in videos.items():
            out["psnr"][name] = [psnr_where(video, target, m) for m in masks] + [psnr_where(video, target, keep)]
        if has_other:
            theirs = batch["other_target"][0, -n:]
            out["more"]["swap_to_other"] = psnr_where(videos["other_feat"], theirs, keep)
            out["more"]["swap_to_own"] = psnr_where(videos["other_feat"], target, keep)
            out["more"]["own_to_other"] = psnr_where(videos["model"], theirs, keep)
            out["more"]["swap_vs_model"] = psnr_where(videos["other_feat"], videos["model"], keep)
        out["videos"] = {"target": target, **videos}
        return out

    @staticmethod
    def table_numbers(clips: list, suffix: str = "") -> dict:
        """Means over clips of what ``check_clip`` returned, as flat names:
        err<region>/<row>@<tau>, psnr<region>/<video>, psnr_all/<video>, and the entries of "more".
        The trusted region is a mean over clips of per-clip means; for the two small regions the sums are
        pooled first (a clip may have none of them). Only clips that have every row count."""
        out = {}
        if not clips:
            return out
        names = sorted({name for c in clips for name in c["err"]})
        full = [c for c in clips if all(name in c["err"] for name in names)]
        out["chk_clips" + suffix] = float(len(full))
        for name in names:
            for tau in full[0]["err"][name] if full else ():
                tag = f"{name}@{tau:.2f}" if tau else name
                for r, region in enumerate(REGIONS):
                    cells = [c["err"][name][tau][r] for c in full]
                    if region == "":
                        values = [n / d for n, d in cells if d > 1e-6]
                        value = float(np.mean(values)) if values else None
                    else:
                        den = sum(d for _, d in cells)
                        value = sum(n for n, _ in cells) / den if den > 1e-3 else None
                    if value is not None:
                        out[f"err{region}{suffix}/{tag}"] = value
        for name in sorted({name for c in clips for name in c["psnr"]}):
            for r, region in enumerate(REGIONS + ("_all",)):
                values = [c["psnr"][name][r] for c in clips if name in c["psnr"] and c["psnr"][name][r] is not None]
                if values:
                    out[f"psnr{region}{suffix}/{name}"] = float(np.mean(values))
        for name in sorted({name for c in clips for name in c["more"]}):
            values = [c["more"][name] for c in clips if c["more"].get(name) is not None]
            if values:
                out[f"{name}{suffix}"] = float(np.mean(values))
        return out

    @staticmethod
    def table_text(numbers: dict, suffix: str = "", title: str = "") -> str:
        """The numbers of ``table_numbers`` as a Markdown table."""
        def get(key):
            return f"{numbers[key]:.4f}" if key in numbers else "-"

        rows = sorted({k.split("/", 1)[1].split("@")[0] for k in numbers if k.startswith(f"err{suffix}/")})
        order = ["right", "no_feat", "other_image", "other_pose", "shuffled", "no_hist", "other_hist", "no_paste",
                 "other_paste", "copy_prev"]
        rows = [r for r in order if r in rows] + [r for r in rows if r not in order]
        lines = [f"## {title}" if title else "", "",
                 f"Clips: {int(numbers.get('chk_clips' + suffix, 0))}. Error of the clean latents the prediction "
                 "implies (mean square, lower is better); tau 1.00 is the start of the denoising path. The row "
                 "no_hist is not comparable with the others here: a first chunk at the same noise level still "
                 "has part of the clean answer in its input. Compare it in the PSNR table.", "",
                 "| input | " + " | ".join(f"trusted, tau {t:.2f}" for t in CHECK_TAUS)
                 + " | moving objects, tau 1.00 | new against previous chunk, tau 1.00 |",
                 "|---|" + "---|" * (len(CHECK_TAUS) + 2)]
        for r in rows:
            if r == "copy_prev":
                cells = [get(f"err{suffix}/{r}")] * len(CHECK_TAUS) + [get(f"err_mov{suffix}/{r}"), get(f"err_new{suffix}/{r}")]
            else:
                cells = [get(f"err{suffix}/{r}@{t:.2f}") for t in CHECK_TAUS]
                cells += [get(f"err_mov{suffix}/{r}@1.00"), get(f"err_new{suffix}/{r}@1.00")]
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
        videos = sorted({k.split("/", 1)[1] for k in numbers if k.startswith(f"psnr{suffix}/")})
        order = ["model", "no_hist", "other_feat", "copy_prev", "warp_prev", "paste", "ceiling"]
        videos = [v for v in order if v in videos] + [v for v in videos if v not in order]
        if videos:
            lines += ["", "PSNR (dB) of the 8 frames of the current chunk; the baselines went through the same "
                      "autoencoder path as the model output.", "",
                      "| picture | trusted | moving objects | new against previous chunk | all but the ego vehicle |",
                      "|---|---|---|---|---|"]
            for v in videos:
                cells = [get(f"psnr{region}{suffix}/{v}").replace(".0000", "") for region in REGIONS + ("_all",)]
                lines.append(f"| {v} | " + " | ".join(c if c == "-" else f"{float(c):.2f}" for c in cells) + " |")
        more = [k for k in ("swap_to_other", "swap_to_own", "own_to_other", "swap_vs_model", "canvas_rel", "canvas_change")
                if k + suffix in numbers]
        if more:
            lines += ["", "| other numbers | |", "|---|---|"] + [f"| {k} | {numbers[k + suffix]:.3f} |" for k in more]
        return "\n".join(lines) + "\n"

    @torch.no_grad()
    def evaluate(self, model, loader, device) -> dict:
        """One clip at a time. The names of the numbers are listed in ``table_numbers`` and the module text;
        ``loss`` is the error of the row "right" averaged over the four places of the path."""
        out_dir = os.path.join(self.run_dir, "samples", f"step_{self.step:08d}") if self.run_dir else None
        groups = self.eval_groups or [("", 10 ** 9)]
        bounds = np.cumsum([n for _, n in groups])
        clips = {name: [] for name, _ in groups}
        counts = {name: 0 for name, _ in groups}
        for n, batch in enumerate(loader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if batch["images"].shape[0] != 1:
                raise ValueError("stage-2 evaluation takes one clip at a time (eval_batch_size: 1)")
            name = groups[int(np.searchsorted(bounds, n, side="right"))][0]
            do_sample = bool(out_dir and self.s["enabled"]) and (self.s["clips"] is None or counts[name] < int(self.s["clips"]))
            result = self.check_clip(model, batch, 1000 + n, do_sample)
            counts[name] += 1
            videos = result.pop("videos")
            clips[name].append(result)
            if videos:
                order = ["target", "model", "no_hist", "other_feat", "copy_prev", "warp_prev", "paste"]
                panels = [videos[k] for k in order if k in videos]
                if "context" in batch:
                    panels.insert(0, batch["context"][0, -panels[0].shape[0]:])
                frames = np.concatenate([p.permute(0, 2, 3, 1).cpu().numpy() for p in panels], axis=2)
                folder = os.path.join(out_dir, "val" if name == "" else name.strip("_"))
                os.makedirs(folder, exist_ok=True)
                tag = f"{n:02d}_{str(batch['log_id'][0])[:8]}_{int(batch['chunk_end'][0]):04d}"
                write_video(os.path.join(folder, tag + ".mp4"), frames)
                write_sheet(os.path.join(folder, tag + ".jpg"), frames, n=3)
                with open(os.path.join(folder, "PANELS.txt"), "w") as f:
                    f.write("left to right: " + ("front-center photo | " if "context" in batch else "")
                            + " | ".join(k for k in order if k in videos) + "\n")
        out, text = {}, []
        for name, _ in groups:
            numbers = self.table_numbers(clips[name], name)
            out.update(numbers)
            text.append(self.table_text(numbers, name, "evaluation logs" if name == "" else "training logs"))
        values = [out[f"err/right@{t:.2f}"] for t in CHECK_TAUS if f"err/right@{t:.2f}" in out]
        if values:
            out["loss"] = float(np.mean(values))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "check_table.md"), "w") as f:
                f.write(f"# Check table, step {self.step}\n\n" + "\n".join(text))
        return out


def load_trained_model(checkpoint: str, overrides: dict | None = None):
    """Rebuild the model of a stage2_chunk run from its checkpoint (``last.pt``): (model in evaluation mode on
    the CPU, task). ``overrides`` ({"model": {...}, "data": {...}}) replaces paths of the machine the run was
    made on."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = merge(dict(state["cfg"]), overrides or {})
    task = Stage2ChunkTask(cfg)
    model = task.build_model()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    missing = [k for k in missing if not k.startswith(tuple(task.checkpoint_skip))]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    task.step = int(state.get("step", 0))
    return model.eval(), task
