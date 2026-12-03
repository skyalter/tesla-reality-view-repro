#!/usr/bin/env python3
"""Generate a whole stretch of the chase view chunk by chunk with a trained stage2_chunk model.

    python scripts/rollout.py --checkpoint <run>/last.pt --out <dir> --split val --logs <log id> --chunks 12 \\
        --set data.root=<processed root> data.chase_root=<targets> model.weights_root=<weights dir> \\
              model.stage1.head_checkpoint=<last.pt of the stage1_head run>

The first chunk (9 frames: one lead frame and 8 frames) starts from pure noise. Every later chunk (8 frames)
starts from the previous chunk with noise added. Two ways of taking the previous chunk are run on the same
stretch with the same noise:

    own     the model's own output for the previous chunk: the real rollout. By default the output goes
            through pixels (``--own-as pixels``): its last 9 frames are encoded again exactly as the history
            of a training sample is. The autoencoder codes the same 8 frames differently when they are the
            first chunk after a lead frame (as the history is in training) and when 16 frames came before
            them (as the generated chunk is): about a quarter of the size of the latents. ``--own-as
            latents`` skips the round trip: the generated latents are the next history as they are, and
            all latents of the stretch are decoded in one go at the end.
    given   the rendering in data.history_root (the chase targets if that is not set), as in training: every
            chunk is generated on its own. The comparison shows how much is lost by feeding the model its
            own output.

``--history own`` or ``--history given`` runs only one of them. The camera features of every chunk are
those of its own 8 feature moments, read like a training sample.

Output in <out>/:
    <log>_<first frame>.mp4    panels from left to right: front-center photo (only with data.video_root) |
                               target | own | given     (PANELS.txt says which are there)
    <log>_<first frame>.jpg    four frames of the same, one below the other
    rollout.json               settings and, per chunk, the PSNR over the trusted places of: own, given,
                               "copy": the previous chunk of the target shown again (no model), and
                               "ceiling": the target through the autoencoder
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def stretch(dataset, log_id: str, first: int | None, chunks: int, chunk: int = 8):
    """Sample indices of ``chunks`` chunks that follow each other in one log: the k-th ends 8 k frames after
    the first. ``first``: first frame (index of the log's frame list) of the first sample; None = the
    earliest that leaves room for all chunks. Returns (indices, first)."""
    logs = {dataset.logs[li][0]: li for li, _ in dataset.starts}
    if log_id not in logs:
        raise SystemExit(f"{log_id}: no samples (not ready: {dataset.skipped})")
    where = {i0: n for n, (li, i0) in enumerate(dataset.starts) if li == logs[log_id]}
    candidates = sorted(where) if first is None else [first]
    for i0 in candidates:
        if all(i0 + chunk * k in where for k in range(chunks)):
            return [where[i0 + chunk * k] for k in range(chunks)], i0
    raise SystemExit(f"{log_id}: no stretch of {chunks} chunks" + ("" if first is None else f" from frame {first}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="last.pt (or a kept checkpoint) of a stage2_chunk run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None, help="default: the evaluation split of the run")
    ap.add_argument("--logs", nargs="+", required=True, help="log ids; one stretch is generated per log")
    ap.add_argument("--first", type=int, default=None,
                    help="first frame of the first sample (the first chunk ends 16 frames later); default: the earliest")
    ap.add_argument("--chunks", type=int, default=12, help="chunks to generate (12 = 9 + 11 x 8 frames = 4.85 s)")
    ap.add_argument("--history", choices=("both", "own", "given"), default="both")
    ap.add_argument("--own-as", choices=("pixels", "latents"), default="pixels",
                    help="how the model's own output becomes the next history (see above)")
    ap.add_argument("--history-sigma", type=float, default=None, help="noise added to the previous chunk; default: the run's")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-features", action="store_true", help="give the model no camera features (a control)")
    ap.add_argument("--no-context", action="store_true", help="no front-center photo panel")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="replace values of the stored configuration (may be given several times; a later one wins)")
    args = ap.parse_args()

    from torch.utils.data import default_collate

    from realityview.engine.config import apply_overrides
    from realityview.engine.trainer import to_device
    from realityview.models.diffusion.chunk_model import CHUNK_FRAMES, CONTEXTS, FIRST_FRAMES
    from realityview.tasks.stage2_chunk import load_trained_model
    from realityview.tasks.stage2_diffusion import psnr_where, to_pixels, write_sheet, write_video

    model, task = load_trained_model(args.checkpoint, apply_overrides({}, args.set))
    d, s_cfg = task.d, task.s
    split = args.split or d["eval_split"]
    dataset = task._dataset(split, list(args.logs), start_stride=1,
                            with_context=bool(d["video_root"]) and not args.no_context)
    steps = args.steps or int(s_cfg["steps"])
    shift = float(s_cfg["shift"]) if args.shift is None else args.shift
    sigma = task.sample_sigma() if args.history_sigma is None else args.history_sigma
    device = torch.device(args.device)
    model = model.to(device)
    modes = ("own", "given") if args.history == "both" else (args.history,)
    n_ctx = len(CONTEXTS[model.context])         # reference latent frames kept in front of the generated ones
    os.makedirs(args.out, exist_ok=True)
    records = []
    for log_id in args.logs:
        indices, first = stretch(dataset, log_id, args.first, args.chunks)
        t0 = time.time()
        own = None                                  # (1, 16, 3 + 2 (k - 1), h, w): the model's own latents so far
        own_frames = None                           # (1, n, 3, H, W): the model's own frames so far (--own-as pixels)
        frames = {m: [] for m in modes}             # decoded frames per mode, uint8 (n, 3, H, W)
        target, photo, masks, ceiling, copy = [], [], [], [], []
        for k, index in enumerate(indices):
            batch = to_device(default_collate([dataset[index]]), device)
            n = FIRST_FRAMES if k == 0 else CHUNK_FRAMES
            hw = tuple(batch["target"].shape[-2:])
            target.append(batch["target"][0, -n:])
            if "context" in batch:
                photo.append(batch["context"][0, -n:])
            keep = to_pixels(batch["supervise"][0], n, hw) > 0.999
            masks.append(keep & (to_pixels(batch["conf"][0, -n:], n, hw) >= task.l["c_ref"]))
            source = None if args.no_features else model.features(batch, 0)
            gen = torch.Generator().manual_seed(args.seed * 1000 + k)
            if k == 0:
                lat = model.latents(batch, True)
                paste = model.paste_input(batch, lat) if model.paste else None
                cond = model.conditions(batch, [source], lat, paste)
                noise = torch.randn(lat["z"].shape, generator=gen)
                own = model.sample(cond, lat["z"].shape, None, None, steps=steps, shift=shift, noise=noise)
                video = model.decode_chunk(lat["prefix"], own)[0]
                own_frames = video[None]
                for m in modes:
                    frames[m].append(video)
                ceiling.append(model.decode_chunk(lat["prefix"], lat["z"])[0])
                copy.append(None)
                continue
            lat = model.latents(batch, False)
            paste = model.paste_input(batch, lat) if model.paste else None
            cond = model.conditions(batch, [source], lat, paste)
            shape = (1, lat["z"].shape[1], 2, *lat["z"].shape[-2:])
            noise = torch.randn(shape, generator=gen)
            is_gen = torch.tensor(lat["gen"], device=device)
            if "given" in modes:
                ctx = lat["z"][:, :, ~is_gen] if n_ctx else None
                out = model.sample(cond, shape, lat["prev"], ctx, sigma, steps=steps, shift=shift, noise=noise)
                frames["given"].append(model.decode_chunk(lat["prefix"], out)[0])
            if "own" in modes and args.own_as == "pixels":
                hist = model.vae.encode(own_frames[:, -FIRST_FRAMES:])          # lead + previous chunk, as in training
                ctx = hist[:, :, list(CONTEXTS[model.context])] if n_ctx else None
                out = model.sample(cond, shape, hist[:, :, 1:3], ctx, sigma, steps=steps, shift=shift, noise=noise)
                video = model.decode_chunk(hist, out)
                frames["own"].append(video[0])
                own_frames = torch.cat([own_frames, video], dim=1)
            elif "own" in modes:
                ctx = own[:, :, -n_ctx:] if n_ctx else None
                out = model.sample(cond, shape, own[:, :, -2:], ctx, sigma, steps=steps, shift=shift, noise=noise)
                own = torch.cat([own, out], dim=2)
            ceiling.append(model.decode_chunk(lat["prefix"], lat["z"][:, :, is_gen])[0])
            copy.append(batch["target"][0, -2 * n:-n])
        if "own" in modes and args.own_as == "latents":
            whole = model.vae.decode(own)[0]                                    # 9 + 8 (chunks - 1) frames
            frames["own"] = [whole[:FIRST_FRAMES]] + list(whole[FIRST_FRAMES:].split(CHUNK_FRAMES))
        seconds = time.time() - t0

        per_chunk = []
        for k in range(len(indices)):
            row = {"chunk": k, "first_frame": first + 8 if k == 0 else first + 9 + 8 * k}
            for m in modes:
                row[m] = psnr_where(frames[m][k], target[k], masks[k])
            row["ceiling"] = psnr_where(ceiling[k], target[k], masks[k])
            row["copy"] = None if copy[k] is None else psnr_where(copy[k], target[k], masks[k])
            per_chunk.append(row)

        def mean(key, rows):
            values = [r[key] for r in rows if r.get(key) is not None]
            return float(np.mean(values)) if values else None

        later = per_chunk[1:]
        record = {"log_id": log_id, "first": first, "chunks": len(indices), "seconds": round(seconds, 1),
                  "chunks_per_second": round(len(indices) / seconds, 3),
                  "mean_after_first": {key: mean(key, later) for key in (*modes, "copy", "ceiling")},
                  "first_chunk": {key: per_chunk[0].get(key) for key in (*modes, "ceiling")},
                  "per_chunk": per_chunk}
        records.append(record)
        panels = [torch.cat(photo)] if photo else []
        panels += [torch.cat(target)] + [torch.cat(frames[m]) for m in modes]
        video = np.concatenate([p.permute(0, 2, 3, 1).cpu().numpy() for p in panels], axis=2)
        tag = f"{log_id[:8]}_{first:04d}"
        write_video(os.path.join(args.out, tag + ".mp4"), video)
        write_sheet(os.path.join(args.out, tag + ".jpg"), video, n=4)
        with open(os.path.join(args.out, "PANELS.txt"), "w") as f:
            f.write("left to right: " + " | ".join((["front-center photo"] if photo else []) + ["target"]
                                                   + [f"history: {m}" for m in modes]) + "\n")
        print(f"{tag}: {len(indices)} chunks in {seconds:.0f} s   after the first chunk: "
              + "  ".join(f"{k} {v:.2f}" for k, v in record["mean_after_first"].items() if v is not None), flush=True)
    with open(os.path.join(args.out, "rollout.json"), "w") as f:
        json.dump({"checkpoint": os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint))),
                   "step": task.step, "split": split, "steps": steps, "shift": shift, "history_sigma": sigma,
                   "seed": args.seed, "own_as": args.own_as, "features": not args.no_features, "stretches": records}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
