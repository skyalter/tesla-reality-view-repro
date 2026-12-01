#!/usr/bin/env python3
"""Sample videos from a trained stage-2 diffusion model.

    python scripts/sample_video.py --checkpoint <run>/last.pt --out <dir> \\
        --split val --logs <log id or list file> --clips 4 \\
        --set data.root=<processed root> data.chase_root=<render_targets output> \\
              model.weights_root=<weights dir> model.stage1.head_checkpoint=<last.pt of the stage1_head run>

The checkpoint holds the trained parts and the configuration of the run; ``--set`` replaces the paths in
it (they are those of the machine the run was made on). Clips are read like the training samples, so the
logs need the processed data and, for the chase camera, the output of scripts/render_targets.py (it gives
the camera and the picture to compare with); for a real camera (``--camera``) they need the output of
scripts/make_video_frames.py instead.

Output, per clip, in <out>/:
    <log>_<moment>_<camera>.mp4     panels from left to right: the front-center photo (only when
                                    data.video_root is set; ``--no-context`` leaves it out), the target
                                    (``--no-target`` leaves it out), the sample; for the chase camera the
                                    ego vehicle is laid over target and sample when the chase folder has
                                    ego_overlay.png (``--no-ego`` turns it off)
                                    A model with a pasted input (chase camera only; data.paste_root) also
                                    shows the pasted image, left of the target, and with ``--swap`` two
                                    more panels: the pasted image of another place (a partner clip, see
                                    ``pick_partner`` in realityview/data/stage2_dataset.py) and the sample
                                    made with it. ``--moving`` takes only clips in which the vehicle moves.
    <log>_<moment>_<camera>.jpg     four frames of the same, one below the other
    samples_<camera>.json           what was sampled, with which settings, and the numbers of every clip
                                    (``picture_metrics`` in realityview/tasks/stage2_diffusion.py) and
                                    their means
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


def lay_over(frames: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """frames (T, H, W, 3) uint8, overlay (H, W, 4) uint8 with straight alpha -> frames with the overlay."""
    a = overlay[None, :, :, 3:4].astype(np.float32) / 255.0
    out = overlay[None, :, :, :3].astype(np.float32) * a + frames.astype(np.float32) * (1.0 - a)
    return out.round().clip(0, 255).astype(np.uint8)


def read_overlay(folder: str, size) -> np.ndarray | None:
    import cv2

    from realityview.data.stage2_dataset import fit_image

    path = os.path.join(folder, "ego_overlay.png")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    return fit_image(np.ascontiguousarray(img[:, :, [2, 1, 0, 3]]), size)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="last.pt (or a kept checkpoint) of a stage2_diffusion run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None, help="default: the evaluation split of the run")
    ap.add_argument("--logs", nargs="+", default=None, help="a log list file or log ids; default: those of the run")
    ap.add_argument("--first", type=int, default=None, help="only the first N logs")
    ap.add_argument("--camera", default="chase", help='"chase" or the name of a real camera, e.g. ring_front_center')
    ap.add_argument("--clips", type=int, default=4, help="number of clips, spread evenly over the logs")
    ap.add_argument("--starts", type=int, nargs="+", default=None,
                    help="instead of --clips: positions in the list of clip starts (0 = the first clip)")
    ap.add_argument("--steps", type=int, default=None, help="default: that of the run")
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-target", action="store_true")
    ap.add_argument("--no-context", action="store_true", help="no front-center photo panel")
    ap.add_argument("--no-ego", action="store_true")
    ap.add_argument("--swap", action="store_true",
                    help="a model with a pasted input: also sample with the pasted image of another place")
    ap.add_argument("--moving", action="store_true", help="only clips in which the vehicle moves (data.min_travel_m)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="replace values of the stored configuration (may be given several times; a later one wins)")
    args = ap.parse_args()

    from torch.utils.data import default_collate

    from realityview.data.config import CAMS
    from realityview.engine.config import apply_overrides
    from realityview.engine.trainer import to_device
    from realityview.tasks.stage1_backbone import REPO, read_logs
    from realityview.data.stage2_dataset import PASTE_KEYS
    from realityview.tasks.stage2_diffusion import (load_trained_model, picture_metrics, psnr_where, to_pixels,
                                                    write_sheet, write_video)

    chase = args.camera == "chase"
    if not chase and args.camera not in CAMS:
        ap.error(f"--camera must be chase or one of {list(CAMS)}")
    model, task = load_trained_model(args.checkpoint, apply_overrides({}, args.set))
    d = task.d
    if model.paste and not chase:
        print(f"skipped {args.camera}: this model takes a pasted rendering of the chase view, it samples the "
              "chase camera only", flush=True)
        return 0
    swap = args.swap and model.paste
    split = args.split or d["eval_split"]
    if args.logs:
        one = args.logs[0]
        is_file = len(args.logs) == 1 and (os.path.isfile(one) or os.path.isfile(os.path.join(REPO, one)))
        logs = read_logs(one if is_file else args.logs, args.first)
    else:
        logs = (task.eval_logs() or task.train_logs())[:args.first]
    need = "data.chase_root" if chase else "data.video_root"
    if not d[need.split(".")[1]]:
        ap.error(f"{need} is not set (pass it with --set)")
    dataset = task._dataset(split, logs, start_stride=1, kinds="chase" if chase else "real",
                            with_context=bool(d["video_root"]) and not args.no_context, with_other=swap)
    if dataset.skipped:
        print(f"logs that are not ready, left out: {dataset.skipped}", flush=True)
    if not dataset.starts:
        raise SystemExit("no clips to sample")
    variant = dataset.variants.index(-1 if chase else list(CAMS).index(args.camera))
    if args.starts:
        starts = [s for s in args.starts if 0 <= s < len(dataset.starts)]
    elif args.moving:
        starts = task.eval_starts(dataset, args.clips)
    else:
        n = max(1, min(args.clips, len(dataset.starts)))
        starts = np.linspace(0, len(dataset.starts) - 1, n + 2)[1:-1].round().astype(int).tolist()
    if not starts:
        raise SystemExit(f"no clip to sample: --starts must be within 0..{len(dataset.starts) - 1}")
    has_context = dataset.context_root is not None
    s = task.s
    steps = args.steps or int(s["steps"])
    guidance = float(s["guidance"]) if args.guidance is None else args.guidance
    shift = float(s["shift"]) if args.shift is None else args.shift

    device = torch.device(args.device)
    model = model.to(device)
    os.makedirs(args.out, exist_ok=True)
    records = []
    for k, start in enumerate(starts):
        sample = dataset[int(start) * len(dataset.variants) + variant]
        batch = to_device(default_collate([sample]), device)
        target = batch["target"]
        T, hw = target.shape[1], tuple(target.shape[-2:])
        gen = torch.Generator().manual_seed(args.seed + k)
        t0 = time.time()
        start_noise = torch.randn((1, model.dit.out_dim, (T - 1) // 4 + 1, hw[0] // model.vae_stride,
                                   hw[1] // model.vae_stride), generator=gen)
        latents = model.sample(batch, T, hw, steps=steps, guidance=guidance, shift=shift, noise=start_noise)
        decoded = model.decode(latents)[0]
        video = decoded.permute(0, 2, 3, 1).cpu().numpy()
        seconds = time.time() - t0
        numbers = picture_metrics(decoded, target[0], batch["conf"][0], batch["empty"][0],
                                  batch["supervise"][0], chase, task.l["c_ref"],
                                  batch["future"][0] if "future" in batch else None)
        keep = to_pixels(batch["supervise"][0], T, hw) > 0.999
        more = []                                                       # panels between the photo and the target
        tail = []                                                       # panels after the sample
        if model.paste:
            trusted = keep & (to_pixels(batch["conf"][0], T, hw) >= task.l["c_ref"])
            numbers["psnr_input"] = psnr_where(batch["paste"][0], target[0], trusted)
            if "future" in batch:
                seen = trusted & (to_pixels(batch["future"][0], T, hw) < 0.001)
                numbers["psnr_input_seen"] = psnr_where(batch["paste"][0], target[0], seen)
            more.append(batch["paste"][0].permute(0, 2, 3, 1).cpu().numpy())
        if swap and bool(batch["has_other"][0]):
            other = {**batch, **{key: batch[f"other_{key}"] for key in PASTE_KEYS}}
            swapped = model.decode(model.sample(other, T, hw, steps=steps, guidance=guidance, shift=shift,
                                                noise=start_noise))[0]
            numbers["swap_to_other"] = psnr_where(swapped, batch["other_target"][0], keep)
            numbers["swap_to_own"] = psnr_where(swapped, target[0], keep)
            tail = [batch["other_paste"][0].permute(0, 2, 3, 1).cpu().numpy(), swapped.permute(0, 2, 3, 1).cpu().numpy()]
        numbers = {key: value for key, value in numbers.items() if value is not None}
        truth = target[0].permute(0, 2, 3, 1).cpu().numpy()
        li, i0 = dataset.starts[int(start)]
        if chase and not args.no_ego:
            overlay = read_overlay(dataset.chase[li]["folder"], (hw[1], hw[0]))
            if overlay is not None:
                video, truth = lay_over(video, overlay), lay_over(truth, overlay)
                more = [lay_over(x, overlay) for x in more]
                tail = [lay_over(x, overlay) for x in tail]
        panels = [batch["context"][0].permute(0, 2, 3, 1).cpu().numpy()] if has_context else []
        panels += more + ([] if args.no_target else [truth]) + [video] + tail
        frames = np.concatenate(panels, axis=2)
        name = f"{sample['log_id'][:8]}_{int(sample['moment']):04d}_{args.camera}"
        path = write_video(os.path.join(args.out, name + ".mp4"), frames)
        write_sheet(os.path.join(args.out, name + ".jpg"), frames)
        records.append({"file": os.path.basename(path), "log_id": sample["log_id"], "moment": int(sample["moment"]),
                        "camera": args.camera, "seed": args.seed + k, "seconds": round(seconds, 2), **numbers})
        shown = "  ".join(f"{key} {value:.3f}" for key, value in numbers.items() if isinstance(value, float))
        print(f"{os.path.basename(path)}: {T} frames, {seconds:.1f} s  {shown}", flush=True)
    means = {key: round(float(np.mean([r[key] for r in records if key in r])), 4)
             for key in ("psnr", "psnr_seen", "psnr_all", "psnr_input", "psnr_input_seen", "swap_to_other", "swap_to_own", "empty_dist",
                         "empty_share") if any(key in r for r in records)}
    print(f"mean over {len(records)} clips ({args.camera}, {split}): {means}", flush=True)
    with open(os.path.join(args.out, f"samples_{args.camera}.json"), "w") as f:
        json.dump({"checkpoint_step": task.step, "split": split, "steps": steps, "guidance": guidance, "shift": shift,
                   "frames": int(d["clip_frames"]), "size": list(d["size"]), "loss_empty": task.l["empty"],
                   "panels": (["front-center photo"] if has_context else []) + (["pasted image"] if model.paste else [])
                             + ([] if args.no_target else ["target"]) + ["sample"]
                             + (["pasted image of another place", "sample with it"] if swap else []),
                   "means": means, "clips": records}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
