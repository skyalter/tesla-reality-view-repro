#!/usr/bin/env python3
"""Does a trained stage-2 model use its conditions? The check of every evaluation, on its own and on more clips.

    python scripts/cond_check.py --checkpoint <run>/last.pt --out <file.json> --split val \\
        --logs data_lists/av2_val_dev10.txt --clips 16 \\
        --set data.root=<processed root> data.chase_root=<targets> data.paste_root=<pasted images> \\
              model.weights_root=<weights dir> model.stage1.head_checkpoint=<last.pt of the stage1_head run>

For every clip (chase camera, clips in which the vehicle moves) the loss at fixed noise levels with the right
conditions, without them, and with those of another place (a partner clip at least ``data.min_shift_m`` away,
see ``pick_partner``): the camera features and, for a model with a pasted input, the pasted image, each on
their own. The same on object boxes only. It works for checkpoints made before the pasted input existed
(then only the camera features are checked).

Output: a table on the console and, with --out, a JSON file with the means and the numbers of every clip.
Reading it: a condition is used when taking it away or swapping it raises the loss clearly; "other" above
"no" means the model follows the wrong image rather than ignoring it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="last.pt (or a kept checkpoint) of a stage2_diffusion run")
    ap.add_argument("--out", default=None, help="JSON file for the numbers")
    ap.add_argument("--split", default=None, help="default: the evaluation split of the run")
    ap.add_argument("--logs", nargs="+", default=None, help="a log list file or log ids; default: those of the run")
    ap.add_argument("--first", type=int, default=None, help="only the first N logs")
    ap.add_argument("--clips", type=int, default=16, help="number of clips, spread evenly over the moving clips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="replace values of the stored configuration (may be given several times; a later one wins)")
    args = ap.parse_args()

    from torch.utils.data import default_collate

    from realityview.engine.config import apply_overrides
    from realityview.engine.trainer import to_device
    from realityview.tasks.stage1_backbone import REPO, read_logs
    from realityview.tasks.stage2_diffusion import CHECK_SIGMAS, load_trained_model

    model, task = load_trained_model(args.checkpoint, apply_overrides({}, args.set))
    d = task.d
    split = args.split or d["eval_split"]
    if args.logs:
        one = args.logs[0]
        is_file = len(args.logs) == 1 and (os.path.isfile(one) or os.path.isfile(os.path.join(REPO, one)))
        logs = read_logs(one if is_file else args.logs, args.first)
    else:
        logs = (task.eval_logs() or task.train_logs())[:args.first]
    dataset = task._dataset(split, logs, start_stride=1, kinds="chase", with_objects=True, with_other=True)
    if dataset.skipped:
        print(f"logs that are not ready, left out: {dataset.skipped}", flush=True)
    if not dataset.starts:
        raise SystemExit("no clips to check")
    variant = dataset.variants.index(-1)
    starts = task.eval_starts(dataset, args.clips)
    device = torch.device(args.device)
    model = model.to(device)
    checks, clips = [], []
    for k, start in enumerate(starts):
        sample = dataset[int(start) * len(dataset.variants) + variant]
        batch = to_device(default_collate([sample]), device)
        latents = model.latents_of(batch)
        noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(args.seed + k)).to(device)
        check = task.condition_check(model, batch, latents, noise, task.loss_weight(batch, "fill"))
        checks.append(check)
        row = {name: {str(s): v[0] / max(v[1], 1e-6) for s, v in levels.items()} for name, levels in check.items()}
        clips.append({"log_id": sample["log_id"], "moment": int(sample["moment"]), "travel_m": float(sample["travel"]),
                      "has_other": bool(sample["has_other"]), "other_log_id": sample["other_log_id"],
                      "other_moment": int(sample["other_moment"]), "loss": row})
        shown = "  ".join(f"{name} {sum(v.values()) / len(v):.4f}" for name, v in row.items())
        print(f"{sample['log_id'][:8]} {int(sample['moment']):4d} (moves {float(sample['travel']):.1f} m): {shown}", flush=True)
    means = task.check_numbers(checks)
    names = sorted({key.split("/", 1)[1] for key in means if "/" in key})
    print(f"\nmean over {int(means.get('chk_clips', 0))} of {len(checks)} clips ({split}), step {task.step}, "
          f"pasted input: {model.paste}")
    print(f"{'condition':<14}{'noise<=0.9':>12}{'noise 0.98':>12}{'objects':>12}")
    for name in ["right"] + [n for n in names if n != "right"]:
        cells = [means.get(f"{key}/{name}") for key in ("chk", "chk_hi", "chk_obj")]
        print(f"{name:<14}" + "".join(f"{c:>12.4f}" if c is not None else f"{'-':>12}" for c in cells))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"checkpoint_step": task.step, "split": split, "paste": model.paste, "sigmas": list(CHECK_SIGMAS),
                       "min_travel_m": d["min_travel_m"], "min_shift_m": d["min_shift_m"], "means": means,
                       "clips": clips}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
