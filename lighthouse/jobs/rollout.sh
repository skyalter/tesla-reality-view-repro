#!/usr/bin/env bash
# Generate whole stretches chunk by chunk with the trained stage2_chunk model of the run RV_SAMPLE_RUN, on one
# GPU (scripts/rollout.py): the first chunk from pure noise, every later chunk from the previous one with
# noise added, once with the model's own output as the previous chunk and once with the rendering it was
# trained with. For the first RV_ROLLOUT_LOGS logs (default 3) of the training list and of the tuning list,
# RV_ROLLOUT_CHUNKS chunks each (default 12 = 4.85 s).
# Results: $RV_RUNS/<run>/rollout/<split>/ with, per log, a video and a sheet of four frames
# (front-center photo | target | own | given) and rollout.json with the PSNR of every chunk; all of it is
# copied to the NAS under <run>/rollout/. With a --name other than the run's the folder is rollout_<name>.
# Extra arguments are handed to scripts/rollout.py (for example --history-sigma 0.5, --steps 30,
# --own-as latents, or --set data.history_root=<dir>).
. "${RV_CODE:?submit through lighthouse/submit.sh}/lighthouse/jobs/_env.sh"

RUN_DIR="$RV_RUNS/${RV_SAMPLE_RUN:?submit with --run NAME}"
CHECKPOINT="$RUN_DIR/last.pt"
HEAD_CHECKPOINT="${RV_HEAD_CHECKPOINT:-$RV_RUNS/${RV_HEAD_RUN:-stage1_head}/last.pt}"
CHASE="${RV_CHASE:-$RV_SCRATCH/targets/${RV_CHASE_RUN:-targets_v1}}"
VIDEO="${RV_VIDEO:-$RV_SCRATCH/video/${RV_VIDEO_RUN:-video_v1}}"
for path in "$CHECKPOINT" "$HEAD_CHECKPOINT"; do
  if [ ! -f "$path" ]; then
    echo "ROLLOUT FAILED: missing $path"
    exit 1
  fi
done
FOLDER="rollout"
[ "${RV_RUN_NAME:-$RV_SAMPLE_RUN}" = "$RV_SAMPLE_RUN" ] || FOLDER="rollout_$RV_RUN_NAME"
OUT="$RUN_DIR/$FOLDER"
N_LOGS="${RV_ROLLOUT_LOGS:-3}"
CHUNKS="${RV_ROLLOUT_CHUNKS:-12}"
PASTE_SET=()
[ -z "${RV_PASTE_RUN:-}" ] || PASTE_SET=(data.paste_root="${RV_PASTE:-$RV_SCRATCH/targets/$RV_PASTE_RUN}")
echo "checkpoint: $CHECKPOINT   output: $OUT   logs per split: $N_LOGS   chunks: $CHUNKS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

status=0
for split in train val; do
  if [ "$split" = train ]; then LIST=data_lists/av2_train_stage1.txt; else LIST=data_lists/av2_val_dev10.txt; fi
  if [ ! -d "$CHASE/$split" ]; then
    echo "skipped $split: no chase targets in $CHASE/$split"
    status=1
    continue
  fi
  VIDEO_SET=()
  [ ! -d "$VIDEO/$split" ] || VIDEO_SET=(data.video_root="$VIDEO")
  mapfile -t LOGS < <(grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | head -n "$N_LOGS")
  echo "+ $split: ${LOGS[*]}"
  python scripts/rollout.py --checkpoint "$CHECKPOINT" --out "$OUT/$split" --split "$split" \
    --logs "${LOGS[@]}" --chunks "$CHUNKS" "$@" \
    --set data.root="$RV_PROCESSED" data.chase_root="$CHASE" "${VIDEO_SET[@]}" "${PASTE_SET[@]}" \
          model.weights_root="$RV_WEIGHTS" model.stage1.head_checkpoint="$HEAD_CHECKPOINT" || status=1
done

rv_to_nas "$OUT" "$RV_SAMPLE_RUN/$FOLDER" || status=1
rv_log_to_nas "$RV_SAMPLE_RUN"
[ "$status" = 0 ] && echo "ROLLOUT OK: $OUT" || echo "ROLLOUT FAILED OR INCOMPLETE: see the messages above"
exit "$status"
