"""Training-time reader for stage 2 with the fixed time structure (chunks of 8 frames).

A frame is a frame of the front-center camera (20 Hz). A sample ends at frame c and holds the 17 frames
c-16 .. c; the video autoencoder turns them into 5 latent frames (the first frame alone, then 4 frames each):

    frames         c-16 | c-15 .. c-8          | c-7 .. c
                   lead | the previous chunk   | the current chunk
    latent frames  0    | 1, 2                 | 3, 4
    features              c-14 c-12 c-10 c-8     c-6  c-4  c-2  c      8 feature moments, one every 2 frames

Each feature moment has the views the stage-1 network was trained with (``input_offsets``): the 7 cameras
at that moment, or with ``(0, -10)`` also the 7 cameras 10 frames earlier (checkpoints made before
2026-12-02; only the views of the moment itself are placed on the picture later).

Three renderings of the chase camera can come from three directories (each an output directory of
``scripts/render_targets.py`` with the same camera):
    chase_root    the target (what the model has to draw)
    history_root  where the previous chunk is read from (None = the target directory)
    paste_root    an optional rendering laid over the model's input (None = no such input)

Keys of a sample, besides those of ``Stage2Dataset`` (with M = 8, T = 17, F = 5, all of the chase camera):
    frame_clip_T_cam  float32 (T, 4, 4)  chase camera -> clip reference, every frame
    frame_time        float32 (T,)  seconds since the first frame
    history           uint8 (9, 3, Ht, Wt)  the frames c-16 .. c-8 from ``history_root``; only when that is a
                      directory of its own (otherwise the first 9 frames of ``target`` are the history)
    chunk_end         int64 ()  c;  ``moment`` stays the first frame c-16
With ``with_objects``: ``objects`` (T, h, w) share of the latent position inside the box of any annotated
object, and ``moving`` (T, h, w) the same for the boxes that move (speed above the threshold of the processed
data or unknown; parked vehicles are not in it).
With ``with_baseline``: what "move the previous chunk to the present by the poses, without learning" gives.
Frame c-7+k is made from frame c-15+k of the history, on the assumption that everything lies on the road
plane (the renderings carry no depth):
    warp_prev   uint8 (8, 3, Ht, Wt)  the previous chunk moved to the 8 frames of the current chunk; where
                nothing can be moved to (the sky, outside the source picture) the previous chunk as it is
    revealed    float32 (T, h, w)  share of the latent position where the target has content and the moved
                previous chunk has none (outside its picture, or empty there): what the previous chunk
                cannot give. 0 for the first 9 frames
With ``with_other``: the same for a partner clip ("another place", ``pick_partner``) under ``other_<key>``
and ``has_other``.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import torch

from .config import FRONT_CENTER
from .geometry import se3_inv
from .stage2_dataset import Stage2Dataset, fit_image, pool_to

CHUNK_FRAMES = 8                # frames of a chunk
FEATURE_EVERY = 2               # frames between feature moments
CLIP_FRAMES = 1 + 2 * CHUNK_FRAMES
MOMENT_OFFSETS = tuple(range(FEATURE_EVERY, CLIP_FRAMES, FEATURE_EVERY))        # frames after c-16: 2, 4 .. 16
HISTORY_FRAMES = 1 + CHUNK_FRAMES                                              # lead + previous chunk
ROAD_Z = -0.33                  # height of the road in the ego frame, metres (as in render/targets.py)

# what makes up the camera features of a clip: the images, and where they are
IMAGE_KEYS = ("images",)
GEOMETRY_KEYS = ("K", "ref_T_cam", "dt", "cam_id", "slot", "view_valid", "clip_T_cam", "src_time",
                 "frame_clip_T_cam", "frame_time", "tgt_clip_T_cam", "tgt_time")
FEATURE_KEYS = IMAGE_KEYS + GEOMETRY_KEYS
HISTORY_KEYS = ("history", "target")
PASTE_KEYS = ("paste", "paste_content", "paste_conf", "paste_is_target")
OTHER_KEYS = FEATURE_KEYS + PASTE_KEYS + ("history", "target", "conf", "empty", "moment", "log_id")


def road_points(K: np.ndarray, ego_T_cam: np.ndarray, wh, road_z: float = ROAD_Z):
    """Where the viewing ray of every pixel of a camera meets the road plane z = ``road_z`` of the ego frame.

    Returns (points (H, W, 3) in the ego frame, hit (H, W) bool: the ray points down and meets the plane in
    front of the camera)."""
    W, H = wh
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    d = rays @ ego_T_cam[:3, :3].T
    o = ego_T_cam[:3, 3]
    down = d[..., 2] < -1e-6
    lam = np.where(down, (road_z - o[2]) / np.where(down, d[..., 2], -1.0), 0.0)
    return o + lam[..., None] * d, down & (lam > 0)


def warp_by_road_plane(image: np.ndarray, content: np.ndarray, K: np.ndarray, ego_T_cam: np.ndarray,
                       src_ego_T_dst_ego: np.ndarray, road_z: float = ROAD_Z):
    """Move a picture of an ego-fixed camera to another time, as if everything lay on the road plane.

        image    (H, W, 3) uint8, taken at the source time
        content  (H, W) bool: where it has content
        src_ego_T_dst_ego  (4, 4) ego frame at the destination time -> ego frame at the source time
    Returns (picture at the destination time (H, W, 3), valid (H, W) bool: the pixel got its colour from a
    place of the source picture that has content)."""
    H, W = image.shape[:2]
    pts, hit = road_points(K, ego_T_cam, (W, H), road_z)
    p = pts @ src_ego_T_dst_ego[:3, :3].T + src_ego_T_dst_ego[:3, 3]            # in the source ego frame
    cam_T_ego = se3_inv(ego_T_cam)
    q = p @ cam_T_ego[:3, :3].T + cam_T_ego[:3, 3]
    z = np.where(q[..., 2] > 0.1, q[..., 2], 1.0)
    mx = (K[0, 0] * q[..., 0] / z + K[0, 2]).astype(np.float32)
    my = (K[1, 1] * q[..., 1] / z + K[1, 2]).astype(np.float32)
    inside = hit & (q[..., 2] > 0.1) & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
    out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    got = cv2.remap(content.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0) > 0.5
    valid = inside & got
    out[~valid] = image[~valid]         # nothing to move there (sky, outside the source): the picture as it was
    return out, valid


class ChunkDataset(Stage2Dataset):
    """
    Args (besides ``processed_root``, ``split``, ``log_ids``; the rest as in ``Stage2Dataset``):
        chase_root: the targets
        history_root: where the previous chunk comes from; None or the same directory = the targets
        paste_root: a rendering laid over the model's input; None = none
        with_baseline: also return ``warp_prev`` and ``revealed`` (see the module text)
        road_z: height of the road plane in the ego frame for ``with_baseline``
    """

    def __init__(self, processed_root: str, split: str, log_ids, *, chase_root: str, history_root=None,
                 paste_root=None, video_root=None, size=(832, 480), start_stride: int = 1, alpha_min: float = 0.5,
                 empty_alpha: float = 0.05, confidence: str = "soft", with_context: bool = False,
                 with_objects: bool = False, with_other: bool = False, with_baseline: bool = False,
                 road_z: float = ROAD_Z, min_travel_m: float = 1.2, min_shift_m: float = 15.0,
                 input_offsets=(0,), front_center_mode: str = "crop", require_checks: bool = True,
                 allow_missing_logs: bool = False):
        if not chase_root:
            raise ValueError("chase_root is not set")
        super().__init__(processed_root, split, log_ids, chase_root=chase_root,
                         video_root=video_root if with_context else None, clip_frames=CLIP_FRAMES,
                         cond_every_frames=4, size=size, start_stride=1, kinds="chase", alpha_min=alpha_min,
                         empty_alpha=empty_alpha, confidence=confidence, with_context=with_context,
                         paste_root=paste_root, with_objects=False, with_other=False, min_travel_m=min_travel_m,
                         min_shift_m=min_shift_m, input_offsets=input_offsets, front_center_mode=front_center_mode,
                         require_checks=require_checks, allow_missing_logs=allow_missing_logs)
        self.moment_offsets = list(MOMENT_OFFSETS)
        self.with_boxes, self.with_partner, self.with_baseline = bool(with_objects), bool(with_other), bool(with_baseline)
        self.road_z = float(road_z)
        self.history_same = (not history_root) or os.path.realpath(history_root) == os.path.realpath(chase_root)
        self.history = {}           # log index -> {"folder", "camera", "ts"}; only with a directory of its own
        if not self.history_same:
            for li in list(self.chase):
                log_id = self.logs[li][0]
                folder = os.path.join(history_root, split, log_id)
                if not os.path.isfile(os.path.join(folder, "frames.tsv")):
                    self.skipped[log_id] = "no history images"
                    self.chase.pop(li)
                    continue
                with open(os.path.join(folder, "camera.json")) as f:
                    camera = json.load(f)
                for key in ("width", "height", "K", "ego_T_cam"):
                    if not np.allclose(np.asarray(camera[key], np.float64),
                                       np.asarray(self.chase[li]["camera"][key], np.float64), atol=1e-4):
                        raise ValueError(f"{log_id}: the history images and the chase targets differ in {key}")
                rows = np.loadtxt(os.path.join(folder, "frames.tsv"), delimiter="\t", skiprows=1, usecols=(0, 1),
                                  dtype=np.int64, ndmin=2)
                self.history[li] = {"folder": folder, "camera": camera, "ts": {int(m): int(t) for m, t in rows}}
        kept = [(li, i0) for li, i0 in self.starts
                if li in self.chase and (self.history_same or
                                         all(i in self.history[li]["ts"] for i in range(i0, i0 + HISTORY_FRAMES)))]
        self.starts = kept[::max(1, int(start_stride))]
        self._table = None

    def __len__(self):
        return len(self.starts)

    # ------------------------------------------------------------------ pieces
    def _frame_poses(self, li, i0):
        """(city_T_ego (T, 4, 4) at the front-center time of every frame, timestamps (T,) ns)."""
        L = self._log(li)
        poses, ts = [], []
        for i in range(i0, i0 + self.T):
            row = L["moments"].iloc[i]
            poses.append(L["city_T_ego"][L["key"][(FRONT_CENTER, int(row[f"idx_{FRONT_CENTER}"]))]])
            ts.append(int(row[f"ts_{FRONT_CENTER}"]))
        return np.stack(poses), np.array(ts, np.int64)

    def _read_alpha(self, info, t) -> np.ndarray:
        x = cv2.imread(os.path.join(info["folder"], "alpha", f"{t}.png"), cv2.IMREAD_GRAYSCALE)
        if x is None:
            raise IOError(f"cannot read {info['folder']}/alpha/{t}.png")
        return fit_image(x.astype(np.float32) / 255.0, self.size)

    def _box_maps(self, li, frames, city_T_cam, K):
        """(any, moving), each (T, h, w): share of every latent position inside the projected box of an
        annotated object / of one that moves. The boxes are those stored for the front-center camera."""
        from .boxes import MASK_ANY, MASK_MOVING, draw_box_mask

        L = self._log(li)
        if li not in self._boxes:
            boxes = self.logs[li][1].parquet("boxes.parquet")
            self._boxes[li] = (boxes, {(c, int(f)): idx for (c, f), idx in boxes.groupby(["cam", "frame"]).indices.items()})
        boxes, rows = self._boxes[li]
        out = np.zeros((2, self.T, self.latent_wh[1], self.latent_wh[0]), np.float32)
        for n, i in enumerate(frames):
            idx = rows.get((FRONT_CENTER, int(L["moments"].iloc[i][f"idx_{FRONT_CENTER}"])))
            if idx is None:
                continue
            mask = draw_box_mask(boxes.iloc[idx], se3_inv(city_T_cam[n]), K, self.size, self.cfg)
            out[0, n] = pool_to((mask & MASK_ANY) > 0, self.latent_wh)
            out[1, n] = pool_to((mask & MASK_MOVING) > 0, self.latent_wh)
        return out[0], out[1]

    def _baseline(self, li, i0, city_T_ego, K, ego_T_cam, target_rgb, history_rgb):
        """``warp_prev`` (8, H, W, 3) and ``revealed`` (T, h, w), see the module text."""
        src_info = self.chase[li] if self.history_same else self.history[li]
        tgt_info = self.chase[li]
        n = CHUNK_FRAMES
        warped = np.zeros((n, self.size[1], self.size[0], 3), np.uint8)
        revealed = np.zeros((self.T, self.latent_wh[1], self.latent_wh[0]), np.float32)
        for k in range(n):
            src, dst = 1 + k, 1 + n + k
            content = self._read_alpha(src_info, src_info["ts"][i0 + src]) >= self.empty_alpha
            image = np.ascontiguousarray((target_rgb if history_rgb is None else history_rgb)[src])
            warped[k], valid = warp_by_road_plane(image, content, K, ego_T_cam,
                                                  se3_inv(city_T_ego[src]) @ city_T_ego[dst], self.road_z)
            has = self._read_alpha(tgt_info, tgt_info["ts"][i0 + dst]) >= self.empty_alpha
            revealed[dst] = pool_to(has & ~valid, self.latent_wh)
        return warped, revealed

    # ------------------------------------------------------------------ sample
    def __getitem__(self, idx):
        sample = self._sample(idx)
        if self.with_partner:
            k = self.partner(idx)
            other = sample if k is None else self._sample(k)
            sample.update({f"other_{key}": other[key] for key in OTHER_KEYS if key in other})
            sample["has_other"] = torch.tensor(k is not None)
        return sample

    def _sample(self, idx):
        sample = super()._sample(idx)                       # variants == [-1]: idx is the position in ``starts``
        li, i0 = self.starts[idx]
        cam_T_clip, _ = self._reference(li, i0)
        city_T_ego, ts = self._frame_poses(li, i0)
        ego_T_cam = np.array(self.chase[li]["camera"]["ego_T_cam"], np.float64)
        city_T_cam = city_T_ego @ ego_T_cam
        sample["frame_clip_T_cam"] = torch.from_numpy((cam_T_clip @ city_T_cam).astype(np.float32))
        sample["frame_time"] = torch.from_numpy(((ts - ts[0]) / 1e9).astype(np.float32))
        sample["chunk_end"] = torch.tensor(i0 + self.T - 1, dtype=torch.int64)
        history = None
        if not self.history_same:
            info = self.history[li]
            history = np.stack([self._read_render(info, info["ts"][i])[0] for i in range(i0, i0 + HISTORY_FRAMES)])
            sample["history"] = torch.from_numpy(np.ascontiguousarray(history.transpose(0, 3, 1, 2)))
        K = sample["tgt_K"].numpy().astype(np.float64)
        frames = list(range(i0, i0 + self.T))
        if self.with_boxes:
            objects, moving = self._box_maps(li, frames, city_T_cam, K)
            sample["objects"], sample["moving"] = torch.from_numpy(objects), torch.from_numpy(moving)
        if self.with_baseline:
            target = sample["target"].numpy().transpose(0, 2, 3, 1)
            warped, revealed = self._baseline(li, i0, city_T_ego, K, ego_T_cam, target, history)
            sample["warp_prev"] = torch.from_numpy(np.ascontiguousarray(warped.transpose(0, 3, 1, 2)))
            sample["revealed"] = torch.from_numpy(revealed)
        return sample
