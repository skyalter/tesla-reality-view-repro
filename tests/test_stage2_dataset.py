"""The stage-2 samples read from real data. Needs, besides the variables of _util.py:

    RV_CHASE_ROOT   output root of scripts/render_targets.py that contains RV_TEST_LOG
    RV_VIDEO_ROOT   output root of scripts/make_video_frames.py that contains RV_TEST_LOG
    RV_PASTE_ROOT   optional: a second output root of scripts/render_targets.py for the same log, rendered from
                    less (--context -40 -20 0); the test of the pasted images from another rendering needs it

Skipped when they are not set.
"""
import json
import os
import unittest

import _util
import cv2
import numpy as np

from realityview.data.config import CAMS, FRONT_CENTER
from realityview.data.geometry import se3_inv

SIZE = (576, 320)
FRAMES = 17


def roots():
    out = {}
    for name in ("RV_CHASE_ROOT", "RV_VIDEO_ROOT"):
        if not os.environ.get(name):
            raise unittest.SkipTest(f"{name} not set")
        out[name] = os.environ[name]
    split = os.environ.get("RV_TEST_SPLIT", "val")
    log_id = os.environ.get("RV_TEST_LOG")
    if not log_id:
        raise unittest.SkipTest("RV_TEST_LOG not set")
    for root in out.values():
        if not os.path.isdir(os.path.join(root, split, log_id)):
            raise unittest.SkipTest(f"{split}/{log_id} not found under {root}")
    return _util.processed_root(), out["RV_CHASE_ROOT"], out["RV_VIDEO_ROOT"], split, log_id


class Stage2DatasetRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from realityview.data.stage2_dataset import Stage2Dataset

        root, cls.chase_root, cls.video_root, cls.split, cls.log_id = roots()
        cls.ds = Stage2Dataset(root, cls.split, [cls.log_id], chase_root=cls.chase_root, video_root=cls.video_root,
                               clip_frames=FRAMES, cond_every_frames=8, size=SIZE)
        if not cls.ds.starts:
            raise unittest.SkipTest(f"no clips: {cls.ds.skipped}")
        cls.start = len(cls.ds.starts) // 2
        cls.n_var = len(cls.ds.variants)

    def sample(self, variant):
        return self.ds[self.start * self.n_var + self.ds.variants.index(variant)]

    def test_counts(self):
        self.assertEqual(self.n_var, 2 * len(CAMS))
        self.assertEqual(len(self.ds), len(self.ds.starts) * self.n_var)
        self.assertEqual(self.ds.skipped, {})

    def test_shapes(self):
        s = self.sample(-1)
        M, N = 3, len(CAMS)                       # 17 frames = 5 latent frames, one moment per 2 latent frames
        F = (FRAMES - 1) // 4 + 1
        self.assertEqual(tuple(s["images"].shape[:3]), (M, N, 3))
        self.assertEqual(tuple(s["target"].shape), (FRAMES, 3, SIZE[1], SIZE[0]))
        self.assertEqual(str(s["target"].dtype), "torch.uint8")
        self.assertEqual(tuple(s["conf"].shape), (FRAMES, SIZE[1] // 8, SIZE[0] // 8))
        self.assertEqual(tuple(s["supervise"].shape), (SIZE[1] // 8, SIZE[0] // 8))
        self.assertEqual(tuple(s["empty"].shape), tuple(s["conf"].shape))
        self.assertNotIn("context", s)
        self.assertEqual(tuple(s["tgt_clip_T_cam"].shape), (F, 4, 4))
        for key in ("K", "ref_T_cam", "clip_T_cam"):
            self.assertEqual(tuple(s[key].shape[:2]), (M, N), key)
        for key, value in s.items():
            if hasattr(value, "dtype") and value.dtype.is_floating_point:
                self.assertTrue(bool(value.isfinite().all()), key)

    def test_two_input_moments_per_conditioning_moment(self):
        """The set-up until 2026-12-02: each conditioning moment with the 7 cameras 0.5 s earlier as well.
        Its first 7 views are the views of the default reader."""
        from realityview.data.stage2_dataset import Stage2Dataset

        ds = Stage2Dataset(_util.processed_root(), self.split, [self.log_id], chase_root=self.chase_root,
                           video_root=self.video_root, clip_frames=FRAMES, cond_every_frames=8, size=SIZE,
                           input_offsets=(0, -10))
        self.assertEqual(ds.starts, self.ds.starts)
        two = ds[self.start * self.n_var + ds.variants.index(-1)]
        one = self.sample(-1)
        n = len(CAMS)
        self.assertEqual(tuple(two["images"].shape[:2]), (3, 2 * n))
        self.assertEqual(two["slot"][0].tolist(), [0] * n + [1] * n)
        self.assertEqual(one["slot"][0].tolist(), [0] * n)
        for key in ("images", "K", "ref_T_cam", "clip_T_cam", "cam_id"):
            self.assertTrue(bool((two[key][:, :n] == one[key]).all()), key)

    def test_chase_target(self):
        from realityview.data.stage2_dataset import fit_image, fit_intrinsics

        s = self.sample(-1)
        folder = os.path.join(self.chase_root, self.split, self.log_id)
        with open(os.path.join(folder, "camera.json")) as f:
            cam = json.load(f)
        self.assertEqual(int(s["kind"]), 0)
        self.assertTrue(bool(s["view_valid"].all()))
        np.testing.assert_allclose(s["tgt_ego_T_cam"].numpy(), np.array(cam["ego_T_cam"]), atol=1e-5)
        K = fit_intrinsics(np.array(cam["K"], np.float64), (cam["width"], cam["height"]), SIZE)
        np.testing.assert_allclose(s["tgt_K"].numpy(), K, rtol=1e-5)
        li, i0 = self.ds.starts[self.start]
        t = self.ds.chase[li]["ts"][i0]
        img = fit_image(cv2.imread(os.path.join(folder, "rgb", f"{t}.jpg")), SIZE)[:, :, ::-1]
        np.testing.assert_array_equal(s["target"][0].permute(1, 2, 0).numpy(), img)
        conf = s["conf"].numpy()
        self.assertTrue(conf.min() >= 0.0 and conf.max() <= 1.0)
        self.assertGreater(conf.mean(), 0.01)
        # no content = rendered opacity below 0.05; the confidence is 0 there (it is 0 below 0.5), so a latent
        # position is never more than (1 - its empty share) confident
        alpha = cv2.imread(os.path.join(folder, "alpha", f"{t}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        hollow = cv2.resize(fit_image((alpha < 0.05).astype(np.float32), SIZE), (SIZE[0] // 8, SIZE[1] // 8),
                            interpolation=cv2.INTER_AREA)
        empty = s["empty"].numpy()
        np.testing.assert_allclose(empty[0], hollow, atol=1e-6)
        self.assertTrue(empty.min() >= 0.0 and empty.max() <= 1.0)
        self.assertTrue(bool((conf <= 1.0 - empty + 1e-5).all()))
        sup = s["supervise"].numpy()
        self.assertTrue(sup.min() >= 0.0 and sup.max() == 1.0)
        self.assertLess(sup.min(), 1.0, "the ego vehicle should hide part of the chase picture")
        # the chase camera is fixed to the vehicle: seen from the front-center camera of the same frame it
        # is where camera.json says
        L = self.ds._log(li)
        expect = se3_inv(np.asarray(L["ego_T_cam"][FRONT_CENTER], np.float64)) @ np.array(cam["ego_T_cam"])
        np.testing.assert_allclose(s["tgt_clip_T_cam"][0].numpy(), expect, atol=2e-3)

    def test_real_target_removes_its_camera(self):
        cam_i = list(CAMS).index(FRONT_CENTER)
        s = self.sample(cam_i)
        self.assertEqual(int(s["kind"]), 1)
        self.assertEqual(int(s["tgt_cam"]), cam_i)
        valid = s["view_valid"].numpy()
        self.assertEqual(int((~valid).sum()), 2)                          # at t and at t - 0.5 s
        cam_id = s["cam_id"].numpy()
        self.assertTrue((cam_id[:, ~valid] == cam_i).all())
        self.assertEqual(int(s["images"][:, ~valid].abs().sum()), 0)
        self.assertGreater(int(s["images"][:, valid].abs().sum()), 0)
        self.assertEqual(float(s["conf"].min()), 1.0)
        self.assertEqual(float(s["empty"].abs().max()), 0.0)
        li, i0 = self.ds.starts[self.start]
        L = self.ds._log(li)
        t = int(L["moments"].iloc[i0][f"ts_{FRONT_CENTER}"])
        img = cv2.imread(os.path.join(self.video_root, self.split, self.log_id, FRONT_CENTER, f"{t}.jpg"))
        from realityview.data.stage2_dataset import fit_image

        np.testing.assert_array_equal(s["target"][0].permute(1, 2, 0).numpy(), fit_image(img, SIZE)[:, :, ::-1])
        # the clip reference is this very camera at the first frame
        np.testing.assert_allclose(s["tgt_clip_T_cam"][0].numpy(), np.eye(4), atol=1e-4)
        # later frames: the vehicle has not jumped (under 40 m/s)
        shift = np.linalg.norm(s["tgt_clip_T_cam"][-1, :3, 3].numpy())
        self.assertLess(shift, 40.0 * (FRAMES - 1) / 20.0)

    def test_context_and_confidence_options(self):
        from realityview.data.stage2_dataset import Stage2Dataset, fit_image

        root = _util.processed_root()
        kw = dict(clip_frames=FRAMES, cond_every_frames=8, size=SIZE)
        # the chase camera alone, with the front-center photos next to it
        ds = Stage2Dataset(root, self.split, [self.log_id], chase_root=self.chase_root, video_root=self.video_root,
                           kinds="chase", with_context=True, **kw)
        self.assertEqual(ds.variants, [-1])
        s = ds[self.start]
        self.assertEqual(tuple(s["context"].shape), tuple(s["target"].shape))
        li, i0 = ds.starts[self.start]
        t = int(ds._log(li)["moments"].iloc[i0][f"ts_{FRONT_CENTER}"])
        img = cv2.imread(os.path.join(self.video_root, self.split, self.log_id, FRONT_CENTER, f"{t}.jpg"))
        np.testing.assert_array_equal(s["context"][0].permute(1, 2, 0).numpy(), fit_image(img, SIZE)[:, :, ::-1])
        ref = self.sample(-1)
        np.testing.assert_array_equal(s["target"].numpy(), ref["target"].numpy())
        np.testing.assert_array_equal(s["images"].numpy(), ref["images"].numpy())
        with self.assertRaises(ValueError):
            Stage2Dataset(root, self.split, [self.log_id], chase_root=self.chase_root, kinds="chase", with_context=True, **kw)
        # the plain product is never above the soft confidence, and both are 0 on the same empty places
        product = Stage2Dataset(root, self.split, [self.log_id], chase_root=self.chase_root, kinds="chase",
                                confidence="product", **kw)[self.start]
        self.assertTrue(bool((product["conf"] <= ref["conf"] + 1e-6).all()))
        np.testing.assert_array_equal(product["empty"].numpy(), ref["empty"].numpy())
        with self.assertRaises(ValueError):
            Stage2Dataset(root, self.split, [self.log_id], chase_root=self.chase_root, confidence="other", **kw)

    def test_same_inputs_for_both_kinds(self):
        a, b = self.sample(-1), self.sample(0)
        valid = b["view_valid"].numpy()
        np.testing.assert_array_equal(a["images"][:, valid].numpy(), b["images"][:, valid].numpy())
        np.testing.assert_array_equal(a["ref_T_cam"].numpy(), b["ref_T_cam"].numpy())

    def chase_only(self, **kw):
        from realityview.data.stage2_dataset import Stage2Dataset

        return Stage2Dataset(_util.processed_root(), self.split, [self.log_id], chase_root=self.chase_root,
                             kinds="chase", clip_frames=FRAMES, cond_every_frames=8, size=SIZE, **kw)

    def test_pasting_the_target_itself(self):
        ds = self.chase_only(paste_root=self.chase_root, with_objects=True)
        self.assertEqual(ds.starts, self.chase_only().starts)
        s, ref = ds[self.start], self.sample(-1)
        np.testing.assert_array_equal(s["paste"].numpy(), ref["target"].numpy())
        self.assertTrue(bool(s["paste_is_target"]))
        np.testing.assert_array_equal(s["paste_conf"].numpy(), ref["conf"].numpy())
        np.testing.assert_allclose(s["paste_content"].numpy(), 1.0 - ref["empty"].numpy(), atol=1e-6)
        self.assertEqual(float(s["future"].abs().max()), 0.0)
        self.assertEqual(tuple(s["objects"].shape), tuple(s["conf"].shape))
        self.assertTrue(0.0 <= float(s["objects"].min()) and float(s["objects"].max()) <= 1.0)
        self.assertGreaterEqual(float(s["travel"]), 0.0)
        with self.assertRaises(ValueError):                 # a real camera has no rendering to paste
            from realityview.data.stage2_dataset import Stage2Dataset

            Stage2Dataset(_util.processed_root(), self.split, [self.log_id], chase_root=self.chase_root,
                          video_root=self.video_root, paste_root=self.chase_root, clip_frames=FRAMES, size=SIZE)

    def test_the_partner_clip(self):
        from realityview.data.stage2_dataset import FEATURE_KEYS, PASTE_KEYS

        ds = self.chase_only(paste_root=self.chase_root, with_other=True, min_shift_m=10.0, min_travel_m=1.0)
        xy, travel, _ = ds.start_table()
        self.assertEqual(len(xy), len(ds.starts))
        moving = ds.moving_starts()
        if not moving:
            raise unittest.SkipTest("the vehicle never moves in this log")
        k = moving[len(moving) // 2]
        s = ds[k]
        self.assertAlmostEqual(float(s["travel"]), float(travel[k]), places=3)
        p = ds.partner(k)
        if p is None:
            self.assertFalse(bool(s["has_other"]))
            np.testing.assert_array_equal(s["other_paste"].numpy(), s["paste"].numpy())
            return
        self.assertTrue(bool(s["has_other"]))
        self.assertGreaterEqual(float(np.linalg.norm(xy[p] - xy[k])), 10.0)
        self.assertGreaterEqual(float(travel[p]), 1.0)
        other = ds._sample(p)
        for key in FEATURE_KEYS + PASTE_KEYS + ("target",):
            np.testing.assert_array_equal(np.asarray(s[f"other_{key}"]), np.asarray(other[key]), err_msg=key)
        self.assertEqual(int(s["other_moment"]), ds.starts[p][1])
        self.assertFalse(np.array_equal(s["other_paste"].numpy(), s["paste"].numpy()))

    def test_pasting_a_rendering_from_less(self):
        root = os.environ.get("RV_PASTE_ROOT")
        if not root or not os.path.isdir(os.path.join(root, self.split, self.log_id)):
            raise unittest.SkipTest("RV_PASTE_ROOT not set or without this log")
        from realityview.data.stage2_dataset import fit_image

        ds = self.chase_only(paste_root=root)
        s, ref = ds[self.start], self.sample(-1)
        np.testing.assert_array_equal(s["target"].numpy(), ref["target"].numpy())
        self.assertFalse(bool(s["paste_is_target"]))
        li, i0 = ds.starts[self.start]
        self.assertEqual(ds.paste[li]["ts"][i0], ds.chase[li]["ts"][i0])        # the same frames in both
        t = ds.paste[li]["ts"][i0]
        img = fit_image(cv2.imread(os.path.join(root, self.split, self.log_id, "rgb", f"{t}.jpg")), SIZE)[:, :, ::-1]
        np.testing.assert_array_equal(s["paste"][0].permute(1, 2, 0).numpy(), img)
        content, future, empty = s["paste_content"].numpy(), s["future"].numpy(), s["empty"].numpy()
        # what only the future saw: content in the target, none in the pasted image; never more than either
        self.assertGreater(float(future.mean()), 0.0)
        self.assertTrue(bool((future <= 1.0 - empty + 1e-5).all()))
        self.assertTrue(bool((future <= 1.0 - content + 1e-5).all()))
        # a rendering from fewer moments has less content
        self.assertLess(float(content.mean()), float((1.0 - empty).mean()))


if __name__ == "__main__":
    unittest.main()
