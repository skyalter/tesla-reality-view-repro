"""Stage 2 with the fixed time structure, on the CPU with a tiny network: where features land on the picture,
the path from the noised previous chunk, the sampler, one training step, the table of every evaluation and
the baseline that moves the previous chunk by the poses."""
import os
import tempfile
import unittest

import _util  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
from test_stage2_model import FakeStage1, batch_of

from realityview.data import chunk_dataset as CD
from realityview.models.diffusion import canvas as CV
from realityview.models.diffusion import chunk_model as CM
from realityview.models.diffusion import schedule
from realityview.models.diffusion.toy_vae import ToyVAE
from realityview.models.diffusion.wan_dit import CONFIGS

T, HW = CM.CLIP_FRAMES, (32, 64)


def chunk_batch(B=2, seed=0, history=False, paste=False, moving=True):
    b = batch_of(B=B, M=8, N=7, T=T, hw=HW)
    g = torch.Generator().manual_seed(100 + seed)
    h, w = HW[0] // 8, HW[1] // 8
    if seed:
        b["images"] = torch.randint(1, 255, b["images"].shape, generator=g, dtype=torch.uint8)
        b["target"] = torch.randint(0, 255, b["target"].shape, generator=g, dtype=torch.uint8)
    pose = torch.eye(4).repeat(T, 1, 1)
    if moving:
        pose[:, 2, 3] = torch.arange(T) * 0.5              # the camera moves along its optical axis
    b.update(frame_clip_T_cam=pose.expand(B, T, 4, 4).clone(), frame_time=(torch.arange(T) * 0.05).expand(B, T).clone(),
             conf=torch.ones(B, T, h, w), empty=torch.zeros(B, T, h, w), supervise=torch.ones(B, h, w),
             future=torch.zeros(B, T, h, w), chunk_end=torch.full((B,), 16 + seed), moment=torch.full((B,), seed),
             log_id=["abcdefgh-0000"] * B)
    if history:
        b["history"] = torch.randint(0, 255, (B, CD.HISTORY_FRAMES, 3, *HW), generator=g, dtype=torch.uint8)
    if paste:
        b["paste"] = torch.randint(0, 255, (B, T, 3, *HW), generator=g, dtype=torch.uint8)
        b["paste_content"] = torch.rand(B, T, h, w, generator=g)
        b["paste_conf"] = torch.rand(B, T, h, w, generator=g)
        b["paste_is_target"] = torch.zeros(B, dtype=torch.bool)
    return b


def tiny(**kw):
    torch.manual_seed(0)
    cross = kw.get("cross_attention", False)
    dit = CM.build_chunk_dit("tiny", None, False, cross)
    return CM.ChunkModel(FakeStage1(), dit, ToyVAE(), torch.randn(3, CONFIGS["tiny"]["text_dim"]), amp_dtype=None,
                         reduce_dim=8, **kw)


class TestTimeStructure(unittest.TestCase):
    def test_the_reader_and_the_model_agree(self):
        self.assertEqual(CD.CLIP_FRAMES, 17)
        self.assertEqual((CD.CLIP_FRAMES, CD.CHUNK_FRAMES), (CM.CLIP_FRAMES, CM.CHUNK_FRAMES))
        self.assertEqual(tuple(CD.MOMENT_OFFSETS), tuple(CM.MOMENT_FRAMES))
        self.assertEqual(len(CD.MOMENT_OFFSETS), 8)                      # 4 of the history, 4 of the current chunk
        self.assertEqual(CD.HISTORY_FRAMES, CM.FIRST_FRAMES)
        # the feature moment at the end of every latent frame
        self.assertEqual([CM.MOMENT_FRAMES[m] for m in CM.ROLE_MOMENT[1:]], list(CM.ROLE_FRAME[1:]))

    def test_latent_maps(self):
        x = torch.arange(T).float().view(1, T, 1, 1).expand(1, T, 2, 2)
        self.assertEqual(CM.latent_maps(x, [3, 4], False)[0, :, 0, 0].tolist(), [10.5, 14.5])
        self.assertEqual(CM.latent_maps(x, [0, 1, 2, 3, 4], False)[0, :, 0, 0].tolist(), [0, 2.5, 6.5, 10.5, 14.5])
        self.assertEqual(CM.latent_maps(x, [2, 3, 4], True)[0, :, 0, 0].tolist(), [8, 10.5, 14.5])


class TestCanvas(unittest.TestCase):
    def test_levels_are_normalised_one_by_one(self):
        g = torch.Generator().manual_seed(0)
        feats = [torch.randn(2, 14, 5, 16, generator=g) * scale + scale for scale in (1.0, 50.0)]
        out = CV.normalise_levels(feats, torch.arange(7)).float()
        self.assertEqual(tuple(out.shape), (2, 7 * 5, 32))
        for level in (out[..., :16], out[..., 16:]):
            self.assertLess(float(level.mean(-1).abs().max()), 1e-2)
            self.assertAlmostEqual(float(level.pow(2).mean()), 1.0, places=2)

    def test_a_patch_lands_where_a_direct_projection_puts_it(self):
        K = torch.tensor([[300.0, 0, 258.5], [0, 300.0, 195.5], [0, 0, 1]]).expand(1, 1, 3, 3)
        depth = torch.full((1, 1, 392, 518), 12.0)
        pts = CV.patch_points(depth, K, torch.eye(4).expand(1, 1, 4, 4), (28, 37))
        self.assertEqual(tuple(pts.shape), (1, 28 * 37, 3))
        self.assertTrue(torch.allclose(pts[..., 2], torch.full((1, 28 * 37), 12.0), atol=1e-3))
        tgt_K = torch.tensor([[40.0, 0, 31.5], [0, 40.0, 15.5], [0, 0, 1]])
        land = CV.landing(pts, torch.eye(4).view(1, 1, 4, 4), tgt_K, (32, 64), cell=16)
        self.assertEqual(land["grid"], (2, 4))
        u = tgt_K[0, 0] * pts[0, :, 0] / pts[0, :, 2] + tgt_K[0, 2]
        v = tgt_K[1, 1] * pts[0, :, 1] / pts[0, :, 2] + tgt_K[1, 2]
        cell = (torch.floor((v + 0.5) / 16) * 4 + torch.floor((u + 0.5) / 16)).long()
        inside = (u + 0.5 >= 0) & (u + 0.5 < 64) & (v + 0.5 >= 0) & (v + 0.5 < 32)
        self.assertEqual(land["src"].tolist(), inside.nonzero().squeeze(1).tolist())
        self.assertEqual(land["dst"].tolist(), cell[inside].tolist())
        self.assertEqual(int(land["count"].sum()), int(inside.sum()))

    def test_only_the_nearest_layer_of_a_cell_counts(self):
        # three points on one viewing ray: 5 m, 5.5 m (same layer: within 15 % + 0.5 m) and 30 m (behind)
        pts = torch.tensor([[[0.0, 0, 5.0], [0.0, 0, 5.5], [0.0, 0, 30.0]]])
        tgt_K = torch.tensor([[40.0, 0, 31.5], [0, 40.0, 15.5], [0, 0, 1]])
        land = CV.landing(pts, torch.eye(4).view(1, 1, 4, 4), tgt_K, (32, 64), cell=16)
        self.assertEqual(land["src"].tolist(), [0, 1])
        values = torch.tensor([[[1.0], [3.0], [100.0]]])
        canvas = CV.splat(values, land)
        cell = int(land["dst"][0])
        self.assertAlmostEqual(float(canvas[0, 0, cell, 0]), 2.0)
        flags = CV.cell_flags(land)
        self.assertEqual(flags[0, 0, cell, :2].tolist(), [1.0, 1.0])
        self.assertAlmostEqual(float(flags[0, 0, cell, 2]), float(np.log(5.0) / 5), places=5)
        empty = [c for c in range(8) if c != cell]
        self.assertEqual(float(canvas[0, 0, empty].abs().sum()), 0.0)
        self.assertEqual(flags[0, 0, empty, 1].tolist(), [0.0] * 7)          # "nothing landed here"
        self.assertEqual(flags[0, 0, empty, 0].tolist(), [1.0] * 7)          # ... although features were given

    def test_ego_motion_moves_the_static_scene_to_the_same_cells(self):
        model = tiny()
        b = chunk_batch(B=1)
        f = model.features(b, 0)
        T_all = torch.linalg.inv(f["frame_clip_T_cam"])
        tgt_K = b["tgt_K"][0]
        same = CV.landing(f["points"], T_all[[16]][:, None].expand(1, 8, 4, 4), tgt_K, HW, 16)
        own = CV.landing(f["points"], T_all[list(CM.MOMENT_FRAMES)][None], tgt_K, HW, 16)
        # the stand-in gives every moment the same points: moved to one time they land in the same cells,
        self.assertTrue(bool((same["count"][0] == same["count"][0, :1]).all()))
        # seen at each moment's own time they do not
        self.assertFalse(bool((own["count"][0] == own["count"][0, :1]).all()))
        self.assertTrue(bool((own["count"][0, -1] == same["count"][0, -1]).all()))  # the last moment is at frame 16

    def test_the_new_input_starts_small_but_not_at_zero(self):
        model = tiny()
        b = chunk_batch(B=1)
        lat = model.latents(b, False)
        cond = model.conditions(b, [model.features(b, 0)], lat)
        base = model.dit.patch_embedding(torch.randn(1, 16, 2, 4, 8)).flatten(2).transpose(1, 2)
        ratio = float((cond["extra"].pow(2).mean().sqrt() / base.pow(2).mean().sqrt()).detach())
        self.assertGreater(ratio, 0.02)
        self.assertLess(ratio, 0.6)
        none = model.conditions(b, [None], lat)
        self.assertGreater(float((cond["extra"] - none["extra"]).abs().max()), 1e-4)
        self.assertEqual(tuple(cond["extra"].shape), (1, 2 * 2 * 4, model.dit.dim))
        self.assertIsNone(cond["feat_tokens"])                                # cross-attention is off by default
        self.assertFalse(any("feat_attn" in k for k in model.state_dict()))

    def test_only_the_views_of_the_moment_itself_are_placed(self):
        # an old stage-1 checkpoint has 14 views per moment (7 of the moment, 7 from 10 frames earlier)
        model = tiny()
        b = chunk_batch(B=1)
        b14 = batch_of(B=1, M=8, N=14, T=T, hw=HW)
        b14.update({k: b[k] for k in ("frame_clip_T_cam", "frame_time")})
        f7, f14 = model.features(b, 0), model.features(b14, 0)
        self.assertEqual(f7["points"].shape, f14["points"].shape)
        self.assertEqual(f14["feats"].shape[1], 7 * 28 * 37)

    def test_image_and_geometry_can_be_swapped_apart(self):
        model = tiny()
        a, o = chunk_batch(B=1), chunk_batch(B=1, seed=3)
        o["frame_clip_T_cam"][:, :, 0, 3] = 2.0
        fa, fo = model.features(a, 0), model.features(o, 0)
        mixed = model.mix_features(fo, fa)                   # the image of the other clip, the geometry of this one
        self.assertIs(mixed["feats"], fo["feats"])
        self.assertIs(mixed["points"], fa["points"])
        self.assertIs(mixed["frame_clip_T_cam"], fa["frame_clip_T_cam"])


class TestPath(unittest.TestCase):
    def setUp(self):
        self.model = tiny()
        self.b = chunk_batch(B=2, history=True)

    def test_a_first_chunk_is_trained_exactly_as_wan(self):
        lat = self.model.latents(self.b, True)
        self.assertEqual(tuple(lat["z"].shape), (2, 16, 3, 4, 8))        # lead + chunk: 9 frames, 3 latent frames
        self.assertEqual(lat["roles"], [2, 3, 4])
        noise = torch.randn_like(lat["z"])
        tau = torch.tensor([0.3, 0.9])
        x, sigma, target, s = self.model.noisy(lat, tau, torch.tensor([0.5, 0.5]), noise)
        self.assertTrue(torch.allclose(x, schedule.add_noise(lat["z"], noise, tau)))
        self.assertTrue(torch.allclose(target, schedule.velocity_target(lat["z"], noise)))
        self.assertEqual(s.tolist(), [1.0, 1.0])
        self.assertTrue(torch.allclose(sigma, tau[:, None].expand(2, 3)))

    def test_the_path_runs_from_the_noised_previous_chunk_to_the_current_one(self):
        lat = self.model.latents(self.b, False)
        self.assertEqual(tuple(lat["z"].shape), (2, 16, 2, 4, 8))
        self.assertEqual(lat["roles"], [3, 4])
        prev = self.model.vae.encode(self.b["history"])[:, :, 1:3]       # read from the history directory
        self.assertTrue(torch.equal(lat["prev"], prev))
        noise = torch.randn_like(lat["z"])
        s = torch.tensor([0.7, 0.4])
        v = s.view(2, 1, 1, 1, 1)
        x1, sigma1, target, _ = self.model.noisy(lat, torch.ones(2), s, noise)
        self.assertTrue(torch.allclose(x1, (1 - v) * prev + v * noise, atol=1e-6))       # the start
        self.assertTrue(torch.allclose(sigma1, s[:, None].expand(2, 2)))
        tau = torch.tensor([0.25, 0.6])
        x, sigma, target2, _ = self.model.noisy(lat, tau, s, noise)
        self.assertTrue(torch.allclose(target, target2))                                 # a straight line
        self.assertTrue(torch.allclose(x - sigma[:, :1].view(2, 1, 1, 1, 1) * target, lat["z"], atol=1e-5))
        x0, *_ = self.model.noisy(lat, torch.zeros(2), s, noise)
        self.assertTrue(torch.allclose(x0, lat["z"]))
        # the noise in the input is sigma x the noise that was drawn: the time step tells the truth
        self.assertTrue(torch.allclose(sigma, (tau * s)[:, None].expand(2, 2)))

    def test_without_a_history_the_time_embedding_is_that_of_the_pretrained_network(self):
        cond = self.model.cond
        nn.init.normal_(cond.noise_embed[-1].bias, std=1.0)              # whatever the layer has learned
        out = cond.noise_embedding(torch.tensor([1.0, 0.7]))
        self.assertEqual(float(out[0].abs().max()), 0.0)
        self.assertGreater(float(out[1].abs().max()), 0.01)

    def test_without_a_history_directory_the_previous_chunk_is_the_target_before(self):
        b = chunk_batch(B=1)
        lat = self.model.latents(b, False)
        self.assertTrue(torch.equal(lat["prev"], self.model.vae.encode(b["target"])[:, :, 1:3]))

    def test_the_sampler_follows_an_exact_field(self):
        lat = self.model.latents(self.b, False)
        z, prev = lat["z"], lat["prev"]

        def exact(x, sigma, s, cond):
            n = x.shape[2] - z.shape[2]
            out = torch.zeros_like(x)
            out[:, :, n:] = (x[:, :, n:] - z) / sigma[:, n:].mean().clamp(min=1e-8)
            return out

        self.model.denoise = exact
        cond = {"extra": torch.zeros(1)}
        for s in (0.7, 0.3):
            out = self.model.sample(cond, z.shape, prev, None, s, steps=3)
            self.assertTrue(torch.allclose(out, z, atol=1e-4), s)
        first = self.model.latents(self.b, True)["z"]
        z = first
        self.assertTrue(torch.allclose(self.model.sample(cond, z.shape, None, None, steps=3), z, atol=1e-4))

    def test_reference_frames_keep_their_own_noise_level(self):
        model = tiny(context="lead+prev", context_sigma=0.3)
        lat = model.latents(self.b, False)
        self.assertEqual(lat["roles"], [0, 1, 2, 3, 4])
        self.assertEqual(lat["gen"], [False] * 3 + [True] * 2)
        noise = torch.randn(2, 16, 2, 4, 8)
        x, sigma, target, _ = model.noisy(lat, torch.tensor([0.5, 1.0]), torch.tensor([0.7, 0.7]), noise)
        self.assertEqual(tuple(x.shape), (2, 16, 5, 4, 8))
        self.assertTrue(torch.allclose(sigma, torch.tensor([[0.3, 0.3, 0.3, 0.35, 0.35], [0.3, 0.3, 0.3, 0.7, 0.7]])))
        cond = model.conditions(self.b, [None, None], lat)
        self.assertEqual(tuple(model.denoise(x, sigma, torch.tensor([0.7, 0.7]), cond).shape), tuple(x.shape))
        out = model.sample(cond, (2, 16, 2, 4, 8), lat["prev"], lat["z"][:, :, :3], 0.7, steps=2)
        self.assertEqual(tuple(out.shape), (2, 16, 2, 4, 8))

    def test_a_time_step_per_latent_frame_equals_one_for_all_when_they_agree(self):
        dit = self.model.dit
        nn.init.normal_(dit.head.head.weight, std=0.2)
        x = torch.randn(1, 16, 2, 4, 8)
        text = self.model.text
        a = dit(x, torch.tensor([300.0]), text)
        b = dit(x, torch.tensor([[300.0, 300.0]]), text)
        c = dit(x, torch.tensor([[300.0, 900.0]]), text)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertFalse(torch.allclose(a, c, atol=1e-4))
        d = dit(x, torch.tensor([300.0]), text, time_extra=torch.zeros(1, dit.dim))
        self.assertTrue(torch.allclose(a, d, atol=1e-6))


class TestTask(unittest.TestCase):
    def task(self, tmp=None, **model):
        from realityview.tasks import build_task

        return build_task({"task": "stage2_chunk", "run_dir": tmp,
                           "data": {"root": "unused", "chase_root": "unused", "paste_root": "x"},
                           "model": {"dit": "tiny", "features": {"reduce_dim": 8}, **model},
                           "sample": {"steps": 2, "clips": 2}})

    def test_a_training_step_reaches_every_trainable_weight(self):
        for kw in ({}, {"paste": {"enabled": True}}, {"features": {"reduce_dim": 8, "cross_attention": True}},
                   {"history": {"context": "prev", "context_sigma": 0.2}}):
            task = self.task(**kw)
            h = task.m["history"]
            model = tiny(paste=task.paste, cross_attention=task.m["features"]["cross_attention"],
                         context=h["context"], context_sigma=h["context_sigma"])
            b = chunk_batch(B=3, paste=task.paste)
            task.draw = lambda B: (torch.tensor([0.5, 0.9, 0.2]), torch.full((3,), 0.7),
                                   torch.tensor([False, True, False]), torch.tensor([False, False, True]),
                                   torch.tensor([False, False, True]) if task.paste else None)
            loss, logs = task.training_step(model.train(), b, 0)
            loss.backward()
            self.assertIn("loss_hist", logs)
            self.assertIn("loss_first", logs)
            missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            self.assertEqual(missing, [], kw)
            self.assertTrue(np.isfinite(float(loss)))
            groups = task.param_groups(model)
            self.assertEqual([g["name"] for g in groups], ["new", "pretrained"])

    def test_what_is_drawn(self):
        task = self.task(history={"sigma": [0.3, 0.8], "first_prob": 0.25})
        torch.manual_seed(0)
        tau, s, first, drop, drop_paste = task.draw(4000)
        self.assertGreaterEqual(float(s.min()), 0.3)
        self.assertLessEqual(float(s.max()), 0.8)
        self.assertAlmostEqual(float(first.float().mean()), 0.25, delta=0.03)
        self.assertAlmostEqual(float(drop.float().mean()), 0.1, delta=0.02)
        self.assertIsNone(drop_paste)
        self.assertAlmostEqual(task.sample_sigma(), 0.55)
        with self.assertRaises(ValueError):
            self.task(history={"sigma": [0.0, 0.5]})

    def test_only_the_current_chunk_is_scored_unless_asked(self):
        task = self.task(history={"context": "prev", "context_sigma": 0.2})
        b = chunk_batch(B=1)
        w = task.loss_weight(b, [1, 2, 3, 4], False, [False, False, True, True])
        self.assertEqual(w[0, :, 0, 0].tolist(), [0.0, 0.0, 1.0, 1.0])
        task.l["frames"] = "all"
        w = task.loss_weight(b, [1, 2, 3, 4], False, [False, False, True, True])
        self.assertEqual(w[0, :, 0, 0].tolist(), [1.0] * 4)
        task.m["history"]["context_sigma"] = 0.0             # clean reference frames have nothing to predict
        w = task.loss_weight(b, [1, 2, 3, 4], False, [False, False, True, True])
        self.assertEqual(w[0, :, 0, 0].tolist(), [0.0, 0.0, 1.0, 1.0])

    def clip(self, seed, has_other=True, paste=False):
        b = chunk_batch(B=1, seed=seed, paste=paste)
        g = torch.Generator().manual_seed(seed)
        h, w = HW[0] // 8, HW[1] // 8
        b.update(objects=(torch.rand(1, T, h, w, generator=g) > 0.5).float(),
                 moving=(torch.rand(1, T, h, w, generator=g) > 0.7).float(),
                 revealed=(torch.rand(1, T, h, w, generator=g) > 0.8).float(),
                 warp_prev=b["target"][:, 1:9].clone(), has_other=torch.tensor([has_other]),
                 context=b["target"].clone())
        o = chunk_batch(B=1, seed=seed + 50, paste=paste)
        o["frame_clip_T_cam"][:, :, 0, 3] = 3.0
        for key in CD.OTHER_KEYS:
            if key in o:
                b[f"other_{key}"] = o[key]
        return b

    def test_the_table_of_every_evaluation(self):
        for paste in (False, True):
            model = tiny(paste=paste).eval()
            nn.init.normal_(model.dit.head.head.weight, std=0.2)
            with tempfile.TemporaryDirectory() as tmp:
                task = self.task(tmp, paste={"enabled": paste})
                task.step = 5
                clips = [self.clip(1, paste=paste), self.clip(2, paste=paste), self.clip(3, False, paste=paste)]
                numbers = task.evaluate(model, clips, torch.device("cpu"))
                folder = os.path.join(tmp, "samples", "step_00000005")
                with open(os.path.join(folder, "check_table.md")) as f:
                    table = f.read()
                files = sorted(os.listdir(os.path.join(folder, "val")))
                self.assertEqual(len(files), 5, files)               # two sampled clips (video + sheet), the legend
            rows = ["right", "no_feat", "other_image", "other_pose", "shuffled", "no_hist", "other_hist"]
            rows += ["no_paste", "other_paste"] if paste else []
            for row in rows:
                for tau in ("0.25", "0.50", "0.75", "1.00"):
                    self.assertIn(f"err/{row}@{tau}", numbers)
                self.assertIn(f"err_mov/{row}@1.00", numbers)
                self.assertIn(f"err_new/{row}@1.00", numbers)
                self.assertIn(f"| {row} |", table)
            for key in ("err/copy_prev", "err_mov/copy_prev", "err_new/copy_prev", "loss", "canvas_rel",
                        "canvas_change", "swap_to_other", "swap_to_own"):
                self.assertIn(key, numbers)
            videos = ["model", "no_hist", "other_feat", "copy_prev", "warp_prev", "ceiling"] + (["paste"] if paste else [])
            for video in videos:
                for region in ("", "_mov", "_new", "_all"):
                    self.assertIn(f"psnr{region}/{video}", numbers)
                self.assertIn(f"| {video} |", table)
            self.assertEqual(numbers["chk_clips"], 2.0)              # the clip without a partner is in no error row
            # an untrained model already tells the inputs apart
            self.assertNotAlmostEqual(numbers["err/right@1.00"], numbers["err/no_feat@1.00"], places=7)
            self.assertNotAlmostEqual(numbers["err/right@1.00"], numbers["err/other_image@1.00"], places=7)
            self.assertNotAlmostEqual(numbers["err/right@1.00"], numbers["err/other_pose@1.00"], places=7)
            self.assertNotAlmostEqual(numbers["err/right@1.00"], numbers["err/other_hist@1.00"], places=7)
            # the toy autoencoder gives back block averages: the warp stand-in (= the previous chunk) scores as it
            self.assertAlmostEqual(numbers["psnr_all/copy_prev"], numbers["psnr_all/warp_prev"], places=4)
            self.assertIn("psnr/model", task.summary(numbers))

    def test_a_checkpoint_gives_the_model_back(self):
        from realityview.tasks.stage2_chunk import load_trained_model

        task = self.task(history={"context": "prev"})
        task.build_stage1 = FakeStage1
        model = task.build_model()
        self.assertTrue(all(k.startswith(("stage1.", "vae.", "dit.")) for k in task.checkpoint_skip))
        state = {k: v for k, v in model.state_dict().items() if not k.startswith(tuple(task.checkpoint_skip))}
        self.assertTrue(any(k.startswith("cond.") for k in state))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "last.pt")
            torch.save({"cfg": task.cfg, "model": state, "step": 7}, path)
            import realityview.tasks.stage2_chunk as SC
            original = SC.Stage2ChunkTask.build_stage1
            SC.Stage2ChunkTask.build_stage1 = lambda self: FakeStage1()
            try:
                again, task2 = load_trained_model(path)
            finally:
                SC.Stage2ChunkTask.build_stage1 = original
        self.assertEqual(task2.step, 7)
        self.assertEqual(again.context, "prev")
        self.assertTrue(torch.equal(again.cond.mix_weight, model.cond.mix_weight))


class TestRoadPlaneBaseline(unittest.TestCase):
    K = np.array([[40.0, 0, 31.5], [0, 40.0, 15.5], [0, 0, 1]])
    # a camera 2 m above the road that looks ahead (x) and 10 degrees down
    @staticmethod
    def camera():
        a = np.deg2rad(10.0)
        fwd = np.array([np.cos(a), 0, -np.sin(a)])
        right = np.array([0, -1.0, 0])
        down = np.cross(fwd, right)
        T = np.eye(4)
        T[:3, :3] = np.stack([right, down, fwd], axis=1)
        T[:3, 3] = [0, 0, 2.0 + CD.ROAD_Z]
        return T

    def test_nothing_moves_when_the_vehicle_stands(self):
        g = np.random.default_rng(0)
        image = g.integers(0, 255, (32, 64, 3), dtype=np.uint8)
        out, valid = CD.warp_by_road_plane(image, np.ones((32, 64), bool), self.K, self.camera(), np.eye(4))
        self.assertTrue(valid[20:-1, 1:-1].all())                  # the lower part of the picture sees the road
        self.assertFalse(valid[:2].any())                    # above the horizon nothing can be moved
        self.assertLessEqual(int(np.abs(out.astype(int) - image.astype(int)).max()), 1)

    def test_a_road_point_goes_where_the_motion_puts_it(self):
        cam = self.camera()
        pts, hit = CD.road_points(self.K, cam, (64, 32))
        self.assertTrue(np.allclose(pts[hit][:, 2], CD.ROAD_Z))
        # the vehicle drives 1 m ahead between source and destination: a road point seen at the destination
        # was 1 m further ahead of the vehicle at the source time
        move = np.eye(4)
        move[0, 3] = 1.0
        image = np.zeros((32, 64, 3), np.uint8)
        v, u = 26, 31
        p_dst = pts[v, u]
        p_src = p_dst + [1.0, 0, 0]
        q = np.linalg.inv(cam) @ np.append(p_src, 1.0)
        us, vs = self.K[0, 0] * q[0] / q[2] + self.K[0, 2], self.K[1, 1] * q[1] / q[2] + self.K[1, 2]
        image[int(round(vs)), int(round(us))] = 255
        out, valid = CD.warp_by_road_plane(image, np.ones((32, 64), bool), self.K, cam, move)
        self.assertTrue(valid[v, u])
        self.assertGreater(int(out[v, u, 0]), 60)
        self.assertLess(vs, v)                               # further ahead = higher in the picture

    def test_places_without_content_are_not_moved(self):
        image = np.full((32, 64, 3), 200, np.uint8)
        content = np.zeros((32, 64), bool)
        out, valid = CD.warp_by_road_plane(image, content, self.K, self.camera(), np.eye(4))
        self.assertFalse(valid.any())
        self.assertTrue((out == image).all())                # kept as it was


if __name__ == "__main__":
    unittest.main()
