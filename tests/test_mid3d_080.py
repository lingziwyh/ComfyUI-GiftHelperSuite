"""CPU regressions for shot-local BEN3 selection and MatAnyone2 temporal guards."""
import json
import unittest
from unittest import mock

import numpy as np
import torch

if __package__:
    from .test_registration import load_suite
else:
    from test_registration import load_suite


class HybridCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hybrid = load_suite().hybrid_checks

    def setUp(self):
        self.masks = np.zeros((9, 64, 48), np.float32)
        self.rgb = np.zeros((*self.masks.shape, 3), np.float32)

    def test_quiet_frames_and_lower_detail_do_not_spend_budget(self):
        for start in (64, 36):
            self.rgb[:, start::2] = 1
            _, selected = self.hybrid.rank(self.rgb, self.masks, .50, .25)
            self.assertEqual(selected, [])

    def test_select_the_missing_checkpoint_regardless_of_position(self):
        self.masks[:, 6:32, 4:44] = 1
        self.rgb[:, 6:32:2, 4:44] = 1
        for i in (1, 3, 7):
            damaged = self.masks.copy()
            damaged[i] = 0
            _, selected = self.hybrid.rank(self.rgb, damaged, .50, .25)
            self.assertEqual(selected, [i])

    def test_budget_is_rounded_up_with_stable_ties(self):
        self.rgb[:, ::2] = 1
        for budget, expected in ((0., []), (.25, [0, 1, 2])):
            _, selected = self.hybrid.rank(self.rgb, self.masks, .50, budget)
            self.assertEqual(selected, expected)

    def test_reject_blank_solid_destructive_and_nonfinite_replacements(self):
        ben = self.masks[0]
        ben[10:35, 4:24] = 1
        for wrong in (np.zeros_like(ben), np.ones_like(ben), 1 - ben, np.full_like(ben, np.nan)):
            self.assertNotEqual(self.hybrid.evaluate(ben, wrong), "采用")
        self.assertNotEqual(self.hybrid.evaluate(self.masks[1], np.full_like(ben, .85)), "采用")
        self.assertEqual(self.hybrid.evaluate(ben, ben), "采用")

    def test_lazy_model_inputs_only_when_risk_is_detected(self):
        check = self.hybrid.GiftHybridChecks.check_lazy_status
        self.assertEqual(check({"selected": []}), [])
        self.assertEqual(check({"selected": [1]}, clip=object()), ["model", "vae"])

    def test_sparse_corrections_preserve_check_indices_and_original_ben_masks(self):
        self.rgb[[1, 4], ::2] = 1
        self.rgb[4, ::2] = .75
        frames, masks = torch.from_numpy(self.rgb), torch.from_numpy(self.masks)
        replacements = torch.zeros_like(masks[:2])
        replacements[0, 8:30, 3:42] = 1
        replacements[1] = 1  # spurious full-screen scene matte
        expected = masks.clone()
        expected[1] = replacements[0]
        h = self.hybrid
        with mock.patch.object(h.io, "NodeOutput", lambda *v: v, create=True), \
                mock.patch.object(h.mm, "throw_exception_if_processing_interrupted"), \
                mock.patch.object(h.GiftRMBG3CheckFrames, "matte", return_value=(replacements,)) as matte:
            indices = json.dumps([i * 12 for i in range(len(frames))])
            plan, = h.GiftCheckRisk.execute(frames, masks, indices, .5, .25)
            self.assertEqual(plan["selected"], [1, 4])
            revised, report = h.GiftHybridChecks.execute(frames, masks, plan, "test")
        matte.assert_called_once()
        self.assertTrue(torch.equal(matte.call_args.args[0], frames[[1, 4]]))
        self.assertTrue(torch.equal(revised, expected))
        self.assertEqual(masks.count_nonzero().item(), 0)
        self.assertIn("F12", report)
        self.assertIn("F48", report)


class TemporalGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = load_suite().adaptive_matting_v2

    def setUp(self):
        self.size = (80, 80)
        self.weight = self.node.importance(True, self.size)
        # A persistent lower subject and a large top-edge ice sheet seen at one key.
        self.masks = np.zeros((4, 80, 80), np.float32)
        self.masks[:, 48:68, 28:52] = 1
        self.masks[1, :16] = 1
        self.rows = [
            dict(frame=12*i, area=self.node.area(mask, self.weight), valid=True,
                 temporal=.05 if i == 1 else .9, score=score)
            for i, (score, mask) in enumerate(zip((.6, .95, .92, .7), self.masks))
        ]

    def test_one_off_border_layer_cannot_steal_anchor(self):
        anchor = self.node.choose_anchor(
            self.rows, [0, 12, 24, 36], self.masks, self.size, self.fail, 10, 1024, self.weight
        )
        self.assertEqual(anchor, 2)
        self.assertEqual(self.rows[1]["selection_reason"], "transient_border_layer")

    def test_forward_and_reverse_keep_the_lower_subject(self):
        for pos, step, order in ((1, 1, slice(None)), (2, -1, slice(None, None, -1))):
            support, excess = self.node.persistent_subject(
                pos, self.rows[order], self.masks[order], self.weight, step
            )
            self.assertTrue(support[48:68, 28:52].all())
            self.assertFalse(support[:16].any())
            self.assertTrue(excess[:16].all())
            self.assertFalse(excess[16:].any())

    def test_conservative_when_foreground_is_ambiguous_or_gradient_is_off(self):
        identify = self.node.persistent_subject
        self.assertIsNone(identify(1, self.rows, self.masks, None))
        self.masks[:, 50:65, 5:18] = 1  # two continuing subjects
        self.assertIsNone(identify(1, self.rows, self.masks, self.weight))
        self.masks[:, 50:65, 5:18] = 0
        self.masks[2:, :16] = 1  # new layer persists
        self.assertIsNone(identify(1, self.rows, self.masks, self.weight))

    def test_backfill_removes_only_disconnected_debris_until_the_subject_is_lost(self):
        support, excess = self.node.persistent_subject(1, self.rows, self.masks, self.weight)
        out = torch.from_numpy(self.masks[1]).repeat(6, 1, 1)
        out[:, 38:43, 4:12] = .8  # unrelated detail outside the rejected area
        out[3, 48:68, 28:52] = 0
        expected = out.clone()
        expected[1:3, :16] = 0
        with mock.patch.object(self.node.mm, "throw_exception_if_processing_interrupted"):
            self.assertEqual(self.node.prune_backfill(out, 0, 5, support, excess), 2)
        self.assertTrue(torch.equal(out, expected))

    def test_true_cut_isolated_from_a_flash(self):
        indices = [0, 4, 8, 12]
        rows = [dict(frame=t, valid=True, score=.8, area=.1) for t in indices]
        for row in rows[1:]:
            row.update(completeness=.8, temporal=.8)
        rows[1].update(area=.9, completeness=.1, temporal=.1, score=.4)
        masks = self.masks.copy()
        masks[1] = 1
        images = torch.zeros(16, 24, 24, 3)
        images[4] = 1
        scan = self.node.transition_windows
        with mock.patch.object(self.node.transition_guard.mm, "throw_exception_if_processing_interrupted"):
            self.assertEqual(scan(images, rows, indices, masks, self.weight), ([], set()))
            images[4:] = 1
            self.assertEqual(scan(images, rows, indices, masks, None), ([], set()))
            self.assertEqual(scan(images, rows, indices, masks, self.weight),
                             ([(0, 3, 0), (4, 15, 8)], {4}))

    def test_dark_flash_limits_only_unsupported_growth(self):
        image = torch.zeros(80, 80, 3)
        merged = torch.ones(80, 80)
        alternate = torch.zeros_like(merged)
        alternate[10:25, 20:48] = 1
        self.assertTrue(self.node.bridge_flash(image, merged, alternate, self.size))
        self.assertTrue(torch.equal(merged[alternate > 0], alternate[alternate > 0]))
        self.assertAlmostEqual(float(merged[0, 0]), .12)
        image.fill_(1.)
        merged.fill_(1.)
        self.assertFalse(self.node.bridge_flash(image, merged, alternate, self.size))
        self.assertTrue((merged == 1).all())

    def test_structural_repair_does_not_bring_back_rejected_scene_masks(self):
        seeds = torch.zeros(2, 80, 80)
        seeds[:, 4:28, 20:60] = 1
        seeds[:, 52:76, 20:60] = 1
        tracked = seeds.clone()
        tracked[:, 8:20, 32:46] = 0
        tracked[:, 52:] = 0
        expected = tracked.clone()
        expected[0, 8:20, 32:46] = 1
        rows = [dict(valid=True, score=.9, temporal=.8, light_coverage=None)] * 2
        report = dict(checks=[], rejected=[1])
        self.node.restore(torch.zeros(2, 80, 80, 3), seeds, tracked, [0, 1], rows,
                          0, .9, report, lambda: None, upper_priority=True)
        self.assertTrue(torch.equal(tracked, expected))
        self.assertEqual(report["key_protections"], 1)
        self.assertEqual(report["structure_checks"][1]["action"], "untrusted")

    def test_no_anchor_returns_safe_empty_matte_without_loading_models(self):
        frames = torch.zeros(5, 24, 24, 3)
        empty = torch.zeros(2, 24, 24)
        node = self.node.GiftAdaptiveMattingV2
        args = (frames, empty, "[0, 4]")
        self.assertEqual(node.check_lazy_status(*args), [])
        self.assertEqual(node.check_lazy_status(*args, fallback_masks=None), ["fallback_masks"])
        with mock.patch.object(self.node.io, "NodeOutput", lambda *v: v, create=True):
            alpha, report, anchor, score = node.execute(*args, .025, .6, 10, 1024, auto_download=False)
        self.assertEqual((anchor, score), (-1, 0.))
        self.assertTrue(torch.equal(alpha, torch.zeros_like(frames[..., 0])))
        self.assertEqual(json.loads(report)["status"], "no_valid_anchor")


if __name__ == "__main__":
    unittest.main()
