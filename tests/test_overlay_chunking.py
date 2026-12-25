"""Regression tests for the original overlay and opt-in video chunking."""
import inspect
import sys
import unittest
from unittest.mock import patch

import torch

from tests.test_registration import load_suite


class OverlayChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        suite = load_suite()
        cls.overlay = suite.NODE_CLASS_MAPPINGS["FastBottomFitOverlay"]
        cls.compat = suite.NODE_CLASS_MAPPINGS["GiftMid3DFast"]

    def setUp(self):
        gen = torch.Generator().manual_seed(778)
        self.bg = torch.rand((1, 21, 18, 3), generator=gen)
        self.layer = torch.rand((7, 13, 17, 3), generator=gen)
        self.fore = torch.rand((7, 16, 10, 3), generator=gen)
        self.mask = torch.rand((7, 9, 15), generator=gen)
        self.node = self.overlay()

    def compare(self, bg, layer, chunk=3, **kw):
        full = self.node.composite(bg, layer, **kw)
        outputs = self.node.composite(bg, layer, chunk_size=chunk, **kw)
        for reference, actual in zip(full, outputs):
            self.assertEqual(actual.device.type, "cpu")
            torch.testing.assert_close(actual, reference.cpu(), rtol=1e-5, atol=1e-6)

    def test_append_only_chunk_option_and_outputs(self):
        schema = self.overlay.INPUT_TYPES()
        self.assertEqual(list(schema["optional"])[-2:], ["center_scale", "chunk_size"])
        self.assertEqual(schema["optional"]["chunk_size"][1]["default"], 0)
        self.assertEqual(list(inspect.signature(self.node.composite).parameters)[-2:],
                         ["fade_frames", "chunk_size"])
        self.assertEqual(self.node.RETURN_NAMES, ("image", "mask", "packed_image"))

    def test_presets_separate_foreground_and_mismatched_mask_sizes(self):
        for preset in self.overlay.PRESET_OPTIONS:
            for mode in ("Original Size", "Fit Content (Dynamic Height)"):
                with self.subTest(preset=preset, size=mode):
                    self.compare(self.bg, self.layer, foreground_image=self.fore,
                                 foreground_mask=self.mask, layer_mask=self.mask[0],
                                 opacity=.74, fade_frames=5, center_scale=.7,
                                 preset=preset, packed_size_mode=mode)

    def test_broadcast_images_and_masks(self):
        self.compare(self.bg, self.layer[:1], foreground_image=self.fore,
                     layer_mask=self.mask, foreground_mask=self.mask[:1], chunk=2)
        self.compare(self.fore, self.layer[:1], foreground_image=self.bg,
                     layer_mask=self.mask[0], foreground_mask=self.mask, chunk=1)
        self.compare(self.bg, self.layer, foreground_mask=self.mask[:4], chunk=16)
        self.compare(self.bg, self.layer, foreground_image=self.fore[:1], fade_frames=1)
        self.compare(self.bg, self.layer[:1], fade_frames=10)

    def test_only_full_clip_fades_not_chunk_boundaries(self):
        for chunk in (1, 2, 3, 7, 16):
            _, mask, _ = self.node.composite(self.bg, self.layer, fade_frames=3, chunk_size=chunk)
            self.assertEqual(mask[:, -1, 0].tolist(), [0., .5, 1., 1., 1., .5, 0.])

    def test_disabled_packed_still_returns_background(self):
        self.compare(self.bg, self.layer, chunk=2, enable_packed_output=False, center_scale=0.)
        self.compare(self.bg[:, :6], self.layer, center_scale=.6, fade_mode="Rounded Rect")
        with self.assertRaisesRegex(ValueError, "exceeds background"):
            self.node.composite(self.bg[:, :6], self.layer, clip_if_too_tall=False, chunk_size=2)

    def test_fixed_canvas_and_tail(self):
        self.compare(self.bg, self.layer[:3], foreground_image=self.fore[:3],
                     foreground_mask=self.mask[:3], packed_size_mode="Fixed Canvas (1440x1280)",
                     fade_frames=2, chunk=2)

    def test_validate_before_slicing_masks(self):
        for bad in (self.mask[:6], self.mask.repeat(2, 1, 1)):
            with self.assertRaisesRegex(ValueError, "Mask batch size"):
                self.node.composite(self.bg, self.layer, layer_mask=bad, chunk_size=3)
            with self.assertRaisesRegex(ValueError, "Mask batch size"):
                self.node.composite(self.bg, self.layer, foreground_image=self.layer,
                                    foreground_mask=bad, chunk_size=3)
        with self.assertRaisesRegex(ValueError, "Incompatible batch sizes"):
            self.node.composite(self.fore[:4], self.layer, chunk_size=3)
        for invalid in (-1, 17, 2.5):
            with self.assertRaisesRegex(ValueError, "chunk_size"):
                self.node.composite(self.bg, self.layer, chunk_size=invalid)

    def test_actual_windows_and_single_fade(self):
        with patch.object(self.node, "_composite_frames", wraps=self.node._composite_frames) as run, \
             patch.object(self.node, "_make_temporal_fade_envelope",
                          wraps=self.node._make_temporal_fade_envelope) as fade:
            self.node.composite(self.bg, self.layer, chunk_size=3, fade_frames=4)
        self.assertEqual([len(c.args[0]) for c in run.call_args_list], [3, 3, 1])
        self.assertEqual(fade.call_count, 1)
        self.assertEqual(fade.call_args.args[0], 7)

    def test_old_mid3d_entry_point_shares_the_same_compositor(self):
        settings = dict(fade_mode="Top Fade", fade_frames=5, top_fade_ratio=.045,
                        background_fade_ratio=.5, packed_size_mode="Original Size")
        expected = self.node.composite(self.bg, self.layer, foreground_image=self.layer,
                                       foreground_mask=self.mask, chunk_size=2, **settings)
        # The standalone registration stub has no V3 output constructor.
        module = sys.modules[self.compat.__module__]
        with patch.object(module.io, "NodeOutput", create=True, side_effect=lambda *args: args):
            actual = self.compat.execute(self.bg, self.layer, self.mask, 2, **settings)
        for a,b in zip(expected, actual):
            torch.testing.assert_close(a,b)
        with self.assertRaises(ValueError):
            self.compat.execute(self.bg, self.layer, self.mask[:1], 2, **settings)
