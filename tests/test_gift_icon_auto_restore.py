from __future__ import annotations

import unittest

import torch

from tests.test_registration import load_suite


class GiftIconAutoRestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node_class = load_suite().NODE_CLASS_MAPPINGS["GiftIconAutoRestore"]

    @staticmethod
    def make_inputs():
        height, width = 48, 64
        subject = torch.zeros(1, height, width, 4)
        subject[:, 14:38, 24:40, 0] = 0.85
        subject[:, 14:38, 24:40, 1] = 0.35
        subject[:, 14:38, 24:40, 2] = 0.10
        subject[:, 14:38, 24:40, 3] = 1.0
        mask = subject[..., 3].clone()

        source = torch.zeros(1, height, width, 3)
        source[:, 14:38, 24:40] = subject[:, 14:38, 24:40, :3]
        # A soft blue glow lives outside the solid subject mask.
        source[:, 8:44, 18:46, 2] = torch.maximum(
            source[:, 8:44, 18:46, 2],
            torch.full((1, 36, 28), 0.18),
        )
        return subject, mask, source

    def run_node(self, **overrides):
        subject, mask, source = self.make_inputs()
        options = {
            "fx_strength": 1.0,
            "unmult_black_point": 0.105,
            "fx_reach": 0.6,
            "fx_edge_feather": 2,
            "alpha_cutoff": 0.001,
            "enable_edge_fade": True,
            "edge_guard_percent": 0.0,
            "edge_feather_percent": 2.5,
            "min_effect_visibility": 0.004,
            "crop_padding": 0,
            "output_padding": 0,
            "target_size": 96,
            "thumbnail_size": 24,
            "preview_scale": 1.0,
            "preview_canvas_size": 96,
            "performance_mode": "cpu",
        }
        options.update(overrides)
        return self.node_class().restore_and_export(subject, mask, source, **options)

    def test_outputs_have_standard_square_shapes_and_rgba(self):
        preview, icon, thumbnail = self.run_node()
        self.assertEqual(tuple(preview.shape), (1, 96, 96, 3))
        self.assertEqual(tuple(icon.shape), (1, 96, 96, 4))
        self.assertEqual(tuple(thumbnail.shape), (1, 24, 24, 4))
        self.assertTrue(preview.is_contiguous())
        self.assertTrue(icon.is_contiguous())
        self.assertTrue(thumbnail.is_contiguous())

    def test_schema_keeps_production_defaults(self):
        required = self.node_class.INPUT_TYPES()["required"]
        self.assertEqual(required["unmult_black_point"][1]["default"], 0.105)
        self.assertEqual(required["output_padding"][1]["default"], 8)
        self.assertEqual(required["preview_canvas_size"][1]["default"], 1680)
        self.assertEqual(required["performance_mode"][1]["default"], "auto")

    def test_fx_controls_preserve_the_original_image_sockets_and_widget_order(self):
        schema = self.node_class.INPUT_TYPES()
        self.assertEqual(tuple(schema["required"]), (
            "subject_rgba", "subject_mask", "original_black_image",
            "fx_strength", "unmult_black_point", "fx_reach", "fx_edge_feather",
            "alpha_cutoff", "enable_edge_fade", "edge_guard_percent",
            "edge_feather_percent", "min_effect_visibility", "crop_padding",
            "output_padding", "target_size", "thumbnail_size", "preview_scale",
            "preview_canvas_size", "performance_mode",
        ))
        optional = schema["optional"]
        self.assertEqual(tuple(optional), (
            "preview_background", "edge_guard_mask", "fx_mode", "unmult_alpha_gamma",
            "edge_fade_shape",
        ))
        self.assertEqual(tuple(optional["fx_mode"][0]), ("legacy_auto", "ae_full", "ae_auto"))
        self.assertEqual(optional["fx_mode"][1]["default"], "legacy_auto")
        self.assertEqual(optional["unmult_alpha_gamma"][1]["default"], 1.0)
        self.assertEqual(optional["edge_fade_shape"][0], [
            "all_edges", "bottom_arc", "bottom_arc_safe", "bottom_natural", "dual_layer",
        ])
        self.assertEqual(optional["edge_fade_shape"][1]["default"], "all_edges")

    def test_omitting_fx_mode_keeps_the_legacy_glow_curve(self):
        original = self.run_node()
        explicit = self.run_node(fx_mode="legacy_auto", unmult_alpha_gamma=1.0)
        for actual, expected in zip(original, explicit):
            torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(float(original[1][0, 8, 48, 3]), (0.18 - 0.105) / (1 - 0.105), places=5)

    def test_ae_full_matches_unmult_then_subject_over_pixel_for_pixel(self):
        nodes = load_suite().NODE_CLASS_MAPPINGS
        subject = torch.zeros(1, 64, 64, 4)
        subject[0, :12, :16] = torch.tensor([1.0, 0.75, 0.2, 1.0])
        subject[0, 12:16, :16] = torch.tensor([0.2, 0.8, 1.0, 0.35])
        mask = subject[..., 3].clone()
        source = torch.zeros(1, 64, 64, 3)
        source[0, :16, :16] = torch.tensor([0.9, 0.2, 0.4])
        source[0, 32:36, 40:44] = torch.tensor([0.04, 0.18, 0.3])
        for opacity, black_point, gamma in ((1.0, 0.0, 1.0), (0.7, 0.06, 0.8)):
            with self.subTest(opacity=opacity, black_point=black_point, gamma=gamma):
                # Preserve full-canvas bounds even when the manual black point removes faint blue.
                source[0, -4:, -4:, 2] = 1.0 / 255.0 if black_point == 0 else 0.35
                background, = nodes["AEUnmultRGBA"]().unmult(
                    source, mode="max_rgb", black_point=black_point, alpha_gamma=gamma,
                )
                expected, = nodes["AEAlphaOverRGBA"]().alpha_over(
                    background, subject, blend_mode="normal", background_opacity=opacity,
                    resize_foreground_to_background="bilinear",
                    foreground_rgb_mode="straight_rgb_standard",
                    output_rgb_mode="straight_alpha_standard",
                )
                preview, icon, thumbnail = self.node_class().restore_and_export(
                    subject, mask, source,
                    fx_mode="ae_full", fx_strength=opacity, unmult_black_point=black_point,
                    unmult_alpha_gamma=gamma, enable_edge_fade=False, alpha_cutoff=0.0,
                    fx_reach=0.05, fx_edge_feather=0, min_effect_visibility=0.2,
                    target_size=64, thumbnail_size=16, output_padding=0,
                    preview_scale=1.0, preview_background=torch.zeros(1, 64, 64, 3),
                    performance_mode="cpu",
                )
                torch.testing.assert_close(icon, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(preview, expected[..., :3] * expected[..., 3:])
                # The source is constant inside each 4x4 thumbnail footprint.
                torch.testing.assert_close(thumbnail, expected[:, ::4, ::4])
                torch.testing.assert_close(icon[0, 0, 0], subject[0, 0, 0])
                if black_point == 0:
                    self.assertAlmostEqual(float(icon[0, -1, -1, 3]), 1.0 / 255.0, places=6)

    def test_ae_full_applies_edge_fade_once_after_compositing(self):
        subject = torch.ones(1, 64, 64, 4)
        subject[..., 1:3] = 0.25
        _, icon, _ = self.node_class().restore_and_export(
            subject, subject[..., 3], torch.ones(1, 64, 64, 3),
            fx_mode="ae_full", fx_strength=1.0, unmult_black_point=0.0,
            enable_edge_fade=True, edge_guard_mask=torch.full((1, 64, 64), 0.5),
            alpha_cutoff=0.0, target_size=64, thumbnail_size=16,
            output_padding=0, preview_canvas_size=64, performance_mode="cpu",
        )
        torch.testing.assert_close(icon[..., :3], subject[..., :3])
        torch.testing.assert_close(icon[..., 3], torch.full_like(icon[..., 3], 0.5))

    def test_ae_full_cutoff_uses_combined_alpha(self):
        subject = torch.ones(1, 64, 64, 4)
        subject[0, 20:24, 20:24, 3] = 0.08
        subject[0, 32:36, 32:36, 3] = 0.0
        source = torch.full((1, 64, 64, 3), 0.08)
        _, icon, _ = self.node_class().restore_and_export(
            subject, subject[..., 3], source,
            fx_mode="ae_full", fx_strength=1.0, unmult_black_point=0.0,
            enable_edge_fade=False, alpha_cutoff=0.1,
            target_size=64, thumbnail_size=16, output_padding=0,
            preview_canvas_size=64, performance_mode="cpu",
        )
        self.assertAlmostEqual(float(icon[0, 20, 20, 3]), 0.08 + 0.08 * 0.92, places=6)
        self.assertEqual(float(icon[0, 32, 32, 3]), 0.0)

    def test_ae_full_respects_source_alpha_and_broadcasts_subject(self):
        subject = torch.zeros(1, 32, 32, 4)
        source = torch.ones(2, 64, 64, 4)
        source[0, ..., 3] = 0.25
        source[1, ..., 3] = 0.75
        _, icon, thumbnail = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full",
            fx_strength=1.0, unmult_black_point=0.0, enable_edge_fade=False,
            alpha_cutoff=0.0, target_size=64, thumbnail_size=16, output_padding=0,
            preview_canvas_size=64, performance_mode="cpu",
        )
        torch.testing.assert_close(icon, source)
        torch.testing.assert_close(thumbnail, source[:, ::4, ::4])

    def test_ae_auto_adapts_per_image_with_a_bright_subject_on_the_edge(self):
        subject = torch.zeros(1, 32, 32, 4)
        subject[:, -8:] = torch.tensor([1.0, 0.8, 0.7, 1.0])
        subject[:, :2, :2, 3] = 1.0 / 255.0  # residual mask in an empty corner
        source = torch.zeros(2, 64, 64, 3)
        for i, floor in enumerate((4, 16)):
            source[i] = floor / 255.0
            source[i, ::2, ::2] = (floor + 2) / 255.0
        source[:, -16:] = subject[0, -1, 0, :3]
        source[:, :4, 28:36] = torch.tensor([0.02, 0.08, 0.2])
        _, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_auto",
            fx_strength=1.0, unmult_black_point=0.4, unmult_alpha_gamma=3.0,
            enable_edge_fade=False, alpha_cutoff=0.0,
            target_size=64, thumbnail_size=16, output_padding=0,
            preview_canvas_size=64, performance_mode="cpu",
        )
        for output in (icon, thumb):
            self.assertEqual(int(output[:, 0, 0, 3].count_nonzero()), 0)
            self.assertEqual(int(output[:, 0, -1, 3].count_nonzero()), 0)
            torch.testing.assert_close(output[:, -1, 0], subject[0, -1, 0].expand(2, -1))
            glow = output[:, 0, output.shape[2] // 2]
            torch.testing.assert_close(glow[:, :3] * glow[:, 3:], source[:, 0, 32])
            self.assertLess(float(glow[:, 3].max()), 0.25)
        # Distinct per-image levels, also checking that the ignored manual
        # settings cannot accidentally override the automatic calculation.
        for i, (black, gamma) in enumerate(((6 / 255, 0.90402448), (18 / 255, 0.76))):
            expected = ((0.2 - black) / (1.0 - black)) ** gamma
            self.assertAlmostEqual(float(icon[i, 0, 32, 3]), expected, delta=0.004)

    def test_ae_auto_keeps_pure_black_and_one_step_colored_light(self):
        subject = torch.zeros(1, 64, 64, 4)
        source = torch.zeros(1, 64, 64, 3)
        source[:, :4, :4, 2] = 1.0 / 255
        source[:, -4:, -4:, 0] = 0.9
        options = dict(
            fx_strength=1.0, enable_edge_fade=False, alpha_cutoff=0.0, output_padding=0,
            target_size=64, thumbnail_size=16, preview_canvas_size=64, performance_mode="cpu",
        )
        run = self.node_class().restore_and_export
        auto = run(subject, subject[..., 3], source, fx_mode="ae_auto", **options)
        full = run(subject, subject[..., 3], source, fx_mode="ae_full", unmult_black_point=0, **options)
        for result, expected in zip(auto, full):
            torch.testing.assert_close(result, expected)
        self.assertAlmostEqual(float(auto[1][0, 0, 0, 3]), 1.0 / 255, places=6)

    def test_ae_auto_falls_back_on_unreliable_backgrounds(self):
        source = torch.full((3, 64, 64, 4), 0.05)
        source[..., 3] = 1.0
        source[0, ..., :3] = torch.tensor([0.09, 0.02, 0.11])  # colored haze
        source[1, :32, :, :3] = 0.12  # two different gray levels
        source[2, ..., 3] = 0.0  # invisible RGB should never drive the black point
        source[2, 20:44, 20:44, 3] = 1.0
        subject = torch.zeros(1, 64, 64, 4)
        options = dict(
            fx_strength=1.0, enable_edge_fade=False, alpha_cutoff=0.0, output_padding=0,
            target_size=64, thumbnail_size=16, preview_canvas_size=64, performance_mode="cpu",
        )
        run = self.node_class().restore_and_export
        auto = run(subject, subject[..., 3], source, fx_mode="ae_auto", **options)
        full = run(subject, subject[..., 3], source, fx_mode="ae_full", unmult_black_point=0, **options)
        for result, expected in zip(auto, full):
            torch.testing.assert_close(result, expected)

    def test_final_alpha_includes_glow_beyond_the_subject_mask(self):
        _, icon, _ = self.run_node()
        alpha = icon[0, ..., 3]
        nonzero = torch.nonzero(alpha > 0.001, as_tuple=False)
        alpha_height = int(nonzero[:, 0].max() - nonzero[:, 0].min() + 1)
        alpha_width = int(nonzero[:, 1].max() - nonzero[:, 1].min() + 1)
        # The source glow is wider than the 16x24 subject and must affect the crop.
        self.assertGreater(alpha_width / alpha_height, 16 / 24)

    def test_long_alpha_edge_touches_canvas_and_short_edge_is_transparent(self):
        _, icon, thumbnail = self.run_node()
        for image, last in ((icon, 95), (thumbnail, 23)):
            alpha = image[0, ..., 3]
            nonzero = torch.nonzero(alpha > (0.5 / 255.0), as_tuple=False)
            y_min, x_min = nonzero.min(dim=0).values.tolist()
            y_max, x_max = nonzero.max(dim=0).values.tolist()
            self.assertTrue(
                (y_min == 0 and y_max == last) or (x_min == 0 and x_max == last)
            )
            self.assertTrue(
                bool(torch.all(alpha[:, 0] == 0))
                or bool(torch.all(alpha[0, :] == 0))
            )

    def test_preview_background_is_used_without_changing_rgba_outputs(self):
        background = torch.full((1, 120, 140, 3), 0.25)
        preview, icon, thumbnail = self.run_node(preview_background=background)
        self.assertEqual(tuple(preview.shape), (1, 120, 140, 3))
        self.assertEqual(tuple(icon.shape), (1, 96, 96, 4))
        self.assertEqual(tuple(thumbnail.shape), (1, 24, 24, 4))
        self.assertTrue(torch.allclose(preview[0, 0, 0], torch.full((3,), 0.25)))

    def test_lifted_black_noise_does_not_become_valid_crop_content(self):
        subject, mask, source = self.make_inputs()
        torch.manual_seed(7)
        noisy_source = (source + torch.rand_like(source) * 0.004).clamp(0.0, 1.0)
        _, icon, _ = self.node_class().restore_and_export(
            subject,
            mask,
            noisy_source,
            fx_strength=1.0,
            unmult_black_point=0.105,
            fx_reach=0.8,
            fx_edge_feather=2,
            alpha_cutoff=0.001,
            enable_edge_fade=True,
            edge_guard_percent=0.0,
            edge_feather_percent=2.5,
            min_effect_visibility=0.006,
            crop_padding=0,
            output_padding=0,
            target_size=96,
            thumbnail_size=24,
            preview_scale=1.0,
            preview_canvas_size=96,
            performance_mode="cpu",
        )
        alpha = icon[0, ..., 3]
        # Background lift is present everywhere in the source, but the exported
        # icon still has true transparent padding instead of a full-canvas haze.
        self.assertTrue(bool(torch.all(alpha[:, 0] == 0)))
        self.assertTrue(bool(torch.all(alpha[:, -1] == 0)))

    def test_edge_guard_softens_a_subject_cut_by_the_source_canvas(self):
        height, width = 40, 64
        subject = torch.zeros(1, height, width, 4)
        subject[:, 10:30, :, :3] = 0.8
        subject[:, 10:30, :, 3] = 1.0
        mask = subject[..., 3].clone()
        source = subject[..., :3].clone()
        common = dict(
            fx_strength=0.0,
            unmult_black_point=0.105,
            fx_reach=0.2,
            fx_edge_feather=2,
            alpha_cutoff=0.001,
            min_effect_visibility=0.006,
            crop_padding=0,
            output_padding=0,
            target_size=64,
            thumbnail_size=16,
            preview_scale=1.0,
            preview_canvas_size=64,
            performance_mode="cpu",
        )
        _, hard, _ = self.node_class().restore_and_export(
            subject,
            mask,
            source,
            enable_edge_fade=False,
            edge_guard_percent=0.0,
            edge_feather_percent=20.0,
            **common,
        )
        _, soft, _ = self.node_class().restore_and_export(
            subject,
            mask,
            source,
            enable_edge_fade=True,
            edge_guard_percent=0.0,
            edge_feather_percent=20.0,
            **common,
        )
        hard_alpha = hard[0, ..., 3]
        soft_alpha = soft[0, ..., 3]
        self.assertGreater(float(hard_alpha[:, 0].max()), 0.95)
        self.assertLess(float(soft_alpha[:, 0].max()), 0.15)
        self.assertGreater(float(soft_alpha.max()), 0.95)

    def test_bottom_arc_follows_the_fitted_hem_and_leaves_top_and_rgb_untouched(self):
        # Wide content with a flat, opaque lower edge well above the canvas edge.
        subject = torch.full((1, 112, 128, 4), 0.80)
        subject[..., 3] = 1.0
        run = self.node_class().restore_and_export
        inputs = (subject, subject[..., 3], subject[..., :3])
        options = dict(
            fx_mode="ae_auto", fx_strength=1.0, edge_fade_shape="bottom_arc",
            edge_feather_percent=8.0, target_size=128, thumbnail_size=32, output_padding=4,
            preview_scale=1.0, preview_background=torch.zeros(1, 128, 128, 3),
            performance_mode="cpu",
        )
        before = run(*inputs, enable_edge_fade=False, **options)
        after = run(*inputs, enable_edge_fade=True, **options)
        for plain, faded in zip(before[1:], after[1:]):
            n = plain.shape[1]
            x = n // 2
            bottom = int(torch.nonzero(plain[0, :, x, 3])[-1, 0])
            self.assertLess(bottom, n - 1)
            self.assertTrue(torch.equal(plain[:, :int(n * 0.7)], faded[:, :int(n * 0.7)]))
            self.assertEqual(float(faded[0, bottom, :, 3].max()), 0.0)
            self.assertTrue(torch.equal(faded, faded.flip(2)))
            # A lower row is visible in the center and clear towards its corners.
            y = bottom - round(n * 0.04)
            self.assertGreater(float(faded[0, y, x, 3]), 0.1)
            self.assertLess(float(faded[0, y, x, 3]), 0.9)
            self.assertEqual(float(faded[0, y, n // 5, 3]), 0.0)
            self.assertTrue(torch.all(faded[..., 3] <= plain[..., 3]))
            visible = faded[..., 3] > 0
            self.assertTrue(torch.equal(faded[..., :3][visible], plain[..., :3][visible]))
        torch.testing.assert_close(after[0], after[1][..., :3] * after[1][..., 3:])

    def test_safe_arc_recovers_the_lower_sides_without_changing_scale_or_clipping_the_hem(self):
        subject = torch.ones(1, 112, 128, 4)
        subject[..., :3] = torch.tensor([0.9, 0.7, 0.3])
        run = self.node_class().restore_and_export
        inputs = (subject, subject[..., 3], subject[..., :3])
        options = dict(
            fx_mode="ae_auto", enable_edge_fade=True, edge_feather_percent=4.0,
            target_size=128, thumbnail_size=64, output_padding=4, preview_scale=1.0,
            preview_background=torch.zeros(1, 128, 128, 3), performance_mode="cpu",
        )
        old = run(*inputs, edge_fade_shape="bottom_arc", **options)
        new = run(*inputs, edge_fade_shape="bottom_arc_safe", **options)
        for before, after in zip(old[1:], new[1:]):
            n = before.shape[1]
            self.assertTrue(torch.equal(before[:, :int(n * 0.7)], after[:, :int(n * 0.7)]))
            self.assertGreater(float(after[..., 3].sum()), float(before[..., 3].sum()))
            alpha = after[0, ..., 3]
            self.assertTrue(torch.equal(alpha, alpha.flip(1)))
            r = (n - 1) * 0.5
            axis = torch.arange(n) - r
            outside = axis[None, :].square() + axis[:, None].square() > r ** 2
            self.assertFalse(bool(alpha[outside & (axis[:, None] > 0.28 * n)].any()))
            torch.testing.assert_close(alpha[:, n // 2], before[0, :, n // 2, 3], atol=0.002, rtol=0)
            self.assertTrue(bool(((alpha[:, n // 2] > 0) & (alpha[:, n // 2] < 1)).any()))
        torch.testing.assert_close(new[0], new[1][..., :3] * new[1][..., 3:])

    def test_natural_hem_keeps_source_position_and_unclipped_breakouts(self):
        subject = torch.zeros(1, 128, 128, 4)
        subject[:, 24:, 45:123] = torch.tensor([0.8, 0.6, 0.4, 1.0])
        # A floating ribbon and star near the lower left, outside the circle.
        subject[:, 106:121, 6:20] = torch.tensor([0.9, 0.5, 0.1, 1.0])
        original = subject[..., :3].clone()
        original[:, 125:127, 23:25, 2] = 0.4
        preview, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], original, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            edge_feather_percent=6.0, target_size=128, thumbnail_size=64, output_padding=0,
            preview_background=torch.zeros(1, 128, 128, 3), preview_scale=1.0, performance_mode="cpu",
        )
        self.assertTrue(torch.equal(icon[:, :24], torch.zeros_like(icon[:, :24])))
        torch.testing.assert_close(icon[0, 24, 64], subject[0, 24, 64])
        torch.testing.assert_close(icon[0, 118, 9], subject[0, 118, 9])
        self.assertAlmostEqual(float(icon[0, 126, 24, 3]), 0.4, places=5)
        # The skirt can extend past the circle too. Only the cut fades.
        self.assertGreater(float(icon[0, 110, 111, 3]), 0.9)
        self.assertTrue(bool((icon[0, -1, 45:123] == 0).all()))
        self.assertTrue(bool((icon[0, 123, 68, 3] > 0) & (icon[0, 123, 68, 3] < 1)))
        torch.testing.assert_close(icon[0, 123, 68, :3], subject[0, 123, 68, :3])
        torch.testing.assert_close(thumb[..., 3], icon[..., 3].reshape(1,64,2,64,2).mean((2,4)))
        torch.testing.assert_close(preview, icon[..., :3] * icon[..., 3:])

    def test_natural_hem_handles_a_narrow_cut_on_a_larger_subject_mask(self):
        # The four-pixel bottom contact can disappear when mapping the subject
        # onto the much smaller original. Its centroid must stay finite.
        subject = torch.zeros(1, 64, 1024, 4)
        subject[:, 12:48, 320:704] = 1.0
        subject[:, -4:, 510:514] = 1.0
        source = torch.full((1, 64, 64, 3), 0.25)
        outputs = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            target_size=64, thumbnail_size=16, output_padding=0, edge_feather_percent=5.6,
            preview_canvas_size=64, performance_mode="cpu",
        )
        for image in outputs:
            self.assertTrue(torch.isfinite(image).all())
        self.assertGreater(float(outputs[1][0, 32, 32, 3]), 0.9)

    def test_natural_hem_decides_per_image_and_ignores_single_row_sparks(self):
        subject = torch.zeros(2, 64, 64, 4)
        subject[:, 15:51, 20:40] = 1.0
        subject[1, 51:, 20:40] = 1.0
        source = subject[..., :3].clone()
        source[0, -1, :12, 2] = 0.8
        opts = dict(
            fx_mode="ae_auto", fx_strength=1.0, edge_fade_shape="bottom_natural",
            target_size=64, thumbnail_size=16, output_padding=2, preview_canvas_size=64,
            performance_mode="cpu",
        )
        run = self.node_class().restore_and_export
        plain = run(subject, subject[..., 3], source, enable_edge_fade=False, **opts)
        soft = run(subject, subject[..., 3], source, enable_edge_fade=True, **opts)
        for before, after in zip(plain, soft):
            self.assertTrue(torch.equal(before[0], after[0]))
            self.assertFalse(torch.equal(before[1], after[1]))
        self.assertEqual(float(soft[1][1, -2:, :, 3].max()), 0.0)

    def test_natural_hem_extends_to_bottom_smoke_without_moving_the_subject(self):
        subject = torch.zeros(2, 128, 128, 4)
        subject[:, 24:, 44:108] = 1.0
        source = subject[..., :3].clone()
        source[1, 88:, 8:48, 0] = 0.65
        # A floating detail above a separate patch of haze in the same columns.
        source[1, 121:, 113:124, 2] = 0.5
        source[1, 115:119, 116:122, 2] = 0.8
        _, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            edge_feather_percent=5.6, target_size=128, thumbnail_size=32, output_padding=0,
            preview_canvas_size=128, performance_mode="cpu",
        )
        for out in (icon, thumb):
            n = out.shape[1]
            self.assertTrue(torch.equal(out[0, :, 3*n//8:13*n//16], out[1, :, 3*n//8:13*n//16]))
            self.assertEqual(float(out[1, -1, :n//4, 3].max()), 0.0)
        self.assertAlmostEqual(float(icon[1, 100, 16, 3]), 0.65, places=5)
        self.assertTrue(0.0 < float(icon[1, 114, 16, 3]) < 0.65)
        self.assertEqual(float(icon[1, 122, 16, 3]), 0.0)
        self.assertEqual(float(icon[1, -1, 118, 3]), 0.0)
        self.assertAlmostEqual(float(icon[1, 117, 118, 3]), 0.8, places=5)

    def test_natural_bottom_light_alone_fades_locally_only_on_actual_contact(self):
        subject = torch.zeros(2, 96, 128, 4)
        subject[:, 16:86, 48:90] = 1.0
        source = subject[..., :3].clone()
        source[:, 75:, 8:28, 0] = 0.6
        source[1, -1, 8:28, 0] = 0.0
        run = self.node_class().restore_and_export
        opts = dict(
            fx_mode="ae_full", fx_strength=1.0, unmult_black_point=0.0,
            edge_fade_shape="bottom_natural", edge_feather_percent=8.0,
            target_size=128, thumbnail_size=32, output_padding=4, preview_canvas_size=128,
            performance_mode="cpu",
        )
        plain = run(subject, subject[..., 3], source, enable_edge_fade=False, **opts)
        soft = run(subject, subject[..., 3], source, enable_edge_fade=True, **opts)
        for before, after in zip(plain, soft):
            self.assertTrue(torch.equal(before[1], after[1]))
            self.assertTrue(torch.equal(before[0, :, before.shape[2]//2:], after[0, :, after.shape[2]//2:]))
        for before, after in zip(plain[1:], soft[1:]):
            x = after.shape[2] // 8
            last = int(torch.where(before[0, :, x, 3] > 0)[0][-1])
            self.assertEqual(float(after[0, last, x, 3]), 0.0)
            self.assertTrue(0.0 < float(after[0, last-1, x, 3]) < 0.6)

    def test_natural_light_rounds_all_four_corners_inside_the_padding(self):
        subject = torch.zeros(1, 256, 256, 4)
        subject[:, 96:160, 96:160] = 1.0
        source = torch.zeros_like(subject[..., :3])
        source[..., 2] = 0.8
        _, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            target_size=256, thumbnail_size=64, output_padding=8, edge_feather_percent=5.6,
            preview_canvas_size=128, performance_mode="cpu",
        )
        for out, pad in ((icon, 8), (thumb, 2)):
            rgba = out[0, pad:-pad, pad:-pad]
            alpha = rgba[..., 3]
            torch.testing.assert_close(alpha, alpha.flip(0))
            torch.testing.assert_close(alpha, alpha.flip(1))
            n = len(alpha)
            i, j = round(0.03*n), round(0.06*n)
            self.assertTrue(bool((rgba[i, i] == 0).all()))
            self.assertTrue(0 < float(alpha[j, j]) < 0.8)
            self.assertAlmostEqual(float(alpha[n//4, n//4]), 0.8, places=5)
            # At a straight edge the old 90% feather still applies exactly once.
            t = i / (0.9 * 0.056 * n)
            self.assertAlmostEqual(float(alpha[i, n//2]), 0.8*t*t*(3-2*t), places=5)
            self.assertTrue(bool((out[0, :pad] == 0).all()))

    def test_natural_lower_corners_join_hem_without_a_second_horizontal_fade(self):
        subject = torch.ones(2, 256, 256, 4)
        subject[1, :, :64] = 0.0
        subject[1, :, -64:] = 0.0
        _, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], subject[..., :3], fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            target_size=256, thumbnail_size=168, output_padding=0, edge_feather_percent=5.6,
            preview_canvas_size=128, performance_mode="cpu",
        )
        for out in (icon, thumb):
            n = out.shape[1]
            hem = out[0, :, :, 3].flip(0)
            torch.testing.assert_close(hem, hem.flip(1), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out[0, :, n//2], out[1, :, n//2])
            self.assertEqual(float(hem[round(0.11*n), round(0.03*n)]), 0.0)
            corner = hem[:n//4, :n//4]
            for axis in (0, 1):
                self.assertGreaterEqual(float(corner.diff(dim=axis).min()), -0.5/255.0)

    def test_natural_edge_fade_stops_at_a_gap_before_an_intact_subject(self):
        subject = torch.zeros(3, 256, 256, 4)
        subject[:, 30:200, 45:210] = 1.0
        subject[0, 90:160, 230:251] = 1.0
        subject[1, 90:160, 5:26] = 1.0
        subject[2, 5:26, 90:160] = 1.0
        source = subject[..., :3].clone()
        source[0, 90:160, -3:, 2] = 0.8
        # A gap in the light alone should not leave a bright horizontal streak.
        source[0, 170:200, -12:, 2] = 0.8
        source[0, 185, -5:-3, 2] = 0.0
        source[1, 90:160, :3, 2] = 0.8
        source[2, :3, 90:160, 2] = 0.8
        _, icon, _ = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            target_size=256, thumbnail_size=64, output_padding=0, crop_padding=256,
            edge_feather_percent=5.6, preview_canvas_size=128, performance_mode="cpu",
        )
        for line in (icon[0, 120].flip(0), icon[1, 120], icon[2, :, 120]):
            self.assertEqual(float(line[0, 3]), 0.0)
            self.assertTrue(0.0 < float(line[2, 3]) < 0.8)
            self.assertEqual(float(line[5, 3]), 1.0)
        torch.testing.assert_close(icon[0, 185, -6], icon[0, 186, -6])

    def test_natural_top_and_side_cuts_without_a_bottom_cut(self):
        subject = torch.zeros(1, 128, 128, 4)
        subject[:, :40, 48:80] = 1.0
        subject[:, 48:80, :36] = 1.0
        # A sleeve in the right fade band, separate from the cut light.
        subject[:, 100:127, 114:126] = 1.0
        source = subject[..., :3].clone()
        source[:, 32:64, 80:, 2] = 0.8
        preview, icon, thumb = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, enable_edge_fade=True, edge_fade_shape="bottom_natural",
            edge_feather_percent=10.0, target_size=128, thumbnail_size=32, output_padding=0,
            preview_background=torch.zeros(1, 128, 128, 3), preview_scale=1.0, performance_mode="cpu",
        )
        for rgba in (icon[0], thumb[0]):
            n = rgba.shape[0]
            for ramp in (rgba[:, n//2], rgba[n//2], rgba[3*n//8].flip(0)):
                self.assertTrue(bool((ramp[0] == 0).all()))
                self.assertGreater(float(ramp[1, 3]), 0.0)
                self.assertLess(float(ramp[1, 3]), float(ramp[2, 3]))
            self.assertAlmostEqual(float(rgba[3*n//8, -2, 2]), 1.0, places=5)
            self.assertAlmostEqual(float(rgba[3*n//8, 3*n//4, 3]), 0.8, places=5)
        torch.testing.assert_close(icon[0, 112, 125], subject[0, 112, 125])
        torch.testing.assert_close(preview, icon[..., :3] * icon[..., 3:])

    def test_natural_right_light_uses_actual_rect_and_leaves_free_subject_alone(self):
        subject = torch.zeros(2, 64, 96, 4)
        subject[:, 16:48, 16:56] = 1.0
        source = subject[..., :3].clone()
        source[0, 24:40, 56:, 2] = 0.8
        source[1, 24, -1, 2] = 1.0
        run = self.node_class().restore_and_export
        opts = dict(
            fx_mode="ae_full", fx_strength=1.0, unmult_black_point=0.0,
            edge_fade_shape="bottom_natural", edge_feather_percent=10.0,
            output_padding=4, target_size=128, thumbnail_size=32, preview_canvas_size=128,
            performance_mode="cpu",
        )
        plain = run(subject, subject[..., 3], source, enable_edge_fade=False, **opts)
        soft = run(subject, subject[..., 3], source, enable_edge_fade=True, **opts)
        for before, after in zip(plain, soft):
            self.assertTrue(torch.equal(before[1], after[1]))
        for before, after, pad in zip(plain[1:], soft[1:], (4, 1)):
            y = after.shape[1] // 2
            self.assertGreater(float(before[0, y, -pad-1, 3]), 0.7)
            self.assertEqual(float(after[0, y, -pad-1, 3]), 0.0)
            self.assertTrue(torch.equal(before[0, :, :y], after[0, :, :y]))

    def test_dual_layer_circle_only_fades_light_and_preserves_floating_details(self):
        subject = torch.zeros(1, 201, 201, 4)
        subject[:, 8:22, 8:22] = torch.tensor([1.0, 0.5, 0.1, 1.0])
        subject[:, 183:199, 174:192] = torch.tensor([0.7, 0.2, 0.1, 1.0])
        source = torch.zeros(1, 201, 201, 3)
        source[..., 2] = 0.6
        preview, icon, _ = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, edge_fade_shape="dual_layer", alpha_cutoff=0.0,
            target_size=201, thumbnail_size=67, output_padding=0, performance_mode="cpu",
            preview_scale=1.0, preview_background=torch.zeros_like(source),
        )
        torch.testing.assert_close(icon[0, 12, 12], subject[0, 12, 12])
        torch.testing.assert_close(icon[0, 198, 180], subject[0, 198, 180])
        self.assertTrue(bool((icon[0, 35, 8] == 0).all()))
        for distance, expected in ((0, 0.6), (86, 0.6), (93, 0.3), (100, 0.0)):
            for y, x in ((100, 100+distance), (100-distance, 100)):
                self.assertAlmostEqual(float(icon[0, y, x, 3]), expected, places=5)
        torch.testing.assert_close(preview, icon[..., :3] * icon[..., 3:])

    def test_dual_layer_keeps_floating_subject_position_without_glow(self):
        subject = torch.zeros(1, 96, 96, 4)
        subject[:, 13:29, 61:77] = torch.tensor([0.7, 0.4, 0.1, 1.0])
        for padding in (0, 12):
            with self.subTest(crop_padding=padding):
                _, icon, thumb = self.node_class().restore_and_export(
                    subject, subject[..., 3], subject[..., :3], fx_mode="ae_auto",
                    fx_strength=1.0, edge_fade_shape="dual_layer", crop_padding=padding,
                    output_padding=0, target_size=96, thumbnail_size=48,
                    preview_canvas_size=96, performance_mode="cpu",
                )
                torch.testing.assert_close(icon, subject)
                torch.testing.assert_close(thumb[..., 3], subject[..., 3].reshape(1, 48, 2, 48, 2).mean((2, 4)))

    def test_dual_layer_holds_out_unfaded_hem_and_weights_soft_edges_once(self):
        subject = torch.zeros(1, 100, 100, 4)
        subject[:, 40:, 37:63] = torch.tensor([1.0, 0.0, 0.0, 0.5])
        mask = subject[..., 3].clone()
        mask[:, 70:, 37:63] = 1.0
        source = torch.zeros(1, 100, 100, 3)
        source[:, 36:, 35:65, 2] = 1.0
        for mode in ("ae_full", "ae_auto", "legacy_auto"):
            with self.subTest(mode=mode):
                _, icon, thumb = self.node_class().restore_and_export(
                    subject, mask, source, fx_mode=mode, fx_strength=1.0, fx_reach=0.6,
                    unmult_black_point=0.0, edge_fade_shape="dual_layer",
                    edge_feather_percent=10.0, target_size=100, thumbnail_size=50,
                    preview_canvas_size=100, output_padding=0, performance_mode="cpu",
                )
                # The soft central edge gets 50% red plus 50% blue, exactly once.
                torch.testing.assert_close(icon[0, 50, 50], torch.tensor([0.5, 0., 0.5, 1.]))
                # Opaque BEN3 mask, half-transparent red fabric, half-faded hem.
                torch.testing.assert_close(
                    icon[0, 94, 50], torch.tensor([1., 0., 0., 0.25]), atol=0.002, rtol=0,
                )
                self.assertTrue(bool((icon[0, -1] == 0).all()))
                torch.testing.assert_close(thumb[..., 3], icon[..., 3].reshape(1,50,2,50,2).mean((2,4)))

    def test_dual_layer_maps_broadcast_masks_to_rectangular_light_and_preserves_padding(self):
        subject = torch.zeros(1, 24, 32, 4)
        subject[:, 8:18, :6] = torch.tensor([1., 0., 0., 1.])
        source = torch.ones(2, 48, 64, 4)
        source[0, ..., 3] = 0.25
        source[1, ..., 3] = 0.75
        _, icon, _ = self.node_class().restore_and_export(
            subject, subject[..., 3], source, fx_mode="ae_full", fx_strength=1.0,
            unmult_black_point=0.0, edge_fade_shape="dual_layer", alpha_cutoff=0.0,
            target_size=72, thumbnail_size=18, output_padding=4, performance_mode="cpu",
            preview_canvas_size=72,
        )
        torch.testing.assert_close(icon[:, 36, 36, 3], torch.tensor([0.25, 0.75]))
        self.assertTrue(bool((icon[:, :13] == 0).all()))
        self.assertTrue(bool((icon[:, :, :5] == 0).all()))
        torch.testing.assert_close(icon[0, 36, 8], torch.tensor([1., 0., 0., 1.]))
        self.assertTrue(bool(torch.isfinite(icon).all()))

    def test_bottom_arc_respects_existing_switch_guard_override_and_margin(self):
        subject = torch.ones(1, 64, 64, 4)
        run = self.node_class().restore_and_export
        inputs = (subject, subject[..., 3], subject[..., :3])
        options = dict(
            fx_mode="ae_full", fx_strength=1.0, output_padding=0, target_size=64,
            thumbnail_size=16, preview_canvas_size=64, performance_mode="cpu",
        )
        for enabled, mask in ((False, None), (True, torch.full((1, 64, 64), 0.6))):
            for shape in ("all_edges", "bottom_arc", "bottom_arc_safe", "bottom_natural", "dual_layer"):
                _, icon, _ = run(
                    *inputs, enable_edge_fade=enabled, edge_guard_mask=mask,
                    edge_fade_shape=shape, **options,
                )
                torch.testing.assert_close(icon[..., 3], mask if enabled else subject[..., 3])
        _, icon, _ = run(
            *inputs, enable_edge_fade=True, edge_fade_shape="bottom_arc",
            edge_guard_percent=5.0, edge_feather_percent=8.0, **options,
        )
        self.assertEqual(float(icon[0, -4:, :, 3].max()), 0.0)
        self.assertGreater(float(icon[0, -5, 32, 3]), 0.0)
        self.assertEqual(float(icon[0, 0, 0, 3]), 1.0)

    def test_custom_edge_guard_overrides_generated_guard(self):
        subject, mask, source = self.make_inputs()
        custom = torch.ones(1, 24, 32)
        custom[:, :, :8] = 0.0
        _, icon, _ = self.node_class().restore_and_export(
            subject,
            mask,
            source,
            fx_strength=0.0,
            unmult_black_point=0.105,
            enable_edge_fade=False,
            edge_guard_percent=0.0,
            edge_feather_percent=1.0,
            edge_guard_mask=custom,
            output_padding=0,
            target_size=64,
            thumbnail_size=16,
            preview_canvas_size=64,
            performance_mode="cpu",
        )
        self.assertEqual(tuple(icon.shape), (1, 64, 64, 4))
        self.assertEqual(float(icon[..., 3].min()), 0.0)

    def test_output_padding_uses_target_pixels_and_scales_for_thumbnail(self):
        _, icon, thumbnail = self.run_node(output_padding=4)
        for image, expected_padding in ((icon, 4), (thumbnail, 1)):
            alpha = image[0, ..., 3]
            nonzero = torch.nonzero(alpha > (0.5 / 255.0), as_tuple=False)
            y_min, x_min = nonzero.min(dim=0).values.tolist()
            y_max, x_max = nonzero.max(dim=0).values.tolist()
            size = int(alpha.shape[0])
            self.assertTrue(
                (
                    y_min == expected_padding
                    and y_max == size - 1 - expected_padding
                )
                or (
                    x_min == expected_padding
                    and x_max == size - 1 - expected_padding
                )
            )

    def test_empty_subject_mask_fails_clearly(self):
        subject, mask, source = self.make_inputs()
        with self.assertRaisesRegex(ValueError, "subject_mask.*empty"):
            self.node_class().restore_and_export(
                subject,
                torch.zeros_like(mask),
                source,
                target_size=64,
                thumbnail_size=16,
                performance_mode="cpu",
            )


if __name__ == "__main__":
    unittest.main()
