"""Compatibility entry point for existing GiftMid3DFast graphs."""

from comfy_api.latest import io

from .fast_bottom_fit_overlay import FastBottomFitOverlay


class GiftMid3DFast(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftMid3DFast",
            display_name="中价 3D｜分批合成与前景保护",
            category="Gift/Video Matting",
            description="Use the same footage for the fading scene and the protected foreground. Requires GiftHelperSuite.",
            inputs=[
                io.Image.Input("background_image"),
                io.Image.Input("layer_image"),
                io.Mask.Input("foreground_mask"),
                io.Float.Input("opacity", default=1., min=0., max=1., step=0.01),
                io.Boolean.Input("clip_if_too_tall", default=True),
                io.Boolean.Input("enable_packed_output", default=True),
                io.Int.Input("fade_frames", default=5, min=0, max=100000),
                io.Combo.Input("packed_size_mode", options=["Original Size", "Fixed Canvas (1440x1280)", "Fit Content (Dynamic Height)"]),
                io.Combo.Input("preset", options=["Custom", "Low Coins", "Standard", "Hybrid Naked-Eye 3D", "Naked-Eye 3D"]),
                io.Combo.Input("fade_mode", options=["Top Fade", "Rounded Rect", "None"]),
                io.Float.Input("top_fade_ratio", default=0.045, min=0., max=0.5, step=0.005),
                io.Float.Input("background_fade_ratio", default=0.5, min=0., max=1., step=0.01),
                io.Float.Input("rounded_rect_fade_ratio", default=0.255, min=0., max=0.5, step=0.005),
                io.Float.Input("rounded_corner_radius", default=0.9, min=0., max=1., step=0.01),
                io.Float.Input("center_scale", default=1., min=0., max=1., step=0.01),
                io.Int.Input("chunk_size", default=2, min=1, max=16),
            ],
            outputs=[io.Image.Output(display_name="image"), io.Mask.Output(display_name="mask"),
                     io.Image.Output(display_name="packed_image")],
        )

    @classmethod
    def execute(cls, background_image, layer_image, foreground_mask, chunk_size, **settings):
        count = len(layer_image)
        if not count or len(foreground_mask) != count or len(background_image) not in (1, count):
            raise ValueError("Expected a background still or video and one foreground mask per frame.")
        return io.NodeOutput(*FastBottomFitOverlay().composite(
            background_image=background_image,
            layer_image=layer_image,
            foreground_image=layer_image,
            foreground_mask=foreground_mask,
            chunk_size=chunk_size,
            **settings,
        ))
