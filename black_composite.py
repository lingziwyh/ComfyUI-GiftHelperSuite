"""Chunked execution of the black-background gift composite and review layout."""
import torch
import torch.nn.functional as F

import comfy.model_management as mm
from .ae_rgba_tools import AEUnmultRGBA, AEAlphaOverRGBA
from comfy.utils import ProgressBar
from comfy_api.latest import io


class GiftBlackComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftBlackComposite",
            display_name="黑底礼物合成｜Max RGB + Alpha Over",
            category="Gift/Video Matting",
            description="Original footage supplies light. The graded RGB is placed over it with the subject mask. Requires GiftHelperSuite.",
            inputs=[
                io.Image.Input("original"),
                io.Image.Input("graded"),
                io.Mask.Input("mask"),
                io.Int.Input("chunk_size", default=4, min=1, max=16),
                io.Float.Input("black_point", default=0., min=0., max=1., step=0.001),
                io.Float.Input("white_point", default=1., min=0.001, max=1., step=0.001),
                io.Float.Input("alpha_gamma", default=1., min=0.05, max=5., step=0.01),
                io.Float.Input("alpha_gain", default=1., min=0., max=4., step=0.01),
                io.Boolean.Input("despill_black", default=False),
                io.Float.Input("foreground_opacity", default=1., min=0., max=1., step=0.01),
                io.Float.Input("background_opacity", default=1., min=0., max=1., step=0.01),
            ],
            outputs=[io.Image.Output(display_name="rgb"), io.Mask.Output(display_name="alpha")],
        )

    @classmethod
    def execute(cls, original, graded, mask, chunk_size, black_point, white_point,
                alpha_gamma, alpha_gain, despill_black, foreground_opacity, background_opacity):
        if original.shape[:3] != graded.shape[:3] or mask.shape != original.shape[:3]:
            raise ValueError("Source, graded frames and subject mask must have matching dimensions and counts.")
        unmult, over = AEUnmultRGBA(), AEAlphaOverRGBA()
        device = mm.get_torch_device()
        rgb = torch.empty((*mask.shape, 3), device="cpu", dtype=torch.float32)
        alpha = torch.empty_like(mask, device="cpu", dtype=torch.float32)
        progress = ProgressBar(len(original))
        for pos in range(0, len(original), chunk_size):
            mm.throw_exception_if_processing_interrupted()
            s = slice(pos, pos + chunk_size)
            lights, = unmult.unmult(
                original[s].to(device), mode="max_rgb", black_point=black_point,
                white_point=white_point, alpha_gamma=alpha_gamma, alpha_gain=alpha_gain,
                despill_black=despill_black, preserve_input_alpha=True,
            )
            # Preserve both ComfyUI mask inversions, including FP32 rounding.
            a = 1.0 - (1.0 - mask[s].to(device))
            subject = torch.cat((graded[s, ..., :3].to(device), a.unsqueeze(-1)), dim=-1)
            result, = over.alpha_over(
                lights, subject, blend_mode="normal", foreground_opacity=foreground_opacity,
                background_opacity=background_opacity, resize_foreground_to_background="none",
                foreground_rgb_mode="straight_rgb_standard", output_rgb_mode="straight_alpha_standard",
            )
            rgb[s].copy_(result[..., :3].contiguous())
            alpha[s].copy_(1.0 - (1.0 - result[..., 3]))
            progress.update(len(result))
            del lights, subject, result, a
        return io.NodeOutput(rgb, alpha)


class GiftReviewLayout(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftReviewLayout",
            display_name="礼物对比｜直播间 · 原片 · 打包",
            category="Gift/Video Matting",
            description="Bicubic review layout with the same edge padding as VHS H.264.",
            inputs=[
                io.Image.Input("preview"),
                io.Image.Input("original"),
                io.Image.Input("packed"),
                io.Int.Input("chunk_size", default=4, min=1, max=16),
            ],
            outputs=[io.Image.Output(display_name="comparison")],
        )

    @classmethod
    def execute(cls, preview, original, packed, chunk_size):
        count, height, width, channels = preview.shape
        if any(t.shape[0] != count or t.shape[3] != 3 for t in (preview, original, packed)):
            raise ValueError("Review layout needs three RGB sequences of equal length.")
        device = mm.get_torch_device()
        panel_h, panel_w = packed.shape[1:3]
        top_h = int(panel_w / (original.shape[2] / original.shape[1]))
        right_w = int(height * (panel_w / (top_h + panel_h)))
        total_w = width + right_w
        output = torch.empty((count, height + height % 2, total_w + total_w % 2, channels),
                             device="cpu", dtype=preview.dtype)
        progress = ProgressBar(count)
        for pos in range(0, count, chunk_size):
            mm.throw_exception_if_processing_interrupted()
            s = slice(pos, pos + chunk_size)
            top = original[s].to(device).movedim(-1, 1)
            if top.shape[2:] != (top_h, panel_w):
                top = F.interpolate(top, size=(top_h, panel_w), mode="bicubic", antialias=True)
            panel = torch.cat((top, packed[s].to(device).movedim(-1, 1)), dim=2)
            right = F.interpolate(panel, size=(height, right_w), mode="bicubic", antialias=True)
            block = output[s]
            block[:, :height, :width].copy_(preview[s])
            block[:, :height, width:total_w].copy_(right.movedim(1, -1).contiguous().cpu())
            # Replicate only the missing edge. VHS otherwise pads each frame separately.
            if total_w % 2:
                block[:, :height, -1].copy_(block[:, :height, -2])
            if height % 2:
                block[:, -1].copy_(block[:, -2])
            progress.update(len(block))
            del panel, top, right
        return io.NodeOutput(output)


NODE_CLASS_MAPPINGS = {
    "GiftBlackComposite": GiftBlackComposite,
    "GiftReviewLayout": GiftReviewLayout,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GiftBlackComposite": "黑底礼物合成｜Max RGB + Alpha Over",
    "GiftReviewLayout": "礼物对比｜直播间 · 原片 · 打包",
}
