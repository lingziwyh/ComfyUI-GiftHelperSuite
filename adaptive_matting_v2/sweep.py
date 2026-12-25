"""Post-propagation repair at shot boundaries, without the Klein stack."""
import json
import logging

import torch
import comfy.model_management as mm
from comfy_api.latest import io

from .sweep_guard import repair_sweep


class GiftSweepTransition(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftSweepTransition", display_name="礼物视频｜切镜遮挡修复",
            category="Gift/Video Matting",
            description="只在切镜两侧有运动、颜色与纹理支持时修复上半幅快速掠过的前景，不改变原片。",
            inputs=[io.Image.Input("images"), io.Mask.Input("alpha"),
                    io.String.Input("shot_report", force_input=True)],
            outputs=[io.Mask.Output(display_name="alpha"),
                     io.String.Output(display_name="transition_report")],
        )

    @classmethod
    def execute(cls, images, alpha, shot_report):
        ranges = json.loads(shot_report)["ranges"]
        if (images.shape[:3] != alpha.shape or not ranges or ranges[0][0] != 0
                or ranges[-1][-1] != len(alpha)
                or any(a >= b or (i and a != ranges[i - 1][1]) for i, (a, b) in enumerate(ranges))):
            raise ValueError("镜头范围、遮罩尺寸或原片帧数不符")
        mm.throw_exception_if_processing_interrupted()
        if len(ranges) == 1:
            return io.NodeOutput(alpha, "单镜头")
        masks, report = repair_sweep(
            images.detach().cpu().numpy(), alpha.detach().cpu().numpy(), [a for a, _ in ranges[1:]]
        )
        if not report["active"]:
            return io.NodeOutput(alpha, "未发现需修复的近景遮挡")
        logging.info("[GiftSweepTransition] restored %s", report["repaired"])
        frames = ", ".join("F" + str(i) for i in report["repaired"])
        return io.NodeOutput(torch.from_numpy(masks), "局部保护  " + frames)
