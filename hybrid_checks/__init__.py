"""Select suspicious BEN3 checkpoints before loading the RMBG 3.0 branch."""
import json

import cv2
import numpy as np
import torch

from ..gift_video_matting import GiftRMBG3CheckFrames
import comfy.model_management as mm
from comfy_api.latest import io

from .policy import evaluate, rank


def thumbnail(tensor):
    return cv2.resize(tensor.detach().float().cpu().numpy(), (192, 256), interpolation=cv2.INTER_AREA)


class GiftCheckRisk(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftCheckRisk", display_name="BEN3｜检查帧风险筛选",
            category="Gift/Video Matting",
            description="按镜头筛选上半幅遗漏、遮罩不确定和异常跳变。threshold 越低越敏感，budget 是每镜头送审比例上限（向上取整）。",
            inputs=[
                io.Image.Input("images"),
                io.Mask.Input("ben_masks"),
                io.String.Input("check_indices", force_input=True),
                io.Float.Input("threshold", default=.50, min=.05, max=1., step=.05),
                io.Float.Input("budget", default=.25, min=0., max=1., step=.05),
            ],
            outputs=[io.Custom("GIFT_CHECK_PLAN").Output(display_name="plan")],
        )

    @classmethod
    def execute(cls, images, ben_masks, check_indices, threshold, budget):
        indices = json.loads(check_indices)
        if (not isinstance(indices, list) or not indices or len(indices) != len(images)
                or images.shape[:3] != ben_masks.shape or images.shape[-1] < 3
                or any(type(i) is not int or i < 0 for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError("Provide matching ordered check frames, BEN3 masks and shot-local indices.")
        rgb, masks = [], []
        for img, mask in zip(images, ben_masks):
            mm.throw_exception_if_processing_interrupted()
            rgb.append(thumbnail(img[..., :3]))
            masks.append(thumbnail(mask))
        rows, selected = rank(rgb, np.stack(masks), threshold, budget)
        return io.NodeOutput(dict(indices=indices, scores=rows, selected=selected))


class GiftHybridChecks(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftHybridChecks", display_name="RMBG 3.0｜按需纠偏",
            category="Gift/Video Matting",
            description="仅对选中的检查帧运行 RMBG 3.0，拦截空白、满屏和主体丢失。未触发时直接返回原始 BEN3 遮罩。",
            inputs=[
                io.Image.Input("images"),
                io.Mask.Input("ben_masks"),
                io.Custom("GIFT_CHECK_PLAN").Input("plan"),
                io.Model.Input("model", lazy=True),
                io.Clip.Input("clip", lazy=True),
                io.Vae.Input("vae", lazy=True),
                io.String.Input("prompt", multiline=True, default="Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency."),
            ],
            outputs=[io.Mask.Output(display_name="check_masks"), io.String.Output(display_name="report")],
        )

    @classmethod
    def check_lazy_status(cls, plan, **kwargs):
        if not plan["selected"]:
            return []
        return [k for k in ("model", "clip", "vae") if kwargs.get(k) is None]

    @classmethod
    def execute(cls, images, ben_masks, plan, prompt, model=None, clip=None, vae=None):
        ids, chosen = plan["indices"], plan["selected"]
        if len(ids) != len(images) or images.shape[:3] != ben_masks.shape:
            raise ValueError("Check plan and mask batch do not match.")
        merged = ben_masks
        details = []
        accepted = []
        if chosen:
            revised, = GiftRMBG3CheckFrames().matte(
                images[chosen], model, clip, vae, prompt, seed=42, steps=4, cfg=1.,
                sampler_name="euler", scheduler="simple", denoise=1.,
            )
            if revised.shape != (len(chosen), *ben_masks.shape[1:]):
                raise ValueError("RMBG 3.0 returned an unexpected mask shape.")
            merged = ben_masks.clone()
            for j, i in enumerate(chosen):
                candidate = revised[j]
                decision = evaluate(thumbnail(ben_masks[i]), thumbnail(candidate))
                row = plan["scores"][i]
                if decision == "采用":
                    merged[i].copy_(candidate)
                    accepted.append(ids[i])
                details.append(f"F{ids[i]}  {row['score']:.2f}  {'、'.join(row['reasons'])}  ·  {decision}")
        report = [f"镜头内从 0 计帧，检查 {len(ids)} 帧，送审 {len(chosen)} 帧，采用 {len(accepted)} 帧"]
        return io.NodeOutput(merged, "\n".join(report + details))


NODE_CLASS_MAPPINGS = {"GiftCheckRisk": GiftCheckRisk, "GiftHybridChecks": GiftHybridChecks}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GiftCheckRisk": "BEN3｜检查帧风险筛选",
    "GiftHybridChecks": "RMBG 3.0｜按需纠偏",
}
