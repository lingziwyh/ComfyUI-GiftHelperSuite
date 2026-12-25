"""Batch mask extraction for the LayerStyle Advance BEN3 loader."""
import logging
import time

import numpy as np
import torch
from PIL import Image, ImageFilter

import comfy.model_management as mm
from comfy.utils import ProgressBar
from comfy_api.latest import io


class GiftBEN3Batch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftBEN3Batch",
            display_name="BEN3 批量主体遮罩",
            category="Gift/Video Matting",
            description="Connect LayerStyle Advance Load Ben Model with ben3.pth. Processes every frame in order.",
            inputs=[
                io.Custom("BEN_MODEL").Input("ben_model"),
                io.Image.Input("image"),
                io.Int.Input("batch_size", default=4, min=1, max=32,
                             tooltip="Frames per inference call. Reduce if GPU memory is limited."),
                io.Boolean.Input("fp16", default=True, tooltip="Mixed precision on CUDA. CPU stays in FP32."),
            ],
            outputs=[io.Mask.Output(display_name="mask")],
        )

    @classmethod
    def execute(cls, ben_model, image, batch_size, fp16):
        if ben_model.get("family") != "ben3":
            raise ValueError("Select ben3.pth in LayerStyle Advance Load Ben Model.")
        if image.ndim != 4 or image.shape[-1] < 3 or not len(image):
            raise ValueError("Expected a non-empty RGB or RGBA image batch.")
        engine = getattr(ben_model.get("model"), "engine", None)
        if not callable(getattr(engine, "_predict_video_batch", None)):
            raise RuntimeError("Update ComfyUI_LayerStyle_Advance to a version with the BEN3 batch engine.")
        count, height, width = image.shape[:3]
        amp = fp16 and engine.device.type == "cuda"
        masks = np.empty((count, height, width), dtype=np.float32)
        # Match BenUltra's one-pixel edge treatment without constructing RGBA frames.
        edge_filter = ImageFilter.GaussianBlur(radius=1)
        progress = ProgressBar(count)
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            for offset in range(0, count, batch_size):
                mm.throw_exception_if_processing_interrupted()
                chunk = image[offset:offset + batch_size, ..., :3].float().cpu().numpy()
                rgb = np.multiply(chunk, 255.0)
                frames = np.clip(rgb, 0, 255, out=rgb).astype(np.uint8)
                batch = engine._predict_video_batch(list(frames), (height, width))
                if len(batch) != len(frames):
                    raise ValueError("BEN3 returned an unexpected number of masks.")
                for index, mask in enumerate(batch, offset):
                    softened = Image.fromarray(mask).filter(edge_filter)
                    np.divide(np.asarray(softened), 255.0, out=masks[index], dtype=np.float32)
                progress.update(len(batch))
        logging.info("BEN3: %d frames, batch %d, %s, %.2f s", count, batch_size,
                     "FP16 AMP" if amp else "FP32", time.perf_counter() - start)
        return io.NodeOutput(torch.from_numpy(masks))


NODE_CLASS_MAPPINGS = {"GiftBEN3Batch": GiftBEN3Batch}
NODE_DISPLAY_NAME_MAPPINGS = {"GiftBEN3Batch": "BEN3 批量主体遮罩"}
