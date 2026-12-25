"""ComfyUI-native loading for the two bundled video workflows."""
from pathlib import Path

import torch

from .matting_models import MODELS, ensure_model


class GiftMergeShotMasks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK",)}}

    CATEGORY = "Gift/Video Matting"
    INPUT_IS_LIST = True
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "merge"

    def merge(self, mask):
        if not mask or any(x.ndim not in (2, 3) for x in mask):
            raise ValueError("Expected one mask or a batch of masks per shot.")
        parts = [x.unsqueeze(0) if x.ndim == 2 else x for x in mask]
        if any(x.shape[-2:] != parts[0].shape[-2:] for x in parts):
            raise ValueError("Shot masks must all have the same spatial resolution.")
        return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0),)


class GiftRMBG3Models:
    """No filename widgets: missing weights must not fail prompt validation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"auto_download": ("BOOLEAN", {
            "default": True, "tooltip": "按需下载三份固定版本权重，约 13.6 GB。已有同名文件须通过 SHA-256 校验。"
        })}}

    CATEGORY = "Gift/Video Matting"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "vae")
    FUNCTION = "load"

    def load(self, auto_download=True):
        import comfy.model_management as mm
        import comfy.sd
        import folder_paths
        import nodes

        if not hasattr(comfy.sd.CLIPType, "FIBO2"):
            raise RuntimeError("RMBG 3.0 requires a ComfyUI core with Fibo2 support.")

        def resolve(key):
            asset = MODELS[key]
            existing = folder_paths.get_full_path(asset.directory, asset.filename)
            # Verify exactly the file that the core loader will use, including
            # shared model directories specified via extra_model_paths.yaml.
            if existing:
                from .matting_models import verify_model
                verify_model(key, Path(existing), mm.throw_exception_if_processing_interrupted)
            else:
                ensure_model(key, folder_paths.models_dir, auto_download=auto_download,
                             cancelled=mm.throw_exception_if_processing_interrupted)
            return asset.filename

        unet, encoder, vae = (resolve(key) for key in ("rmbg3", "qwen3vl", "flux2"))
        return (nodes.UNETLoader().load_unet(unet, "default")[0],
                nodes.CLIPLoader().load_clip(encoder, "fibo2", "default")[0],
                nodes.VAELoader().load_vae(vae)[0])


NODE_CLASS_MAPPINGS = {
    "GiftMergeShotMasks": GiftMergeShotMasks,
    "GiftRMBG3Models": GiftRMBG3Models,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GiftMergeShotMasks": "礼物视频｜合并分镜遮罩",
    "GiftRMBG3Models": "RMBG 3.0｜按需加载模型组",
}
