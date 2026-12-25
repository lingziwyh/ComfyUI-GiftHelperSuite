"""ComfyUI loader for the bundled BEN3 inference core."""
from pathlib import Path
from types import SimpleNamespace


class GiftLoadBEN3:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": (["ben3.pth"],), "device": (["cuda", "cpu"],)}}

    RETURN_TYPES = ("BEN_MODEL",)
    RETURN_NAMES = ("ben_model",)
    FUNCTION = "load_ben_model"
    CATEGORY = "GiftHelperSuite/Video Matting"
    DESCRIPTION = "Load models/BEN/ben3.pth for GiftBEN3Batch. Downloads missing weights on first use."

    def load_ben_model(self, model, device):
        if model != "ben3.pth" or device not in ("cuda", "cpu"):
            raise ValueError("Select ben3.pth and a supported device (cuda or cpu).")

        import torch
        import comfy.model_management as mm
        import folder_paths

        from .matting_models import ensure_model

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select cpu in Gift Load BEN3.")

        try:
            from .vendor.ben3.model import BEN3
        except ImportError as exc:
            raise RuntimeError(
                "BEN3 requires OpenCV and Transformers with DINOv3ViTModel "
                f"(tested on transformers 4.57.3). Check the ComfyUI Python environment. {exc}"
            ) from exc

        checkpoint = ensure_model(
            "ben3", Path(folder_paths.models_dir),
            cancelled=mm.throw_exception_if_processing_interrupted,
        )
        mm.throw_exception_if_processing_interrupted()
        engine = BEN3(checkpoint, device=device)
        return ({
            "model": SimpleNamespace(engine=engine), "device": device,
            "name": model, "family": "ben3",
        },)


NODE_CLASS_MAPPINGS = {"GiftLoadBEN3": GiftLoadBEN3}
NODE_DISPLAY_NAME_MAPPINGS = {"GiftLoadBEN3": "Gift Load BEN3 | 加载 BEN3"}
