__version__ = "0.10.0"
WEB_DIRECTORY = "./web"

from .fast_bottom_fit_overlay import (
    NODE_CLASS_MAPPINGS as OVERLAY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as OVERLAY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .fast_gift_postfx import (
    NODE_CLASS_MAPPINGS as POSTFX_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as POSTFX_NODE_DISPLAY_NAME_MAPPINGS,
)
from .time_remap_speed_presets import (
    NODE_CLASS_MAPPINGS as TIMEREMAP_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as TIMEREMAP_NODE_DISPLAY_NAME_MAPPINGS,
)
from .ae_rgba_tools import (
    NODE_CLASS_MAPPINGS as AE_RGBA_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as AE_RGBA_NODE_DISPLAY_NAME_MAPPINGS,
)
from .gift_mask_blend import (
    NODE_CLASS_MAPPINGS as MASK_BLEND_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as MASK_BLEND_NODE_DISPLAY_NAME_MAPPINGS,
)
from .gift_chroma_master import (
    NODE_CLASS_MAPPINGS as CHROMA_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as CHROMA_NODE_DISPLAY_NAME_MAPPINGS,
)
from .gift_icon_auto_restore import (
    NODE_CLASS_MAPPINGS as ICON_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as ICON_NODE_DISPLAY_NAME_MAPPINGS,
)
from .example_assets import install_example_assets
from .gift_video_matting import (
    NODE_CLASS_MAPPINGS as VIDEO_MATTING_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as VIDEO_MATTING_NODE_DISPLAY_NAME_MAPPINGS,
)


def _merge_mappings(label, *groups):
    merged = {}
    for group in groups:
        duplicates = set(merged).intersection(group)
        if duplicates:
            names = ", ".join(sorted(duplicates))
            raise RuntimeError(f"duplicate {label} registration(s): {names}")
        merged.update(group)
    return merged


NODE_CLASS_MAPPINGS = _merge_mappings(
    "node",
    VIDEO_MATTING_NODE_CLASS_MAPPINGS,
    OVERLAY_NODE_CLASS_MAPPINGS,
    POSTFX_NODE_CLASS_MAPPINGS,
    TIMEREMAP_NODE_CLASS_MAPPINGS,
    AE_RGBA_NODE_CLASS_MAPPINGS,
    MASK_BLEND_NODE_CLASS_MAPPINGS,
    CHROMA_NODE_CLASS_MAPPINGS,
    ICON_NODE_CLASS_MAPPINGS,
)

NODE_DISPLAY_NAME_MAPPINGS = _merge_mappings(
    "display-name",
    VIDEO_MATTING_NODE_DISPLAY_NAME_MAPPINGS,
    OVERLAY_NODE_DISPLAY_NAME_MAPPINGS,
    POSTFX_NODE_DISPLAY_NAME_MAPPINGS,
    TIMEREMAP_NODE_DISPLAY_NAME_MAPPINGS,
    AE_RGBA_NODE_DISPLAY_NAME_MAPPINGS,
    MASK_BLEND_NODE_DISPLAY_NAME_MAPPINGS,
    CHROMA_NODE_DISPLAY_NAME_MAPPINGS,
    ICON_NODE_DISPLAY_NAME_MAPPINGS,
)

# Keep the v0.7 nodes available on legacy ComfyUI and installations without OpenCV.
def _register_video_nodes():
    import logging
    try:
        from comfy_api.latest import io, ui
    except ImportError:
        logging.warning("GiftHelperSuite: update ComfyUI to enable V3 video nodes.")
        return
    from . import batch_video_nodes, ben3_batch, black_composite, model_loaders
    from .ben3_loader import GiftLoadBEN3
    from .mid3d_compat import GiftMid3DFast

    groups = [batch_video_nodes, ben3_batch, black_composite, model_loaders]
    extra_nodes = {"GiftMid3DFast": GiftMid3DFast, "GiftLoadBEN3": GiftLoadBEN3}
    extra_names = {"GiftMid3DFast": "中价 3D｜分批合成与前景保护"}
    extra_names["GiftLoadBEN3"] = "Gift Load BEN3 | 加载 BEN3"
    try:
        import cv2
    except (ImportError, OSError):
        logging.warning("GiftHelperSuite: install opencv-python for video decoding and temporal matting.")
    else:
        from . import adaptive_matting_v2, hybrid_checks
        from .adaptive_matting_v2.sweep import GiftSweepTransition
        groups.extend([adaptive_matting_v2, hybrid_checks])
        extra_nodes["GiftSweepTransition"] = GiftSweepTransition
        extra_names["GiftSweepTransition"] = "礼物视频｜切镜遮挡修复"

    NODE_CLASS_MAPPINGS.update(_merge_mappings(
        "node", NODE_CLASS_MAPPINGS, extra_nodes, *(group.NODE_CLASS_MAPPINGS for group in groups)
    ))
    NODE_DISPLAY_NAME_MAPPINGS.update(_merge_mappings(
        "display-name", NODE_DISPLAY_NAME_MAPPINGS, extra_names,
        *(group.NODE_DISPLAY_NAME_MAPPINGS for group in groups)
    ))


_register_video_nodes()

if set(NODE_CLASS_MAPPINGS) != set(NODE_DISPLAY_NAME_MAPPINGS):
    missing_names = set(NODE_CLASS_MAPPINGS).difference(NODE_DISPLAY_NAME_MAPPINGS)
    unknown_names = set(NODE_DISPLAY_NAME_MAPPINGS).difference(NODE_CLASS_MAPPINGS)
    raise RuntimeError(
        "node/display mapping mismatch: "
        f"missing={sorted(missing_names)}, unknown={sorted(unknown_names)}"
    )

try:
    _EXAMPLE_ASSET_STATUS = install_example_assets()
except Exception:
    # Example media is optional and must never prevent node registration.
    import logging as _logging

    _logging.getLogger(__name__).exception("GiftHelperSuite example asset installation failed")
    _EXAMPLE_ASSET_STATUS = {}

__all__ = ["__version__", "WEB_DIRECTORY", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
