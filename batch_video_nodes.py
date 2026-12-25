"""ComfyUI V3 adapters for the local, silent batch video pipeline."""
import hashlib
from pathlib import Path

import folder_paths
from comfy.cli_args import args
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar, common_upscale
from comfy_api.latest import io, ui

from .batch_video import read_rgb, write_input_preview, write_videos


def input_path(file):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / file).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Select a local video in ComfyUI/input.")
    return path


def progress():
    bar = ProgressBar(1)

    def tick(done, total):
        throw_exception_if_processing_interrupted()
        bar.update_absolute(done, total)
    return tick


class GiftBatchVideoLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = [p.name for p in Path(folder_paths.get_input_directory()).iterdir() if p.is_file()]
        videos = sorted(folder_paths.filter_files_content_types(files, ["video"]))
        return io.Schema(
            node_id="GiftBatchVideoLoad",
            display_name="礼物视频｜批量读取",
            category="Gift/Video IO",
            has_intermediate_output=True,
            description="Decode local frames in order without changing the frame rate. A frame limit of zero reads all frames.",
            inputs=[
                io.Combo.Input("file", options=videos, upload=io.UploadType.video),
                io.Int.Input("batch_size", default=8, min=1, max=64),
                io.Int.Input("frame_load_cap", default=0, min=0, max=1000000),
                io.Int.Input("skip_first_frames", default=0, min=0, max=1000000),
                io.Int.Input("select_every_nth", default=1, min=1, max=1000),
                io.Boolean.Input("align_to_8", default=True, tooltip="Match AnimateDiff's nearest multiple of 8 using Lanczos."),
            ],
            outputs=[io.Image.Output(display_name="frames"), io.Int.Output(display_name="frame_count"),
                     io.Float.Output(display_name="source_fps")],
        )

    @classmethod
    def fingerprint_inputs(cls, file, **kwargs):
        stat = input_path(file).stat()
        return stat.st_mtime_ns, stat.st_size

    @classmethod
    def execute(cls, file, batch_size, frame_load_cap, skip_first_frames, select_every_nth, align_to_8):
        root = Path(folder_paths.get_input_directory()).resolve()
        path = input_path(file)
        images, fps, codec = read_rgb(path, batch_size, skip_first_frames, frame_load_cap, select_every_nth, progress())
        name = path.relative_to(root)
        preview = ui.SavedResult(name.name, str(name.parent) if len(name.parts) > 1 else "", io.FolderType.input)
        if codec in (b"hevc", b"hvc1", b"hev1", b"h265"):
            key = (file, cls.fingerprint_inputs(file), frame_load_cap, skip_first_frames, select_every_nth)
            digest = hashlib.sha256(repr(key).encode()).hexdigest()[:24]
            proxy = Path(folder_paths.get_temp_directory()) / "GiftInput" / f"{digest}.mp4"
            write_input_preview(images, proxy, fps or 30., progress())
            preview = ui.SavedResult(proxy.name, "GiftInput", io.FolderType.temp)
        h, w = images.shape[1:3]
        if align_to_8 and (h % 8 or w % 8):
            target = [max(8, (v + 4) // 8 * 8) for v in (w, h)]
            images = common_upscale(images.movedim(-1, 1), *target, "lanczos", "center").movedim(1, -1)
        return io.NodeOutput(images, len(images), fps, ui=ui.PreviewVideo([preview]))


class GiftBatchVideoSave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftBatchVideoSave",
            display_name="礼物视频｜并行输出 H.264",
            category="Gift/Video IO",
            description="Write one to three equal-length RGB sequences as separate silent, BT.709 MP4 files.",
            inputs=[
                io.Image.Input("images"),
                io.Image.Input("packed", optional=True),
                io.Image.Input("comparison", optional=True),
                io.String.Input("filename_prefix", default="Gift/Video"),
                io.Float.Input("frame_rate", default=30., min=0.01, max=240., step=0.01),
                io.Int.Input("crf", default=19, min=0, max=51),
                io.Int.Input("batch_size", default=4, min=1, max=32),
                io.Boolean.Input("save_output", default=False, tooltip="Off writes to temp, on writes to output."),
                io.Boolean.Input("save_metadata", default=True),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[io.Custom("GIFT_VIDEO_FILES").Output(display_name="files")],
        )

    @classmethod
    def execute(cls, images, filename_prefix, frame_rate, crf, batch_size, save_output,
                save_metadata, packed=None, comparison=None):
        root = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        kind = io.FolderType.output if save_output else io.FolderType.temp
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, root, images.shape[2], images.shape[1])
        metadata = {}
        if save_metadata and not args.disable_metadata:
            if cls.hidden.prompt:
                metadata["prompt"] = cls.hidden.prompt
            metadata.update(cls.hidden.extra_pnginfo or {})
        streams, files = [], {}
        for label, frames in (("Preview", images), ("Packed", packed), ("Comparison", comparison)):
            if frames is not None:
                filename = f"{name}_{counter:05}_{label}.mp4"
                streams.append((frames, Path(folder) / filename))
                files[label] = ui.SavedResult(filename, subfolder, kind)
        write_videos(streams, frame_rate, crf, batch_size, metadata, progress())
        return io.NodeOutput(files, ui=ui.PreviewVideo([files["Preview"]]))


class GiftBatchVideoView(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GiftBatchVideoView",
            display_name="礼物视频｜查看输出",
            category="Gift/Video IO",
            is_output_node=True,
            inputs=[io.Custom("GIFT_VIDEO_FILES").Input("files"),
                    io.Combo.Input("view", options=["Packed", "Comparison", "Preview"])],
            outputs=[],
        )

    @classmethod
    def execute(cls, files, view):
        if view not in files:
            raise ValueError(f"Connect the {view} images to GiftBatchVideoSave.")
        return io.NodeOutput(ui=ui.PreviewVideo([files[view]]))


NODE_CLASS_MAPPINGS = {
    "GiftBatchVideoLoad": GiftBatchVideoLoad,
    "GiftBatchVideoSave": GiftBatchVideoSave,
    "GiftBatchVideoView": GiftBatchVideoView,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GiftBatchVideoLoad": "礼物视频｜批量读取",
    "GiftBatchVideoSave": "礼物视频｜并行输出 H.264",
    "GiftBatchVideoView": "礼物视频｜查看输出",
}
