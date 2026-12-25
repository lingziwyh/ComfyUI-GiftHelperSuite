"""OpenCV RGB batches and bounded H.264 writers for silent gift videos."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo


def read_rgb(path, batch_size, skip=0, limit=0, stride=1, tick=None):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {path}")
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little", signed=False).lower()
        reported_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported_count) if math.isfinite(reported_count) and reported_count > 0 else 0
        estimate = max(0, total - skip + stride - 1) // stride
        if limit:
            estimate = min(estimate, limit) if estimate else limit
        count = pending = 0
        block = output = None
        index = -1
        while (not limit or count + pending < limit) and cap.grab():
            index += 1
            if index < skip or (index - skip) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Failed to decode frame {index}")
            if block is None:
                # Do not trust the container's count for allocating unbounded buffers.
                capacity = min(max(estimate, batch_size), max(batch_size, (4 << 30) // (frame.size * 4)))
                output = np.empty((capacity, *frame.shape), dtype=np.float32)
                block = np.empty((batch_size, *frame.shape), dtype=np.uint8)
            if frame.shape != block.shape[1:]:
                raise ValueError(f"Video dimensions changed at frame {index}")
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=block[pending])
            pending += 1
            if pending == batch_size:
                if count + pending > len(output):
                    output.resize((max(count + pending, len(output) * 3 // 2), *frame.shape), refcheck=False)
                np.divide(block, 255.0, out=output[count:count + pending], dtype=np.float32)
                count += pending
                pending = 0
                if tick:
                    tick(count, max(count, estimate))
        if block is None:
            raise ValueError("No frames decoded. Check the video and skip setting.")
        if pending:
            if count + pending > len(output):
                output.resize((count + pending, *block.shape[1:]), refcheck=False)
            np.divide(block[:pending], 255.0, out=output[count:count + pending], dtype=np.float32)
            count += pending
            if tick:
                tick(count, count)
        if len(output) != count:
            output.resize((count, *block.shape[1:]), refcheck=False)
        return torch.from_numpy(output), rate / stride, codec
    finally:
        cap.release()


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError("Install FFmpeg with libx264 on PATH or install imageio-ffmpeg.") from exc
    return get_ffmpeg_exe()


def rgb_bytes(frames):
    # The two FP32 operations must round separately, as in the original RGB24 export.
    data = frames.detach().float().cpu().numpy()
    pixels = np.multiply(data, 255.0)
    np.add(pixels, 0.5, out=pixels)
    np.clip(pixels, 0, 255, out=pixels)
    rgb = pixels.astype(np.uint8, order="C")
    h, w = rgb.shape[1:3]
    if h % 2 or w % 2:
        rgb = np.pad(rgb, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    return rgb


def _metadata(path, metadata):
    png = PngInfo()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(";FFMETADATA1\n")
        for key, value in metadata.items():
            text = json.dumps(value)
            png.add_text(key, text)
            escaped = text.replace("\\", "\\\\").replace(";", "\\;").replace("#", "\\#").replace("=", "\\=")
            stream.write(f"{key}={escaped}\n")
    return png


def _encode(exe, image, file, fps, crf, batch_size, meta, png, tick, preview=False):
    h, w = image.shape[1:3]
    if preview:
        import cv2
        scale = min(1.0, 640 / max(h, w))
        h, w = max(2, round(h * scale)), max(2, round(w * scale))
    args = [exe, "-v", "error", "-n"]
    if meta:
        args.extend(["-f", "ffmetadata", "-i", str(meta)])
    args += [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-color_range", "pc",
        "-colorspace", "rgb", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-s", f"{w + w % 2}x{h + h % 2}", "-r", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-vf", "scale=out_color_matrix=bt709", "-color_range", "tv", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
    ]
    if meta:
        args += ["-metadata", "creation_time=now", "-movflags", "use_metadata_tags"]
    if preview:
        args += ["-preset", "ultrafast"]
    args.append(str(file))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        args, stdin=subprocess.PIPE, stderr=errors, creationflags=flags
    ) as proc:
        try:
            with proc.stdin:
                for pos in range(0, len(image), batch_size):
                    batch = image[pos:pos + batch_size]
                    if preview:
                        reduced = np.empty((len(batch), h, w, 3), np.float32)
                        for frame, target in zip(batch.numpy(), reduced):
                            cv2.resize(frame, (w, h), dst=target, interpolation=cv2.INTER_LINEAR)
                        batch = torch.from_numpy(reduced)
                    data = rgb_bytes(batch)
                    proc.stdin.write(memoryview(data).cast("B"))
                    if pos == 0 and png is not None:
                        Image.fromarray(data[0, :h, :w]).save(file.with_suffix(".png"), pnginfo=png, compress_level=1)
                    if tick:
                        tick(min(pos + batch_size, len(image)), len(image))
        except BrokenPipeError:
            proc.wait()
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace") or "FFmpeg closed the input pipe.") from None
        if proc.wait() != 0:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace") or "FFmpeg failed")


def write_input_preview(images, file, fps, tick):
    """HEVC is audio-only in some browsers. Keep the display copy separate from the graph."""
    if file.is_file():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent) as folder:
        tmp = Path(folder) / "preview.mp4"
        _encode(find_ffmpeg(), images, tmp, fps, 18, 8, None, None, tick, preview=True)
        os.replace(tmp, file)


def write_videos(streams, fps, crf, batch_size, metadata, tick=None):
    """Encode independent views concurrently. Publish only after all encoders succeed."""
    if not streams or len({file.name for _, file in streams}) != len(streams):
        raise ValueError("Select at least one stream and distinct output names.")
    exe = find_ffmpeg()
    for frames, file in streams:
        if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
            raise ValueError("Expected a non-empty RGB batch [frames, height, width, 3].")
        if len(frames) != len(streams[0][0]):
            raise ValueError("All connected views must have the same frame count.")
        if file.exists() or (metadata and file.with_suffix(".png").exists()):
            raise FileExistsError(file)
    folder = streams[0][1].parent
    with tempfile.TemporaryDirectory(dir=folder, prefix=".gift-") as scratch:
        tmp = Path(scratch)
        meta = tmp / "tags.txt" if metadata else None
        png = _metadata(meta, metadata) if meta else None
        # Run the last, usually largest view on the ComfyUI thread for progress/cancellation.
        with ThreadPoolExecutor(max_workers=max(1, len(streams) - 1)) as pool:
            jobs = [pool.submit(_encode, exe, images, tmp / path.name, fps, crf, batch_size, meta, png, None)
                    for images, path in streams[:-1]]
            images, path = streams[-1]
            _encode(exe, images, tmp / path.name, fps, crf, batch_size, meta, png, tick)
            for job in jobs:
                job.result()
        for _, path in streams:
            if png:
                os.replace(tmp / path.with_suffix(".png").name, path.with_suffix(".png"))
            os.replace(tmp / path.name, path)
