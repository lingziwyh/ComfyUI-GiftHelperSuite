import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from tests.test_registration import load_suite


class VideoIOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib
        cls.video = importlib.import_module(load_suite().__name__ + ".batch_video")

    def test_quantization_and_edge_padding(self):
        x = torch.linspace(-0.1, 1.2, 5 * 7 * 3).reshape(1, 5, 7, 3)
        original = x.clone()
        ref = np.clip(x.numpy() * 255 + 0.5, 0, 255).astype("uint8")
        out = self.video.rgb_bytes(x)
        np.testing.assert_array_equal(out, np.pad(ref, ((0, 0), (0, 1), (0, 1), (0, 0)), mode="edge"))
        self.assertTrue(torch.equal(x, original))

    def test_roundtrip_and_tail(self):
        try:
            import cv2
            self.video.find_ffmpeg()
        except (ImportError, RuntimeError):
            self.skipTest("OpenCV and FFmpeg are needed for video integration tests")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "测试 clip.mp4"
            other = Path(folder) / "packed.mp4"
            frames = torch.linspace(0, 1, 9).view(-1, 1, 1, 1).expand(9, 32, 48, 3)
            meta = {"workflow": {"title": "A=B;#礼物"}}
            self.video.write_videos([(frames, path), (frames.flip(0), other)], 30, 19, 4, meta)
            with Image.open(path.with_suffix(".png")) as first:
                self.assertEqual(json.loads(first.info["workflow"]), meta["workflow"])
            images, rate, _ = self.video.read_rgb(path, 4)
            self.assertEqual(tuple(images.shape), (9, 32, 48, 3))
            self.assertAlmostEqual(rate, 30.)
            self.assertTrue(torch.all(images[1:] > images[:-1]))
            sub, rate, _ = self.video.read_rgb(path, 2, skip=1, limit=3, stride=2)
            copy = images.clone()
            self.video.write_input_preview(images, Path(folder) / "proxy.mp4", 30, None)
            self.assertTrue(torch.equal(images, copy))
            self.assertTrue(torch.equal(sub, images[1:7:2]))
            self.assertAlmostEqual(rate, 15.)
            cap = cv2.VideoCapture(str(other))
            try:
                ok, first_frame = cap.read()
                self.assertTrue(ok)
                self.assertGreater(first_frame.mean(), 245)
            finally:
                cap.release()
            with self.assertRaises(ValueError):
                self.video.read_rgb(path, 4, skip=9)
            with self.assertRaises(FileExistsError):
                self.video.write_videos([(frames, path)], 30, 19, 4, None)

    def test_invalid_lengths_and_channels(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "a.mp4"
            b = Path(folder) / "b.mp4"
            x = torch.zeros(2, 8, 8, 3)
            for pair in [[(x, a), (x[:1], b)], [(x[..., :1], a)], [(x[:0], a)]]:
                with self.assertRaises(ValueError):
                    self.video.write_videos(pair, 30, 19, 4, {})
                self.assertFalse(a.exists())
