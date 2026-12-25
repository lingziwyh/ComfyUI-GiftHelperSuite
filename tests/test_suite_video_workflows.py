"""Standalone example, offline, integrity and model-loading contract tests."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import torch

from tests.test_registration import load_suite, ROOT


class ReleaseVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = load_suite()
        cls.models = cls.suite.matting_models
        cls.runtime = importlib.import_module(cls.suite.__name__ + ".matanyone_runtime")

    def test_self_contained_video_graphs(self):
        core = {"GrowMask", "LoadImage", "PreviewAny", "MaskToImage",
                "ImageScaleToTotalPixels", "PrimitiveFloat"}
        for stem in ("Gift_Black_BEN3", "Gift_Mid3D_Hybrid"):
            with self.subTest(stem=stem):
                text = (ROOT / "example_workflows" / (stem + ".json")).read_text("utf-8")
                for banned in ("comfyui_mcp", "fullpath", "videopreview", "C:/Users", "Temp/"):
                    self.assertNotIn(banned, text)
                graph = json.loads(text)
                nodes = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                types = {n["type"] for n in nodes.values()}
                self.assertFalse(types - core - set(self.suite.NODE_CLASS_MAPPINGS))
                self.assertEqual(nodes[4]["type"], "GiftLoadBEN3")
                self.assertEqual(nodes[7]["type"], "GiftBEN3Batch")
                sources = {}
                link_ids = set()
                for lid, origin, slot, target, port, _ in graph["links"]:
                    self.assertNotIn(lid, link_ids)
                    link_ids.add(lid)
                    self.assertIn(lid, nodes[origin]["outputs"][slot]["links"])
                    dest = nodes[target]["inputs"][port]
                    self.assertEqual(lid, dest["link"])
                    sources[target, dest["name"]] = (origin, slot)
                for node in nodes.values():
                    values = node.get("widgets_values", [])
                    if node["type"] in {"GiftBatchVideoLoad", "LoadImage"}:
                        self.assertIn(values[0], self.suite.example_assets.EXAMPLE_ASSET_MANIFEST)
                    if node["type"] == "GiftBatchVideoSave":
                        self.assertFalse(values[4])
                        fps = sources.get((node["id"], "frame_rate"))
                        self.assertEqual(nodes[fps[0]]["widgets_values"][0] if fps else values[1], 30)
                    if node["type"] == "FastBottomFitOverlay":
                        self.assertEqual(values[-1], 2)
                if stem == "Gift_Mid3D_Hybrid":
                    self.assertEqual(nodes[6]["type"], "GiftAdaptiveMattingV2")
                    self.assertEqual(nodes[49]["type"], "GiftSweepTransition")
                    self.assertEqual(nodes[34]["type"], "GiftRMBG3Models")
                    for slot, key in enumerate(("model", "clip", "vae")):
                        self.assertEqual(sources[57, key], (34, slot))
                    self.assertEqual(sources[29, "layer_image"], sources[29, "foreground_image"])
                    self.assertEqual(sources[29, "foreground_mask"], (49, 0))
                else:
                    self.assertEqual(nodes[27]["widgets_values"][:2], [-3, False])
                    self.assertEqual(nodes[18]["type"], "GiftBlackComposite")

    def test_release_guide_matches_model_manifest(self):
        guide = (ROOT / "docs" / "INSTALL_080.md").read_text("utf-8")
        for spec in self.models.MODELS.values():
            self.assertIn(spec.url, guide)
            self.assertIn(spec.sha256, guide)
            self.assertIn(spec.filename, guide)
            self.assertIn("models/" + spec.directory, guide)

    def test_offline_refuses_missing_assets_and_preserves_corrupt_local_copy(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(self.models, "urlopen") as fetch:
            for name, spec in self.models.MODELS.items():
                with self.assertRaises(FileNotFoundError):
                    self.models.ensure_model(name, folder, auto_download=False)
                path = Path(folder) / spec.directory / spec.filename
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    self.models.ensure_model(name, folder)
                self.assertEqual(path.read_bytes(), b"broken")
            fetch.assert_not_called()

    def test_backend_imports_only_verified_inference_files(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for name in ("__init__.py", "run.py", "src/matanyone2/test.py",
                         "src/matanyone2/bad.dll", "src/matanyone2/config/test.yaml"):
                archive.writestr(self.runtime._PREFIX + name, "test")
        buf = data.getvalue()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                self.runtime._unpack(buf, root)
            self.assertEqual(list(root.iterdir()), [])
            test_asset = self.models.ModelAsset("fixture", "", hashlib.sha256(buf).hexdigest())
            with mock.patch.dict(self.models.MODELS, {self.runtime._KEY: test_asset}):
                self.runtime._unpack(buf, root)
            self.assertEqual({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()},
                             {"src/matanyone2/test.py", "src/matanyone2/config/test.yaml"})

    def test_shot_masks_merge_in_temporal_order(self):
        node = self.suite.NODE_CLASS_MAPPINGS["GiftMergeShotMasks"]()
        a = torch.zeros(2, 5, 6)
        b = torch.ones(5, 6)
        self.assertIs(node.merge([a])[0], a)
        result, = node.merge([a, b])
        torch.testing.assert_close(result, torch.cat([a, b[None]]))
        with self.assertRaises(ValueError):
            node.merge([a, b[:, 1:]])

    def test_old_loader_and_new_loader_share_the_ben_model_socket(self):
        node = self.suite.NODE_CLASS_MAPPINGS["GiftLoadBEN3"]
        self.assertEqual(node.RETURN_TYPES, ("BEN_MODEL",))
        self.assertEqual(node.INPUT_TYPES()["required"]["model"][0], ["ben3.pth"])
        with self.assertRaises(ValueError):
            node().load_ben_model("../arbitrary.pth", "cpu")
