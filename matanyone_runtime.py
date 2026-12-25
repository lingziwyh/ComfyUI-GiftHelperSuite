"""Private, hash-pinned MatAnyone2 inference fallback. Never executes plugin setup."""
from functools import lru_cache
import hashlib
import importlib
import io
from pathlib import PurePosixPath
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from zipfile import ZipFile

from .matting_models import MODELS, ensure_model

_KEY = "matanyone2_runtime"
_PREFIX = "ComfyUI-MatAnyone-87cbce38c03bb359471bd23704ebd1720e98a842/"


def _warmup(mask, processor, count, frames):
    processor.step(frames[0], mask, objects=[1])
    for index in range(count):
        output = processor.step(frames[index], first_frame_pred=True)
    return output


def _unpack(data, root):
    # Hash the immutable bytes we are about to use, even if the cache was
    # replaced after ensure_model returned. Do not import from a writable cache.
    if hashlib.sha256(data).hexdigest() != MODELS[_KEY].sha256:
        raise ValueError("MatAnyone2 runtime archive failed its pinned SHA-256 check.")
    with ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            if not member.filename.startswith(_PREFIX) or member.is_dir():
                continue
            name = member.filename[len(_PREFIX):]
            if name != "LICENSE" and not (name.startswith("src/matanyone2/")
                                          and name.endswith((".yaml", ".py"))):
                continue
            path = PurePosixPath(name)
            target = (root / path).resolve()
            if ".." in path.parts or not target.is_relative_to(root.resolve()):
                raise ValueError("Invalid runtime path")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))


@lru_cache(maxsize=1)
def _load(data):
    from pathlib import Path
    scratch = TemporaryDirectory(prefix="gift_ma2_")
    root = Path(scratch.name)
    _unpack(data, root)
    # Isolate the backend from custom_nodes and sys.path. Only load the
    # inference submodule. Do not run the root plugin or register any nodes.
    name = __package__ + "._ma2_" + root.name
    backend = ModuleType(name)
    backend.__package__ = name
    backend.__path__ = [str(root)]
    backend.__file__ = str(root / "runtime.py")
    backend._scratch = scratch
    sys.modules[name] = backend
    try:
        core = importlib.import_module(".src.matanyone2.inference.inference_core", name)
    except Exception:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key, None)
        scratch.cleanup()
        raise
    backend.InferenceCore = core.InferenceCore
    backend.warming_up2 = _warmup
    return backend


def runtime(models_dir, auto_download, cancelled):
    archive = ensure_model(_KEY, models_dir, auto_download=auto_download, cancelled=cancelled)
    return _load(archive.read_bytes())
