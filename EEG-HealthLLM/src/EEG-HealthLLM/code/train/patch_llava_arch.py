""" TRAIN_CODE  llava,  llava.model.llava_arch( code/  PYTHONPATH)."""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from typing import Iterable, Optional

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_UNIFIED_ROOT = os.path.dirname(_CODE_DIR)
_TRAIN_ROOT = os.environ.get(
    "TRAIN_CODE",
    os.path.join(_UNIFIED_ROOT, "train_entry"),
)
_TRAIN_TRAIN = os.path.join(_TRAIN_ROOT, "llava", "train")
_TRAIN_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PATCH_PATH = os.path.join(_CODE_DIR, "llava", "model", "llava_arch.py")
_LLAVA_PKG = os.path.join(_TRAIN_ROOT, "llava")
_LLAVA_MODEL_PKG = os.path.join(_TRAIN_ROOT, "llava", "model")


def setup_unified_pythonpath(extra_paths: Optional[Iterable[str]] = None) -> None:
    for p in (_TRAIN_ROOT, _TRAIN_TRAIN, _TRAIN_SCRIPT_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    if extra_paths:
        for p in extra_paths:
            if p and p not in sys.path:
                sys.path.insert(0, p)


def _ensure_llava_packages() -> None:
    if "llava" not in sys.modules:
        llava_pkg = types.ModuleType("llava")
        llava_pkg.__path__ = [_LLAVA_PKG]
        sys.modules["llava"] = llava_pkg
    if "llava.model" not in sys.modules:
        model_pkg = types.ModuleType("llava.model")
        model_pkg.__path__ = [_LLAVA_MODEL_PKG]
        sys.modules["llava.model"] = model_pkg
        setattr(sys.modules["llava"], "model", model_pkg)


def _reload_llava_phi3_if_loaded() -> None:
    for name in (
        "llava.model.language_model.llava_phi3",
        "llava.model",
    ):
        if name in sys.modules:
            importlib.reload(sys.modules[name])


def patch_llava_arch() -> None:
    if not os.path.isfile(_PATCH_PATH):
        raise FileNotFoundError(f"patched llava_arch missing: {_PATCH_PATH}")

    setup_unified_pythonpath()
    _ensure_llava_packages()

    # : import llava.model.__init__( llava_phi3) patch
    spec = importlib.util.spec_from_file_location("llava.model.llava_arch", _PATCH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load patch module: {_PATCH_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["llava.model.llava_arch"] = mod
    spec.loader.exec_module(mod)

    model_pkg = sys.modules["llava.model"]
    model_pkg.llava_arch = mod

    _reload_llava_phi3_if_loaded()

    if not hasattr(mod.LlavaMetaModel, "initialize_eeg_routes"):
        raise RuntimeError("patched llava_arch missing initialize_eeg_routes")


def bootstrap_unified_llava(extra_paths: Optional[Iterable[str]] = None) -> None:
    setup_unified_pythonpath(extra_paths)
    patch_llava_arch()
