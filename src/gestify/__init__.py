"""Gestify Vision: código compartido entre el entrenamiento, la evaluación, la exportación y la interfaz.

Importar el paquete no exige PyTorch: los módulos que lo usan (`data`, `model`, `metrics`) se cargan
solo cuando se pide uno de sus nombres, por ejemplo `from gestify import build_model`.
"""
from importlib import import_module

from .config import (
    ACCEPTANCE_THRESHOLD,
    CLASS_NAMES,
    CLASS_TO_IDX,
    GESTURE_MESSAGES,
    GESTURE_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    load_config,
)

_LAZY = {
    "GestifyDataset": "data",
    "get_eval_transform": "data",
    "get_train_transform": "data",
    "preprocess_image": "data",
    "build_model": "model",
    "load_model": "model",
    "compute_metrics": "metrics",
}

__all__ = [
    "ACCEPTANCE_THRESHOLD", "CLASS_NAMES", "CLASS_TO_IDX", "GESTURE_MESSAGES", "GESTURE_NAMES",
    "IMAGE_SIZE", "IMAGENET_MEAN", "IMAGENET_STD", "NUM_CLASSES", "load_config", *_LAZY,
]


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
