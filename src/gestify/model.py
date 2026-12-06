"""Modelo de Gestify Vision: MobileNetV2 con la capa final cambiada a 12 clases (cuaderno 01, apartado 4.1)."""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .config import MODEL_PATH, NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """MobileNetV2 (ImageNet si pretrained=True) con clasificador de `num_classes` salidas."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def load_model(path: str | Path = MODEL_PATH, device: str | torch.device = "cpu") -> nn.Module:
    """Carga los pesos entrenados (state_dict guardado en el cuaderno 01) en modo eval."""
    model = build_model(pretrained=False)
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
