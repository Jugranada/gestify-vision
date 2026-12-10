"""Inferencia CPU con el programa ExecuTorch oficial de Gestify Vision."""

from hashlib import file_digest
from math import isclose
from threading import Lock
from time import perf_counter

from .config import (
    ACCEPTANCE_THRESHOLD,
    CLASS_NAMES,
    CONFIG,
    GESTURE_MESSAGES,
    GESTURE_NAMES,
    NEUTRAL_CLASS_ID,
    NUM_CLASSES,
    PTE_PATH,
    REJECTION_MESSAGE,
)


def make_prediction(probabilities, inference_time_ms):
    """Construye la respuesta v1 en el orden fijo de las clases del modelo."""
    scores = [float(value) for value in probabilities]
    if len(scores) != NUM_CLASSES or not all(0 <= value <= 1 for value in scores):
        raise ValueError(f"Se esperaban {NUM_CLASSES} probabilidades válidas.")
    if not isclose(sum(scores), 1, abs_tol=1e-5):
        raise ValueError("Las probabilidades deben sumar uno.")

    class_id = max(range(NUM_CLASSES), key=scores.__getitem__)
    class_name = CLASS_NAMES[class_id]
    confidence = scores[class_id]
    reason = None
    if class_id == NEUTRAL_CLASS_ID:
        reason = "no_gesture"
    elif CONFIG["inference"]["threshold_validated"] and confidence < ACCEPTANCE_THRESHOLD:
        reason = "low_confidence"

    return {
        "class_id": class_id,
        "class_name": class_name,
        "gesture_name": GESTURE_NAMES[class_name],
        "message": REJECTION_MESSAGE if reason else GESTURE_MESSAGES[class_name],
        "confidence": confidence,
        "probabilities": scores,
        "recognized": reason is None,
        "inference_time_ms": inference_time_ms,
        "rejection_reason": reason,
    }


class ExecuTorchClassifier:
    """Carga una vez el programa y serializa las llamadas al método forward."""

    def __init__(self):
        import torch
        from executorch.runtime import Runtime

        from .data import preprocess_image

        sums = {}
        for line in PTE_PATH.with_name("SHA256SUMS").read_text().splitlines():
            checksum, name = line.split()
            sums[name] = checksum
        with PTE_PATH.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != sums[PTE_PATH.name]:
            raise ValueError(f"El SHA-256 de {PTE_PATH.name} no coincide con models/SHA256SUMS.")

        self._torch = torch
        self._preprocess = preprocess_image
        self._program = Runtime.get().load_program(str(PTE_PATH))
        self._forward = self._program.load_method("forward")
        self._lock = Lock()

    def predict(self, image):
        tensor = self._preprocess(image).contiguous()
        with self._lock, self._torch.inference_mode():
            start = perf_counter()
            (logits,) = self._forward.execute([tensor])
            inference_time_ms = (perf_counter() - start) * 1000
            if list(logits.shape) != CONFIG["export"]["output_shape"]:
                raise RuntimeError(f"Forma de salida inesperada en el .pte: {tuple(logits.shape)}")
            probabilities = logits.softmax(dim=1)[0].tolist()
        return make_prediction(probabilities, inference_time_ms)
