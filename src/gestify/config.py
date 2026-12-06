"""Configuración compartida de Gestify Vision.

La única fuente de verdad es `configs/config.json` (validado por `contracts/v1/config.schema.json`).
Este módulo solo la lee y expone constantes con nombres cómodos. No importa PyTorch, para que las
pruebas ligeras corran sin instalarlo.

Si el orden de las clases cambia, la evaluación, la exportación y la interfaz darían etiquetas
equivocadas: cualquier cambio en `configs/config.json` se acuerda con todo el equipo.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.json"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Cargar el catálogo y la configuración desde el archivo indicado."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


CONFIG = load_config()

# Datos
DATASET_NAME = CONFIG["dataset"]["repository"]
DATASET_REVISION = CONFIG["dataset"]["revision"]
SEED = CONFIG["dataset"]["seed"]
IMAGES_PER_CLASS = CONFIG["dataset"]["samples_per_class"]
TRAIN_RATIO = CONFIG["dataset"]["ratios"]["train"]
VALID_RATIO = CONFIG["dataset"]["ratios"]["valid"]
TEST_RATIO = CONFIG["dataset"]["ratios"]["test"]

# Clases: el índice de cada clase es su `id` (posición en la lista)
_CLASSES = sorted(CONFIG["classes"], key=lambda c: c["id"])
CLASS_NAMES = [c["class_name"] for c in _CLASSES]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
GESTURE_MESSAGES = {c["class_name"]: c["message"] for c in _CLASSES}
GESTURE_NAMES = {c["class_name"]: c["gesture_name"] for c in _CLASSES}

# Entrada del modelo
IMAGE_SIZE = CONFIG["input"]["height"]
IMAGENET_MEAN = CONFIG["input"]["mean"]
IMAGENET_STD = CONFIG["input"]["std"]

# Entrenamiento
BATCH_SIZE = CONFIG["training"]["batch_size"]
EPOCHS = CONFIG["training"]["epochs"]
LEARNING_RATE = CONFIG["training"]["learning_rate"]

# Inferencia (regla de rechazo del contrato de predicción)
ACCEPTANCE_THRESHOLD = CONFIG["inference"]["acceptance_threshold"]
NEUTRAL_CLASS_ID = CONFIG["inference"]["neutral_class_id"]
REJECTION_MESSAGE = CONFIG["inference"]["rejection_message"]

# Rutas convenidas entre tareas (relativas a la raíz del repositorio)
DATA_DIR = ROOT / "gestify_dataset"          # train/ valid/ test/ <clase>/<indice>.jpg
MANIFEST_PATH = ROOT / "data" / "manifests" / "hagrid.json"
MODEL_DIR = ROOT / "models"
MODEL_PATH = ROOT / CONFIG["model"]["checkpoint_path"]
PTE_PATH = ROOT / CONFIG["export"]["path"]                    # FP32 + XNNPACK (contrato v1)
PTE_INT8_PATH = MODEL_DIR / "gestify_mobilenetv2_int8.pte"    # opcional, para mostrar la reducción de memoria
RESULTS_DIR = ROOT / "results"
