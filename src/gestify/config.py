"""Configuración compartida de Gestify Vision.

Fuente única de verdad para el orden de las clases, los mensajes y el preprocesamiento.
La evaluación (cuaderno 02), la exportación (cuaderno 03) y la interfaz deben importar de aquí:
si el orden de CLASS_NAMES cambia, las predicciones de la interfaz quedan con la etiqueta equivocada.

Valores copiados del cuaderno 01_datos_y_entrenamiento.ipynb (celdas 3, 4 y 21).
"""
from pathlib import Path

SEED = 42

DATASET_NAME = "cj-mills/hagrid-classification-512p-no-gesture-150k"

# El índice de cada clase es su posición en esta lista (igual que en el entrenamiento).
CLASS_NAMES = [
    "like",
    "dislike",
    "stop",
    "ok",
    "call",
    "fist",
    "rock",
    "peace",
    "mute",
    "three",
    "four",
    "no_gesture",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

GESTURE_MESSAGES = {
    "like": "Estoy bien",
    "dislike": "No me siento bien",
    "stop": "Detener",
    "ok": "Entendido",
    "call": "Necesito asistencia",
    "fist": "Cancelar",
    "rock": "Necesito cambiar de posición",
    "peace": "Continuar",
    "mute": "Silencio",
    "three": "Necesito agua",
    "four": "Necesito descansar",
    "no_gesture": "Gesto no reconocido",
}

IMAGE_SIZE = 224
IMAGES_PER_CLASS = 1000
TRAIN_RATIO, VALID_RATIO, TEST_RATIO = 0.70, 0.20, 0.10

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Rutas convenidas entre tareas (relativas a la raíz del repositorio).
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "gestify_dataset"          # train/ valid/ test/ <clase>/<indice>.jpg
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "gestify_mobilenetv2.pth"
PTE_FP32_PATH = MODEL_DIR / "gestify_mobilenetv2_fp32.pte"
PTE_INT8_PATH = MODEL_DIR / "gestify_mobilenetv2_int8.pte"
REPORTS_DIR = ROOT / "reports"
