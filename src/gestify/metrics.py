"""Métricas de Gestify Vision (cuaderno 01, apartado 6)."""
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .config import NUM_CLASSES


def compute_metrics(y_true, y_pred):
    """Accuracy, macro accuracy (= macro recall), Macro F1 y métricas por clase."""
    class_ids = list(range(NUM_CLASSES))
    kw = dict(labels=class_ids, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_accuracy": recall_score(y_true, y_pred, average="macro", **kw),
        "macro_f1": f1_score(y_true, y_pred, average="macro", **kw),
        "precision_per_class": precision_score(y_true, y_pred, average=None, **kw),
        "recall_per_class": recall_score(y_true, y_pred, average=None, **kw),
        "f1_per_class": f1_score(y_true, y_pred, average=None, **kw),
    }
