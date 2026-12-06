"""Transformaciones y Dataset de Gestify Vision (copiados del cuaderno 01, apartados 3.1 y 3.2)."""
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import CLASS_NAMES, CLASS_TO_IDX, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_train_transform():
    """Augmentation solo para entrenamiento."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transform():
    """Preprocesamiento de validación, test, exportación e interfaz. Debe ser idéntico en todos."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Imagen PIL -> tensor (1, 3, 224, 224) listo para el modelo o el .pte."""
    return get_eval_transform()(image.convert("RGB")).unsqueeze(0)


class GestifyDataset(Dataset):
    """Lee <root_dir>/<clase>/*.jpg con la etiqueta según CLASS_NAMES."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        for class_name in CLASS_NAMES:
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"No existe la carpeta: {class_dir}")
            image_paths = sorted(class_dir.glob("*.jpg"))
            if not image_paths:
                raise ValueError(f"No hay imágenes en: {class_dir}")
            label = CLASS_TO_IDX[class_name]
            self.samples.extend((path, label) for path in image_paths)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)
