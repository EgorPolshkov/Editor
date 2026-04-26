"""
Модуль нейросетевой сегментации: загрузка предобученной модели U-Net
и получение маски для отдельного фрагмента.
"""

import torch
import segmentation_models_pytorch as smp
import numpy as np


def load_model(weights_path, device=None):
    """
    Загружает модель U-Net (resnet34) из checkpoint.

    Параметры:
        weights_path: str, путь к файлу .ckpt
        device: torch.device или None (автоопределение cuda/cpu)

    Возвращает:
        model: torch.nn.Module в режиме eval
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Загрузка модели на устройство: {device}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1,
        activation=None,
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint['state_dict']
    # Убираем префикс 'model.', если он есть в сохранённых ключах
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model, device


def predict_mask(model, tile, device):
    """
    Применяет модель к одному фрагменту и возвращает бинарную маску (фон/объект).

    Параметры:
        model: загруженная модель
        tile: np.ndarray (uint8, 2D, размер tile_size x tile_size)
        device: torch.device

    Возвращает:
        mask: np.ndarray (float32, значения в [0,1]), аналог вероятности принадлежности объекту
    """
    # Нормализация [0,255] -> [0,1] и добавление размерностей (batch, channel, h, w)
    tile_tensor = torch.from_numpy(tile).float().unsqueeze(0).unsqueeze(0) / 255.0
    tile_tensor = tile_tensor.to(device)

    with torch.no_grad():
        logits = model(tile_tensor)
        prob = torch.sigmoid(logits)  # shape (1,1,H,W)
        mask = prob.squeeze().cpu().numpy()  # (H,W) float32 в [0,1]

    return mask
