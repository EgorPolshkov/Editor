"""
Модуль применения бинарной маски: закрашивание фона белым цветом
и опциональная постфильтрация (медианное сглаживание).
"""

import cv2
import numpy as np


def apply_mask_and_clean(image, mask, threshold=0.5, median_kernel=3):
    """
    Применяет бинарную маску к изображению: фон (маска < threshold) заменяется на белый (255),
    объект (линии/текст) сохраняется. Затем применяется медианная фильтрация.

    Параметры:
        image: np.ndarray (серое изображение uint8)
        mask: np.ndarray (вероятности в [0,1], float32) — результат нейросети
        threshold: float, порог бинаризации маски
        median_kernel: int, размер ядра медианного фильтра (нечётное). Если 0 или None, фильтр не применяется.

    Возвращает:
        cleaned: np.ndarray (uint8) — очищенное изображение
    """
    # Бинаризация маски: 1 — объект (линия/текст), 0 — фон
    binary_mask = (mask >= threshold).astype(np.uint8)

    # Закрашиваем фон белым
    cleaned = np.where(binary_mask == 1, image, 255).astype(np.uint8)

    # Опциональная постфильтрация
    if median_kernel and median_kernel > 0 and median_kernel % 2 == 1:
        cleaned = cv2.medianBlur(cleaned, median_kernel)

    return cleaned
