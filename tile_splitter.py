"""
Модуль разбиения изображений на фрагменты и сборки обратно.
Используется для подачи фрагментов в нейросеть (размер 512x512) с перекрытием (overlap).
"""

import cv2
import numpy as np


def split_into_tiles(image, tile_size=512, overlap=64):
    """
    Разбивает изображение на перекрывающиеся фрагменты.

    Параметры:
        image: np.ndarray (серое изображение, uint8)
        tile_size: int, размер фрагмента (квадратный)
        overlap: int, перекрытие между соседними фрагментами

    Возвращает:
        tiles: list of np.ndarray (фрагменты в порядке сканирования по строкам)
        coords: list of (x, y) — координаты левого верхнего угла каждого фрагмента
        padded_shape: (height, width) размер дополненного изображения (с отражёнными краями)
        original_shape: (height, width) исходного изображения
    """
    h, w = image.shape[:2]
    step = tile_size - overlap

    # Вычисляем отступы (padding) зеркальным отражением, чтобы покрыть всё изображение
    # и все фрагменты имели одинаковый размер
    pad_h = (step - (h - tile_size) % step) % step
    pad_w = (step - (w - tile_size) % step) % step

    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    ph, pw = padded.shape[:2]

    tiles = []
    coords = []
    for y in range(0, ph - tile_size + 1, step):
        for x in range(0, pw - tile_size + 1, step):
            tile = padded[y:y + tile_size, x:x + tile_size]
            tiles.append(tile)
            coords.append((x, y))

    return tiles, coords, (ph, pw), (h, w)


def merge_tiles(items, coords, padded_shape, original_shape, tile_size=512, overlap=64):
    """
    Собирает фрагменты (массивы) обратно в целое изображение с помощью взвешенного усреднения.

    Параметры:
        items: list of np.ndarray — фрагменты, обработанные нейросетью (или маски)
        coords: list of (x, y) — координаты каждого фрагмента (из split_into_tiles)
        padded_shape: (ph, pw) — размер дополненного изображения
        original_shape: (h, w) — исходный размер изображения
        tile_size, overlap: те же, что при разбиении

    Возвращает:
        np.ndarray — восстановленное изображение размером original_shape (uint8)
    """
    ph, pw = padded_shape
    step = tile_size - overlap

    # Создаём аккумуляторы для взвешенного суммирования
    accumulator = np.zeros((ph, pw), dtype=np.float64)
    weight_map = np.zeros((ph, pw), dtype=np.float64)

    # Строим весовую маску: линейное убывание к краям
    # Для каждого фрагмента вес уменьшается от центра к границе
    weight = np.ones((tile_size, tile_size), dtype=np.float64)
    for i in range(overlap):
        w = (i + 1) / (overlap + 1)
        weight[i, :] *= w
        weight[tile_size - 1 - i, :] *= w
        weight[:, i] *= w
        weight[:, tile_size - 1 - i] *= w

    for item, (x, y) in zip(items, coords):
        # item может быть float64 (маска) или uint8 (изображение) — приводим к float для суммирования
        item_float = item.astype(np.float64)
        accumulator[y:y + tile_size, x:x + tile_size] += item_float * weight
        weight_map[y:y + tile_size, x:x + tile_size] += weight

    # Избегаем деления на ноль
    weight_map = np.maximum(weight_map, 1e-6)
    result_padded = accumulator / weight_map

    # Обрезаем до исходного размера
    h, w = original_shape
    result = result_padded[:h, :w]

    # Если результат был маской или float, возвращаем как uint8 для изображений
    if items[0].dtype == np.uint8 or np.max(result) <= 1.0:
        result = (result * 255).astype(np.uint8) if np.max(result) <= 1.0 else result.astype(np.uint8)

    return result
