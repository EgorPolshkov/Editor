#!/usr/bin/env python3
"""
Главный оркестратор: выполняет полный цикл адаптивной очистки сканов чертежей.
"""

import os
import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp

# Наши модули
from preprocess import preprocess_pdf
from tile_splitter import split_into_tiles, merge_tiles
from mask_applier import apply_mask_and_clean
from pdf_builder import images_to_pdf


# ================== 1. Загрузка модели U-Net ==================
def load_unet_model(weights_path, device):
    """
    Загружает предобученную модель U-Net (бинарная сегментация).
    Архитектура: ResNet34 encoder, 1 канал на входе, 1 канал на выходе (логиты).
    """
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1,
        activation=None,
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint['state_dict']
    # Убираем префикс 'model.' если он есть
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            new_state_dict[k[6:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model


def predict_mask(model, tile, device):
    """
    Применяет модель к одному фрагменту (512x512) и возвращает бинарную маску (0/1) в виде float32.
    """
    tile_tensor = torch.from_numpy(tile).float().unsqueeze(0).unsqueeze(0) / 255.0
    tile_tensor = tile_tensor.to(device)
    with torch.no_grad():
        logits = model(tile_tensor)
        mask = (torch.sigmoid(logits) > 0.5).float().squeeze().cpu().numpy()
    return mask  # shape (512, 512), значения 0.0 или 1.0


# ================== 2. Основная функция обработки ==================
def process_pdf(input_pdf_path, output_pdf_path, weights_path,
                dpi=300, poppler_path=None,
                tile_size=512, overlap=64,
                median_kernel=3, threshold=0.5):
    """
    Полный цикл обработки PDF-файла.

    Параметры:
        input_pdf_path: путь к исходному PDF
        output_pdf_path: путь для сохранения очищенного PDF
        weights_path: путь к файлу .ckpt модели U-Net
        dpi: разрешение для загрузки PDF
        poppler_path: путь к Poppler (если нужно, для Windows)
        tile_size: размер фрагмента (должен совпадать с тем, на котором обучена сеть, обычно 512)
        overlap: перекрытие фрагментов
        median_kernel: ядро медианной постфильтрации (3,5,7). 0 - без фильтра.
        threshold: порог бинаризации маски (0.5 обычно)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")

    # Загружаем модель
    print("Загрузка модели...")
    model = load_unet_model(weights_path, device)

    # 1. Предобработка PDF
    print("Предобработка PDF...")
    images_gray, metadatas = preprocess_pdf(
        input_pdf_path,
        dpi=dpi,
        poppler_path=poppler_path,
        apply_deskew=True,
        crop_borders=True
    )
    print(f"Загружено страниц: {len(images_gray)}")

    cleaned_pages = []

    # Обрабатываем каждую страницу
    for page_idx, img in enumerate(images_gray):
        print(f"Обработка страницы {page_idx+1} ...")
        h, w = img.shape
        print(f"  Размер: {w}x{h}")

        # 2. Разбиение на фрагменты
        tiles, coords, pad_shape, orig_shape = split_into_tiles(
            img, tile_size=tile_size, overlap=overlap
        )
        print(f"  Создано фрагментов: {len(tiles)}")

        # 3. Применяем U-Net к каждому фрагменту -> получаем маски
        masks = []
        for i, tile in enumerate(tiles):
            mask = predict_mask(model, tile, device)
            masks.append(mask)
            if (i+1) % 20 == 0:
                print(f"    Обработано {i+1}/{len(tiles)} фрагментов")

        # 4. Сборка маски для всей страницы
        full_mask = merge_tiles(
            masks, coords, pad_shape, orig_shape,
            tile_size=tile_size, overlap=overlap
        )
        # merge_tiles возвращает float32, значения в [0,1]
        # Применяем порог (хотя predict уже выдал 0/1, но на границах из-за усреднения могут быть промежуточные)
        full_mask = (full_mask >= threshold).astype(np.float32)

        # 5. Применяем маску к исходному изображению (закрашиваем фон белым) и постфильтрация
        cleaned = apply_mask_and_clean(img, full_mask, threshold=0.5, median_kernel=median_kernel)

        cleaned_pages.append(cleaned)

        # Опционально сохранить промежуточный PNG для отладки
        # cv2.imwrite(f"page_{page_idx+1}_cleaned.png", cleaned)

    # 6. Сборка PDF
    print("Сборка PDF...")
    success = images_to_pdf(cleaned_pages, metadatas, output_pdf_path, dpi=dpi)
    if success:
        print(f"Готово! Очищенный PDF сохранён: {output_pdf_path}")
    else:
        print("Ошибка при создании PDF")


# ================== 3. Запуск (если скрипт запускается напрямую) ==================
if __name__ == "__main__":
    # Пример конфигурации
    CONFIG = {
        "input_pdf_path": "C:/Users/EgorP/OneDrive/Desktop/test_pdf_to_image/final_test/test_1.pdf",
        "output_pdf_path": "C:/Users/EgorP/OneDrive/Desktop/test_pdf_to_image/final_test/clean_1.pdf",
        "weights_path": "best_unet.ckpt",
        "dpi": 300,
        "poppler_path": "C:/poppler-26.02.0/Library/bin",  # укажите ваш путь или None        
        "tile_size": 512,
        "overlap": 64,
        "median_kernel": 3,
        "threshold": 0.5,
    }

    process_pdf(**CONFIG)
    