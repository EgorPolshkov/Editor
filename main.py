import torch
import numpy as np
from preprocess import preprocess_pdf
from tile_splitter import split_into_tiles, merge_tiles
from unet_model import load_model, predict_mask
from adaptive_filter import apply_mask_and_clean
from pdf_builder import images_to_pdf


def process_pdf(input_pdf_path, output_pdf_path, weights_path,
                dpi=300, poppler_path=None,
                tile_size=512, overlap=64,
                threshold=0.5,
                median_kernel=3, gaussian_kernel=3, sigma=1.0,
                progress_callback=None):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    model, _ = load_model(weights_path, device)

    images_gray, metadatas = preprocess_pdf(
        input_pdf_path, dpi=dpi, poppler_path=poppler_path,
        apply_deskew=True, crop_borders=True
    )
    total_pages = len(images_gray)
    print(f"Страниц: {total_pages}")

    cleaned_pages = []

    for page_idx, img in enumerate(images_gray):
        if progress_callback:
            progress_callback(int((page_idx / total_pages) * 100))
        print(f"Страница {page_idx+1} ({img.shape[1]}x{img.shape[0]})")
        tiles, coords, pad_shape, orig_shape = split_into_tiles(
            img, tile_size, overlap
        )
        print(f"  Фрагментов: {len(tiles)}")

        masks = []
        total_tiles = len(tiles)
        for i, tile in enumerate(tiles):
            mask = predict_mask(model, tile, device, threshold=0.5)
            masks.append(mask)
            if progress_callback:
                page_progress = 10 + int(80 * (page_idx + i / total_tiles) / total_pages)
                progress_callback(page_progress)
            if (i+1) % 20 == 0 or (i+1) == total_tiles:
                print(f"  Фрагменты: обработано {i+1}/{total_tiles}")

        full_mask = merge_tiles(masks, coords, pad_shape, orig_shape, tile_size, overlap)
        full_mask = full_mask.astype(np.float32) / 255.0

        cleaned = apply_mask_and_clean(
            img, full_mask,
            threshold=threshold,
            median_kernel=median_kernel,
            gaussian_kernel=gaussian_kernel,
            sigma=sigma
        )
        cleaned_pages.append(cleaned)

    if progress_callback:
        progress_callback(90)

    print("Сборка PDF...")
    success = images_to_pdf(cleaned_pages, metadatas, output_pdf_path, dpi=dpi)
    if progress_callback:
        progress_callback(100)
    if success:
        print(f"Готово: {output_pdf_path}")
    else:
        print("Ошибка при создании PDF")
    return success

if __name__ == "__main__":
    # Ручная настройка путей для тестирования
    process_pdf(
        input_pdf_path="C:/Users/EgorP/OneDrive/Desktop/test_pdf_to_image/final_test/test_2.pdf",
        output_pdf_path="C:/Users/EgorP/OneDrive/Desktop/test_pdf_to_image/final_test/clean_2_v4.pdf",
        weights_path="best_unet.ckpt",
        dpi=300,
        poppler_path="C:/poppler-26.02.0/Library/bin",
        tile_size=512,
        overlap=64,
        threshold=0.5,
        median_kernel=3,
        gaussian_kernel=3,
        sigma=1.0
    )