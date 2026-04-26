"""
Модуль сборки очищенных изображений в PDF.
Принимает список numpy-массивов (серые изображения) и метаданные
(размеры страниц, DPI) и формирует PDF-файл.
"""

import os
import tempfile
from PIL import Image
import img2pdf


def images_to_pdf(images, metadatas, output_pdf_path, dpi=None, auto_rotate=False):
    """
    Преобразует список серых изображений в один PDF-файл.
    """
    if not images:
        raise ValueError("Список изображений пуст")

    # Определяем DPI
    if dpi is None:
        dpi = metadatas[0].get('dpi', 300)

    # Временные файлы PNG
    temp_files = []
    try:
        for idx, img in enumerate(images):
            # Создаём временный PNG-файл
            temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            temp_files.append(temp_file.name)
            temp_file.close()

            # Конвертируем numpy-массив в PIL Image
            pil_img = Image.fromarray(img, mode='L')

            # Если нужно автоматически повернуть альбомную страницу
            if auto_rotate and img.shape[1] > img.shape[0]:
                pil_img = pil_img.rotate(90, expand=True)

            # Сохраняем PNG
            pil_img.save(temp_file.name, format='PNG', compress_level=6)

        # ИСПРАВЛЕННЫЙ КОД:
        # Создаём layout_fun для указанного DPI
        # get_fixed_dpi_layout_fun принимает кортеж (dpi_x, dpi_y)
        layout_fun = img2pdf.get_fixed_dpi_layout_fun((dpi, dpi))
        
        # Собираем PDF из PNG, используя layout_fun
        with open(output_pdf_path, 'wb') as f:
            f.write(img2pdf.convert(temp_files, layout_fun=layout_fun))

        return True

    except Exception as e:
        print(f"Ошибка при создании PDF: {e}")
        return False
    finally:
        # Удаляем временные файлы
        for tf in temp_files:
            try:
                os.unlink(tf)
            except OSError:
                pass


def save_as_png(image, output_path):
    """
    Вспомогательная функция: сохраняет отдельное изображение как PNG.
    """
    pil_img = Image.fromarray(image, mode='L')
    pil_img.save(output_path, format='PNG')
    