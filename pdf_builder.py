"""
Сборка очищенных изображений в PDF.
"""

import os
import tempfile
from PIL import Image
import img2pdf


def images_to_pdf(images, metadatas, output_pdf_path, dpi=None, auto_rotate=False):
    if not images:
        raise ValueError("Нет изображений для сборки")

    if dpi is None:
        dpi = metadatas[0].get('dpi', 300)

    temp_files = []
    try:
        for idx, img in enumerate(images):
            temp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            temp_files.append(temp.name)
            temp.close()
            pil_img = Image.fromarray(img, mode='L')
            if auto_rotate and img.shape[1] > img.shape[0]:
                pil_img = pil_img.rotate(90, expand=True)
            pil_img.save(temp.name, format='PNG', compress_level=6)

        layout_fun = img2pdf.get_fixed_dpi_layout_fun((dpi, dpi))
        with open(output_pdf_path, 'wb') as f:
            f.write(img2pdf.convert(temp_files, layout_fun=layout_fun))
        return True
    except Exception as e:
        print(f"Ошибка PDF: {e}")
        return False
    finally:
        for tf in temp_files:
            try:
                os.unlink(tf)
            except OSError:
                pass


def save_as_png(image, output_path):
    Image.fromarray(image, mode='L').save(output_path, format='PNG')
    