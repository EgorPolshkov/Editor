"""
Модуль предварительной обработки: загрузка PDF, выравнивание, обрезка полей,
перевод в оттенки серого.
"""

import cv2
import numpy as np
from pdf2image import convert_from_path


def load_pdf_to_images(pdf_path, dpi=300, poppler_path=None):
    """
    Загружает PDF в список RGB-изображений (numpy arrays).
    """
    pil_images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
    images_rgb = [np.array(img) for img in pil_images]
    return images_rgb, dpi


def deskew_by_frame(image, margin=200, min_contour_area=10000, close_kernel=5):
    """
    Выравнивание чертежа по внешней прямоугольной рамке.
    Возвращает (повёрнутое изображение, угол поворота).
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Бинаризация
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Морфологическое закрытие
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Поиск контуров
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, 0.0

    # Отбрасываем контуры, касающиеся края
    valid_contours = []
    for cnt in contours:
        near_edge = False
        for point in cnt[:, 0, :]:
            x, y = point
            if x < margin or x > w - margin or y < margin or y > h - margin:
                near_edge = True
                break
        if not near_edge:
            valid_contours.append(cnt)

    if not valid_contours:
        return image, 0.0

    # Самый большой контур
    largest = max(valid_contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < min_contour_area:
        return image, 0.0

    # Аппроксимация до четырёхугольника
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    if len(approx) != 4:
        rect = cv2.minAreaRect(largest)
        angle = rect[2]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) < 0.5:
            return image, 0.0
        return rotate_with_expand(image, angle)

    # Угол по сторонам четырёхугольника
    pts = approx.reshape(4, 2)
    sorted_pts = sorted(pts, key=lambda p: (p[1], p[0]))
    top_pts = sorted(sorted_pts[:2], key=lambda p: p[0])
    bottom_pts = sorted(sorted_pts[2:], key=lambda p: p[0])

    angle_top = np.degrees(np.arctan2(top_pts[1][1] - top_pts[0][1],
                                      top_pts[1][0] - top_pts[0][0]))
    angle_bottom = np.degrees(np.arctan2(bottom_pts[1][1] - bottom_pts[0][1],
                                         bottom_pts[1][0] - bottom_pts[0][0]))

    left_pts = sorted([top_pts[0], bottom_pts[0]], key=lambda p: p[1])
    right_pts = sorted([top_pts[1], bottom_pts[1]], key=lambda p: p[1])
    angle_left = np.degrees(np.arctan2(left_pts[1][1] - left_pts[0][1],
                                       left_pts[1][0] - left_pts[0][0])) - 90
    angle_right = np.degrees(np.arctan2(right_pts[1][1] - right_pts[0][1],
                                        right_pts[1][0] - right_pts[0][0])) - 90

    angles = []
    for ang in [angle_top, angle_bottom, angle_left, angle_right]:
        ang = ((ang + 45) % 90) - 45
        angles.append(ang)
    angle = np.median(angles)

    if abs(angle) < 0.5:
        return image, 0.0

    return rotate_with_expand(image, angle)


def rotate_with_expand(image, angle):
    """Поворот изображения с расширением холста, фон белый."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    rotated = cv2.warpAffine(image, M, (new_w, new_h),
                             flags=cv2.INTER_LINEAR,
                             borderValue=(255, 255, 255))
    return rotated, angle


def crop_empty_borders(image, threshold=250):
    """Обрезает белые поля вокруг чертежа."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    coords = cv2.findNonZero((gray < threshold).astype(np.uint8) * 255)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    return image[y:y+h, x:x+w]


def to_grayscale(image):
    """Конвертирует RGB в монохромное изображение (uint8)."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def preprocess_pdf(pdf_path, dpi=300, poppler_path=None,
                   apply_deskew=True, crop_borders=True):
    """
    Основная функция для обработки всего PDF.

    Возвращает:
        images_gray: list of np.ndarray (серые изображения uint8)
        metadatas: list of dict, каждый содержит {'angle': float, 'dpi': int,
                                                   'original_size': (h, w)}
    """
    rgb_images, dpi = load_pdf_to_images(pdf_path, dpi, poppler_path)
    images_gray = []
    metadatas = []

    for img in rgb_images:
        angle = 0.0
        if apply_deskew:
            img, angle = deskew_by_frame(img)
        gray = to_grayscale(img)
        if crop_borders:
            gray = crop_empty_borders(gray)
        images_gray.append(gray)
        metadatas.append({
            'angle': angle,
            'dpi': dpi,
            'original_size': gray.shape[:2]   # (h, w)
        })
    return images_gray, metadatas
