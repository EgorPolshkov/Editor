import cv2
import numpy as np
from pdf2image import convert_from_path

def load_pdf_to_images(pdf_path, dpi=300, poppler_path=None):
    pil_images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
    return [np.array(img) for img in pil_images], dpi

def _rotate_with_expand(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    rotated = cv2.warpAffine(image, M, (new_w, new_h),
                             flags=cv2.INTER_LINEAR,
                             borderValue=(255, 255, 255))
    return rotated, angle

def deskew_by_frame(image, margin=200, min_area=10000):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, 0.0

    valid = []
    for cnt in contours:
        near_edge = any(x < margin or x > w - margin or y < margin or y > h - margin
                        for x, y in cnt[:, 0, :])
        if not near_edge:
            valid.append(cnt)

    if not valid:
        return image, 0.0

    largest = max(valid, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return image, 0.0

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) != 4:
        rect = cv2.minAreaRect(largest)
        angle = rect[2]
        if angle < -45:
            angle = 90 + angle
        return _rotate_with_expand(image, angle) if abs(angle) > 0.5 else (image, 0.0)

    pts = approx.reshape(4, 2)
    sorted_pts = sorted(pts, key=lambda p: (p[1], p[0]))
    top = sorted(sorted_pts[:2], key=lambda p: p[0])
    bottom = sorted(sorted_pts[2:], key=lambda p: p[0])
    left = sorted([top[0], bottom[0]], key=lambda p: p[1])
    right = sorted([top[1], bottom[1]], key=lambda p: p[1])

    ang_top = np.degrees(np.arctan2(top[1][1] - top[0][1], top[1][0] - top[0][0]))
    ang_bottom = np.degrees(np.arctan2(bottom[1][1] - bottom[0][1], bottom[1][0] - bottom[0][0]))
    ang_left = np.degrees(np.arctan2(left[1][1] - left[0][1], left[1][0] - left[0][0])) - 90
    ang_right = np.degrees(np.arctan2(right[1][1] - right[0][1], right[1][0] - right[0][0])) - 90

    angles = [((ang + 45) % 90) - 45 for ang in (ang_top, ang_bottom, ang_left, ang_right)]
    angle = np.median(angles)
    if abs(angle) < 0.5:
        return image, 0.0
    return _rotate_with_expand(image, angle)

def crop_empty_borders(image, white_threshold=250):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    coords = cv2.findNonZero((gray < white_threshold).astype(np.uint8) * 255)
    if coords is None:
        return image
    x, y, w, h = cv2.boundingRect(coords)
    return image[y:y+h, x:x+w]

def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def preprocess_pdf(pdf_path, dpi=300, poppler_path=None, apply_deskew=True, crop_borders=True):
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
        metadatas.append({'angle': angle, 'dpi': dpi, 'size': gray.shape})
    return images_gray, metadatas
