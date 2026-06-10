import cv2
import numpy as np

def apply_mask_and_clean(image: np.ndarray, mask: np.ndarray,
                         threshold: float = 0.5,
                         median_kernel: int = 3,
                         gaussian_kernel: int = 3,
                         sigma: float = 1.0) -> np.ndarray:
    binary_mask = (mask >= threshold).astype(np.uint8)

    # Фильтрация всего изображения
    median = cv2.medianBlur(image, median_kernel) if median_kernel > 1 else image
    gaussian = cv2.GaussianBlur(median, (gaussian_kernel, gaussian_kernel), sigma)

    # Там, где объект (mask == 1) — исходное, иначе фильтрованное
    cleaned = np.where(binary_mask == 1, image, gaussian)
    return cleaned.astype(np.uint8)
