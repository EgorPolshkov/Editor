import cv2
import numpy as np

def split_into_tiles(image, tile_size=512, overlap=64):
    h, w = image.shape[:2]
    step = tile_size - overlap
    pad_h = (step - (h - tile_size) % step) % step
    pad_w = (step - (w - tile_size) % step) % step
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    ph, pw = padded.shape[:2]

    tiles, coords = [], []
    for y in range(0, ph - tile_size + 1, step):
        for x in range(0, pw - tile_size + 1, step):
            tiles.append(padded[y:y+tile_size, x:x+tile_size])
            coords.append((x, y))
    return tiles, coords, (ph, pw), (h, w)

def merge_tiles(items, coords, padded_shape, original_shape, tile_size=512, overlap=64):
    ph, pw = padded_shape
    step = tile_size - overlap
    acc = np.zeros((ph, pw), dtype=np.float64)
    weight_map = np.zeros((ph, pw), dtype=np.float64)

    # Весовая маска: линейное убывание от центра к краям
    weight = np.ones((tile_size, tile_size), dtype=np.float64)
    for i in range(overlap):
        w = (i + 1) / (overlap + 1)
        weight[i, :] *= w
        weight[tile_size-1-i, :] *= w
        weight[:, i] *= w
        weight[:, tile_size-1-i] *= w

    for item, (x, y) in zip(items, coords):
        acc[y:y+tile_size, x:x+tile_size] += item.astype(np.float64) * weight
        weight_map[y:y+tile_size, x:x+tile_size] += weight

    weight_map = np.maximum(weight_map, 1e-6)
    result_padded = acc / weight_map
    result = result_padded[:original_shape[0], :original_shape[1]]

    # Если значения в [0,1], масштабируем в uint8
    if result.max() <= 1.0:
        result = (result * 255).astype(np.uint8)
    else:
        result = result.astype(np.uint8)
    return result
