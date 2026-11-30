"""Shared segmentation used by circle and connected-component measurements."""
import cv2
import numpy as np

from ferramentas.comum import Roi

def segment(
    gray: np.ndarray,
    roi: Roi | None,
    mask: np.ndarray | None,
    threshold: int | None,
    light_object: bool,
) -> tuple[np.ndarray, int, int]:
    """Binariza (Otsu se threshold=None) dentro da ROI. Devolve (binária, ox, oy)."""
    if roi is not None:
        x, y, w, h = roi
        region = gray[y : y + h, x : x + w]
        ox, oy = x, y
    else:
        region, ox, oy = gray, 0, 0
        mask = None
    if region.size == 0:
        return np.zeros((1, 1), np.uint8), ox, oy
    ttype = cv2.THRESH_BINARY if light_object else cv2.THRESH_BINARY_INV
    if threshold is None:
        _, binary = cv2.threshold(region, 0, 255, ttype + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(region, int(threshold), 255, ttype)
    if mask is not None and mask.shape == binary.shape:
        binary = cv2.bitwise_and(binary, mask)
    return binary, ox, oy
