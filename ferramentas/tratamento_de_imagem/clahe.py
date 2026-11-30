"""CLAHE (equalização adaptativa de histograma com limite de contraste).

Referência: K. Zuiderveld, "Contrast Limited Adaptive Histogram
Equalization", Graphics Gems IV, 1994 (implementação cv2.createCLAHE,
tutorial "Histograms - 2: Histogram Equalization" do OpenCV).
"""
import cv2
import numpy as np


CLAHE_LUMINANCE, CLAHE_GRAY = 0, 1


# ---------------------------------------------------------------------------
# CLAHE (manual do OpenCV)
# ---------------------------------------------------------------------------
def apply_clahe(
    image: np.ndarray,
    clip_limit: float,
    tile_size: int,
    mode: int = CLAHE_LUMINANCE,
) -> np.ndarray:
    """Equalização adaptativa de histograma com limite de contraste."""
    tile = max(1, int(tile_size))
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=(tile, tile)
    )
    if image.ndim == 2:
        return clahe.apply(image)
    if mode == CLAHE_GRAY:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    lightness, a_channel, b_channel = cv2.split(
        cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    )
    merged = cv2.merge([clahe.apply(lightness), a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
