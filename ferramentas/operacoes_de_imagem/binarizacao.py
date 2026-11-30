"""Thresholding and ROI-aware binarization."""

import cv2
import numpy as np

from ferramentas.comum import Roi
from ferramentas.operacoes_de_imagem.roi import crop

BIN_MODES = ["Limiar manual", "Otsu (automático)", "Adaptativo"]
MODE_MANUAL, MODE_OTSU = 0, 1
SCOPES = ["Imagem completa", "Apenas dentro da ROI"]
SCOPE_FULL, SCOPE_ROI = 0, 1


def binarize(
    frame: np.ndarray,
    mode: int,
    thresh: int = 128,
    invert: bool = False,
    gaussian: bool = False,
) -> np.ndarray:
    """Binariza uma imagem BGR e devolve-a em BGR (preto/branco)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gaussian:
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if mode == MODE_MANUAL:
        _, binary = cv2.threshold(gray, thresh, 255, threshold_type)
    elif mode == MODE_OTSU:
        _, binary = cv2.threshold(
            gray, 0, 255, threshold_type + cv2.THRESH_OTSU
        )
    else:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            threshold_type, 31, 5
        )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def apply_binarization(
    frame: np.ndarray,
    scope: int,
    mode: int,
    thresh: int,
    invert: bool,
    roi: Roi | None = None,
    roi_mask: np.ndarray | None = None,
    gaussian: bool = False,
) -> np.ndarray:
    """Binariza a imagem completa ou apenas a ROI."""
    if scope == SCOPE_FULL:
        return binarize(frame, mode, thresh, invert, gaussian)

    output = frame.copy()
    if roi is not None:
        sub_image = crop(frame, roi)
        if sub_image.size > 0:
            x, y, width, height = roi
            binary = binarize(sub_image, mode, thresh, invert, gaussian)
            if roi_mask is None:
                output[y : y + height, x : x + width] = binary
            else:
                region = output[y : y + height, x : x + width]
                region[roi_mask > 0] = binary[roi_mask > 0]
    return output
