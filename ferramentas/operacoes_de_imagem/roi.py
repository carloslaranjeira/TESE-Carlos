"""Operações da subaba ROI."""

import numpy as np

from ferramentas.comum import Roi


def crop(frame: np.ndarray, roi: Roi) -> np.ndarray:
    """Recorta a ROI de uma imagem (devolve uma vista, sem copiar)."""
    x, y, width, height = roi
    return frame[y : y + height, x : x + width]
