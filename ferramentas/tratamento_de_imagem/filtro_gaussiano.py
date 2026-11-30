"""Filtro gaussiano.

Referência: convolução com a máscara gaussiana discreta (cv2.GaussianBlur,
documentação "Smoothing Images" do OpenCV).
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Filtro gaussiano
# ---------------------------------------------------------------------------
def gaussian_filter(
    image: np.ndarray, kernel_size: int, sigma: float = 0.0
) -> np.ndarray:
    """Suavização gaussiana. sigma = 0 -> calculado a partir do kernel."""
    size = max(1, int(kernel_size)) | 1  # o kernel tem de ser ímpar
    return cv2.GaussianBlur(image, (size, size), sigma)
