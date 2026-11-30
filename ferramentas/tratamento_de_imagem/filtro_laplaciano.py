"""Filtro Laplaciano (realce ou arestas).

Referência: Gonzalez e Woods, cap. 3, "Sharpening Spatial Filters"
(g = f - c·∇²f; cv2.Laplacian).
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Filtro Laplaciano (Gonzalez e Woods, cap. 3 "Sharpening Spatial Filters")
# ---------------------------------------------------------------------------
LAPLACIAN_SHARPEN, LAPLACIAN_EDGES = 0, 1


def laplacian_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    strength: float = 1.0,
    mode: int = LAPLACIAN_SHARPEN,
) -> np.ndarray:
    """Segunda derivada isotrópica ∇²f = ∂²f/∂x² + ∂²f/∂y².

    Realce:  g = f - c·∇²f   (máscara com centro negativo, como em OpenCV)
    Arestas: |c·∇²f| escalado para 8 bits.
    """
    size = min(max(1, int(kernel_size)) | 1, 31)
    laplacian = cv2.Laplacian(image.astype(np.float32), cv2.CV_32F, ksize=size)
    # normaliza para que a máscara tenha centro -4 (a clássica de Gonzalez e
    # Woods) e `strength` tenha o mesmo efeito em todos os tamanhos
    impulse = np.zeros((2 * size + 3, 2 * size + 3), np.float32)
    impulse[size + 1, size + 1] = 1.0
    center = -float(cv2.Laplacian(impulse, cv2.CV_32F, ksize=size)[size + 1, size + 1])
    if center > 0:
        laplacian *= 4.0 / center
    if mode == LAPLACIAN_EDGES:
        return np.clip(np.abs(laplacian) * float(strength) + 0.5, 0, 255).astype(
            np.uint8
        )
    sharpened = image.astype(np.float32) - float(strength) * laplacian
    return np.clip(sharpened + 0.5, 0, 255).astype(np.uint8)
