"""Visualização do resultado: mapa de desvio em cores com os defeitos.

Escala divergente centrada em 0: azul = material a menos, vermelho =
material a mais, branco = dentro do ruído; cinzento = sem dados. A escala
satura em ±`limit_z` desvios-padrão.
"""
from __future__ import annotations

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.caracterizacao import Defect
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.decisao import STATE_NOK, STATE_OK

INVALID_COLOR = (150, 150, 150)          # BGR
STATE_COLORS = {STATE_OK: (0, 170, 0), STATE_NOK: (30, 30, 220)}
REVIEW_COLOR = (0, 160, 230)


def deviation_image(z: np.ndarray, limit_z: float = 10.0) -> np.ndarray:
    """Imagem BGR do mapa z (azul ← 0 → vermelho)."""
    t = np.clip(np.nan_to_num(z, nan=0.0) / limit_z, -1.0, 1.0)
    image = np.empty(z.shape + (3,), np.float32)
    negative = t < 0
    a = np.abs(t)
    # Branco → azul (negativos) e branco → vermelho (positivos), em BGR.
    image[..., 0] = np.where(negative, 1.0, 1.0 - a)
    image[..., 1] = 1.0 - a
    image[..., 2] = np.where(negative, 1.0 - a, 1.0)
    image = (image * 255).astype(np.uint8)
    image[~np.isfinite(z)] = INVALID_COLOR
    return image


def render_result(z: np.ndarray, defects: list[Defect], state: str,
                  limit_z: float = 10.0, scale: int = 2) -> np.ndarray:
    """Mapa de desvio ampliado, com o contorno e o número de cada defeito e
    o estado da peça no canto."""
    image = deviation_image(z, limit_z)
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for defect in defects:
        contour = (np.asarray(defect.contour, np.float32) * scale).astype(np.int32)
        cv2.polylines(image, [contour.reshape(-1, 1, 2)], True, (0, 0, 0), 1, cv2.LINE_AA)
        x, y = contour[:, 0].max() + 3, contour[:, 1].min() + 10
        cv2.putText(image, str(defect.index), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)
    color = STATE_COLORS.get(state, REVIEW_COLOR)
    cv2.rectangle(image, (4, 4), (110, 30), color, -1)
    cv2.putText(image, state, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def height_map_image(z: np.ndarray) -> np.ndarray:
    """Imagem BGR do mapa de alturas (escala JET entre os percentis 1 e 99
    das alturas válidas, para um pico isolado não achatar o resto); os
    pontos sem medição ficam a cinzento."""
    valid = np.isfinite(z)
    image = np.full(z.shape + (3,), INVALID_COLOR, np.uint8)
    if not valid.any():
        return image
    low, high = np.percentile(z[valid], (1.0, 99.0))
    span = max(float(high - low), 1e-9)
    index = np.clip((np.nan_to_num(z, nan=low) - low) / span * 255.0, 0, 255).astype(np.uint8)
    colors = cv2.applyColorMap(index, cv2.COLORMAP_JET)
    image[valid] = colors[valid]
    return image
