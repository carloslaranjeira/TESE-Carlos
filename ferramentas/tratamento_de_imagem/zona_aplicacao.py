"""Zona de aplicação dos filtros: imagem completa ou só dentro da ROI."""
from typing import Callable
import numpy as np
from ferramentas.comum import Roi


SCOPE_FULL, SCOPE_ROI = 0, 1


def apply_to_scope(
    frame: np.ndarray,
    operation: Callable[[np.ndarray], np.ndarray],
    scope: int,
    roi: Roi | None = None,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Aplica `operation` (BGR -> BGR, mesmo tamanho) à imagem ou só à ROI."""
    if scope != SCOPE_ROI:
        return operation(frame)

    output = frame.copy()
    if roi is None:
        return output
    x, y, width, height = roi
    region = output[y : y + height, x : x + width]
    if region.size == 0:
        return output
    result = operation(region.copy())
    if roi_mask is None:
        region[:] = result
    else:
        if roi_mask.shape != region.shape[:2]:
            raise ValueError(
                "A máscara da ROI não corresponde à região selecionada."
            )
        region[roi_mask > 0] = result[roi_mask > 0]
    return output
