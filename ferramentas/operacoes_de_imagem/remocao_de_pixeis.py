"""Pixel and connected-component removal operations."""

import cv2
import numpy as np

from ferramentas.comum import Roi
from ferramentas.operacoes_de_imagem.binarizacao import SCOPE_ROI

REMOVE_BELOW, REMOVE_ABOVE = 0, 1
REMOVE_BLACK, REMOVE_WHITE = 0, 1


def remove_pixels_in_range(
    frame: np.ndarray,
    low: int,
    high: int,
    scope: int,
    roi: Roi | None = None,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Remove (põe a preto) os píxeis com intensidade entre `low` e `high`
    (inclusive, 0–255)."""
    output = frame.copy()
    if scope == SCOPE_ROI:
        if roi is None:
            return output
        x, y, width, height = roi
        region = output[y : y + height, x : x + width]
    else:
        region = output

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    low, high = sorted((int(low), int(high)))
    remove = (gray >= low) & (gray <= high)
    if roi_mask is not None and scope == SCOPE_ROI:
        remove &= roi_mask > 0
    region[remove] = 0
    return output


def range_from_direction(threshold: int, direction: int) -> tuple[int, int]:
    """Formato antigo (limiar + abaixo/acima) -> intervalo [mínimo, máximo]."""
    threshold = int(threshold)
    if direction == REMOVE_BELOW:
        return 0, max(threshold - 1, 0)
    return min(threshold + 1, 255), 255


def remove_components_by_area(
    frame: np.ndarray,
    area_threshold: int,
    direction: int,
    color: int,
    scope: int,
    roi: Roi | None = None,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Remove black or white connected regions based on area."""
    if scope == SCOPE_ROI and roi is None:
        return frame.copy()

    output = frame.copy()
    if scope == SCOPE_ROI:
        x, y, width, height = roi
        region = output[y : y + height, x : x + width]
    else:
        region = output

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    threshold_type = (
        cv2.THRESH_BINARY_INV if color == REMOVE_BLACK else cv2.THRESH_BINARY
    )
    _, binary = cv2.threshold(gray, 127, 255, threshold_type)
    if roi_mask is not None and scope == SCOPE_ROI:
        binary = cv2.bitwise_and(binary, roi_mask)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    replacement = 255 if color == REMOVE_BLACK else 0
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        should_remove = (
            area < area_threshold
            if direction == REMOVE_BELOW
            else area > area_threshold
        )
        if should_remove:
            region[labels == label] = replacement
    return output
