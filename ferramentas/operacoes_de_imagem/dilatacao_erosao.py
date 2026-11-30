"""ROI-aware morphological image operations."""

import cv2
import numpy as np

from ferramentas.comum import Roi

MORPH_DILATE, MORPH_ERODE = 0, 1
SCOPE_FULL, SCOPE_ROI = 0, 1


def apply_morphology(
    frame: np.ndarray,
    operation: int,
    kernel_size: int,
    iterations: int,
    scope: int = SCOPE_FULL,
    roi: Roi | None = None,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply dilation or erosion to the whole image or selected ROI."""
    if scope == SCOPE_ROI and roi is None:
        return frame.copy()

    output = frame.copy()
    if scope == SCOPE_ROI:
        x, y, width, height = roi
        region = output[y : y + height, x : x + width]
    else:
        region = output

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    apply_operation = cv2.dilate if operation == MORPH_DILATE else cv2.erode
    result = apply_operation(gray, kernel, iterations=iterations)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    if scope == SCOPE_ROI and roi_mask is not None:
        if roi_mask.shape != region.shape[:2]:
            raise ValueError("A máscara da ROI não corresponde à região selecionada.")
        region[roi_mask > 0] = result_bgr[roi_mask > 0]
    else:
        region[:] = result_bgr
    return output
