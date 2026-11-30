"""Ajuste de saturação.

Referência: R. C. Gonzalez e R. E. Woods, "Digital Image Processing",
cap. 6 (modelo de cor HSV; cv2.cvtColor).
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Saturação (modelo HSV; Gonzalez e Woods, cap. 6 "Color Image Processing")
# ---------------------------------------------------------------------------
def adjust_saturation(image: np.ndarray, factor: float) -> np.ndarray:
    """Multiplica a componente S do HSV por `factor` (1 = sem alteração)."""
    if image.ndim == 2:
        return image
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    scaled = np.clip(saturation.astype(np.float32) * float(factor), 0, 255)
    merged = cv2.merge([hue, (scaled + 0.5).astype(np.uint8), value])
    return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)
