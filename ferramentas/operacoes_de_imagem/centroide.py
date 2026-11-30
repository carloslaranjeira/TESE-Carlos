"""Deteção automática do centroide para objetos sólidos ou contornos circulares."""

import cv2
import numpy as np

from ferramentas.comum import Point

MIN_AREA_FRACTION = 0.0005

# ---------- orientação (ROI adaptativa que acompanha a rotação) ----------
# Abaixo destes valores a orientação não se consegue saber pela forma:
# ISOTROPY_LIMIT: (λ1 − λ2) / (λ1 + λ2) dos momentos de 2.ª ordem (0 = disco,
# quadrado, roda dentada...: o eixo principal não existe);
# SKEW_LIMIT: assimetria ao longo do eixo (0 = peça simétrica: não se sabe
# para que lado aponta, há ambiguidade de 180°).
ISOTROPY_LIMIT = 0.05
SKEW_LIMIT = 0.05


def _object_contour(frame: np.ndarray):
    """Contorno do objeto principal (Otsu, fecho morfológico e o maior
    contorno externo)."""
    if frame is None or frame.size == 0:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    size = max(15, (min(frame.shape[:2]) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < max(MIN_AREA_FRACTION * frame.shape[0] * frame.shape[1], 1):
        return None
    return contour


def object_orientation(contour: np.ndarray, shape: tuple[int, int]) -> tuple[float | None, bool]:
    """Ângulo do eixo principal do objeto, em graus (positivo = sentido
    anti-horário no ecrã, como o Phi das ROIs), e se tem ambiguidade de 180°.

    Eixo principal pelos momentos centrais de 2.ª ordem:
    θ = ½·atan2(2·μ11, μ20 − μ02). O sentido (θ ou θ + 180°) é o lado para
    onde a massa está deslocada (momento de 3.ª ordem ao longo do eixo).
    Devolve (None, False) quando a forma não tem eixo principal (disco...).
    """
    mask = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None, False
    if len(xs) > 200_000:      # chega uma amostra para os momentos
        step = len(xs) // 200_000 + 1
        xs, ys = xs[::step], ys[::step]
    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    mu20, mu02, mu11 = float(np.mean(x * x)), float(np.mean(y * y)), float(np.mean(x * y))
    spread = np.hypot(mu20 - mu02, 2 * mu11)
    if spread / max(mu20 + mu02, 1e-12) < ISOTROPY_LIMIT:
        return None, False
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)     # imagem: y para baixo
    u = x * np.cos(theta) + y * np.sin(theta)
    sigma = float(np.sqrt(np.mean(u * u)))
    skew = float(np.mean(u ** 3)) / max(sigma ** 3, 1e-12)
    ambiguous = abs(skew) < SKEW_LIMIT
    if not ambiguous and skew < 0:
        theta += np.pi
    phi = -np.degrees(theta)        # ecrã: anti-horário positivo
    phi = (phi + 180.0) % 360.0 - 180.0
    return float(phi), ambiguous


def detect_object_pose(frame: np.ndarray) -> tuple[Point, int, float | None, bool] | None:
    """((x, y), área, ângulo em graus ou None, ambiguidade de 180°).

    O centro é o do círculo mínimo envolvente, que acompanha a peça quando
    ela roda."""
    contour = _object_contour(frame)
    if contour is None:
        return None
    (x, y), _radius = cv2.minEnclosingCircle(contour)
    phi, ambiguous = object_orientation(contour, frame.shape)
    return (float(x), float(y)), int(cv2.contourArea(contour)), phi, ambiguous
