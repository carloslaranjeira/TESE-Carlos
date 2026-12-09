"""Filtro bilateral.

Referência: C. Tomasi e R. Manduchi, "Bilateral Filtering for Gray and
Color Images", Proc. IEEE ICCV, 1998, pp. 839-846.

Aceita dois tipos de imagem:
* imagens de 8 bits (cinzento ou BGR): semelhança de cor em CIELab, como
  recomenda o artigo; devolve BGR de 8 bits;
* mapas float de um canal (ex.: mapa de alturas em mm, deteção de defeitos
  3D): semelhança medida na própria grandeza (σr nas mesmas unidades, ex.:
  mm), sem conversões nem arredondamentos; os NaN (pontos sem medição) têm
  peso 0 e continuam NaN. Devolve float32.
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Filtro bilateral (Tomasi & Manduchi, 1998)
# ---------------------------------------------------------------------------
def _bilateral_sums(values, features, radius, sigma_space, sigma_range, valid=None):
    """Somas do filtro bilateral não iterativo.

        h(x) = k(x)^-1 * soma_ξ f(ξ) c(ξ, x) s(f(ξ), f(x))
        c = exp(-|ξ - x|² / (2 σd²))        (proximidade espacial)
        s = exp(-|g(ξ) - g(x)|² / (2 σr²))  (semelhança em `features`)

    `values` (H, W, C) são os valores filtrados e `features` (H, W, K) os
    usados na semelhança. A janela é circular, de raio `radius`. Os pesos
    entre dois píxeis são simétricos, por isso cada par é calculado uma só
    vez. `valid` (H, W): píxeis sem medição não contam (peso 0).
    Devolve (numerador, denominador).
    """
    height, width = values.shape[:2]
    if valid is None:
        numerator = values.copy()  # o próprio píxel tem peso 1
        denominator = np.ones((height, width), dtype=np.float32)
    else:
        numerator = values * valid[..., None]
        denominator = valid.astype(np.float32)
    space_factor = -0.5 / (sigma_space * sigma_space)
    range_factor = -0.5 / (sigma_range * sigma_range)

    for dy in range(0, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx <= 0:
                continue  # metade da janela; a outra metade é simétrica
            squared_distance = dx * dx + dy * dy
            if squared_distance > radius * radius:
                continue
            if dy >= height or abs(dx) >= width:
                continue
            rows_p, rows_q = slice(0, height - dy), slice(dy, height)
            if dx >= 0:
                cols_p, cols_q = slice(0, width - dx), slice(dx, width)
            else:
                cols_p, cols_q = slice(-dx, width), slice(0, width + dx)

            difference = features[rows_p, cols_p] - features[rows_q, cols_q]
            color_distance = np.einsum("ijk,ijk->ij", difference, difference)
            weight = np.exp(
                space_factor * squared_distance + range_factor * color_distance
            )
            if valid is not None:
                weight = weight * valid[rows_p, cols_p] * valid[rows_q, cols_q]
            numerator[rows_p, cols_p] += weight[..., None] * values[rows_q, cols_q]
            denominator[rows_p, cols_p] += weight
            numerator[rows_q, cols_q] += weight[..., None] * values[rows_p, cols_p]
            denominator[rows_q, cols_q] += weight
    return numerator, denominator


def bilateral_filter(
    image: np.ndarray,
    radius: int,
    sigma_space: float,
    sigma_range: float,
) -> np.ndarray:
    """Filtro bilateral não iterativo (ver _bilateral_sums).

    Imagens de 8 bits: semelhança de cor em CIELab (σr em unidades de Lab),
    resultado BGR de 8 bits. Mapas float de um canal: semelhança na própria
    grandeza (σr nas unidades do mapa), NaN = sem medição, resultado float32.
    """
    radius = max(1, int(radius))
    sigma_space = max(float(sigma_space), 1e-3)
    if image.ndim == 2 and np.issubdtype(image.dtype, np.floating):
        sigma_range = max(float(sigma_range), 1e-12)
        valid = np.isfinite(image)
        values = np.where(valid, image, 0.0).astype(np.float32)[..., None]
        numerator, denominator = _bilateral_sums(
            values, values, radius, sigma_space, sigma_range,
            valid.astype(np.float32))
        with np.errstate(invalid="ignore", divide="ignore"):
            result = numerator[..., 0] / denominator
        result[~valid] = np.nan
        return result.astype(np.float32)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    sigma_range = max(float(sigma_range), 1e-3)
    values = image.astype(np.float32)
    lab = cv2.cvtColor(values / 255.0, cv2.COLOR_BGR2LAB)
    numerator, denominator = _bilateral_sums(values, lab, radius, sigma_space, sigma_range)
    result = numerator / denominator[..., None]
    return np.clip(result + 0.5, 0, 255).astype(np.uint8)
