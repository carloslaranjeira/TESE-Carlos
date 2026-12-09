"""Etapa 4 – Registo do mapa de alturas à referência (modelo estatístico B).

Para comparar ponto a ponto com a média das peças boas, a peça medida tem de
estar no mesmo referencial. Para um mapa de alturas (vista única, peça
apoiada numa base) o registo faz-se em três passos:

1. **Pose inicial (opcional)**: a matriz afim 2×3 dada pelo algoritmo
   existente de deteção do objeto (posição e ângulo da peça na imagem).
2. **Nivelamento**: plano robusto da peça e da referência (módulo
   ``ajuste_plano``); a diferença de inclinação é retirada às alturas. É a
   aproximação de ângulo pequeno (correção vertical): o erro em altura é
   d·(1 − cos θ), desprezável para inclinações de poucos graus.
3. **Translação**: estimativa grosseira por correlação de fase [KH]
   (cv2.phaseCorrelate, janela de Hann) e refinamento subpíxel por
   Gauss-Newton sobre as alturas [LK], com os pesos robustos do programa
   (Huber → Tukey, ``_irls_weights`` dos mínimos quadrados) para que um
   defeito não puxe o registo. O pico subpíxel do phaseCorrelate sozinho fica
   enviesado para 0 em superfícies suaves (pico largo).

Fundamentação
-------------
[KH]  C. D. Kuglin, D. C. Hines, «The phase correlation image alignment
      method», *Proc. IEEE Int. Conf. Cybernetics and Society*, 1975.
[LK]  B. D. Lucas, T. Kanade, «An iterative image registration technique with
      an application to stereo vision», *Proc. IJCAI*, 1981 (Gauss-Newton
      sobre a diferença entre os dois mapas).
[MVAA] C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
      Applications*, 2.ª ed., 2018, 3.8.1 (pesos IRLS de Huber e Tukey).
[KW]  H. Knutsson, C.-F. Westin, «Normalized and differential convolution»,
      *Proc. IEEE CVPR*, 1993 (interpolação dos mapas com pontos inválidos).

Limitação conhecida: a correlação de fase só corrige translação. Rotações no
plano têm de vir da pose inicial (passo 1).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import Plane, fit_plane
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.preprocessamento import gaussian_smoothing

# Fração mínima de peso válido para um píxel interpolado continuar válido.
MIN_VALID_WEIGHT = 0.99
# Refinamento de Gauss-Newton da translação: iterações máximas e paragem
# quando a correção fica abaixo disto (px).
SHIFT_ITERATIONS = 20
SHIFT_TOLERANCE = 0.001
# Margem (px) da borda ignorada no refinamento (dados que entram/saem).
SHIFT_BORDER = 3
# Passo máximo de uma iteração (px) e pirâmide de suavização (σ em px, do
# mais grosseiro ao original = 0).
SHIFT_MAX_STEP = 2.0
SHIFT_LEVELS = (4.0, 1.5, 0.0)


@dataclass
class Registration:
    """Resultado do registo de uma peça à referência."""

    aligned: HeightMap         # mapa da peça no referencial da referência
    shift_px: tuple[float, float]  # translação aplicada (colunas, linhas)
    tilt_degrees: float        # inclinação corrigida (graus)
    plane: Plane               # plano robusto da peça antes do nivelamento


def warp(height_map: HeightMap, matrix: np.ndarray) -> HeightMap:
    """Aplica uma transformação afim 2×3 (píxeis) ao mapa, por interpolação
    bilinear normalizada [KW]: os pontos inválidos não contaminam os vizinhos."""
    rows, cols = height_map.shape
    valid = height_map.valid.astype(np.float32)
    values = np.where(height_map.valid, height_map.z, 0.0).astype(np.float32)
    flags = cv2.INTER_LINEAR
    border = cv2.BORDER_CONSTANT
    numerator = cv2.warpAffine(values, matrix, (cols, rows), flags=flags, borderMode=border, borderValue=0)
    weight = cv2.warpAffine(valid, matrix, (cols, rows), flags=flags, borderMode=border, borderValue=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = numerator / weight
    z[weight < MIN_VALID_WEIGHT] = np.nan
    return height_map.copy(z.astype(np.float32))


def level_to(height_map: HeightMap, plane: Plane, reference_plane: Plane) -> HeightMap:
    """Retira a diferença de inclinação entre o plano da peça e o da
    referência (correção vertical, ângulo pequeno)."""
    x, y = height_map.coordinates()
    correction = reference_plane.height_at(x, y) - plane.height_at(x, y)
    return height_map.copy((height_map.z + correction).astype(np.float32))


def _filled(z: np.ndarray) -> np.ndarray:
    """Mapa sem NaN e com média 0 para a correlação de fase: os NaN passam a
    0 depois de retirar a média dos válidos. Sem retirar a média, o degrau
    de alguns mm entre a peça e o 0 fora da janela de Hann domina o
    espetro e a translação sai errada."""
    valid = np.isfinite(z)
    mean = float(np.mean(z[valid])) if valid.any() else 0.0
    return np.where(valid, z - mean, 0.0).astype(np.float32)


def _coarse_shift(reference_z: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Translação grosseira por correlação de fase [KH], janela de Hann."""
    window = cv2.createHanningWindow(reference_z.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(_filled(reference_z), _filled(z), window)
    return float(sx), float(sy)


def _shift_matrix(shift: np.ndarray) -> np.ndarray:
    """Matriz que põe em cada píxel x o valor do mapa em x + shift."""
    return np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])


def _refine_shift(reference_z: np.ndarray, source: HeightMap, shift: np.ndarray) -> tuple[np.ndarray, float]:
    """Gauss-Newton robusto [LK] a partir de `shift`. Devolve (translação,
    σ robusto do resíduo final)."""
    border = np.zeros(reference_z.shape, bool)
    border[SHIFT_BORDER:-SHIFT_BORDER, SHIFT_BORDER:-SHIFT_BORDER] = True
    shift = shift.astype(np.float64).copy()
    scale = float("inf")
    for iteration in range(SHIFT_ITERATIONS):
        moved = warp(source, _shift_matrix(shift)).z.astype(np.float64)
        gy, gx = np.gradient(moved)
        residual = moved - reference_z
        use = border & np.isfinite(residual) & np.isfinite(gx) & np.isfinite(gy)
        if np.count_nonzero(use) < 10:
            return shift, float("inf")
        r, jx, jy = residual[use], gx[use], gy[use]
        r = r - np.median(r)   # desnível vertical que sobre do nivelamento
        scale = least_squares._robust_scale(r)
        weights = least_squares._irls_weights(r, min(iteration, 1))
        a = np.array([[np.sum(weights * jx * jx), np.sum(weights * jx * jy)],
                      [np.sum(weights * jx * jy), np.sum(weights * jy * jy)]])
        b = -np.array([np.sum(weights * jx * r), np.sum(weights * jy * r)])
        try:
            step = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            break
        norm = np.hypot(*step)
        if norm > SHIFT_MAX_STEP:          # passo de Gauss-Newton limitado
            step *= SHIFT_MAX_STEP / norm
        shift += step
        if norm < SHIFT_TOLERANCE:
            break
    return shift, scale


def estimate_shift(reference_z: np.ndarray, z: np.ndarray, dx: float = 1.0,
                   dy: float = 1.0) -> tuple[float, float]:
    """Translação t (colunas, linhas) tal que z(x + t) ≈ reference_z(x).

    Gauss-Newton robusto [LK]: r = z(x + t) − ref(x), J = ∇z(x + t),
    Δt = −(JᵀWJ)⁻¹JᵀWr, com W os pesos IRLS do programa (Huber na 1.ª
    iteração, Tukey nas seguintes), em pirâmide de suavização (SHIFT_LEVELS)
    para alargar a zona de convergência. Parte de dois valores iniciais — 0
    (a pose inicial já pôs a peça no sítio) e a correlação de fase [KH] — e
    fica com o de menor resíduo: a correlação de fase sozinha falha quando
    um defeito com arestas vivas domina o espetro de uma superfície suave."""
    source = HeightMap(z, dx, dy)
    best, best_scale = np.zeros(2), float("inf")
    for start in (np.zeros(2), np.array(_coarse_shift(reference_z, z))):
        shift = start
        for sigma in SHIFT_LEVELS:
            if sigma > 0:
                ref_level = gaussian_smoothing(HeightMap(reference_z, dx, dy), sigma).z
                src_level = gaussian_smoothing(source, sigma)
            else:
                ref_level, src_level = reference_z, source
            shift, scale = _refine_shift(ref_level, src_level, shift)
        if scale < best_scale:
            best, best_scale = shift, scale
    return float(best[0]), float(best[1])


def align_to_reference(
    height_map: HeightMap,
    reference_z: np.ndarray,
    reference_plane: Plane,
    initial_matrix: np.ndarray | None = None,
    level: bool = True,
    translate: bool = True,
) -> Registration:
    """Regista a peça à referência (média das peças boas): pose inicial,
    nivelamento e translação subpíxel."""
    if height_map.shape != reference_z.shape:
        raise ValueError(
            f"O mapa da peça ({height_map.shape}) e a referência ({reference_z.shape}) "
            "têm de ter o mesmo tamanho.")
    current = warp(height_map, initial_matrix) if initial_matrix is not None else height_map
    plane = fit_plane(current.points())
    tilt = 0.0
    if level:
        current = level_to(current, plane, reference_plane)
        tilt = float(np.degrees(np.arccos(np.clip(plane.normal @ reference_plane.normal, -1.0, 1.0))))
    shift = (0.0, 0.0)
    if translate:
        shift = estimate_shift(reference_z, current.z, current.dx, current.dy)
        current = warp(current, _shift_matrix(np.array(shift)))
    return Registration(current, shift, tilt, plane)
