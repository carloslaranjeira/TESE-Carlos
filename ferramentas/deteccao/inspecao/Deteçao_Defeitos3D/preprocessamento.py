"""Etapa 3 – Pré-processamento do mapa de alturas.

Objetivo: limpar os dados sem apagar os defeitos. Cada filtro deve ser
validado contra o defeito mínimo da especificação (etapa 0), e o σ do sensor
usado na etapa 6 tem de ser medido com o MESMO pré-processamento.

Fundamentação
-------------
[Tukey]  J. W. Tukey, *Exploratory Data Analysis*, Addison-Wesley, 1977
         (filtro de mediana: um ponto isolado não altera a mediana local).
[KW]     H. Knutsson, C.-F. Westin, «Normalized and differential
         convolution», *Proc. IEEE CVPR*, 1993 (convolução normalizada: os
         pontos sem medição têm peso 0 e não «puxam» os vizinhos para 0).
[TM]     C. Tomasi, R. Manduchi, «Bilateral filtering for gray and color
         images», *Proc. IEEE ICCV*, 1998 (suaviza preservando arestas: σr em
         mm decide que diferença de altura ainda é «a mesma superfície»).
[FB]     M. A. Fischler, R. C. Bolles, «Random Sample Consensus», *Comm. ACM*
         24(6), 1981 (plano da base/tapete).
[HALCON] ``median_image`` (remoção de picos), ``smooth_object_model_3d``.
[MVAA]   C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
         Applications*, 2.ª ed., Wiley-VCH, 2018, 3.6 (abertura
         morfológica: apaga as estruturas onde o elemento estruturante não
         cabe e mantém as outras com a forma original).

Ferramentas do programa chamadas (sem reescrever): ``gaussian_filter``
(cv2.GaussianBlur, aceita float32), ``bilateral_filter`` (com mapas float em
mm e NaN), ``fit_plane_ransac`` (plano dominante de uma nuvem 3D) e
``apply_morphology`` (erosão/dilatação, para a abertura dos picos).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ferramentas.medicoes.ajuste_de_contorno.ransac import fit_plane_ransac
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares
from ferramentas.operacoes_de_imagem.dilatacao_erosao import (
    MORPH_DILATE, MORPH_ERODE, apply_morphology,
)
from ferramentas.tratamento_de_imagem.filtro_bilateral import bilateral_filter
from ferramentas.tratamento_de_imagem.filtro_gaussiano import gaussian_filter
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap

# ---------------------------------------------------------------------------
# Parâmetros (escolha nossa; ajustar ao sensor e ao defeito mínimo)
# ---------------------------------------------------------------------------
# Janela da mediana local usada para detetar picos e píxeis mistos (ímpar).
SPIKE_WINDOW = 5
# Um ponto que se afasta da mediana local mais do que isto (mm) é um pico
# (reflexo, píxel misto numa aresta) e passa a inválido. Deve ser MAIOR do
# que a profundidade dos defeitos que interessam, senão apagam-se defeitos.
SPIKE_MAX_JUMP = 0.5
# Só são picos os pontos acima do salto que formam estruturas FINAS (onde um
# quadrado deste lado, em células, não cabe): reflexos e píxeis mistos ao
# longo das arestas. Um grupo maior (o fundo e as paredes de um corte, um
# furo) é superfície medida e fica. 1 = comportamento antigo (apaga todos).
SPIKE_KEEP_SIZE = 3
# Separação peça/base: a base é procurada numa faixa junto à borda do mapa
# (fração da largura/altura), onde se vê o tapete ou a mesa à volta da peça.
BACKGROUND_BORDER = 0.1
BACKGROUND_RANSAC_ITERATIONS = 1000
# Margem automática acima da base: este número de σ do ruído da PRÓPRIA base
# (a base pode ser muito mais ruidosa do que a peça, ex.: espuma preta).
BACKGROUND_MARGIN_SIGMAS = 4.0


def remove_out_of_range(height_map: HeightMap, z_min: float | None = None,
                        z_max: float | None = None) -> HeightMap:
    """Pontos fora do alcance de medição do sensor → inválidos (NaN)."""
    z = height_map.z.copy()
    if z_min is not None:
        z[z < z_min] = np.nan
    if z_max is not None:
        z[z > z_max] = np.nan
    return height_map.copy(z)


def _local_median(z: np.ndarray, window: int) -> np.ndarray:
    """Mediana local de um mapa com NaN (os NaN são preenchidos com a
    mediana global antes do filtro; o resultado só é usado nos válidos)."""
    valid = np.isfinite(z)
    filled = np.where(valid, z, np.nanmedian(z) if valid.any() else 0.0)
    return ndimage.median_filter(filled, size=int(window) | 1, mode="nearest")


def remove_spikes(height_map: HeightMap, max_jump: float = SPIKE_MAX_JUMP,
                  window: int = SPIKE_WINDOW,
                  keep_size: int = SPIKE_KEEP_SIZE) -> HeightMap:
    """Picos isolados e píxeis mistos nas arestas → inválidos (NaN) [Tukey,
    HALCON median_image]: |z − mediana local| > `max_jump` (mm), MENOS os
    que sobrevivem à abertura com um quadrado `keep_size` × `keep_size`
    [MVAA 3.6] — grupos compactos de pontos fora da mediana são superfície
    real (um corte ou furo mais estreito do que a janela), não picos."""
    z = height_map.z.copy()
    median = _local_median(z, window)
    with np.errstate(invalid="ignore"):
        outlier = np.abs(z - median) > max_jump
    if keep_size > 1 and outlier.any():
        image = np.repeat((outlier.astype(np.uint8) * 255)[..., None], 3, axis=2)
        image = apply_morphology(image, MORPH_ERODE, int(keep_size), 1)
        image = apply_morphology(image, MORPH_DILATE, int(keep_size), 1)
        outlier &= image[..., 0] == 0
    z[outlier] = np.nan
    return height_map.copy(z)


def median_smoothing(height_map: HeightMap, window: int = 3) -> HeightMap:
    """Filtro de mediana do mapa (preserva arestas) [Tukey]; os inválidos
    continuam inválidos."""
    valid = height_map.valid
    smooth = _local_median(height_map.z, window).astype(np.float32)
    smooth[~valid] = np.nan
    return height_map.copy(smooth)


def gaussian_smoothing(height_map: HeightMap, sigma_px: float) -> HeightMap:
    """Suavização gaussiana por convolução normalizada [KW], com o filtro
    gaussiano do programa: G*(z·v) / G*v, v = 1 nos válidos e 0 nos NaN."""
    if sigma_px <= 0:
        return height_map.copy()
    valid = height_map.valid
    weights = valid.astype(np.float32)
    values = np.where(valid, height_map.z, 0.0).astype(np.float32)
    size = 2 * int(np.ceil(3.0 * sigma_px)) + 1
    numerator = gaussian_filter(values, size, sigma_px)
    denominator = gaussian_filter(weights, size, sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = numerator / denominator
    smooth[~valid] = np.nan
    return height_map.copy(smooth.astype(np.float32))


def bilateral_smoothing(height_map: HeightMap, radius: int, sigma_space: float,
                        sigma_range_mm: float) -> HeightMap:
    """Filtro bilateral do programa sobre as alturas [TM]: suaviza o ruído
    mas não arredonda degraus maiores do que ~2·σr (mm); NaN fica NaN."""
    return height_map.copy(bilateral_filter(height_map.z, radius, sigma_space, sigma_range_mm))


def remove_background(height_map: HeightMap, threshold: float, margin: float | None,
                      search: np.ndarray | None = None) -> tuple[HeightMap, np.ndarray | None]:
    """Separa a peça da base: plano dominante por RANSAC [FB] (inliers a
    menos de `threshold` mm) nos pontos de `search` — por omissão uma faixa
    junto à borda do mapa — e os pontos a menos de `margin` mm acima desse
    plano (ou abaixo dele) passam a inválidos. `margin` = None: 4σ do ruído
    da base, com σ o desvio robusto [MVAA 3.8.1] dos resíduos dos inliers.
    Devolve (mapa, base), com base = [cx, cy, cz, nx, ny, nz] do plano —
    None se não for encontrada."""
    if search is None:
        rows, cols = height_map.shape
        br, bc = max(1, int(rows * BACKGROUND_BORDER)), max(1, int(cols * BACKGROUND_BORDER))
        search = np.ones(height_map.shape, bool)
        search[br:rows - br, bc:cols - bc] = False
    points = height_map.points(search)
    found = fit_plane_ransac(points, iterations=BACKGROUND_RANSAC_ITERATIONS,
                             threshold=threshold, min_inliers=max(3, len(points) // 10))
    if found is None:
        return height_map.copy(), None
    center, normal, inliers = found
    if margin is None:
        residuals = (points[inliers] - center) @ normal
        margin = BACKGROUND_MARGIN_SIGMAS * least_squares._robust_scale(residuals)
    x, y = height_map.coordinates()
    distance = ((x - center[0]) * normal[0] + (y - center[1]) * normal[1]
                + (height_map.z - center[2]) * normal[2])
    z = height_map.z.copy()
    with np.errstate(invalid="ignore"):
        z[distance < margin] = np.nan
    base = np.concatenate((center, normal))
    result = height_map.copy(z)
    result.metadata["base"] = base        # para medir alturas acima da base
    return result, base
