"""Etapa 6 – Mapa de desvio e mapa normalizado z = d/σ.

Para cada píxel calcula-se o desvio d (mm) em relação ao modelo de
normalidade (etapa 5):

* modelo A (plano): distância ortogonal assinada ao plano robusto da peça;
* modelo B (estatístico): d = h − μ, depois do registo (etapa 4).

O sinal é geometria, não classificação: d > 0 é material a mais (acima da
superfície boa), d < 0 é material a menos. A seguir divide-se pelo ruído
esperado, z = d/σ, o que torna o mapa comparável entre sensores e entre zonas
da peça (z = 5 significa «cinco vezes o ruído»).

Saem também os dados que a caracterização (etapa 8) precisa: o fator de
área (1/cos θ da superfície de referência) e a incerteza da referência.

Mapa para o passo de saída (``anomaly_grid``): média local do desvio COM
SINAL numa janela de 3 × 3 células (0,75 mm com a grelha de 0,25 mm),
dividida por σ. Num defeito pouco fundo os desvios têm o mesmo sinal e a
média mantém-nos, enquanto o ruído (sinal aleatório) desce ≈ √9 = 3 vezes.
A janela de 5 × 5 diluía os furos pequenos (no cable_gland completo, com
223 peças boas: I-AUROC 0,708 → 0,752 com 3 × 3, AUPRO igual). As células sem medição (NaN) não entram: média por
convolução normalizada [KW] (soma dos valores ÷ soma dos pesos válidos).
Com o modelo D, junta-se o canal de forma (ângulo entre normais finas /
σ_ângulo, ``modelo_pose_livre``), com média local de 5 × 5 (o ângulo é
mais ruidoso do que o desvio): fica o maior dos dois. O canal de forma é 0 na faixa junto à borda da peça com a largura do
raio das normais finas (SHAPE_RADIUS_MM = 0,75 mm = 3 células): aí a
vizinhança da PCA fica cortada pela borda e a normal sai enviesada [HOPPE],
o que dava picos de 6–8 σ em todas as peças boas. Faixa = erosão das
células medidas com um quadrado de 2·3 + 1 células (operação de erosão do
programa). O canal de desvio mantém a borda (lá estão defeitos reais). Só para o mapa na imagem (visualização e AUPRO); a segmentação e a
decisão usam o z de cada célula.

[KW] H. Knutsson, C.-F. Westin, «Normalized and Differential Convolution»,
     CVPR 1993.
[HOPPE] H. Hoppe, T. DeRose, T. Duchamp, J. McDonald, W. Stuetzle, «Surface
     reconstruction from unorganized points», SIGGRAPH 1992.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import Plane, fit_plane
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_normalidade import (
    PlaneModel, StatisticalModel,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.registo import align_to_reference
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (
    SHAPE_RADIUS_MM, FreePoseModel, free_pose_deviation,
)
from ferramentas.operacoes_de_imagem.dilatacao_erosao import MORPH_ERODE, apply_morphology


@dataclass
class DeviationMap:
    """Desvio de uma peça ao modelo de normalidade."""

    d: np.ndarray              # desvio assinado (mm); NaN = sem dados
    z: np.ndarray              # desvio normalizado d/σ
    sigma: np.ndarray          # σ usado em cada píxel (mm)
    area_factor: np.ndarray    # 1/cos θ da superfície de referência (área real)
    reference_uncertainty: np.ndarray  # u da referência em cada píxel (mm)
    height_map: HeightMap      # mapa da peça já no referencial do modelo
    model_kind: str
    registration_rms: float    # RMS robusto de d nos píxeis bons (mm)
    plane: Plane | None = None
    shift_px: tuple[float, float] = (0.0, 0.0)
    tilt_degrees: float = 0.0
    # Modelo C (aprendido): pontuação do PatchCore em «unidades de k»
    # (k_high = limiar do PatchCore). None = sem modelo C.
    z_learned: np.ndarray | None = None
    # Modelo D (pose livre): transformação 4 × 4 da peça para a referência
    # mais bem alinhada e fração dos pontos da peça com referência por baixo
    # (None nos modelos A/B: aí conta a fração de píxeis válidos do mapa).
    transform: np.ndarray | None = None
    coverage: float | None = None
    # Modelo D: incerteza-padrão (mm) que o registo dá ao desvio de cada
    # píxel (covariância da pose do ICP propagada). None nos modelos A/B.
    registration_u: np.ndarray | None = None
    # Modelo D: canal de forma, ângulo entre normais finas / σ_ângulo por
    # píxel (NaN = sem comparação). Só para o mapa de saída. None nos A/B.
    z_shape: np.ndarray | None = None
    # Modelo D: índice linear dos pontos da peça no mapa e as suas normais
    # finas (para o modelo de vistas). None nos A/B.
    point_index: np.ndarray | None = None
    fine_normals: np.ndarray | None = None
    # Modelo de vistas (N1, sobre o D): nota junta dos dois bancos, centrada
    # nas peças boas (0 = ponto típico de uma boa), em «unidades de k» (k_high
    # = a maior nota nas peças boas de calibração). None = sem N1.
    z_views: np.ndarray | None = None

    @property
    def z_combined(self) -> np.ndarray:
        """max(|z|, z_C, z_N1): o que a segmentação usa (sinal perdido)."""
        z = np.abs(np.nan_to_num(self.z, nan=0.0))
        for learned in (self.z_learned, self.z_views):
            if learned is not None:
                z = np.maximum(z, np.nan_to_num(learned, nan=0.0))
        return z


ANOMALY_WINDOW = 3            # células da média local do desvio no mapa de saída
ANOMALY_SHAPE_WINDOW = 5      # células da média local do canal de forma
ANOMALY_MIN_WEIGHT = 0.5      # fração mínima de células medidas na janela


def _local_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Média em `window` × `window` só das células medidas (convolução
    normalizada [KW]); 0 onde menos de ANOMALY_MIN_WEIGHT da janela tem
    medição e fora das células medidas."""
    values = np.asarray(values, np.float64)
    valid = np.isfinite(values)
    if window <= 1:
        return np.where(valid, values, 0.0)
    size = (int(window), int(window))
    total = cv2.boxFilter(np.where(valid, values, 0.0), -1, size, normalize=True,
                          borderType=cv2.BORDER_CONSTANT)
    weight = cv2.boxFilter(valid.astype(np.float64), -1, size, normalize=True,
                           borderType=cv2.BORDER_CONSTANT)
    mean = np.where(weight > ANOMALY_MIN_WEIGHT, total / np.maximum(weight, 1e-12), 0.0)
    return np.where(valid, mean, 0.0)


def _away_from_edge(valid: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Células medidas a mais de SHAPE_RADIUS_MM da borda (em células,
    arredondado): erosão com um quadrado de 2·n + 1 células."""
    cells = int(round(SHAPE_RADIUS_MM / min(dx, dy)))
    if cells <= 0:
        return valid
    image = cv2.cvtColor(valid.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    image = apply_morphology(image, MORPH_ERODE, 2 * cells + 1, 1)
    return image[..., 0] > 127


def anomaly_grid(deviation: "DeviationMap", window: int = ANOMALY_WINDOW,
                 shape_window: int = ANOMALY_SHAPE_WINDOW) -> np.ndarray:
    """Mapa de anomalia na grelha para o passo de saída: |média local do d
    com sinal| / σ (convolução normalizada [KW], janela `window` × `window`;
    0 fora das células medidas e onde menos de metade da janela tem
    medição). Com o canal de forma (modelo D) e o modelo C, o maior de
    todos (forma com a média local `shape_window` × `shape_window` e 0 a
    menos de SHAPE_RADIUS_MM da borda). Com o modelo de vistas (N1), só o
    z_N1: o seu primeiro banco já junta o desvio e a forma às
    características da imagem (modelo_vistas); o máximo com os canais
    geométricos voltava a trazer os picos que as peças boas têm (cable_gland,
    N1 de um só banco: I-AUROC 0,863 só com o N1, 0,793 com o máximo). O z_N1
    é centrado nas peças boas: o fundo (0) fica ao nível de uma boa."""
    if deviation.z_views is not None:
        return np.nan_to_num(np.asarray(deviation.z_views, np.float64))
    d = np.asarray(deviation.d, np.float64)
    valid = np.isfinite(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.abs(_local_mean(d, window)) / np.asarray(deviation.sigma, np.float64)
    score = np.where(valid & np.isfinite(score), score, 0.0)
    if deviation.z_shape is not None:
        inner = _away_from_edge(valid, deviation.height_map.dx, deviation.height_map.dy)
        score = np.maximum(score, np.where(inner, _local_mean(deviation.z_shape, shape_window), 0.0))
    if deviation.z_learned is not None:
        score = np.maximum(score, np.nan_to_num(np.asarray(deviation.z_learned, np.float64)))
    return score


def _robust_rms(d: np.ndarray) -> float:
    """σ robusto (mediana(|d|)/0,6745) dos desvios válidos: mede quão bem a
    peça encaixa no modelo, ignorando os defeitos."""
    values = d[np.isfinite(d)]
    return float(np.median(np.abs(values)) / 0.6745) if values.size else float("nan")


def deviation_from_plane(height_map: HeightMap, model: PlaneModel) -> DeviationMap:
    """Modelo A: distância ortogonal de cada ponto ao plano robusto da peça."""
    region = model.region if model.region is not None else np.ones(height_map.shape, bool)
    plane = fit_plane(height_map.points(region), ransac_threshold=model.ransac_threshold)
    x, y = height_map.coordinates()
    points = np.stack((x, y, height_map.z.astype(np.float64)), axis=-1)
    d = ((points - plane.center) @ plane.normal).astype(np.float32)
    d[~region] = np.nan
    # Sem σ medido do sensor, usa-se o σ robusto dos resíduos do próprio
    # plano (inclui a rugosidade da peça). Preferir sempre o σ medido.
    sigma_value = model.sigma_sensor if model.sigma_sensor else plane.sigma
    sigma = np.full(height_map.shape, sigma_value, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = d / sigma
    area_factor = np.full(height_map.shape, 1.0 / abs(plane.normal[2]), np.float32)
    reference_u = np.full(height_map.shape, plane.center_uncertainty, np.float32)
    return DeviationMap(d, z, sigma, area_factor, reference_u, height_map, model.kind,
                        _robust_rms(d), plane, (0.0, 0.0), plane.tilt_degrees)


def deviation_from_statistics(
    height_map: HeightMap,
    model: StatisticalModel,
    initial_matrix: np.ndarray | None = None,
) -> DeviationMap:
    """Modelo B: regista a peça à média μ e calcula d = h − μ, z = d/σ."""
    if height_map.dx != model.dx or height_map.dy != model.dy:
        raise ValueError("A grelha (dx, dy) da peça não é a do modelo estatístico.")
    registration = align_to_reference(height_map, model.mean, model.plane, initial_matrix)
    aligned = registration.aligned
    d = (aligned.z - model.mean).astype(np.float32)
    sigma = model.sigma.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = d / sigma
    # Fator de área a partir da inclinação local da superfície boa (μ).
    mean = np.where(np.isfinite(model.mean), model.mean, np.nanmedian(model.mean))
    gy, gx = np.gradient(mean.astype(np.float64), model.dy, model.dx)
    area_factor = np.sqrt(1.0 + gx * gx + gy * gy).astype(np.float32)
    return DeviationMap(d, z, sigma, area_factor, model.mean_uncertainty.astype(np.float32),
                        aligned, model.kind, _robust_rms(d), registration.plane,
                        registration.shift_px, registration.tilt_degrees)


def deviation_from_free_pose(height_map: HeightMap, model: FreePoseModel) -> DeviationMap:
    """Modelo D: desvio de cada ponto da peça às peças boas mais bem
    alinhadas em 6 graus de liberdade (ver modelo_pose_livre). O mapa fica
    na grelha da própria peça (não é reamostrado)."""
    (d_points, u_points, index, registration, normals, u_reg_points, angle,
     fine) = free_pose_deviation(height_map, model)
    shape = height_map.shape
    d = np.full(shape, np.nan, np.float32)
    d.ravel()[index] = d_points
    reference_u = np.full(shape, model.sigma_good, np.float32)
    reference_u.ravel()[index] = np.nan_to_num(u_points, nan=model.sigma_good)
    registration_u = np.zeros(shape, np.float32)
    registration_u.ravel()[index] = np.nan_to_num(u_reg_points, nan=0.0)
    sigma = np.full(shape, model.sigma, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = d / sigma
    # Fator de área: 1/|n_z| da própria superfície (normal do ponto).
    area_factor = np.ones(shape, np.float32)
    area_factor.ravel()[index] = 1.0 / np.clip(np.abs(normals[:, 2]), 0.1, 1.0)
    coverage = float(np.isfinite(d_points).mean()) if d_points.size else 0.0
    z_shape = None
    if model.sigma_angle > 0 and np.isfinite(angle).any():
        z_shape = np.full(shape, np.nan, np.float32)
        z_shape.ravel()[index] = angle / model.sigma_angle
    if registration is None:
        rms, matrix, angle = float("inf"), None, 0.0
    else:
        rms, matrix, angle = registration.rms, registration.matrix, registration.rotation_degrees
    return DeviationMap(d, z, sigma, area_factor, reference_u, height_map, model.kind, rms,
                        None, (0.0, 0.0), angle, transform=matrix, coverage=coverage,
                        registration_u=registration_u, z_shape=z_shape, point_index=index,
                        fine_normals=fine)


def deviation_map(height_map: HeightMap, model, initial_matrix: np.ndarray | None = None) -> DeviationMap:
    """Desvio ao modelo de normalidade escolhido (A, B ou D)."""
    if isinstance(model, FreePoseModel):
        return deviation_from_free_pose(height_map, model)
    if isinstance(model, PlaneModel):
        return deviation_from_plane(height_map, model)
    if isinstance(model, StatisticalModel):
        return deviation_from_statistics(height_map, model, initial_matrix)
    raise TypeError(f"Modelo de normalidade desconhecido: {type(model).__name__}")
