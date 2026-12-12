"""Etapa 5 – Modelo de normalidade D: peças boas em pose livre.

Os modelos A e B comparam píxel a píxel numa grelha comum: só servem para
peças sempre na mesma posição (a menos de uma translação). Uma peça pousada
à mão pode estar rodada e mostrar à câmara outra parte da superfície. O
modelo D guarda as peças boas como NUVENS DE PONTOS (uma referência por
peça) e, para cada peça inspecionada:

1. escolhe as referências mais parecidas pelo histograma médio dos FPFH
   (barato, sem registar);
2. regista a peça a cada uma em 6 graus de liberdade (``registo_livre``:
   FPFH + RANSAC, depois ICP robusto ponto-a-plano);
3. fica com as K referências mais bem alinhadas (σ robusto dos resíduos,
   com sobreposição mínima) — uma peça boa noutra pose não serve de
   referência, porque mostra outra superfície;
4. desvio de cada ponto da peça = distância assinada ao longo da normal ao
   ponto mais próximo de cada referência (positivo = material a mais);
   d = o desvio de MENOR |d| entre as K referências: um ponto só é anómalo
   se NENHUMA peça boa o explica (pontuação pelo vizinho normal mais
   próximo, como no PatchCore/BTF [PC, BTF]). Uma referência que não
   encaixa numa zona (pose um pouco diferente, superfície que ela não
   mostrou bem) não gera assim um falso defeito.

Um ponto sem referência por baixo (o ponto mais próximo está ao LADO, não
por cima/baixo: distância tangencial grande) não tem comparação possível —
fica sem desvio (NaN), não é defeito. Assim, partes da peça que nenhuma peça
boa mostrou não geram falsos defeitos; a fração de pontos comparados é a
«cobertura» (abaixo do mínimo da especificação → REVISÃO).

σ: o mesmo princípio do modelo B (peças boas medidas pelo mesmo sensor):
σ_boas é o σ robusto [MVAA 3.8.1] dos desvios de cada peça boa às OUTRAS
(validação deixando uma de fora, com a MESMA regra do menor |d|, para o
limiar k·σ ter o mesmo significado nas peças boas e nas inspecionadas);
nunca abaixo de σ_sensor. A incerteza da referência num ponto é o
desvio-padrão das K referências/√K [GUM 4.2].

Canal de forma (SÓ para o mapa do passo de saída; não entra na segmentação
nem na decisão): normal FINA de cada ponto, por PCA dos vizinhos a menos de
SHAPE_RADIUS_MM [HOPPE] — 3 células, contra os 2,5 mm das normais do
registo —, na peça e em cada referência. Nos mesmos pares do desvio, o
ângulo entre a normal da peça (rodada pelo registo) e a da referência;
fica o MENOR das K referências (mesma regra do desvio). σ_ângulo = σ
robusto [MVAA 3.8.1] desses ângulos nas peças boas, deixando cada uma de
fora (como o σ_boas). Um dano com pouca profundidade mas que muda a forma
(filete de rosca) muda muito a normal e pouco o desvio em mm; nas peças
boas, porém, o ângulo tem mais ruído do que o desvio, por isso este canal
serve para localizar e não para decidir.

[MVAA] C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
       Applications*, 2.ª ed., Wiley-VCH, 2018.
[GUM]  JCGM 100:2008, *Guide to the expression of uncertainty in measurement*.
[PC]   K. Roth et al., «Towards Total Recall in Industrial Anomaly Detection»
       (PatchCore), CVPR 2022.
[BTF]  E. Horwitz, Y. Hoshen, «Back to the Feature: Classical 3D Features are
       (Almost) All You Need for 3D Anomaly Detection», CVPRW 2023.
[HOPPE] H. Hoppe et al., «Surface Reconstruction from Unorganized Points»,
       SIGGRAPH 1992 (normal por PCA da vizinhança).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ferramentas.operacoes_de_imagem.contagem_de_blobs import connected_blobs
from ferramentas.operacoes_de_imagem.dilatacao_erosao import (
    MORPH_DILATE, MORPH_ERODE, apply_morphology,
)
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import registo_livre as rl
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap

MIN_GOOD_PARTS = 5
CANDIDATES = 6               # referências registadas por peça (as mais parecidas)
BEST_REFERENCES = 3          # K: referências usadas no desvio
MIN_OVERLAP = 0.5            # fração mínima de pontos com par no ICP
PART_VOLUME_FRACTION = 0.25  # regiões da peça: volume ≥ esta fração do maior
TANGENTIAL_LIMIT_VOXELS = 1.0   # ponto «sem referência por baixo»
MAX_DEVIATION_MM = 10.0      # procura do ponto mais próximo (limita o custo)
SHAPE_RADIUS_MM = 0.75       # raio das normais finas do canal de forma [HOPPE]
# A peça está pousada numa base (é por isso que a pose varia): a base sai
# antes do registo (preprocessamento.remove_background). Inliers do RANSAC
# do plano da base a menos de 3σ_sensor; a margem acima dela é medida no
# ruído da própria base (margin = None → 4σ_base), que pode ser muito maior
# do que o da peça.
BACKGROUND_THRESHOLD_SIGMAS = 3.0


def background_settings(sigma_sensor: float) -> dict:
    """Parâmetros da separação peça/base para o modelo D (DetectionSettings)."""
    return {"background_threshold": BACKGROUND_THRESHOLD_SIGMAS * sigma_sensor,
            "background_margin": None}


@dataclass
class Reference:
    """Uma peça boa: nuvem amostrada (registo) e pontos completos (desvio)."""

    cloud: rl.Cloud
    points: np.ndarray           # todos os pontos válidos (mm)
    normals: np.ndarray          # normal de cada ponto (da nuvem amostrada)
    tree: cKDTree
    fine_normals: np.ndarray | None = None   # normais finas (canal de forma)
    # Índice linear de cada ponto no mapa e grelha do mapa (forma, dx, dy):
    # o modelo de vistas (N1) refaz com eles a geometria da peça boa.
    index: np.ndarray | None = None
    grid: tuple | None = None


@dataclass
class FreePoseModel:
    """Modelo D: referências (peças boas) em pose livre."""

    references: list[Reference]
    sigma_sensor: float
    sigma_good: float            # σ robusto peça boa ↔ peça boa (mm)
    voxel: float = rl.VOXEL_MM
    candidates: int = CANDIDATES
    best: int = BEST_REFERENCES
    leave_one_out: list[float] = field(default_factory=list)   # RMS de cada boa
    sigma_angle: float = 0.0     # σ robusto do ângulo entre normais finas (graus)
    # (d, ângulo) de cada ponto de cada peça boa às OUTRAS (validação deixando
    # uma de fora, já calculada para o σ_boas): o banco do modelo de vistas.
    good_deviations: list = field(default_factory=list)

    kind = "pose_livre"

    @property
    def sigma(self) -> float:
        return max(self.sigma_sensor, self.sigma_good)


def _height_above_base(height_map: HeightMap) -> np.ndarray:
    """Altura acima do plano da base (se a separação da base o guardou)."""
    base = height_map.metadata.get("base")
    if base is None:
        return height_map.z - np.nanmin(height_map.z)
    x, y = height_map.coordinates()
    center, normal = base[:3], base[3:]
    return ((x - center[0]) * normal[0] + (y - center[1]) * normal[1]
            + (height_map.z - center[2]) * normal[2])


def part_region(height_map: HeightMap, voxel: float = rl.VOXEL_MM) -> np.ndarray:
    """Píxeis da peça, depois da separação da base:

    1. fecho (dilatação + erosão do programa, do tamanho de um voxel), para
       os buracos de amostragem não partirem a peça;
    2. as regiões ligadas (``connected_blobs`` do programa) com volume
       acima da base de pelo menos `PART_VOLUME_FRACTION` do da MAIOR. A base
       real nem sempre é plana (ex.: espuma deformada) e partes dela sobram
       acima da margem, às vezes com mais área do que a peça — mas com pouco
       volume; pontos soltos (lixo, pó, reflexos) também ficam de fora. Uma
       faixa sem pontos (sombra do sensor) pode partir a peça em duas: as
       duas metades ficam (cable_gland: 22 das 223 boas e 5 das 108 de
       teste partidas, metades a 72–86 % do volume da maior; restos soltos a
       5–12 % — o limiar de 25 % separa os dois grupos nas peças boas). Só com
       a maior região, o defeito da metade deitada fora nunca era visto."""
    valid = height_map.valid
    if not valid.any():
        return valid
    height = _height_above_base(height_map)
    size = max(3, int(round(voxel / min(height_map.dx, height_map.dy))) | 1)
    image = cv2.cvtColor(valid.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    image = apply_morphology(image, MORPH_DILATE, size, 1)
    image = apply_morphology(image, MORPH_ERODE, size, 1)
    blobs = connected_blobs(image[..., 0], threshold=127, light_object=True, refine=False)
    if not blobs:
        return valid
    positive = np.where(valid, np.maximum(np.nan_to_num(height, nan=0.0), 0.0), 0.0)
    volumes = []
    for blob in blobs:
        ox, oy = blob.origin
        h, w = blob.mask.shape
        volumes.append(float(positive[oy:oy + h, ox:ox + w][blob.mask > 0].sum()))
    largest = max(volumes)
    region = np.zeros(valid.shape, bool)
    for blob, volume in zip(blobs, volumes):
        if volume >= PART_VOLUME_FRACTION * largest:
            ox, oy = blob.origin
            h, w = blob.mask.shape
            region[oy:oy + h, ox:ox + w] |= blob.mask > 0
    return region & valid


def _part_points(height_map: HeightMap, voxel: float = rl.VOXEL_MM) -> tuple[np.ndarray, np.ndarray]:
    """Pontos da peça (mm) e o seu índice linear no mapa."""
    region = part_region(height_map, voxel)
    return height_map.points(region), np.flatnonzero(region)


def make_reference(height_map: HeightMap, voxel: float = rl.VOXEL_MM) -> Reference:
    points, index = _part_points(height_map, voxel)
    if len(points) < 50:
        raise ValueError("Peça sem pontos suficientes (falta separar da base?).")
    cloud = rl.make_cloud(points, voxel)
    _d, nearest = cloud.tree.query(points)
    tree = cKDTree(points)
    return Reference(cloud, points, cloud.normals[nearest], tree,
                     rl.estimate_normals(points, tree, SHAPE_RADIUS_MM), index,
                     (height_map.shape, height_map.dx, height_map.dy))


def _candidates(cloud: rl.Cloud, references: list[Reference], count: int,
                exclude: int | None = None) -> list[int]:
    """Índices das referências com o histograma FPFH médio mais parecido."""
    similarity = np.array([cloud.signature @ ref.cloud.signature for ref in references])
    if exclude is not None:
        similarity[exclude] = -np.inf
    order = np.argsort(-similarity)
    return [int(i) for i in order[:count] if np.isfinite(similarity[i])]


def _point_deviation(points: np.ndarray, reference: Reference, matrix: np.ndarray,
                     voxel: float, covariance: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Distância assinada (ao longo da normal da referência) de cada ponto
    ao ponto mais próximo da referência; NaN sem referência por baixo.
    Devolve também a incerteza-padrão que o registo dá a cada desvio
    (covariância da pose propagada [GUM 5.1.2]; 0 sem covariância)."""
    moved = rl.transform(points, matrix)
    distance, index = reference.tree.query(moved, distance_upper_bound=MAX_DEVIATION_MM)
    found = np.isfinite(distance)
    d = np.full(len(points), np.nan)
    safe = np.where(found, index, 0)
    signed = np.einsum("ij,ij->i", moved - reference.points[safe], reference.normals[safe])
    tangential = np.sqrt(np.maximum(distance**2 - signed**2, 0.0))
    supported = found & (tangential <= TANGENTIAL_LIMIT_VOXELS * voxel)
    d[supported] = signed[supported]
    u_registration = rl.point_registration_uncertainty(moved, reference.normals[safe], covariance)
    return d, u_registration


def _point_angle(points: np.ndarray, fine_normals: np.ndarray, reference: Reference,
                 matrix: np.ndarray, supported: np.ndarray) -> np.ndarray:
    """Ângulo (graus) entre a normal fina de cada ponto (rodada pelo
    registo) e a normal fina do ponto mais próximo da referência; NaN onde o
    desvio é NaN (sem referência por baixo). Normais sem sentido: |cos|."""
    moved = rl.transform(points, matrix)
    _distance, index = reference.tree.query(moved)
    rotated = fine_normals @ np.asarray(matrix)[:3, :3].T
    cosine = np.abs(np.einsum("ij,ij->i", rotated, reference.fine_normals[index]))
    angle = np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    angle[~supported] = np.nan
    return angle


def _best_alignments(cloud: rl.Cloud, model: FreePoseModel, exclude: int | None = None):
    """[(registo, índice da referência)] das K melhores, pela ordem do RMS."""
    found = []
    for i in _candidates(cloud, model.references, model.candidates, exclude):
        registration = rl.register(cloud, model.references[i].cloud)
        if registration.overlap >= MIN_OVERLAP:
            found.append((registration, i))
    found.sort(key=lambda item: item[0].rms)
    return found[:model.best]


def free_pose_deviation(height_map: HeightMap, model: FreePoseModel,
                        exclude: int | None = None):
    """Desvio (mm) por ponto da peça e dados do registo.

    Devolve (d, u_ref, índices dos pontos, melhor registo ou None, normais
    da peça por ponto, u do registo por ponto, ângulo do canal de forma por
    ponto em graus — NaN se as referências não têm normais finas —, normais
    finas da peça por ponto ou None)."""
    points, index = _part_points(height_map, model.voxel)
    if len(points) < 50:
        raise ValueError("A peça não tem pontos suficientes depois de separada da base.")
    cloud = rl.make_cloud(points, model.voxel)
    _d, nearest = cloud.tree.query(points)
    normals = cloud.normals[nearest]
    alignments = _best_alignments(cloud, model, exclude)
    if not alignments:
        nan = np.full(len(points), np.nan)
        return nan, nan, index, None, normals, nan, nan, None
    pairs = [
        _point_deviation(points, model.references[i], registration.matrix, model.voxel,
                         registration.covariance)
        for registration, i in alignments
    ]
    deviations = np.vstack([p[0] for p in pairs])
    angle = np.full(len(points), np.nan)
    fine = None
    if all(model.references[i].fine_normals is not None for _r, i in alignments):
        fine = rl.estimate_normals(points, cKDTree(points), SHAPE_RADIUS_MM)
        angles = np.vstack([
            _point_angle(points, fine, model.references[i], registration.matrix,
                         np.isfinite(pair[0]))
            for (registration, i), pair in zip(alignments, pairs)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            angle = np.nanmin(angles, axis=0)
    registration_u = np.vstack([p[1] for p in pairs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        magnitude = np.where(np.isfinite(deviations), np.abs(deviations), np.inf)
        nearest = np.argmin(magnitude, axis=0)
        d = deviations[nearest, np.arange(deviations.shape[1])]
        # u do registo da MESMA referência que deu o d escolhido.
        u_registration = registration_u[nearest, np.arange(deviations.shape[1])]
        count = np.isfinite(deviations).sum(axis=0)
        spread = np.nanstd(deviations, axis=0)
    u_ref = np.where(count >= 2, spread / np.sqrt(np.maximum(count, 1)), model.sigma_good)
    return d, u_ref, index, alignments[0][0], normals, u_registration, angle, fine


def train_free_pose_model(good_parts: list[HeightMap], sigma_sensor: float,
                          voxel: float = rl.VOXEL_MM, progress=None) -> FreePoseModel:
    """Treina o modelo D com peças boas JÁ separadas da base (pré-processadas)."""
    if len(good_parts) < MIN_GOOD_PARTS:
        raise ValueError(f"O modelo de pose livre precisa de pelo menos {MIN_GOOD_PARTS} "
                         f"peças boas (recebidas {len(good_parts)}).")
    references = []
    for number, part in enumerate(good_parts, start=1):
        references.append(make_reference(part, voxel))
        if progress is not None:
            progress(number, 2 * len(good_parts))
    model = FreePoseModel(references, sigma_sensor, 0.0, voxel)
    # σ peça boa ↔ peças boas (deixando a própria de fora).
    residuals, rms, angles = [], [], []
    for number, part in enumerate(good_parts, start=1):
        d, _u, _i, registration, _n, _ur, angle, _f = free_pose_deviation(part, model,
                                                                           exclude=number - 1)
        model.good_deviations.append((d.astype(np.float32), angle.astype(np.float32)))
        angles.append(angle[np.isfinite(angle)])
        values = d[np.isfinite(d)]
        if values.size:
            residuals.append(values)
            rms.append(registration.rms if registration is not None else float("nan"))
        if progress is not None:
            progress(len(good_parts) + number, 2 * len(good_parts))
    if residuals:
        model.sigma_good = float(least_squares._robust_scale(np.concatenate(residuals)))
    angles = np.concatenate(angles) if angles else np.zeros(0)
    if angles.size:
        model.sigma_angle = float(least_squares._robust_scale(angles))
    model.leave_one_out = rms
    return model
