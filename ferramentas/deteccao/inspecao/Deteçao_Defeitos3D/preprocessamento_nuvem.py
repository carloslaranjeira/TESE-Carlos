"""Etapa 3 (na nuvem) – Pré-processamento ANTES da conversão para mapa de alturas.

Alternativa ao ``preprocessamento`` (que limpa o mapa de alturas já feito):
aqui limpa-se a nuvem de pontos da câmara, ponto a ponto, e só a nuvem limpa
é convertida em mapa (``nuvem_pontos.point_cloud_to_height_map`` com
`plane` e `keep`). Assim:

* a média de cada célula já não mistura base e peça (sem píxeis mistos na
  aresta peça/mesa);
* um ponto falso (reflexo, ponto «voador» numa aresta) é reconhecido por
  estar ISOLADO NO ESPAÇO, e não por saltar em relação à mediana da grelha —
  o fundo de um corte ou de um furo é uma superfície densa e fica;
* a peça separa-se da mesa e do lixo pela distância 3D entre pontos.

Sequência (cada passo devolve uma máscara sobre TODOS os pontos da nuvem, para
a ligação ponto ↔ píxel da imagem RGB nunca se perder):

1. **Pontos inválidos**: coordenadas não finitas ou (0, 0, 0) (código de «sem
   medição» de muitas câmaras, incl. MVTec 3D-AD).
2. **Plano da mesa**: plano dominante (com mais pontos) por RANSAC [FB] —
   ``fit_plane_ransac`` do programa — refinado por mínimos quadrados
   ortogonais robustos (Huber → Tukey) [MVAA 3.8.1] — ``ajuste_plano.fit_plane``.
   É o MESMO plano que a conversão para mapa ajusta hoje.
3. **Pontos acima da mesa**: distância assinada ao plano maior do que a
   margem: `min_height` (mm) se for dado, senão 4σ do ruído da mesa (σ
   robusto dos resíduos do plano).
4. **Outliers estatísticos** [RUSU08]: para cada ponto, a distância média aos
   seus k vizinhos mais próximos; sai o ponto com distância média acima de
   μ + α·s (μ, s da distribuição de todos os pontos). Equivalente ao
   ``StatisticalOutlierRemoval`` do PCL e ao ``remove_statistical_outlier``
   do Open3D.
5. **Peça = grupos euclidianos de maior volume** [RUSU09]: dois pontos
   ficam no mesmo grupo se estiverem a menos de `radius` (por omissão 3× o
   espaçamento mediano da nuvem); componentes ligadas do grafo de
   vizinhança. O volume de cada grupo é Σ altura acima da mesa (× área por
   ponto, ~ constante): restos da mesa ou da espuma podem ter muitos pontos
   mas pouca altura. Ficam todos os grupos com volume ≥
   ``modelo_pose_livre.PART_VOLUME_FRACTION`` (25 %) do MAIOR — a mesma
   regra do ``part_region`` na grelha: uma peça partida por uma faixa sem
   pontos (sombra, reflexo) tem duas metades grandes, e só a maior cortava a
   peça (retificado a 11/12/2026).
6. **Pontos mistos (rasantes)** [TANG07]: numa descontinuidade de
   profundidade (a silhueta da peça sobre a mesa) a câmara devolve pontos
   entre as duas superfícies, alinhados com o raio de visão — formam um
   «véu» denso que o passo 4 não apanha. Vem depois do passo 5 porque as
   paredes rasantes ligam partes da mesma peça. Reconhecem-se pela normal local
   (PCA dos vizinhos [HOPPE], ``registo_livre.estimate_normals``) quase
   perpendicular ao raio da câmara: sai o ponto com ângulo normal/raio acima
   de GRAZING_ANGLE_DEG (como o ``ShadowPoints`` do PCL).

[FB]     M. A. Fischler, R. C. Bolles, «Random Sample Consensus», *Comm. ACM*
         24(6), 1981.
[MVAA]   C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
         Applications*, 2.ª ed., Wiley-VCH, 2018, 3.8.1 (ajuste robusto).
[RUSU08] R. B. Rusu, Z. C. Marton, N. Blodow, M. Dolha, M. Beetz, «Towards 3D
         Point cloud based object maps for household environments», *Robotics
         and Autonomous Systems* 56(11), 2008 (remoção estatística de outliers).
[TANG07] P. Tang, D. Huber, B. Akinci, «A comparative analysis of
         depth-discontinuity and mixed-pixel detection algorithms», *3DIM*
         2007 (pontos mistos nas arestas e o seu filtro pelo ângulo de visão).
[HOPPE]  H. Hoppe et al., «Surface Reconstruction from Unorganized Points»,
         SIGGRAPH 1992 (normal por PCA da vizinhança).
[RUSU09] R. B. Rusu, *Semantic 3D Object Maps for Everyday Manipulation in
         Human Living Environments*, tese de doutoramento, TU München, 2009,
         cap. 6 (agrupamento euclidiano).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import Plane, fit_plane
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import nuvem_pontos
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.registo_livre import estimate_normals
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import PART_VOLUME_FRACTION

# ---------------------------------------------------------------------------
# Parâmetros (escolha nossa; os valores típicos são os das fontes)
# ---------------------------------------------------------------------------
TABLE_RANSAC_MM = nuvem_pontos.BASE_RANSAC_MM   # inliers do RANSAC da mesa
TABLE_MARGIN_SIGMAS = 4.0      # margem automática acima da mesa (σ da mesa)
OUTLIER_NEIGHBOURS = 20        # k [RUSU08: k = 20…50]
OUTLIER_STD_RATIO = 2.0        # α [RUSU08: 1…3]
CLUSTER_SPACINGS = 3.0         # raio do agrupamento = isto × espaçamento mediano
NORMAL_SPACINGS = 3.0          # raio das normais = isto × espaçamento mediano
GRAZING_ANGLE_DEG = 85.0       # ângulo normal/raio da câmara acima do qual o ponto é misto
SPACING_SAMPLE = 20000         # pontos usados para medir o espaçamento


@dataclass
class CloudPreprocessing:
    """Resultado do pré-processamento de uma nuvem."""

    keep: np.ndarray                 # pontos da peça (máscara sobre TODOS os pontos)
    plane: Plane                     # plano da mesa (normal virada para a câmara)
    margin: float                    # margem acima da mesa usada (mm)
    spacing: float                   # espaçamento mediano entre pontos (mm)
    removed: dict = field(default_factory=dict)   # pontos retirados em cada passo


def valid_points(points: np.ndarray) -> np.ndarray:
    """Passo 1: pontos com coordenadas finitas e diferentes de (0, 0, 0)."""
    points = np.asarray(points, np.float64)
    return np.isfinite(points).all(axis=1) & np.any(points != 0.0, axis=1)


def table_plane(points: np.ndarray) -> Plane:
    """Passo 2: plano dominante (RANSAC + mínimos quadrados robustos), com a
    normal virada para a câmara (origem do referencial)."""
    plane = fit_plane(points, robust=True, ransac_threshold=TABLE_RANSAC_MM)
    if np.asarray(plane.normal) @ (-np.asarray(plane.center)) < 0:
        plane.normal = -np.asarray(plane.normal)
    return plane


def above_table(points: np.ndarray, plane: Plane, margin: float) -> np.ndarray:
    """Passo 3: pontos a mais de `margin` mm acima da mesa."""
    return plane.signed_distance(points) > margin


def statistical_inliers(points: np.ndarray, neighbours: int = OUTLIER_NEIGHBOURS,
                        std_ratio: float = OUTLIER_STD_RATIO) -> np.ndarray:
    """Passo 4 [RUSU08]: True nos pontos cuja distância média aos `neighbours`
    vizinhos não passa de μ + `std_ratio`·s."""
    if len(points) <= neighbours:
        return np.ones(len(points), bool)
    distance, _ = cKDTree(points).query(points, k=neighbours + 1)
    mean = distance[:, 1:].mean(axis=1)
    return mean <= mean.mean() + std_ratio * mean.std()


def not_grazing(points: np.ndarray, radius: float,
                max_angle_deg: float = GRAZING_ANGLE_DEG) -> np.ndarray:
    """Passo 5 [TANG07]: True nos pontos vistos com ângulo entre a normal
    local e o raio da câmara (a câmara está na origem) até `max_angle_deg`."""
    if len(points) < 3 or radius <= 0:
        return np.ones(len(points), bool)
    normals = estimate_normals(points, cKDTree(points), radius)
    rays = -points / np.linalg.norm(points, axis=1, keepdims=True)
    cosine = np.abs(np.einsum("ij,ij->i", normals, rays))
    return cosine >= np.cos(np.radians(max_angle_deg))


def point_spacing(points: np.ndarray) -> float:
    """Distância mediana de cada ponto ao vizinho mais próximo (mm)."""
    sample = points
    if len(points) > SPACING_SAMPLE:
        sample = points[np.random.default_rng(0).choice(len(points), SPACING_SAMPLE,
                                                         replace=False)]
    distance, _ = cKDTree(points).query(sample, k=2)
    return float(np.median(distance[:, 1]))


def largest_volume_cluster(points: np.ndarray, heights: np.ndarray, radius: float,
                           fraction: float = PART_VOLUME_FRACTION) -> np.ndarray:
    """Passo 5 [RUSU09]: componentes ligadas do grafo «a menos de `radius`»;
    devolve a máscara dos grupos com Σ altura (volume acima da mesa por
    unidade de área de cada ponto, que é ~ constante na mesma peça) de pelo
    menos `fraction` da do maior grupo."""
    if len(points) == 0:
        return np.zeros(0, bool)
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    count, labels = connected_components(graph, directed=False)
    volume = np.bincount(labels, weights=np.maximum(heights, 0.0), minlength=count)
    return volume[labels] >= fraction * volume.max()


def preprocess_cloud(points: np.ndarray, min_height: float = 0.0,
                     neighbours: int = OUTLIER_NEIGHBOURS,
                     std_ratio: float = OUTLIER_STD_RATIO,
                     cluster_spacings: float = CLUSTER_SPACINGS) -> CloudPreprocessing:
    """Passos 1 a 6 numa nuvem (mm, referencial da câmara)."""
    points = np.asarray(points, np.float64)
    keep = valid_points(points)
    removed = {"invalidos": int((~keep).sum())}
    if keep.sum() < 100:
        raise ValueError("A nuvem tem pontos válidos a menos.")
    plane = table_plane(points[keep])
    margin = float(min_height) if min_height > 0 else TABLE_MARGIN_SIGMAS * float(plane.sigma)
    above = np.zeros(len(points), bool)
    above[keep] = above_table(points[keep], plane, margin)
    removed["mesa"] = int(keep.sum() - above.sum())
    keep = above
    index = np.flatnonzero(keep)
    inliers = statistical_inliers(points[index], neighbours, std_ratio)
    removed["outliers"] = int((~inliers).sum())
    index = index[inliers]
    spacing = point_spacing(points[index]) if len(index) > 1 else 0.0
    # O grupo é escolhido ANTES de tirar os pontos mistos: as paredes
    # rasantes ligam partes da mesma peça (ex.: corpo e porca).
    cluster = largest_volume_cluster(points[index], plane.signed_distance(points[index]),
                                     cluster_spacings * spacing)
    removed["fora_da_peca"] = int((~cluster).sum())
    index = index[cluster]
    seen = not_grazing(points[index], NORMAL_SPACINGS * spacing)
    removed["mistos"] = int((~seen).sum())
    keep = np.zeros(len(points), bool)
    keep[index[seen]] = True
    return CloudPreprocessing(keep, plane, margin, spacing, removed)


def read_filtered_height_map(path: str | Path, dx: float, dy: float, min_height: float = 0.0,
                             scale: float = 1.0) -> HeightMap:
    """Lê um PLY, pré-processa a nuvem (passos 1–6) e só depois converte-a
    em mapa de alturas (com o plano da mesa já ajustado). Guarda no mapa a
    ligação à câmara, como ``nuvem_pontos.read_point_cloud_height_map``."""
    points, colors = nuvem_pontos.read_ply(path)
    points = points * scale
    result = preprocess_cloud(points, min_height)
    height_map = nuvem_pontos.point_cloud_to_height_map(
        points, dx, dy, 0.0, str(path), colors, plane=result.plane, keep=result.keep)
    height_map.metadata["preprocessamento"] = "nuvem"
    height_map.metadata["pontos_retirados"] = result.removed
    height_map.metadata["margem_mesa"] = result.margin
    camera = nuvem_pontos.ply_intrinsics(path)
    if camera is not None:
        u, v = camera.project(points / scale)
        height_map.metadata["camara"] = camera
        height_map.metadata["pixel_pontos"] = (np.round(u), np.round(v))
    return height_map


def grid_settings() -> dict:
    """Parâmetros de ``DetectionSettings`` para quando a nuvem já vem limpa:
    a limpeza da grelha (picos, separação da base) fica desligada — não há
    mesa na grelha para o RANSAC encontrar."""
    return {"spike_max_jump": None, "background_threshold": None}
