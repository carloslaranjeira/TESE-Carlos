"""Etapa 5 – Modelo de normalidade N1 (vistas): dois bancos de memória — aparência
e geometria juntas, e só aparência —, sobre o modelo D (pose livre).

O desvio em mm e o ângulo entre normais (modelo D) medem bem dobras e cortes,
mas um furo ou um filete de rosca danificado muda pouco a altura: muda a
FORMA local, que se vê melhor numa imagem da superfície. Como no CPMF [CPMF],
a nuvem da peça é desenhada em V vistas e uma ResNet congelada [HE] tira as
características de cada zona; a nota é a distância ao vizinho mais próximo
num banco de memória das peças boas, como no PatchCore [PC].

1. Vistas (renderização): projeção ortográfica da nuvem (centrada na sua
   média) com z-buffer [CATMULL] e sombreado de Lambert [LAMBERT] a partir das
   normais finas (``SHAPE_RADIUS_MM``, as do canal de forma [HOPPE]); luz
   fixa, igual em todas as peças. V = 1 (de cima), 3 (de cima e inclinada
   ±30° em x) ou 6 (+ ±30° em y e 45° em x). Escala FIXA em mm/píxel (a
   maior extensão das peças boas × 1,15 ocupa a imagem de 512 px), para a
   mesma zona ter o mesmo tamanho em todas as peças. Cada ponto pinta um
   quadrado do tamanho da célula da grelha; um fecho de 3 × 3 enche só os
   píxeis vazios entre pontos.
2. Características: ResNet18 congelada (ImageNet), camadas 2 e 3 — a função
   ``_extract_patches`` do PatchCore do programa, sem alterações — num mapa
   de 64 × 64 células de 8 px. Uma célula conta como peça se mais de metade
   dos seus píxeis é peça.
3. Geometria na mesma célula: média do desvio com sinal z = d/σ (média local
   3 × 3, a do mapa de saída), maior |z| e média do canal de forma (média local
   5 × 5, 0 junto à borda) dos pontos visíveis na célula. Juntam-se às 384
   características da ResNet num só vetor [CPMF]: um só k-NN, e não duas
   notas juntas pelo máximo. Assim um pico de desvio que as peças boas também
   têm numa zona (por exemplo na borda) fica DENTRO do banco, ao lado da
   aparência dessa zona, e deixa de contar como anomalia.
   Peso: o bloco geométrico é multiplicado por um fator que lhe dá a mesma
   variância total, nas peças boas, que o bloco da ResNet (os dois pesam o
   mesmo; escolha nossa, fixada antes do teste — com o dobro ou metade do
   peso o I-AUROC do cable_gland ficou entre 0,82 e 0,87).
4. Bancos: as peças boas com o desvio e o ângulo de cada uma às OUTRAS (os
   que o treino do modelo D já calcula, deixando cada peça de fora), até
   400 células por vista, reduzidas a 10 % por coreset guloso (k-centro)
   [SS] com projeção aleatória para 128 dimensões, como no PatchCore [PC].
   Dos mesmos vetores saem DOIS bancos: o conjunto [ResNet | geometria] e só
   a ResNet (o mesmo coreset sem o bloco geométrico). O primeiro vê melhor
   as dobras e os cortes; o segundo, sem a geometria a diluir a aparência,
   os furos (cable_gland, hole: I-AUROC 0,71 com o primeiro, 0,83 com o
   segundo).
5. Nota de cada ponto em cada banco: distância da sua célula ao vizinho mais
   próximo, levada à resolução da imagem por interpolação bilinear (só com
   as células da peça) e lida no píxel do ponto; média das vistas em que o
   ponto é visível (a menos de 0,5 mm do z-buffer).
6. Calibração e junção: como no modelo C, uma parte das peças boas (uma em
   cada três) fica fora dos bancos. Com os pontos delas, cada nota é
   normalizada pela média e o desvio-padrão das boas, z_b = (nota − μ_b)/σ_b
   (normalização z [JAIN]; o Shape-Guided [SG] também alinha as notas de dois
   bancos com a média e o desvio de peças boas guardadas à parte), e as duas
   juntam-se pela média, c = (z_1 + z_2)/2 — a regra da soma [KITTLER], mais
   estável do que o máximo quando os dois peritos erram em peças diferentes
   (cable_gland: I-AUROC 0,920 com a média, 0,870 com o máximo, 0,863 só
   com o primeiro banco). c_lim é o maior c de um ponto nas boas de
   calibração e z_N1 = c · k_alto / c_lim. Como c é CENTRADO (0 = ponto
   típico de uma peça boa), o fundo do mapa de saída (0) fica ao nível de
   uma peça boa e o filtro gaussiano da saída já não puxa para baixo os
   picos junto à borda (cut: AUPRO 0,887 → 0,958).

Com este modelo, o mapa do passo de saída é só o z_N1 (que já contém o
desvio e a forma); na segmentação entra como o modelo C (núcleo e extensão
com k_alto).

[CPMF]  Y. Cao, X. Xu, W. Shen, «Complementary Pseudo Multimodal Feature for
        Point Cloud Anomaly Detection», Pattern Recognition 156, 2024.
[PC]    K. Roth et al., «Towards Total Recall in Industrial Anomaly
        Detection» (PatchCore), CVPR 2022.
[SS]    O. Sener, S. Savarese, «Active Learning for Convolutional Neural
        Networks: A Core-Set Approach», ICLR 2018.
[HE]    K. He, X. Zhang, S. Ren, J. Sun, «Deep Residual Learning for Image
        Recognition», CVPR 2016.
[HOPPE] H. Hoppe et al., «Surface Reconstruction from Unorganized Points»,
        SIGGRAPH 1992 (normal por PCA da vizinhança).
[CATMULL] E. Catmull, «A Subdivision Algorithm for Computer Display of Curved
        Surfaces», tese de doutoramento, Universidade do Utah, 1974 (z-buffer).
[LAMBERT] J. D. Foley, A. van Dam, S. K. Feiner, J. F. Hughes, *Computer
        Graphics: Principles and Practice*, 2.ª ed., Addison-Wesley, 1990,
        secção 16.1 (reflexão difusa de Lambert com luz ambiente).
[KITTLER] J. Kittler, M. Hatef, R. P. W. Duin, J. Matas, «On Combining
        Classifiers», IEEE TPAMI 20(3), 1998 (regra da soma).
[JAIN]  A. Jain, K. Nandakumar, A. Ross, «Score Normalization in Multimodal
        Biometric Systems», Pattern Recognition 38(12), 2005 (normalização z).
[SG]    Y.-M. Chu, C. Liu, T.-I. Hsieh, H.-T. Chen, T.-L. Liu, «Shape-Guided
        Dual-Memory Learning for 3D Anomaly Detection», ICML 2023.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ferramentas.deteccao.inspecao.patchcore import PatchCoreMatcher
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import registo_livre as rl
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import (
    ANOMALY_SHAPE_WINDOW, ANOMALY_WINDOW, DeviationMap, _away_from_edge, _local_mean,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (
    SHAPE_RADIUS_MM, FreePoseModel,
)

IMAGE_SIZE = PatchCoreMatcher.INPUT_SIZE    # 512 px
CELL_PX = 8                   # célula do mapa de características (camada 2)
VIEW_COUNTS = (1, 3, 6)
DEFAULT_VIEWS = 3
EXTENT_MARGIN = 1.15          # maior extensão das peças boas × margem = imagem
VISIBILITY_MM = 0.5           # ponto visível: a menos disto do z-buffer
LIGHT = np.array([0.3, 0.3, 1.0]) / np.linalg.norm([0.3, 0.3, 1.0])
AMBIENT = 0.2                 # sombreado = AMBIENT + (1 − AMBIENT)·max(0, n·L)
COVER_FRACTION = 0.5          # célula da peça: mais de metade dos píxeis
PATCHES_PER_IMAGE = 400       # células por vista no conjunto do banco
CORESET_FRACTION = 0.10       # banco = 10 % do conjunto [PC]
PROJECTION_DIM = 128          # projeção aleatória do coreset [PC]
CALIBRATION_EVERY = 3         # uma peça boa em cada três calibra o limiar
GEOMETRY_WEIGHT = 1.0         # bloco geométrico com a variância da ResNet
GEOMETRY_FEATURES = 3         # média de z, maior |z|, média da forma


def _rot_x(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def view_rotations(views: int) -> list[np.ndarray]:
    """Rotações das V vistas (a câmara olha ao longo de −z do sensor)."""
    if views not in VIEW_COUNTS:
        raise ValueError(f"Vistas: {', '.join(map(str, VIEW_COUNTS))} (recebido {views}).")
    rotations = [np.eye(3), _rot_x(30.0), _rot_x(-30.0), _rot_y(30.0), _rot_y(-30.0),
                 _rot_x(45.0)]
    return rotations[:views]


@dataclass
class ViewModel:
    """Modelo N1: bancos de memória [ResNet | geometria] e [ResNet] das peças
    boas, com a calibração de cada um."""

    bank: object                 # torch.Tensor (células × 387): ResNet | geometria
    geometry_scale: float        # fator do bloco geométrico
    mm_per_px: float             # escala fixa das vistas
    footprint_px: int            # lado do quadrado pintado por cada ponto
    views: int
    threshold: float = 1.0       # c_lim: maior nota junta nas boas de calibração
    parts: int = 0
    image_bank: object = None    # torch.Tensor (células × 384): só a ResNet
    calibration: tuple = ((0.0, 1.0), (0.0, 1.0))   # (μ, σ) de cada banco

    kind = "vistas"


# ---------------------------------------------------------------------------
# Vistas
# ---------------------------------------------------------------------------
def render_view(points: np.ndarray, normals: np.ndarray, rotation: np.ndarray,
                mm_per_px: float, footprint_px: int):
    """Uma vista (ver 1. no início). Devolve (imagem float32 512 × 512 em
    [0, 1], dono de cada píxel — índice do ponto, −1 fundo, −2 preenchido
    pelo fecho —, píxel do centro de cada ponto, ponto visível)."""
    size = IMAGE_SIZE
    p = (points - points.mean(0)) @ rotation.T
    n = normals @ rotation.T
    n = n * np.sign(n[:, 2:3] + 1e-12)
    shade = AMBIENT + (1.0 - AMBIENT) * np.clip(n @ LIGHT, 0.0, 1.0)
    u0 = np.floor(p[:, 0] / mm_per_px + size / 2).astype(int)
    v0 = np.floor(p[:, 1] / mm_per_px + size / 2).astype(int)
    offsets = np.arange(footprint_px) - footprint_px // 2
    du, dv = (a.ravel() for a in np.meshgrid(offsets, offsets))
    u = (u0[:, None] + du).ravel()
    v = (v0[:, None] + dv).ravel()
    owner_of = np.repeat(np.arange(len(p)), len(du))
    z = p[owner_of, 2]
    inside = (u >= 0) & (v >= 0) & (u < size) & (v < size)
    pixel, owner_of, z = v[inside] * size + u[inside], owner_of[inside], z[inside]
    # z-buffer [CATMULL]: em cada píxel fica o ponto mais perto da câmara (+z).
    order = np.lexsort((-z, pixel))
    pixel, owner_of, z = pixel[order], owner_of[order], z[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]]
    image = np.zeros(size * size, np.float32)
    owner = np.full(size * size, -1)
    zbuffer = np.full(size * size, -np.inf)
    image[pixel[first]] = shade[owner_of[first]]
    owner[pixel[first]] = owner_of[first]
    zbuffer[pixel[first]] = z[first]
    # Fecho de 3 × 3 só nos píxeis vazios (riscas de 1 px entre pontos).
    image = image.reshape(size, size)
    filled = owner.reshape(size, size) >= 0
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    gap = (cv2.morphologyEx(filled.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & ~filled
    image[gap] = closed[gap]
    owner = np.where(gap.ravel(), -2, owner)
    centre = np.clip(v0, 0, size - 1) * size + np.clip(u0, 0, size - 1)
    in_image = (u0 >= 0) & (v0 >= 0) & (u0 < size) & (v0 < size)
    visible = in_image & (p[:, 2] >= zbuffer[centre] - VISIBILITY_MM)
    return image, owner.reshape(size, size), centre, visible


# ---------------------------------------------------------------------------
# Características
# ---------------------------------------------------------------------------
_BACKBONE = None


def _backbone():
    """ResNet18 congelada (pesos do ImageNet) e o que o ``_extract_patches``
    do PatchCore precisa; carregada uma vez."""
    global _BACKBONE
    if _BACKBONE is None:
        try:
            import torch
            import torch.nn.functional as functional
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise ValueError("O modelo de vistas (N1) precisa de PyTorch e torchvision.") from exc
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        network = resnet18(weights=ResNet18_Weights.DEFAULT).eval().to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        _BACKBONE = (network, device, mean, std, torch, functional)
    return _BACKBONE


def _cell_of_pixel() -> np.ndarray:
    grid = IMAGE_SIZE // CELL_PX
    pixel = np.arange(IMAGE_SIZE * IMAGE_SIZE)
    return ((pixel // IMAGE_SIZE) // CELL_PX) * grid + (pixel % IMAGE_SIZE) // CELL_PX


def point_geometry(z: np.ndarray, z_shape: np.ndarray | None, dx: float, dy: float,
                   index: np.ndarray) -> np.ndarray:
    """Geometria de cada ponto (N × 2): média local 3 × 3 de z = d/σ e média
    local 5 × 5 do canal de forma (0 junto à borda), como no mapa de saída
    (``anomaly_grid``); 0 sem medição."""
    deviation = _local_mean(z, ANOMALY_WINDOW).ravel()[index]
    if z_shape is None:
        shape = np.zeros(len(index))
    else:
        inner = _away_from_edge(np.isfinite(z), dx, dy)
        shape = np.where(inner, _local_mean(z_shape, ANOMALY_SHAPE_WINDOW), 0.0).ravel()[index]
    return np.nan_to_num(np.stack([deviation, shape], 1)).astype(np.float32)


def _view_cells(model: ViewModel, points: np.ndarray, normals: np.ndarray,
                geometry: np.ndarray):
    """Por vista: (características da ResNet por célula, geometria por célula,
    célula da peça, píxel do centro de cada ponto, ponto visível)."""
    network, device, mean, std, torch, functional = _backbone()
    cells = (IMAGE_SIZE // CELL_PX) ** 2
    cell_of_pixel = _cell_of_pixel()
    out = []
    for rotation in view_rotations(model.views):
        image, owner, centre, visible = render_view(points, normals, rotation,
                                                    model.mm_per_px, model.footprint_px)
        with torch.inference_mode():
            features = PatchCoreMatcher._extract_patches(image, network, device, mean, std,
                                                         torch, functional)
        grid = IMAGE_SIZE // CELL_PX
        cover = ((owner != -1).reshape(grid, CELL_PX, grid, CELL_PX).mean((1, 3)).ravel()
                 > COVER_FRACTION)
        own = owner.ravel()
        has_point = own >= 0
        g = geometry[own[has_point]]
        cell = cell_of_pixel[has_point]
        count = np.maximum(np.bincount(cell, minlength=cells), 1).astype(np.float32)
        largest = np.zeros(cells, np.float32)
        np.maximum.at(largest, cell, np.abs(g[:, 0]))
        cell_geometry = np.stack([np.bincount(cell, g[:, 0], minlength=cells) / count, largest,
                                  np.bincount(cell, g[:, 1], minlength=cells) / count], 1)
        out.append((features, cell_geometry.astype(np.float32), cover, centre, visible))
    return out


def _point_scores(model: ViewModel, points: np.ndarray, normals: np.ndarray,
                  geometry: np.ndarray) -> np.ndarray:
    """Nota de cada ponto em cada banco (ver 5. no início): 2 × N, linha 0 =
    [ResNet | geometria], linha 1 = só ResNet (NaN sem o segundo banco); NaN
    se o ponto não é visível em nenhuma vista."""
    _network, _device, _mean, _std, torch, functional = _backbone()
    grid = IMAGE_SIZE // CELL_PX
    banks = (model.bank, model.image_bank)
    total = np.zeros((2, len(points)))
    count = np.zeros(len(points))
    for features, cell_geometry, cover, centre, visible in _view_cells(model, points, normals,
                                                                       geometry):
        if not cover.any():
            continue
        queries = (np.concatenate([features[cover],
                                   cell_geometry[cover] * model.geometry_scale], 1),
                   np.ascontiguousarray(features[cover]))
        weight = torch.from_numpy(cover.astype(np.float32).reshape(1, 1, grid, grid))
        size = (IMAGE_SIZE, IMAGE_SIZE)
        up_weight = functional.interpolate(weight, size=size, mode="bilinear",
                                           align_corners=False)
        on_part = up_weight.numpy().ravel() > 0.25
        use = visible & on_part[centre]
        for row, (bank, query) in enumerate(zip(banks, queries)):
            if bank is None:
                continue
            distance = np.zeros(grid * grid, np.float32)
            distance[cover] = PatchCoreMatcher._nearest_distances(
                torch.from_numpy(query).to(bank.device), bank, torch).cpu().numpy()
            value = torch.from_numpy(distance.reshape(1, 1, grid, grid))
            up_value = functional.interpolate(value * weight, size=size, mode="bilinear",
                                              align_corners=False)
            full = (up_value / up_weight.clamp_min(1e-6)).numpy().ravel()
            total[row, use] += full[centre[use]]
        count[use] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(count > 0, total / count, np.nan)
    if model.image_bank is None:
        scores[1] = np.nan
    return scores


def joint_score(model: ViewModel, scores: np.ndarray) -> np.ndarray:
    """Nota junta c de cada ponto (ver 6. no início): média das notas dos
    dois bancos, cada uma normalizada pelas boas de calibração [JAIN, KITTLER];
    só o primeiro banco (normalizado) se o modelo não tem o segundo."""
    (mean_1, std_1), (mean_2, std_2) = model.calibration
    z_1 = (scores[0] - mean_1) / std_1
    if model.image_bank is None:
        return z_1
    return 0.5 * (z_1 + (scores[1] - mean_2) / std_2)


def greedy_coreset(features, fraction: float = CORESET_FRACTION,
                   dimension: int = PROJECTION_DIM, seed: int = 0):
    """Coreset guloso aproximado (k-centro) [SS]: cada novo elemento é o mais
    longe dos já escolhidos; distâncias numa projeção aleatória para
    `dimension` dimensões, como no PatchCore [PC]."""
    _network, _device, _mean, _std, torch, _functional = _backbone()
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(features.shape[1], dimension, generator=generator) / dimension ** 0.5
    y = features @ projection
    count = max(1, int(fraction * len(features)))
    chosen = [int(torch.randint(len(features), (1,), generator=generator))]
    squared = (y * y).sum(1)          # distância² = |y|² − 2·y·y_k + |y_k|²
    nearest = squared - 2 * (y @ y[chosen[0]]) + squared[chosen[0]]
    for _ in range(count - 1):
        k = int(torch.argmax(nearest))
        chosen.append(k)
        nearest = torch.minimum(nearest, squared - 2 * (y @ y[k]) + squared[k])
    return features[chosen]


# ---------------------------------------------------------------------------
# Treino e inspeção
# ---------------------------------------------------------------------------
def _good_geometry(model: FreePoseModel, number: int) -> np.ndarray:
    """Geometria dos pontos da peça boa `number` com o desvio e o ângulo às
    OUTRAS peças boas (do treino do modelo D)."""
    reference = model.references[number]
    d, angle = model.good_deviations[number]
    shape, dx, dy = reference.grid
    z = np.full(shape, np.nan)
    z.ravel()[reference.index] = d / model.sigma
    z_shape = None
    if model.sigma_angle > 0:
        z_shape = np.full(shape, np.nan)
        z_shape.ravel()[reference.index] = angle / model.sigma_angle
    return point_geometry(z, z_shape, dx, dy, reference.index)


def train_view_model(free_pose: FreePoseModel, views: int = DEFAULT_VIEWS,
                     progress=None) -> ViewModel:
    """Treina o N1 com as peças boas do modelo D (ver 4. e 6. no início)."""
    references = free_pose.references
    view_rotations(views)
    if (len(free_pose.good_deviations) != len(references)
            or any(r.index is None or r.fine_normals is None for r in references)):
        raise ValueError("O modelo de vistas precisa do modelo de pose livre treinado de novo "
                         "(faltam o desvio de cada peça boa às outras ou as normais finas).")
    calibration = [i for i in range(len(references)) if i % CALIBRATION_EVERY == CALIBRATION_EVERY - 1]
    bank_parts = [i for i in range(len(references)) if i not in calibration]
    if not calibration or not bank_parts:
        raise ValueError("O modelo de vistas precisa de peças boas para o banco e para calibrar.")
    _network, _device, _mean, _std, torch, _functional = _backbone()
    extent = max(float(np.ptp(r.points[:, :2], axis=0).max()) for r in references)
    mm_per_px = extent * EXTENT_MARGIN / IMAGE_SIZE
    _shape, dx, dy = references[0].grid
    model = ViewModel(None, 1.0, mm_per_px, int(np.ceil(max(dx, dy) / mm_per_px)), views,
                      parts=len(references))
    steps = len(references) + 2
    rng = np.random.default_rng(0)
    pool = []
    for step, number in enumerate(bank_parts, start=1):
        reference = references[number]
        geometry = _good_geometry(free_pose, number)
        for features, cell_geometry, cover, _c, _v in _view_cells(
                model, reference.points, reference.fine_normals, geometry):
            block = np.concatenate([features[cover], cell_geometry[cover]], 1)
            if len(block) > PATCHES_PER_IMAGE:
                block = block[rng.choice(len(block), PATCHES_PER_IMAGE, replace=False)]
            pool.append(block)
        if progress is not None:
            progress(step, steps)
    pool = np.concatenate(pool)
    variance_resnet = float(pool[:, :-GEOMETRY_FEATURES].var(0).sum())
    variance_geometry = float(pool[:, -GEOMETRY_FEATURES:].var(0).sum())
    model.geometry_scale = (float(np.sqrt(variance_resnet / variance_geometry)) * GEOMETRY_WEIGHT
                            if variance_geometry > 0 else 1.0)
    pool[:, -GEOMETRY_FEATURES:] *= model.geometry_scale
    model.bank = greedy_coreset(torch.from_numpy(pool))
    if progress is not None:
        progress(len(bank_parts) + 1, steps)
    model.image_bank = greedy_coreset(
        torch.from_numpy(np.ascontiguousarray(pool[:, :-GEOMETRY_FEATURES])))
    del pool
    if progress is not None:
        progress(len(bank_parts) + 2, steps)
    calibration_scores = []
    for step, number in enumerate(calibration, start=len(bank_parts) + 3):
        reference = references[number]
        scores = _point_scores(model, reference.points, reference.fine_normals,
                               _good_geometry(free_pose, number))
        calibration_scores.append(scores[:, np.isfinite(scores).all(0)])
        if progress is not None:
            progress(step, steps)
    pooled = np.concatenate(calibration_scores, 1)
    if pooled.shape[1] < 2:
        raise ValueError("As peças boas de calibração do modelo de vistas não têm pontos visíveis.")
    model.calibration = tuple((float(row.mean()), max(float(row.std()), 1e-9)) for row in pooled)
    model.threshold = max(max(float(joint_score(model, s).max()) for s in calibration_scores
                              if s.shape[1]), 1e-6)
    return model


def views_z(model: ViewModel, deviation: DeviationMap, k_high: float) -> np.ndarray | None:
    """z_N1 de cada píxel da peça em «unidades de k» (ver 6. no início); NaN
    fora dos pontos da peça. None se o desvio não é do modelo D."""
    index = deviation.point_index
    if index is None:
        return None
    height_map = deviation.height_map
    region = np.zeros(height_map.shape, bool)
    region.ravel()[index] = True
    points = height_map.points(region)
    normals = deviation.fine_normals
    if normals is None:
        normals = rl.estimate_normals(points, cKDTree(points), SHAPE_RADIUS_MM)
    geometry = point_geometry(np.asarray(deviation.z, np.float64), deviation.z_shape,
                              height_map.dx, height_map.dy, index)
    scores = joint_score(model, _point_scores(model, points, normals, geometry))
    z = np.full(height_map.shape, np.nan, np.float32)
    z.ravel()[index] = scores * (k_high / model.threshold)
    return z
