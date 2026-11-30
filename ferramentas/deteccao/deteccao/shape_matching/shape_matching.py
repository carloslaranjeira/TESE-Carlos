"""Shape-Based Matching.

Implementação do método descrito em C. Steger, M. Ulrich e C. Wiedemann,
«Machine Vision Algorithms and Applications» (secção sobre template matching
com medidas de semelhança robustas — shape-based matching):

Modelo
    Conjunto de pontos p_i = (r_i, c_i)^T com vetores de direção
    d_i = (t_i, u_i)^T, obtidos por extração de arestas na imagem do modelo
    (dentro da ROI): amplitude do gradiente com limiar (histerese), supressão
    de não-máximos e direção do gradiente em cada ponto. O ponto de
    referência é o centro de gravidade da ROI.

Imagem de procura
    Em cada ponto calcula-se o vetor de direção e_{r,c} = (v, w)^T (gradiente).

Medida de semelhança (pose q, transformação linear A: p'_i = A p_i,
d'_i = (A^{-1})^T d_i)
    s = 1/n Σ <d'_i, e_{q+p'_i}> / (||d'_i|| · ||e_{q+p'_i}||)
    É invariante a mudanças de contraste (só conta a direção), robusta a
    oclusões (pontos em falta contribuem ~0) e a ruído/clutter (direções
    aleatórias anulam-se na média). Variantes:
      - "use_polarity":            s como acima;
      - "ignore_global_polarity":  |s|  (inversão global de contraste);
      - "ignore_local_polarity":   1/n Σ |<·,·>| / (...) (inversões locais).
    Vetores do gradiente da imagem com amplitude abaixo do contraste mínimo
    são tratados como nulos (ruído).

Aceleração
    - Critério de paragem: com s_j a soma parcial dos primeiros j termos
      (já dividida por n), a avaliação numa pose termina se
          s_j < min(s_min - 1 + f·j/n,  s_min·j/n),
          f = (1 - g·s_min) / (1 - s_min),
      onde g ∈ [0, 1] é a ganância (g = 0: critério seguro, nunca falha um
      máximo; g = 1: mais rápido, pode falhar instâncias).
    - Pirâmide de imagens: o modelo é criado em cada nível; a procura
      exaustiva (todas as translações, ângulos e escalas discretizados) só é
      feita no nível mais alto; os candidatos (máximos locais acima de s_min)
      são seguidos para os níveis inferiores numa vizinhança pequena da pose,
      com passos de ângulo/escala cada vez mais finos.
    - Os passos de ângulo e de escala de cada nível escolhem-se para que os
      pontos do modelo mais afastados da referência se desloquem ~1 píxel.

Precisão
    No nível 0, a pose é refinada com precisão subpíxel ajustando um
    polinómio de 2.º grau aos valores da semelhança na vizinhança do máximo
    ("interpolation"); opcionalmente faz-se ainda um ajuste por mínimos
    quadrados da pose às arestas da imagem ("least_squares").

Várias instâncias
    Mantém-se no máximo `num_matches` instâncias com s >= s_min; instâncias
    cuja sobreposição (retângulo envolvente mínimo do modelo) excede
    `max_overlap` são eliminadas, ficando a de maior semelhança.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

METRICS = ("use_polarity", "ignore_global_polarity", "ignore_local_polarity")
SUBPIXEL = ("none", "interpolation", "least_squares")
MIN_MODEL_POINTS = 16       # pontos mínimos do modelo (nível 0)
# Níveis automáticos: o nível mais alto ainda tem de deixar reconhecer o
# objeto. Com poucos pontos ou um objeto de poucos píxeis, a procura completa
# no topo escolhe poses erradas que os níveis de baixo já não corrigem.
MIN_TOP_POINTS = 50
MIN_TOP_RADIUS = 6.0        # px
MAX_LEVELS = 6
TRACK_RADIUS = 2            # vizinhança (px) ao descer na pirâmide


class ShapeModelError(ValueError):
    """Erro com mensagem pronta a mostrar ao utilizador."""


# ----------------------------------------------------------------------
# Imagem: pirâmide e gradiente
# ----------------------------------------------------------------------
def to_gray(image: np.ndarray) -> np.ndarray:
    """Converte a imagem para tons de cinzento em float32 (para os gradientes)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float32)


def pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Pirâmide por média 2×2 (cada nível tem metade da resolução)."""
    out = [image]
    for _ in range(1, levels):
        previous = out[-1]
        height, width = previous.shape[:2]
        if height < 2 or width < 2:
            break
        out.append(
            cv2.resize(
                previous, (width // 2, height // 2), interpolation=cv2.INTER_AREA
            )
        )
    return out


def gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gx, gy, amplitude). Sobel/4: um degrau de C níveis dá amplitude ≈ C."""
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    return gx, gy, np.hypot(gx, gy)


def smooth_amplitude(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Amplitude do gradiente de Gauss (σ = 1), só para localizar as arestas
    com precisão subpíxel (o pico é quase simétrico, sem o viés do Sobel)."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return gradient(blurred)[2]


def _mask_pyramid(mask: np.ndarray, levels: int) -> list[np.ndarray]:
    """Pirâmide da máscara do modelo: uma máscara reduzida para cada nível."""
    out = [mask.astype(bool)]
    for _ in range(1, levels):
        previous = out[-1].astype(np.uint8)
        height, width = previous.shape
        if height < 2 or width < 2:
            break
        out.append(
            cv2.resize(previous, (width // 2, height // 2),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        )
    return out


def edge_points(
    gx: np.ndarray, gy: np.ndarray, amplitude: np.ndarray,
    mask: np.ndarray, low: float, high: float, min_size: int,
) -> np.ndarray:
    """Pontos de aresta: limiar de histerese na amplitude, supressão de
    não-máximos na direção do gradiente e remoção de componentes pequenas.
    Devolve índices (linha, coluna)."""
    height, width = amplitude.shape
    padded = np.pad(amplitude, 1)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    sector = (np.round(angle / 45.0).astype(np.int32)) % 4
    offsets = ((0, 1), (1, 1), (1, 0), (1, -1))   # (dy, dx) por setor
    keep = np.zeros_like(amplitude, dtype=bool)
    center = padded[1:-1, 1:-1]
    for index, (dy, dx) in enumerate(offsets):
        forward = padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        backward = padded[1 - dy : 1 - dy + height, 1 - dx : 1 - dx + width]
        keep |= (sector == index) & (center >= forward) & (center > backward)
    weak = keep & (amplitude >= low) & mask
    strong = weak & (amplitude >= high)
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.empty((0, 2), np.int32)
    has_strong = np.zeros(count, bool)
    has_strong[np.unique(labels[strong])] = True
    sizes = np.bincount(labels.ravel(), minlength=count)
    valid = has_strong & (sizes >= max(1, min_size))
    valid[0] = False
    rows, cols = np.nonzero(valid[labels])
    return np.stack([rows, cols], axis=1).astype(np.int32)


# ----------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------
@dataclass
class ModelLevel:
    """Um nível da pirâmide do modelo: pontos, direções, passos de
    ângulo/escala e raio.
    """
    points: np.ndarray       # (n, 2): (x, y) subpíxel, relativos à origem
    directions: np.ndarray   # (n, 2) float: vetores unitários d_i
    angle_step: float        # rad
    scale_step: float
    radius: float            # distância máxima de um ponto à referência
    ref_offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # A origem é o píxel mais próximo da referência; ref_offset = referência
    # - origem (subpíxel). As posições procuradas são as da origem.


@dataclass
class ShapeModel:
    """Modelo de forma (pontos e direções do contorno em vários níveis de
    resolução).
    """
    levels: list[ModelLevel]
    metric: str = "use_polarity"
    angle_start: float = -math.pi        # rad
    angle_extent: float = 2 * math.pi
    scale_min: float = 1.0
    scale_max: float = 1.0
    min_contrast: float = 5.0
    outline: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    source: str = ""
    # Ponto de referência (x, y) na imagem onde o modelo foi criado
    # (None para modelos de contornos/CAD, que não vêm de uma imagem).
    reference: tuple[float, float] | None = None

    @property
    def num_levels(self) -> int:
        """Número de níveis da pirâmide do modelo."""
        return len(self.levels)


def _level_steps(points: np.ndarray, offset) -> tuple[float, float, float]:
    """Passos de ângulo e de escala para que o ponto mais afastado se mova ~1
    píxel.
    """
    rel = points - np.asarray(offset)
    radius = float(np.max(np.hypot(rel[:, 0], rel[:, 1]))) if len(points) else 1.0
    radius = max(radius, 1.0)
    # O ponto mais afastado desloca-se ~1 píxel por passo de ângulo/escala.
    return 1.0 / radius, 1.0 / radius, radius


def _finish_model(
    levels_points: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    num_levels: int,
    metric: str,
    angle_start: float, angle_extent: float,
    scale_min: float, scale_max: float,
    min_contrast: float,
    source: str,
) -> ShapeModel:
    """Constrói o ShapeModel a partir dos pontos e direções de cada nível."""
    if metric not in METRICS:
        raise ShapeModelError(f"Métrica desconhecida: {metric}.")
    if not levels_points or len(levels_points[0][0]) < MIN_MODEL_POINTS:
        raise ShapeModelError(
            "O modelo tem poucos pontos de aresta. Baixa o contraste ou "
            "escolhe uma ROI com mais arestas."
        )
    if num_levels <= 0:     # automático: o mais alto com pontos suficientes
        usable = [
            len(p) >= MIN_TOP_POINTS
            and len(p) > 0
            and float(np.max(np.hypot(*(p - o).T))) >= MIN_TOP_RADIUS
            for p, _, o in levels_points
        ]
        usable[0] = True    # o nível 0 serve sempre
        num_levels = usable.index(False) if False in usable else len(usable)
    num_levels = max(1, min(num_levels, len(levels_points)))
    levels = []
    for points, directions, offset in levels_points[:num_levels]:
        if len(points) == 0:
            raise ShapeModelError(
                "Há níveis da pirâmide sem pontos de modelo: reduz o número "
                "de níveis."
            )
        angle_step, scale_step, radius = _level_steps(points, offset)
        levels.append(ModelLevel(
            points, directions, angle_step, scale_step, radius,
            np.asarray(offset, np.float64),
        ))
    outline = levels_points[0][0] - levels_points[0][2]
    return ShapeModel(
        levels=levels, metric=metric,
        angle_start=angle_start, angle_extent=angle_extent,
        scale_min=scale_min, scale_max=scale_max,
        min_contrast=min_contrast, outline=outline, source=source,
    )


def create_shape_model(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    num_levels: int = 0,
    angle_start: float = -math.pi,
    angle_extent: float = 2 * math.pi,
    scale_min: float = 1.0,
    scale_max: float = 1.0,
    metric: str = "use_polarity",
    contrast: tuple[float, float, int] = (10.0, 30.0, 5),
    min_contrast: float = 5.0,
) -> ShapeModel:
    """Modelo a partir de uma imagem e da ROI (máscara) do modelo."""
    gray = to_gray(image)
    if mask is None:
        mask = np.ones(gray.shape, bool)
    mask = mask.astype(bool)
    if mask.shape != gray.shape:
        raise ShapeModelError("A máscara do modelo não tem o tamanho da imagem.")
    if not mask.any():
        raise ShapeModelError("A ROI do modelo está vazia.")
    low, high, min_size = contrast
    if low > high:
        low, high = high, low
    rows, cols = np.nonzero(mask)
    # Referência: centro de gravidade da ROI (nível 0).
    ref_x, ref_y = float(cols.mean()), float(rows.mean())
    images = pyramid(gray, MAX_LEVELS)
    masks = _mask_pyramid(mask, len(images))
    levels_points = []
    for level, (img, msk) in enumerate(zip(images, masks)):
        factor = 2 ** level
        gx, gy, amp = gradient(img)
        found = edge_points(gx, gy, amp, msk, low, high,
                            max(1, round(min_size / factor)))
        # Coordenadas do nível l: x_l = (x_0 + 0.5) / 2^l - 0.5
        ref_l = np.array([(ref_x + 0.5) / factor - 0.5, (ref_y + 0.5) / factor - 0.5])
        origin = np.round(ref_l)
        if len(found) == 0:
            levels_points.append((np.empty((0, 2)), np.empty((0, 2)), ref_l - origin))
            continue
        r, c = found[:, 0], found[:, 1]
        vx, vy, a = gx[r, c], gy[r, c], amp[r, c]
        directions = np.stack([vx / a, vy / a], axis=1).astype(np.float64)
        # Posição subpíxel da aresta: máximo da amplitude ao longo do
        # gradiente (parábola por 3 amostras).
        smooth = smooth_amplitude(img)
        before = _bilinear(smooth, c - directions[:, 0], r - directions[:, 1])
        center = smooth[r, c]
        after = _bilinear(smooth, c + directions[:, 0], r + directions[:, 1])
        denominator = before - 2 * center + after
        delta = np.where(
            np.abs(denominator) > 1e-9, 0.5 * (before - after) / denominator, 0.0
        )
        delta = np.clip(delta, -0.5, 0.5)
        points = np.stack(
            [c + delta * directions[:, 0] - origin[0],
             r + delta * directions[:, 1] - origin[1]], axis=1,
        ).astype(np.float64)
        levels_points.append((points, directions, ref_l - origin))
    model = _finish_model(
        levels_points, num_levels, metric, angle_start, angle_extent,
        scale_min, scale_max, min_contrast, "imagem",
    )
    model.reference = (ref_x, ref_y)
    return model


def create_shape_model_from_contours(
    polylines: list[np.ndarray],
    num_levels: int = 0,
    angle_start: float = -math.pi,
    angle_extent: float = 2 * math.pi,
    scale_min: float = 1.0,
    scale_max: float = 1.0,
    min_contrast: float = 5.0,
    source: str = "contornos",
) -> ShapeModel:
    """Modelo a partir de contornos (ex.: projeção de um CAD), em píxeis.

    Os pontos são amostrados ao longo dos contornos (~1 px) e a direção de
    cada ponto é a normal ao contorno. Como um contorno não tem polaridade
    (não se sabe que lado é mais claro), a métrica é sempre
    "ignore_local_polarity".
    """
    samples, normals = [], []
    for line in polylines:
        line = np.asarray(line, np.float64)
        if len(line) < 2:
            continue
        for start, end in zip(line[:-1], line[1:]):
            vector = end - start
            length = float(np.hypot(*vector))
            if length < 1e-9:
                continue
            steps = max(1, int(math.ceil(length)))
            t = (np.arange(steps) + 0.5) / steps
            samples.append(start + t[:, None] * vector)
            normal = np.array([-vector[1], vector[0]]) / length
            normals.append(np.repeat(normal[None, :], steps, axis=0))
    if not samples:
        raise ShapeModelError("Os contornos não têm pontos utilizáveis.")
    points0 = np.concatenate(samples)
    normals0 = np.concatenate(normals)
    center = (points0.min(axis=0) + points0.max(axis=0)) / 2.0
    levels_points = []
    for level in range(MAX_LEVELS):
        factor = 2 ** level
        scaled = (points0 - center) / factor
        # Um ponto por píxel do nível (como uma aresta extraída da imagem).
        cells = np.round(scaled).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        first = np.sort(first)
        levels_points.append(
            (cells[first].astype(np.float64), normals0[first], np.zeros(2))
        )
    return _finish_model(
        levels_points, num_levels, "ignore_local_polarity",
        angle_start, angle_extent, scale_min, scale_max, min_contrast, source,
    )


# ----------------------------------------------------------------------
# Procura
# ----------------------------------------------------------------------
@dataclass
class _SearchLevel:
    """Imagem de procura de um nível: direções normalizadas do gradiente, com
    margem.
    """
    ex: np.ndarray       # direções normalizadas (0 abaixo do contraste mínimo)
    ey: np.ndarray
    amp: np.ndarray
    image: np.ndarray    # nível da pirâmide (para a amplitude de Gauss)
    pad: int
    width: int           # largura com margem
    shape: tuple[int, int]
    spectrum: np.ndarray | None = None   # DFT de ex + i·ey (procura de topo)
    dft_size: tuple[int, int] = (0, 0)
    _smooth: np.ndarray | None = None

    @property
    def smooth(self) -> np.ndarray:
        """Amplitude de Gauss (refinamento por mínimos quadrados): só é
        calculada no nível em que é usada."""
        if self._smooth is None:
            self._smooth = smooth_amplitude(self.image)
        return self._smooth

    def flat_index(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Índice linear (na imagem com margem) das posições (x, y)."""
        return (y + self.pad) * self.width + (x + self.pad)

    def direction_spectrum(self) -> np.ndarray:
        """Transformada de Fourier das direções (ex + i·ey), calculada uma vez
        por imagem: a semelhança em todas as posições de uma pose é uma
        correlação com os pontos do modelo."""
        if self.spectrum is None:
            ex = self.ex.reshape(-1, self.width)
            ey = self.ey.reshape(-1, self.width)
            height, width = ex.shape
            self.dft_size = (
                cv2.getOptimalDFTSize(height), cv2.getOptimalDFTSize(width)
            )
            image = np.zeros((*self.dft_size, 2), np.float32)
            image[:height, :width, 0] = ex
            image[:height, :width, 1] = ey
            self.spectrum = cv2.dft(image, flags=cv2.DFT_COMPLEX_OUTPUT)
        return self.spectrum


def _prepare_level(image: np.ndarray, min_contrast: float, pad: int) -> _SearchLevel:
    """Calcula as direções do gradiente de um nível (0 abaixo do contraste
    mínimo).
    """
    gx, gy, amp = gradient(image)
    valid = amp >= max(min_contrast, 1e-6)
    height, width = amp.shape
    # Direções normalizadas (0 abaixo do contraste mínimo), já com a margem.
    ex = np.zeros((height + 2 * pad, width + 2 * pad), np.float32)
    ey = np.zeros_like(ex)
    inner = (slice(pad, pad + height), slice(pad, pad + width))
    np.divide(gx, amp, out=ex[inner], where=valid)
    np.divide(gy, amp, out=ey[inner], where=valid)
    return _SearchLevel(
        ex.ravel(), ey.ravel(), amp, image, pad, ex.shape[1], image.shape[:2],
    )


def _transform(points: np.ndarray, angle: float, scale: float) -> np.ndarray:
    """Rotação (anti-horária no ecrã, y para baixo) e escala dos pontos."""
    c, s = math.cos(angle), math.sin(angle)
    x, y = points[:, 0], points[:, 1]
    return np.stack([scale * (c * x + s * y), scale * (-s * x + c * y)], axis=1)


def _rotate_dirs(directions: np.ndarray, angle: float) -> np.ndarray:
    """Roda as direções do modelo pelo ângulo dado (a escala não muda a
    direção).
    """
    # (A^{-1})^T d para A = s·R: proporcional a R d (a escala não muda a direção).
    return _transform(directions, angle, 1.0)


def _greedy_bounds(n: int, min_score: float, greediness: float) -> np.ndarray:
    """Limite inferior de s_j (j = 1..n) abaixo do qual se pára a avaliação."""
    j = np.arange(1, n + 1, dtype=np.float64)
    if min_score >= 1.0:
        return min_score * j / n
    f = (1.0 - greediness * min_score) / (1.0 - min_score)
    return np.minimum(min_score - 1.0 + f * j / n, min_score * j / n)


def _score_positions(
    level: _SearchLevel, model: ModelLevel, metric: str,
    angle: float, scale: float, base: np.ndarray,
    min_score: float | None = None, greediness: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Semelhança em várias posições de referência (índices `base`).

    Com `min_score`, aplica o critério de paragem e devolve só as posições
    que chegaram ao fim. Devolve (índices das posições, semelhança)."""
    points = np.rint(_transform(model.points, angle, scale)).astype(np.int64)
    dirs = _rotate_dirs(model.directions, angle)
    offsets = points[:, 1] * level.width + points[:, 0]
    n = len(points)
    local = metric == "ignore_local_polarity"
    if min_score is None and len(base) * n <= _GATHER_LIMIT:
        # Sem critério de paragem: todos os pontos de uma vez (sem ciclo).
        idx = base[:, None] + offsets[None, :]
        terms = dirs[None, :, 0] * level.ex[idx] + dirs[None, :, 1] * level.ey[idx]
        if local:
            terms = np.abs(terms)
        scores = terms.sum(axis=1, dtype=np.float64) / n
        if metric == "ignore_global_polarity":
            scores = np.abs(scores)
        return np.arange(len(base)), scores
    active = np.arange(len(base))
    total = np.zeros(len(base), np.float64)
    bounds = (
        _greedy_bounds(n, min_score, greediness) if min_score is not None else None
    )
    for j in range(n):
        idx = base[active] + offsets[j]
        term = dirs[j, 0] * level.ex[idx] + dirs[j, 1] * level.ey[idx]
        if local:
            term = np.abs(term)
        total[active] += term
        if bounds is not None:
            partial = total[active] / n
            if metric == "ignore_global_polarity":
                partial = np.abs(partial)
            active = active[partial >= bounds[j]]
            if len(active) == 0:
                break
    scores = total[active] / n
    if metric == "ignore_global_polarity":
        scores = np.abs(scores)
    return active, scores


# Memória máxima das transformadas guardadas por nível do modelo.
_POSE_CACHE_BYTES = 96 * 1024 * 1024

# Posições × pontos avaliados de uma vez (memória: ~16 bytes cada).
_GATHER_LIMIT = 2_000_000


def _score_map(
    level: _SearchLevel, model: ModelLevel, metric: str, angle: float, scale: float,
) -> np.ndarray:
    """Semelhança em todas as posições (altura × largura) de uma pose.

    Igual a _score_positions em todas as posições, sem critério de paragem,
    mas calculada como uma correlação (DFT) dos pontos do modelo com as
    direções da imagem: Re[(ex + i·ey) ⋆ (dx + i·dy)] = Σ d·e."""
    spectrum = level.direction_spectrum()
    # A transformada dos pontos de cada pose só depende do modelo e do
    # tamanho da imagem: fica guardada no modelo (Run contínuo, câmara).
    kernels = model.__dict__.setdefault("_pose_spectra", {})
    key = (float(angle), float(scale), level.dft_size)
    cached = kernels.get(key)
    if cached is None:
        points = np.rint(_transform(model.points, angle, scale)).astype(np.int64)
        dirs = _rotate_dirs(model.directions, angle).astype(np.float32)
        px, py = points[:, 0], points[:, 1]
        minx, miny = int(px.min()), int(py.min())
        kernel = np.zeros((*level.dft_size, 2), np.float32)
        np.add.at(kernel[..., 0], (py - miny, px - minx), dirs[:, 0])
        np.add.at(kernel[..., 1], (py - miny, px - minx), dirs[:, 1])
        rows = int(py.max()) - miny + 1
        transformed = cv2.dft(kernel, flags=cv2.DFT_COMPLEX_OUTPUT, nonzeroRows=rows)
        cached = (transformed, minx, miny, len(points))
        used = sum(item[0].nbytes for item in kernels.values())
        if used + transformed.nbytes <= _POSE_CACHE_BYTES:
            kernels[key] = cached
    transformed, minx, miny, count = cached
    product = cv2.mulSpectrums(spectrum, transformed, 0, conjB=True)
    correlation = cv2.idft(product, flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT)
    height, width = level.shape
    y0, x0 = level.pad + miny, level.pad + minx
    scores = correlation[y0:y0 + height, x0:x0 + width, 0].astype(np.float64)
    scores /= count
    if metric == "ignore_global_polarity":
        scores = np.abs(scores)
    return scores


def _angles(start: float, extent: float, step: float) -> np.ndarray:
    """Lista de ângulos a testar entre start e start + extent, com o passo
    dado.
    """
    if extent <= 0:
        return np.array([start])
    count = int(math.floor(extent / step + 1e-9)) + 1
    return start + np.arange(count) * step


def _scales(smin: float, smax: float, step: float) -> np.ndarray:
    """Lista de escalas a testar entre smin e smax, com o passo dado."""
    if smax <= smin:
        return np.array([smin])
    count = int(math.floor((smax - smin) / step + 1e-9)) + 1
    return smin + np.arange(count) * step


@dataclass
class ShapeMatch:
    """Uma ocorrência do modelo: posição, ângulo, escala, score, pontos e
    caixa.
    """
    x: float              # coluna da referência (nível 0)
    y: float              # linha
    angle: float          # rad, anti-horário no ecrã
    scale: float
    score: float          # 0..1
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    box: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


def find_shape_model(
    image: np.ndarray,
    model: ShapeModel,
    min_score: float = 0.7,
    num_matches: int = 1,
    max_overlap: float = 0.5,
    sub_pixel: str = "interpolation",
    num_levels: int = 0,
    greediness: float = 0.9,
    domain: np.ndarray | None = None,
) -> list[ShapeMatch]:
    """Procura as instâncias do modelo na imagem (ver o docstring do módulo).

    `domain` (máscara) restringe as posições do ponto de referência.
    """
    if sub_pixel not in SUBPIXEL:
        raise ShapeModelError(f"Modo subpíxel desconhecido: {sub_pixel}.")
    min_score = float(np.clip(min_score, 0.0, 1.0))
    greediness = float(np.clip(greediness, 0.0, 1.0))
    levels = model.num_levels if num_levels <= 0 else min(num_levels, model.num_levels)
    gray = to_gray(image)
    images = pyramid(gray, levels)
    levels = len(images)
    max_reach = [
        int(math.ceil(model.levels[l].radius * max(model.scale_max, 1.0))) + TRACK_RADIUS + 2
        for l in range(levels)
    ]
    search = [
        _prepare_level(images[l], model.min_contrast, max_reach[l])
        for l in range(levels)
    ]
    top = levels - 1
    candidates = _search_top(
        search[top], model, top, min_score, greediness, num_matches,
        None if domain is None else _mask_pyramid(domain, levels)[top],
    )
    for level in range(top - 1, -1, -1):
        candidates = [
            tracked for tracked in (
                _track(search[level], model, level, c, min_score)
                for c in candidates
            )
            if tracked is not None
        ]
        candidates = _unique(candidates, model.levels[level])
    results = []
    m0 = model.levels[0]
    for x, y, angle, scale, score in candidates:
        if sub_pixel != "none":
            x, y, angle, scale, score = _interpolate(
                search[0], model, x, y, angle, scale, score
            )
        if sub_pixel == "least_squares":
            x, y, angle, scale = _least_squares(
                search[0], model, x, y, angle, scale
            )
        if score < min_score:
            continue
        points = _transform(m0.points, angle, scale) + [x, y]
        ref = np.array([x, y]) + _transform(m0.ref_offset[None, :], angle, scale)[0]
        results.append(ShapeMatch(
            x=float(ref[0]), y=float(ref[1]), angle=float(angle), scale=float(scale),
            score=float(min(score, 1.0)), points=points,
            box=cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32))),
        ))
    return _suppress_overlaps(results, num_matches, max_overlap)


def model_score(image: np.ndarray, model: ShapeModel) -> float | None:
    """Semelhança (0-1) do modelo na pose onde foi criado, na imagem do
    modelo: a mesma medida da procura, sem rotação nem escala."""
    if model.reference is None:
        return None
    level = model.levels[0]
    origin = np.round(np.asarray(model.reference) - level.ref_offset).astype(np.int64)
    search = _prepare_level(to_gray(image), model.min_contrast,
                            int(math.ceil(level.radius)) + 2)
    height, width = search.shape
    if not (0 <= origin[0] < width and 0 <= origin[1] < height):
        return None
    base = search.flat_index(np.array([origin[0]]), np.array([origin[1]]))
    _, scores = _score_positions(search, level, model.metric, 0.0, 1.0, base)
    return float(min(scores[0], 1.0)) if len(scores) else None


def _search_top(
    level: _SearchLevel, model: ShapeModel, index: int,
    min_score: float, greediness: float, num_matches: int,
    domain: np.ndarray | None,
) -> list[tuple]:
    """Procura exaustiva no nível mais alto: todas as translações, ângulos e
    escalas; candidatos = máximos locais com s >= s_min."""
    m = model.levels[index]
    height, width = level.shape
    allowed = None
    if domain is not None and domain.shape == (height, width):
        allowed = domain.astype(bool)
    best = np.full((height, width), -1.0)
    best_pose = np.zeros((height, width, 2))
    if model.metric != "ignore_local_polarity":
        # Semelhança exata em todas as posições (correlação), sem o critério
        # de paragem: encontra o mesmo (ou mais) e é muito mais rápido.
        for angle in _angles(model.angle_start, model.angle_extent, m.angle_step):
            for scale in _scales(model.scale_min, model.scale_max, m.scale_step):
                scores = _score_map(level, m, model.metric, angle, scale)
                better = (scores >= min_score) & (scores > best)
                if allowed is not None:
                    better &= allowed
                best[better] = scores[better]
                best_pose[better] = (angle, scale)
    else:
        if allowed is not None:
            ys, xs = np.nonzero(allowed)
        else:
            ys, xs = np.mgrid[0:height, 0:width]
            ys, xs = ys.ravel(), xs.ravel()
        base = level.flat_index(xs, ys)
        for angle in _angles(model.angle_start, model.angle_extent, m.angle_step):
            for scale in _scales(model.scale_min, model.scale_max, m.scale_step):
                active, scores = _score_positions(
                    level, m, model.metric, angle, scale, base, min_score, greediness
                )
                if len(active) == 0:
                    continue
                ay, ax = ys[active], xs[active]
                better = scores > best[ay, ax]
                ay, ax = ay[better], ax[better]
                best[ay, ax] = scores[better]
                best_pose[ay, ax] = (angle, scale)
    # Máximos locais (3×3) acima do limiar.
    best32 = best.astype(np.float32)
    dilated = cv2.dilate(best32, np.ones((3, 3), np.uint8))
    peaks = np.argwhere((best >= min_score) & (best32 >= dilated))
    found = [
        (float(c), float(r), *best_pose[r, c], float(best[r, c]))
        for r, c in peaks
    ]
    found.sort(key=lambda item: item[4], reverse=True)
    return found[: max(20, 10 * num_matches)]


def _track(level: _SearchLevel, model: ShapeModel, index: int, candidate, min_score):
    """Passa um candidato ao nível inferior e procura na vizinhança da pose."""
    x, y, angle, scale, _ = candidate
    m = model.levels[index]
    upper = model.levels[index + 1]
    # Referência no nível superior -> nível atual -> origem do nível atual.
    ref = np.array([x, y]) + _transform(upper.ref_offset[None, :], angle, scale)[0]
    ref = 2.0 * ref + 0.5
    origin = ref - _transform(m.ref_offset[None, :], angle, scale)[0]
    cx, cy = int(round(origin[0])), int(round(origin[1]))
    height, width = level.shape
    dx, dy = np.meshgrid(
        np.arange(-TRACK_RADIUS, TRACK_RADIUS + 1),
        np.arange(-TRACK_RADIUS, TRACK_RADIUS + 1),
    )
    xs, ys = (cx + dx).ravel(), (cy + dy).ravel()
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys = xs[inside], ys[inside]
    if len(xs) == 0:
        return None
    base = level.flat_index(xs, ys)
    angles = [angle] if model.angle_extent <= 0 else [
        angle + k * m.angle_step for k in (-1, 0, 1)
    ]
    scales = [scale] if model.scale_max <= model.scale_min else [
        float(np.clip(scale + k * m.scale_step, model.scale_min, model.scale_max))
        for k in (-1, 0, 1)
    ]
    best = None
    for a in angles:
        for s in scales:
            active, scores = _score_positions(level, m, model.metric, a, s, base)
            k = int(np.argmax(scores))
            if best is None or scores[k] > best[4]:
                best = (float(xs[active[k]]), float(ys[active[k]]), a, s, float(scores[k]))
    if best is None or best[4] < min_score:
        return None
    return best


def _unique(candidates: list[tuple], m: ModelLevel) -> list[tuple]:
    """Candidatos que convergiram para a mesma pose contam uma vez."""
    out = []
    for c in sorted(candidates, key=lambda item: item[4], reverse=True):
        if all(
            abs(c[0] - o[0]) > 1 or abs(c[1] - o[1]) > 1
            or abs(c[2] - o[2]) > m.angle_step * 1.5
            for o in out
        ):
            out.append(c)
    return out


def _interpolate(level, model, x, y, angle, scale, score):
    """Pose subpíxel: polinómio de 2.º grau ajustado à semelhança na
    vizinhança do máximo (posição, ângulo e — se houver — escala)."""
    m = model.levels[0]
    use_angle = model.angle_extent > 0
    use_scale = model.scale_max > model.scale_min
    da = m.angle_step if use_angle else 0.0
    ds = m.scale_step if use_scale else 0.0
    ka = (-1, 0, 1) if use_angle else (0,)
    ks = (-1, 0, 1) if use_scale else (0,)
    rows, values = [], []
    xs = np.array([x - 1, x, x + 1] * 3, dtype=np.int64)
    ys = np.repeat(np.array([y - 1, y, y + 1], dtype=np.int64), 3)
    height, width = level.shape
    if xs.min() < 0 or ys.min() < 0 or xs.max() >= width or ys.max() >= height:
        return x, y, angle, scale, score
    base = level.flat_index(xs, ys)
    for i in ka:
        for j in ks:
            _, scores = _score_positions(
                level, m, model.metric, angle + i * da, scale + j * ds, base
            )
            for u, v, value in zip(xs - x, ys - y, scores):
                rows.append((u, v, i, j))
                values.append(value)
    u = np.asarray(rows, np.float64)
    names = [0, 1] + ([2] if use_angle else []) + ([3] if use_scale else [])
    u = u[:, names]
    k = u.shape[1]
    # f(u) = c + b·u + ½ uᵀ H u
    columns = [np.ones(len(u))] + [u[:, a] for a in range(k)]
    pairs = [(a, b) for a in range(k) for b in range(a, k)]
    columns += [
        (0.5 if a == b else 1.0) * u[:, a] * u[:, b] for a, b in pairs
    ]
    design = np.stack(columns, axis=1)
    coefficients, *_ = np.linalg.lstsq(design, np.asarray(values), rcond=None)
    gradient_ = coefficients[1 : 1 + k]
    hessian = np.zeros((k, k))
    for (a, b), value in zip(pairs, coefficients[1 + k :]):
        hessian[a, b] = hessian[b, a] = value
    if np.any(np.linalg.eigvalsh(hessian) >= 0):
        return x, y, angle, scale, score       # não é um máximo bem definido
    shift = -np.linalg.solve(hessian, gradient_)
    if np.any(np.abs(shift) > 1.0):
        return x, y, angle, scale, score
    peak = float(coefficients[0] + gradient_ @ shift + 0.5 * shift @ hessian @ shift)
    x += shift[0]
    y += shift[1]
    position = 2
    if use_angle:
        angle += shift[position] * da
        position += 1
    if use_scale:
        scale += shift[position] * ds
    return x, y, angle, scale, max(score, min(peak, 1.0))


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interpolação bilinear da imagem nas posições (x, y) não inteiras."""
    height, width = image.shape
    x = np.clip(x, 0, width - 1.001)
    y = np.clip(y, 0, height - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    return (
        image[y0, x0] * (1 - fx) * (1 - fy) + image[y0, x0 + 1] * fx * (1 - fy)
        + image[y0 + 1, x0] * (1 - fx) * fy + image[y0 + 1, x0 + 1] * fx * fy
    )


def _least_squares(level, model, x, y, angle, scale, iterations: int = 5):
    """Ajuste por mínimos quadrados: minimiza a soma dos quadrados das
    distâncias (na direção da normal) entre os pontos do modelo transformados
    e os pontos de aresta correspondentes na imagem."""
    m = model.levels[0]
    use_angle = model.angle_extent > 0
    use_scale = model.scale_max > model.scale_min
    amp = level.smooth
    offsets = np.arange(-2.0, 2.0001, 0.25)
    for _ in range(iterations):
        p = _transform(m.points, angle, scale) + [x, y]
        n = _rotate_dirs(m.directions, angle)
        # Perfil da amplitude ao longo da normal: máximo subpíxel (parábola).
        sx = p[:, 0][:, None] + offsets[None, :] * n[:, 0][:, None]
        sy = p[:, 1][:, None] + offsets[None, :] * n[:, 1][:, None]
        profile = _bilinear(amp, sx, sy)
        k = np.argmax(profile, axis=1)
        valid = (k > 0) & (k < len(offsets) - 1)
        valid &= profile[np.arange(len(k)), k] >= model.min_contrast
        rows = np.nonzero(valid)[0]
        if len(rows) < MIN_MODEL_POINTS:
            break
        left = profile[rows, k[rows] - 1]
        mid = profile[rows, k[rows]]
        right = profile[rows, k[rows] + 1]
        denominator = left - 2 * mid + right
        delta = np.where(np.abs(denominator) > 1e-9,
                         0.5 * (left - right) / denominator, 0.0)
        distance = offsets[k[rows]] + delta * 0.25   # q_i = p_i + distance·n_i
        nr = n[rows]
        q = m.points[rows]
        c, s_ = math.cos(angle), math.sin(angle)
        # Derivadas de T(p) = s·R(φ)·p + t
        d_angle = scale * np.stack(
            [-s_ * q[:, 0] + c * q[:, 1], -c * q[:, 0] - s_ * q[:, 1]], axis=1
        )
        d_scale = np.stack(
            [c * q[:, 0] + s_ * q[:, 1], -s_ * q[:, 0] + c * q[:, 1]], axis=1
        )
        columns = [nr[:, 0], nr[:, 1]]
        if use_angle:
            columns.append(np.sum(nr * d_angle, axis=1))
        if use_scale:
            columns.append(np.sum(nr * d_scale, axis=1))
        jacobian = np.stack(columns, axis=1)
        step, *_ = np.linalg.lstsq(jacobian, distance, rcond=None)
        if np.any(~np.isfinite(step)) or np.hypot(step[0], step[1]) > 2.0:
            break
        x += step[0]
        y += step[1]
        position = 2
        if use_angle:
            angle += step[position]
            position += 1
        if use_scale:
            scale += step[position]
        if np.max(np.abs(step)) < 1e-4:
            break
    return x, y, angle, scale


def _suppress_overlaps(
    matches: list[ShapeMatch], num_matches: int, max_overlap: float
) -> list[ShapeMatch]:
    """Elimina instâncias que se sobrepõem mais do que `max_overlap`
    (retângulo envolvente mínimo do modelo), ficando a de maior semelhança."""
    kept: list[ShapeMatch] = []
    for match in sorted(matches, key=lambda item: item.score, reverse=True):
        rect = cv2.minAreaRect(match.points.astype(np.float32))
        area = rect[1][0] * rect[1][1]
        overlapping = False
        for other in kept:
            other_rect = cv2.minAreaRect(other.points.astype(np.float32))
            kind, region = cv2.rotatedRectangleIntersection(rect, other_rect)
            if kind == cv2.INTERSECT_NONE or region is None:
                continue
            inter = cv2.contourArea(cv2.convexHull(region))
            smaller = min(area, other_rect[1][0] * other_rect[1][1])
            if smaller > 0 and inter / smaller > max_overlap:
                overlapping = True
                break
        if not overlapping:
            kept.append(match)
        if num_matches > 0 and len(kept) >= num_matches:
            break
    return kept
