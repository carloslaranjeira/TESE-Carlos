"""Ajuste de primitivas geométricas (retas e arcos) a contornos subpixel.

Método
------
Segue a abordagem do HALCON e da literatura de Steger:

* C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
  Applications*, 2.ª ed., Wiley-VCH, 2018, secção 3.8 («Segmentation and
  Fitting of Geometric Primitives»);
* operadores do HALCON ``segment_contours_xld`` (modo ``'lines_circles'``),
  ``fit_line_contour_xld`` e ``fit_circle_contour_xld`` (algoritmo
  ``'tukey'``/``'geometric'``, ``ClippingEndPoints``, ``Iterations``,
  ``ClippingFactor``) e ``intersection_lines``;
* U. Ramer, «An iterative procedure for the polygonal approximation of plane
  curves», *Computer Graphics and Image Processing* 1(3), 1972.

Divisão de tarefas: a DETEÇÃO (Canny-Steger, Roberts-Zernike, ou o
RANSAC / B-snake quando escolhidos) dá os contornos subpíxel já ligados,
abertos ou fechados. Este módulo só faz o ajuste matemático e os cálculos
que dele saem; não procura nem corrige pontos de aresta.

O contorno subpixel passa por quatro passos:

1. **Segmentação** (como ``segment_contours_xld``): o contorno é suavizado
   (só para esta decisão) e aproximado por um polígono com o algoritmo de
   Ramer. Os troços seguidos que, juntos, ainda são uma reta ou um arco de
   circunferência dentro da tolerância juntam-se numa só primitiva. Assim,
   um furo redondo é um arco (e não 17 retas) e um rasgo fica com 2 retas
   e 2 arcos.
2. **Ajuste robusto** de cada primitiva (como ``fit_line_contour_xld`` /
   ``fit_circle_contour_xld``): mínimos quadrados *ortogonais* (distância
   geométrica ao ponto, não só em y) repetidos com pesos (IRLS, MVAA
   3.8.1): σ dos desvios estimado pela mediana, σ = mediana(|δ|)/0,6745;
   a 1.ª iteração usa os pesos de Huber e as seguintes os de Tukey — o
   Tukey põe peso 0 nos pontos afastados e precisa de partir de uma
   estimativa já robusta. A circunferência é ajustada pela distância
   geométrica (Gauss-Newton a partir do ajuste algébrico de Kåsa). Os
   pontos das pontas de cada troço não entram (``ClippingEndPoints``),
   porque nos cantos a aresta está arredondada pelo desfoque da ótica e
   pela suavização da deteção.
3. **Vértices**: cada vértice é a **interseção** das primitivas vizinhas
   (como ``intersection_lines``), e não as pontas soltas dos segmentos.
   As pontas soltas deixavam, em cada canto, uma «aresta» de ligação de
   alguns píxeis e encurtavam as arestas reais.
4. **Medidas**: comprimento de cada reta (de vértice a vértice), raio e
   comprimento de cada arco, área e perímetro do contorno formado pelas
   primitivas (área só nos contornos fechados).

Contornos abertos (ex.: uma aresta que sai da imagem ou da ROI) são
segmentados e ajustados da mesma forma; as pontas da primeira e da última
primitiva são as projeções das pontas do contorno.

Todas as distâncias estão em píxeis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

# ---------------------------------------------------------------------------
# Parâmetros (os nomes seguem os do HALCON; valores para contornos subpixel
# de imagens em retroiluminação ou com bom contraste).
# ---------------------------------------------------------------------------

# Suavização do contorno usada só na segmentação (HALCON: SmoothCont = 5).
# Tira o «degrau» dos píxeis sem mexer nos pontos que são ajustados.
SMOOTH_CONT = 5

# Tolerância do Ramer (HALCON: MaxLineDist1/MaxLineDist2): distância máxima
# de um ponto à corda do seu troço no polígono inicial.
MAX_LINE_DIST = 2.0

# Tolerância para um conjunto de pontos «ser» uma reta ou um arco: a maior
# distância de um ponto (sem as pontas do troço) à primitiva ajustada. Fica
# acima do ruído do Steger (≈0,1–0,2 px de rms, ≈0,6 px no máximo) e abaixo
# do desvio de um canto ou de um detalhe real (ex.: o lado de um escatel,
# que num critério por percentil «desaparecia» dentro de um arco grande).
LINE_TOLERANCE = 1.0
ARC_TOLERANCE = 1.0

# Pontos de cada ponta do troço que não entram no ajuste (HALCON:
# ClippingEndPoints, em número de pontos; os contornos subpíxel têm ≈1
# ponto por píxel). O HALCON usa 0 por omissão; aqui 3, porque cada troço
# acaba num canto, onde a aresta está arredondada.
CLIPPING_END_POINTS = 3

# Ajuste robusto (HALCON: Iterations = 5, ClippingFactor = 2.0). Os
# pontos mais longe do que ClippingFactor·σ têm peso 0 (Tukey) ou reduzido
# (Huber); σ = mediana(|δ|)/0,6745.
ITERATIONS = 5
CLIPPING_FACTOR = 2.0

# Um contorno é fechado se as pontas estiverem a esta distância (px).
CLOSED_DISTANCE = 3.0

# Primitivas mais curtas do que isto (em geral o próprio arredondamento de
# um canto) são retiradas: o vértice fica na interseção das vizinhas.
MIN_PRIMITIVE_LENGTH = 4.0

# Um arco só é aceite se o raio for razoável face ao tamanho do troço;
# raios enormes são, na prática, retas.
MAX_RADIUS_FACTOR = 50.0

# Uma reta é tangente a um arco se a distância do centro à reta difere do
# raio menos do que isto (px): o vértice é então o ponto de tangência.
TANGENT_TOLERANCE = 0.5

# Passo (em píxeis de comprimento de arco) com que os arcos são amostrados
# no contorno final (para a área e para o desenho).
ARC_SAMPLING_STEP = 1.0


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
@dataclass
class Primitive:
    """Uma reta ou um arco ajustado a um troço do contorno.

    ``start`` e ``end`` são os vértices (interseções com as primitivas
    vizinhas), pela ordem do contorno. Nos arcos, ``center``/``radius`` são
    os da circunferência ajustada e ``sweep`` é o ângulo varrido (rad, com
    sinal: o sentido em que o contorno percorre o arco).
    """

    kind: str                           # "line" ou "arc"
    start: np.ndarray
    end: np.ndarray
    rms: float                          # erro quadrático médio do ajuste (px)
    point: np.ndarray | None = None     # reta: um ponto da reta
    direction: np.ndarray | None = None  # reta: vetor unitário
    center: np.ndarray | None = None    # arco: centro (x, y)
    radius: float | None = None         # arco: raio
    sweep: float = 0.0                  # arco: ângulo varrido (rad)
    # Pontos do contorno (x, y) a que a primitiva foi ajustada (o troço da
    # segmentação, com as pontas): o union_collinear junta os de duas retas.
    points: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def length(self) -> float:
        """Comprimento: de vértice a vértice (reta) ou ao longo do arco."""
        if self.kind == "arc":
            return abs(self.sweep) * float(self.radius)
        return float(np.linalg.norm(self.end - self.start))


@dataclass
class ContourFit:
    """Resultado do ajuste de um contorno (fechado ou aberto)."""

    primitives: list[Primitive]
    outline: np.ndarray                 # contorno (x, y) formado pelas primitivas
    full_circle: bool = False           # o contorno todo é uma circunferência
    closed: bool = True                 # contorno fechado (tem área)
    lines: list[Primitive] = field(init=False)
    arcs: list[Primitive] = field(init=False)

    def __post_init__(self):
        self.lines = [p for p in self.primitives if p.kind == "line"]
        self.arcs = [p for p in self.primitives if p.kind == "arc"]

    @property
    def perimeter(self) -> float:
        """Perímetro: soma dos comprimentos das primitivas (exato nos arcos)."""
        return float(sum(p.length for p in self.primitives))

    @property
    def area(self) -> float:
        """Área do contorno formado pelas retas e pelos arcos (fórmula de
        Gauss). 0 num contorno aberto."""
        if not self.closed:
            return 0.0
        x, y = self.outline[:, 0], self.outline[:, 1]
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def shifted_fit(fit: ContourFit, dx: float, dy: float) -> ContourFit:
    """O mesmo ajuste deslocado de (dx, dy): retas, arcos e contorno."""
    from dataclasses import replace  # noqa: PLC0415

    offset = np.array([dx, dy], dtype=np.float64)

    def move(value):
        return None if value is None else np.asarray(value, dtype=np.float64) + offset

    primitives = [
        replace(p, start=move(p.start), end=move(p.end), point=move(p.point),
                center=move(p.center), points=move(p.points))
        for p in fit.primitives
    ]
    return ContourFit(primitives, np.asarray(fit.outline, dtype=np.float64) + offset,
                      full_circle=fit.full_circle, closed=fit.closed)


# ---------------------------------------------------------------------------
# Ajuste robusto de uma reta e de uma circunferência
# ---------------------------------------------------------------------------
def _robust_scale(residuals: np.ndarray) -> float:
    """σ robusto dos desvios (MVAA 3.8.1): mediana(|δ|)/0,6745."""
    return float(np.median(np.abs(residuals))) / 0.6745


def _huber_weights(residuals: np.ndarray) -> np.ndarray:
    """Pesos de Huber: w = 1 se |δ| ≤ τ, senão τ/|δ|, com τ = ClippingFactor·σ.
    Reduz, sem anular, o peso dos pontos afastados."""
    limit = CLIPPING_FACTOR * _robust_scale(residuals)
    if limit <= 1e-12:
        return np.ones(len(residuals))
    magnitude = np.abs(residuals)
    weights = np.ones(len(residuals))
    far = magnitude > limit
    weights[far] = limit / magnitude[far]
    return weights


def _tukey_weights(residuals: np.ndarray) -> np.ndarray:
    """Pesos de Tukey (biweight): w = (1 − (δ/τ)²)² se |δ| ≤ τ, senão 0,
    com τ = ClippingFactor·σ. Os pontos afastados deixam de contar."""
    limit = CLIPPING_FACTOR * _robust_scale(residuals)
    if limit <= 1e-12:
        return np.ones(len(residuals))
    ratio = residuals / limit
    weights = (1.0 - ratio**2) ** 2
    weights[np.abs(ratio) >= 1.0] = 0.0
    return weights


def _irls_weights(residuals: np.ndarray, iteration: int) -> np.ndarray:
    """Pesos da iteração `iteration` (0, 1, ...): Huber na primeira (parte
    do ajuste não ponderado, que os pontos afastados ainda puxam), Tukey
    nas seguintes."""
    return _huber_weights(residuals) if iteration == 0 else _tukey_weights(residuals)


def _weighted_line(points: np.ndarray, weights: np.ndarray):
    """Reta de mínimos quadrados ortogonais (regressão total) com pesos:
    passa no centro de massa e segue o vetor próprio maior da covariância."""
    total = float(weights.sum())
    if total <= 0:
        weights = np.ones(len(points))
        total = float(len(points))
    center = (points * weights[:, None]).sum(axis=0) / total
    centered = points - center
    covariance = (centered * weights[:, None]).T @ centered / total
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    return center, direction / np.linalg.norm(direction)


def _line_residuals(points: np.ndarray, center: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Distância (com sinal) de cada ponto à reta."""
    normal = np.array([-direction[1], direction[0]])
    return (points - center) @ normal


def fit_line(points: np.ndarray):
    """Reta robusta a um conjunto de pontos (``fit_line_contour_xld``,
    algoritmo 'tukey'): primeiro mínimos quadrados ortogonais simples e
    depois ITERATIONS repetições com pesos (Huber na 1.ª, Tukey nas outras).

    Devolve (ponto, direção unitária, desvios de todos os pontos).
    """
    points = np.asarray(points, dtype=np.float64)
    weights = np.ones(len(points))
    center, direction = _weighted_line(points, weights)
    for iteration in range(ITERATIONS):
        residuals = _line_residuals(points, center, direction)
        weights = _irls_weights(residuals, iteration)
        if weights.sum() < 2:
            break
        center, direction = _weighted_line(points, weights)
    return center, direction, _line_residuals(points, center, direction)


def _algebraic_circle(points: np.ndarray, weights: np.ndarray):
    """Circunferência algébrica de Kåsa (com pesos): ponto de partida do
    ajuste geométrico. Resolve x² + y² = 2a·x + 2b·y + c."""
    x, y = points[:, 0], points[:, 1]
    root = np.sqrt(weights)
    matrix = np.column_stack([2 * x, 2 * y, np.ones(len(x))]) * root[:, None]
    target = (x**2 + y**2) * root
    (a, b, c), *_ = np.linalg.lstsq(matrix, target, rcond=None)
    radius = math.sqrt(max(c + a * a + b * b, 1e-12))
    return np.array([a, b]), radius


def _geometric_circle(points, weights, center, radius, steps: int = 10):
    """Ajuste geométrico da circunferência (Gauss-Newton com pesos):
    minimiza Σ w·(|p − c| − r)², a distância real dos pontos à
    circunferência (``fit_circle_contour_xld``, 'geometric'). O ajuste de
    Kåsa sozinho tem viés em arcos curtos; este não."""
    for _ in range(steps):
        offset = points - center
        distance = np.maximum(np.linalg.norm(offset, axis=1), 1e-12)
        residuals = distance - radius
        jacobian = np.column_stack([
            -offset[:, 0] / distance, -offset[:, 1] / distance, -np.ones(len(points)),
        ])
        root = np.sqrt(weights)
        step, *_ = np.linalg.lstsq(jacobian * root[:, None], -residuals * root, rcond=None)
        center = center + step[:2]
        radius = radius + step[2]
        if np.linalg.norm(step) < 1e-6:
            break
    return center, abs(radius)


def _circle_residuals(points, center, radius) -> np.ndarray:
    """Distância (com sinal) de cada ponto à circunferência."""
    return np.linalg.norm(points - center, axis=1) - radius


def fit_circle_geometric(points: np.ndarray):
    """Circunferência geométrica sem pesos (``fit_circle_contour_xld``,
    'geometric'): Kåsa como ponto de partida e depois Gauss-Newton sobre a
    distância real dos pontos à circunferência. Usada quando o contorno todo
    é uma circunferência (furo, disco): sem pontos afastados a descontar, os
    pesos de Tukey só puxariam o raio para os desvios não simétricos dos
    pontos de aresta.

    Devolve (centro, raio, desvios de todos os pontos).
    """
    points = np.asarray(points, dtype=np.float64)
    weights = np.ones(len(points))
    center, radius = _algebraic_circle(points, weights)
    center, radius = _geometric_circle(points, weights, center, radius)
    return center, radius, _circle_residuals(points, center, radius)


def fit_circle_robust(points: np.ndarray):
    """Circunferência robusta (``fit_circle_contour_xld``, 'geotukey'):
    Kåsa → geométrico → ITERATIONS repetições com pesos (Huber na 1.ª,
    Tukey nas outras).

    Devolve (centro, raio, desvios de todos os pontos).
    """
    points = np.asarray(points, dtype=np.float64)
    weights = np.ones(len(points))
    center, radius = _algebraic_circle(points, weights)
    center, radius = _geometric_circle(points, weights, center, radius)
    for iteration in range(ITERATIONS):
        weights = _irls_weights(_circle_residuals(points, center, radius), iteration)
        if weights.sum() < 3:
            break
        center, radius = _geometric_circle(points, weights, center, radius)
    return center, radius, _circle_residuals(points, center, radius)


# ---------------------------------------------------------------------------
# 1. Segmentação (Ramer + junção em retas e arcos)
# ---------------------------------------------------------------------------
def _smooth_closed(points: np.ndarray, window: int) -> np.ndarray:
    """Média móvel circular (contorno fechado), só para a segmentação."""
    if window < 2 or len(points) < window:
        return points
    kernel = np.ones(window) / window
    half = window // 2
    padded = np.concatenate([points[-half:], points, points[:half]])
    return np.column_stack([
        np.convolve(padded[:, k], kernel, mode="valid")[: len(points)] for k in range(2)
    ])


def _smooth_open(points: np.ndarray, window: int) -> np.ndarray:
    """Média móvel num contorno aberto (as pontas repetem-se), só para a
    segmentação."""
    if window < 2 or len(points) < window:
        return points
    kernel = np.ones(window) / window
    half = window // 2
    padded = np.concatenate([np.repeat(points[:1], half, 0), points,
                             np.repeat(points[-1:], half, 0)])
    return np.column_stack([
        np.convolve(padded[:, k], kernel, mode="valid")[: len(points)] for k in range(2)
    ])


def _ramer(points: np.ndarray, first: int, last: int, tolerance: float) -> list[int]:
    """Algoritmo de Ramer (Douglas-Peucker) num troço aberto: índices dos
    vértices entre `first` e `last` (exclusive) em que o troço tem de ser
    partido para nenhum ponto ficar a mais de `tolerance` da sua corda."""
    vertices = []
    stack = [(first, last)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        chord = points[b] - points[a]
        length = float(np.linalg.norm(chord))
        inner = points[a + 1 : b]
        if length < 1e-9:
            distances = np.linalg.norm(inner - points[a], axis=1)
        else:
            normal = np.array([-chord[1], chord[0]]) / length
            distances = np.abs((inner - points[a]) @ normal)
        k = int(np.argmax(distances))
        if distances[k] > tolerance:
            split = a + 1 + k
            vertices.append(split)
            stack.extend([(a, split), (split, b)])
    return vertices


def _ramer_closed(points: np.ndarray, tolerance: float) -> list[int]:
    """Ramer num contorno fechado: começa nos dois pontos mais afastados
    (cada metade é um troço aberto) e devolve os vértices por ordem."""
    first = 0
    second = int(np.argmax(np.linalg.norm(points - points[first], axis=1)))
    closed = np.concatenate([points, points[:1]])
    end = len(points)
    vertices = [first, second]
    vertices += _ramer(closed, first, second, tolerance)
    vertices += [v % end for v in _ramer(closed, second, end, tolerance)]
    return sorted(set(vertices))


def _turning_angle(points: np.ndarray, before: int, at: int, after: int) -> float:
    """Ângulo de viragem do contorno num vértice (0 = segue a direito)."""
    u = points[at] - points[before]
    v = points[after] - points[at]
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv))))


def _cyclic_slice(points: np.ndarray, start: int, end: int) -> np.ndarray:
    """Pontos de `start` a `end` (inclusive) num contorno fechado."""
    if end >= start:
        return points[start : end + 1]
    return np.concatenate([points[start:], points[: end + 1]])


def _clip_ends(points: np.ndarray, count: int = CLIPPING_END_POINTS) -> np.ndarray:
    """Tira `count` pontos de cada ponta do troço (``ClippingEndPoints``).
    Num troço curto fica pelo menos metade dos pontos."""
    if count <= 0 or len(points) < 6:
        return points
    count = min(count, len(points) // 4)
    return points[count : len(points) - count]


def _classify(points: np.ndarray) -> str | None:
    """'line' se os pontos são uma reta, 'arc' se são um arco de
    circunferência (e não uma reta), None se não são nem uma nem outra.
    O critério é o desvio máximo dos pontos sem as pontas do troço."""
    clipped = _clip_ends(points)
    if len(clipped) < 3:
        return "line"
    *_, residuals = fit_line(clipped)
    if np.abs(residuals).max() <= LINE_TOLERANCE:
        return "line"
    if len(clipped) < 5:
        return None
    try:
        center, radius, residuals = fit_circle_robust(clipped)
    except (np.linalg.LinAlgError, ValueError):
        return None
    chord = float(np.linalg.norm(points[-1] - points[0]))
    span = max(chord, float(np.ptp(points, axis=0).max()))
    if (
        np.isfinite(radius)
        and radius <= MAX_RADIUS_FACTOR * max(span, 1.0)
        and np.abs(residuals).max() <= ARC_TOLERANCE
    ):
        return "arc"
    return None


def segment_contour(contour: np.ndarray, closed: bool = True) -> list[tuple[int, int, str]]:
    """Divide um contorno em retas e arcos (``segment_contours_xld``,
    'lines_circles'). Devolve (índice inicial, índice final, tipo) de cada
    troço, pela ordem do contorno (o final de um é o inicial do seguinte).
    """
    points = np.asarray(contour, dtype=np.float64)
    if closed:
        smooth = _smooth_closed(points, SMOOTH_CONT)
        vertices = _ramer_closed(smooth, MAX_LINE_DIST)
        if len(vertices) < 2:
            return []
        # Começa no canto mais vivo: assim nenhuma primitiva fica partida
        # pelo ponto onde o contorno «começa».
        turns = [
            _turning_angle(smooth, vertices[k - 1], vertices[k], vertices[(k + 1) % len(vertices)])
            for k in range(len(vertices))
        ]
        first = int(np.argmax(turns))
        vertices = vertices[first:] + vertices[:first]
        pieces = [(vertices[k], vertices[(k + 1) % len(vertices)]) for k in range(len(vertices))]
    else:
        # Contorno aberto: Ramer de ponta a ponta, sem dar a volta.
        smooth = _smooth_open(points, SMOOTH_CONT)
        last = len(points) - 1
        vertices = [0] + sorted(_ramer(smooth, 0, last, MAX_LINE_DIST)) + [last]
        pieces = list(zip(vertices[:-1], vertices[1:]))

    # Junta troços seguidos enquanto, juntos, continuam a ser uma reta ou um
    # arco: retas colineares partidas pelo ruído e os vários troços em que o
    # Ramer parte uma circunferência.
    result = []
    k = 0
    while k < len(pieces):
        start, end = pieces[k]
        kind = _classify(_cyclic_slice(points, start, end)) or "line"
        j = k + 1
        while j < len(pieces):
            candidate = _classify(_cyclic_slice(points, start, pieces[j][1]))
            if candidate is None:
                break
            kind, end = candidate, pieces[j][1]
            j += 1
        result.append((start, end, kind))
        k = j
    # Num contorno fechado a última primitiva também pode continuar na
    # primeira (ex.: um rasgo, sem cantos vivos, «começa» a meio de um arco).
    while closed and len(result) > 2:
        last_start, _last_end, _ = result[-1]
        _first_start, first_end, _ = result[0]
        candidate = _classify(_cyclic_slice(points, last_start, first_end))
        if candidate is None:
            break
        result = [(last_start, first_end, candidate)] + result[1:-1]
    return result


# ---------------------------------------------------------------------------
# 2–3. Ajuste de cada primitiva e vértices nas interseções
# ---------------------------------------------------------------------------
def _fit_piece(points: np.ndarray, kind: str) -> Primitive | None:
    """Ajusta a primitiva ao troço (sem as pontas). Os vértices ainda não
    estão definidos: ficam, por agora, nas pontas do troço."""
    clipped = _clip_ends(points)
    if kind == "arc":
        center, radius, residuals = fit_circle_robust(clipped)
        # Sentido em que o contorno percorre o arco (ângulo com sinal).
        angles = np.unwrap(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
        return Primitive(
            "arc", points[0].copy(), points[-1].copy(),
            float(np.sqrt(np.mean(residuals**2))),
            center=center, radius=float(radius), sweep=float(angles[-1] - angles[0]),
            points=points.copy(),
        )
    point, direction, residuals = fit_line(clipped)
    # A direção segue o sentido do contorno.
    if (points[-1] - points[0]) @ direction < 0:
        direction = -direction
    return Primitive(
        "line", points[0].copy(), points[-1].copy(),
        float(np.sqrt(np.mean(residuals**2))), point=point, direction=direction,
        points=points.copy(),
    )


def _project(primitive: Primitive, q: np.ndarray) -> np.ndarray:
    """Ponto da primitiva mais próximo de q."""
    if primitive.kind == "line":
        return primitive.point + ((q - primitive.point) @ primitive.direction) * primitive.direction
    offset = q - primitive.center
    norm = np.linalg.norm(offset)
    if norm < 1e-12:
        return primitive.center + np.array([primitive.radius, 0.0])
    return primitive.center + offset / norm * primitive.radius


def _line_circle(line: Primitive, circle: Primitive) -> list[np.ndarray]:
    """Interseções reta–circunferência (0, 1 ou 2 pontos)."""
    d = line.direction
    f = line.point - circle.center
    b = 2 * float(f @ d)
    c = float(f @ f) - circle.radius**2
    disc = b * b - 4 * c
    if disc < 0:
        return []
    root = math.sqrt(disc)
    return [line.point + t * d for t in ((-b - root) / 2, (-b + root) / 2)]


def _circle_circle(a: Primitive, b: Primitive) -> list[np.ndarray]:
    """Interseções circunferência–circunferência (0, 1 ou 2 pontos)."""
    delta = b.center - a.center
    distance = float(np.linalg.norm(delta))
    if distance < 1e-9 or distance > a.radius + b.radius or distance < abs(a.radius - b.radius):
        return []
    along = (a.radius**2 - b.radius**2 + distance**2) / (2 * distance)
    height = math.sqrt(max(a.radius**2 - along**2, 0.0))
    base = a.center + along * delta / distance
    normal = np.array([-delta[1], delta[0]]) / distance
    return [base + height * normal, base - height * normal]


def _vertex(previous: Primitive, following: Primitive, junction: np.ndarray) -> np.ndarray:
    """Vértice entre duas primitivas seguidas: a sua interseção (como o
    ``intersection_lines`` do HALCON). `junction` é o ponto do contorno onde
    os troços se tocam; serve para escolher entre duas interseções e como
    recurso quando as primitivas não se cortam (ex.: reta tangente a um
    arco, com ruído) ou são quase paralelas."""
    if previous.kind == "line" and following.kind == "line":
        cross = previous.direction[0] * following.direction[1] - previous.direction[1] * following.direction[0]
        if abs(cross) > math.sin(math.radians(1.0)):
            delta = following.point - previous.point
            t = (delta[0] * following.direction[1] - delta[1] * following.direction[0]) / cross
            return previous.point + t * previous.direction
        candidates = []
    elif previous.kind == "line" or following.kind == "line":
        line, arc = (previous, following) if previous.kind == "line" else (following, previous)
        # Reta tangente ao arco (ex.: os lados de um rasgo): perto da
        # tangência a reta e o arco quase coincidem, as interseções (se as
        # houver, por causa do ruído) ficam mal definidas e o ponto de
        # junção da segmentação está deslocado alguns píxeis para dentro do
        # arco. O vértice é o ponto de tangência: a projeção do centro na reta.
        foot = _project(line, arc.center)
        if abs(float(np.linalg.norm(foot - arc.center)) - arc.radius) <= TANGENT_TOLERANCE:
            return foot
        candidates = _line_circle(line, arc)
    else:
        candidates = _circle_circle(previous, following)
    limit = max(5.0, 3.0 * CLIPPING_END_POINTS)
    if candidates:
        best = min(candidates, key=lambda p: float(np.linalg.norm(p - junction)))
        if np.linalg.norm(best - junction) <= limit:
            return best
    # Sem interseção perto: o meio das projeções do ponto de junção.
    return (_project(previous, junction) + _project(following, junction)) / 2


def _arc_sweep_to(arc: Primitive, start: np.ndarray, end: np.ndarray) -> float:
    """Ângulo varrido de `start` a `end` no sentido em que o contorno
    percorre o arco (o mais próximo do ângulo varrido pelos pontos)."""
    a0 = math.atan2(start[1] - arc.center[1], start[0] - arc.center[0])
    a1 = math.atan2(end[1] - arc.center[1], end[0] - arc.center[0])
    raw = a1 - a0
    options = [raw + 2 * math.pi * m for m in range(-2, 3)]
    return min(options, key=lambda value: abs(value - arc.sweep))


def _arc_points(arc: Primitive) -> np.ndarray:
    """Pontos do arco de `start` a `end` (sem o último), de
    ARC_SAMPLING_STEP em ARC_SAMPLING_STEP píxeis."""
    a0 = math.atan2(arc.start[1] - arc.center[1], arc.start[0] - arc.center[0])
    count = max(4, int(abs(arc.sweep) * arc.radius / ARC_SAMPLING_STEP))
    angles = a0 + arc.sweep * np.arange(count) / count
    return arc.center + arc.radius * np.column_stack([np.cos(angles), np.sin(angles)])


def primitive_points(primitive: Primitive) -> np.ndarray:
    """Pontos (x, y) para desenhar uma primitiva: a reta pelos dois
    extremos; o arco amostrado de ARC_SAMPLING_STEP em ARC_SAMPLING_STEP
    píxeis, do início ao fim (inclusive)."""
    if primitive.kind == "line":
        return np.array([primitive.start, primitive.end], dtype=np.float64)
    return np.vstack([_arc_points(primitive), primitive.end])


def fit_contour(contour: np.ndarray) -> ContourFit | None:
    """Ajusta retas e arcos a um contorno (x, y), fechado ou aberto, e
    devolve as primitivas com os vértices nas interseções. None se não for
    possível (contorno demasiado pequeno ou degenerado)."""
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) < 8:
        return None
    # Sem pontos repetidos seguidos (o Ramer e as tangentes não gostam).
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
    points = points[keep]
    closed = float(np.linalg.norm(points[-1] - points[0])) <= CLOSED_DISTANCE
    if not closed:
        return _fit_open(points)
    if float(np.linalg.norm(points[-1] - points[0])) <= 1e-9:
        points = points[:-1]  # fechado com o 1.º ponto repetido no fim

    # O contorno todo é uma circunferência (ex.: um furo)? Uma só primitiva,
    # pelo ajuste geométrico sem pesos (o círculo do Ø da medição, do
    # get_contour_circle e dos blobs redondos).
    try:
        center, radius, residuals = fit_circle_geometric(points)
        # Uma circunferência completa: os pontos têm de dar a volta (a sua
        # extensão é ~2r). Pontos quase colineares dão um raio enorme com
        # resíduos pequenos e não são um círculo.
        if (np.abs(residuals).max() <= ARC_TOLERANCE
                and float(np.ptp(points, axis=0).max()) >= radius):
            arc = Primitive(
                "arc", points[0].copy(), points[0].copy(),
                float(np.sqrt(np.mean(residuals**2))),
                center=center, radius=float(radius), sweep=2 * math.pi,
            )
            arc.start = arc.end = _project(arc, points[0])
            return ContourFit([arc], _arc_points(arc), full_circle=True)
    except (np.linalg.LinAlgError, ValueError):
        pass

    pieces = segment_contour(points)
    primitives: list[Primitive] = []
    junctions: list[np.ndarray] = []
    for start, end, kind in pieces:
        piece = _cyclic_slice(points, start, end)
        if len(piece) < 3:
            continue
        try:
            primitive = _fit_piece(piece, kind)
        except (np.linalg.LinAlgError, ValueError):
            primitive = None
        if primitive is None:
            continue
        primitives.append(primitive)
        junctions.append(points[start].copy())
    if len(primitives) < 2:
        return None
    return _assemble(primitives, junctions, closed=True)


def _assemble(primitives: list[Primitive], junctions: list[np.ndarray], closed: bool,
              first: np.ndarray | None = None, last: np.ndarray | None = None,
              ) -> ContourFit | None:
    """Vértices e contorno final a partir das primitivas ajustadas.

    Cada vértice é a interseção de uma primitiva com a anterior (`junctions`:
    o ponto do contorno onde os troços se tocam). Repete-se depois de
    retirar as primitivas curtas demais (o arredondamento de um canto). Num
    contorno aberto as pontas são as projeções de `first` e `last` (as pontas
    do contorno) na primeira e na última primitiva."""
    for _ in range(3):
        count = len(primitives)
        if closed:
            vertices = [
                _vertex(primitives[k - 1], primitives[k], junctions[k]) for k in range(count)
            ]
            vertices.append(vertices[0])
        else:
            vertices = [_project(primitives[0], first)]
            vertices += [_vertex(primitives[k - 1], primitives[k], junctions[k])
                         for k in range(1, count)]
            vertices.append(_project(primitives[-1], last))
        for k, primitive in enumerate(primitives):
            primitive.start, primitive.end = vertices[k], vertices[k + 1]
            if primitive.kind == "arc":
                primitive.sweep = _arc_sweep_to(primitive, primitive.start, primitive.end)
        short = [
            k for k, p in enumerate(primitives)
            if p.length < MIN_PRIMITIVE_LENGTH and len(primitives) > (3 if closed else 1)
        ]
        if not short:
            break
        drop = set(short)
        primitives = [p for k, p in enumerate(primitives) if k not in drop]
        junctions = [j for k, j in enumerate(junctions) if k not in drop]
        if not primitives:
            return None
    if closed and (len(primitives) < 2 or (
            len(primitives) == 2 and all(p.kind == "line" for p in primitives))):
        return None
    return ContourFit(primitives, _outline(primitives, closed=closed), closed=closed)


def _outline(primitives: list[Primitive], closed: bool = True) -> np.ndarray:
    """Contorno formado pelas primitivas: vértices das retas e pontos dos
    arcos (aberto: também a ponta final)."""
    outline = []
    for primitive in primitives:
        if primitive.kind == "arc":
            outline.extend(_arc_points(primitive))
        else:
            outline.append(primitive.start)
    if not closed:
        outline.append(primitives[-1].end)
    return np.asarray(outline, dtype=np.float64)


def _fit_open(points: np.ndarray) -> ContourFit | None:
    """Ajuste de um contorno aberto: como no fechado, mas sem dar a volta.
    As pontas são as projeções das pontas do contorno nas primitivas."""
    pieces = segment_contour(points, closed=False)
    primitives: list[Primitive] = []
    junctions: list[np.ndarray] = []
    for start, end, kind in pieces:
        piece = points[start : end + 1]
        if len(piece) < 3:
            continue
        try:
            primitive = _fit_piece(piece, kind)
        except (np.linalg.LinAlgError, ValueError):
            primitive = None
        if primitive is None:
            continue
        primitives.append(primitive)
        junctions.append(points[start].copy())
    if not primitives:
        return None
    return _assemble(primitives, junctions, closed=False, first=points[0], last=points[-1])


# ---------------------------------------------------------------------------
# 5. União de retas colineares (HALCON: union_collinear_contours_xld)
# ---------------------------------------------------------------------------
# Valores por omissão: os do HALCON para a falha entre pontas (MaxDistAbs =
# 10 px, MaxDistRel = 1) e para o desvio lateral (MaxShift = 2 px). O ângulo
# máximo do HALCON (MaxAngle = 0,785 rad = 45°) serve para juntar troços
# antes de ajustar; aqui as retas já estão ajustadas e um canto real de
# poucos graus (ex.: um chanfro) não pode desaparecer: 5°.
UNION_MAX_DIST_ABS = 10.0
UNION_MAX_DIST_REL = 1.0
UNION_MAX_SHIFT = 2.0
UNION_MAX_ANGLE = 5.0           # graus


def _line_extent(line: Primitive) -> tuple[np.ndarray, np.ndarray]:
    """Pontas da reta ajustada à extensão dos seus pontos (projeções do
    primeiro e do último ponto do troço na reta)."""
    return _project(line, line.points[0]), _project(line, line.points[-1])


def _distance_to_line(line: Primitive, q: np.ndarray) -> float:
    """Distância perpendicular de q à reta (infinita)."""
    offset = q - line.point
    return abs(float(offset[0] * line.direction[1] - offset[1] * line.direction[0]))


def _collinear(a: Primitive, b: Primitive, max_dist_abs: float, max_dist_rel: float,
               max_shift: float, max_angle: float) -> bool:
    """As retas seguidas `a` e `b` são a mesma reta? (critérios do
    union_collinear_contours_xld)

    * ângulo entre as direções (no sentido do contorno) <= max_angle (graus);
    * desvio lateral: as pontas de cada reta, a menos de max_shift px da
      outra reta (prolongada);
    * falha entre o fim de `a` e o início de `b` <= max_dist_abs px e <=
      max_dist_rel x o comprimento da mais longa (em geral 0: os troços
      seguidos tocam-se; só há falha se um troço curto entre elas saiu)."""
    cosine = float(np.clip(a.direction @ b.direction, -1.0, 1.0))
    if math.degrees(math.acos(cosine)) > max_angle:
        return False
    a0, a1 = _line_extent(a)
    b0, b1 = _line_extent(b)
    shift = max(_distance_to_line(a, b0), _distance_to_line(a, b1),
                _distance_to_line(b, a0), _distance_to_line(b, a1))
    if shift > max_shift:
        return False
    gap = float(np.linalg.norm(b.points[0] - a.points[-1]))
    longer = max(float(np.linalg.norm(a1 - a0)), float(np.linalg.norm(b1 - b0)))
    return gap <= max_dist_abs and gap <= max_dist_rel * longer


def union_collinear(fit: ContourFit | None,
                    max_dist_abs: float = UNION_MAX_DIST_ABS,
                    max_dist_rel: float = UNION_MAX_DIST_REL,
                    max_shift: float = UNION_MAX_SHIFT,
                    max_angle: float = UNION_MAX_ANGLE) -> ContourFit | None:
    """Junta as retas seguidas que são a mesma reta (HALCON:
    ``union_collinear_contours_xld``) e ajusta UMA reta aos pontos das duas.

    Resolve o caso de um lado partido em duas retas por um degrau pequeno
    na aresta (ex.: 1–2 px), que a segmentação (``LINE_TOLERANCE`` = 1 px)
    trata como um canto. Os arcos e as retas que não se juntam ficam como
    estavam (o mesmo ajuste); só os vértices são recalculados (interseção
    com as vizinhas, como no fit_contour). Devolve um ajuste novo (o
    original não é alterado)."""
    from dataclasses import replace  # noqa: PLC0415

    if fit is None or fit.full_circle or len(fit.lines) < 2:
        return fit
    if any(p.points is None for p in fit.primitives):
        return fit
    primitives = [replace(p) for p in fit.primitives]
    joined = False
    merged = True
    while merged:
        merged = False
        count = len(primitives)
        # Fechado: pelo menos 3 primitivas (um contorno fechado não é 2 retas).
        if fit.closed and count <= 3:
            break
        for k in range(count if fit.closed else count - 1):
            a, b = primitives[k], primitives[(k + 1) % count]
            if a.kind != "line" or b.kind != "line":
                continue
            if not _collinear(a, b, max_dist_abs, max_dist_rel, max_shift, max_angle):
                continue
            try:
                line = _fit_piece(np.vstack([a.points, b.points[1:]]), "line")
            except (np.linalg.LinAlgError, ValueError):
                continue
            if k + 1 < count:
                primitives[k : k + 2] = [line]
            else:       # a última com a primeira (fechado)
                primitives = [line] + primitives[1:-1]
            joined = merged = True
            break
    if not joined:
        return fit
    junctions = [p.points[0].copy() for p in primitives]
    result = _assemble(
        primitives, junctions, closed=fit.closed,
        first=primitives[0].points[0], last=primitives[-1].points[-1],
    )
    return result if result is not None else fit
