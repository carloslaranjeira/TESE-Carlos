"""Ajuste de primitivas geométricas (retas e arcos) a contornos subpixel.

Fundamentação
-------------
Cada passo segue uma referência; só os VALORES dos parâmetros são escolha
nossa (estão no bloco «Parâmetros», com o valor de omissão da fonte ao lado).

[MVAA]  C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
        Applications*, 2.ª ed., Wiley-VCH, 2018, secção 3.8 («Segmentation
        and Fitting of Geometric Primitives»): retas por mínimos quadrados
        ortogonais, circunferências algébricas e geométricas, pesos de Huber
        e de Tukey (IRLS) com σ = mediana(|δ|)/0,6745, segmentação de
        contornos em retas e arcos.
[Ramer] U. Ramer, «An iterative procedure for the polygonal approximation of
        plane curves», *Computer Graphics and Image Processing* 1(3), 1972.
[Gander] W. Gander, G. H. Golub, R. Strebel, «Least-squares fitting of
        circles and ellipses», *BIT* 34(4), 1994 (ajuste algébrico e
        geométrico da circunferência).
[Ahn]   S. J. Ahn, W. Rauh, H.-J. Warnecke, «Least-squares orthogonal
        distances fitting of circle, sphere, ellipse, hyperbola, and
        parabola», *Pattern Recognition* 34(12), 2001 (Gauss-Newton sobre as
        distâncias ortogonais).
[Kanatani] K. Kanatani, «Geometric information criterion for model
        selection», *International Journal of Computer Vision* 26(3), 1998
        (AIC geométrico: escolha entre modelos ajustados aos mesmos pontos).
[HALCON] Manual de referência dos operadores do HALCON (MVTec, 22.11):
        ``smooth_contours_xld``, ``segment_contours_xld``,
        ``fit_line_contour_xld``, ``fit_circle_contour_xld``,
        ``intersection_lines``, ``intersection_line_circle``,
        ``intersection_circles``, ``union_collinear_contours_xld``.

Passos (a DETEÇÃO — Canny-Steger, Roberts-Zernike — e a LIGAÇÃO dos pontos
em contornos ficam fora deste módulo):

0. **Contorno aberto com mais de uma volta** (ex.: furo com a parede à
   vista, duas arestas paralelas ligadas em espiral): uma figura fechada é
   uma volta, por isso ajusta-se a 1.ª volta e a última, cada uma como
   contorno fechado, e fica a de menor erro quadrático médio dos pontos ao
   contorno ajustado [MVAA 3.8.1, Ahn] (``_fit_one_turn``).
1. **Segmentação** (``segment_contours_xld``, modo 'lines_circles'):
   a) o contorno é suavizado (``smooth_contours_xld``: cada ponto é
      projetado na reta de regressão dos pontos à sua volta) — só para a
      decisão; os ajustes usam os pontos originais;
   b) polígono de Ramer com a distância máxima MaxLineDist1 [Ramer];
   c) dois segmentos seguidos passam a um arco se a distância máxima do
      arco ao contorno for MENOR do que a distância máxima dos dois
      segmentos; repete-se até nada mudar;
   d) as partes que continuam retas são segmentadas outra vez com
      MaxLineDist2 e os segmentos novos juntam-se em arcos da mesma forma;
   e) cada segmento tem pelo menos 6 pontos seguidos e 3 px, exceto uma
      falha (dois pontos seguidos a mais de CLOSED_DISTANCE: o fecho de um
      contorno partido), que fica como segmento sem pontos — não entra em
      nenhum arco nem é ajustada, e as vizinhas cortam-se nela (passo 3).
2. **Ajuste robusto** de cada segmento: reta (``fit_line_contour_xld``,
   'tukey') e arco (``fit_circle_contour_xld``, 'geotukey'): mínimos
   quadrados ortogonais com pesos IRLS [MVAA 3.8.1]; a circunferência parte
   do ajuste algébrico e é refinada pela distância geométrica [Gander, Ahn].
   ``ClippingEndPoints`` pontos de cada ponta não entram no ajuste; um
   segmento que sem eles não tem pontos para a primitiva não é ajustado.
   Um arco cujos pontos não se afastam da corda entre as pontas mais do
   que MaxLineDist2 é uma reta: o critério do polígono [Ramer], o mesmo da
   segmentação, nos pontos (não na flecha do arco ajustado, que num canto
   curto sai achatado).
2b. **Um arco por canto** (``_merge_corners``): entre dois lados (retas de
   CORNER_SIDE_LENGTH px ou mais, ou arcos tão longos e tão abertos que a
   flecha fica abaixo de MaxLineDist2 — retas pelo critério de [Ramer]),
   as primitivas do canto passam a um só arco [Gander, Ahn]. Os pontos do
   canto são os delas mais as pontas dos lados que o ajuste robusto dos
   lados trata como fora da reta (desvio > ClippingFactor·σ, σ robusto dos
   lados [MVAA 3.8.1]): a curva começa onde os pontos deixam o lado, não
   no vértice de Ramer, que cai a meio dela. Fica o arco se:
   a) a distância máxima dos pontos ao arco for menor do que a dos pontos
      aos segmentos que substitui — o critério do ``segment_contours_xld``
      [HALCON] aplicado ao canto inteiro; ou
   b) o AIC geométrico do arco for menor do que o das primitivas que
      substitui [Kanatani]: J + 2·(N + p)·σ², J = soma dos quadrados das
      distâncias, p = parâmetros (reta 2, arco 3). Um canto curto, cuja
      flecha não chega a MaxLineDist2, era sempre reta pelo critério a);
      aqui ganha o modelo que explica melhor os pontos, descontado o
      parâmetro a mais do arco — não há peso escolhido por nós.
   Entre duas retas o arco é o livre (centro e raio, 3 parâmetros) ou o
   TANGENTE aos dois lados (concordância: centro na bissetriz, só o raio,
   1 parâmetro, ajustado pela distância ortogonal [Ahn]) — o de menor AIC
   geométrico [Kanatani]; o livre só é admissível se cortar as duas retas
   (o vértice é a interseção [HALCON]; sem ela ficava um degrau entre a
   reta e o arco). Um canto que já é um só arco passa só por esta escolha,
   com os seus pontos.
   O arco tem de virar para o mesmo lado que os lados. Os pontos que passam
   para o arco saem dos lados.
3. **Vértices**: interseção das primitivas vizinhas (``intersection_lines``
   / ``intersection_line_circle`` / ``intersection_circles``), a mais
   próxima do ponto onde os segmentos se tocam. Sem interseção (retas
   paralelas, reta e arco que não se cortam), cada primitiva acaba na
   projeção da sua ponta, como no ``fit_line_contour_xld`` /
   ``fit_circle_contour_xld``. Reta tangente a um arco: o ponto de
   tangência (projeção do centro na reta).
4. **Medidas**: comprimento das retas (de vértice a vértice) e dos arcos,
   raio, área (fórmula de Gauss) e perímetro do contorno formado.
5. **União de retas colineares** (``union_collinear_contours_xld``), à
   parte, quando pedida.

Todas as distâncias estão em píxeis.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace as replace_field
import math

import numpy as np

# ---------------------------------------------------------------------------
# Parâmetros (escolha nossa; entre parênteses, o nome e o valor de omissão
# no HALCON).
# ---------------------------------------------------------------------------

# Pontos da reta de regressão local da suavização (segment_contours_xld:
# SmoothCont = 5; smooth_contours_xld: NumRegrPoints, ímpar >= 3).
SMOOTH_CONT = 5

# Distância máxima do contorno ao polígono de Ramer, na 1.ª e na 2.ª
# iteração: os valores de omissão do HALCON (MaxLineDist1 = 4,0,
# MaxLineDist2 = 2,0; o manual recomenda MaxLineDist2 < MaxLineDist1).
MAX_LINE_DIST1 = 4.0
MAX_LINE_DIST2 = 2.0

# Pontos colineares não definem uma circunferência (o sistema do ajuste
# algébrico fica singular [Gander]): um «arco» com raio maior do que isto
# vezes a extensão dos pontos é numericamente uma reta e não é aceite.
MAX_RADIUS_RATIO = 1000.0

# Tamanho mínimo de um segmento (segment_contours_xld: «at least 3 pixels
# long and contain at least 6 successive input points»).
MIN_SEGMENT_POINTS = 6
MIN_SEGMENT_LENGTH = 3.0

# Pontos de cada ponta do segmento que não entram no ajuste
# (ClippingEndPoints = 0). Aqui 3: cada segmento acaba num canto, onde a
# aresta está arredondada pela ótica e pela deteção. Um segmento que, sem
# as pontas, fica com menos pontos do que a primitiva precisa (2 na reta,
# 3 na circunferência) não é ajustado — é o próprio arredondamento de um
# canto — e o vértice fica na interseção das vizinhas.
CLIPPING_END_POINTS = 3

# Ajuste robusto (Iterations = 5 na reta e 3 na circunferência;
# ClippingFactor = 2,0, o típico do Tukey).
ITERATIONS = 5
CLIPPING_FACTOR = 2.0

# Canto entre dois lados (passo 2b): um lado é uma reta com pelo menos
# este comprimento (px); o que fica entre dois lados seguidos é o canto.
CORNER_SIDE_LENGTH = 40.0

# Distância máxima entre as pontas para o contorno ser fechado
# (fit_circle_contour_xld: MaxClosureDist = 0,0).
CLOSED_DISTANCE = 3.0

# Retas quase paralelas: a interseção fica mal condicionada (um erro pequeno
# de orientação desloca-a muito); abaixo deste ângulo não se calcula.
PARALLEL_ANGLE = 1.0            # graus

# Reta tangente a um arco: a distância do centro à reta difere do raio
# menos do que isto (px).
TANGENT_TOLERANCE = 0.5

# Passo (em comprimento de arco) da amostragem dos arcos no contorno final
# (área e desenho).
ARC_SAMPLING_STEP = 1.0


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
@dataclass
class Primitive:
    """Uma reta ou um arco ajustado a um segmento do contorno.

    ``start`` e ``end`` são os vértices (interseções com as primitivas
    vizinhas, ou a projeção da ponta do segmento quando não há interseção),
    pela ordem do contorno. Nos arcos, ``center``/``radius`` são os da
    circunferência ajustada e ``sweep`` é o ângulo varrido (rad, com sinal:
    o sentido em que o contorno percorre o arco).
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
    # Pontos do contorno (x, y) a que a primitiva foi ajustada (o segmento,
    # com as pontas): o union_collinear junta os de duas retas.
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
        """Perímetro: soma dos comprimentos das primitivas (exato nos arcos)
        e das ligações entre pontas onde as primitivas não se cortam."""
        total = float(sum(p.length for p in self.primitives))
        count = len(self.primitives)
        pairs = range(count) if self.closed and not self.full_circle else range(count - 1)
        for k in pairs:
            total += float(np.linalg.norm(
                self.primitives[(k + 1) % count].start - self.primitives[k].end))
        return total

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
# 2. Ajuste robusto de uma reta e de uma circunferência [MVAA 3.8.1–3.8.2]
# ---------------------------------------------------------------------------
def _robust_scale(residuals: np.ndarray) -> float:
    """σ robusto dos desvios [MVAA 3.8.1]: mediana(|δ|)/0,6745."""
    return float(np.median(np.abs(residuals))) / 0.6745


def _huber_weights(residuals: np.ndarray) -> np.ndarray:
    """Pesos de Huber [MVAA 3.8.1]: w = 1 se |δ| ≤ τ, senão τ/|δ|, com
    τ = ClippingFactor·σ. Reduz, sem anular, o peso dos pontos afastados."""
    limit = CLIPPING_FACTOR * _robust_scale(residuals)
    if limit <= 1e-12:
        return np.ones(len(residuals))
    magnitude = np.abs(residuals)
    weights = np.ones(len(residuals))
    far = magnitude > limit
    weights[far] = limit / magnitude[far]
    return weights


def _tukey_weights(residuals: np.ndarray) -> np.ndarray:
    """Pesos de Tukey (biweight) [MVAA 3.8.1]: w = (1 − (δ/τ)²)² se |δ| ≤ τ,
    senão 0, com τ = ClippingFactor·σ. Os pontos afastados deixam de contar."""
    limit = CLIPPING_FACTOR * _robust_scale(residuals)
    if limit <= 1e-12:
        return np.ones(len(residuals))
    ratio = residuals / limit
    weights = (1.0 - ratio**2) ** 2
    weights[np.abs(ratio) >= 1.0] = 0.0
    return weights


def _irls_weights(residuals: np.ndarray, iteration: int) -> np.ndarray:
    """Pesos da iteração `iteration` (0, 1, ...) [MVAA 3.8.1]: Huber na
    primeira e Tukey nas seguintes. O Tukey não é convexo (pode ficar num
    mínimo local) e precisa de partir de um ajuste já robusto; o de Huber,
    convexo, dá esse ponto de partida."""
    return _huber_weights(residuals) if iteration == 0 else _tukey_weights(residuals)


def _weighted_line(points: np.ndarray, weights: np.ndarray):
    """Reta de mínimos quadrados ortogonais (regressão total) com pesos
    [MVAA 3.8.1]: passa no centro de massa e segue o vetor próprio maior da
    matriz de covariância."""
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
    """Reta robusta (``fit_line_contour_xld``, 'tukey', o recomendado pelo
    manual): mínimos quadrados ortogonais e depois ITERATIONS repetições com
    pesos (Huber na 1.ª, Tukey nas outras).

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
    """Circunferência algébrica (com pesos) [Gander, secção 3; MVAA 3.8.2]:
    resolve x² + y² = 2a·x + 2b·y + c por mínimos quadrados lineares. É o
    ponto de partida do ajuste geométrico."""
    x, y = points[:, 0], points[:, 1]
    root = np.sqrt(weights)
    matrix = np.column_stack([2 * x, 2 * y, np.ones(len(x))]) * root[:, None]
    target = (x**2 + y**2) * root
    (a, b, c), *_ = np.linalg.lstsq(matrix, target, rcond=None)
    radius = math.sqrt(max(c + a * a + b * b, 1e-12))
    return np.array([a, b]), radius


def _geometric_circle(points, weights, center, radius, steps: int = 10):
    """Ajuste geométrico da circunferência (Gauss-Newton com pesos) [Gander,
    secção 4; Ahn; MVAA 3.8.2]: minimiza Σ w·(|p − c| − r)², a distância
    ortogonal dos pontos à circunferência (eq. 5.2 do relatório). O ajuste
    algébrico sozinho tem viés em arcos curtos; este não."""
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
    'geometric'): algébrica como ponto de partida e Gauss-Newton sobre a
    distância ortogonal. Usada quando o contorno todo é uma circunferência
    (furo, disco).

    Devolve (centro, raio, desvios de todos os pontos).
    """
    points = np.asarray(points, dtype=np.float64)
    weights = np.ones(len(points))
    center, radius = _algebraic_circle(points, weights)
    center, radius = _geometric_circle(points, weights, center, radius)
    return center, radius, _circle_residuals(points, center, radius)


def fit_circle_robust(points: np.ndarray):
    """Circunferência robusta (``fit_circle_contour_xld``, 'geotukey'):
    algébrica → geométrica → ITERATIONS repetições com pesos (Huber na 1.ª,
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
# 1. Segmentação (segment_contours_xld, 'lines_circles')
# ---------------------------------------------------------------------------
def _smooth(points: np.ndarray, count: int, closed: bool) -> np.ndarray:
    """``smooth_contours_xld``: cada ponto é projetado na reta de regressão
    (mínimos quadrados ortogonais) dos `count` pontos à sua volta. Nas
    pontas de um contorno aberto a janela fica só com os pontos que há."""
    n = len(points)
    if count < 3 or n < count:
        return points.copy()
    half = count // 2
    smooth = np.empty_like(points)
    for i in range(n):
        if closed:
            window = points[np.arange(i - half, i + half + 1) % n]
        else:
            window = points[max(0, i - half): min(n, i + half + 1)]
        center, direction = _weighted_line(window, np.ones(len(window)))
        smooth[i] = center + ((points[i] - center) @ direction) * direction
    return smooth


def _chord_distance(points: np.ndarray, a: int, b: int) -> float:
    """Distância máxima dos pontos a..b à corda a–b (medida do Ramer)."""
    chord = points[b] - points[a]
    length = float(np.linalg.norm(chord))
    inner = points[a: b + 1]
    if length < 1e-9:
        return float(np.linalg.norm(inner - points[a], axis=1).max())
    normal = np.array([-chord[1], chord[0]]) / length
    return float(np.abs((inner - points[a]) @ normal).max())


def _ramer(points: np.ndarray, first: int, last: int, tolerance: float) -> list[int]:
    """Algoritmo de Ramer [Ramer] num troço aberto: índices dos vértices
    entre `first` e `last` (exclusive) em que o troço tem de ser partido
    para nenhum ponto ficar a mais de `tolerance` da sua corda."""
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


def _turning_angle(points: np.ndarray, before: int, at: int, after: int) -> float:
    """Ângulo de viragem do polígono num vértice (0 = segue a direito)."""
    u = points[at] - points[before]
    v = points[after] - points[at]
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv))))


def _closed_start(smooth: np.ndarray, tolerance: float) -> int:
    """Ponto de partida de um contorno fechado para o Ramer. O Ramer [Ramer]
    parte de dois pontos da curva, que ficam vértices do polígono; num
    contorno fechado o 1.º ponto é arbitrário (pode estar a meio de uma
    aresta). Parte-se, por isso, do vértice mais vivo de um 1.º polígono."""
    n = len(smooth)
    closed = np.concatenate([smooth, smooth[:1]])
    second = int(np.argmax(np.linalg.norm(smooth - smooth[0], axis=1)))
    vertices = sorted({0, second, *_ramer(closed, 0, second, tolerance),
                       *(v % n for v in _ramer(closed, second, n, tolerance))})
    if len(vertices) < 3:
        return 0
    turns = [
        _turning_angle(smooth, vertices[k - 1], vertices[k], vertices[(k + 1) % len(vertices)])
        for k in range(len(vertices))
    ]
    return vertices[int(np.argmax(turns))]


@dataclass
class _Segment:
    """Segmento da segmentação: pontos a..b (índices no contorno já rodado,
    b inclusive), tipo e distância máxima do contorno suavizado aos
    segmentos de reta do polígono que o formam (nas retas, à sua corda; nos
    arcos, aos segmentos de reta que o arco substituiu)."""

    a: int
    b: int
    kind: str                           # "line", "arc" ou "gap" (falha, _is_gap)
    distance: float


def _arc_distance(smooth: np.ndarray, a: int, b: int) -> float:
    """Distância máxima dos pontos a..b à circunferência ajustada a eles
    (ajuste geométrico [Gander, Ahn])."""
    pts = smooth[a: b + 1]
    if len(pts) < 3:
        return math.inf
    try:
        center, radius, residuals = fit_circle_geometric(pts)
    except (np.linalg.LinAlgError, ValueError):
        return math.inf
    span = float(np.ptp(pts, axis=0).max())
    if not np.isfinite(radius) or radius > MAX_RADIUS_RATIO * max(span, 1.0):
        return math.inf         # pontos colineares: não há circunferência
    return float(np.abs(residuals).max())


def _segment_ok(smooth: np.ndarray, a: int, b: int) -> bool:
    """Segmento com o tamanho mínimo (6 pontos seguidos e 3 px)."""
    return (b - a + 1 >= MIN_SEGMENT_POINTS
            and float(np.linalg.norm(smooth[b] - smooth[a])) >= MIN_SEGMENT_LENGTH)


def _is_gap(points: np.ndarray, a: int, b: int) -> bool:
    """O segmento a..b passa por uma falha do contorno: dois pontos
    seguidos, sem pontos detetados entre eles, mais afastados do que
    CLOSED_DISTANCE (o fecho de um contorno partido, ex.: um canto sem
    aresta)."""
    if b - a < 1:
        return False
    steps = np.linalg.norm(np.diff(points[a: b + 1], axis=0), axis=1)
    return float(steps.max()) > CLOSED_DISTANCE


def _enforce_minimum(smooth: np.ndarray, vertices: list[int]) -> list[int]:
    """Tira vértices até todos os segmentos terem o tamanho mínimo. Entre os
    dois vértices de um segmento curto sai aquele cuja saída deixa o
    segmento junto mais perto da sua corda (o critério do Ramer). As pontas
    (1.º e último vértice) ficam sempre. Uma falha (_is_gap) fica: não é um
    segmento do contorno mas o espaço entre dois, e tirá-la metia o salto
    dentro de uma reta (o canto em falta ficava torto). Sem pontos, não é
    ajustada (_fittable) e as vizinhas cortam-se nela (passo 3), como o
    fit_line_contour_xld + intersection_lines do HALCON."""
    vertices = list(vertices)
    changed = True
    while changed and len(vertices) > 2:
        changed = False
        for k in range(len(vertices) - 1):
            a, b = vertices[k], vertices[k + 1]
            if _segment_ok(smooth, a, b) or _is_gap(smooth, a, b):
                continue
            options = []
            if k > 0:                               # tirar a: junta com o anterior
                options.append((_chord_distance(smooth, vertices[k - 1], b), k))
            if k + 1 < len(vertices) - 1:           # tirar b: junta com o seguinte
                options.append((_chord_distance(smooth, a, vertices[k + 2]), k + 1))
            if not options:
                continue
            _distance, drop = min(options)
            del vertices[drop]
            changed = True
            break
    return vertices


def _line_or_gap(points: np.ndarray, a: int, b: int) -> str:
    """Tipo de um segmento do polígono: "gap" se só ficou por ser uma falha
    (abaixo do tamanho mínimo, ver _enforce_minimum); "line" nos outros (um
    lado partido ao meio continua uma reta, com os pontos dos dois lados)."""
    return "gap" if not _segment_ok(points, a, b) and _is_gap(points, a, b) else "line"


def _merge_arcs(smooth: np.ndarray, segments: list[_Segment], closed: bool) -> list[_Segment]:
    """segment_contours_xld: dois segmentos seguidos passam a um arco se a
    distância máxima do arco ao contorno for menor do que a dos dois
    segmentos; repete-se até nada mudar. Junta-se primeiro o par em que o
    arco fica mais perto do contorno (relativamente aos segmentos).

    Uma falha ("gap", sem pontos) não entra sozinha num arco; os dois
    segmentos à volta dela juntam-se num arco que a atravessa, com o mesmo
    critério (ex.: uma circunferência com um troço em falta). Num canto em
    falta os dois lados não cabem num arco e a falha fica."""
    # Índices crescentes ao longo da lista; num contorno fechado o último
    # segmento pode passar de n (dá a volta): usa-se o contorno duplicado.
    segments = list(segments)
    n = len(smooth)
    doubled = np.concatenate([smooth, smooth])
    while len(segments) > 1:
        count = len(segments)
        best = None
        for k in range(count):
            first, second = segments[k], segments[(k + 1) % count]
            size = 3 if second.kind == "gap" else 2       # o par, ou o par à volta da falha
            if first.kind == "gap" or size > count or (not closed and k + size > count):
                continue
            last = segments[(k + size - 1) % count]
            if last.kind == "gap":
                continue
            # A volta (fechado): os segmentos depois do fim vêm com +n.
            a, b = first.a, (last.b + n if k + size > count else last.b)
            limit = max(first.distance, last.distance)
            distance = _arc_distance(doubled, a, b)
            if distance < limit and (best is None or distance / limit < best[0]):
                best = (distance / limit, k, size, a, b, limit)
        if best is None:
            break
        _ratio, k, size, a, b, limit = best
        # O arco guarda a distância dos segmentos de reta que substitui: é
        # contra o polígono que cada nova junção se compara.
        merged = _Segment(a, b, "arc", limit)
        group = {(k + d) % count for d in range(size)}
        if k + size > count:            # dá a volta: o arco fica no fim
            segments = [s for j, s in enumerate(segments) if j not in group] + [merged]
        else:
            segments[k: k + size] = [merged]
    return segments


def segment_contour(contour: np.ndarray, closed: bool = True) -> list[tuple[int, int, str]]:
    """Divide um contorno em retas e arcos (``segment_contours_xld``,
    'lines_circles'). Devolve (índice inicial, índice final, tipo: "line", "arc" ou "gap") de cada
    segmento, pela ordem do contorno (o final de um é o inicial do seguinte;
    num contorno fechado os índices dão a volta)."""
    points = np.asarray(contour, dtype=np.float64)
    n = len(points)
    shift = 0
    smooth = _smooth(points, SMOOTH_CONT, closed)
    if closed:
        shift = _closed_start(smooth, MAX_LINE_DIST1)
        smooth = np.roll(smooth, -shift, axis=0)
        work = np.concatenate([smooth, smooth[:1]])     # o 1.º ponto fecha o polígono
        last = n
    else:
        work = smooth
        last = n - 1

    # b) polígono de Ramer (MaxLineDist1) e e) tamanho mínimo.
    vertices = _enforce_minimum(work, [0] + sorted(_ramer(work, 0, last, MAX_LINE_DIST1)) + [last])
    segments = [_Segment(a, b, _line_or_gap(work, a, b), _chord_distance(work, a, b))
                for a, b in zip(vertices[:-1], vertices[1:])]
    # c) segmentos seguidos em arcos.
    segments = _merge_arcs(smooth if closed else work, segments, closed)

    # d) as partes que continuam retas: Ramer com MaxLineDist2 e arcos outra vez.
    refined: list[_Segment] = []
    for segment in segments:
        a, b = segment.a, segment.b
        if segment.kind != "line" or b > last:
            refined.append(segment)
            continue
        inner = _enforce_minimum(work, [a] + sorted(_ramer(work, a, b, MAX_LINE_DIST2)) + [b])
        refined += [_Segment(p, q, _line_or_gap(work, p, q), _chord_distance(work, p, q))
                    for p, q in zip(inner[:-1], inner[1:])]
    if len(refined) != len(segments):
        segments = _merge_arcs(smooth if closed else work, refined, closed)

    return [((s.a + shift) % n if closed else s.a,
             (s.b + shift) % n if closed else s.b,
             s.kind) for s in segments]


# ---------------------------------------------------------------------------
# 2–3. Ajuste de cada segmento e vértices
# ---------------------------------------------------------------------------
def _clip_ends(points: np.ndarray, count: int = CLIPPING_END_POINTS) -> np.ndarray:
    """``ClippingEndPoints``: tira `count` pontos de cada ponta do segmento
    antes do ajuste (as pontas continuam a definir o início e o fim)."""
    if count <= 0:
        return points
    return points[count : len(points) - count]


def _fittable(points: np.ndarray, kind: str) -> bool:
    """O segmento, sem as pontas, ainda tem os pontos mínimos da primitiva
    (``fit_line_contour_xld``: 2; ``fit_circle_contour_xld``: 3)."""
    return len(points) - 2 * max(CLIPPING_END_POINTS, 0) >= (3 if kind == "arc" else 2)


def _cyclic_slice(points: np.ndarray, start: int, end: int) -> np.ndarray:
    """Pontos de `start` a `end` (inclusive) num contorno fechado."""
    if end > start:
        return points[start : end + 1]
    return np.concatenate([points[start:], points[: end + 1]])


def _fit_piece(points: np.ndarray, kind: str) -> Primitive | None:
    """Ajusta a primitiva ao segmento (sem as pontas). As pontas da
    primitiva ficam, por agora, nas projeções das pontas do segmento."""
    clipped = _clip_ends(points)
    if kind == "arc":
        center, radius, residuals = fit_circle_robust(clipped)
        span = float(np.ptp(clipped, axis=0).max())
        if not np.isfinite(radius) or radius > MAX_RADIUS_RATIO * max(span, 1.0):
            kind = "line"       # pontos colineares: não há circunferência
    if kind == "arc":
        # Sentido em que o contorno percorre o arco (ângulo com sinal).
        angles = np.unwrap(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
        # Critério de Ramer [Ramer] nos PONTOS do segmento (o mesmo da
        # segmentação): se nenhum se afasta da corda entre as pontas mais do
        # que MaxLineDist2, a reta cumpre a tolerância e o segmento é uma
        # reta. Não se usa a flecha do arco ajustado: num canto curto (≈ 20
        # pontos) o ajuste robusto sem as pontas sai achatado (raio maior)
        # e fazia de uma curva uma reta.
        if _chord_distance(points, 0, len(points) - 1) < MAX_LINE_DIST2:
            kind = "line"
    if kind == "arc":
        arc = Primitive(
            "arc", points[0].copy(), points[-1].copy(),
            float(np.sqrt(np.mean(residuals**2))),
            center=center, radius=float(radius), sweep=float(angles[-1] - angles[0]),
            points=points.copy(),
        )
        arc.start, arc.end = _project(arc, points[0]), _project(arc, points[-1])
        return arc
    point, direction, residuals = fit_line(clipped)
    # A direção segue o sentido do contorno.
    if (points[-1] - points[0]) @ direction < 0:
        direction = -direction
    line = Primitive(
        "line", points[0].copy(), points[-1].copy(),
        float(np.sqrt(np.mean(residuals**2))), point=point, direction=direction,
        points=points.copy(),
    )
    line.start, line.end = _project(line, points[0]), _project(line, points[-1])
    return line


def _project(primitive: Primitive, q: np.ndarray) -> np.ndarray:
    """Ponto da primitiva mais próximo de q (as pontas do
    ``fit_line_contour_xld`` / ``fit_circle_contour_xld``)."""
    if primitive.kind == "line":
        return primitive.point + ((q - primitive.point) @ primitive.direction) * primitive.direction
    offset = q - primitive.center
    norm = np.linalg.norm(offset)
    if norm < 1e-12:
        return primitive.center + np.array([primitive.radius, 0.0])
    return primitive.center + offset / norm * primitive.radius


def _line_circle(line: Primitive, circle: Primitive) -> list[np.ndarray]:
    """``intersection_line_circle``: 0, 1 ou 2 pontos."""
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
    """``intersection_circles``: 0, 1 ou 2 pontos."""
    delta = b.center - a.center
    distance = float(np.linalg.norm(delta))
    if distance < 1e-9 or distance > a.radius + b.radius or distance < abs(a.radius - b.radius):
        return []
    along = (a.radius**2 - b.radius**2 + distance**2) / (2 * distance)
    height = math.sqrt(max(a.radius**2 - along**2, 0.0))
    base = a.center + along * delta / distance
    normal = np.array([-delta[1], delta[0]]) / distance
    return [base + height * normal, base - height * normal]


def _vertex(previous: Primitive, following: Primitive, junction: np.ndarray) -> np.ndarray | None:
    """Vértice entre duas primitivas seguidas: a sua interseção
    (``intersection_lines`` / ``intersection_line_circle`` /
    ``intersection_circles``), a mais próxima do ponto do contorno onde os
    segmentos se tocam (`junction`). None se não se cortam (ou se as retas
    são quase paralelas, com a interseção mal condicionada)."""
    if previous.kind == "line" and following.kind == "line":
        cross = previous.direction[0] * following.direction[1] - previous.direction[1] * following.direction[0]
        if abs(cross) <= math.sin(math.radians(PARALLEL_ANGLE)):
            return None
        delta = following.point - previous.point
        t = (delta[0] * following.direction[1] - delta[1] * following.direction[0]) / cross
        return previous.point + t * previous.direction
    if previous.kind == "line" or following.kind == "line":
        line, arc = (previous, following) if previous.kind == "line" else (following, previous)
        # Reta tangente ao arco: o vértice é o ponto de tangência, a projeção
        # do centro na reta (perto da tangência as interseções, se as houver
        # por causa do ruído, ficam mal definidas).
        foot = _project(line, arc.center)
        if abs(float(np.linalg.norm(foot - arc.center)) - arc.radius) <= TANGENT_TOLERANCE:
            return foot
        candidates = _line_circle(line, arc)
    else:
        candidates = _circle_circle(previous, following)
    if not candidates:
        return None
    return min(candidates, key=lambda p: float(np.linalg.norm(p - junction)))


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


def _fit_segments(points: np.ndarray, pieces, closed: bool):
    """Primitiva e ponto de junção de cada segmento. Os segmentos que, sem
    as pontas (ClippingEndPoints), não têm pontos para a primitiva não são
    ajustados (ver _fittable)."""
    primitives: list[Primitive] = []
    junctions: list[np.ndarray] = []
    for start, end, kind in pieces:
        if kind == "gap":
            continue            # sem pontos: as vizinhas cortam-se na falha
        piece = _cyclic_slice(points, start, end) if closed else points[start : end + 1]
        if not _fittable(piece, kind):
            continue
        try:
            primitive = _fit_piece(piece, kind)
        except (np.linalg.LinAlgError, ValueError):
            primitive = None
        if primitive is None:
            continue
        primitives.append(primitive)
        junctions.append(points[start].copy())
    return primitives, junctions


def _distances(primitive: Primitive, points: np.ndarray) -> np.ndarray:
    """Distância ortogonal com sinal dos pontos à reta ou à circunferência."""
    if primitive.kind == "line":
        normal = np.array([-primitive.direction[1], primitive.direction[0]])
        return (points - primitive.point) @ normal
    return np.linalg.norm(points - primitive.center, axis=1) - primitive.radius


def _is_side(primitive: Primitive) -> bool:
    """Lado de um canto: reta de CORNER_SIDE_LENGTH px ou mais, ou um arco
    desse comprimento cuja flecha não chega a MaxLineDist2 (uma reta pelo
    critério de [Ramer]: pontos com desvio a mais na segmentação)."""
    if primitive.points is None or primitive.length < CORNER_SIDE_LENGTH:
        return False
    if primitive.kind == "line":
        return True
    sagitta = primitive.radius * (1.0 - math.cos(abs(primitive.sweep) / 2.0))
    return sagitta < MAX_LINE_DIST2


def _side_direction(primitive: Primitive) -> np.ndarray:
    """Direção do lado no sentido do contorno."""
    if primitive.kind == "line":
        return primitive.direction
    chord = primitive.points[-1] - primitive.points[0]
    return chord / max(float(np.linalg.norm(chord)), 1e-12)


def _corner_tail(side: Primitive, limit: float, at_end: bool) -> int:
    """N.º de pontos da ponta do lado (o fim, ou o início) que ficam a mais
    de `limit` do lado, seguidos e sem passar uma falha (> CLOSED_DISTANCE):
    o princípio da curva do canto, que o ajuste robusto do lado trata como
    fora da reta [MVAA 3.8.1]. O lado fica sempre com 2 pontos."""
    points = side.points[::-1] if at_end else side.points
    deviation = np.abs(_distances(side, points))
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    count = 0
    while (count < len(points) - 2 and deviation[count] > limit
           and steps[count] <= CLOSED_DISTANCE):
        count += 1
    return count


def _corner_arc(points: np.ndarray, turn: float) -> tuple[Primitive, np.ndarray] | None:
    """Arco ajustado aos pontos do canto (geométrico, sem pesos [Gander,
    Ahn]) e as distâncias dos pontos a ele; None se não for um arco do canto
    (raio de reta, ou a virar para o lado contrário ao dos lados, `turn`)."""
    try:
        center, radius, residuals = fit_circle_geometric(points)
    except (np.linalg.LinAlgError, ValueError):
        return None
    span = float(np.ptp(points, axis=0).max())
    if not np.isfinite(radius) or radius > MAX_RADIUS_RATIO * max(span, 1.0):
        return None
    angles = np.unwrap(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    sweep = float(angles[-1] - angles[0])
    if turn * sweep <= 0:
        return None
    arc = Primitive(
        "arc", points[0].copy(), points[-1].copy(),
        float(np.sqrt(np.mean(residuals**2))),
        center=center, radius=float(radius), sweep=sweep, points=points,
    )
    arc.start, arc.end = _project(arc, points[0]), _project(arc, points[-1])
    return arc, residuals


def _tangent_arc(points: np.ndarray, before: Primitive, after: Primitive,
                 radius: float) -> tuple[Primitive, np.ndarray] | None:
    """Arco tangente às duas retas dos lados (concordância): o centro fica
    na bissetriz do ângulo dos lados, à distância r/sen(α/2) do vértice, e
    só o raio é ajustado — mínimos quadrados das distâncias ortogonais dos
    pontos à circunferência, por Gauss-Newton [Ahn], com o centro preso à
    bissetriz. Toca nos lados sem degrau (o vértice é o ponto de tangência).
    None se os lados forem quase paralelos ou o ajuste não convergir."""
    d1, d2 = before.direction, after.direction
    cross = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(cross) <= math.sin(math.radians(PARALLEL_ANGLE)):
        return None
    delta = after.point - before.point
    vertex = before.point + ((delta[0] * d2[1] - delta[1] * d2[0]) / cross) * d1
    bisector = d2 - d1                      # para dentro do ângulo dos lados
    bisector = bisector / float(np.linalg.norm(bisector))
    half = math.acos(max(-1.0, min(1.0, float(-d1 @ d2)))) / 2.0
    scale = 1.0 / math.sin(half)            # |centro - vértice| = r·scale
    r = float(radius)
    for _ in range(50):
        offset = points - (vertex + bisector * scale * r)
        distance = np.maximum(np.linalg.norm(offset, axis=1), 1e-12)
        residuals = distance - r
        jacobian = -(offset @ bisector) * scale / distance - 1.0
        step = float(jacobian @ residuals) / max(float(jacobian @ jacobian), 1e-12)
        r -= step
        if not np.isfinite(r) or r <= 0:
            return None
        if abs(step) < 1e-6:
            break
    center = vertex + bisector * scale * r
    residuals = np.linalg.norm(points - center, axis=1) - r
    angles = np.unwrap(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    arc = Primitive(
        "arc", points[0].copy(), points[-1].copy(),
        float(np.sqrt(np.mean(residuals**2))),
        center=center, radius=r, sweep=float(angles[-1] - angles[0]), points=points,
    )
    if cross * arc.sweep <= 0:
        return None
    arc.start, arc.end = _project(arc, points[0]), _project(arc, points[-1])
    return arc, residuals


def _merge_corners(primitives: list[Primitive], junctions: list[np.ndarray], closed: bool):
    """2b. Um arco por canto. A segmentação junta em arco só DOIS segmentos
    de cada vez, e os vértices do polígono de Ramer caem a meio da curva:
    um canto arredondado pode ficar «arco + reta curta» ou em retas curtas.
    Entre dois lados (_is_side), as primitivas do canto e as pontas dos
    lados onde a curva já começou (_corner_tail) passam a um só arco
    (_corner_arc) se a distância máxima dos pontos ao arco for menor do que
    a dos pontos aos segmentos que substitui [HALCON segment_contours_xld],
    ou se o AIC geométrico do arco for menor [Kanatani]. Entre duas retas, o
    arco é o livre (3 parâmetros) ou o tangente aos lados (_tangent_arc, 1
    parâmetro), o de menor AIC geométrico [Kanatani]; um canto que já é um
    só arco também passa por esta escolha (um arco livre que não toca nos
    lados deixa um degrau no contorno)."""
    count = len(primitives)
    sides = [k for k, p in enumerate(primitives) if _is_side(p)]
    if len(sides) < 2:
        return primitives, junctions
    # Ruído dos pontos (o σ robusto dos desvios aos lados [MVAA 3.8.1]).
    sigma = _robust_scale(np.concatenate(
        [_distances(primitives[k], primitives[k].points) for k in sides]))
    limit = CLIPPING_FACTOR * sigma
    # Pares de lados seguidos (num contorno fechado, o último com o 1.º).
    runs = [(i, j) for i, j in zip(sides[:-1], sides[1:])]
    if closed:
        runs.append((sides[-1], sides[0] + count))
    replace: dict[int, tuple[int, Primitive]] = {}     # 1.º índice -> (n.º, arco)
    trims: dict[int, list[int]] = {}                   # lado -> [início, fim] a tirar
    ends: dict[int, np.ndarray] = {}                   # índice -> junção nova
    for i, j in runs:
        members = [m % count for m in range(i + 1, j)]
        run = [primitives[m] for m in members]
        if not run:
            continue
        if any(p.points is None or len(p.points) < 2 for p in run):
            continue
        before, after = primitives[i % count], primitives[j % count]
        single = len(run) == 1 and run[0].kind == "arc"
        if single and not (before.kind == "line" and after.kind == "line"):
            continue                    # um só arco, sem lados retos: fica
        # Um canto que já é um só arco fica com os seus pontos (só se escolhe
        # entre ele e o arco tangente aos lados).
        head = 0 if single else _corner_tail(before, limit, at_end=True)
        tail = 0 if single else _corner_tail(after, limit, at_end=False)
        points = np.vstack([before.points[len(before.points) - head:]] * (head > 0)
                           + [p.points for p in run] + [after.points[:tail]] * (tail > 0))
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
        points = points[keep]           # a ponta de um segmento é o início do seguinte
        if len(points) < MIN_SEGMENT_POINTS:
            continue
        d1, d2 = _side_direction(before), _side_direction(after)
        fitted = _corner_arc(points, float(d1[0] * d2[1] - d1[1] * d2[0]))
        if fitted is None:
            continue
        arc, residuals = fitted
        parameters_arc = 3
        if before.kind == "line" and after.kind == "line":
            # Arco livre ou tangente aos lados: o de menor AIC geométrico. O
            # arco livre só é admissível se cortar as duas retas: o vértice é
            # a interseção (intersection_line_circle [HALCON]); sem ela fica
            # um degrau entre a reta e o arco.
            tangent = _tangent_arc(points, before, after, arc.radius)
            meets = all(
                abs(float((arc.center - side.point) @ np.array([-side.direction[1], side.direction[0]])))
                <= arc.radius + TANGENT_TOLERANCE
                for side in (before, after))
            if tangent is not None and (not meets or (
                    float(np.sum(tangent[1] ** 2)) + 2 * 1 * sigma**2
                    <= float(np.sum(residuals**2)) + 2 * 3 * sigma**2)):
                (arc, residuals), parameters_arc = tangent, 1
        # a) distância máxima: a dos pontos aos segmentos (corda de cada
        #    primitiva; as pontas dos lados, ao lado).
        polygon = max(_chord_distance(p.points, 0, len(p.points) - 1) for p in run)
        if head:
            polygon = max(polygon, float(np.abs(_distances(before, before.points[-head:])).max()))
        if tail:
            polygon = max(polygon, float(np.abs(_distances(after, after.points[:tail])).max()))
        # b) AIC geométrico: J + 2·(N + p)·σ² (o termo de N é igual nos dois).
        squares = sum(float(np.sum(_distances(p, p.points) ** 2)) for p in run)
        squares += float(np.sum(_distances(before, before.points[len(before.points) - head:]) ** 2)) if head else 0.0
        squares += float(np.sum(_distances(after, after.points[:tail]) ** 2)) if tail else 0.0
        parameters = sum(2 if p.kind == "line" else 3 for p in run)
        arc_aic = float(np.sum(residuals**2)) + 2 * parameters_arc * sigma**2
        pieces_aic = squares + 2 * parameters * sigma**2
        if not (float(np.abs(residuals).max()) < polygon or arc_aic < pieces_aic):
            continue
        replace[members[0]] = (len(members), arc)
        trims.setdefault(i % count, [0, 0])[1] += head
        trims.setdefault(j % count, [0, 0])[0] += tail
        ends[members[0]] = points[0]
        ends[j % count] = points[-1]
    if not replace:
        return primitives, junctions
    primitives = list(primitives)
    for k, (front, back) in trims.items():
        side = primitives[k]
        if front + back and len(side.points) - front - back >= 2:
            side = replace_field(side, points=side.points[front:len(side.points) - back])
            side.start, side.end = _project(side, side.points[0]), _project(side, side.points[-1])
            primitives[k] = side
    skip: set[int] = set()
    for first, (size, _arc) in replace.items():
        skip.update((first + d) % count for d in range(1, size))
    new_primitives, new_junctions = [], []
    for k in range(count):
        if k in skip:
            continue
        new_primitives.append(replace[k][1] if k in replace else primitives[k])
        # A junção passa a ser onde os pontos do arco começam / acabam.
        new_junctions.append(ends.get(k, junctions[k]))
    return new_primitives, new_junctions


def fit_contour(contour: np.ndarray) -> ContourFit | None:
    """Ajusta retas e arcos a um contorno (x, y), fechado ou aberto, e
    devolve as primitivas com os vértices nas interseções. None se não for
    possível (contorno demasiado pequeno ou degenerado)."""
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) < 8:
        return None
    # Sem pontos repetidos seguidos (o Ramer e as retas de regressão não gostam).
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
    points = points[keep]
    closed = float(np.linalg.norm(points[-1] - points[0])) <= CLOSED_DISTANCE
    if closed and float(np.linalg.norm(points[-1] - points[0])) <= 1e-9:
        points = points[:-1]  # fechado com o 1.º ponto repetido no fim
    if len(points) < 2 * MIN_SEGMENT_POINTS:
        return None

    if not closed:
        turn = _fit_one_turn(points)
        if turn is not None:
            return turn

    pieces = segment_contour(points, closed=closed)
    kinds = [kind for _start, _end, kind in pieces if kind != "gap"]
    if closed and kinds == ["arc"]:
        # A segmentação juntou o contorno todo (sem as falhas) num arco: é uma circunferência
        # (fit_circle_contour_xld com o contorno fechado). Ajuste geométrico
        # sem pesos aos pontos todos (o Ø da medição, do get_contour_circle e
        # dos blobs redondos).
        try:
            center, radius, residuals = fit_circle_geometric(points)
        except (np.linalg.LinAlgError, ValueError):
            return None
        arc = Primitive(
            "arc", points[0].copy(), points[0].copy(),
            float(np.sqrt(np.mean(residuals**2))),
            center=center, radius=float(radius), sweep=2 * math.pi,
            points=points.copy(),
        )
        arc.start = arc.end = _project(arc, points[0])
        return ContourFit([arc], _arc_points(arc), full_circle=True)

    primitives, junctions = _fit_segments(points, pieces, closed)
    primitives, junctions = _merge_corners(primitives, junctions, closed)
    if not primitives:
        return None
    if closed and (len(primitives) < 2 or (
            len(primitives) == 2 and all(p.kind == "line" for p in primitives))):
        return None
    return _assemble(primitives, junctions, closed=closed)


def _winding(points: np.ndarray) -> np.ndarray:
    """Ângulo acumulado (rad, a partir de 0, no sentido do contorno) de cada
    ponto à volta do centro dos pontos."""
    center = points.mean(axis=0)
    angles = np.unwrap(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    angles = angles - angles[0]
    return angles if angles[-1] >= 0 else -angles


def _distance_to_outline(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Distância ortogonal de cada ponto ao contorno fechado `outline`
    (o segmento mais próximo do polígono)."""
    a = np.asarray(outline, dtype=np.float64)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    length2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nij,ij->ni", ap, ab) / length2, 0.0, 1.0)
    nearest = a[None, :, :] + t[..., None] * ab[None, :, :]
    return np.sqrt(np.min(np.sum((points[:, None, :] - nearest) ** 2, axis=2), axis=1))


def _fit_one_turn(points: np.ndarray) -> ContourFit | None:
    """Contorno aberto que dá MAIS DE UMA VOLTA (ex.: um furo onde se vê a
    parede: a aresta da abertura e a da face correm lado a lado num troço, e
    a ligação passa de uma para a outra sem voltar ao início). Um contorno
    fechado é uma volta: as pontas coincidem (``close_contours_xld``) — o
    troço que se repete está a mais numa das pontas.

    Candidatos: a 1.ª volta (sem o troço repetido do fim) e a última (sem o
    do início), cada uma ajustada como contorno fechado. Fica a de menor
    média dos quadrados das distâncias ortogonais dos pontos ao contorno
    ajustado (o critério dos mínimos quadrados [MVAA 3.8.1, Ahn]; a média,
    porque as duas voltas não têm o mesmo número de pontos): o troço
    que não pertence à mesma figura afasta-se do ajuste. None se o contorno
    não der uma volta completa."""
    if len(points) < 4 * MIN_SEGMENT_POINTS:
        return None
    angles = _winding(points)
    total = float(angles[-1])
    if total < 2 * math.pi:
        return None
    first_end = int(np.argmax(angles >= 2 * math.pi))        # 1.ª volta: [0, end)
    last_start = int(np.argmax(angles >= total - 2 * math.pi))  # última: [start, fim]
    best, best_cost = None, math.inf
    for turn in (points[:first_end], points[last_start:]):
        if len(turn) < 2 * MIN_SEGMENT_POINTS:
            continue
        try:
            fit = fit_contour(np.vstack([turn, turn[:1]]))   # 1.º ponto no fim: fechado
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            continue
        if fit is None or not fit.closed or len(fit.outline) < 3:
            continue
        cost = float(np.mean(_distance_to_outline(turn, fit.outline) ** 2))
        if cost < best_cost:
            best, best_cost = fit, cost
    return best


def _assemble(primitives: list[Primitive], junctions: list[np.ndarray], closed: bool) -> ContourFit:
    """Vértices e contorno final a partir das primitivas ajustadas.

    Cada vértice é a interseção de uma primitiva com a anterior (`junctions`:
    o ponto do contorno onde os segmentos se tocam). Sem interseção, cada uma
    fica com a projeção da sua ponta (já posta pelo _fit_piece). Uma reta
    cujos vértices ficam pela ordem contrária à do contorno (as vizinhas
    cortam-se «por cima» dela) não tem vértices válidos: fica com as
    projeções das suas pontas, e as vizinhas também, nesse lado."""
    count = len(primitives)
    links = range(count) if closed else range(1, count)
    for k in links:
        previous, following = primitives[k - 1], primitives[k]
        vertex = _vertex(previous, following, junctions[k])
        if vertex is not None:
            previous.end = following.start = vertex
    for k, line in enumerate(primitives):
        if line.kind != "line" or float((line.end - line.start) @ line.direction) > 0:
            continue
        line.start, line.end = _project(line, line.points[0]), _project(line, line.points[-1])
        if closed or k > 0:
            neighbour = primitives[k - 1]
            neighbour.end = _project(neighbour, line.points[0])
        if closed or k + 1 < count:
            neighbour = primitives[(k + 1) % count]
            neighbour.start = _project(neighbour, line.points[-1])
    for primitive in primitives:
        if primitive.kind == "arc":
            primitive.sweep = _arc_sweep_to(primitive, primitive.start, primitive.end)
    return ContourFit(primitives, _outline(primitives, closed=closed), closed=closed)


def _outline(primitives: list[Primitive], closed: bool = True) -> np.ndarray:
    """Contorno formado pelas primitivas: as retas, os pontos dos arcos e,
    onde duas primitivas não se cortam, a ligação entre as suas pontas."""
    outline = []
    count = len(primitives)
    for k, primitive in enumerate(primitives):
        if primitive.kind == "arc":
            outline.extend(_arc_points(primitive))
        else:
            outline.append(primitive.start)
        following = primitives[(k + 1) % count] if (closed or k + 1 < count) else None
        if following is None or float(np.linalg.norm(following.start - primitive.end)) > 1e-9:
            outline.append(primitive.end)
    return np.asarray(outline, dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. União de retas colineares (union_collinear_contours_xld)
# ---------------------------------------------------------------------------
# Valores por omissão do HALCON: MaxDistAbs = 10 px, MaxDistRel = 1,
# MaxShift = 2 px, MaxAngle = 0,1 rad (5,7°). Aqui 5°: um canto real de
# poucos graus (ex.: um chanfro) não pode desaparecer.
UNION_MAX_DIST_ABS = 10.0
UNION_MAX_DIST_REL = 1.0
UNION_MAX_SHIFT = 2.0
UNION_MAX_ANGLE = 5.0           # graus
# Sobreposição tolerada entre as duas retas (o manual: 0,5 px).
UNION_OVERLAP = 0.5


def _line_extent(line: Primitive) -> tuple[np.ndarray, np.ndarray]:
    """Pontas da reta ajustada à extensão dos seus pontos (projeções do
    primeiro e do último ponto do segmento na reta)."""
    return _project(line, line.points[0]), _project(line, line.points[-1])


def _distance_to_line(line: Primitive, q: np.ndarray) -> float:
    """Distância perpendicular de q à reta (infinita)."""
    offset = q - line.point
    return abs(float(offset[0] * line.direction[1] - offset[1] * line.direction[0]))


def _union_cost(a: Primitive, b: Primitive, max_dist_abs: float, max_dist_rel: float,
                max_shift: float, max_angle: float) -> float | None:
    """Custo da união das retas seguidas `a` e `b` (união_collinear_contours_xld),
    ou None se algum critério falha. Cada medida é calculada com cada uma das
    retas como referência e fica a menor:

    * ângulo entre as retas de regressão;
    * falha entre as pontas, medida ao longo da reta de referência
      (sobreposição até UNION_OVERLAP px tolerada);
    * falha relativa: a falha a dividir pelo comprimento da referência;
    * desvio: distância perpendicular da outra reta à de referência.

    O custo é a soma das quatro medidas, cada uma dividida pelo seu limite."""
    cosine = float(np.clip(a.direction @ b.direction, -1.0, 1.0))
    angle = math.degrees(math.acos(cosine))
    a0, a1 = _line_extent(a)
    b0, b1 = _line_extent(b)
    gaps, relatives, shifts = [], [], []
    for reference, (r0, r1), other, (o0, o1) in ((a, (a0, a1), b, (b0, b1)),
                                                 (b, (b0, b1), a, (a0, a1))):
        gap = float((b0 - a1) @ reference.direction)   # ao longo da referência
        length = max(float(np.linalg.norm(r1 - r0)), 1e-9)
        gaps.append(gap)
        relatives.append(max(gap, 0.0) / length)
        shifts.append(max(_distance_to_line(reference, o0), _distance_to_line(reference, o1)))
    gap, relative, shift = min(gaps), min(relatives), min(shifts)
    if (angle > max_angle or shift > max_shift or gap < -UNION_OVERLAP
            or gap > max_dist_abs or relative > max_dist_rel):
        return None
    return (max(gap, 0.0) / max_dist_abs + relative / max_dist_rel
            + shift / max_shift + angle / max_angle)


def union_collinear(fit: ContourFit | None,
                    max_dist_abs: float = UNION_MAX_DIST_ABS,
                    max_dist_rel: float = UNION_MAX_DIST_REL,
                    max_shift: float = UNION_MAX_SHIFT,
                    max_angle: float = UNION_MAX_ANGLE) -> ContourFit | None:
    """Junta as retas seguidas que são a mesma reta
    (``union_collinear_contours_xld``): de cada vez junta o par de menor
    custo e repete até não haver pares; a reta unida é ajustada aos pontos
    das duas (``fit_line_contour_xld`` sobre o contorno unido). Os arcos e
    as retas que não se juntam ficam como estavam; os vértices são
    recalculados. Devolve um ajuste novo (o original não é alterado)."""
    from dataclasses import replace  # noqa: PLC0415

    if fit is None or fit.full_circle or len(fit.lines) < 2:
        return fit
    if any(p.points is None for p in fit.primitives):
        return fit
    primitives = [replace(p) for p in fit.primitives]
    joined = False
    while True:
        count = len(primitives)
        # Fechado: pelo menos 3 primitivas (um contorno fechado não é 2 retas).
        if fit.closed and count <= 3:
            break
        best = None
        for k in range(count if fit.closed else count - 1):
            a, b = primitives[k], primitives[(k + 1) % count]
            if a.kind != "line" or b.kind != "line":
                continue
            cost = _union_cost(a, b, max_dist_abs, max_dist_rel, max_shift, max_angle)
            if cost is not None and (best is None or cost < best[0]):
                best = (cost, k)
        if best is None:
            break
        _cost, k = best
        a, b = primitives[k], primitives[(k + 1) % count]
        try:
            line = _fit_piece(np.vstack([a.points, b.points[1:]]), "line")
        except (np.linalg.LinAlgError, ValueError):
            break
        if k + 1 < count:
            primitives[k : k + 2] = [line]
        else:       # a última com a primeira (fechado)
            primitives = [line] + primitives[1:-1]
        joined = True
    if not joined:
        return fit
    for primitive in primitives:    # pontas de novo nas projeções (sem vértices)
        primitive.start = _project(primitive, primitive.points[0])
        primitive.end = _project(primitive, primitive.points[-1])
    junctions = [p.points[0].copy() for p in primitives]
    return _assemble(primitives, junctions, closed=fit.closed)
