"""Medição 1D (caliper): arestas e pares de arestas ao longo de uma sonda.

Implementação segundo três referências:

* C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
  Applications* (Wiley-VCH), secção 3.7.3 «1D edge extraction»: o perfil é a
  média dos níveis de cinzento perpendicular à direção de medição (o ruído
  desce com 1/sqrt(n)), suavizado e derivado com a derivada da Gaussiana; as
  arestas são os extremos locais da derivada, com |derivada| >= limiar, e a
  posição subpíxel é o vértice da parábola que passa nos 3 valores em torno
  do extremo.
* MVTec HALCON, *Solution Guide III-B: 1D Measuring*: a sonda é um retângulo
  (Row, Column, Phi, Length1, Length2) ou um arco anelar; `measure_pos` devolve
  arestas, `measure_pairs` pares de arestas (largura = IntraDistance,
  distância entre pares = InterDistance), `measure_projection` o perfil, e a
  medição difusa (`fuzzy_measure_pairs`) pontua os candidatos com funções de
  pertença (contraste, tamanho, posição).
* Cognex VisionPro, *Caliper Tool*: o mesmo princípio (projeção → filtro →
  arestas) com pontuação de cada candidato (contraste, posição, tamanho do
  par) e escolha dos melhores resultados.

Convenções (iguais às do resto do programa e às do HALCON):

* As coordenadas são de centro de píxel: o píxel (r, c) tem centro em (r, c).
* Phi em GRAUS, anti-horário no ecrã (o eixo das linhas aponta para baixo):
  a direção de medição é (dx, dy) = (cos Phi, -sin Phi).
* Length1 é a meia-comprimento na direção de medição; Length2 a meia-largura
  sobre a qual se faz a média.
* Transição 'positive' = do escuro para o claro no sentido da medição;
  'negative' = do claro para o escuro; 'all' = ambas.
* Os resultados (posições, distâncias) estão em píxeis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

TRANSITIONS = ("all", "positive", "negative")
PAIR_TRANSITIONS = (
    "all", "positive", "negative",
    "all_strongest", "positive_strongest", "negative_strongest",
)
SELECTIONS = ("all", "first", "last")
INTERPOLATIONS = {
    "nearest_neighbor": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
}
FUZZY_SETS = ("contrast", "size", "position", "position_pair")
MIN_SIGMA = 0.4


class MeasureError(ValueError):
    """Parâmetros inválidos para a medição 1D."""


# ---------------------------------------------------------------- sondas
@dataclass(eq=False)       # compara por identidade (tem arrays numpy)
class MeasureHandle:
    """Sonda de medição (equivalente ao MeasureHandle do HALCON).

    `kind` é 'rectangle' ou 'arc'. A grelha de amostragem (`map_x`, `map_y`,
    forma (n_perpendicular, n_perfil)) é calculada uma vez, na criação, tal
    como no HALCON; `translate` só a desloca.
    """

    kind: str
    params: dict
    width: int
    height: int
    interpolation: str
    t: np.ndarray            # posição ao longo do perfil (px) de cada amostra
    axis_x: np.ndarray       # linha central da sonda (coordenadas da imagem)
    axis_y: np.ndarray
    map_x: np.ndarray
    map_y: np.ndarray
    fuzzy: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        p = self.params
        if self.kind == "rectangle":
            return (f"MeasureHandle(retângulo: Row={p['row']:.1f}, Column={p['column']:.1f}, "
                    f"Phi={p['phi']:.1f}°, Length1={p['length1']:.1f}, Length2={p['length2']:.1f})")
        return (f"MeasureHandle(arco: Row={p['row']:.1f}, Column={p['column']:.1f}, "
                f"Radius={p['radius']:.1f}, AngleStart={p['angle_start']:.1f}°, "
                f"AngleExtent={p['angle_extent']:.1f}°)")

    @property
    def length(self) -> float:
        """Comprimento do perfil em píxeis."""
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    def outline(self) -> list[tuple[float, float]]:
        """Contorno da sonda (x, y) para desenhar."""
        p = self.params
        if self.kind == "rectangle":
            a = math.radians(p["phi"])
            c, s = math.cos(a), math.sin(a)
            x0, y0 = p["column"], p["row"]
            return [
                (x0 + dx * c + dy * s, y0 - dx * s + dy * c)
                for dx, dy in (
                    (-p["length1"], -p["length2"]), (p["length1"], -p["length2"]),
                    (p["length1"], p["length2"]), (-p["length1"], p["length2"]),
                )
            ]
        inner = p["radius"] - p["annulus_radius"]
        outer = p["radius"] + p["annulus_radius"]
        steps = max(8, int(abs(p["angle_extent"]) / 3))
        angles = np.radians(p["angle_start"] + np.linspace(0.0, p["angle_extent"], steps + 1))
        ring = [(p["column"] + outer * math.cos(a), p["row"] - outer * math.sin(a)) for a in angles]
        ring += [(p["column"] + inner * math.cos(a), p["row"] - inner * math.sin(a)) for a in angles[::-1]]
        return ring

    def direction(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Seta do sentido de medição: (início, fim) em (x, y)."""
        n = len(self.t)
        k = max(1, min(n - 1, n // 6))
        return (float(self.axis_x[-k - 1]), float(self.axis_y[-k - 1])), (
            float(self.axis_x[-1]), float(self.axis_y[-1]))

    def point_at(self, position: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) na imagem de uma posição (px) ao longo do perfil."""
        position = np.asarray(position, dtype=float)
        if self.kind == "rectangle":
            # O perfil começa numa ponta; o centro da sonda está a meio.
            position = position - (len(self.t) - 1) / 2
            a = math.radians(self.params["phi"])
            x = self.params["column"] + position * math.cos(a)
            y = self.params["row"] - position * math.sin(a)
            return x, y
        p = self.params
        angle = math.radians(p["angle_start"]) + position / p["radius"] * (
            1.0 if p["angle_extent"] >= 0 else -1.0)
        return p["column"] + p["radius"] * np.cos(angle), p["row"] - p["radius"] * np.sin(angle)

    def normal_at(self, position: float) -> tuple[float, float]:
        """Direção (x, y) unitária ao longo da aresta (perpendicular ao perfil)."""
        if self.kind == "rectangle":
            a = math.radians(self.params["phi"])
            return math.sin(a), math.cos(a)
        x, y = self.point_at(position)
        dx, dy = float(x) - self.params["column"], float(y) - self.params["row"]
        r = math.hypot(dx, dy) or 1.0
        return dx / r, dy / r

    @property
    def half_width(self) -> float:
        """Meia largura do retângulo de medição."""
        p = self.params
        return p["length2"] if self.kind == "rectangle" else p["annulus_radius"]

    def translate(self, row: float, column: float) -> "MeasureHandle":
        """Nova sonda com o centro em (row, column) (translate_measure)."""
        dx, dy = column - self.params["column"], row - self.params["row"]
        params = dict(self.params, row=row, column=column)
        return MeasureHandle(
            self.kind, params, self.width, self.height, self.interpolation,
            self.t, self.axis_x + dx, self.axis_y + dy,
            self.map_x + np.float32(dx), self.map_y + np.float32(dy), dict(self.fuzzy),
        )


def _check_common(width, height, interpolation):
    """Valida a largura, a altura e a interpolação da imagem de medição."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise MeasureError("Width e Height têm de ser o tamanho da imagem (> 0).")
    if interpolation not in INTERPOLATIONS:
        raise MeasureError(
            "Interpolation tem de ser 'nearest_neighbor', 'bilinear' ou 'bicubic'.")
    return width, height


def gen_measure_rectangle2(
    row: float, column: float, phi: float, length1: float, length2: float,
    width: int, height: int, interpolation: str = "bilinear",
) -> MeasureHandle:
    """Sonda retangular (HALCON gen_measure_rectangle2, Phi em graus)."""
    width, height = _check_common(width, height, interpolation)
    if not all(math.isfinite(v) for v in (row, column, phi, length1, length2)):
        raise MeasureError("Os parâmetros da sonda têm de ser números finitos.")
    if length1 < 1 or length2 < 0:
        raise MeasureError("Length1 tem de ser >= 1 e Length2 >= 0.")
    # Amostragem a 1 px ao longo do eixo e a 1 px na perpendicular.
    n = int(math.floor(2 * length1)) + 1
    t = np.linspace(-(n - 1) / 2, (n - 1) / 2, n)
    m = int(math.floor(length2)) * 2 + 1
    s = np.linspace(-(m - 1) / 2, (m - 1) / 2, m)
    a = math.radians(phi)
    ux, uy = math.cos(a), -math.sin(a)          # direção de medição
    vx, vy = math.sin(a), math.cos(a)           # perpendicular (média)
    axis_x = column + t * ux
    axis_y = row + t * uy
    map_x = (axis_x[None, :] + s[:, None] * vx).astype(np.float32)
    map_y = (axis_y[None, :] + s[:, None] * vy).astype(np.float32)
    params = dict(row=float(row), column=float(column), phi=float(phi),
                  length1=float(length1), length2=float(length2))
    return MeasureHandle("rectangle", params, width, height, interpolation,
                         t - t[0], axis_x, axis_y, map_x, map_y)


def gen_measure_arc(
    center_row: float, center_col: float, radius: float, angle_start: float,
    angle_extent: float, annulus_radius: float, width: int, height: int,
    interpolation: str = "bilinear",
) -> MeasureHandle:
    """Sonda em arco anelar (HALCON gen_measure_arc, ângulos em graus).

    O perfil segue o arco de raio `radius` desde `angle_start`, no sentido
    anti-horário se `angle_extent` > 0; a média faz-se na direção radial, de
    radius - annulus_radius a radius + annulus_radius. As posições ao longo
    do perfil são comprimentos de arco (px) medidos sobre o raio `radius`.
    """
    width, height = _check_common(width, height, interpolation)
    values = (center_row, center_col, radius, angle_start, angle_extent, annulus_radius)
    if not all(math.isfinite(v) for v in values):
        raise MeasureError("Os parâmetros da sonda têm de ser números finitos.")
    if radius <= 0 or annulus_radius < 0 or annulus_radius >= radius:
        raise MeasureError("Tem de ser Radius > 0 e 0 <= AnnulusRadius < Radius.")
    if abs(angle_extent) < 1e-9 or abs(angle_extent) > 360:
        raise MeasureError("AngleExtent tem de estar em [-360, 360] e ser diferente de 0.")
    arc = abs(math.radians(angle_extent)) * radius
    n = int(math.floor(arc)) + 1
    if n < 2:
        raise MeasureError("O arco é demasiado curto (menos de 1 px).")
    t = np.linspace(0.0, n - 1, n)              # comprimento de arco, passo 1 px
    sign = 1.0 if angle_extent > 0 else -1.0
    angles = math.radians(angle_start) + sign * t / radius
    m = int(math.floor(annulus_radius)) * 2 + 1
    r = radius + np.linspace(-(m - 1) / 2, (m - 1) / 2, m)
    axis_x = center_col + radius * np.cos(angles)
    axis_y = center_row - radius * np.sin(angles)
    map_x = (center_col + r[:, None] * np.cos(angles)[None, :]).astype(np.float32)
    map_y = (center_row - r[:, None] * np.sin(angles)[None, :]).astype(np.float32)
    params = dict(row=float(center_row), column=float(center_col), radius=float(radius),
                  angle_start=float(angle_start), angle_extent=float(angle_extent),
                  annulus_radius=float(annulus_radius))
    return MeasureHandle("arc", params, width, height, interpolation,
                         t, axis_x, axis_y, map_x, map_y)


# ---------------------------------------------------------------- perfil
def _gray(image: np.ndarray) -> np.ndarray:
    """Imagem em tons de cinzento (float) para extrair o perfil."""
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # imagens BGR (OpenCV)
    return image.astype(np.float32)


def measure_projection(image: np.ndarray, handle: MeasureHandle) -> np.ndarray:
    """Perfil de cinzentos: média perpendicular à direção de medição."""
    gray = _gray(image)
    h, w = gray.shape
    if (w, h) != (handle.width, handle.height):
        raise MeasureError(
            f"A sonda foi criada para {handle.width}x{handle.height} e a imagem "
            f"tem {w}x{h}: cria-a com o tamanho da imagem.")
    inside = (
        (handle.map_x >= -0.5) & (handle.map_x <= w - 0.5)
        & (handle.map_y >= -0.5) & (handle.map_y <= h - 0.5)
    )
    if not inside.any():
        raise MeasureError("A sonda está toda fora da imagem.")
    samples = cv2.remap(gray, handle.map_x, handle.map_y,
                        INTERPOLATIONS[handle.interpolation],
                        borderMode=cv2.BORDER_REPLICATE)
    # Só se faz a média com as amostras dentro da imagem (como o HALCON, que
    # ignora a parte da sonda fora do domínio); colunas vazias replicam.
    counts = inside.sum(axis=0)
    total = np.where(inside, samples, 0.0).sum(axis=0)
    profile = np.where(counts > 0, total / np.maximum(counts, 1), samples.mean(axis=0))
    return profile.astype(np.float64)


def gaussian_derivative_kernel(sigma: float) -> np.ndarray:
    """Derivada discreta da Gaussiana, normalizada (rampa unitária -> 1)."""
    radius = max(1, int(math.ceil(4.0 * sigma)))
    k = np.arange(-radius, radius + 1, dtype=float)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= g.sum()
    dg = -k / sigma ** 2 * g
    return dg / float(np.sum(-k * dg))


def profile_derivative(profile: np.ndarray, sigma: float) -> np.ndarray:
    """Perfil suavizado e derivado (convolução com a derivada da Gaussiana)."""
    if not math.isfinite(sigma) or sigma < MIN_SIGMA:
        raise MeasureError(f"Sigma tem de ser >= {MIN_SIGMA}.")
    kernel = gaussian_derivative_kernel(sigma)
    radius = len(kernel) // 2
    if len(profile) < 3:
        raise MeasureError("O perfil é demasiado curto (aumenta Length1).")
    padded = np.pad(profile, radius, mode="edge")
    # np.convolve inverte o kernel: d[i] = sum_k p[i - k] * h[k].
    return np.convolve(padded, kernel, mode="valid")


# ---------------------------------------------------------------- arestas
@dataclass
class Edge:
    """Uma aresta do perfil: posição ao longo do perfil, amplitude e
    coordenadas (x, y).
    """
    position: float      # px ao longo do perfil
    amplitude: float     # derivada no extremo (cinzentos/px, com sinal)
    x: float
    y: float

    @property
    def row(self) -> float:
        """Coordenada y (linha) da aresta."""
        return self.y

    @property
    def column(self) -> float:
        """Coordenada x (coluna) da aresta."""
        return self.x


def _extract_edges(profile: np.ndarray, handle: MeasureHandle, sigma: float,
                   threshold: float) -> list[Edge]:
    """Arestas do perfil: máximos da derivada gaussiana acima do limiar."""
    if not math.isfinite(threshold) or threshold < 0:
        raise MeasureError("Threshold tem de ser >= 0.")
    d = profile_derivative(profile, sigma)
    mag = np.abs(d)
    n = len(d)
    edges: list[Edge] = []
    radius = len(gaussian_derivative_kernel(sigma)) // 2
    for i in range(1, n - 1):
        # Junto às pontas o filtro vê o prolongamento do perfil (sem aresta
        # real): ignoram-se as amostras a menos de 1 sigma da ponta.
        if min(i, n - 1 - i) < min(radius, max(1, int(round(sigma)))):
            continue
        if mag[i] < threshold or mag[i] < mag[i - 1] or mag[i] <= mag[i + 1]:
            continue
        if d[i - 1] * d[i] < 0 or d[i + 1] * d[i] < 0:
            # Extremo isolado entre sinais opostos: usa só o lado coerente.
            offset = 0.0
            amplitude = d[i]
        else:
            denominator = d[i - 1] - 2 * d[i] + d[i + 1]
            offset = 0.0 if abs(denominator) < 1e-12 else 0.5 * (d[i - 1] - d[i + 1]) / denominator
            offset = float(np.clip(offset, -0.5, 0.5))
            amplitude = d[i] - 0.25 * (d[i - 1] - d[i + 1]) * offset
        position = float(np.interp(i + offset, np.arange(n), handle.t))
        x, y = handle.point_at(position)
        edges.append(Edge(position, float(amplitude), float(x), float(y)))
    return edges


def _filter_transition(edges: list[Edge], transition: str) -> list[Edge]:
    """Mantém só as arestas da transição pedida (positive, negative ou all)."""
    if transition == "positive":
        return [e for e in edges if e.amplitude > 0]
    if transition == "negative":
        return [e for e in edges if e.amplitude < 0]
    return list(edges)


def _select(items: list, select: str) -> list:
    """Escolhe as arestas pedidas (first, last ou all)."""
    if select not in SELECTIONS:
        raise MeasureError("Select tem de ser 'all', 'first' ou 'last'.")
    if not items or select == "all":
        return items
    return [items[0]] if select == "first" else [items[-1]]


def measure_pos(image: np.ndarray, handle: MeasureHandle, sigma: float,
                threshold: float, transition: str = "all", select: str = "all"
                ) -> tuple[list[Edge], list[float]]:
    """Arestas retas perpendiculares à sonda; devolve (arestas, distâncias)."""
    if transition not in TRANSITIONS:
        raise MeasureError("Transition tem de ser 'all', 'positive' ou 'negative'.")
    profile = measure_projection(image, handle)
    edges = _select(_filter_transition(
        _extract_edges(profile, handle, sigma, threshold), transition), select)
    distances = [b.position - a.position for a, b in zip(edges, edges[1:])]
    return edges, distances


# ---------------------------------------------------------------- pares
@dataclass
class EdgePair:
    """Par de arestas (início e fim de uma largura)."""
    first: Edge
    second: Edge
    score: float = 1.0

    @property
    def width(self) -> float:
        """Distância entre as duas arestas do par."""
        return self.second.position - self.first.position

    @property
    def center(self) -> tuple[float, float]:
        """Ponto médio do par de arestas."""
        return ((self.first.x + self.second.x) / 2, (self.first.y + self.second.y) / 2)


def _runs(edges: list[Edge]) -> list[list[Edge]]:
    """Agrupa arestas consecutivas com a mesma polaridade."""
    runs: list[list[Edge]] = []
    for edge in edges:
        if runs and (runs[-1][-1].amplitude > 0) == (edge.amplitude > 0):
            runs[-1].append(edge)
        else:
            runs.append([edge])
    return runs


def pair_edges(edges: list[Edge], transition: str) -> list[EdgePair]:
    """Agrupa arestas em pares de polaridade oposta (regras do measure_pairs).

    'positive': a 1.ª aresta do par é escuro->claro e a 2.ª claro->escuro
    (mede uma zona clara); 'negative' o contrário (zona escura); 'all': a
    polaridade da 1.ª aresta encontrada define a dos pares. Entre arestas
    seguidas com a mesma polaridade usa-se a mais próxima do par (variante
    simples) ou a de maior amplitude (variantes '_strongest').
    """
    if transition not in PAIR_TRANSITIONS:
        raise MeasureError(
            "Transition tem de ser 'all', 'positive', 'negative' ou a variante "
            "'_strongest' (ex.: 'positive_strongest').")
    strongest = transition.endswith("_strongest")
    base = transition.replace("_strongest", "")
    runs = _runs(edges)
    if not runs:
        return []
    if base == "all":
        first_positive = runs[0][0].amplitude > 0
    else:
        first_positive = base == "positive"
    pairs: list[EdgePair] = []
    i = 0
    while i < len(runs) - 1:
        run = runs[i]
        if (run[0].amplitude > 0) != first_positive:
            i += 1
            continue
        nxt = runs[i + 1]
        if strongest:
            first = max(run, key=lambda e: abs(e.amplitude))
            second = max(nxt, key=lambda e: abs(e.amplitude))
        else:
            first, second = run[-1], nxt[0]
        pairs.append(EdgePair(first, second))
        i += 2
    return pairs


def _all_pairs(image: np.ndarray, handle: MeasureHandle, sigma: float,
               threshold: float, transition: str) -> list[EdgePair]:
    """Todos os pares de arestas ao longo da sonda.

    Num arco fechado (360°) o perfil lê-se à volta: o objeto que passa pelo
    início do arco ficava cortado em dois (e perdia-se). O início passa para o
    meio do maior intervalo sem arestas, os pares procuram-se no perfil dado a
    volta e as posições voltam a ser as da sonda escrita (desde o seu
    AngleStart): cada objeto aparece uma vez, esteja onde estiver; o que passa
    pelo início fica no fim, com a 2.ª aresta depois do fim do perfil."""
    profile = measure_projection(image, handle)
    edges = _extract_edges(profile, handle, sigma, threshold)
    p = handle.params
    if handle.kind != "arc" or abs(abs(p["angle_extent"]) - 360.0) > 1e-6 or len(edges) < 2:
        return pair_edges(edges, transition)
    period = math.radians(abs(p["angle_extent"])) * p["radius"]
    positions = sorted(e.position for e in edges)
    gaps = [(positions[k + 1] - positions[k], positions[k])
            for k in range(len(positions) - 1)]
    gaps.append((positions[0] + period - positions[-1], positions[-1]))
    gap, start = max(gaps)
    middle = (start + gap / 2) % period
    sign = 1.0 if p["angle_extent"] > 0 else -1.0
    turned = gen_measure_arc(
        p["row"], p["column"], p["radius"],
        p["angle_start"] + sign * math.degrees(middle / p["radius"]),
        p["angle_extent"], p["annulus_radius"], handle.width, handle.height,
        handle.interpolation)
    edges = _extract_edges(measure_projection(image, turned), turned, sigma, threshold)
    around = edges + [Edge(e.position + period, e.amplitude, e.x, e.y) for e in edges]
    pairs = []
    for pair in pair_edges(around, transition):
        if pair.first.position >= period:
            continue            # repetição (a 2.ª volta)
        shift = middle - (period if pair.first.position + middle >= period else 0.0)
        pairs.append(EdgePair(
            Edge(pair.first.position + shift, pair.first.amplitude, pair.first.x, pair.first.y),
            Edge(pair.second.position + shift, pair.second.amplitude,
                 pair.second.x, pair.second.y),
            pair.score))
    return sorted(pairs, key=lambda pair: pair.first.position)


def count_objects(image: np.ndarray, handle: MeasureHandle, sigma: float,
                  threshold: float, transition: str = "all") -> list[EdgePair]:
    """Deteção dos objetos ao longo da sonda (ex.: dentes de uma roda num
    arco): cada objeto é um par de arestas de polaridade oposta (as mesmas
    regras e os mesmos pares do measure_pairs com 'all'). Devolve os pares; o
    número de objetos é o tamanho da lista. Não mede larguras: é a etapa que
    diz quantos objetos há, antes de os medir com measure_pairs."""
    return _all_pairs(image, handle, sigma, threshold, transition)


def measure_pairs(image: np.ndarray, handle: MeasureHandle, sigma: float,
                  threshold: float, transition: str = "all", select: str = "all"
                  ) -> tuple[list[EdgePair], list[float], list[float]]:
    """Pares de arestas; devolve (pares, IntraDistance, InterDistance). Num
    arco fechado (360°) lê o perfil à volta (ver _all_pairs)."""
    pairs = _select(_all_pairs(image, handle, sigma, threshold, transition), select)
    intra = [p.width for p in pairs]
    inter = [b.first.position - a.second.position for a, b in zip(pairs, pairs[1:])]
    return pairs, intra, inter


# ---------------------------------------------------------------- difusa
def fuzzy_function(points: list[float]) -> list[tuple[float, float]]:
    """Função de pertença linear por troços: [x1, y1, x2, y2, ...]."""
    values = [float(v) for v in points]
    if len(values) < 4 or len(values) % 2:
        raise MeasureError(
            "A função tem de ter pares X, Y: [x1, y1, x2, y2, ...] (mínimo 2 pontos).")
    pts = list(zip(values[::2], values[1::2]))
    xs = [p[0] for p in pts]
    if any(b <= a for a, b in zip(xs, xs[1:])):
        raise MeasureError("Os X da função têm de ser crescentes.")
    if any(not 0.0 <= y <= 1.0 for _, y in pts):
        raise MeasureError("Os Y da função (pertença) têm de estar entre 0 e 1.")
    return pts


def _membership(function: list[tuple[float, float]], value: float) -> float:
    """Valor da função de pertença difusa (interpolação linear) em `value`."""
    xs, ys = zip(*function)
    return float(np.interp(value, xs, ys))


def set_fuzzy_measure(handle: MeasureHandle, set_type: str, function: list[float]):
    """Define uma função de pertença da medição difusa.

    'contrast': |amplitude| da aresta; 'size': largura do par (px);
    'position': posição da aresta ao longo da sonda (px, desde o início);
    'position_pair': posição do centro do par (px, desde o início).
    """
    if set_type not in FUZZY_SETS:
        raise MeasureError(
            "SetType tem de ser 'contrast', 'size', 'position' ou 'position_pair'.")
    handle.fuzzy[set_type] = fuzzy_function(function)


def reset_fuzzy_measure(handle: MeasureHandle, set_type: str = "all"):
    """Apaga as funções difusas do handle (todas ou só de um tipo)."""
    if set_type == "all":
        handle.fuzzy.clear()
    else:
        handle.fuzzy.pop(set_type, None)


def _edge_score(handle: MeasureHandle, edge: Edge) -> float:
    """Pontuação difusa de uma aresta (contraste e posição)."""
    score = 1.0
    if "contrast" in handle.fuzzy:
        score *= _membership(handle.fuzzy["contrast"], abs(edge.amplitude))
    if "position" in handle.fuzzy:
        score *= _membership(handle.fuzzy["position"], edge.position)
    return score


def _pair_score(handle: MeasureHandle, first: Edge, second: Edge) -> float:
    """Pontuação difusa de um par (média geométrica das pertenças)."""
    # Média geométrica das pertenças (como na pontuação do HALCON/Cognex).
    factors = [_edge_score(handle, first), _edge_score(handle, second)]
    if "size" in handle.fuzzy:
        factors.append(_membership(handle.fuzzy["size"], second.position - first.position))
    if "position_pair" in handle.fuzzy:
        factors.append(_membership(handle.fuzzy["position_pair"],
                                   (first.position + second.position) / 2))
    if min(factors) <= 0:
        return 0.0
    return float(np.prod(factors) ** (1.0 / len(factors)))


def fuzzy_measure_pos(image: np.ndarray, handle: MeasureHandle, sigma: float,
                      amp_thresh: float, fuzzy_thresh: float, transition: str = "all"
                      ) -> tuple[list[Edge], list[float], list[float]]:
    """Arestas com pontuação >= FuzzyThresh: (arestas, pontuações, distâncias)."""
    if transition not in TRANSITIONS:
        raise MeasureError("Transition tem de ser 'all', 'positive' ou 'negative'.")
    if not 0.0 <= fuzzy_thresh <= 1.0:
        raise MeasureError("FuzzyThresh tem de estar entre 0 e 1.")
    profile = measure_projection(image, handle)
    edges = _filter_transition(_extract_edges(profile, handle, sigma, amp_thresh), transition)
    kept = [(e, _edge_score(handle, e)) for e in edges]
    kept = [(e, s) for e, s in kept if s >= fuzzy_thresh and s > 0]
    result = [e for e, _ in kept]
    return result, [s for _, s in kept], [b.position - a.position for a, b in zip(result, result[1:])]


def fuzzy_measure_pairs(image: np.ndarray, handle: MeasureHandle, sigma: float,
                        amp_thresh: float, fuzzy_thresh: float, transition: str = "all"
                        ) -> tuple[list[EdgePair], list[float], list[float]]:
    """Pares escolhidos pela pontuação difusa (estilo Cognex Caliper).

    Ao contrário do measure_pairs (que só junta arestas vizinhas), avaliam-se
    TODAS as combinações (1.ª aresta, 2.ª aresta posterior com a polaridade
    oposta), pontuadas pelas funções de pertença; escolhem-se os pares por
    ordem decrescente de pontuação, sem sobreposição, e devolvem-se ordenados
    ao longo da sonda. Assim, uma aresta parasita no meio de uma peça não
    estraga a medição da largura se a função 'size' disser a largura esperada.
    """
    if transition not in TRANSITIONS:
        raise MeasureError("Transition tem de ser 'all', 'positive' ou 'negative'.")
    if not 0.0 <= fuzzy_thresh <= 1.0:
        raise MeasureError("FuzzyThresh tem de estar entre 0 e 1.")
    profile = measure_projection(image, handle)
    edges = _extract_edges(profile, handle, sigma, amp_thresh)
    if transition == "all" and edges:
        first_positive = edges[0].amplitude > 0
    else:
        first_positive = transition != "negative"
    candidates = []
    for i, a in enumerate(edges):
        if (a.amplitude > 0) != first_positive:
            continue
        for b in edges[i + 1:]:
            if (b.amplitude > 0) == first_positive:
                continue
            score = _pair_score(handle, a, b)
            if score >= fuzzy_thresh and score > 0:
                candidates.append(EdgePair(a, b, score))
    candidates.sort(key=lambda p: (-p.score, p.width))
    chosen: list[EdgePair] = []
    for pair in candidates:
        lo, hi = pair.first.position, pair.second.position
        if all(hi < c.first.position or lo > c.second.position for c in chosen):
            chosen.append(pair)
    chosen.sort(key=lambda p: p.first.position)
    intra = [p.width for p in chosen]
    inter = [b.first.position - a.second.position for a, b in zip(chosen, chosen[1:])]
    return chosen, intra, inter
