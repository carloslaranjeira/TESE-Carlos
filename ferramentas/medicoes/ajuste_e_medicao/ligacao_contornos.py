"""Ligação dos pontos subpíxel da deteção em contornos (XLD).

Primeiro passo do lado do AJUSTE: os detetores (Canny-Steger, Cheng et al.
2025; Roberts-Zernike, Xie et al. 2020) dão só pontos subpíxel soltos, com a
normal à aresta em cada um; os artigos não os ligam. Aqui ligam-se, pela
ordem ao longo da aresta, em contornos abertos ou fechados, para os mínimos
quadrados (ou o RANSAC / B-snake) os ajustarem.

Referências
-----------
* C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
  Applications*, 2.ª ed., Wiley-VCH, 2018, secção 3.7.3 (os pontos de aresta
  subpíxel são ligados em contornos pela vizinhança dos píxeis).
* C. Steger, «An Unbiased Detector of Curvilinear Structures», IEEE
  Trans. PAMI 20(2), 1998, secção 4 (o ponto seguinte é o vizinho que
  minimiza a distância mais a diferença de direção).
* HALCON ``union_adjacent_contours_xld`` / ``close_contours_xld``: contornos
  cujas pontas estão perto juntam-se; um contorno cujas pontas se tocam
  fecha-se.

Cada píxel tem no máximo um ponto (com vários — o Roberts-Zernike pode
estimar a mesma aresta a partir de píxeis vizinhos — fica a média). A
ligação segue a aresta para os dois lados a partir de cada ponto livre.
"""

from __future__ import annotations

import math

import numpy as np

# Peso da diferença de direção (rad) face à distância (px) no custo de
# Steger: custo = d + DIRECTION_WEIGHT·β.
DIRECTION_WEIGHT = 1.0

# Respostas duplas: pontos na mesma secção transversal do ponto escolhido
# (a menos de DUPLICATE_ACROSS px ao longo da normal e de DUPLICATE_ALONG
# px ao longo da aresta) são a mesma aresta estimada a partir de outro
# píxel (ex.: no Roberts-Zernike vários píxeis da janela 7×7 estimam a
# mesma aresta). Não começam outro contorno paralelo.
DUPLICATE_ACROSS = 1.5
DUPLICATE_ALONG = 0.75

# Junção de pontas (HALCON: union_adjacent_contours_xld / close_contours_xld).
# Os detetores deixam falhas onde não dão ponto (ex.: o Canny-Steger não dá
# ponto quando o máximo cai fora do píxel, eq. 10 de Cheng et al. — numa
# aresta exatamente entre duas linhas de píxeis isso acontece em vários
# píxeis seguidos). Duas pontas juntam-se (e um contorno fecha-se):
# * se estiverem a ≤ CLOSE_DISTANCE px, sempre;
# * se estiverem a ≤ MAX_GAP px e a falha seguir a direção das duas pontas
#   (desvio ≤ MAX_GAP_ANGLE), como a continuação da mesma aresta.
CLOSE_DISTANCE = 3.0
MAX_GAP = 12.0
MAX_GAP_ANGLE = 30.0  # graus
END_DIRECTION_POINTS = 4  # pontos usados para a direção de cada ponta

# Contornos com menos comprimento do que isto (px) são ruído.
MIN_LENGTH = 20.0

# Número máximo de pontos por contorno (subamostragem uniforme).
MAX_POINTS = 3000


def _pixel_of(points: np.ndarray, shape: tuple[int, int]):
    """Píxel (x, y) de cada ponto: floor(coordenada + ½). Não se usa o
    np.rint, que arredonda os ,5 para o par: numa aresta exatamente entre
    duas linhas de píxeis (frequente em retroiluminação) os pontos caíam
    em linhas alternadas e a ligação partia-se."""
    height, width = shape
    px = np.clip(np.floor(points[:, 0] + 0.5).astype(np.intp), 0, width - 1)
    py = np.clip(np.floor(points[:, 1] + 0.5).astype(np.intp), 0, height - 1)
    return px, py


def _merge_per_pixel(points, normals, shape):
    """Um ponto por píxel: a média dos pontos que caem no mesmo píxel, com
    as normais orientadas como a do primeiro."""
    height, width = shape
    px, py = _pixel_of(points, shape)
    key = py * width + px
    unique, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    reference = normals[first[inverse]]
    sign = np.where(np.sum(normals * reference, axis=1) < 0, -1.0, 1.0)
    count = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    sums = np.zeros((len(unique), 2))
    normal_sums = np.zeros((len(unique), 2))
    np.add.at(sums, inverse, points)
    np.add.at(normal_sums, inverse, normals * sign[:, None])
    cell_points = sums / count[:, None]
    cell_normals = normal_sums / np.maximum(
        np.linalg.norm(normal_sums, axis=1, keepdims=True), 1e-12
    )
    grid = np.full(shape, -1, dtype=np.intp)
    grid[unique // width, unique % width] = np.arange(len(unique))
    return cell_points, cell_normals, grid, unique % width, unique // width


def _ahead(direction: np.ndarray, ring: int) -> list[tuple[int, int]]:
    """Deslocamentos (dx, dy) dos píxeis candidatos a ponto seguinte.

    Anel 1 (os 8 vizinhos): os que não ficam para trás (até 90° da direção
    da aresta). Steger (1998) só olha para os 3 vizinhos à frente, o que
    chega para LINHAS; num CONTORNO de aresta (MVAA 3.7.3) a ligação é pela
    vizinhança 8 do píxel, para seguir também os cantos vivos (viragem de
    90°). Anel 2 (para saltar um píxel em falta): os que ficam a menos de
    50° da direção."""
    offsets = []
    for dy in range(-ring, ring + 1):
        for dx in range(-ring, ring + 1):
            if max(abs(dx), abs(dy)) != ring:
                continue
            cosine = (dx * direction[0] + dy * direction[1]) / math.hypot(dx, dy)
            limit = -1e-9 if ring == 1 else math.cos(math.radians(50))
            if cosine >= limit:
                offsets.append((dx, dy))
    return offsets


def _tangent(normal: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Direção da aresta (perpendicular à normal) no sentido de `previous`."""
    tangent = np.array([-normal[1], normal[0]])
    return tangent if tangent @ previous >= 0 else -tangent


def link_edge_points(
    points: np.ndarray,
    normals: np.ndarray,
    shape: tuple[int, int],
    mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Liga os pontos subpíxel (x, y) em contornos ordenados.

    `normals`: normal unitária à aresta em cada ponto (dada pelo detetor);
    `shape`: (altura, largura) da imagem; `mask`: só os pontos em píxeis
    ≠ 0 (ex.: a ROI). Um contorno fechado não repete o 1.º ponto no fim."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return []
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    height, width = shape
    if mask is not None:
        px, py = _pixel_of(points, shape)
        inside = mask[py, px] > 0
        points, normals = points[inside], normals[inside]
        if not len(points):
            return []
    cell_points, cell_normals, grid, cells_x, cells_y = _merge_per_pixel(
        points, normals, shape
    )
    used = np.zeros(len(cell_points), dtype=bool)

    def candidates(cell: int, direction: np.ndarray, ring: int) -> list[int]:
        found = []
        for dx, dy in _ahead(direction, ring):
            x, y = cells_x[cell] + dx, cells_y[cell] + dy
            if 0 <= x < width and 0 <= y < height and grid[y, x] >= 0:
                found.append(int(grid[y, x]))
        return found

    def suppress_duplicates(cell: int) -> None:
        """Marca como usados os pontos na secção transversal de `cell`."""
        normal = cell_normals[cell]
        tangent = np.array([-normal[1], normal[0]])
        x0, y0 = cells_x[cell], cells_y[cell]
        for y in range(max(y0 - 2, 0), min(y0 + 3, height)):
            for x in range(max(x0 - 2, 0), min(x0 + 3, width)):
                other = grid[y, x]
                if other < 0 or used[other] or other == cell:
                    continue
                offset = cell_points[other] - cell_points[cell]
                if (abs(float(offset @ normal)) < DUPLICATE_ACROSS
                        and abs(float(offset @ tangent)) < DUPLICATE_ALONG):
                    used[other] = True

    def follow(start: int, direction: np.ndarray) -> tuple[list[int], bool]:
        """Segue a aresta a partir de `start` no sentido `direction`.
        Devolve os pontos seguintes e se o contorno voltou ao início."""
        chain: list[int] = []
        current = start
        while True:
            chosen, chosen_cost, closed = None, math.inf, False
            for ring in (1, 2):
                for cell in candidates(current, direction, ring):
                    if cell == start and len(chain) >= 4:
                        closed = True
                        continue
                    if used[cell]:
                        continue
                    step = cell_points[cell] - cell_points[current]
                    distance = float(np.linalg.norm(step))
                    # Custo de Steger: distância + diferença de direção da
                    # aresta (β, entre as normais) ...
                    cosine = abs(float(cell_normals[cell] @ cell_normals[current]))
                    beta = math.acos(min(1.0, cosine))
                    # ... + a viragem do passo face à direção atual (só
                    # pesa quando há escolha: ex. num canto, seguir em
                    # frente ganha a um vizinho de lado).
                    turn = math.acos(max(-1.0, min(1.0, float(step @ direction) / max(distance, 1e-12))))
                    cost = distance + DIRECTION_WEIGHT * (beta + turn)
                    if cost < chosen_cost:
                        chosen, chosen_cost = cell, cost
                if chosen is not None or closed:
                    break
            if chosen is None:
                return chain, closed
            used[chosen] = True
            # Respostas duplas da mesma aresta ficam gastas.
            suppress_duplicates(chosen)
            chain.append(chosen)
            # Nova direção: a da aresta no ponto escolhido, no sentido do passo.
            step = cell_points[chosen] - cell_points[current]
            direction = _tangent(cell_normals[chosen], step if step @ step > 1e-12 else direction)
            current = chosen

    chains: list[list[int]] = []
    for start in range(len(cell_points)):
        if used[start]:
            continue
        used[start] = True
        suppress_duplicates(start)
        tangent = np.array([-cell_normals[start][1], cell_normals[start][0]])
        forward, closed = follow(int(start), tangent)
        if closed:
            order = [int(start)] + forward
        else:
            backward, _ = follow(int(start), -tangent)
            order = backward[::-1] + [int(start)] + forward
        chains.append(order)

    contours = []
    for order in _join_chains(chains, cell_points):
        contour = cell_points[order]
        if len(contour) < 3:
            continue
        length = float(np.sum(np.linalg.norm(np.diff(contour, axis=0), axis=1)))
        if length < MIN_LENGTH:
            continue
        if len(contour) > MAX_POINTS:
            contour = contour[np.linspace(0, len(contour) - 1, MAX_POINTS, dtype=np.intp)]
        if _closes(contour):
            # Fechado: repete o 1.º ponto no fim, para o ajuste o saber.
            contour = np.vstack([contour, contour[:1]])
        contours.append(contour)
    return contours


def _end_direction(points: np.ndarray) -> np.ndarray:
    """Direção (unitária) com que o contorno sai pela sua ÚLTIMA ponta."""
    tail = points[-END_DIRECTION_POINTS:]
    vector = tail[-1] - tail[0]
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else np.zeros(2)


def _can_join(before: np.ndarray, after: np.ndarray) -> float | None:
    """Falha entre a última ponta de `before` e a primeira de `after`, se
    as duas se podem juntar (None se não)."""
    gap_vector = after[0] - before[-1]
    gap = float(np.linalg.norm(gap_vector))
    if gap <= CLOSE_DISTANCE:
        return gap
    if gap > MAX_GAP or len(before) < END_DIRECTION_POINTS or len(after) < END_DIRECTION_POINTS:
        return None
    direction = gap_vector / gap
    limit = math.cos(math.radians(MAX_GAP_ANGLE))
    outgoing = _end_direction(before)
    incoming = -_end_direction(after[::-1])
    if outgoing @ direction >= limit and incoming @ direction >= limit:
        return gap
    return None


def _closes(points: np.ndarray) -> bool:
    """A última ponta do contorno junta-se à primeira (contorno fechado)?"""
    return len(points) >= 2 * END_DIRECTION_POINTS and _can_join(points, points) is not None


def _join_chains(chains: list[list[int]], cell_points: np.ndarray) -> list[list[int]]:
    """Junta os contornos cujas pontas se podem juntar (_can_join), a falha
    mais pequena primeiro."""
    chains = [list(c) for c in chains if c]
    joined = True
    while joined:
        joined = False
        for a in range(len(chains)):
            points_a = cell_points[chains[a]]
            if _closes(points_a):
                continue  # já fechado
            best = None
            for b in range(len(chains)):
                if b == a:
                    continue
                points_b = cell_points[chains[b]]
                for flip_a in (False, True):
                    for flip_b in (False, True):
                        first = points_a[::-1] if flip_a else points_a
                        second = points_b[::-1] if flip_b else points_b
                        gap = _can_join(first, second)
                        if gap is not None and (best is None or gap < best[0]):
                            best = (gap, b, flip_a, flip_b)
            if best is None:
                continue
            _gap, b, flip_a, flip_b = best
            first = chains[a][::-1] if flip_a else chains[a]
            second = chains[b][::-1] if flip_b else chains[b]
            chains[a] = first + second
            del chains[b]
            joined = True
            break
    return chains


def is_closed(contour: np.ndarray) -> bool:
    """O contorno é fechado? (os contornos fechados da ligação repetem o
    1.º ponto no fim)."""
    contour = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    return len(contour) >= 4 and float(np.linalg.norm(contour[-1] - contour[0])) <= 1e-9


def find_edge_contours(
    edges: np.ndarray,
    subpixel_points: np.ndarray | None,
    normals: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Contornos ordenados (x, y) a partir do resultado de um detetor.

    `edges`: mapa dos pontos do detetor (já recortado à ROI, se houver): só
    contam os pontos em píxeis marcados. `subpixel_points`, `normals`: os
    pontos e a normal à aresta em cada um."""
    if subpixel_points is None or not len(subpixel_points):
        return []
    if normals is None or len(normals) != len(subpixel_points):
        raise ValueError(
            "A ligação dos contornos precisa da normal à aresta em cada ponto "
            "(dada pelo detetor Canny-Steger ou Roberts-Zernike)."
        )
    return link_edge_points(subpixel_points, normals, edges.shape[:2], mask=edges)
