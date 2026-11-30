"""Medições geométricas básicas entre elementos (pontos, retas, círculos).

Os pontos são pares (a, b) em qualquer ordem consistente — no programa usa-se
(Row, Column), como no HALCON. Uma reta é dada por dois pontos (p1, p2); um
segmento também. Os ângulos são devolvidos em graus.
"""
import math

import numpy as np

from ferramentas.comum import Point

_EPS = 1e-12


def distance(p1: Point, p2: Point) -> float:
    """Distância euclidiana entre dois pontos."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _direction(p1: Point, p2: Point) -> tuple[float, float]:
    """Vetor unitário de p1 para p2 (erro se os pontos coincidem)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < _EPS:
        raise ValueError("Os dois pontos da reta são iguais: não definem uma reta.")
    return dx / length, dy / length


def midpoint(p1: Point, p2: Point) -> tuple[float, float]:
    """Ponto médio entre dois pontos."""
    return (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0


def projection_point_line(p: Point, l1: Point, l2: Point) -> tuple[float, float]:
    """Pé da perpendicular de p sobre a reta (infinita) l1-l2."""
    ux, uy = _direction(l1, l2)
    t = (p[0] - l1[0]) * ux + (p[1] - l1[1]) * uy
    return l1[0] + t * ux, l1[1] + t * uy


def closest_point_segment(p: Point, s1: Point, s2: Point) -> tuple[float, float]:
    """Ponto do segmento s1-s2 mais próximo de p."""
    dx, dy = s2[0] - s1[0], s2[1] - s1[1]
    length2 = dx * dx + dy * dy
    if length2 < _EPS:
        return float(s1[0]), float(s1[1])
    t = ((p[0] - s1[0]) * dx + (p[1] - s1[1]) * dy) / length2
    t = min(1.0, max(0.0, t))
    return s1[0] + t * dx, s1[1] + t * dy


def angle_lines(a1: Point, a2: Point, b1: Point, b2: Point) -> float:
    """Ângulo entre as direções a1→a2 e b1→b2, em graus, de 0 a 180.

    Retas paralelas com o mesmo sentido dão 0; com sentido oposto dão 180.
    O ângulo entre retas sem sentido (0–90) é min(A, 180 − A)."""
    ux, uy = _direction(a1, a2)
    vx, vy = _direction(b1, b2)
    cos = max(-1.0, min(1.0, ux * vx + uy * vy))
    return math.degrees(math.acos(cos))


def angle_line_horizontal(p1: Point, p2: Point) -> float:
    """Ângulo da direção (row, col) p1→p2 com o eixo horizontal da imagem,
    em graus, no sentido anti-horário (como se vê no ecrã), de −180 a 180."""
    _direction(p1, p2)
    return math.degrees(math.atan2(-(p2[0] - p1[0]), p2[1] - p1[1]))


def intersection_lines(
    a1: Point, a2: Point, b1: Point, b2: Point
) -> tuple[float, float] | None:
    """Ponto de interseção das retas (infinitas) a1-a2 e b1-b2; None se
    forem paralelas."""
    _direction(a1, a2)
    _direction(b1, b2)
    rx, ry = a2[0] - a1[0], a2[1] - a1[1]
    sx, sy = b2[0] - b1[0], b2[1] - b1[1]
    cross = rx * sy - ry * sx
    scale = math.hypot(rx, ry) * math.hypot(sx, sy)
    if abs(cross) <= 1e-9 * scale:
        return None
    t = ((b1[0] - a1[0]) * sy - (b1[1] - a1[1]) * sx) / cross
    return a1[0] + t * rx, a1[1] + t * ry


def circle_three_points(
    p1: Point, p2: Point, p3: Point
) -> tuple[float, float, float]:
    """Círculo que passa pelos três pontos: (centro_a, centro_b, raio)."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    scale = max(distance(p1, p2), distance(p2, p3), distance(p1, p3), 1.0)
    if abs(d) <= 1e-9 * scale * scale:
        raise ValueError("Os três pontos estão alinhados: não definem um círculo.")
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return ux, uy, distance((ux, uy), p1)


def fit_line_points(points) -> tuple[tuple[float, float], tuple[float, float]]:
    """Reta por mínimos quadrados ortogonais (PCA) a dois ou mais pontos.

    Devolve o segmento entre as projeções extremas dos pontos na reta."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        raise ValueError("São precisos pelo menos 2 pontos para ajustar uma reta.")
    center = pts.mean(axis=0)
    _, singular, vt = np.linalg.svd(pts - center)
    if singular[0] < _EPS:
        raise ValueError("Os pontos são todos iguais: não definem uma reta.")
    direction = vt[0]
    t = (pts - center) @ direction
    start = center + t.min() * direction
    end = center + t.max() * direction
    return (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))


def fit_circle_points(points) -> tuple[float, float, float]:
    """Círculo por mínimos quadrados (Kåsa) a três ou mais pontos:
    (centro_a, centro_b, raio). O mesmo Kåsa do ajuste de contornos
    (minimos_quadrados), sem pesos."""
    from ferramentas.medicoes.ajuste_e_medicao.minimos_quadrados import _algebraic_circle  # noqa: PLC0415

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("São precisos pelo menos 3 pontos para ajustar um círculo.")
    matrix = np.column_stack([pts, np.ones(len(pts))])
    if np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Os pontos estão alinhados: não definem um círculo.")
    center, radius = _algebraic_circle(pts, np.ones(len(pts)))
    if not np.isfinite(radius) or radius <= 1e-6:
        raise ValueError("Os pontos estão alinhados: não definem um círculo.")
    return float(center[0]), float(center[1]), float(radius)
