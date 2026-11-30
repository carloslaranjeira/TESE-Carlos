"""Operadores de geometria do programa (ponto 3): medidas entre elementos.

Convenções (como no HALCON): pontos em (Row, Column) — linha e coluna da
imagem, em píxeis; uma reta é dada por dois pontos. Resultados:
  - distâncias (distance_*): em mm se houver calibração (MmPorPixel), senão
    em píxeis;
  - ângulos (angle_*): em graus;
  - coordenadas e raios: sempre em píxeis (são posições na imagem).

Cada argumento numérico pode ser um número ou uma lista (ex.: Row de um
find_shape_model com várias deteções): com listas, a operação é feita elemento
a elemento e os resultados são listas.

Os contornos medidos pela aba Medições são numerados como na aba
(«Contorno 1», «Contorno 2», ...) e as arestas do polígono ajustado também
(«Aresta 1» liga o vértice 1 ao 2).
"""
from __future__ import annotations

import math
import re

import numpy as np

from ferramentas.comum import Overlay
from ferramentas.medicoes.geometria import geometria as geo
from ferramentas.verificacoes.verificacoes import _is_number

POINT_COLOR = (255, 200, 0)       # construções (pontos, retas, círculos)
MEASURE_COLOR = (0, 230, 255)     # cotas (distâncias, ângulos)
CROSS_COLOR = (255, 0, 0)         # cruz dos pontos (vermelho)
ARC_RADIUS = 30.0

# nome -> (uso, nº de entradas, nº de saídas)
GEOMETRY_USAGE = {
    "distance_pp": ("distance_pp (Row1, Column1, Row2, Column2, Distance)", 4, 1),
    "distance_pl": ("distance_pl (Row, Column, Row1, Column1, Row2, Column2, Distance)", 6, 1),
    "distance_ps": ("distance_ps (Row, Column, Row1, Column1, Row2, Column2, Distance)", 6, 1),
    "angle_ll": ("angle_ll (RowA1, ColumnA1, RowA2, ColumnA2, RowB1, ColumnB1, "
                 "RowB2, ColumnB2, Angle)", 8, 1),
    "angle_lx": ("angle_lx (Row1, Column1, Row2, Column2, Angle)", 4, 1),
    "intersection_lines": ("intersection_lines (RowA1, ColumnA1, RowA2, ColumnA2, "
                           "RowB1, ColumnB1, RowB2, ColumnB2, Row, Column, IsParallel)", 8, 3),
    "projection_pl": ("projection_pl (Row, Column, Row1, Column1, Row2, Column2, "
                      "RowProj, ColProj)", 6, 2),
    "midpoint_pp": ("midpoint_pp (Row1, Column1, Row2, Column2, Row, Column)", 4, 2),
    "circle_3points": ("circle_3points (Row1, Column1, Row2, Column2, Row3, Column3, "
                       "Row, Column, Radius)", 6, 3),
    "circle_diameter": ("circle_diameter (Row, Column, Radius, Diameter)", 3, 1),
    "fit_line_points": ("fit_line_points (Rows, Columns, RowBegin, ColBegin, RowEnd, ColEnd)", 2, 4),
    "fit_circle_points": ("fit_circle_points (Rows, Columns, Row, Column, Radius)", 2, 3),
    "get_contour_center": ("get_contour_center (Contorno, Row, Column)", 1, 2),
    "get_contour_circle": ("get_contour_circle (Contorno, Row, Column, Radius)", 1, 3),
    "count_contour_edges": ("count_contour_edges (Contorno, NumArestas)", 1, 1),
    "get_contour_edge": ("get_contour_edge (Contorno, Aresta, RowBegin, ColBegin, "
                         "RowEnd, ColEnd)", 2, 4),
}
GEOMETRY_COMMANDS = set(GEOMETRY_USAGE)
# Para o interpretador: saídas (nomes) e nº de argumentos (verificado antes).
GEOMETRY_NAME_POSITIONS = {
    name: set(range(inputs, inputs + outputs))
    for name, (_, inputs, outputs) in GEOMETRY_USAGE.items()
}
GEOMETRY_ARGUMENT_COUNTS = {
    name: ((inputs + outputs,), usage)
    for name, (usage, inputs, outputs) in GEOMETRY_USAGE.items()
}


# ---------- elementos escritos à mão no programa ----------
# Operador -> (tipo do elemento que as saídas formam, nº de saídas usadas).
_OUTPUT_ELEMENTS = {
    "get_contour_center": ("point", 2),
    "midpoint_pp": ("point", 2),
    "projection_pl": ("point", 2),
    "intersection_lines": ("point", 2),
    "get_contour_edge": ("line", 4),
    "fit_line_points": ("line", 4),
    "get_contour_circle": ("circle", 3),
    "fit_circle_points": ("circle", 3),
    "circle_3points": ("circle", 3),
}
_ASSIGNED = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*:=")
_CALL_LINE = re.compile(r"^\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$")


def _split_top(text: str) -> list[str]:
    """Argumentos separados pelas vírgulas de fora de [] e ()."""
    parts, depth, current = [], 0, ""
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        parts.append(current.strip())
    return parts


def _element_name(outputs: list[str]) -> str:
    """Nome do elemento: o sufixo comum (Row_P1, Col_P1 -> P1; RowB_L2, ...
    -> L2); senão as variáveis juntas (Row/Column)."""
    suffixes = {o.split("_", 1)[1] if "_" in o else "" for o in outputs}
    if len(suffixes) == 1 and "" not in suffixes:
        return suffixes.pop()
    return "/".join(outputs)


def program_elements(code_lines: list[str]) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Pontos, retas e círculos criados por código escrito à mão: nome ->
    (tipo, variáveis). Vêm das saídas dos operadores de geometria
    (get_contour_edge, intersection_lines, ...) e das atribuições com os nomes
    da aba (Row_X e Col_X; RowB_X, ColB_X, RowE_X, ColE_X; Radius_X)."""
    found: dict[str, tuple[str, tuple[str, ...]]] = {}
    assigned: set[str] = set()
    _NAME = re.compile(r"[A-Za-z_]\w*")
    for code in code_lines:
        code = code.strip()
        if not code or code.startswith("*"):
            continue
        match = _ASSIGNED.match(code)
        if match:
            assigned.add(match.group(1))
            continue
        call = _CALL_LINE.match(code)
        if call is None or call.group(1) not in _OUTPUT_ELEMENTS:
            continue
        kind, count = _OUTPUT_ELEMENTS[call.group(1)]
        inputs = GEOMETRY_USAGE[call.group(1)][1]
        outputs = _split_top(call.group(2))[inputs:inputs + count]
        if len(outputs) == count and all(_NAME.fullmatch(o) for o in outputs):
            found[_element_name(outputs)] = (kind, tuple(outputs))
    names = {n.split("_", 1)[1] for n in assigned if "_" in n}
    for name in sorted(names):
        line = tuple(f"{p}_{name}" for p in ("RowB", "ColB", "RowE", "ColE"))
        point = (f"Row_{name}", f"Col_{name}")
        if all(v in assigned for v in line):
            found.setdefault(name, ("line", line))
        elif all(v in assigned for v in point):
            if f"Radius_{name}" in assigned:
                found.setdefault(name, ("circle", (*point, f"Radius_{name}")))
            else:
                found.setdefault(name, ("point", point))
    return found


# ---------- argumentos ----------
def _column(name: str, label: str, value) -> list[float] | float:
    """Número ou lista de números (uma lista de 1 elemento conta como número)."""
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{name}: {label} está vazio (nada encontrado?).")
        if not all(_is_number(v) for v in value):
            raise ValueError(f"{name}: {label} tem de ser um número ou uma lista de números.")
        values = [float(v) for v in value]
        return values[0] if len(values) == 1 else values
    if not _is_number(value):
        raise ValueError(f"{name}: {label} tem de ser um número (recebido: {value!r}).")
    return float(value)


def _broadcast(name: str, labels: list[str], values: list) -> list[list[float]]:
    """Linhas de argumentos: [[a, b, ...], ...] (uma por elemento das listas)."""
    columns = [_column(name, label, value) for label, value in zip(labels, values)]
    sizes = {len(c) for c in columns if isinstance(c, list)}
    if len(sizes) > 1:
        raise ValueError(
            f"{name}: as listas têm tamanhos diferentes ({', '.join(map(str, sorted(sizes)))})."
        )
    count = sizes.pop() if sizes else 1
    return [
        [c[i] if isinstance(c, list) else c for c in columns]
        for i in range(count)
    ]


def _result(values: list):
    """Um só valor quando a lista tem um elemento; senão a lista."""
    return values[0] if len(values) == 1 else values


def _input_labels(name: str) -> list[str]:
    """Nomes dos argumentos de entrada de um operador de geometria (a partir da
    assinatura).
    """
    usage, inputs, _ = GEOMETRY_USAGE[name]
    inside = usage[usage.index("(") + 1: usage.rindex(")")]
    return [part.strip() for part in inside.split(",")][:inputs]


# ---------- desenho (Overlay usa (x, y) = (Column, Row)) ----------
def _xy(point) -> tuple[float, float]:
    """Converte um ponto em (x, y) float."""
    return float(point[1]), float(point[0])


def _line_overlay(p1, p2, color=POINT_COLOR, label="", width=2) -> Overlay:
    """Desenho de um segmento entre dois pontos."""
    return Overlay("line", [_xy(p1), _xy(p2)], color=color, label=label, width=width)


def _extended(l1, l2, extra_points) -> tuple[tuple[float, float], tuple[float, float]]:
    """Segmento da reta l1-l2 alargado para incluir os pontos dados."""
    ux, uy = geo._direction(l1, l2)  # noqa: SLF001
    ts = [0.0, (l2[0] - l1[0]) * ux + (l2[1] - l1[1]) * uy]
    ts += [(p[0] - l1[0]) * ux + (p[1] - l1[1]) * uy for p in extra_points]
    lo, hi = min(ts) - 10, max(ts) + 10
    return (l1[0] + lo * ux, l1[1] + lo * uy), (l1[0] + hi * ux, l1[1] + hi * uy)


def _arc_overlay(center, a1, a2, b1, b2, label: str) -> Overlay:
    """Arco do ângulo entre as direções a1→a2 e b1→b2, à volta de center."""
    start = math.atan2(a2[0] - a1[0], a2[1] - a1[1])
    end = math.atan2(b2[0] - b1[0], b2[1] - b1[1])
    sweep = (end - start + math.pi) % (2 * math.pi) - math.pi   # menor arco
    points = [
        (center[1] + ARC_RADIUS * math.cos(start + sweep * k / 24),
         center[0] + ARC_RADIUS * math.sin(start + sweep * k / 24))
        for k in range(25)
    ]
    return Overlay("polyline", points, color=MEASURE_COLOR, label=label, width=2)


def _length_text(window, pixels: float) -> tuple[float, str]:
    """Comprimento convertido para mm (se calibrado) e o texto com a unidade."""
    scale = getattr(window, "mm_per_px", None)
    if scale:
        value = pixels * scale
        return value, f"{value:.3f} mm"
    return pixels, f"{pixels:.2f} px"


# ---------- contornos da aba Medições (e dos blobs) ----------
def measured_contour_list(window) -> tuple[list, set[int], dict[int, dict]]:
    """Contornos medidos, pela numeração da Geometria: primeiro os da aba
    Medições (1..N, como na imagem; pontos x, y), depois os dos blobs (o
    ajuste do fit_least_squares, ContourFit). Devolve (contornos, números
    medidos, número -> dados do blob)."""
    panel = window.measurement_panel
    contours = list(getattr(panel, "measured_contours", None) or [])
    measured = getattr(panel, "measured_numbers", None)
    numbers = set(measured) if measured is not None else set(range(1, len(contours) + 1))
    blobs: dict[int, dict] = {}
    for item in window.__dict__.get("script_blob_contours") or []:
        contours.append(item["contour"])
        blobs[len(contours)] = item
        numbers.add(len(contours))
    return contours, numbers, blobs


def _contour(window, name: str, number):
    """Contorno nº `number` da variável de contornos `name`: pontos (x, y)
    ou, num blob, o seu ajuste (ContourFit)."""
    contours, measured, _blobs = measured_contour_list(window)
    if not _is_number(number) or float(number) != int(number):
        raise ValueError(f"{name}: o número do contorno tem de ser inteiro (1, 2, ...).")
    number = int(number)
    if not contours:
        raise ValueError(
            f"{name}: não há contornos medidos. Na aba Medições ativa a deteção "
            "de contornos e também o Ajuste ou a Medição (ou, nos Blobs, o "
            "fit_least_squares), e carrega em Run."
        )
    if not 1 <= number <= len(contours):
        raise ValueError(
            f"{name}: o contorno {number} não existe (há {len(contours)}: 1 a {len(contours)})."
        )
    if number not in measured:
        listed = ", ".join(map(str, sorted(measured))) or "nenhum"
        raise ValueError(
            f"{name}: o contorno {number} não foi medido na aba Medições "
            f"(fica fora dos limites da medição). Contornos medidos: {listed}."
        )
    contour = contours[number - 1]
    return contour if is_fit(contour) else contour_points(contour)


def is_fit(contour) -> bool:
    """O contorno já é um ajuste (ContourFit, dos blobs)."""
    return hasattr(contour, "primitives") and hasattr(contour, "outline")


def contour_points(contour) -> np.ndarray:
    """Pontos (x, y) do contorno; num ajuste, o contorno das retas e arcos."""
    if is_fit(contour):
        contour = contour.outline
    return np.asarray(contour, dtype=np.float64).reshape(-1, 2)


def contour_fit(contour_xy):
    """Retas e arcos ajustados por mínimos quadrados, como na aba Medições.
    Um contorno que já é um ajuste (blobs) fica como está."""
    from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares  # noqa: PLC0415

    if is_fit(contour_xy):
        fit = contour_xy
    else:
        fit = least_squares.fit_contour(np.asarray(contour_xy, dtype=np.float64).reshape(-1, 2))
    if fit is None or len(fit.outline) < 3:
        raise ValueError("Não foi possível ajustar retas e arcos ao contorno.")
    return fit


def contour_polygon(contour_xy: np.ndarray) -> np.ndarray:
    """Contorno (x, y) formado pelas retas e arcos ajustados (os arcos
    amostrados de píxel em píxel)."""
    return contour_fit(contour_xy).outline


def _contour_operation(window, name: str, values: list) -> tuple[list, list[Overlay]]:
    """Operações sobre contornos (área, centro, círculo ajustado, ...)."""
    contour = _contour(window, name, values[0])
    if name == "get_contour_center":
        polygon = contour_polygon(contour).astype(np.float32).reshape(-1, 1, 2)
        moments = __import__("cv2").moments(polygon)
        if abs(moments["m00"]) < 1e-9:
            x, y = contour_points(contour).mean(axis=0)
        else:
            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        return [float(y), float(x)], [Overlay("cross", [(float(x), float(y))],
                                              color=CROSS_COLOR, radius=6)]
    if name == "get_contour_circle":
        # Só num contorno redondo: noutro não há um círculo a devolver (os
        # raios dos arcos, ex. as pontas de um rasgo, vêm da medição).
        not_circle = ValueError(
            f"{name}: o contorno {int(values[0])} não é um círculo. Os raios dos arcos "
            "(ex.: as pontas de um rasgo) vêm da medição (Arc1, Arc2, ...)."
        )
        if is_fit(contour):
            if not (contour.full_circle and contour.arcs):
                raise not_circle
            # O ajuste já é uma circunferência: o seu centro e raio.
            arc = contour.arcs[0]
            cx, cy, radius = float(arc.center[0]), float(arc.center[1]), float(arc.radius)
        else:
            # Sem medição (pontos do contorno): círculo se os pontos estiverem
            # nele (o mesmo critério da janela «Contornos medidos»).
            points = contour_points(contour)
            cy, cx, radius = geo.fit_circle_points(points[:, ::-1])
            residual = float(np.abs(np.hypot(points[:, 1] - cy, points[:, 0] - cx) - radius).mean())
            if residual >= max(1.0, 0.03 * radius):
                raise not_circle
        return [cy, cx, radius], [
            Overlay("circle", [(cx, cy)], color=POINT_COLOR, radius=radius, width=2)
        ]
    # Arestas = os troços retos do ajuste, pela ordem do contorno (os arcos
    # não contam: um furo redondo tem 0 arestas).
    edges = contour_fit(contour).lines
    if name == "count_contour_edges":
        return [len(edges)], []
    edge = values[1]
    if not edges:
        raise ValueError(f"{name}: o contorno não tem troços retos (só arcos).")
    if not _is_number(edge) or float(edge) != int(edge) or not 1 <= int(edge) <= len(edges):
        raise ValueError(
            f"{name}: a aresta tem de ser um número de 1 a {len(edges)} "
            f"(o contorno tem {len(edges)} arestas)."
        )
    first, second = edges[int(edge) - 1].start, edges[int(edge) - 1].end
    p1, p2 = (float(first[1]), float(first[0])), (float(second[1]), float(second[0]))
    return [p1[0], p1[1], p2[0], p2[1]], [_line_overlay(p1, p2)]


# ---------- operação ----------
def geometry_operation(window, name: str, values: list) -> dict:
    """Executa um operador de geometria escrito no programa (com tuplos de
    entradas).
    """
    usage, inputs, outputs = GEOMETRY_USAGE[name]
    if len(values) != inputs + outputs:
        raise ValueError(f"Uso: {usage}.")
    names = [str(v) for v in values[inputs:]]
    overlays = window.__dict__.setdefault("script_geometry_overlays", [])
    element = _OUTPUT_ELEMENTS.get(name)
    label = _element_name(names[:element[1]]) if element else ""
    if names and names[0].startswith("RowM_"):
        label = ""      # ponto auxiliar da largura entre retas (dist_ll)
    if name in ("get_contour_center", "get_contour_circle", "count_contour_edges",
                "get_contour_edge"):
        results, drawn = _contour_operation(window, name, values)
        if drawn and label:
            drawn[0].label = label      # o nome do elemento (L2, P1, ...)
        overlays.extend(drawn)
        return dict(zip(names, results))
    if name in ("fit_line_points", "fit_circle_points"):
        rows = _column(name, "Rows", values[0])
        cols = _column(name, "Columns", values[1])
        rows = rows if isinstance(rows, list) else [rows]
        cols = cols if isinstance(cols, list) else [cols]
        if len(rows) != len(cols):
            raise ValueError(f"{name}: Rows e Columns têm tamanhos diferentes.")
        points = list(zip(rows, cols))
        if name == "fit_line_points":
            p1, p2 = geo.fit_line_points(points)
            overlays.append(_line_overlay(p1, p2, label=label))
            overlays.extend(Overlay("cross", [_xy(p)], color=CROSS_COLOR, radius=4) for p in points)
            return dict(zip(names, [p1[0], p1[1], p2[0], p2[1]]))
        row, col, radius = geo.fit_circle_points(points)
        overlays.append(Overlay("circle", [(col, row)], color=POINT_COLOR, radius=radius,
                                label=label))
        overlays.extend(Overlay("cross", [_xy(p)], color=CROSS_COLOR, radius=4) for p in points)
        return dict(zip(names, [row, col, radius]))

    columns: list[list] = [[] for _ in range(outputs)]
    for args in _broadcast(name, _input_labels(name), values[:inputs]):
        results, drawn = _single(window, name, args)
        if label:
            # Ponto/círculo criado (interseção, projeção, ...): com o nome.
            marks = [o for o in drawn if o.kind in ("cross", "circle") and not o.label]
            if marks:
                marks[-1 if name != "circle_3points" else 0].label = label
        overlays.extend(drawn)
        for column, value in zip(columns, results):
            column.append(value)
    return {out: _result(column) for out, column in zip(names, columns)}


def _single(window, name: str, a: list[float]) -> tuple[list, list[Overlay]]:
    """Calcula um operador de geometria para um só conjunto de entradas."""
    if name == "distance_pp":
        p1, p2 = (a[0], a[1]), (a[2], a[3])
        value, text = _length_text(window, geo.distance(p1, p2))
        return [value], [_line_overlay(p1, p2, MEASURE_COLOR, text)]
    if name in ("distance_pl", "distance_ps"):
        p, l1, l2 = (a[0], a[1]), (a[2], a[3]), (a[4], a[5])
        foot = (geo.projection_point_line(p, l1, l2) if name == "distance_pl"
                else geo.closest_point_segment(p, l1, l2))
        value, text = _length_text(window, geo.distance(p, foot))
        drawn = [
            _line_overlay(*(_extended(l1, l2, [foot]) if name == "distance_pl" else (l1, l2)), width=1),
            _line_overlay(p, foot, MEASURE_COLOR, text),
        ]
        return [value], drawn
    if name == "angle_ll":
        a1, a2, b1, b2 = (a[0], a[1]), (a[2], a[3]), (a[4], a[5]), (a[6], a[7])
        angle = geo.angle_lines(a1, a2, b1, b2)
        text = f"{angle:.2f}°"
        drawn = [_line_overlay(a1, a2, width=1), _line_overlay(b1, b2, width=1)]
        center = geo.intersection_lines(a1, a2, b1, b2)
        if center is not None:
            drawn.append(_arc_overlay(center, a1, a2, b1, b2, text))
        else:
            drawn.append(Overlay("text", [_xy(geo.midpoint(a1, b1))], color=MEASURE_COLOR, label=text))
        return [angle], drawn
    if name == "angle_lx":
        p1, p2 = (a[0], a[1]), (a[2], a[3])
        angle = geo.angle_line_horizontal(p1, p2)
        return [angle], [_line_overlay(p1, p2, MEASURE_COLOR, f"{angle:.2f}°")]
    if name == "intersection_lines":
        a1, a2, b1, b2 = (a[0], a[1]), (a[2], a[3]), (a[4], a[5]), (a[6], a[7])
        point = geo.intersection_lines(a1, a2, b1, b2)
        if point is None:
            return [None, None, 1], []
        drawn = [
            _line_overlay(*_extended(a1, a2, [point]), width=1),
            _line_overlay(*_extended(b1, b2, [point]), width=1),
            Overlay("cross", [_xy(point)], color=CROSS_COLOR, radius=8),
        ]
        return [point[0], point[1], 0], drawn
    if name == "projection_pl":
        p, l1, l2 = (a[0], a[1]), (a[2], a[3]), (a[4], a[5])
        foot = geo.projection_point_line(p, l1, l2)
        return [foot[0], foot[1]], [
            _line_overlay(*_extended(l1, l2, [foot]), width=1),
            Overlay("cross", [_xy(foot)], color=CROSS_COLOR, radius=6),
        ]
    if name == "midpoint_pp":
        point = geo.midpoint((a[0], a[1]), (a[2], a[3]))
        return [point[0], point[1]], [Overlay("cross", [_xy(point)], color=CROSS_COLOR, radius=6)]
    if name == "circle_3points":
        points = [(a[0], a[1]), (a[2], a[3]), (a[4], a[5])]
        row, col, radius = geo.circle_three_points(*points)
        drawn = [Overlay("circle", [(col, row)], color=POINT_COLOR, radius=radius)]
        drawn.extend(Overlay("cross", [_xy(p)], color=CROSS_COLOR, radius=4) for p in points)
        return [row, col, radius], drawn
    if name == "circle_diameter":
        center, radius = (a[0], a[1]), a[2]
        if radius <= 0:
            raise ValueError("circle_diameter: o raio tem de ser positivo.")
        value, text = _length_text(window, 2 * radius)
        left, right = (center[0], center[1] - radius), (center[0], center[1] + radius)
        return [value], [
            Overlay("circle", [_xy(center)], color=POINT_COLOR, radius=radius),
            _line_overlay(left, right, MEASURE_COLOR, "Ø " + text),
        ]
    raise ValueError(f"Operação desconhecida: {name}.")
