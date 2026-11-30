"""Operadores de medição 1D (caliper) do programa, ao estilo do HALCON.

    get_image_size (Image, Width, Height)
    get_roi_rectangle2 (ROI_A, Row, Column, Phi, Length1, Length2)
    get_roi_circle (ROI_A, Row, Column, Radius)
    gen_measure_rectangle2 (Row, Column, Phi, Length1, Length2, Width, Height,
                            Interpolation, MeasureHandle)
    gen_measure_arc (CenterRow, CenterCol, Radius, AngleStart, AngleExtent,
                     AnnulusRadius, Width, Height, Interpolation, MeasureHandle)
    translate_measure (MeasureHandle, Row, Column)
    count_measure_objects (Image, MeasureHandle, Sigma, Threshold, Transition,
                           NumObjects)
    measure_pos (Image, MeasureHandle, Sigma, Threshold, Transition, Select,
                 RowEdge, ColumnEdge, Amplitude, Distance)
    measure_pairs (Image, MeasureHandle, Sigma, Threshold, Transition, Select,
                   RowEdgeFirst, ColumnEdgeFirst, AmplitudeFirst,
                   RowEdgeSecond, ColumnEdgeSecond, AmplitudeSecond,
                   IntraDistance, InterDistance)
    measure_projection (Image, MeasureHandle, GrayValues)
    set_fuzzy_measure (MeasureHandle, SetType, Function)
    reset_fuzzy_measure (MeasureHandle, SetType)
    fuzzy_measure_pos (Image, MeasureHandle, Sigma, AmpThresh, FuzzyThresh,
                       Transition, RowEdge, ColumnEdge, Amplitude, FuzzyScore,
                       Distance)
    fuzzy_measure_pairs (Image, MeasureHandle, Sigma, AmpThresh, FuzzyThresh,
                         Transition, RowEdgeFirst, ColumnEdgeFirst,
                         AmplitudeFirst, RowEdgeSecond, ColumnEdgeSecond,
                         AmplitudeSecond, RowEdgeCenter, ColumnEdgeCenter,
                         FuzzyScore, IntraDistance, InterDistance)
    close_measure (MeasureHandle)

Diferenças em relação ao HALCON: os ângulos (Phi, AngleStart, AngleExtent)
estão em GRAUS, como no resto do programa (gen_roi, CentroidPhi, Angle do
shape matching). Posições e distâncias em píxeis (multiplica por MmPorPixel
para mm); nos desenhos as distâncias aparecem em mm se houver calibração.
Os resultados das medições são sempre listas (tuplos do HALCON), mesmo com
uma só aresta/par: IntraDistance[0] é a primeira largura; [] = nada encontrado.
get_roi_rectangle2 / get_roi_circle leem a ROI como está no Run (a ROI
adaptativa já deslocada/rodada), em coordenadas de centro de píxel; o Phi
segue a rotação de forma contínua.
"""
from __future__ import annotations

import numpy as np

from ferramentas.comum import Overlay
from ferramentas.medicoes.caliper import caliper as cal

PROBE_COLOR = (0, 200, 120)       # contorno da sonda
EDGE_COLOR = (255, 60, 60)        # arestas encontradas
PAIR_COLOR = (0, 230, 255)        # largura dos pares (como as cotas)

_EDGE_OUT = "RowEdge, ColumnEdge, Amplitude"
_PAIR_OUT = ("RowEdgeFirst, ColumnEdgeFirst, AmplitudeFirst, RowEdgeSecond, "
             "ColumnEdgeSecond, AmplitudeSecond")

# nome -> (uso, nº de entradas, nº de saídas, posições com nome de imagem)
CALIPER_USAGE = {
    "get_image_size": ("get_image_size (Image, Width, Height)", 1, 2, {0}),
    "get_roi_rectangle2": (
        "get_roi_rectangle2 (ROI_A, Row, Column, Phi, Length1, Length2)", 1, 5, set()),
    "get_roi_circle": ("get_roi_circle (ROI_A, Row, Column, Radius)", 1, 3, set()),
    "gen_measure_rectangle2": (
        "gen_measure_rectangle2 (Row, Column, Phi, Length1, Length2, Width, "
        "Height, Interpolation, MeasureHandle)", 8, 1, set()),
    "gen_measure_arc": (
        "gen_measure_arc (CenterRow, CenterCol, Radius, AngleStart, AngleExtent, "
        "AnnulusRadius, Width, Height, Interpolation, MeasureHandle)", 9, 1, set()),
    "translate_measure": ("translate_measure (MeasureHandle, Row, Column)", 3, 0, set()),
    "count_measure_objects": (
        "count_measure_objects (Image, MeasureHandle, Sigma, Threshold, Transition, "
        "NumObjects)", 5, 1, {0}),
    "measure_pos": (
        f"measure_pos (Image, MeasureHandle, Sigma, Threshold, Transition, Select, "
        f"{_EDGE_OUT}, Distance)", 6, 4, {0}),
    "measure_pairs": (
        f"measure_pairs (Image, MeasureHandle, Sigma, Threshold, Transition, Select, "
        f"{_PAIR_OUT}, IntraDistance, InterDistance)", 6, 8, {0}),
    "measure_projection": ("measure_projection (Image, MeasureHandle, GrayValues)", 2, 1, {0}),
    "set_fuzzy_measure": ("set_fuzzy_measure (MeasureHandle, SetType, Function)", 3, 0, set()),
    "reset_fuzzy_measure": ("reset_fuzzy_measure (MeasureHandle, SetType)", 2, 0, set()),
    "fuzzy_measure_pos": (
        f"fuzzy_measure_pos (Image, MeasureHandle, Sigma, AmpThresh, FuzzyThresh, "
        f"Transition, {_EDGE_OUT}, FuzzyScore, Distance)", 6, 5, {0}),
    "fuzzy_measure_pairs": (
        f"fuzzy_measure_pairs (Image, MeasureHandle, Sigma, AmpThresh, FuzzyThresh, "
        f"Transition, {_PAIR_OUT}, RowEdgeCenter, ColumnEdgeCenter, FuzzyScore, "
        f"IntraDistance, InterDistance)", 6, 11, {0}),
    "close_measure": ("close_measure (MeasureHandle)", 1, 0, set()),
}
CALIPER_COMMANDS = set(CALIPER_USAGE)
CALIPER_NAME_POSITIONS = {
    name: images | set(range(inputs, inputs + outputs))
    for name, (_, inputs, outputs, images) in CALIPER_USAGE.items()
}
# O interpretador não conta a ROI (ROI_A) nas posições dos argumentos.
for _name in ("get_roi_rectangle2", "get_roi_circle"):
    CALIPER_NAME_POSITIONS[_name] = set(range(CALIPER_USAGE[_name][2]))
CALIPER_ARGUMENT_COUNTS = {
    name: ((inputs + outputs,), usage)
    for name, (usage, inputs, outputs, _) in CALIPER_USAGE.items()
}


# ---------- argumentos ----------
def _number(name: str, label: str, value) -> float:
    """Lê um argumento numérico do operador (erro claro se não for número)."""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name}: {label} tem de ser um número (recebido: {value!r}).")
    return float(value)


def _text(name: str, label: str, value, options) -> str:
    """Lê um argumento de texto do operador e valida-o com as opções aceites."""
    if not isinstance(value, str) or value not in options:
        listed = ", ".join(f"'{o}'" for o in options)
        raise ValueError(f"{name}: {label} tem de ser {listed} (recebido: {value!r}).")
    return value


def _handle(name: str, value) -> cal.MeasureHandle:
    """Lê o argumento MeasureHandle (criado por gen_measure_rectangle2)."""
    if not isinstance(value, cal.MeasureHandle):
        raise ValueError(
            f"{name}: o MeasureHandle tem de ser criado antes com "
            "gen_measure_rectangle2 ou gen_measure_arc."
        )
    return value


def _out(values: list[float]) -> list[float]:
    """Resultado como lista (tuplo do HALCON), mesmo com um só valor."""
    # Sempre lista (tuplo do HALCON), mesmo com um só resultado: assim
    # IntraDistance_C1[0] funciona sempre, escrito à mão ou gerado pelas abas.
    return [round(float(v), 4) for v in values]


# ---------- desenho ----------
def _length_label(window, pixels: float) -> str:
    """Texto de um comprimento em píxeis (ou mm, se houver calibração)."""
    scale = getattr(window, "mm_per_px", None)
    return f"{pixels * scale:.3f} mm" if scale else f"{pixels:.2f} px"


def _probe_overlays(handle: cal.MeasureHandle) -> list[Overlay]:
    """Desenho da sonda: retângulo de medição e seta do sentido."""
    start, end = handle.direction()
    drawn = [Overlay("polygon", handle.outline(), color=PROBE_COLOR, width=1)]
    # Seta do sentido da medição (as transições dependem dele).
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / length, dy / length
    size = min(8.0, max(4.0, length))
    left = (end[0] - size * ux - size * 0.5 * uy, end[1] - size * uy + size * 0.5 * ux)
    right = (end[0] - size * ux + size * 0.5 * uy, end[1] - size * uy - size * 0.5 * ux)
    drawn.append(Overlay("polyline", [left, end, right], color=PROBE_COLOR, width=1))
    return drawn


def _edge_overlay(handle: cal.MeasureHandle, edge: cal.Edge, color=EDGE_COLOR,
                  label: str | None = None) -> Overlay:
    """Desenho de uma aresta (traço perpendicular ao perfil)."""
    nx, ny = handle.normal_at(edge.position)
    half = max(4.0, handle.half_width)
    return Overlay("line", [(edge.x - half * nx, edge.y - half * ny),
                            (edge.x + half * nx, edge.y + half * ny)], color=color,
                   label=label, width=2)


def _pair_overlays(window, handle, pair: cal.EdgePair, number: int) -> list[Overlay]:
    """Na imagem só o número do par (1, 2, ...); a largura fica na lista
    «Contornos medidos» (muitos pares não enchem a imagem de valores)."""
    return [
        _edge_overlay(handle, pair.first),
        _edge_overlay(handle, pair.second),
        Overlay("line", [(pair.first.x, pair.first.y), (pair.second.x, pair.second.y)],
                color=PAIR_COLOR, label=str(number), width=1),
    ]


def _caliper_title(name: str, names: list[str]) -> str:
    """«Caliper C1» se as saídas acabam todas em _C1 (as da aba), senão o
    operador e a primeira saída."""
    suffixes = {n.rsplit("_", 1)[1] for n in names if "_" in n}
    if len(suffixes) == 1 and all("_" in n for n in names):
        return f"Caliper {suffixes.pop()}"
    return f"{name} ({names[0]}, ...)" if names else name


def _record(window, name: str, names: list[str], lines: list[str]):
    """Resultados do caliper para a lista «Contornos medidos»:
    (título, linhas, operador). O mesmo caliper pode ter várias linhas (a
    contagem de objetos e as medições)."""
    results = window.__dict__.setdefault("script_caliper_results", [])
    title = _caliper_title(name, names)
    # O mesmo operador do mesmo caliper outra vez (ex.: num ciclo): fica o último.
    results[:] = [r for r in results if (r[0], r[2]) != (title, name)]
    results.append((title, lines, name))


# ---------- operação ----------
def caliper_operation(window, name: str, values: list, image_of) -> dict:
    """Executa um operador do caliper; `image_of(nome)` dá a imagem (array)."""
    usage, inputs, outputs, _ = CALIPER_USAGE[name]
    if len(values) != inputs + outputs:
        raise ValueError(f"Uso: {usage}.")
    names = [str(v) for v in values[inputs:]]
    overlays = window.__dict__.setdefault("script_geometry_overlays", [])
    try:
        return _run(window, name, values, names, overlays, image_of)
    except cal.MeasureError as exc:
        raise ValueError(f"{name}: {exc}") from None


def _run(window, name, values, names, overlays, image_of) -> dict:
    """Executa um operador do caliper escrito no programa e devolve as
    variáveis de saída.
    """
    if name == "get_image_size":
        image = image_of(str(values[0]))
        return dict(zip(names, [int(image.shape[1]), int(image.shape[0])]))

    if name in ("get_roi_rectangle2", "get_roi_circle"):
        roi = str(values[0])
        if not roi.startswith("ROI_"):
            raise ValueError(f"{name}: o primeiro argumento tem de ser a ROI (ex.: ROI_A).")
        key = roi.removeprefix("ROI_")
        canvas = window.canvas
        if key not in canvas.roi_names():
            raise ValueError(f"{name}: a ROI {key} não existe.")
        if name == "get_roi_rectangle2":
            params = canvas.roi_measure_rectangle(key)
            kind = "um retângulo (ou retângulo rodado)"
        else:
            params = canvas.roi_measure_circle(key)
            kind = "um círculo"
        if params is None:
            drawn = any(
                getter(key) is not None for getter in (
                    canvas.roi_rectangle_parameters, canvas.roi_circle_parameters,
                    canvas.roi_polygon_parameters, canvas.roi_difference_parameters,
                )
            )
            if not drawn:
                raise ValueError(
                    f"{name}: a ROI {key} não está desenhada (desenha-a na aba ROI "
                    "ou cria-a com gen_roi antes desta linha)."
                )
            raise ValueError(f"{name}: a ROI {key} não é {kind}.")
        return {n: round(float(v), 4) for n, v in zip(names, params)}

    if name == "gen_measure_rectangle2":
        labels = ("Row", "Column", "Phi", "Length1", "Length2", "Width", "Height")
        row, col, phi, l1, l2, w, h = (_number(name, lb, v) for lb, v in zip(labels, values))
        interpolation = _text(name, "Interpolation", values[7], tuple(cal.INTERPOLATIONS))
        return {names[0]: cal.gen_measure_rectangle2(row, col, phi, l1, l2, int(w), int(h),
                                                     interpolation)}
    if name == "gen_measure_arc":
        labels = ("CenterRow", "CenterCol", "Radius", "AngleStart", "AngleExtent",
                  "AnnulusRadius", "Width", "Height")
        row, col, radius, start, extent, annulus, w, h = (
            _number(name, lb, v) for lb, v in zip(labels, values))
        interpolation = _text(name, "Interpolation", values[8], tuple(cal.INTERPOLATIONS))
        return {names[0]: cal.gen_measure_arc(row, col, radius, start, extent, annulus,
                                              int(w), int(h), interpolation)}
    if name == "translate_measure":
        handle = _handle(name, values[0])
        moved = handle.translate(_number(name, "Row", values[1]),
                                 _number(name, "Column", values[2]))
        handle.__dict__.update(moved.__dict__)   # altera o handle, como no HALCON
        return {}
    if name == "close_measure":
        _handle(name, values[0])
        return {}
    if name == "set_fuzzy_measure":
        handle = _handle(name, values[0])
        set_type = _text(name, "SetType", values[1], cal.FUZZY_SETS)
        function = values[2]
        if isinstance(function, np.ndarray):
            function = function.ravel().tolist()
        if not isinstance(function, (list, tuple)):
            raise ValueError(
                f"{name}: Function tem de ser uma lista [x1, y1, x2, y2, ...] "
                "(ex.: [90, 0, 100, 1, 110, 0] para uma largura de 100 px).")
        cal.set_fuzzy_measure(handle, set_type, list(function))
        return {}
    if name == "reset_fuzzy_measure":
        handle = _handle(name, values[0])
        cal.reset_fuzzy_measure(handle, _text(name, "SetType", values[1],
                                              ("all",) + cal.FUZZY_SETS))
        return {}

    image = image_of(str(values[0]))
    handle = _handle(name, values[1])
    if name == "measure_projection":
        return {names[0]: [round(float(v), 3) for v in cal.measure_projection(image, handle)]}

    sigma = _number(name, "Sigma", values[2])
    threshold = _number(name, "Threshold" if not name.startswith("fuzzy") else "AmpThresh",
                        values[3])
    if name == "count_measure_objects":
        transition = _text(name, "Transition", values[4], cal.PAIR_TRANSITIONS)
        objects = cal.count_objects(image, handle, sigma, threshold, transition)
        # Só a sonda (o measure_pairs a seguir desenha os pares numerados).
        overlays.extend(_probe_overlays(handle))
        _record(window, name, names, [f"Objetos detetados: {len(objects)}"])
        return {names[0]: len(objects)}
    overlays.extend(_probe_overlays(handle))

    if name == "measure_pos":
        transition = _text(name, "Transition", values[4], cal.TRANSITIONS)
        select = _text(name, "Select", values[5], cal.SELECTIONS)
        edges, distances = cal.measure_pos(image, handle, sigma, threshold, transition, select)
        overlays.extend(_edge_overlay(handle, e, label=str(k))
                        for k, e in enumerate(edges, 1))
        _record(window, name, names, _edge_lines(window, edges, None, distances))
        results = [[e.row for e in edges], [e.column for e in edges],
                   [e.amplitude for e in edges], distances]
        return {n: _out(v) for n, v in zip(names, results)}

    if name == "measure_pairs":
        transition = _text(name, "Transition", values[4], cal.PAIR_TRANSITIONS)
        select = _text(name, "Select", values[5], cal.SELECTIONS)
        pairs, intra, inter = cal.measure_pairs(image, handle, sigma, threshold,
                                                transition, select)
        for k, pair in enumerate(pairs, 1):
            overlays.extend(_pair_overlays(window, handle, pair, k))
        _record(window, name, names, _pair_lines(window, pairs, inter, False))
        return {n: _out(v) for n, v in zip(names, _pair_columns(pairs) + [intra, inter])}

    fuzzy_thresh = _number(name, "FuzzyThresh", values[4])
    transition = _text(name, "Transition", values[5], cal.TRANSITIONS)
    if not handle.fuzzy:
        raise ValueError(
            f"{name}: define antes uma função com set_fuzzy_measure (ex.: "
            "set_fuzzy_measure (MeasureHandle, 'size', [90, 0, 100, 1, 110, 0])).")
    if name == "fuzzy_measure_pos":
        edges, scores, distances = cal.fuzzy_measure_pos(
            image, handle, sigma, threshold, fuzzy_thresh, transition)
        overlays.extend(_edge_overlay(handle, e, label=str(k))
                        for k, e in enumerate(edges, 1))
        _record(window, name, names, _edge_lines(window, edges, scores, distances))
        results = [[e.row for e in edges], [e.column for e in edges],
                   [e.amplitude for e in edges], scores, distances]
        return {n: _out(v) for n, v in zip(names, results)}

    pairs, intra, inter = cal.fuzzy_measure_pairs(
        image, handle, sigma, threshold, fuzzy_thresh, transition)
    for k, pair in enumerate(pairs, 1):
        overlays.extend(_pair_overlays(window, handle, pair, k))
    _record(window, name, names, _pair_lines(window, pairs, inter, True))
    centers = [pair.center for pair in pairs]
    results = _pair_columns(pairs) + [
        [c[1] for c in centers], [c[0] for c in centers],
        [p.score for p in pairs], intra, inter,
    ]
    return {n: _out(v) for n, v in zip(names, results)}


def _edge_lines(window, edges, scores, distances) -> list[str]:
    """Linhas de texto com as arestas encontradas (para a janela de
    resultados).
    """
    if not edges:
        return ["sem arestas"]
    lines = []
    for k, edge in enumerate(edges, 1):
        text = (f"Aresta {k}: ({edge.row:.2f}, {edge.column:.2f}), "
                f"amplitude {edge.amplitude:.1f}")
        if scores is not None:
            text += f", score {scores[k - 1]:.2f}"
        if k > 1:
            text += f", distância à anterior {_length_label(window, distances[k - 2])}"
        lines.append(text)
    return lines


def _pair_lines(window, pairs, inter, fuzzy: bool) -> list[str]:
    """Linhas de texto com os pares encontrados (para a janela de resultados)."""
    if not pairs:
        return ["sem pares"]
    lines = []
    for k, pair in enumerate(pairs, 1):
        row, col = pair.center
        text = f"Par {k}: largura {_length_label(window, pair.width)}, centro ({row:.2f}, {col:.2f})"
        if fuzzy:
            text += f", score {pair.score:.2f}"
        if k > 1:
            text += f", distância ao anterior {_length_label(window, inter[k - 2])}"
        lines.append(text)
    return lines


def _pair_columns(pairs: list[cal.EdgePair]) -> list[list[float]]:
    """Colunas (linha/coluna/largura) dos pares para as variáveis de saída."""
    return [
        [p.first.row for p in pairs], [p.first.column for p in pairs],
        [p.first.amplitude for p in pairs],
        [p.second.row for p in pairs], [p.second.column for p in pairs],
        [p.second.amplitude for p in pairs],
    ]
