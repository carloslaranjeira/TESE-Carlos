"""Connected-component shape and area measurements.

A área e o perímetro de cada blob vêm da deteção de contornos Canny-Steger
(sub-píxel) seguida do ajuste por mínimos quadrados — o mesmo método da aba
Medição. Os blobs servem para encontrar e numerar as regiões; um blob cujo
contorno o Canny-Steger não encontra (ex.: muito pequeno) fica sem área nem
perímetro (None). A contagem de píxeis (``pixel_area``) só serve para
escolher os blobs (área mínima/máxima da segmentação).
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ferramentas.comum import Point, Roi
from ferramentas.medicoes.segmentacao import segment
from ferramentas.medicoes.deteccao_de_contornos import canny_steger as cheng_edges
from ferramentas.medicoes.deteccao_de_contornos import robert_zernike as zernike_edges
from ferramentas.medicoes.ajuste_e_medicao import ligacao_contornos as contour_linking
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares

LEAST_SQUARES = "minimos_quadrados"
NO_CONTOUR = "sem_contorno"


@dataclass
class BlobInfo:
    """Dados de um blob: área, centroide, perímetro, eixos, ângulo,
    circularidade, contorno e máscara.
    """
    index: int
    centroid: Point
    area: float | None          # mínimos quadrados; None = sem contorno
    perimeter: float | None
    major: float          # comprimento do eixo maior (px)
    minor: float          # comprimento do eixo menor (px)
    angle: float          # orientação do eixo maior (0-180°)
    circularity: float | None
    contour: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 2)))
    mask: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 0), np.uint8))
    origin: tuple[int, int] = (0, 0)   # canto sup. esq. da máscara na imagem
    holes: int = 0                     # número de furos do blob
    method: str = NO_CONTOUR           # de onde vêm a área e o perímetro
    pixel_area: float = 0.0            # píxeis da região (só para escolher)
    outline: np.ndarray | None = field(repr=False, default=None)  # polígono ajustado
    # Centro (x, y) do contorno ajustado (subpíxel, menos os furos), como o
    # area_center_xld; None = sem contorno fechado.
    fit_centroid: Point | None = None



def connected_blobs(
    gray: np.ndarray,
    roi: Roi | None = None,
    mask: np.ndarray | None = None,
    threshold: int | None = None,
    light_object: bool = True,
    refine: bool = True,
) -> list[BlobInfo]:
    """Todas as regiões ligadas (equivalente ao `connection` do Halcon),
    sem filtros de área nem limite de contagem. Ordenadas por área decrescente.
    `refine`: mede já a área e o perímetro (Canny-Steger + mínimos
    quadrados); sem isso ficam sem valor até esses passos correrem."""
    binary, ox, oy = segment(gray, roi, mask, threshold, light_object)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    order = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)

    blobs: list[BlobInfo] = []
    for i in order:
        area = float(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(stats[i, k]) for k in (
            cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        sub = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        contours, hierarchy = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        holes = int(sum(1 for h in hierarchy[0] if h[3] >= 0))
        outer = [c for c, h in zip(contours, hierarchy[0]) if h[3] < 0]
        contour = max(outer, key=len)
        perimeter = float(cv2.arcLength(contour, True))
        if len(contour) >= 5:
            _, (d1, d2), ang = cv2.fitEllipse(contour)
        else:
            (_, (d1, d2), ang) = cv2.minAreaRect(contour)
        if d1 >= d2:
            major, minor, orient = d1, d2, ang
        else:
            major, minor, orient = d2, d1, ang + 90.0
        circ = min(1.0, 4 * math.pi * area / perimeter**2) if perimeter > 0 else 0.0
        blobs.append(
            BlobInfo(
                index=len(blobs) + 1,
                centroid=(float(centroids[i][0]) + ox, float(centroids[i][1]) + oy),
                area=area,
                perimeter=perimeter,
                major=float(major),
                minor=float(minor),
                angle=float(orient % 180.0),
                circularity=circ,
                contour=contour.reshape(-1, 2) + (x + ox, y + oy),
                mask=sub,
                holes=holes,
                origin=(x + ox, y + oy),
                pixel_area=area,
            )
        )
    for blob in blobs:
        blob.area = blob.perimeter = blob.circularity = None
    if refine:
        gray2 = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
        height, width = binary.shape[:2]
        refine_least_squares(gray2[oy : oy + height, ox : ox + width], (ox, oy), blobs)
    return blobs


def polygon_centroid(polygon: np.ndarray) -> tuple[float, float]:
    """Centro de massa (x, y) da área de um polígono fechado (fórmula de
    Gauss); a média dos vértices se a área for nula."""
    points = np.asarray(polygon, dtype=np.float64)
    x, y = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean())
    return (float(((x + x1) * cross).sum() / (6.0 * area)),
            float(((y + y1) * cross).sum() / (6.0 * area)))


def blob_zone(gray, roi=None, mask=None, threshold=None, light_object=True):
    """Zona da imagem onde estão os blobs (a da segmentação): (x, y, w, h)."""
    binary, ox, oy = segment(gray, roi, mask, threshold, light_object)
    height, width = binary.shape[:2]
    return ox, oy, width, height


BLOB_METHODS = ("canny_steger", "roberts_zernike")


def blob_edges(gray: np.ndarray, method: str = "canny_steger",
               roberts_threshold: float = 60.0, delta: float = 0.7071):
    """1. Arestas sub-píxel na zona dos blobs: Canny-Steger ou Roberts-Zernike
    (`roberts_threshold` = τ_R, `delta` = δ). None se não der."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.size == 0 or min(gray.shape[:2]) < 8:
        return None
    try:
        if method == "roberts_zernike":
            return zernike_edges.detect_subpixel_edges(
                gray, roberts_threshold=roberts_threshold, delta=delta)
        return cheng_edges.detect_subpixel_edges(gray)
    except (ValueError, cv2.error):
        return None


def _on_boundary(boundary: np.ndarray, start: np.ndarray, end: np.ndarray,
                 tolerance: float) -> bool:
    """O segmento start-end segue o bordo da região (todos os pontos a menos
    de `tolerance` px do bordo dos píxeis)?"""
    length = float(np.linalg.norm(end - start))
    for t in np.linspace(0.0, 1.0, max(2, int(math.ceil(length)) + 1)):
        point = start + t * (end - start)
        distance = cv2.pointPolygonTest(boundary, (float(point[0]), float(point[1])), True)
        if abs(distance) > tolerance:
            return False
    return True


def _gap_ok(gap: float, longest: float, max_abs: float, max_rel: float) -> bool:
    """A falha cumpre os dois limites (absoluto e relativo ao maior troço)?"""
    return gap <= max_abs and gap <= max_rel * longest


def _length(points: np.ndarray) -> float:
    """Comprimento de uma linha poligonal."""
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


BOUNDARY_TOLERANCE = 2.5    # px: a falha tem de seguir o bordo da região


def union_adjacent_contours(blob, pieces: list[np.ndarray], max_abs: float,
                            max_rel: float) -> list[np.ndarray]:
    """Contornos detetados de um blob com as pontas próximas unidas (como o
    union_adjacent_contours_xld do HALCON): junta os troços cujas pontas
    estão a <= max_abs px e a <= max_rel x o comprimento do maior troço, e
    fecha o contorno da mesma forma. Só se une uma falha que segue o bordo
    da região do blob (a <= BOUNDARY_TOLERANCE px): nunca a outra aresta (o
    gargalo, ...). Não se acrescentam pontos: o fecho repete o 1.º ponto, e
    o ajuste só usa os pontos detetados (o canto vem da interseção das
    primitivas vizinhas). Devolve os contornos (coordenadas da imagem)."""
    pieces = [np.asarray(p, dtype=np.float64) for p in pieces if len(p) >= 2]
    boundary = blob.contour.astype(np.float32).reshape(-1, 1, 2)
    if not pieces or len(boundary) < 3:
        return pieces

    def joinable(a_end: np.ndarray, b_start: np.ndarray, longest: float) -> float | None:
        gap = float(np.linalg.norm(b_start - a_end))
        if gap <= 1e-9:
            return 0.0
        if not _gap_ok(gap, longest, max_abs, max_rel):
            return None
        if not _on_boundary(boundary, a_end, b_start, BOUNDARY_TOLERANCE):
            return None
        return gap

    pieces.sort(key=_length, reverse=True)
    result = []
    while pieces:
        chain = pieces.pop(0)
        grown = True
        while grown and pieces:
            grown = False
            best = None
            for i, piece in enumerate(pieces):
                longest = max(_length(chain), _length(piece))
                for at_end in (True, False):
                    for flip in (False, True):
                        candidate = piece[::-1] if flip else piece
                        gap = (joinable(chain[-1], candidate[0], longest) if at_end
                               else joinable(candidate[-1], chain[0], longest))
                        if gap is not None and (best is None or gap < best[0]):
                            best = (gap, i, at_end, candidate)
            if best is not None:
                _gap, i, at_end, candidate = best
                chain = np.vstack([chain, candidate] if at_end else [candidate, chain])
                del pieces[i]
                grown = True
        # Fechar: as pontas do próprio troço (a falha que sobra).
        if len(chain) >= 8 and float(np.linalg.norm(chain[-1] - chain[0])) > 1e-9:
            if joinable(chain[-1], chain[0], _length(chain)) is not None:
                chain = np.vstack([chain, chain[:1]])
        result.append(chain)
    return result


BLOB_DOMAIN_RADIUS = 3.5    # px: vizinhança da região onde se ligam os pontos


def blob_domain_contours(edges, origin: tuple[int, int], blobs: list,
                         radius: float = BLOB_DOMAIN_RADIUS) -> dict[int, list[np.ndarray]]:
    """Contornos de cada blob ligados só com os pontos do detetor na
    vizinhança da sua região (a região dilatada `radius` px), como o
    reduce_domain do HALCON antes da deteção: as arestas de fora (ex.: o
    gargalo encostado à tampa) não entram e não partem o contorno do blob.
    Os pontos e as normais são os do detetor, sem alterações. Devolve n.º do
    blob -> os seus contornos (coordenadas da imagem); um blob sem pontos
    detetados não aparece."""
    ox, oy = origin
    if edges is None or edges.points is None or not len(edges.points):
        return {}
    height, width = edges.edge_map.shape[:2]
    size = 2 * int(math.ceil(radius)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    found: dict[int, list[np.ndarray]] = {}
    for blob in blobs:
        if not blob.mask.size:
            continue
        domain = np.zeros((height, width), np.uint8)
        bx, by = blob.origin[0] - ox, blob.origin[1] - oy
        mh, mw = blob.mask.shape[:2]
        x0, y0, x1, y1 = max(0, bx), max(0, by), min(width, bx + mw), min(height, by + mh)
        if x0 >= x1 or y0 >= y1:
            continue
        domain[y0:y1, x0:x1] = blob.mask[y0 - by : y1 - by, x0 - bx : x1 - bx] > 0
        domain = cv2.dilate(domain, kernel)
        edge_map = np.where(domain > 0, edges.edge_map, 0).astype(edges.edge_map.dtype)
        try:
            contours = contour_linking.find_edge_contours(
                edge_map, edges.points, edges.normals)
        except (ValueError, cv2.error):
            contours = []
        contours = [np.asarray(c, dtype=np.float64) + (ox, oy) for c in contours]
        if contours:
            found[blob.index] = contours
    return found


def blob_edge_contours(edges) -> list[np.ndarray]:
    """2. Contornos das arestas (como o edges_to_contours das Medições)."""
    if edges is None:
        return []
    try:
        return contour_linking.find_edge_contours(
            edges.edge_map, edges.points, edges.normals
        )
    except (ValueError, cv2.error):
        return []


def fit_outlines(contours: list[np.ndarray], origin: tuple[int, int] = (0, 0)) -> list[dict]:
    """3. Mínimos quadrados: retas e arcos ajustados por contorno (como na
    aba Medições), com a área, o perímetro e o centro (em coordenadas da
    imagem). `polygon` é o contorno formado pelas primitivas."""
    ox, oy = origin
    outlines = []
    for contour in contours:
        if len(contour) < 3:
            continue
        try:
            fit = least_squares.fit_contour(np.asarray(contour, dtype=np.float64))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError, cv2.error):
            continue
        if fit is None or len(fit.outline) < 3:
            continue
        polygon = fit.outline
        area = fit.area
        if area <= 0:
            continue
        center = np.mean(polygon, axis=0)
        cx, cy = polygon_centroid(polygon)
        outlines.append({
            "polygon": polygon + (ox, oy),
            "area": area,
            "perimeter": fit.perimeter,
            "center": (float(center[0] + ox), float(center[1] + oy)),
            "centroid": (cx + ox, cy + oy),
        })
    return outlines


# Fecho de um contorno aberto pelo modelo ajustado (mínimos quadrados).
# Valores escolha nossa (sem equivalente no HALCON, onde o fecho é o
# fit_line_contour_xld + intersection_lines feito à mão).
CLOSURE_BOUNDARY = 3.0      # px: o fecho tem de ficar junto ao bordo da região
# O contorno ajustado que fecha uma folga pode afastar-se do bordo da
# região até isto (px): onde falta um canto arredondado, a interseção dos
# dois lados (canto vivo) fica r·(√2 − 1) fora dele (≈ 8 px com r = 20 px),
# e no canto o bordo da região (píxeis, threshold) afasta-se mais da aresta
# do que nos lados. Apanha as interseções longe da região (ex.: um lado
# inteiro em falta: > 100 px).
CLOSURE_CORNER = 10.0
# Diferença máxima entre a área do contorno ajustado e a da região do blob
# (limitada pelo bordo dos píxeis) para o contorno ser o do blob.
AREA_TOLERANCE = 0.35
# Dois troços sobrepõem-se se cobrirem mais do que isto do mesmo bordo (px).
PIECE_OVERLAP = 2.0


def _distance_to_primitive(primitive, q: np.ndarray) -> float:
    """Distância de q ao troço da primitiva (reta: o segmento entre os
    vértices; arco: o arco entre os vértices — fora dele, o vértice mais
    perto; a circunferência inteira passaria junto aos lados vizinhos)."""
    if primitive.kind == "arc":
        sweep = float(primitive.sweep)
        if abs(sweep) < 2 * math.pi:
            start = primitive.start - primitive.center
            begin = math.atan2(float(start[1]), float(start[0]))
            offset = q - primitive.center
            angle = math.atan2(float(offset[1]), float(offset[0])) - begin
            angle = angle % (2 * math.pi) if sweep > 0 else (-angle) % (2 * math.pi)
            if angle > abs(sweep):
                return min(float(np.linalg.norm(q - primitive.start)),
                           float(np.linalg.norm(q - primitive.end)))
        return abs(float(np.linalg.norm(q - primitive.center)) - float(primitive.radius))
    a, b = primitive.start, primitive.end
    ab = b - a
    t = float(np.clip((q - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * ab)))


def _expected_area(boundary: np.ndarray) -> float:
    """Área da região limitada pelo bordo dos píxeis (contorno pelo meio dos
    píxeis da margem, mais meia margem): a referência para emparelhar."""
    return float(cv2.contourArea(boundary)) + float(cv2.arcLength(boundary, True)) / 2


def _boundary_pieces(pieces: list, boundary: np.ndarray) -> tuple[list[np.ndarray], set[int]]:
    """Troços do bordo exterior do blob, pela ordem e no sentido do bordo da
    região, e os índices de todos os troços que correm junto ao bordo. Fica
    de fora um troço que não corre junto ao bordo (mediana da distância >
    CLOSURE_BOUNDARY: um furo, outra aresta) e um troço que cobre a mesma
    parte do bordo que outro mais longo (a aresta da parede ao lado da da
    face). A ordem pelo bordo da região é regra nossa: no HALCON os troços
    vêm do reduce_domain e o union_adjacent_contours_xld junta-os pelas
    pontas."""
    border = boundary.reshape(-1, 2).astype(np.float64)
    if len(border) < 3:
        return [], set()
    steps = np.linalg.norm(np.roll(border, -1, axis=0) - border, axis=1)
    position = np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    perimeter = float(steps.sum())
    if perimeter <= 0:
        return [], set()
    found = []
    near: set[int] = set()
    for index, piece in enumerate(pieces):
        points = np.asarray(piece, dtype=np.float64)
        if len(points) < 8:
            continue
        distances = np.linalg.norm(points[:, None, :] - border[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        if np.median(distances[np.arange(len(points)), nearest]) > CLOSURE_BOUNDARY:
            continue
        near.add(index)
        # Posição ao longo do bordo, contínua (sem o salto no fim da volta).
        along = np.unwrap(position[nearest] / perimeter * 2 * np.pi) / (2 * np.pi) * perimeter
        if along[-1] < along[0]:
            points, along = points[::-1], along[::-1]
        found.append((float(along[-1] - along[0]), float(along[0] % perimeter), points))
    kept: list[tuple[float, float, np.ndarray]] = []
    for length, start, points in sorted(found, key=lambda item: -item[0]):
        if any(
            min(start + length, other + other_length + shift) - max(start, other + shift)
            > PIECE_OVERLAP
            for other_length, other, _ in kept
            for shift in (-perimeter, 0.0, perimeter)
        ):
            continue
        kept.append((length, start, points))
    return [points for _, _, points in sorted(kept, key=lambda item: item[1])], near


def close_by_fit(pieces: list, boundary: np.ndarray):
    """Fecha um contorno aberto pelo ajuste (como fit_line_contour_xld +
    intersection_lines no HALCON), sem acrescentar pontos: os troços, pela
    ordem do bordo, são ajustados como UM contorno fechado; as primitivas só
    usam os pontos detetados, por isso cada folga fica definida pelos lados à
    volta (lado partido: uma só reta com os pontos dos dois troços; canto em
    falta: a interseção dos dois lados; num círculo, o arco ajustado).

    Aceite só se, em cada folga, o contorno ajustado (reta ou arco) seguir o
    bordo da região do blob (a ≤ CLOSURE_BOUNDARY px): a região é a prova,
    independente da aresta, da forma onde faltam pontos. Devolve o
    ContourFit fechado, ou None."""
    pieces = [np.asarray(piece, dtype=np.float64) for piece in pieces]
    if not pieces:
        return None
    points = np.vstack(pieces)
    if float(np.linalg.norm(points[-1] - points[0])) <= 1e-9:
        return None
    fit = least_squares.fit_contour(np.vstack([points, points[:1]]))
    if fit is None or not fit.closed or not fit.primitives:
        return None

    def signed(q) -> float:     # > 0 dentro da região
        return cv2.pointPolygonTest(boundary, (float(q[0]), float(q[1])), True)

    # O bordo da região está deslocado da aresta subpíxel (píxeis inteiros,
    # limiar do threshold): o desvio de referência é o dos pontos detetados.
    offset = float(np.median([signed(q) for q in points]))
    outline = _densify(np.asarray(fit.outline, dtype=np.float64))
    count = len(outline)
    for index, piece in enumerate(pieces):
        end, start = piece[-1], pieces[(index + 1) % len(pieces)][0]
        gap = float(np.linalg.norm(start - end))
        for t in np.linspace(0.0, 1.0, max(2, int(math.ceil(gap)) + 1)):
            q = end + t * (start - end)
            nearest = min(fit.primitives, key=lambda p: _distance_to_primitive(p, q))
            q = least_squares._project(nearest, q)      # reta ou arco ajustado
            if abs(signed(q) - offset) > CLOSURE_BOUNDARY:
                return None
        # O contorno ajustado que fecha a folga (do ponto mais perto do fim
        # de um troço ao mais perto do início do seguinte, no sentido do
        # contorno): as vizinhas podem cortar-se longe, fora da região, com
        # a corda junto delas (ex.: falta um lado inteiro).
        first = int(np.argmin(np.linalg.norm(outline - end, axis=1)))
        last = int(np.argmin(np.linalg.norm(outline - start, axis=1)))
        for k in range(first, first + (last - first) % count + 1):
            if abs(signed(outline[k % count]) - offset) > CLOSURE_CORNER:
                return None
    return fit


def _densify(outline: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Pontos do contorno fechado `outline` a cada `step` px (as retas do
    contorno ajustado só têm os vértices)."""
    dense = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        count = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
        dense.append(a + (b - a) * (np.arange(count) / count)[:, None])
    return np.vstack(dense)


def fit_blob_outlines(
    blobs: list, by_blob: dict[int, list], fits: dict[int, list] | None = None
) -> tuple[list[dict], dict]:
    """Mínimos quadrados aos contornos detetados de cada blob. Se nenhum fica
    fechado com a área do blob, os troços do bordo exterior (partido em
    vários, ou um só aberto) são ajustados juntos e fechados pelo modelo
    (close_by_fit); se isso não der, cada troço aberto sozinho. Devolve
    (polígonos fechados com área/perímetro/centro, n.º do blob -> contornos
    ajustados para desenhar: os fechados; os abertos só num blob que não
    fechou).
    `fits`: se dado, fica com n.º do blob -> ajustes (ContourFit: retas,
    arcos, contorno), pela mesma ordem dos contornos desenhados."""
    fits = {} if fits is None else fits
    errors = (ValueError, ZeroDivisionError, np.linalg.LinAlgError, cv2.error)
    for blob in blobs:
        boundary = blob.contour.astype(np.float32).reshape(-1, 1, 2)
        fitted: list[tuple[int, object]] = []    # (n.º do troço, ajuste)
        for index, contour in enumerate(by_blob.get(blob.index, [])):
            points = np.asarray(contour, dtype=np.float64)
            if len(points) < 8:
                continue
            try:
                fit = least_squares.fit_contour(points)
            except errors:
                continue
            if fit is not None and len(fit.outline) >= 2:
                fitted.append((index, fit))
        if len(boundary) >= 3:
            expected = _expected_area(boundary)

            def blob_closed() -> bool:
                return any(
                    fit.closed and abs(fit.area - expected) <= AREA_TOLERANCE * max(expected, 1.0)
                    for _, fit in fitted
                )

            if not blob_closed():
                fitted = _close_blob(fitted, by_blob.get(blob.index, []), boundary)
            if blob_closed():
                # Fechado: ficam só os contornos fechados (select_contours_xld
                # com 'closed' no HALCON). Os abertos que sobram são a outra
                # aresta da parede ou repetições do bordo: não têm área e
                # apareciam como retas soltas. Sem contorno fechado ficam,
                # para se ver o que foi detetado.
                fitted = [(index, fit) for index, fit in fitted if fit.closed]
        fits.setdefault(blob.index, []).extend(fit for _, fit in fitted)
    return blob_outlines_from_fits(blobs, fits)


def _close_blob(fitted: list, pieces: list, boundary: np.ndarray) -> list:
    """Fecha o contorno de um blob: os troços do bordo juntos e, se não der,
    cada troço aberto sozinho. `fitted`: (n.º do troço em `pieces`, ajuste);
    devolve a lista atualizada."""
    errors = (ValueError, ZeroDivisionError, np.linalg.LinAlgError, cv2.error)
    ordered, near = _boundary_pieces(pieces, boundary)
    try:
        joint = close_by_fit(ordered, boundary) if len(ordered) > 1 else None
    except errors:
        joint = None
    if joint is not None:
        # Os troços do bordo (e os repetidos ao lado) passam a um contorno;
        # os outros (furos) ficam como estavam.
        return [(-1, joint)] + [(i, fit) for i, fit in fitted if i not in near]
    # Cada troço aberto sozinho: fica fechado só com a área do blob (um
    # pedaço de arco fechado sozinho dá uma circunferência muito maior, que
    # aparecia desenhada à volta do blob); senão fica aberto.
    expected = _expected_area(boundary)
    result = []
    for index, fit in fitted:
        if not fit.closed:
            try:
                closed = close_by_fit([pieces[index]], boundary)
            except errors:
                closed = None
            if closed is not None and abs(closed.area - expected) <= AREA_TOLERANCE * max(expected, 1.0):
                fit = closed
        result.append((index, fit))
    return result


def blob_outlines_from_fits(blobs: list, fits: dict[int, list]) -> tuple[list[dict], dict]:
    """(polígonos fechados com área/perímetro/centro, n.º do blob ->
    contornos para desenhar) a partir dos ajustes (ContourFit) de cada blob:
    os do fit_least_squares ou os do union_collinear_contours_xld."""
    outlines: list[dict] = []
    drawn: dict[int, list[np.ndarray]] = {}
    for blob in blobs:
        for fit in fits.get(blob.index, []):
            polygon = np.asarray(fit.outline, dtype=np.float64)
            if fit.closed and fit.area > 0:
                center = np.mean(polygon, axis=0)
                outlines.append({
                    "polygon": polygon, "area": fit.area, "perimeter": fit.perimeter,
                    "center": (float(center[0]), float(center[1])),
                    "centroid": polygon_centroid(polygon),
                })
                drawn.setdefault(blob.index, []).append(np.vstack([polygon, polygon[:1]]))
            else:
                drawn.setdefault(blob.index, []).append(polygon)   # aberto: sem área
    return outlines, drawn


def refine_least_squares(
    gray: np.ndarray, origin: tuple[int, int], blobs: list[BlobInfo]
) -> int:
    """Área e perímetro de cada blob pelo Canny-Steger e pelos mínimos
    quadrados. `gray`: a zona segmentada (a partir de `origin` na imagem).
    Devolve quantos blobs foram medidos assim."""
    if not blobs:
        return 0
    contours = blob_edge_contours(blob_edges(gray))
    return assign_outlines(blobs, fit_outlines(contours, origin))


def assign_outlines(blobs: list[BlobInfo], outlines: list[dict]) -> int:
    """Cada blob fica com o polígono ajustado que é o seu contorno: área
    (menos os furos) e perímetro. Sem contorno: sem valor."""
    for blob in blobs:
        # Sem valor até o contorno ser encontrado e ajustado.
        blob.area = blob.perimeter = blob.circularity = None
        blob.method = NO_CONTOUR
        blob.outline = None
        blob.fit_centroid = None
    used: set[int] = set()
    refined = 0
    for blob in blobs:
        boundary = blob.contour.astype(np.float32).reshape(-1, 1, 2)
        if len(boundary) < 3:
            continue
        expected = _expected_area(boundary)
        inside = [
            i for i, outline in enumerate(outlines)
            if i not in used
            and cv2.pointPolygonTest(boundary, outline["center"], True) >= -2
        ]
        candidates = [
            i for i in inside
            if abs(outlines[i]["area"] - expected) <= AREA_TOLERANCE * max(expected, 1.0)
        ]
        if not candidates:
            continue
        outer = min(candidates, key=lambda i: abs(outlines[i]["area"] - expected))
        used.add(outer)
        area = outlines[outer]["area"]
        # Furos: contornos dentro do blob com o centro num píxel de furo.
        holes: list[tuple[float, float, float]] = []
        hole_centroids: list[tuple[tuple[float, float], float]] = []
        mx, my = blob.origin
        for i in inside:
            if i == outer or outlines[i]["area"] >= area:
                continue
            cx, cy = outlines[i]["center"]
            col, row = int(round(cx - mx)), int(round(cy - my))
            if not (0 <= row < blob.mask.shape[0] and 0 <= col < blob.mask.shape[1]):
                continue
            if blob.mask[row, col]:
                continue        # centro no próprio blob: não é um furo
            hole_area = outlines[i]["area"]
            if any(
                abs(cx - hx) < 3 and abs(cy - hy) < 3
                and abs(hole_area - ha) <= 0.25 * max(ha, hole_area)
                for hx, hy, ha in holes
            ):
                continue        # a outra margem do mesmo furo
            holes.append((cx, cy, hole_area))
            hole_centroids.append((outlines[i].get("centroid", (cx, cy)), hole_area))
            used.add(i)
        blob.area = max(0.0, area - sum(ha for _, _, ha in holes))
        # Centro do contorno ajustado, menos os furos (centro de massa).
        ox_, oy_ = outlines[outer].get("centroid", outlines[outer]["center"])
        if blob.area > 0:
            sx = area * ox_ - sum(ha * c[0] for c, ha in hole_centroids)
            sy = area * oy_ - sum(ha * c[1] for c, ha in hole_centroids)
            blob.fit_centroid = (sx / blob.area, sy / blob.area)
        else:
            blob.fit_centroid = (ox_, oy_)
        blob.perimeter = outlines[outer]["perimeter"]
        blob.outline = outlines[outer]["polygon"]
        blob.circularity = (
            min(1.0, 4 * math.pi * blob.area / blob.perimeter**2)
            if blob.perimeter > 0 else 0.0
        )
        blob.method = LEAST_SQUARES
        refined += 1
    return refined


def select_shape(
    blobs: list[BlobInfo],
    min_area: int = 30,
    max_blobs: int = 30,
    max_area: int | None = None,
) -> list[BlobInfo]:
    """Filtra blobs por área e limita a contagem (equivalente ao `select_shape`
    do Halcon). Preserva os índices originais das ConnectedRegions."""
    selected: list[BlobInfo] = []
    for b in blobs:
        if max_area is not None and b.pixel_area > max_area:
            continue
        if b.pixel_area < min_area or len(selected) >= max_blobs:
            break
        selected.append(b)
    return selected
