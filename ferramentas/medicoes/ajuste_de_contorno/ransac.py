"""Ajuste de contorno por RANSAC: decompõe os pontos do contorno em retas e arcos.

Referência: M. A. Fischler e R. C. Bolles, "Random Sample Consensus: A
Paradigm for Model Fitting with Applications to Image Analysis and Automated
Cartography", Comm. ACM 24(6), 1981, pp. 381-395.

Cada forma (reta ou círculo) é encontrada por RANSAC sobre os pontos que
sobram, reajustada aos inliers por mínimos quadrados e as formas consecutivas
são unidas nos cantos (fit_shape_ransac).

Inclui também o plano dominante de uma nuvem de pontos 3D (fit_plane_ransac),
usado na deteção de defeitos 3D para separar a peça da base.
"""
import cv2
import numpy as np

from ferramentas.medicoes.ajuste_e_medicao.ligacao_contornos import find_edge_contours


CONFIDENCE = 0.99
CIRCLE_MARGIN = 1.2  # o círculo só vence a reta com 20% mais pontuação
MAX_SHAPES = 32
MIN_RELATIVE_SCORE = 0.15  # forma com menos de 15% da primeira é ruído
MIN_ARC_ANGLE = 0.6  # rad: abertura mínima para um arco ser considerado círculo
SNAP_DIST = 30.0  # px: distância máxima entre o extremo e a interseção para fechar um canto


def point_groups(
    edges: np.ndarray,
    subpixel_points: np.ndarray | None,
    normals: np.ndarray | None = None,
):
    """Um contorno ORDENADO (N, 2) por curva de aresta.

    Usa o MESMO extrator das outras ferramentas (find_edge_contours): os
    pontos do detetor ligados pela ligação de Steger, mesmo filtro de
    comprimento (< 20 px descartado) e mesma subamostragem (máx. 3000 pontos).
    """
    return find_edge_contours(edges, subpixel_points, normals)


# ---------------------------------------------------------------- modelos
# Cada modelo: (tamanho da amostra, construir, erro, refinar com pesos).
def _line_build(s):
    """Reta que passa por dois pontos (ponto e direção unitária)."""
    d = s[1] - s[0]
    n = np.hypot(*d)
    return None if n < 1e-9 else (s[0], d / n)


def _line_error(p, m):
    """Distância de cada ponto à reta."""
    v = p - m[0]
    return np.abs(m[1][0] * v[:, 1] - m[1][1] * v[:, 0])


def _line_refit(p, w):
    """Reajusta a reta aos inliers (cv2.fitLine ponderado)."""
    sel = w > 0
    if sel.sum() < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(
        p[sel].astype(np.float32), cv2.DIST_WELSCH, 0, 0.01, 0.01
    ).ravel()
    return np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)


def _circle_build(s):
    """Círculo que passa por três pontos (centro e raio)."""
    (ax, ay), (bx, by), (cx, cy) = s
    det = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(det) < 1e-9:
        return None
    a, b, c = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    x = (a * (by - cy) + b * (cy - ay) + c * (ay - by)) / det
    y = (a * (cx - bx) + b * (ax - cx) + c * (bx - ax)) / det
    return x, y, np.hypot(ax - x, ay - y)


def _circle_error(p, m):
    """Distância de cada ponto à circunferência."""
    return np.abs(np.hypot(p[:, 0] - m[0], p[:, 1] - m[1]) - m[2])


def _circle_refit(p, w):
    """Reajusta o círculo aos inliers (mínimos quadrados de Kåsa ponderados)."""
    # Mínimos quadrados (Kåsa) ponderados.
    sel = w > 0
    if sel.sum() < 3:
        return None
    p, w = p[sel], w[sel]
    sw = np.sqrt(w)[:, None]
    a = np.column_stack((2 * p, np.ones(len(p)))) * sw
    b = (p**2).sum(axis=1) * sw[:, 0]
    (x, y, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    return x, y, np.sqrt(max(c + x * x + y * y, 0.0))


LINE = (2, _line_build, _line_error, _line_refit)
CIRCLE = (3, _circle_build, _circle_error, _circle_refit)


# ------------------------------------------------- troço contínuo de inliers
def _largest_run(coord, gap, wrap=None):
    """Índices (em `coord`) do maior grupo contínuo, sem saltos > gap.
    Se `wrap` (ex.: 2π) for dado, a coordenada é periódica."""
    n = len(coord)
    if n == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(coord)
    c = coord[order]
    if wrap is None:
        labels = np.concatenate(([0], np.cumsum(np.diff(c) > gap)))
    else:
        gaps = np.diff(np.append(c, c[0] + wrap))  # gaps[i]: entre i e i+1
        big = np.nonzero(gaps > gap)[0]
        if len(big) == 0:
            return order  # círculo completo
        shift = (big[0] + 1) % n
        order = np.roll(order, -shift)
        gaps = np.roll(gaps, -shift)
        labels = np.concatenate(([0], np.cumsum(gaps[:-1] > gap)))
    counts = np.bincount(labels)
    return order[labels == counts.argmax()]


def _cluster(kind, model, points, threshold, gap):
    """Máscara dos inliers que pertencem ao maior troço contínuo da forma."""
    err = kind[2](points, model)
    cand = np.nonzero(err <= threshold)[0]
    mask = np.zeros(len(points), dtype=bool)
    if len(cand) == 0:
        return mask
    p = points[cand]
    if kind is LINE:
        keep = _largest_run((p - model[0]) @ model[1], gap)
    else:
        x, y, r = model
        ang = np.mod(np.arctan2(p[:, 1] - y, p[:, 0] - x), 2 * np.pi)
        keep = _largest_run(ang, gap / max(r, 1e-9), wrap=2 * np.pi)
    mask[cand[keep]] = True
    return mask


def _arc_ok(model, p):
    """Arco com abertura angular suficiente (não uma reta disfarçada)."""
    if len(p) < 3:
        return False
    a = np.sort(np.mod(np.arctan2(p[:, 1] - model[1], p[:, 0] - model[0]), 2 * np.pi))
    gaps = np.diff(np.append(a, a[0] + 2 * np.pi))
    return 2 * np.pi - gaps.max() >= MIN_ARC_ANGLE


def _score(error, threshold):
    """Pontuação suave e pesos: 1 - (erro/limiar)^2 dentro do limiar."""
    w = np.clip(1.0 - (error / threshold) ** 2, 0.0, None)
    return w.sum(), w


def _finite(model):
    """True se todos os valores do modelo são finitos."""
    return np.isfinite(np.concatenate([np.ravel(r) for r in model])).all()


def _ransac(points, kind, iterations, threshold, min_inliers):
    """Melhor (modelo, máscara de inliers, pontuação) de `kind`, ou None."""
    size, build, error, refit = kind
    n = len(points)
    if n < max(size, min_inliers):
        return None
    gap = max(3.0 * threshold, 4.0)
    cv2.setRNGSeed(0)
    samples = np.zeros((iterations, size), dtype=np.int32)
    cv2.randu(samples, 0, n)
    extent = np.ptp(points, axis=0).max()
    best, best_score, limit, i = None, 0.0, iterations, 0
    while i < min(limit, iterations):
        sample, i = samples[i], i + 1
        if len(set(sample)) < size:
            continue
        model = build(points[sample])
        if model is None or (size == 3 and model[2] > extent):
            continue
        mask = _cluster(kind, model, points, threshold, gap)
        if mask.sum() < min_inliers:
            continue
        score = _score(error(points, model)[mask], threshold)[0]  # só o troço contínuo conta
        if score <= best_score:
            continue
        if size == 3 and not _arc_ok(model, points[mask]):
            continue
        best, best_score = model, score
        ratio = mask.sum() / n
        if ratio**size >= 1.0:
            break
        limit = min(limit, int(np.log(1 - CONFIDENCE) / np.log(1 - ratio**size)) + 1)
    if best is None:
        return None

    for _ in range(5):  # otimização local: IRLS restrito ao troço contínuo
        mask = _cluster(kind, best, points, threshold, gap)
        _, w = _score(error(points, best), threshold)
        w = w * mask
        score = w.sum()
        if (w > 0).sum() < max(size, min_inliers):
            return None
        refined = refit(points, w)
        if refined is None or not _finite(refined):
            return None
        if size == 3 and refined[2] > extent:
            break
        new_mask = _cluster(kind, refined, points, threshold, gap)
        new_score = _score(error(points, refined)[new_mask], threshold)[0]
        if new_score <= score:
            break
        best = refined

    mask = _cluster(kind, best, points, threshold, gap)
    if mask.sum() < min_inliers or (size == 3 and not _arc_ok(best, points[mask])):
        return None
    return best, mask, _score(error(points, best)[mask], threshold)[0]


def _trace(kind, model, p):
    """Pontos densos (~1 px) do segmento ou arco coberto pelos inliers p."""
    if kind is LINE:
        t = (p - model[0]) @ model[1]
        steps = np.linspace(t.min(), t.max(), max(2, int(t.max() - t.min()) + 2))
        return model[0] + steps[:, None] * model[1]
    x, y, r = model
    a = np.sort(np.mod(np.arctan2(p[:, 1] - y, p[:, 0] - x), 2 * np.pi))
    gaps = np.diff(np.append(a, a[0] + 2 * np.pi))
    k = int(gaps.argmax())  # o arco começa depois do maior buraco
    span = 2 * np.pi - gaps[k] if gaps[k] > 0.5 else 2 * np.pi
    t = a[(k + 1) % len(a)] + np.linspace(
        0, span, max(8, int(r * span) + 1), endpoint=span < 2 * np.pi
    )
    return np.column_stack((x + r * np.cos(t), y + r * np.sin(t)))


# ------------------------------------------------- ordem, sentido e cantos
def _intersect(m1, m2):
    """Interseção das retas infinitas (p, d); None se quase paralelas."""
    (p1, d1), (p2, d2) = m1, m2
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 0.1:  # < ~6° entre as retas
        return None
    w = p2 - p1
    t = (w[0] * d2[1] - w[1] * d2[0]) / cross
    return p1 + t * d1


def _segment(a, b):
    """Pontos ao longo do segmento entre a e b (para desenhar)."""
    n = max(2, int(np.hypot(*(b - a))) + 2)
    return np.column_stack((np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)))


def _index_key(idx, n):
    """Posição (mediana, circular) das formas ao longo do contorno de n pontos."""
    idx = np.sort(idx)
    gaps = np.diff(np.append(idx, idx[0] + n))
    start = idx[(int(gaps.argmax()) + 1) % len(idx)]  # começa depois do maior buraco
    rel = (idx - start) % n
    return (start + np.median(rel)) % n


def _orient(ordered):
    """Escolhe o sentido de cada forma (ordem já fixa) que minimiza os saltos.

    Programação dinâmica sobre os 2 sentidos possíveis de cada forma, com o laço
    fechado (fim da última -> início da primeira).
    """
    n = len(ordered)
    if n < 2:
        return
    ends = [(s["pts"][0], s["pts"][-1]) for s in ordered]  # sentido 0: normal

    def d(i, oi, j, oj):  # fim de i (no sentido oi) -> início de j (no sentido oj)
        return float(np.hypot(*(ends[i][1 - oi] - ends[j][oj])))

    best_cost, best_path = np.inf, None
    for o0 in (0, 1):
        cost = {o0: 0.0}
        back = []
        for i in range(1, n):
            new, bp = {}, {}
            for o in (0, 1):
                c, p = min((cost[q] + d(i - 1, q, i, o), q) for q in cost)
                new[o], bp[o] = c, p
            cost = new
            back.append(bp)
        for o in (0, 1):
            total = cost[o] + d(n - 1, o, 0, o0)
            if total < best_cost:
                best_cost, best_path = total, (o0, o, back)
    o0, o, back = best_path
    path = [o]
    for bp in reversed(back):
        path.append(bp[path[-1]])
    path = path[::-1]
    for shape, flip in zip(ordered, path):
        if flip:
            shape["pts"] = shape["pts"][::-1]


def _snap_corners(ordered):
    """Faz as retas consecutivas encontrarem-se na interseção.
    Devolve True se o último canto (fim -> início) foi fechado."""
    n, closed = len(ordered), False
    for i in range(n):
        a, b = ordered[i], ordered[(i + 1) % n]
        if a is b or a["kind"] is not LINE or b["kind"] is not LINE:
            continue
        x = _intersect(a["model"], b["model"])
        if x is None:
            continue
        if (
            np.hypot(*(x - a["pts"][-1])) <= SNAP_DIST
            and np.hypot(*(x - b["pts"][0])) <= SNAP_DIST
        ):
            a["pts"] = _segment(a["pts"][0], x)
            b["pts"] = _segment(x, b["pts"][-1])
            closed = closed or i == n - 1
    return closed


def fit_shape_ransac(points, *, iterations, threshold, min_inliers):
    """Contorno denso feito de retas e arcos ajustados por RANSAC.

    `points` tem de vir ORDENADO ao longo do contorno (como em point_groups).
    A ordem das formas vem da posição que ocupam nesse contorno; o sentido de cada
    uma escolhe-se pela menor soma de saltos entre extremos.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(points)
    remaining, ids = points, np.arange(n)
    iterations = max(iterations, 200)
    shapes, first_score = [], 0.0
    while len(shapes) < MAX_SHAPES:
        line = _ransac(remaining, LINE, iterations, threshold, min_inliers)
        circle = _ransac(remaining, CIRCLE, iterations, threshold, min_inliers)
        if circle and (not line or circle[2] > CIRCLE_MARGIN * line[2]):
            kind, (model, inliers, score) = CIRCLE, circle
        elif line:
            kind, (model, inliers, score) = LINE, line
        else:
            break
        if shapes and score < MIN_RELATIVE_SCORE * first_score:
            break  # restos de ruído, não um objeto
        first_score = first_score or score
        shapes.append(
            {
                "kind": kind,
                "model": model,
                "pts": _trace(kind, model, remaining[inliers]),
                "key": _index_key(ids[inliers], n),
            }
        )
        remaining, ids = remaining[~inliers], ids[~inliers]
        if len(remaining) < min_inliers:
            break
    if not shapes:
        return None
    ordered = sorted(shapes, key=lambda s: s["key"])  # ordem topológica
    _orient(ordered)  # sentido de cada forma pelos extremos mais próximos
    closed = _snap_corners(ordered)
    contour = np.vstack([s["pts"] for s in ordered])
    if closed:
        contour = np.vstack((contour, contour[0]))
    return contour if len(contour) >= 3 else None



# ------------------------------------------------- plano 3D (Deteção de defeitos 3D)
# Plano n·(p − c) = 0 por três pontos; o mesmo esquema do RANSAC das retas e
# arcos [Fischler & Bolles]: pontuação suave (_score), número de iterações
# adaptativo (CONFIDENCE) e otimização local por mínimos quadrados ponderados.
# Não há «troço contínuo» (os pontos de uma superfície não são ordenados).
PLANE_SCORE_POINTS = 20000  # pontuação das hipóteses numa amostra fixa (velocidade)
PLANE_REFINE_ITERATIONS = 5


def _plane_build(s):
    """Plano que passa por três pontos (centro e normal unitária, nz ≥ 0)."""
    normal = np.cross(s[1] - s[0], s[2] - s[0])
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        return None
    normal = normal / norm
    if normal[2] < 0:
        normal = -normal
    return s.mean(axis=0), normal


def _plane_error(p, m):
    """Distância de cada ponto ao plano."""
    return np.abs((p - m[0]) @ m[1])


def _plane_refit(p, w):
    """Reajusta o plano aos inliers: mínimos quadrados ortogonais ponderados
    (o mesmo ajuste do módulo ajuste_plano da deteção de defeitos 3D)."""
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import _weighted_plane

    if (w > 0).sum() < 3:
        return None
    return _weighted_plane(p, w)


def fit_plane_ransac(points, *, iterations, threshold, min_inliers):
    """Plano dominante de uma nuvem de pontos (N × 3) por RANSAC.

    `threshold`: distância máxima (mesmas unidades dos pontos) de um inlier.
    Devolve (centro, normal unitária, máscara dos inliers) ou None.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(points)
    if n < max(3, min_inliers):
        return None
    cv2.setRNGSeed(0)
    if n > PLANE_SCORE_POINTS:
        pick = np.zeros(PLANE_SCORE_POINTS, dtype=np.int32)
        cv2.randu(pick, 0, n)
        scoring = points[pick]
    else:
        scoring = points
    iterations = max(int(iterations), 50)
    samples = np.zeros((iterations, 3), dtype=np.int32)
    cv2.randu(samples, 0, n)
    best, best_score, limit, i = None, 0.0, iterations, 0
    while i < min(limit, iterations):
        sample, i = samples[i], i + 1
        if len(set(sample)) < 3:
            continue
        model = _plane_build(points[sample])
        if model is None:
            continue
        score, w = _score(_plane_error(scoring, model), threshold)
        if score <= best_score:
            continue
        best, best_score = model, score
        ratio = (w > 0).sum() / len(scoring)
        if ratio**3 >= 1.0:
            break
        limit = min(limit, int(np.log(1 - CONFIDENCE) / np.log(1 - ratio**3)) + 1)
    if best is None:
        return None
    for _ in range(PLANE_REFINE_ITERATIONS):  # otimização local (IRLS)
        score, w = _score(_plane_error(points, best), threshold)
        refined = _plane_refit(points, w)
        if refined is None or not _finite(refined):
            break
        new_score = _score(_plane_error(points, refined), threshold)[0]
        if new_score <= score:
            break
        best = refined
    mask = _plane_error(points, best) <= threshold
    if mask.sum() < min_inliers:
        return None
    return best[0], best[1], mask
