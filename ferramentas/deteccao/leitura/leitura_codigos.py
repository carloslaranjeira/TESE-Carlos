"""
Leitura de códigos 1D/2D e avaliação de qualidade de impressão.

Descodificação: biblioteca `zxing-cpp` (Code 128, Code 39, EAN/UPC, ITF,
QR Code, Data Matrix, ...).

Qualidade de impressão (graus 0-4, letras F-A):
  - códigos lineares  -> parâmetros da ISO/IEC 15416 (SC, Rmin, ECmin, MOD, Defects)
  - Data Matrix / QR  -> parâmetros da ISO/IEC 15415 (SC, MOD, FPD, AN, GNU) e
                         medição do crescimento de impressão (PG, informativo)

AVISO IMPORTANTE: a avaliação é calculada a partir de uma imagem de câmara,
em níveis de cinzento RELATIVOS, sem a iluminação, abertura e calibração de
refletância que as normas exigem. Os valores são INDICATIVOS (úteis para
comparar, otimizar e detetar degradação), não substituem um verificador
certificado. Os parâmetros não avaliados estão assinalados como "n/a".
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ferramentas.comum import Point, Roi

try:
    import zxingcpp
except ImportError:  # a interface mostra uma mensagem de instalação
    zxingcpp = None


class CodesUnavailable(Exception):
    """A biblioteca de descodificação não está instalada."""


# =====================================================================
# Estruturas de resultado
# =====================================================================
@dataclass
class Param:
    """Um parâmetro de qualidade do código (nome, valor e nota)."""
    name: str
    value: str
    grade: float | None = None   # 0-4; None = informativo / não avaliado


@dataclass
class QualityReport:
    """Relatório de qualidade do código: norma, parâmetros, nota global e
    notas.
    """
    standard: str
    params: list[Param]
    overall: float | None
    notes: list[str] = field(default_factory=list)

    @property
    def letter(self) -> str:
        """Nota global em letra (A a F)."""
        return grade_letter(self.overall)


@dataclass
class CodeResult:
    """Código lido: texto, simbologia, cantos na imagem, orientação, nível de
    correção e qualidade.
    """
    text: str
    symbology: str
    quad: list[Point]            # TL, TR, BR, BL (na imagem completa)
    orientation: int
    ec_level: str = ""
    quality: QualityReport | None = None


def grade_letter(grade: float | None) -> str:
    """Letra ISO a partir do grau numérico (4.0 = A ... 0 = F)."""
    if grade is None:
        return "–"
    if grade >= 3.5:
        return "A"
    if grade >= 2.5:
        return "B"
    if grade >= 1.5:
        return "C"
    if grade >= 0.5:
        return "D"
    return "F"


# =====================================================================
# Simbologias disponíveis na interface
# =====================================================================
def format_options() -> list[tuple[str, object]]:
    """Lista os filtros 1D, 2D, Data Matrix e QR Code da caixa de seleção."""
    labels = [
        "1D (lineares)",
        "2D (matriz)",
        "Data Matrix",
        "QR Code",
    ]
    if zxingcpp is None:
        return [(label, None) for label in labels]
    F = zxingcpp.BarcodeFormat
    return [
        (labels[0], F.AllLinear),
        (labels[1], F.AllMatrix),
        (labels[2], F.DataMatrix),
        (labels[3], F.QRCode),
    ]


def _is_linear(fmt) -> bool:
    """True se o formato é um código de barras 1D."""
    return bool(fmt & zxingcpp.BarcodeFormat.AllLinear)


def _quality_kind(fmt) -> str | None:
    """'linear' | 'datamatrix' | 'qr' | None (sem suporte de qualidade)."""
    F = zxingcpp.BarcodeFormat
    if fmt == F.DataMatrix:
        return "datamatrix"
    if fmt in (F.QRCode, F.QRCodeModel2):
        return "qr"
    if _is_linear(fmt) and fmt not in (F.DataBar, F.DataBarExp, F.DataBarLtd):
        return "linear"
    return None


# =====================================================================
# Descodificação
# =====================================================================
def _to_gray(image: np.ndarray) -> np.ndarray:
    """Converte a imagem BGR para tons de cinzento."""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _quad_of(barcode) -> list[Point]:
    """Os 4 cantos do código lido, em coordenadas da imagem."""
    p = barcode.position
    return [
        (float(p.top_left.x), float(p.top_left.y)),
        (float(p.top_right.x), float(p.top_right.y)),
        (float(p.bottom_right.x), float(p.bottom_right.y)),
        (float(p.bottom_left.x), float(p.bottom_left.y)),
    ]


def _decode(gray: np.ndarray, fmt, try_rotate: bool, try_invert: bool):
    """Lê os códigos da imagem com o zxing-cpp (com rotação/inversão
    opcionais).
    """
    kwargs = dict(try_rotate=try_rotate, try_invert=try_invert, try_downscale=True)
    if fmt is not None:
        kwargs["formats"] = fmt
    return zxingcpp.read_barcodes(gray, **kwargs)


def _decode_at_angles(gray, fmt, try_invert, angles):
    """Roda a imagem em ângulos intermédios (os códigos lineares inclinados
    não são lidos pela biblioteca). Devolve [(barcode, quad na imagem original)]."""
    h, w = gray.shape
    center = (w / 2, h / 2)
    for angle in angles:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        m[0, 2] += nw / 2 - center[0]
        m[1, 2] += nh / 2 - center[1]
        rotated = cv2.warpAffine(
            gray, m, (nw, nh), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        found = _decode(rotated, fmt, try_rotate=False, try_invert=try_invert)
        if found:
            inv = cv2.invertAffineTransform(m)
            out = []
            for b in found:
                pts = np.array(_quad_of(b), dtype=np.float32).reshape(-1, 1, 2)
                back = cv2.transform(pts, inv).reshape(-1, 2)
                out.append((b, [(float(x), float(y)) for x, y in back]))
            return out
    return []


def read_codes(
    image: np.ndarray,
    fmt=None,
    roi: Roi | None = None,
    try_rotate: bool = True,
    try_invert: bool = False,
    any_angle: bool = False,
    evaluate_quality: bool = True,
    roi_mask: np.ndarray | None = None,
) -> list[CodeResult]:
    """Lê códigos na imagem/ROI, ignorando deteções fora da máscara se fornecida."""
    if zxingcpp is None:
        raise CodesUnavailable("Instala a biblioteca com:  pip install zxing-cpp")

    gray = _to_gray(image)
    ox = oy = 0
    if roi is not None:
        x, y, w, h = roi
        gray = gray[y : y + h, x : x + w]
        ox, oy = x, y
    if roi_mask is not None and (
        roi is None or roi_mask.shape != gray.shape
    ):
        raise ValueError("A máscara da ROI tem de corresponder à ROI fornecida.")
    if gray.size == 0:
        return []

    pairs = [(b, _quad_of(b)) for b in _decode(gray, fmt, try_rotate, try_invert)]

    if not pairs and max(gray.shape) < 900:  # 2.ª tentativa com ampliação
        big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        pairs = [
            (b, [(px / 2, py / 2) for px, py in _quad_of(b)])
            for b in _decode(big, fmt, try_rotate, try_invert)
        ]
    if not pairs and any_angle:
        pairs = _decode_at_angles(
            gray, fmt, try_invert, [15, -15, 30, -30, 45, -45, 60, -60, 75, -75]
        )

    if roi_mask is not None:
        valid_pairs = []
        for barcode, quad in pairs:
            center_x = round(sum(point[0] for point in quad) / len(quad))
            center_y = round(sum(point[1] for point in quad) / len(quad))
            if (
                0 <= center_x < roi_mask.shape[1]
                and 0 <= center_y < roi_mask.shape[0]
                and roi_mask[center_y, center_x] > 0
            ):
                valid_pairs.append((barcode, quad))
        pairs = valid_pairs

    results: list[CodeResult] = []
    for barcode, quad in pairs:
        kind = _quality_kind(barcode.format)
        quad_full = [(px + ox, py + oy) for px, py in quad]
        code = CodeResult(
            text=barcode.text,
            symbology=str(barcode.format),

            quad=quad_full,
            orientation=int(barcode.orientation),
            ec_level=str(barcode.ec_level or ""),
        )
        if evaluate_quality:
            gray_full = _to_gray(image)
            try:
                if kind == "linear":
                    code.quality = evaluate_linear(gray_full, quad_full)
                elif kind in ("datamatrix", "qr"):
                    code.quality = evaluate_matrix(gray_full, quad_full, kind)
                else:
                    code.quality = QualityReport(
                        "—", [], None,
                        ["Avaliação de qualidade não disponível para esta simbologia."],
                    )
            except (cv2.error, ValueError, IndexError):
                code.quality = QualityReport(
                    "—", [], None, ["Não foi possível avaliar a qualidade deste símbolo."]
                )
        results.append(code)
    return results


# =====================================================================
# Utilitários de geometria
# =====================================================================
def _dist(a: Point, b: Point) -> float:
    """Distância euclidiana entre dois pontos."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _warp(gray: np.ndarray, src: list[Point], width: int, height: int,
          interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Retifica o quadrilátero `src` (TL, TR, BR, BL) para um retângulo."""
    dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    m = cv2.getPerspectiveTransform(np.float32(src), dst)
    return cv2.warpPerspective(
        gray, m, (width, height), flags=interp, borderMode=cv2.BORDER_REPLICATE
    )


def _step_grade(value: float, limits: list[float], descending: bool = True) -> int:
    """Converte um valor em grau 4..0 usando 4 limites (A, B, C, D).
    descending=True: maior é melhor (>= limite); False: menor é melhor (<= limite)."""
    for grade, limit in zip((4, 3, 2, 1), limits):
        if (value >= limit) if descending else (value <= limit):
            return grade
    return 0


# Tabelas (ISO/IEC 15415 e 15416)
SC_LIMITS = [70.0, 55.0, 40.0, 20.0]             # % de refletância
MOD_1D_LIMITS = [0.70, 0.60, 0.50, 0.40]
DEFECT_LIMITS = [0.15, 0.20, 0.25, 0.30]
MOD_2D_LIMITS = [0.50, 0.40, 0.30, 0.20]
AN_LIMITS = [0.06, 0.08, 0.10, 0.12]
GNU_LIMITS = [0.38, 0.50, 0.63, 0.75]
FPD_LIMITS = [0.0, 0.04, 0.08, 0.12]             # fração de módulos fixos danificados (indicativo)


# =====================================================================
# Qualidade - códigos lineares (ISO/IEC 15416)
# =====================================================================
N_SCANS = 10


def _scan_metrics(profile: np.ndarray) -> dict | None:
    """Parâmetros ISO 15416 de UM perfil de refletância (0-255 -> 0-100 %)."""
    p = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (5, 1), 0.7).ravel()
    p = p / 255.0 * 100.0
    rmax, rmin = float(p.max()), float(p.min())
    sc = rmax - rmin
    if sc < 5:
        return None
    gt = (rmax + rmin) / 2
    above = p > gt
    idx = np.flatnonzero(above[1:] != above[:-1])
    if len(idx) < 4:
        return None
    cross = idx + (gt - p[idx]) / (p[idx + 1] - p[idx])

    peaks_valleys = []   # (é_claro, valor extremo)
    ern_max = 0.0
    for k in range(len(cross) - 1):
        a, b = cross[k], cross[k + 1]
        light = bool(above[idx[k] + 1])
        lo, hi = int(math.ceil(a)), int(math.floor(b))
        seg = p[lo : hi + 1] if hi >= lo else p[[min(len(p) - 1, int(round((a + b) / 2)))]]
        extreme = float(seg.max() if light else seg.min())
        peaks_valleys.append((light, extreme))
        # não-uniformidade: profundidade do maior "vale" (ou "pico") interior
        if len(seg) >= 3:
            mid = seg[1:-1]
            if light:
                inner = [v for j, v in enumerate(mid, 1) if v < seg[j - 1] and v <= seg[j + 1]]
                ern = extreme - min(inner) if inner else 0.0
            else:
                inner = [v for j, v in enumerate(mid, 1) if v > seg[j - 1] and v >= seg[j + 1]]
                ern = max(inner) - extreme if inner else 0.0
            ern_max = max(ern_max, float(ern))

    ecs = [abs(a[1] - b[1]) for a, b in zip(peaks_valleys, peaks_valleys[1:])]
    ec_min = min(ecs)
    bars = [v for light, v in peaks_valleys if not light]
    return {
        "sc": sc,
        "rmin": min(bars) if bars else rmin,
        "rmax": rmax,
        "ec_min": ec_min,
        "mod": ec_min / sc,
        "defects": ern_max / sc,
    }


def evaluate_linear(gray: np.ndarray, quad: list[Point]) -> QualityReport:
    """Avalia a qualidade de um código 1D (ISO/IEC 15416) a partir de várias
    linhas de leitura.
    """
    tl, tr, br, bl = quad
    width, height = _dist(tl, tr), _dist(tl, bl)
    notes = ["Decodabilidade (ISO/IEC 15416) não avaliada."]
    if width < 20 or height < 6:
        return QualityReport("ISO/IEC 15416", [], None, ["Símbolo demasiado pequeno para avaliar."])

    # alarga o retângulo para incluir um pouco de zona de silêncio (refletância máxima)
    u = ((tr[0] - tl[0]) / width, (tr[1] - tl[1]) / width)
    margin = max(8.0, 0.06 * width)
    src = [
        (tl[0] - u[0] * margin, tl[1] - u[1] * margin),
        (tr[0] + u[0] * margin, tr[1] + u[1] * margin),
        (br[0] + u[0] * margin, br[1] + u[1] * margin),
        (bl[0] - u[0] * margin, bl[1] - u[1] * margin),
    ]
    out_w, out_h = int(round(width + 2 * margin)), max(8, int(round(height)))
    rect = _warp(gray, src, out_w, out_h)

    scans = []
    for frac in np.linspace(0.1, 0.9, N_SCANS):
        r = int(round(frac * (out_h - 1)))
        band = rect[max(0, r - 1) : r + 2].astype(np.float32).mean(axis=0)
        metrics = _scan_metrics(band)
        if metrics is not None:
            scans.append(metrics)
    if len(scans) < 3:
        return QualityReport("ISO/IEC 15416", [], None, ["Contraste insuficiente para avaliar."] + notes)

    def grades(m: dict) -> dict[str, int]:
        return {
            "sc": _step_grade(m["sc"], SC_LIMITS),
            "rmin": 4 if m["rmin"] <= 0.5 * m["rmax"] else 0,
            "ec": 4 if m["ec_min"] >= 15 else 0,
            "mod": _step_grade(m["mod"], MOD_1D_LIMITS),
            "defects": _step_grade(m["defects"], DEFECT_LIMITS, descending=False),
        }

    per_scan = [grades(m) for m in scans]
    scan_grades = [min(4, *g.values()) for g in per_scan]   # 4 = decodificou
    overall = float(np.mean(scan_grades))
    mean = lambda key: float(np.mean([g[key] for g in per_scan]))  # noqa: E731
    avg = lambda key: float(np.mean([m[key] for m in scans]))      # noqa: E731

    params = [
        Param("Descodificação", "OK", 4),
        Param("Contraste do símbolo (SC)", f"{avg('sc'):.0f} %", mean("sc")),
        Param("Refletância mínima (Rmin)", f"{avg('rmin'):.0f} %  (Rmax {avg('rmax'):.0f} %)", mean("rmin")),
        Param("Contraste mín. de aresta (ECmin)", f"{avg('ec_min'):.0f} %", mean("ec")),
        Param("Modulação (MOD)", f"{avg('mod'):.2f}", mean("mod")),
        Param("Defeitos", f"{avg('defects'):.2f}", mean("defects")),
        Param("Decodabilidade", "n/a", None),
    ]
    notes.append(f"Média de {len(scans)} perfis de varrimento (grau = mínimo dos parâmetros, depois média).")
    return QualityReport("ISO/IEC 15416 (linear)", params, overall, notes)


# =====================================================================
# Qualidade - matrizes (ISO/IEC 15415 / ISO/IEC TR 29158)
# =====================================================================
MODULE_PX = 12  # píxeis por módulo na imagem retificada


def _valid_sizes(kind: str) -> list[int]:
    """Tamanhos de grelha válidos (em módulos) para o tipo de código 2D."""
    if kind == "datamatrix":
        return list(range(8, 145, 2))
    return list(range(21, 178, 4))


def _edge_profile(gray: np.ndarray, axis: int) -> np.ndarray:
    """Energia de arestas ao longo de um eixo (axis=1: colunas; 0: linhas)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    d = np.abs(np.diff(g, axis=axis))
    e = d.sum(axis=0 if axis == 1 else 1)
    return e / (float(e.mean()) + 1e-6)


def estimate_modules(gray: np.ndarray, axis: int, candidates: list[int]) -> int:
    """Nº de módulos ao longo de um eixo: escolhe o N cujas fronteiras ideais
    coincidem com picos de arestas e cujos pontos médios caem em zonas calmas."""
    e = _edge_profile(gray, axis)
    length = gray.shape[axis]
    best_n, best_score = candidates[0], -1e9
    for n in candidates:
        pitch = length / n
        if pitch < 2.5:
            continue
        b = np.clip(np.round(np.arange(1, n) * pitch).astype(int) - 1, 0, len(e) - 1)
        m = np.clip(np.round((np.arange(n) + 0.5) * pitch).astype(int) - 1, 0, len(e) - 1)
        # pequena tolerância nas fronteiras (±1 px)
        edge = np.maximum.reduce([e[np.clip(b + s, 0, len(e) - 1)] for s in (-1, 0, 1)]).mean()
        score = edge - e[m].mean()
        if score > best_score:
            best_n, best_score = n, score
    return best_n


def _expected_datamatrix(ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """(escuro_esperado, máscara de módulos fixos) - L sólido à esquerda/baixo,
    alternância no topo/direita."""
    dark = np.zeros((ny, nx), bool)
    fixed = np.zeros((ny, nx), bool)
    dark[:, 0] = True
    dark[-1, :] = True
    fixed[:, 0] = fixed[-1, :] = True
    for i in range(nx):
        dark[0, i] = i % 2 == 0
    for j in range(ny):
        dark[j, nx - 1] = (ny - 1 - j) % 2 == 0
    fixed[0, :] = fixed[:, -1] = True
    return dark, fixed


def _expected_qr(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Finders 7×7, separadores e linhas de sincronismo."""
    dark = np.zeros((n, n), bool)
    fixed = np.zeros((n, n), bool)
    finder = np.zeros((7, 7), bool)
    finder[0, :] = finder[-1, :] = finder[:, 0] = finder[:, -1] = True
    finder[2:5, 2:5] = True
    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):
        dark[r0 : r0 + 7, c0 : c0 + 7] = finder
        r1, r2 = max(0, r0 - 1), min(n, r0 + 8)
        c1, c2 = max(0, c0 - 1), min(n, c0 + 8)
        fixed[r1:r2, c1:c2] = True        # inclui o separador claro à volta
    for i in range(8, n - 8):             # timing
        dark[6, i] = dark[i, 6] = i % 2 == 0
        fixed[6, i] = fixed[i, 6] = True
    return dark, fixed


def _run_widths(profile: np.ndarray, gt: float) -> tuple[list[float], list[float]]:
    """Larguras (px) das corridas escuras e claras entre cruzamentos consecutivos."""
    above = profile > gt
    idx = np.flatnonzero(above[1:] != above[:-1])
    if len(idx) < 3:
        return [], []
    denom = profile[idx + 1] - profile[idx]
    denom[denom == 0] = 1e-6
    cross = idx + (gt - profile[idx]) / denom
    dark, light = [], []
    for k in range(len(cross) - 1):
        (light if above[idx[k] + 1] else dark).append(float(cross[k + 1] - cross[k]))
    return dark, light


def evaluate_matrix(gray: np.ndarray, quad: list[Point], kind: str) -> QualityReport:
    """Avalia a qualidade de um código 2D (ISO/IEC 15415): retifica a grelha e
    mede o contraste.
    """
    tl, tr, br, bl = quad
    wavg = (_dist(tl, tr) + _dist(bl, br)) / 2
    havg = (_dist(tl, bl) + _dist(tr, br)) / 2
    if min(wavg, havg) < 16:
        return QualityReport("ISO/IEC 15415", [], None, ["Símbolo demasiado pequeno para avaliar."])
    standard = "ISO/IEC 15415 (2D)"

    # 1) retificação preliminar e estimativa da grelha
    f = max(1.0, 300.0 / min(wavg, havg))
    pw, ph = int(min(wavg * f, 1200)), int(min(havg * f, 1200))
    pre = _warp(gray, quad, pw, ph, cv2.INTER_CUBIC)
    sizes = _valid_sizes(kind)
    nx = estimate_modules(pre, 1, sizes)
    ny = nx if kind == "qr" else estimate_modules(pre, 0, sizes)

    # 2) retificação final: MODULE_PX píxeis por módulo
    K = MODULE_PX
    rect = _warp(gray, quad, nx * K, ny * K, cv2.INTER_CUBIC).astype(np.float32)
    cells = rect.reshape(ny, K, nx, K)
    lo, hi = K // 4, K - K // 4
    R = cells[:, lo:hi, :, lo:hi].mean(axis=(1, 3)) / 255.0 * 100.0   # refletância por módulo

    # 3) contraste do símbolo e limiar global
    rmax, rmin = float(np.percentile(R, 98)), float(np.percentile(R, 2))
    sc = rmax - rmin
    if sc < 8:
        return QualityReport(standard, [], None, ["Contraste insuficiente para avaliar."])
    gt = (rmax + rmin) / 2
    dark_modules = R < gt

    # 4) padrão fixo: escolhe a rotação (0/90/180/270) que melhor coincide
    best = None
    for k in range(4):
        d = np.rot90(dark_modules, k)
        exp, fixed = (_expected_datamatrix(*d.shape) if kind == "datamatrix"
                      else _expected_qr(d.shape[0]))
        if kind == "qr" and d.shape[0] != d.shape[1]:
            continue
        wrong = int(np.count_nonzero((d != exp) & fixed))
        if best is None or wrong < best[0]:
            best = (wrong, k, int(fixed.sum()))
    wrong, rot, total_fixed = best
    fpd_frac = wrong / max(1, total_fixed)

    # 5) modulação por módulo (ISO 15415): MOD = 2|R - GT| / SC
    mod_modules = np.clip(2 * np.abs(R - gt) / sc, 0, 1)
    mod_value = float(np.percentile(mod_modules, 5))

    # 6) não-uniformidade axial (a partir do quadrilátero detetado)
    sx, sy = wavg / nx, havg / ny
    an = abs(sx - sy) / ((sx + sy) / 2)

    # 7) não-uniformidade da grelha: desvio dos picos de aresta à grelha ideal
    # Só se medem fronteiras com energia real no ponto ideal (as fracas apanhariam
    # o pico da vizinha); o desvio é o centróide local da energia de arestas.
    gnu = 0.0
    half = K // 2
    for axis, n in ((1, nx), (0, ny)):
        e = _edge_profile(rect, axis)
        ref = float(np.percentile(e, 90)) + 1e-6
        for j in range(1, n):
            center = j * K - 1
            lo, hi = center - half, center + half + 1
            if lo < 0 or hi > len(e) or e[center - 1 : center + 2].max() < 0.6 * ref:
                continue
            seg = e[lo:hi] - e[lo:hi].min()
            if seg.sum() > 0:
                offset = float(np.dot(np.arange(-half, half + 1), seg) / seg.sum())
                gnu = max(gnu, abs(offset) / K)

    # 8) crescimento de impressão a partir da faixa de sincronismo
    rect_rot = np.rot90(rect, rot)
    rx = rect_rot.shape[1] // K
    if kind == "datamatrix":
        row = rect_rot[int(0.35 * K) : int(0.65 * K), K : (rx - 1) * K]
    else:
        row = rect_rot[int(6.35 * K) : int(6.65 * K), 7 * K : (rx - 7) * K]
    pg_text, pg = "n/a", None
    if row.size:
        dw, lw = _run_widths(row.mean(axis=0), gt / 100.0 * 255.0)
        if len(dw) >= 2 and len(lw) >= 2:
            md, ml = float(np.mean(dw)), float(np.mean(lw))
            pg = (md - ml) / (md + ml)
            pg_text = f"{pg * 100:+.0f} %"

    grades = {
        "sc": _step_grade(sc, SC_LIMITS),
        "mod": _step_grade(mod_value, MOD_2D_LIMITS),
        "fpd": _step_grade(fpd_frac, FPD_LIMITS, descending=False),
        "an": _step_grade(an, AN_LIMITS, descending=False),
        "gnu": _step_grade(gnu, GNU_LIMITS, descending=False),
    }
    params = [
        Param("Descodificação", "OK", 4),
        Param("Contraste do símbolo (SC)", f"{sc:.0f} %", grades["sc"]),
        Param("Modulação (MOD)", f"{mod_value:.2f}", grades["mod"]),
        Param("Dano no padrão fixo (FPD)", f"{wrong}/{total_fixed} módulos", grades["fpd"]),
        Param("Não-uniformidade axial (AN)", f"{an:.3f}", grades["an"]),
        Param("Não-uniformidade da grelha (GNU)", f"{gnu:.2f} módulo", grades["gnu"]),
        Param("Correção de erros por usar (UEC)", "n/a", None),
        Param("Crescimento de impressão (PG)", pg_text, None),
        Param("Matriz estimada", f"{nx} × {ny} módulos", None),
    ]
    overall = float(min(4, *grades.values()))
    notes = [
        "Correção de erros por usar (UEC) não avaliada; o grau global usa os restantes parâmetros.",
        "PG é informativo: positivo = módulos escuros mais largos que o nominal.",
    ]
    return QualityReport(standard, params, overall, notes)
