"""Etapa 1–2 – Aquisição: da nuvem de pontos da câmara ao mapa de alturas.

Uma câmara 3D (luz estruturada, estéreo, ToF) entrega, por peça, uma imagem
RGB e uma NUVEM DE PONTOS X, Y, Z no referencial da câmara (a câmara na
origem, o eixo z a apontar para a cena), normalmente em ficheiro PLY. Os
pontos não estão numa grelha regular em mm: a câmara vê em perspetiva.

Conversão para o mapa de alturas (o que o resto do algoritmo usa):

1. **Base** (mesa, tapete): o plano dominante da nuvem, ajustado por
   mínimos quadrados robustos (``ajuste_plano.fit_plane``) com o RANSAC do
   programa para o valor inicial. A normal fica virada para a câmara.
2. **Altura** de cada ponto = distância assinada a esse plano (mm).
3. **Grelha regular** no plano da base (eixos u, v = projeção dos eixos X, Y
   da câmara; origem na projeção da câmara), passo dx × dy: a altura de cada
   célula é a média dos pontos que nela caem (projeção ortográfica). Células
   sem pontos = NaN. Os limites da grelha são múltiplos do passo, para a
   mesma cena dar sempre as mesmas células.
4. Pontos a menos de `min_height` mm da base saem (a base não é a peça; uma
   base real — espuma, borracha — nem sempre é plana).

Formato PLY [PLY]: cabeçalho de texto e vértices em ``ascii`` ou
``binary_little_endian``/``binary_big_endian``; lê-se o elemento ``vertex``
(x, y, z e, se houver, red, green, blue).

Imagem RGB ↔ nuvem
------------------
A câmara entrega a imagem RGB e a nuvem no MESMO referencial (o da câmara).
Com os parâmetros internos da câmara (modelo pinhole [HZ, 6.1]: distância
focal fx, fy e centro ótico cx, cy, em píxeis) cada ponto (X, Y, Z) cai no
píxel u = fx·X/Z + cx, v = fy·Y/Z + cy da imagem. Os parâmetros vêm da
calibração da câmara e ficam no cabeçalho do PLY, num comentário
``comment intrinsecos fx fy cx cy largura altura``. É assim que os defeitos
encontrados em 3D se desenham na imagem RGB: célula do mapa → pontos que
caíram nela → píxeis desses pontos.

Mapa de anomalia na imagem (passo de saída)
-------------------------------------------
``anomaly_image``: o |z| de cada célula passado para os píxeis da imagem RGB
(``grid_to_image``) e suavizado por um filtro gaussiano de σ = 4 píxeis, o
pós-processamento dos mapas de anomalia do PatchCore [PC] e do BTF [BTF].
O mapa projetado é «picado» (vários pontos no mesmo píxel, píxeis sem ponto
preenchidos pelo vizinho); a gaussiana torna cada defeito numa mancha
contínua. Serve só para mostrar e avaliar a localização (AUPRO): a
segmentação, as medidas e a decisão usam o z original da grelha.

Píxeis sem medição dentro da peça: onde falta material (um corte) o sensor
muitas vezes não mede nada, e esses píxeis ficariam a 0 (nos cortes do
teste, 29–67 % da máscara do defeito). Antes da gaussiana, os píxeis sem
ponto que ficam DENTRO do fecho morfológico [SERRA] da zona com pontos
(dilatação seguida de erosão, quadrado de 2·10 + 1 píxeis; operações do
programa) recebem o maior valor da vizinhança do mesmo tamanho. Fora do
fecho (fundo à volta da peça) nada muda.

[PLY] G. Turk, «The PLY Polygon File Format», Stanford University, 1994.
[HZ]  R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*,
      2.ª ed., Cambridge University Press, 2003, 6.1 (câmara pinhole).
[PC]  K. Roth et al., «Towards Total Recall in Industrial Anomaly Detection»
      (PatchCore), CVPR 2022 (mapa de anomalia suavizado, gaussiana σ = 4).
[BTF] E. Horwitz, Y. Hoshen, «Back to the Feature: Classical 3D Features are
      (Almost) All You Need for 3D Anomaly Detection», CVPRW 2023.
[SERRA] J. Serra, *Image Analysis and Mathematical Morphology*, Academic
      Press, 1982 (fecho = dilatação seguida de erosão).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import fit_plane
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.operacoes_de_imagem.dilatacao_erosao import (
    MORPH_DILATE, MORPH_ERODE, apply_morphology,
)
from ferramentas.tratamento_de_imagem.filtro_gaussiano import gaussian_filter

BASE_RANSAC_MM = 1.0          # inliers do RANSAC do plano da base
POINT_CLOUD_SUFFIXES = (".ply",)
ANOMALY_SIGMA_PX = 4.0        # gaussiana do mapa de anomalia na imagem [PC, BTF]
ANOMALY_CLOSE_PX = 10         # raio do fecho que preenche píxeis sem medição na peça [SERRA]
INTRINSICS_COMMENT = "intrinsecos"   # comment intrinsecos fx fy cx cy largura altura

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraIntrinsics:
    """Parâmetros internos da câmara (pinhole [HZ, 6.1]), em píxeis."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Píxel (u, v), em float, de cada ponto (X, Y, Z) do referencial da câmara."""
        z = points[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.fx * points[:, 0] / z + self.cx, self.fy * points[:, 1] / z + self.cy

    def comment(self) -> str:
        return (f"{INTRINSICS_COMMENT} {self.fx:.6f} {self.fy:.6f} {self.cx:.6f} "
                f"{self.cy:.6f} {self.width} {self.height}")


def _ply_header(data: bytes, path) -> tuple[str, list, list[str], int]:
    """Formato, elementos, comentários e início dos dados de um PLY."""
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError(f"{path} não é um ficheiro PLY.")
    body_start = data.index(b"\n", end) + 1
    header = data[:end].decode("ascii", errors="replace").splitlines()
    fmt, elements, comments, current = "ascii", [], [], None
    for line in header:
        words = line.split()
        if not words:
            continue
        if words[0] == "comment":
            comments.append(line.strip()[len("comment"):].strip())
        elif words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            current = [words[1], int(words[2]), []]
            elements.append(current)
        elif words[0] == "property" and current is not None:
            if words[1] == "list":
                current[2].append((words[-1], None))       # listas (faces): não usadas
            else:
                current[2].append((words[2], _PLY_TYPES[words[1]]))
    return fmt, elements, comments, body_start


def read_ply_comments(path: str | Path) -> list[str]:
    """Comentários do cabeçalho de um PLY (sem ler os vértices)."""
    with open(path, "rb") as file:
        head = file.read(65536)
    return _ply_header(head, path)[2]


def ply_intrinsics(path: str | Path) -> CameraIntrinsics | None:
    """Parâmetros da câmara gravados no PLY (ou None se não os tiver)."""
    for comment in read_ply_comments(path):
        words = comment.split()
        if len(words) == 7 and words[0] == INTRINSICS_COMMENT:
            fx, fy, cx, cy = (float(w) for w in words[1:5])
            return CameraIntrinsics(fx, fy, cx, cy, int(words[5]), int(words[6]))
    return None


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Pontos (N × 3, unidades do ficheiro) e cores (N × 3 RGB uint8 ou
    None) do elemento ``vertex`` de um ficheiro PLY."""
    data = Path(path).read_bytes()
    fmt, elements, _comments, body_start = _ply_header(data, path)
    if not elements or elements[0][0] != "vertex":
        raise ValueError(f"{path}: o PLY não começa pelos vértices.")
    _name, count, properties = elements[0]
    if any(t is None for _n, t in properties):
        raise ValueError(f"{path}: propriedades em lista nos vértices não são suportadas.")
    names = [n for n, _t in properties]
    if fmt == "ascii":
        rows = data[body_start:].decode("ascii").split("\n")[:count]
        table = np.array([r.split()[:len(names)] for r in rows], dtype=np.float64)
        columns = {n: table[:, i] for i, n in enumerate(names)}
    else:
        order = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(n, order + t) for n, t in properties])
        columns = np.frombuffer(data, dtype=dtype, count=count, offset=body_start)
    points = np.column_stack([np.asarray(columns[a], np.float64) for a in ("x", "y", "z")])
    colors = None
    if all(c in names for c in ("red", "green", "blue")):
        colors = np.column_stack([np.asarray(columns[c]) for c in ("red", "green", "blue")]
                                 ).astype(np.uint8)
    finite = np.isfinite(points).all(axis=1)
    return points[finite], None if colors is None else colors[finite]


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None,
              comments: tuple[str, ...] = ()) -> Path:
    """Grava pontos (e cores RGB uint8) em PLY binário (little endian)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertices = np.empty(len(points), dtype=fields)
    for i, axis in enumerate("xyz"):
        vertices[axis] = points[:, i]
    if colors is not None:
        for i, channel in enumerate(("red", "green", "blue")):
            vertices[channel] = colors[:, i]
    lines = ["ply", "format binary_little_endian 1.0", *[f"comment {c}" for c in comments],
             f"element vertex {len(points)}", "property float x", "property float y",
             "property float z"]
    if colors is not None:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    lines.append("end_header")
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + vertices.tobytes())
    return path


# ---------------------------------------------------------------------------
# Nuvem → mapa de alturas
# ---------------------------------------------------------------------------
def point_cloud_to_height_map(points: np.ndarray, dx: float, dy: float,
                              min_height: float = 0.0, source: str = "",
                              colors: np.ndarray | None = None,
                              plane=None, keep: np.ndarray | None = None) -> HeightMap:
    """Mapa de alturas (mm, acima da base) de uma nuvem em mm no referencial
    da câmara (ver o cabeçalho do módulo). Com `colors` (N × 3 RGB), guarda
    também a cor média de cada célula (para ver a nuvem com as cores reais).

    `min_height` retira cada PONTO a menos disso da base antes da média da
    célula: a câmara vê a peça de lado, e os pontos da base (mesa, tapete)
    visíveis ao lado dela caem nas mesmas células da aresta da peça; com a
    média de todos, a altura dessas células ficava entre a base e a peça.

    Com o pré-processamento na nuvem (``preprocessamento_nuvem``): `plane` =
    plano da base já ajustado (senão é ajustado aqui) e `keep` = máscara dos
    pontos que ficam (os outros não entram na média, mas continuam ligados
    aos seus píxeis da imagem RGB). Sem eles, o comportamento é o de sempre."""
    points = np.asarray(points, np.float64)
    if len(points) < 100:
        raise ValueError("A nuvem tem pontos a menos.")
    if plane is None:
        plane = fit_plane(points, robust=True, ransac_threshold=BASE_RANSAC_MM)
    normal = np.asarray(plane.normal, float)
    center = np.asarray(plane.center, float)
    if normal @ (-center) < 0:              # virada para a câmara (origem)
        normal = -normal
    e1 = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    # Origem da grelha: projeção da câmara no plano (fixa para a mesma cena).
    origin = (center @ normal) * normal      # projeção da câmara (0, 0, 0) no plano
    rel = points - origin
    u, v, h = rel @ e1, rel @ e2, rel @ normal
    u0 = np.floor(u.min() / dx) * dx
    v0 = np.floor(v.min() / dy) * dy
    cols = int(np.floor((u.max() - u0) / dx)) + 1
    rows = int(np.floor((v.max() - v0) / dy)) + 1
    c = np.clip(((u - u0) / dx).astype(np.int64), 0, cols - 1)
    r = np.clip(((v - v0) / dy).astype(np.int64), 0, rows - 1)
    cell = r * cols + c
    # A altura mínima retira cada PONTO antes da média da célula (ver acima).
    kept = h >= min_height if min_height > 0 else np.ones(len(h), bool)
    if keep is not None:
        kept &= np.asarray(keep, bool)
    total = np.bincount(cell[kept], weights=h[kept], minlength=rows * cols)
    count = np.bincount(cell[kept], minlength=rows * cols)
    z = np.full(rows * cols, np.nan)
    z[count > 0] = total[count > 0] / count[count > 0]
    metadata = {
        "ficheiro": source,
        # A base fica em z = 0 no mapa (para medir alturas acima dela).
        "base": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "ruido_base": float(plane.sigma),
        "origem_mm": (float(u0), float(v0)),
        # Célula (índice linear no mapa) de cada ponto da nuvem dada e se o
        # ponto entrou no mapa (False = retirado pela altura mínima).
        "celula_pontos": cell,
        "ponto_no_mapa": kept,
    }
    if colors is not None and len(colors) == len(points):
        mean = np.zeros((rows * cols, 3), np.float64)
        for channel in range(3):
            mean[:, channel] = np.bincount(cell[kept],
                                           weights=colors[kept, channel].astype(np.float64),
                                           minlength=rows * cols)
        mean[count > 0] /= count[count > 0, None]
        metadata["cor_celulas"] = mean.reshape(rows, cols, 3).astype(np.uint8)
    return HeightMap(z.reshape(rows, cols).astype(np.float32), dx, dy, metadata)


def read_point_cloud_height_map(path: str | Path, dx: float, dy: float,
                                min_height: float = 0.0, scale: float = 1.0) -> HeightMap:
    """Lê uma nuvem (PLY) e converte-a em mapa de alturas. `scale` converte
    as unidades do ficheiro para mm (ex.: 1000 se estiver em metros)."""
    points, colors = read_ply(path)
    height_map = point_cloud_to_height_map(points * scale, dx, dy, min_height, str(path),
                                           colors)
    camera = ply_intrinsics(path)
    if camera is not None:
        u, v = camera.project(points)
        height_map.metadata["camara"] = camera
        height_map.metadata["pixel_pontos"] = (np.round(u), np.round(v))
    return height_map


def _points_in_map(height_map: HeightMap, count: int) -> np.ndarray:
    """Pontos que entraram no mapa: os retirados pela altura mínima (base ao
    lado da peça, na mesma célula da aresta) não levam o valor da célula para
    o seu píxel — senão o defeito da aresta era também desenhado na base."""
    kept = height_map.metadata.get("ponto_no_mapa")
    return np.ones(count, bool) if kept is None else np.asarray(kept, bool)


def grid_to_image(height_map: HeightMap, grid: np.ndarray, fill_px: int = 3) -> np.ndarray | None:
    """Valores de uma grelha do mapa (ex.: |z| do desvio) nos píxeis da
    imagem RGB da câmara: cada ponto leva o valor da sua célula para o seu
    píxel (o maior, se caírem vários no mesmo); os píxeis sem ponto ficam com
    o maior dos vizinhos (dilatação do programa, `fill_px`). Fora da peça: 0.
    None se a nuvem não trouxe os parâmetros da câmara."""
    camera = height_map.metadata.get("camara")
    cells = height_map.metadata.get("celula_pontos")
    pixels = height_map.metadata.get("pixel_pontos")
    if camera is None or cells is None or pixels is None:
        return None
    u, v = pixels
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < camera.width)         & (v >= 0) & (v < camera.height)
    inside &= _points_in_map(height_map, len(u))
    values = np.nan_to_num(np.asarray(grid, np.float64).ravel()[cells[inside]], nan=0.0)
    image = np.zeros((camera.height, camera.width), np.float32)
    np.maximum.at(image, (v[inside].astype(np.int64), u[inside].astype(np.int64)),
                  values.astype(np.float32))
    if fill_px > 1:
        filled = apply_morphology(cv2.merge([image] * 3), MORPH_DILATE, fill_px, 1)[..., 0]
        image = np.where(image > 0, image, filled)
    return image


def _fill_inside_part(height_map: HeightMap, image: np.ndarray, close_px: int) -> np.ndarray:
    """Píxeis sem ponto dentro do fecho [SERRA] da zona com pontos (quadrado
    de 2·`close_px` + 1) → maior valor da vizinhança do mesmo tamanho."""
    covered = grid_to_image(height_map, np.ones(height_map.shape, np.float64)) > 0
    size = 2 * int(close_px) + 1
    mask = cv2.merge([covered.astype(np.float32)] * 3)
    mask = apply_morphology(mask, MORPH_DILATE, size, 1)
    closed = apply_morphology(mask, MORPH_ERODE, size, 1)[..., 0] > 0.5
    spread = apply_morphology(cv2.merge([image] * 3), MORPH_DILATE, size, 1)[..., 0]
    return np.where(closed & ~covered, spread, image)


def anomaly_image(height_map: HeightMap, grid: np.ndarray, sigma_px: float = ANOMALY_SIGMA_PX,
                  close_px: int = ANOMALY_CLOSE_PX) -> np.ndarray | None:
    """Mapa de anomalia na imagem RGB (passo de saída): ``grid_to_image`` do
    |z|, píxeis sem medição dentro da peça preenchidos pelo fecho de
    `close_px` píxeis [SERRA] e filtro gaussiano do programa com σ =
    `sigma_px` píxeis [PC, BTF] (máscara de 2·⌈4σ⌉ + 1 píxeis). Só para
    visualização e AUPRO; não entra na segmentação nem na decisão. None sem
    os parâmetros da câmara."""
    image = grid_to_image(height_map, grid)
    if image is not None and close_px > 0:
        image = _fill_inside_part(height_map, image, close_px)
    if image is None or sigma_px <= 0:
        return image
    size = 2 * int(np.ceil(4.0 * sigma_px)) + 1
    return gaussian_filter(image, size, sigma_px)


def grid_labels_on_image(height_map: HeightMap, labels: np.ndarray,
                         close_px: int = 5) -> np.ndarray | None:
    """Etiquetas do mapa (0 = fundo, 1..n = defeito n) passadas para os
    píxeis da imagem RGB da câmara: cada ponto da nuvem leva a etiqueta da
    sua célula para o seu píxel; um fecho (dilatação + erosão do programa)
    tapa os píxeis sem ponto. None se a nuvem não trouxe os parâmetros da
    câmara."""
    camera = height_map.metadata.get("camara")
    cells = height_map.metadata.get("celula_pontos")
    pixels = height_map.metadata.get("pixel_pontos")
    if camera is None or cells is None or pixels is None:
        return None
    u, v = pixels
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < camera.width) \
        & (v >= 0) & (v < camera.height)
    inside &= _points_in_map(height_map, len(u))
    point_labels = labels.ravel()[cells[inside]]
    hit = point_labels > 0
    image = np.zeros((camera.height, camera.width), np.int32)
    image[v[inside][hit].astype(np.int64), u[inside][hit].astype(np.int64)] = point_labels[hit]
    filled = np.zeros_like(image)
    for label in range(1, int(labels.max(initial=0)) + 1):
        mask = cv2.cvtColor((image == label).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        if not mask.any():
            continue
        mask = apply_morphology(mask, MORPH_DILATE, close_px, 1)
        mask = apply_morphology(mask, MORPH_ERODE, close_px, 1)
        filled[(mask[..., 0] > 0) & (filled == 0)] = label
    return filled
