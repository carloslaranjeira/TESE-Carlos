"""Deteção de arestas subpíxel Canny-Steger, estritamente como em:

W. Cheng, F. Gao, Y. Li, H. Zhang, W. Li, K. Wu, «A machine vision-based
dimension measurement method of shaft parts with sub-pixel edge», Meas.
Sci. Technol. 36 (2025) 055026, secção 4.

Passos do artigo:
1. Pré-processamento (4.1): fecho morfológico e filtro bilateral (eq. 2–3).
2. Arestas ao nível do píxel (4.2): Canny — suavização gaussiana, gradiente
   de Sobel (eq. 4), supressão de não-máximos e duplo limiar com
   Th2 = Otsu(src) e 2·Th1 = Th2 (eq. 5). Opcional: só as arestas a menos do
   raio interior r do suporte do centro da imagem (eq. 6).
3. Steger subpíxel (4.3) só nos píxeis do Canny: Hessiana (eq. 7) com os
   operadores da figura 8; a normal e é o vetor próprio do maior valor
   próprio em módulo; t pela eq. 9; ponto subpíxel pela eq. 10, aceite só
   se (t·ex, t·ey) ∈ [−½, ½] × [−½, ½].

A saída são os pontos subpíxel soltos (e a normal e de cada um, calculada no
passo 3). Ligar os pontos em contornos e ajustar primitivas já não é
deteção: é feito a seguir (``ajuste_e_medicao``).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Operadores da figura 8 do artigo. Como na figura, aplicados por correlação
# (o píxel (x0+1, y0) multiplica o coeficiente da direita). As divisões
# (6, 3, 4) só convertem a resposta de cada operador na derivada
# correspondente (ex.: [-1 0 1] em 3 linhas = 6·∂f/∂x): sem elas a Hessiana
# teria escalas diferentes em cada termo e a normal e sairia errada.
# ---------------------------------------------------------------------------
_DERIVATIVE_X = np.array(
    [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32
)
_DERIVATIVE_Y = _DERIVATIVE_X.T.copy()
_DERIVATIVE_XX = np.array(
    [[1, -2, 1], [1, -2, 1], [1, -2, 1]], dtype=np.float32
)
_DERIVATIVE_YY = _DERIVATIVE_XX.T.copy()
_DERIVATIVE_XY = np.array(
    [[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=np.float32
)

# Imagem a que se aplica o passo 3. O artigo escreve f(x, y) (eq. 7–9);
# numa aresta (degrau) o extremo da intensidade ao longo da normal não está
# na aresta, por isso aplica-se à amplitude do gradiente G (eq. 4), cujo
# máximo É a aresta (Steger, 1998). "image" = leitura literal do artigo.
STEGER_INPUT = "gradient"


@dataclass
class StegerResult:
    """Resultado do Canny-Steger: mapa de bordas e pontos subpíxel (com a
    normal e de cada ponto, do passo 3)."""
    edge_map: np.ndarray
    points: np.ndarray
    edge_pixels: int
    low_threshold: float
    high_threshold: float
    normals: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


def _preprocess(gray: np.ndarray) -> np.ndarray:
    """Passo 1 (secção 4.1): fecho morfológico e filtro bilateral (eq. 2–3).
    O artigo não indica os tamanhos: elemento 3×3, janela 5, σ = 25."""
    closed = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    return cv2.bilateralFilter(closed, d=5, sigmaColor=25, sigmaSpace=25)


def _canny_edges(gray: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Passo 2 (secção 4.2): Canny com limiares adaptativos (eq. 5):
    Th2 = Otsu(src), Th1 = Th2/2. Gradiente de Sobel com G = √(Gx² + Gy²)
    (eq. 4)."""
    otsu_threshold, _ = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    high_threshold = float(otsu_threshold)
    low_threshold = high_threshold / 2.0  # 2·Th1 = Th2 (eq. 5)

    smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(
        smoothed,
        threshold1=low_threshold,
        threshold2=high_threshold,
        apertureSize=3,
        L2gradient=True,
    )
    return edges, low_threshold, high_threshold


def _subpixel_points(image: np.ndarray, edge_map: np.ndarray):
    """Passo 3 (secção 4.3): Steger nos píxeis do Canny.

    Devolve (pontos subpíxel (x, y), normais e). Os píxeis cujo ponto não
    cumpre (t·ex, t·ey) ∈ [−½, ½]² não dão ponto (eq. 10)."""
    ys, xs = np.nonzero(edge_map)
    interior = (
        (xs > 0)
        & (xs < image.shape[1] - 1)
        & (ys > 0)
        & (ys < image.shape[0] - 1)
    )
    ys, xs = ys[interior], xs[interior]
    if not len(xs):
        return np.empty((0, 2)), np.empty((0, 2))

    windows = np.lib.stride_tricks.sliding_window_view(image, (3, 3))
    patches = windows[ys - 1, xs - 1].astype(np.float32)

    # Derivadas pelos operadores da figura 8.
    fx, fy, fxx, fxy, fyy = (
        np.einsum("nij,ij->n", patches, kernel) / scale
        for kernel, scale in (
            (_DERIVATIVE_X, 6.0),
            (_DERIVATIVE_Y, 6.0),
            (_DERIVATIVE_XX, 3.0),
            (_DERIVATIVE_XY, 4.0),
            (_DERIVATIVE_YY, 3.0),
        )
    )

    # Hessiana (eq. 7); normal e = vetor próprio do maior |valor próprio|.
    hessians = np.empty((len(xs), 2, 2), dtype=np.float32)
    hessians[:, 0, 0] = fxx
    hessians[:, 0, 1] = fxy
    hessians[:, 1, 0] = fxy
    hessians[:, 1, 1] = fyy
    eigenvalues, eigenvectors = np.linalg.eigh(hessians)
    normal_index = np.argmax(np.abs(eigenvalues), axis=1)
    indices = np.arange(len(xs))
    normals = eigenvectors[indices, :, normal_index]

    # t da eq. 9: t = −(ex·fx + ey·fy) / (ex²·fxx + 2·ex·ey·fxy + ey²·fyy).
    gradient = np.column_stack((fx, fy))
    curvature = np.einsum("ni,nij,nj->n", normals, hessians, normals)
    valid = np.abs(curvature) > 1e-6
    offset = np.zeros(len(xs), dtype=np.float32)
    offset[valid] = -np.einsum(
        "ni,ni->n", gradient[valid], normals[valid]
    ) / curvature[valid]

    # Eq. 10 com (t·ex, t·ey) ∈ [−½, ½] × [−½, ½].
    valid &= (
        (np.abs(offset * normals[:, 0]) <= 0.5)
        & (np.abs(offset * normals[:, 1]) <= 0.5)
    )
    points = np.column_stack((xs, ys)).astype(np.float64)
    points[:, 0] += offset * normals[:, 0]
    points[:, 1] += offset * normals[:, 1]
    return points[valid], normals[valid].astype(np.float64)


def detect_subpixel_edges(
    gray: np.ndarray,
    fixture_radius: float | None = None,
) -> StegerResult:
    """Canny-Steger completo (secção 4 do artigo)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Steger requer uma imagem uint8 em tons de cinzento.")
    if fixture_radius is not None and (
        not np.isfinite(fixture_radius) or fixture_radius <= 0
    ):
        raise ValueError("O raio interior do suporte tem de ser positivo.")

    filtered = _preprocess(gray)
    edge_map, low_threshold, high_threshold = _canny_edges(filtered)

    if fixture_radius is not None:
        # Eq. 6: só as arestas a menos de r do centro (x0, y0) da imagem.
        height, width = edge_map.shape
        center_x = (width - 1) / 2.0
        center_y = (height - 1) / 2.0
        y_coords, x_coords = np.ogrid[:height, :width]
        inside_fixture = (
            (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2
            < fixture_radius**2
        )
        edge_map = cv2.bitwise_and(
            edge_map, inside_fixture.astype(np.uint8) * 255
        )

    if STEGER_INPUT == "image":
        source = filtered.astype(np.float32)
    else:
        source = cv2.magnitude(
            cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(filtered, cv2.CV_32F, 0, 1, ksize=3),
        )
    points, normals = _subpixel_points(source, edge_map)
    canny_pixels = int(np.count_nonzero(edge_map))

    # Mapa dos pontos subpíxel (para mostrar e para recortar à ROI).
    edge_map = np.zeros_like(edge_map)
    if len(points):
        px = np.clip(np.floor(points[:, 0] + 0.5).astype(int), 0, gray.shape[1] - 1)
        py = np.clip(np.floor(points[:, 1] + 0.5).astype(int), 0, gray.shape[0] - 1)
        edge_map[py, px] = 255

    return StegerResult(
        edge_map=edge_map,
        points=points,
        edge_pixels=canny_pixels,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        normals=normals,
    )
