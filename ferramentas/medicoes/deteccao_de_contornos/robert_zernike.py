"""Deteção de arestas subpíxel Roberts-Zernike, estritamente como em:

X. Xie, S. Ge, M. Xie, F. Hu, N. Jiang, «An improved industrial sub-pixel
edge detection algorithm based on coarse and precise location», J. Ambient
Intell. Humaniz. Comput. 11 (2020) 2061–2070.

Passos do artigo (secção 4.2, figura 5):
1. Localização grossa: Roberts melhorado (eq. 4–8); um píxel é candidato se
   R(i, j) > τ_R, com τ_R escolhido pelo utilizador («properly selected»).
2. Momentos de Zernike A00, A11, A20 nos candidatos, com as máscaras 7×7
   das tabelas 1–4.
3. φ pela eq. 12; l, k, h pelas eq. 16–18.
4. Limiar τ do salto k pelo método de Otsu sobre |k| (eq. 21–27).
5. Ponto de aresta se k ≥ τ e l ≤ δ (δ = 1/√2 no artigo); posição subpíxel
   pela eq. 20, com N = 7.

A saída são os pontos subpíxel soltos (e a normal (cos φ, sin φ) de cada
um). Ligar os pontos em contornos e ajustar primitivas é feito a seguir
(``ajuste_e_medicao``).
"""

from dataclasses import dataclass, field
import cv2
import numpy as np

# -------------------------------------------------------------------------
# PASSO 1: Definição das Máscaras e Operadores (Seções 2.2 e 5 do Artigo)
# -------------------------------------------------------------------------

TEMPLATE_SIZE = 7

# Operadores de Convolução do Roberts Melhorado -> Secção 2.2, Equações (4)-(7)
_ROBERTS_KERNELS = (
    np.array([[0, 0, 0], [1, 0, -1], [0, 0, 0]], dtype=np.float32),    # fx: eq. (4)
    np.array([[0, 1, 0], [0, 0, 0], [0, -1, 0]], dtype=np.float32),    # fy: eq. (5)
    np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.float32),    # f45: eq. (6)
    np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.float32),    # f135: eq. (7)
)

# Máscaras dos Momentos de Zernike (7x7) -> Secção 5, Tabelas 1, 2, 3 e 4
_M00 = np.array([
    [0, 0.0287, 0.0686, 0.0807, 0.0686, 0.0287, 0],
    [0.0287, 0.0815, 0.0816, 0.0816, 0.0816, 0.0815, 0.0287],
    [0.0686, 0.0816, 0.0816, 0.0816, 0.0816, 0.0816, 0.0686],
    [0.0807, 0.0816, 0.0816, 0.0816, 0.0816, 0.0816, 0.0807],
    [0.0686, 0.0816, 0.0816, 0.0816, 0.0816, 0.0816, 0.0686],
    [0.0287, 0.0815, 0.0816, 0.0816, 0.0816, 0.0815, 0.0287],
    [0, 0.0287, 0.0686, 0.0807, 0.0686, 0.0287, 0]
], dtype=np.float64)

_M11_REAL = np.array([
    [0, -0.015, -0.019, 0, 0.019, 0.015, 0],
    [-0.0224, -0.0466, -0.0233, 0, 0.0233, 0.0466, 0.0224],
    [-0.0573, -0.0466, -0.0233, 0, 0.0233, 0.0466, 0.0573],
    [-0.069, -0.0466, -0.0233, 0, 0.0233, 0.0466, 0.069],
    [-0.0573, -0.0466, -0.0233, 0, 0.0233, 0.0466, 0.0573],
    [-0.0224, -0.0466, -0.0233, 0, 0.0233, 0.0466, 0.0224],
    [0, -0.015, -0.019, 0, 0.019, 0.015, 0]
], dtype=np.float64)

_M11_IMAG = np.array([
    [0, -0.0224, -0.0573, -0.069, -0.0573, -0.0224, 0],
    [-0.015, -0.0466, -0.0466, -0.0466, -0.0466, -0.0466, -0.015],
    [-0.019, -0.0233, -0.0233, -0.0233, -0.0233, -0.0233, -0.019],
    [0, 0, 0, 0, 0, 0, 0],
    [0.019, 0.0233, 0.0233, 0.0233, 0.0233, 0.0233, 0.019],
    [0.015, 0.0466, 0.0466, 0.0466, 0.0466, 0.0466, 0.015],
    [0, 0.0224, 0.0573, 0.069, 0.0573, 0.0224, 0]
], dtype=np.float64)

_M20 = np.array([
    [0, 0.0225, 0.0394, 0.0396, 0.0394, 0.0225, 0],
    [0.0225, 0.0271, -0.0128, -0.0261, -0.0128, 0.0271, 0.0225],
    [0.0398, -0.0128, -0.0528, -0.0661, -0.0528, -0.0128, 0.0394],
    [0.0396, -0.0261, -0.0661, -0.0794, -0.0661, -0.0261, 0.0396],
    [0.0394, -0.0128, -0.0528, -0.0661, -0.0528, -0.0128, 0.0394],
    [0.0225, 0.0271, -0.0128, -0.0261, -0.0128, 0.0271, 0.0225],
    [0, 0.0225, 0.0394, 0.0396, 0.0394, 0.0225, 0]
], dtype=np.float64)


@dataclass
class SubpixelResult:
    """Resultado do Roberts-Zernike: mapa de bordas e pontos sub-píxel (com
    a normal à aresta, de ângulo φ, e a força |k| de cada um)."""
    edge_map: np.ndarray
    points: np.ndarray
    estimated_background: np.ndarray
    roberts_candidates: int
    tau: float
    normals: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


def roberts_magnitude(gray: np.ndarray) -> np.ndarray:
    """Calcula a amplitude do gradiente usando o operador de Roberts melhorado."""
    image = gray.astype(np.float32)
    total_sq = np.zeros_like(image)
    for kernel in _ROBERTS_KERNELS:
        diff = cv2.filter2D(image, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
        total_sq += diff ** 2
    return np.sqrt(total_sq)


def _zernike_moments(gray: np.ndarray):
    """Convolução das máscaras de Zernike para obter A00, A11, A20 e phi."""
    image = gray.astype(np.float64)
    opts = {"ddepth": cv2.CV_64F, "borderType": cv2.BORDER_REPLICATE}
    
    a00 = cv2.filter2D(image, kernel=_M00, **opts)
    a11_re = cv2.filter2D(image, kernel=_M11_REAL, **opts)
    a11_im = cv2.filter2D(image, kernel=_M11_IMAG, **opts)
    a20 = cv2.filter2D(image, kernel=_M20, **opts)
    
    phi = np.arctan2(a11_im, a11_re)
    a11_rot = np.hypot(a11_re, a11_im)
    return a00, a20, a11_rot, phi


def detect_subpixel_edges(
    gray: np.ndarray,
    *,
    roberts_threshold: float = 60.0,
    delta: float = 0.7071
) -> SubpixelResult:
    """Deteção subpíxel completa (secção 4.2 do artigo).

    `roberts_threshold`: τ_R da localização grossa (R > τ_R);
    `delta`: δ do critério l ≤ δ (1/√2 no artigo)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        
    height, width = gray.shape
    edge_map = np.zeros((height, width), np.uint8)
    empty_pts = np.empty((0, 2), np.float64)
    empty_bg = np.empty(0, np.float64)

    # 1. Localização Grossa (Roberts Melhorado)
    roberts = roberts_magnitude(gray)
    
    # Candidatos: R(i, j) > τ_R (secção 2.1).
    candidates = roberts > roberts_threshold
    count = int(candidates.sum())
    if count == 0:
        return SubpixelResult(edge_map, empty_pts, empty_bg, 0, 0.0)

    # 2. Momentos de Zernike nos Candidatos
    a00_map, a20_map, a11_map, phi_map = _zernike_moments(gray)
    ys, xs = np.nonzero(candidates)
    
    a00 = a00_map[ys, xs]
    a20 = a20_map[ys, xs]
    a11 = a11_map[ys, xs]
    phi = phi_map[ys, xs]

    # 3. Resolução dos Parâmetros l, k, h
    valid = a11 > 1e-6
    l = np.where(valid, a20 / np.where(valid, a11, 1.0), 2.0)
    
    valid &= np.abs(l) <= min(delta, 0.999)
    if not valid.any():
        return SubpixelResult(edge_map, empty_pts, empty_bg, count, 0.0)
        
    l_safe = np.clip(l, -0.999, 0.999)
    k = 3.0 * a11 / (2.0 * (1.0 - l_safe ** 2) ** 1.5)
    
    h = (
        a00 - (k * np.pi / 2.0)
        + (k * np.arcsin(l_safe))
        + (k * l_safe * np.sqrt(1.0 - l_safe ** 2))
    ) / np.pi

    # --- SEGUNDA LIMIARIZAÇÃO DE OTSU (Artigo: Limiar tau sobre o salto k) ---
    k_values = np.abs(k[valid])
    k_max = float(k_values.max())
    scaled_k = np.clip(k_values / max(k_max, 1e-9) * 255.0, 0, 255).astype(np.uint8)
    
    otsu_val, _ = cv2.threshold(scaled_k.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tau = float(otsu_val) / 255.0 * k_max

    # 4. Critério Final e Coordenadas Sub-Píxel
    keep = valid & (np.abs(k) >= tau) & (np.abs(l) <= delta)
    if not keep.any():
        return SubpixelResult(edge_map, empty_pts, empty_bg, count, tau)

    half_n = TEMPLATE_SIZE / 2.0
    sub_x = xs[keep] + half_n * l[keep] * np.cos(phi[keep])
    sub_y = ys[keep] + half_n * l[keep] * np.sin(phi[keep])

    px = np.clip(np.floor(sub_x + 0.5).astype(int), 0, width - 1)
    py = np.clip(np.floor(sub_y + 0.5).astype(int), 0, height - 1)
    edge_map[py, px] = 255

    return SubpixelResult(
        edge_map=edge_map,
        points=np.column_stack([sub_x, sub_y]),
        estimated_background=h[keep],
        roberts_candidates=count,
        tau=tau,
        normals=np.column_stack([np.cos(phi[keep]), np.sin(phi[keep])]),
    )