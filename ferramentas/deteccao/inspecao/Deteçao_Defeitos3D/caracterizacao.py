"""Etapa 8 – Caracterização de cada região de defeito.

Cada região é medida em grandezas físicas, para a decisão ser tomada por
tolerância (etapa 9). NÃO se atribui um tipo ao defeito: só geometria.

Grandezas
---------
* **Área real** (mm²): soma das áreas dos píxeis corrigidas pela inclinação
  da superfície de referência, dA = dx·dy/cos θ.
* **Desvio máximo** (mm, com sinal): o valor de d de maior |d| na região;
  negativo = material a menos (profundidade), positivo = a mais (altura).
* **Volume** (mm³): soma de |d|·dA, com dA a área real de cada píxel (d é
  medido ao longo da normal, por isso multiplica a área da superfície e não
  a da sua projeção na grelha); separado em falta e excesso.
* **Forma**: comprimento e largura pela análise em componentes principais
  dos centros dos píxeis (mm), orientação, centro (mm).

Incerteza [GUM]
---------------
Desvio máximo: u² = σ² + u_ref² + u_reg² (ruído no ponto, incerteza da
superfície boa nesse ponto e incerteza do registo, independentes;
GUM 5.1.2 com coeficientes de sensibilidade 1). No modelo D, u_reg é a do
PRÓPRIO ponto: covariância da pose do ICP [CENSI] propagada pela derivada
do desvio, (p × n, n); soma-se a u_reg global da validação, se houver.
Volume: soma de n parcelas com ruído independente → u_V = √Σ (dA·σ)²
(= dA·σ·√n com dA e σ iguais), mais Σ dA·u_reg (o registo é sistemático para toda a região, r = 1, GUM 5.2.2).
Incerteza expandida U = k·u com k = 2 (GUM 6.2, ≈ 95 %).

[GUM] JCGM 100:2008, *Guide to the expression of uncertainty in measurement*.
[CENSI] A. Censi, «An accurate closed-form estimate of ICP's covariance»,
        ICRA 2007.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ferramentas.operacoes_de_imagem.contagem_de_blobs import BlobInfo
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import DeviationMap

COVERAGE_FACTOR = 2.0   # k da incerteza expandida (GUM 6.2)


@dataclass
class Defect:
    """Um defeito identificado (sem tipo), com as suas grandezas em mm."""

    index: int
    center_mm: tuple[float, float]     # (x, y) do centro da região
    peak_mm: tuple[float, float]       # (x, y) do ponto de maior |d|
    peak_px: tuple[int, int]           # (coluna, linha) desse ponto
    area_mm2: float                    # área real
    peak_deviation: float              # desvio máximo com sinal (mm)
    max_z: float                       # |z| máximo (em σ)
    volume_missing_mm3: float          # material em falta
    volume_excess_mm3: float           # material a mais
    length_mm: float
    width_mm: float
    angle_deg: float                   # orientação do comprimento (0–180°)
    pixels: int
    u_peak: float                      # incerteza-padrão do desvio máximo (mm)
    u_volume: float                    # incerteza-padrão do volume total (mm³)
    contour: np.ndarray                # contorno (píxeis) para desenhar
    zones: tuple[str, ...] = ()        # zonas da peça que a região toca

    @property
    def U_peak(self) -> float:
        """Incerteza expandida do desvio máximo (k = 2)."""
        return COVERAGE_FACTOR * self.u_peak

    @property
    def volume_mm3(self) -> float:
        return self.volume_missing_mm3 + self.volume_excess_mm3

    @property
    def side(self) -> str:
        """'falta' (abaixo da superfície boa) ou 'excesso' (acima)."""
        return "falta" if self.peak_deviation < 0 else "excesso"


def _shape(xs: np.ndarray, ys: np.ndarray, dx: float, dy: float) -> tuple[float, float, float]:
    """Comprimento, largura (mm) e orientação (graus) por componentes
    principais dos centros dos píxeis; soma-se o tamanho de um píxel."""
    if xs.size < 2:
        return dx, dy, 0.0
    points = np.column_stack((xs, ys))
    centered = points - points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(points))
    major = eigenvectors[:, 1]
    minor = eigenvectors[:, 0]
    along = centered @ major
    across = centered @ minor
    pixel = float(np.hypot(abs(major[0]) * dx, abs(major[1]) * dy))
    pixel_across = float(np.hypot(abs(minor[0]) * dx, abs(minor[1]) * dy))
    angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180.0)
    return float(np.ptp(along)) + pixel, float(np.ptp(across)) + pixel_across, angle


def characterize(
    deviation: DeviationMap,
    blobs: list[BlobInfo],
    registration_uncertainty: float = 0.0,
    zones: dict[str, np.ndarray] | None = None,
) -> list[Defect]:
    """Mede cada região (blob) do mapa de desvio. `registration_uncertainty`
    (mm) vem da validação do registo; `zones` = {nome: máscara}."""
    hm = deviation.height_map
    dx, dy = hm.dx, hm.dy
    pixel_area = dx * dy
    defects = []
    for number, blob in enumerate(blobs, start=1):
        ox, oy = blob.origin
        rows, cols = np.nonzero(blob.mask)
        rows = rows + oy
        cols = cols + ox
        d = deviation.d[rows, cols].astype(np.float64)
        finite = np.isfinite(d)
        if not finite.any():
            continue
        rows, cols, d = rows[finite], cols[finite], d[finite]
        peak = int(np.argmax(np.abs(d)))
        pr, pc = int(rows[peak]), int(cols[peak])
        sigma_peak = float(deviation.sigma[pr, pc])
        u_ref = float(deviation.reference_uncertainty[pr, pc])
        # Modelo D: u do registo NESTE ponto (covariância da pose do ICP
        # propagada pela normal [CENSI][GUM 5.1.2]); 0 nos modelos A/B.
        u_reg = (deviation.registration_u[rows, cols].astype(np.float64)
                 if deviation.registration_u is not None else np.zeros(d.size))
        u_peak = float(np.sqrt(sigma_peak**2 + u_ref**2 + u_reg[peak]**2
                               + registration_uncertainty**2))

        areas = pixel_area * deviation.area_factor[rows, cols].astype(np.float64)
        # Volume com a área real de cada píxel (d é ao longo da normal).
        missing = float(np.sum(np.where(d < 0, -d, 0.0) * areas))
        excess = float(np.sum(np.where(d > 0, d, 0.0) * areas))
        n = d.size
        sigma = deviation.sigma[rows, cols].astype(np.float64)
        # Ruído independente píxel a píxel: soma em quadratura. O erro do
        # registo é o mesmo em toda a região (correlação total): soma-se
        # linearmente píxel a píxel [GUM 5.2.2, r = 1].
        u_volume = float(np.hypot(np.sqrt(np.sum((areas * sigma) ** 2)),
                                  np.sum(areas * np.hypot(u_reg, registration_uncertainty))))

        xs, ys = cols * dx, rows * dy
        length, width, angle = _shape(xs, ys, dx, dy)
        touched = tuple(name for name, mask in (zones or {}).items()
                        if mask[rows, cols].any())
        defects.append(Defect(
            index=number,
            center_mm=(float(xs.mean()), float(ys.mean())),
            peak_mm=(pc * dx, pr * dy),
            peak_px=(pc, pr),
            area_mm2=float(areas.sum()),
            peak_deviation=float(d[peak]),
            max_z=float(np.max(deviation.z_combined[rows, cols])),
            volume_missing_mm3=missing,
            volume_excess_mm3=excess,
            length_mm=length,
            width_mm=width,
            angle_deg=angle,
            pixels=int(n),
            u_peak=u_peak,
            u_volume=u_volume,
            contour=blob.contour,
            zones=touched,
        ))
    defects.sort(key=lambda item: abs(item.peak_deviation), reverse=True)
    for number, defect in enumerate(defects, start=1):
        defect.index = number
    return defects
