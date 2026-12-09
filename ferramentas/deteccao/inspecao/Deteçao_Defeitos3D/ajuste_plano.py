"""Ajuste robusto de um plano a pontos 3D por mínimos quadrados ortogonais.

Usado na etapa 5 (modelo nominal A: a superfície da peça é um plano) e na
etapa 4 (nivelar a peça em relação à referência).

Fundamentação
-------------
[MVAA]  C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
        Applications*, 2.ª ed., Wiley-VCH, 2018, secção 3.8.1: mínimos
        quadrados ortogonais (regressão total) e pesos IRLS de Huber e de
        Tukey com σ = mediana(|δ|)/0,6745. O livro apresenta-os para a reta
        no plano; para o plano no espaço o procedimento é o mesmo com mais
        uma dimensão — o plano passa no centro de massa (ponderado) e a sua
        normal é o vetor próprio do MENOR valor próprio da matriz de
        covariância [Ahn].
[Ahn]   S. J. Ahn, *Least Squares Orthogonal Distance Fitting of Curves and
        Surfaces in Space*, LNCS 3151, Springer, 2004 (ajuste ortogonal do
        plano: solução fechada pelos vetores próprios da covariância).
[HALCON] ``fit_primitives_object_model_3d`` com 'primitive_type' = 'plane'
        e 'fitting_algorithm' = 'least_squares_huber' / 'least_squares_tukey'.
[FB]    M. A. Fischler, R. C. Bolles, «Random Sample Consensus», *Comm. ACM*
        24(6), 1981: com `ransac_threshold`, o ajuste parte dos inliers do
        plano dominante (``fit_plane_ransac`` do programa) em vez de todos os
        pontos — útil quando os defeitos ou outras superfícies ocupam uma
        fração grande da região, onde o IRLS sozinho pode não convergir.

Os pesos robustos NÃO são reescritos aqui: chama-se ``_irls_weights`` do
módulo de mínimos quadrados do programa (Huber na 1.ª iteração, Tukey nas
seguintes, ClippingFactor = 2), com o mesmo número de iterações
(``ITERATIONS``). Assim um defeito (amolgadela, saliência) não puxa o plano.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares


# Iterações máximas do RANSAC (o número real é adaptativo, CONFIDENCE = 0,99).
RANSAC_ITERATIONS = 1000


@dataclass
class Plane:
    """Plano n·(p − c) = 0, com a normal unitária a apontar para +z (sensor)."""

    center: np.ndarray        # ponto do plano (centro de massa ponderado), mm
    normal: np.ndarray        # normal unitária (nz > 0)
    sigma: float              # desvio-padrão robusto dos resíduos (mm)
    inliers: int              # pontos com peso > 0 na última iteração
    count: int                # pontos usados no ajuste

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Distância ortogonal (com sinal) de cada ponto ao plano: positiva
        acima do plano (material a mais), negativa abaixo (material a menos)."""
        return (np.asarray(points, dtype=np.float64) - self.center) @ self.normal

    def height_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Altura z do plano nos pontos (x, y)."""
        nx, ny, nz = self.normal
        cx, cy, cz = self.center
        return cz - (nx * (x - cx) + ny * (y - cy)) / nz

    @property
    def tilt_degrees(self) -> float:
        """Inclinação do plano em relação ao plano XY do sensor (graus)."""
        return float(np.degrees(np.arccos(np.clip(abs(self.normal[2]), 0.0, 1.0))))

    @property
    def center_uncertainty(self) -> float:
        """Incerteza-padrão da altura do plano no seu centro: σ/√n (GUM,
        média de n leituras independentes). É a contribuição da referência
        para a incerteza da profundidade de um defeito."""
        return self.sigma / np.sqrt(max(self.inliers, 1))


def _weighted_plane(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plano de mínimos quadrados ortogonais com pesos [MVAA 3.8.1, Ahn]."""
    total = float(weights.sum())
    if total <= 0:
        weights = np.ones(len(points))
        total = float(len(points))
    center = (points * weights[:, None]).sum(axis=0) / total
    centered = points - center
    covariance = (centered * weights[:, None]).T @ centered / total
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, int(np.argmin(eigenvalues))]
    if normal[2] < 0:
        normal = -normal
    return center, normal / np.linalg.norm(normal)


def fit_plane(points: np.ndarray, robust: bool = True,
              ransac_threshold: float | None = None) -> Plane:
    """Plano ortogonal robusto (Huber → Tukey, como o ``fit_line`` do
    programa) aos pontos N × 3 (mm). `robust=False`: só mínimos quadrados."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("São precisos pelo menos 3 pontos válidos para ajustar um plano.")
    weights = np.ones(len(points))
    if ransac_threshold:
        from ferramentas.medicoes.ajuste_de_contorno.ransac import fit_plane_ransac

        found = fit_plane_ransac(points, iterations=RANSAC_ITERATIONS,
                                 threshold=ransac_threshold, min_inliers=3)
        if found is not None:
            weights = found[2].astype(np.float64)
    center, normal = _weighted_plane(points, weights)
    if robust:
        for iteration in range(least_squares.ITERATIONS):
            residuals = (points - center) @ normal
            weights = least_squares._irls_weights(residuals, iteration)
            if np.count_nonzero(weights) < 3:
                break
            center, normal = _weighted_plane(points, weights)
    residuals = (points - center) @ normal
    inliers = int(np.count_nonzero(weights > 0))
    # σ robusto de TODOS os resíduos (a mediana já ignora os defeitos).
    sigma = least_squares._robust_scale(residuals)
    return Plane(center, normal, float(sigma), inliers, len(points))
