"""Etapa 5 – Modelo de normalidade: como é uma peça boa.

Duas opções (a terceira, o modelo aprendido C, fica para depois):

* **A) Nominal — plano** (:class:`PlaneModel`): a superfície inspecionada é
  plana; em cada peça ajusta-se um plano robusto (Huber → Tukey) e o desvio é
  a distância ortogonal ao plano. Não precisa de treino nem de registo.
* **B) Estatístico** (:class:`StatisticalModel`): treina-se com N peças boas
  registadas; em cada píxel guarda-se a média μ e o desvio-padrão σ das
  alturas. Captura a forma real da peça e a variação admissível do processo.

Nota sobre o σ do modelo B: o desvio-padrão amostral das peças boas já inclui
o ruído do sensor (as peças foram medidas por ele), por isso estima
diretamente σ_tot² = σ_proc² + σ_sensor². Com poucas peças pode sair menor do
que o ruído real; por isso nunca se usa abaixo de σ_sensor.

Fundamentação
-------------
[GUM]  JCGM 100:2008, *Guide to the expression of uncertainty in
       measurement*, 4.2 (média e desvio-padrão experimental de n leituras;
       incerteza da média = s/√n).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.ajuste_plano import Plane, fit_plane
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.registo import align_to_reference

# Número mínimo absoluto de peças boas para treinar o modelo B (o
# recomendado para o artigo é 20–30; abaixo de 5 o σ por píxel não tem
# significado).
MIN_GOOD_PARTS = 5
# Um píxel só entra no modelo se tiver medição válida em pelo menos esta
# fração das peças boas.
MIN_VALID_FRACTION = 0.8


@dataclass
class PlaneModel:
    """Modelo A: a superfície da peça (dentro de `region`) é um plano."""

    sigma_sensor: float | None = None    # ruído do sensor (mm), medido na etapa 1
    region: np.ndarray | None = None     # máscara onde a peça é plana (None = toda)
    # Distância (mm) dos inliers do RANSAC que dá o valor inicial ao plano
    # robusto (None = começa de todos os pontos). Usar quando os defeitos ou
    # outras superfícies ocupam uma fração grande da região.
    ransac_threshold: float | None = None

    kind = "plano"


@dataclass
class StatisticalModel:
    """Modelo B: média e desvio-padrão por píxel de N peças boas registadas."""

    mean: np.ndarray            # μ (mm), NaN fora do modelo
    std: np.ndarray             # σ_tot (mm) por píxel
    count: int                  # N peças boas
    dx: float
    dy: float
    plane: Plane                # plano robusto de μ (referência do nivelamento)
    sigma_sensor: float         # piso do σ (mm)

    kind = "estatistico"

    @property
    def sigma(self) -> np.ndarray:
        """σ usado em z = (h − μ)/σ: o desvio de uma peça nova à média de N
        peças tem variância σ_tot²·(1 + 1/N) [GUM 4.2]."""
        return np.maximum(self.std, self.sigma_sensor) * np.sqrt(1.0 + 1.0 / self.count)

    @property
    def mean_uncertainty(self) -> np.ndarray:
        """Incerteza-padrão de μ em cada píxel: σ_tot/√N [GUM 4.2]."""
        return np.maximum(self.std, self.sigma_sensor) / np.sqrt(self.count)

    def save(self, path: str | Path) -> Path:
        path = Path(path).with_suffix(".npz")
        np.savez_compressed(
            path, mean=self.mean, std=self.std, count=self.count, dx=self.dx, dy=self.dy,
            plane_center=self.plane.center, plane_normal=self.plane.normal,
            plane_sigma=self.plane.sigma, plane_inliers=self.plane.inliers,
            plane_count=self.plane.count, sigma_sensor=self.sigma_sensor)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "StatisticalModel":
        with np.load(Path(path)) as d:
            plane = Plane(d["plane_center"], d["plane_normal"], float(d["plane_sigma"]),
                          int(d["plane_inliers"]), int(d["plane_count"]))
            return cls(d["mean"], d["std"], int(d["count"]), float(d["dx"]), float(d["dy"]),
                       plane, float(d["sigma_sensor"]))


def train_statistical_model(
    good_parts: list[HeightMap],
    sigma_sensor: float,
    passes: int = 2,
    initial_matrices: list[np.ndarray | None] | None = None,
) -> StatisticalModel:
    """Treina o modelo B só com peças boas.

    Cada peça é registada (nivelamento + translação) à referência: na 1.ª
    passagem a referência é a 1.ª peça; nas seguintes, a média da passagem
    anterior (assim a referência não depende de uma peça em particular).
    """
    if len(good_parts) < MIN_GOOD_PARTS:
        raise ValueError(
            f"O modelo estatístico precisa de pelo menos {MIN_GOOD_PARTS} peças boas "
            f"(recebidas {len(good_parts)}; recomendado 20–30).")
    first = good_parts[0]
    for part in good_parts[1:]:
        if part.shape != first.shape or part.dx != first.dx or part.dy != first.dy:
            raise ValueError("Todas as peças boas têm de ter o mesmo tamanho e a mesma grelha (dx, dy).")
    matrices = initial_matrices or [None] * len(good_parts)

    reference = first.z
    reference_plane = fit_plane(first.points())
    stack = None
    for _ in range(max(1, passes)):
        aligned = [align_to_reference(part, reference, reference_plane, matrix).aligned.z
                   for part, matrix in zip(good_parts, matrices)]
        stack = np.stack(aligned)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference = np.nanmean(stack, axis=0)
        reference_plane = fit_plane(first.copy(reference.astype(np.float32)).points())

    valid_count = np.isfinite(stack).sum(axis=0)
    keep = valid_count >= max(2, int(np.ceil(MIN_VALID_FRACTION * len(good_parts))))
    # Píxeis sem medições suficientes dão avisos do NumPy; ficam fora do
    # modelo (NaN) pela máscara `keep`.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.where(keep, np.nanmean(stack, axis=0), np.nan).astype(np.float32)
        std = np.where(keep, np.nanstd(stack, axis=0, ddof=1), np.nan).astype(np.float32)
    plane = fit_plane(first.copy(mean).points())
    return StatisticalModel(mean, std, len(good_parts), first.dx, first.dy, plane, float(sigma_sensor))
