"""Mapas de alturas sintéticos para testar o algoritmo (e, mais tarde, para a
curva de probabilidade de deteção da etapa 10).

Peça plana inclinada, com ruído gaussiano do sensor, pontos inválidos e
picos, e defeitos de dimensão CONTROLADA (a verdade conhecida):

* depressão gaussiana (amolgadela) e saliência gaussiana;
* sulco linear (risco) de perfil gaussiano.

Os defeitos são só formas geométricas com profundidade/altura conhecida; o
algoritmo não sabe nem precisa de saber de que tipo são.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap


@dataclass
class SyntheticDefect:
    """Defeito inserido: centro (mm), amplitude (mm, + saliência / − depressão),
    raio σ (mm) e, para os riscos, comprimento e ângulo."""

    x: float
    y: float
    amplitude: float
    radius: float
    length: float = 0.0          # 0 = defeito redondo; > 0 = risco
    angle_deg: float = 0.0


@dataclass
class SyntheticPart:
    height_map: HeightMap
    truth: np.ndarray            # máscara dos píxeis com |defeito| > ruído
    defects: list[SyntheticDefect] = field(default_factory=list)


def _defect_surface(x: np.ndarray, y: np.ndarray, defect: SyntheticDefect) -> np.ndarray:
    if defect.length <= 0:
        r2 = (x - defect.x) ** 2 + (y - defect.y) ** 2
        return defect.amplitude * np.exp(-0.5 * r2 / defect.radius**2)
    angle = np.radians(defect.angle_deg)
    ux, uy = np.cos(angle), np.sin(angle)
    along = (x - defect.x) * ux + (y - defect.y) * uy
    across = -(x - defect.x) * uy + (y - defect.y) * ux
    inside = np.clip(1.0 - (np.abs(along) / (defect.length / 2)) ** 8, 0.0, 1.0)
    return defect.amplitude * inside * np.exp(-0.5 * across**2 / defect.radius**2)


def synthetic_part(
    shape: tuple[int, int] = (300, 400),
    spacing: float = 0.05,
    sigma: float = 0.005,
    tilt_deg: tuple[float, float] = (0.4, -0.2),
    defects: list[SyntheticDefect] | None = None,
    invalid_fraction: float = 0.002,
    spikes: int = 20,
    waviness: float = 0.0,
    shift_px: tuple[float, float] = (0.0, 0.0),
    seed: int | None = None,
) -> SyntheticPart:
    """Peça plana sintética. `waviness` (mm) junta uma ondulação suave igual
    em todas as peças (a forma «boa» que o modelo B tem de aprender)."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    x = (np.arange(cols) - shift_px[0]) * spacing
    y = (np.arange(rows) - shift_px[1]) * spacing
    x, y = np.meshgrid(x, y)
    z = 5.0 + np.tan(np.radians(tilt_deg[0])) * x + np.tan(np.radians(tilt_deg[1])) * y
    if waviness:
        z += waviness * np.sin(2 * np.pi * x / (cols * spacing / 2)) * np.cos(2 * np.pi * y / (rows * spacing))
    surface = np.zeros_like(z)
    for defect in defects or []:
        surface += _defect_surface(x, y, defect)
    z = z + surface + rng.normal(0.0, sigma, z.shape)
    invalid = rng.random(z.shape) < invalid_fraction
    z[invalid] = np.nan
    if spikes:
        r = rng.integers(0, rows, spikes)
        c = rng.integers(0, cols, spikes)
        z[r, c] += rng.choice([-1.0, 1.0], spikes) * rng.uniform(1.0, 3.0, spikes)
    truth = np.abs(surface) > 3 * sigma
    return SyntheticPart(HeightMap(z.astype(np.float32), spacing, spacing, {"sintetico": True}),
                         truth, list(defects or []))


def demo_defects() -> list[SyntheticDefect]:
    """Três defeitos de exemplo: amolgadela, saliência e risco."""
    return [
        SyntheticDefect(x=6.0, y=5.0, amplitude=-0.08, radius=0.4),
        SyntheticDefect(x=14.0, y=10.0, amplitude=0.05, radius=0.3),
        SyntheticDefect(x=10.0, y=3.0, amplitude=-0.03, radius=0.06, length=5.0, angle_deg=20.0),
    ]


def on_base(part: SyntheticPart, border_px: int = 30, base_height: float = 0.0,
            sigma: float = 0.005, seed: int | None = None) -> SyntheticPart:
    """A mesma peça pousada numa base plana: uma faixa de `border_px` à
    volta passa a ser a base (tapete), `base_height` mm, com ruído."""
    rng = np.random.default_rng(seed)
    z = part.height_map.z.copy()
    ring = np.ones(z.shape, bool)
    ring[border_px:-border_px, border_px:-border_px] = False
    z[ring] = base_height + rng.normal(0.0, sigma, int(ring.sum()))
    truth = part.truth & ~ring
    return SyntheticPart(part.height_map.copy(z.astype(np.float32)), truth, part.defects)
