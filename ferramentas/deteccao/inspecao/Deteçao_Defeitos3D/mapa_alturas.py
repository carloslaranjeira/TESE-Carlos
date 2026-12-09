"""Etapa 2 – Representação dos dados: o mapa de alturas.

A triangulação laser com vista única dá, de forma nativa, uma grelha regular
z(x, y) (imagem de alturas, «range image»). É a representação usada neste
algoritmo: permite usar as ferramentas 2D do programa (filtros, componentes
ligadas, morfologia) e é rápida.

Convenções
----------
* ``z`` em mm, float32, com o eixo z a apontar para o sensor (para cima):
  um valor maior é material mais alto.
* Pontos inválidos (oclusão do laser, saturação, fora do alcance) = NaN.
* ``dx`` e ``dy``: espaçamento da grelha em mm (coluna e linha). Na
  triangulação laser, ``dx`` vem da calibração da câmara e ``dy`` do passo do
  encoder entre perfis.
* A posição (x, y) em mm de um píxel (linha r, coluna c) é (c·dx, r·dy):
  centro do píxel, como no resto do programa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class HeightMap:
    """Mapa de alturas de uma peça (mm) com a sua grelha e metadados."""

    z: np.ndarray                    # (linhas, colunas) float32, mm; NaN = inválido
    dx: float                        # mm por coluna
    dy: float                        # mm por linha
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=np.float32)
        if self.z.ndim != 2:
            raise ValueError("O mapa de alturas tem de ser uma matriz 2D (linhas × colunas).")
        if self.dx <= 0 or self.dy <= 0:
            raise ValueError("O espaçamento da grelha (dx, dy) tem de ser positivo, em mm.")

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape

    @property
    def valid(self) -> np.ndarray:
        """Máscara dos pontos válidos (True = há medição)."""
        return np.isfinite(self.z)

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Grelhas X, Y (mm) do centro de cada píxel."""
        rows, cols = self.z.shape
        x = np.arange(cols, dtype=np.float64) * self.dx
        y = np.arange(rows, dtype=np.float64) * self.dy
        return np.meshgrid(x, y)

    def points(self, mask: np.ndarray | None = None) -> np.ndarray:
        """Pontos 3D (N × 3, mm) dos píxeis válidos (e dentro de `mask`)."""
        x, y = self.coordinates()
        use = self.valid if mask is None else (self.valid & mask)
        return np.column_stack((x[use], y[use], self.z[use].astype(np.float64)))

    def copy(self, z: np.ndarray | None = None) -> "HeightMap":
        """Cópia (opcionalmente com outro z) com a mesma grelha e metadados."""
        return HeightMap(self.z.copy() if z is None else z, self.dx, self.dy, dict(self.metadata))


def read_height_map(
    path: str | Path,
    dx: float,
    dy: float,
    invalid_value: float | None = None,
    scale: float = 1.0,
    min_height: float = 0.0,
) -> HeightMap:
    """Lê um mapa de alturas de um ficheiro.

    Formatos: ``.ply`` (nuvem de pontos da câmara, em mm: é convertida —
    ver ``nuvem_pontos``; `min_height` tira os pontos a menos disso da
    base), ``.npy`` (matriz NumPy) e imagens de um canal lidas pelo OpenCV
    sem conversão (``.tif``/``.tiff`` float32, ``.png`` 16 bits...).
    `scale` converte os valores do ficheiro para mm (ex.: 0.001 se vierem em
    µm); `invalid_value` é o código que o sensor usa para «sem medição»
    (muitos usam 0 ou o valor mínimo) e passa a NaN.
    """
    path = Path(path)
    if path.suffix.lower() == ".ply":
        # Nuvem de pontos da câmara (mm): converte-se em mapa de alturas
        # acima da base, com a grelha dx × dy (ver nuvem_pontos).
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.nuvem_pontos import (  # noqa: PLC0415
            read_point_cloud_height_map,
        )
        return read_point_cloud_height_map(path, dx, dy, min_height, scale)
    if path.suffix.lower() == ".npy":
        data = np.load(path)
    else:
        # np.fromfile + imdecode: o cv2.imread não abre caminhos com acentos
        # no Windows (ex.: a pasta «Deteçao_Defeitos3D»).
        try:
            raw = np.fromfile(str(path), dtype=np.uint8)
        except OSError:
            raw = None
        data = None if raw is None or raw.size == 0 else cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if data is None:
            raise ValueError(f"Não foi possível ler o mapa de alturas: {path}")
    if data.ndim == 3:
        # Imagem X, Y, Z (três canais): só o Z é a altura. O OpenCV devolve
        # os canais pela ordem inversa (B, G, R = Z, Y, X): o Z é o canal 0.
        data = data[..., 0]
    z = data.astype(np.float32)
    if invalid_value is not None:
        z[data == invalid_value] = np.nan
    z *= np.float32(scale)
    return HeightMap(z, dx, dy, {"ficheiro": str(path)})


def save_height_map(height_map: HeightMap, path: str | Path) -> Path:
    """Guarda o mapa e a grelha (dx, dy) num ficheiro ``.npz``."""
    path = Path(path).with_suffix(".npz")
    np.savez_compressed(path, z=height_map.z, dx=height_map.dx, dy=height_map.dy)
    return path


def load_height_map(path: str | Path) -> HeightMap:
    """Lê um mapa guardado por :func:`save_height_map`."""
    with np.load(Path(path)) as data:
        return HeightMap(data["z"], float(data["dx"]), float(data["dy"]), {"ficheiro": str(path)})
