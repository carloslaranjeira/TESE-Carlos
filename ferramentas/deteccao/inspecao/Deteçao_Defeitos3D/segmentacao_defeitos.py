"""Etapa 7 – Segmentação das regiões candidatas a defeito.

O mapa z é transformado em regiões por limiar com histerese [Canny]: um
limiar alto encontra os núcleos dos defeitos e um limiar baixo estende-os até
à fronteira. O núcleo exige também um desvio mínimo em mm (|d| ≥ d_min), para
que zonas muito pouco ruidosas não produzam defeitos fisicamente irrelevantes.

Fundamentação
-------------
[Canny]  J. Canny, «A computational approach to edge detection», *IEEE
         TPAMI* 8(6), 1986 (limiar com histerese: uma região fraca só é
         aceite se estiver ligada a uma forte).
[HALCON] ``hysteresis_threshold``, ``connection``, ``select_shape``,
         ``opening_rectangle1``.

Ferramentas do programa chamadas sem alterações:
* ``apply_morphology`` (dilatação/erosão) — abertura opcional da máscara;
* ``connected_blobs`` (equivalente ao ``connection`` do HALCON) — regiões
  ligadas, com área em píxeis, centroide, eixos e máscara.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ferramentas.operacoes_de_imagem.contagem_de_blobs import BlobInfo, connected_blobs
from ferramentas.operacoes_de_imagem.dilatacao_erosao import (
    MORPH_DILATE, MORPH_ERODE, apply_morphology,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import DeviationMap


# Área mínima por omissão da linha find_defects_3d (app) e da avaliação no
# MVTec 3D-AD (mm²): um único ponto com 30σ numa aresta é quase sempre um
# píxel misto, não um defeito. O valor da classe (0,05) é o dos dados
# sintéticos da demonstração (grelha de 0,05 mm).
MIN_AREA_MM2 = 0.5


@dataclass
class SegmentationSettings:
    """Limiares da segmentação (valores iniciais; escolher k_high com peças
    boas de validação para a taxa de falsa rejeição da especificação)."""

    k_high: float = 5.0          # núcleo: |z| ≥ k_high
    k_low: float = 3.0           # extensão: |z| ≥ k_low
    d_min: float = 0.02          # núcleo: |d| ≥ d_min (mm)
    min_area_mm2: float = 0.05   # área mínima de uma região (mm², projetada)
    opening_px: int = 0          # abertura morfológica (0 = desligada)


def hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Regiões de `weak` (8-ligadas) que contêm pelo menos um píxel de
    `strong` [Canny]."""
    weak = weak | strong
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(weak, dtype=bool)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels]


def _opening(mask: np.ndarray, size: int) -> np.ndarray:
    """Abertura (erosão seguida de dilatação) com a morfologia do programa."""
    image = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    image = apply_morphology(image, MORPH_ERODE, size, 1)
    image = apply_morphology(image, MORPH_DILATE, size, 1)
    return image[..., 0] > 127


def defect_mask(deviation: DeviationMap, settings: SegmentationSettings,
                exclusion: np.ndarray | None = None) -> np.ndarray:
    """Máscara dos píxeis de defeito: histerese em |z| com |d| ≥ d_min no
    núcleo; a zona de exclusão (arestas vivas, furos funcionais) fica fora."""
    z = np.abs(np.nan_to_num(deviation.z, nan=0.0))
    d = np.abs(np.nan_to_num(deviation.d, nan=0.0))
    strong = (z >= settings.k_high) & (d >= settings.d_min)
    weak = z >= settings.k_low
    if deviation.z_learned is not None:
        # Modelo C: deteta também o que não tem altura (riscos finos,
        # marcas); por isso não lhe é exigido o desvio mínimo em mm. Só
        # entra com o limiar ALTO, também na extensão: o mapa do PatchCore
        # tem 1/8 da resolução e alargaria as regiões geométricas.
        learned = np.nan_to_num(deviation.z_learned, nan=0.0) >= settings.k_high
        strong |= learned
        weak |= learned
    if deviation.z_views is not None:
        # Modelo de vistas (N1): como o modelo C (mapa de 1/8 da resolução
        # da imagem renderizada), só com o limiar alto.
        views = np.nan_to_num(deviation.z_views, nan=0.0) >= settings.k_high
        strong |= views
        weak |= views
    if exclusion is not None:
        strong &= ~exclusion
        weak &= ~exclusion
    mask = hysteresis(strong, weak)
    if settings.opening_px > 1:
        mask = _opening(mask, settings.opening_px)
    return mask


def defect_regions(deviation: DeviationMap, settings: SegmentationSettings,
                   exclusion: np.ndarray | None = None) -> tuple[np.ndarray, list[BlobInfo]]:
    """Máscara e lista das regiões de defeito (``connected_blobs`` do
    programa), já sem as que ficam abaixo da área mínima."""
    mask = defect_mask(deviation, settings, exclusion)
    if not mask.any():
        return mask, []
    blobs = connected_blobs(mask.astype(np.uint8) * 255, threshold=127, light_object=True,
                            refine=False)
    hm = deviation.height_map
    min_pixels = settings.min_area_mm2 / (hm.dx * hm.dy)
    blobs = [b for b in blobs if b.pixel_area >= min_pixels]
    kept = np.zeros_like(mask)
    for blob in blobs:
        x, y = blob.origin
        h, w = blob.mask.shape
        kept[y:y + h, x:x + w] |= blob.mask > 0
    return kept, blobs
