"""Etapa 5 – Modelo de normalidade C (aprendido): PatchCore sobre o desvio.

Os modelos A e B medem bem o desvio em altura, mas um risco fino ou uma
marca com pouca profundidade quase não muda a altura: muda a TEXTURA local
da superfície. O modelo C aprende essa textura com as peças boas, como no
BTF/PatchCore [BTF, PC]: um banco de memória de características locais e a
distância de cada patch ao vizinho mais próximo.

O PatchCore NÃO é reescrito: usa-se o ``PatchCoreMatcher`` do programa
(ResNet18 pré-treinada, camadas 2 e 3), que aceita imagens float em [0, 1].

Codificação
-----------
A imagem dada ao PatchCore é o mapa de desvio d (mm) ao modelo A ou B,
codificado linearmente numa escala física FIXA: 0,5 + d/(2·R), cortado a
[0, 1], com R (mm) igual em todas as peças (uma normalização por peça
esconderia a amplitude dos defeitos). Os pontos sem medição ficam a 0,5
(desvio 0).

Escala da pontuação
-------------------
O PatchCore dá z_PC = (distância − média)/desvio das distâncias normais. O
seu limiar próprio é POR PATCH (quantil 99,5 %): com ~4000 patches por mapa,
uma peça boa passa-o dezenas de vezes. Por isso o limiar do modelo C é
calibrado ao nível da PEÇA (Relatório, etapa 7: limiares só com peças boas de
validação): uma fração das peças boas fica fora do treino e z_lim é o maior
z_PC encontrado nelas. Para se juntar ao z = d/σ da geometria, re-escala-se
z_C = z_PC · k_alto / z_lim: passar o maior valor visto numa peça boa equivale
a passar k_alto. A fusão é max(|z|, z_C) (Relatório, etapa 6).

[BTF] E. Horwitz, Y. Hoshen, «Back to the Feature: Classical 3D Features are
      (Almost) All You Need for 3D Anomaly Detection», CVPRW 2023.
[PC]  K. Roth et al., «Towards Total Recall in Industrial Anomaly Detection»
      (PatchCore), CVPR 2022.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.patchcore import PatchCoreMatcher
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import deviation_map

# Meia-gama da codificação (mm): desvios de ±R ocupam toda a escala [0, 1].
ENCODING_RANGE = 0.1
# O mapa do PatchCore tem 1/8 da resolução de entrada (camada 2 da ResNet, a
# 512 px): perto dos pontos sem medição (preenchidos com desvio 0, uma
# «textura» lisa que não existe nas peças) e da borda do mapa a pontuação não
# é fiável. Essa vizinhança, em células do mapa de características, é ignorada.
INVALID_MARGIN_CELLS = 2
# Fração das peças boas guardada para calibrar o limiar do modelo C.
VALIDATION_FRACTION = 0.3


@dataclass
class LearnedModel:
    """Modelo C: PatchCore treinado sobre o desvio das peças boas."""

    matcher: PatchCoreMatcher
    encoding_range: float = ENCODING_RANGE
    threshold_z: float | None = None   # maior z_PC nas peças boas de validação

    kind = "aprendido"


def encode_deviation(d: np.ndarray, encoding_range: float = ENCODING_RANGE) -> np.ndarray:
    """Desvio (mm) → imagem float32 em [0, 1] (0,5 = sem desvio)."""
    image = 0.5 + np.nan_to_num(d, nan=0.0) / (2.0 * encoding_range)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def _reliable(z: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Zera z perto dos pontos sem medição e da borda do mapa (ver
    INVALID_MARGIN_CELLS)."""
    cell = max(d.shape) / (PatchCoreMatcher.INPUT_SIZE / 8)
    radius = max(1, int(np.ceil(INVALID_MARGIN_CELLS * cell)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    # Fora do mapa também não há dados: a borda conta como inválida.
    missing = cv2.copyMakeBorder((~np.isfinite(d)).astype(np.uint8), radius, radius, radius,
                                 radius, cv2.BORDER_CONSTANT, value=1)
    invalid = cv2.dilate(missing, kernel)[radius:-radius, radius:-radius] > 0
    z = z.astype(np.float32).copy()
    z[invalid] = 0.0
    return z


def _patchcore_z(matcher: PatchCoreMatcher, d: np.ndarray, encoding_range: float) -> np.ndarray:
    """z_PC do PatchCore sobre o desvio codificado (0 onde não é fiável)."""
    result = matcher.analyze(encode_deviation(d, encoding_range), None)
    if result.z_map is None:
        return np.zeros(d.shape, np.float32)
    return _reliable(result.z_map, d)


def train_learned_model(
    good_parts: list[HeightMap],
    base_model,
    encoding_range: float = ENCODING_RANGE,
    validation_fraction: float = VALIDATION_FRACTION,
    progress=None,
) -> LearnedModel:
    """Treina o PatchCore com o desvio das peças boas ao modelo A ou B (as
    peças já vêm pré-processadas) e calibra o limiar com as de validação."""
    deviations = [deviation_map(part, base_model).d for part in good_parts]
    n_validation = int(round(validation_fraction * len(deviations)))
    if n_validation < 1 or len(deviations) - n_validation < 1:
        raise ValueError(
            "O modelo C precisa de peças boas para treinar e para validar "
            f"(recebidas {len(deviations)}).")
    train, validation = deviations[:-n_validation], deviations[-n_validation:]
    matcher = PatchCoreMatcher.train_images(
        [encode_deviation(d, encoding_range) for d in train], progress)
    matcher.show_views = False
    threshold = max(float(_patchcore_z(matcher, d, encoding_range).max()) for d in validation)
    return LearnedModel(matcher, encoding_range, max(threshold, 1e-6))


def learned_z(model: LearnedModel, d: np.ndarray, k_high: float) -> np.ndarray:
    """Pontuação do modelo C em «unidades de k» (ver Escala da pontuação)."""
    z = _patchcore_z(model.matcher, d, model.encoding_range)
    return (z * (k_high / model.threshold_z)).astype(np.float32)
