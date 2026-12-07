"""
Tipos partilhados entre os módulos (sem dependência de Qt).

Overlay  - algo desenhado POR CIMA da imagem (linhas, círculos, texto...)
Result   - uma linha da tabela de resultados
Context  - tudo o que uma ferramenta de análise precisa para trabalhar
"""
from dataclasses import dataclass

import numpy as np

Color = tuple[int, int, int]
Point = tuple[float, float]
Roi = tuple[int, int, int, int]  # (x, y, largura, altura)

GREEN: Color = (0, 220, 0)
CYAN: Color = (0, 200, 255)


@dataclass
class Overlay:
    """Elemento gráfico em coordenadas da IMAGEM.

    kind: line | polyline | polygon | points | circle | ellipse | cross | rect | text
      line/polyline/polygon -> pts com os vértices
      points                -> pts desenhados como pontos isolados
      circle                -> pts[0] = centro, radius
      ellipse               -> pts[0] = centro, axes = (semi-eixo x, semi-eixo y), angle (graus)
      cross                 -> pts[0] = centro, radius = meio-tamanho
      rect                  -> pts = [canto sup. esq., canto inf. dir.]
      text                  -> pts[0] = posição, label
      badge                 -> selo OK/NOK no canto da imagem (label: 1.ª linha
                               grande, as seguintes são pormenores); pts ignorado
    """

    kind: str
    pts: list[Point]
    color: Color = GREEN
    label: str = ""
    radius: float = 0.0
    axes: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    width: int = 2
    # Imagem do programa onde foi calculado (Image1, Image2...; com várias
    # imagens só aparece nessa). Vazio = aparece em qualquer imagem.
    image: str = ""


@dataclass
class Result:
    """Resultado de uma medição: origem, nome, valor e OK/NOK."""
    source: str          # ferramenta que produziu o resultado
    name: str
    value: str
    ok: bool | None = None  # True = OK, False = NOK, None = informativo


@dataclass
class Context:
    """Dados de uma análise: imagem original e processada, ROI, máscara, escala
    mm/píxel e limiar.
    """
    frame: np.ndarray                 # imagem original (BGR)
    image: np.ndarray                 # imagem após pré-processamento (BGR)
    roi: Roi | None = None
    roi_mask: np.ndarray | None = None
    mm_per_px: float | None = None    # calibração (None = sem calibração)
    threshold: int = 127              # limiar "oficial" da aba Binarização


def fmt_length(px: float, mm_per_px: float | None) -> str:
    """Formata um comprimento em mm (se calibrado) e em píxeis."""
    if mm_per_px:
        return f"{px * mm_per_px:.3f} mm ({px:.2f} px)"
    return f"{px:.2f} px"


def fmt_area(px2: float, mm_per_px: float | None) -> str:
    """Formata uma área em píxeis² (e em mm², se houver escala mm/píxel)."""
    if mm_per_px:
        return f"{px2 * mm_per_px ** 2:.3f} mm² ({px2:.0f} px²)"
    return f"{px2:.0f} px²"
