"""Partes comuns aos detetores de anomalias (PatchCore e FastFlow):
o resultado da inferência, o desenho do mapa de calor e as janelas."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ferramentas.comum import Roi
from ferramentas.deteccao.padroes import Match, PatternSettings


@dataclass
class AnomalyResult:
    """Resultado completo de uma inferência, com mapas e contornos.

    Todos os mapas têm o tamanho da ROI (ou da imagem, se não houver ROI).
    Os contornos estão em coordenadas da imagem completa.
    """

    matches: list[Match]
    elapsed_ms: float
    score_map: np.ndarray | None = None  # distância bruta ao banco de memória
    z_map: np.ndarray | None = None  # desvios-padrão face ao normal
    binary_mask: np.ndarray | None = None  # limiarização (0/255)
    contours: list[np.ndarray] = field(default_factory=list)
    heatmap: np.ndarray | None = None  # BGR, apenas o mapa de cor
    overlay: np.ndarray | None = None  # BGR, imagem + calor + contornos
    threshold: float = 0.0  # limiar na escala bruta
    threshold_z: float = 0.0  # limiar em desvios-padrão
    roi_offset: tuple[int, int] = (0, 0)


def max_anomaly_z(result: "AnomalyResult | None", roi_mask: np.ndarray | None = None) -> float:
    """O maior desvio ao normal (z, em desvios-padrão) da última inferência.

    É o score da peça para uma verificação com limiar (OK se <= X): não
    depende da Sensibilidade nem do filtro de área das regiões. Só conta o
    interior da máscara da ROI (fora dela o mapa é 0). Sem mapa: 0.
    """
    z_map = None if result is None else result.z_map
    if z_map is None or z_map.size == 0:
        return 0.0
    if roi_mask is not None and roi_mask.shape == z_map.shape:
        inside = z_map[roi_mask > 0]
        if inside.size == 0:
            return 0.0
        return float(inside.max())
    return float(z_map.max())


def _navy_tint(image: np.ndarray) -> np.ndarray:
    """Fundo monocromático (azul escuro) com a imagem ainda visível, como no Halcon."""
    base = _to_bgr(image)
    navy = np.empty_like(base)
    navy[:] = (140, 40, 0)  # BGR
    return cv2.addWeighted(base, 0.45, navy, 0.55, 0)


def render_anomaly_overlay(
    region: np.ndarray,
    z_map: np.ndarray,
    threshold_z: float,
    contours: list[np.ndarray],
    alpha: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Mapa de calor estilo Halcon.

    Tudo fica numa cor única (azul escuro); só dentro da segmentação do defeito
    (z acima do limiar) aparece o mapa de calor, de ciano (no limiar) a
    vermelho (no máximo). Devolve (mapa_de_calor, mapa_de_calor + contornos).
    """
    composite = _navy_tint(region)
    mask = np.zeros(z_map.shape, dtype=np.uint8)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    if mask.any():
        peak = max(float(z_map[mask > 0].max()), threshold_z + 1e-6)
        scaled = np.clip((z_map - threshold_z) / (peak - threshold_z), 0.0, 1.0)
        index = ((0.35 + 0.65 * scaled) * 255).astype(np.uint8)
        colors = cv2.applyColorMap(index, cv2.COLORMAP_JET)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.0)
        soft = (soft * alpha)[..., None]
        composite = (
            composite.astype(np.float32) * (1.0 - soft)
            + colors.astype(np.float32) * soft
        ).astype(np.uint8)
    overlay = composite.copy()
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return composite, overlay


_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE = (255, 255, 255)
_YELLOW = (0, 220, 255)


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Cópia da imagem em BGR (converte de cinzento se for preciso)."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _with_panel(view: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]):
    """Junta à direita da imagem um painel preto com texto (estilo Halcon)."""
    height = view.shape[0]
    scale = max(0.45, height / 700.0)
    thickness = max(1, int(round(scale * 2)))
    line_height = int(34 * scale) + 8
    margin = int(16 * scale) + 6
    widths = [
        cv2.getTextSize(text, _FONT, scale, thickness)[0][0]
        for text, _ in lines
        if text
    ]
    panel = np.zeros((height, (max(widths) if widths else 0) + 2 * margin, 3), np.uint8)
    y = margin + int(24 * scale)
    for text, color in lines:
        if text:
            cv2.putText(panel, text, (margin, y), _FONT, scale, color, thickness, cv2.LINE_AA)
        y += line_height
    separator = np.full((height, 3, 3), 255, np.uint8)
    return np.hstack((view, separator, panel))


def render_anomaly_views(
    image: np.ndarray, result: "AnomalyResult"
) -> tuple[np.ndarray, np.ndarray]:
    """Gera as duas vistas, como no Halcon.

    Vista 1: imagem original com o contorno vermelho das anomalias e o painel
    de resultados/limiares. Vista 2: mapa de calor sobreposto à imagem, com o
    estado e o anomaly_score. ``image`` é a imagem completa passada ao analyze().
    """
    base = _to_bgr(image)
    if result.z_map is None:
        return _with_panel(base, [("1 : 'ok'", _WHITE)]), base.copy()

    status = "nok" if result.matches else "ok"
    score = float(result.z_map.max())

    detection = base.copy()
    cv2.drawContours(detection, result.contours, -1, (0, 0, 255), 2)
    lines = [
        ("Resultados", _WHITE),
        ("", _WHITE),
        (f"1 : '{status}'", _WHITE),
        ("", _WHITE),
        (f"Pontuacao anomalia: {score:.3f}", _WHITE),
        ("", _WHITE),
        ("Limiares", _WHITE),
        ("", _WHITE),
        (f"Segmentacao: {result.threshold_z:.3f}", _YELLOW),
    ]
    if result.matches:
        lines += [("", _WHITE), (f"Severidade: {result.matches[0].score:.1f}%", _WHITE)]

    heat_view = _navy_tint(base)
    offset_x, offset_y = result.roi_offset
    height, width = result.z_map.shape
    heat_view[offset_y : offset_y + height, offset_x : offset_x + width] = (
        result.heatmap
    )
    heat_lines = [
        (f"1 : '{status}'", _WHITE),
        ("", _WHITE),
        (f"Pontuacao anomalia: {score:.3f}", _WHITE),
    ]
    return _with_panel(detection, lines), _with_panel(heat_view, heat_lines)


def render_anomaly_combined(
    image: np.ndarray, result: "AnomalyResult"
) -> np.ndarray:
    """Uma só imagem com as duas vistas lado a lado (deteção | mapa de calor)."""
    detection, heat = render_anomaly_views(image, result)
    separator = np.full((detection.shape[0], 6, 3), 255, np.uint8)
    return np.hstack((detection, separator, heat))


class AnomalyViewsMixin:
    """Janelas e interface ``find`` iguais nos dois detetores (usam
    ``render_combined``, ``analyze`` e ``show_views`` de cada um)."""

    def show_windows(
        self,
        image: np.ndarray,
        result: AnomalyResult | None = None,
        wait: bool = True,
    ) -> None:
        """Abre UMA janela com as anomalias e o mapa de calor lado a lado."""
        name = "Anomalias - Resultados e mapa de calor"
        cv2.imshow(name, self.render_combined(image, result))
        if wait:
            cv2.waitKey(0)
            cv2.destroyWindow(name)
        else:
            cv2.waitKey(1)  # deixa o OpenCV desenhar a janela

    def find(
        self,
        image: np.ndarray,
        settings: PatternSettings,
        roi: Roi | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> tuple[list[Match], float]:
        """Interface original: devolve (matches, tempo em ms).

        Os mapas e contornos ficam disponíveis em ``self.last_result``.
        """
        result = self.analyze(image, settings, roi, roi_mask)
        if self.show_views:
            self._display_views(image, result)
        return result.matches, result.elapsed_ms

    def _display_views(self, image: np.ndarray, result: AnomalyResult) -> None:
        """Mostra as vistas da análise (mapa de anomalias, ...) em janelas
        OpenCV, se ativas.
        """
        try:
            self.show_windows(image, result, wait=False)
        except (cv2.error, AttributeError) as exc:
            # OpenCV sem GUI (headless) ou sem acesso ao ecrã: desativa.
            self.show_views = False
            print(f"Não foi possível abrir as janelas de anomalias: {exc}")
