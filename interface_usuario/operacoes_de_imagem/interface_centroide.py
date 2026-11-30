"""Painel de deteção do centroide do objeto."""
from math import cos, radians, sin

import numpy as np
from PySide6.QtWidgets import QCheckBox

from ferramentas.comum import CYAN, Overlay, Point
from interface_usuario.outros.comum.painel_base import Panel, hint
import cv2


class CentroidPanel(Panel):
    """Aba «Centroide»: posição e orientação da peça (momentos da região)."""
    def __init__(self):
        super().__init__(
            "Centroide",
            "Deteta automaticamente o centroide do objeto, sem precisares de "
            "configurar nada. A imagem mostrada não é alterada.",
        )
        self.chk_enable = QCheckBox("Obter centroide")
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)
        self.lbl_status = hint("Centroide: -")
        self._root.addWidget(self.lbl_status)
        self.finish()

    def is_enabled(self) -> bool:
        """True se a caixa «Ativar» está marcada."""
        return self.chk_enable.isChecked()

    def clear_status(self):
        """Apaga o texto do estado."""
        self.lbl_status.setText("Centroide: -")

    @staticmethod
    def overlays(centroid: Point, phi: float | None = None) -> list[Overlay]:
        """Desenhos do centroide: cruz no centro e, com ângulo, o eixo principal da
        peça.
        """
        x, y = centroid
        label = f"({x:.0f}, {y:.0f})"
        drawn = [Overlay("cross", [centroid], color=CYAN, radius=12)]
        if phi is not None:
            # Eixo da peça (anti-horário no ecrã: y para cima).
            length = 40
            tip = (x + length * cos(radians(phi)), y - length * sin(radians(phi)))
            drawn.append(Overlay("line", [(x, y), tip], color=CYAN, width=2))
            label += f" θ={phi:.1f}°"
        drawn.append(Overlay("text", [(x + 14, y - 14)], color=CYAN, label=label))
        return drawn


class CentroidMixin:
    """Centroide (detect_centroid) na janela principal: ponto, miniatura e ROI adaptativa.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _centroid_point(self):
        """(x, y, nome da Row, nome da Column) do centroide obtido no Run:
        pela linha detect_centroid da aba ou pela escrita à mão."""
        if not self._program_executed:
            return None
        if self.centroid_panel.is_enabled() and self._centroid is not None:
            x, y = self._centroid
            return float(x), float(y), "CentroidRow", "CentroidColumn"
        point = self.__dict__.get("script_centroid")
        if point is None:
            return None
        row, column = self.__dict__.get(
            "script_centroid_names", ("CentroidRow", "CentroidColumn")
        )[:2]
        return float(point[0]), float(point[1]), row, column

    def _centroid_tile(self, x: float, y: float) -> np.ndarray | None:
        """Imagem com uma cruz grande no centroide (visível na miniatura)."""
        if self.frame is None:
            return None
        image = self.frame.copy()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        size = max(image.shape[:2])
        cv2.drawMarker(
            image, (int(round(x)), int(round(y))), (255, 255, 0),
            cv2.MARKER_CROSS, max(20, size // 6), max(2, size // 120),
        )
        return image

    def _on_centroid_settings_changed(self):
        """Ativar a aba só escreve o código (detect_centroid) no programa,
        como as outras abas: o centroide só é obtido no Run."""
        self._reset_adaptive_reference()
        self._on_tool_changed()

    def _update_centroid(self) -> list[Overlay]:
        """Obtém o centroide (binarização automática, sem afetar a imagem
        mostrada) e, se a ROI for adaptativa, desloca a ROI com o objeto."""
        enabled = self.centroid_panel.is_enabled()
        self._centroid = None
        self._centroid_area = None
        self._centroid_phi = None
        # A aba só escreve o detect_centroid: o centroide é o que essa linha
        # calculou no Run (escrita pela aba ou à mão, é igual), e é ela que
        # faz a ROI adaptativa acompanhar a peça.
        if not enabled:
            self.centroid_panel.clear_status()
        pose = self.__dict__.get("script_centroid_pose")
        if pose is not None and self._program_executed:
            self._follow_part(*pose)
        return []
