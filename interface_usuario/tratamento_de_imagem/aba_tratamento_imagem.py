"""Aba «Tratamento de imagem»: gaussiano, bilateral, difusão, CLAHE, saturação, Laplaciano."""
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget
from interface_usuario.tratamento_de_imagem.interface_clahe import ClahePanel
from interface_usuario.tratamento_de_imagem.interface_difusao_anisotropica import AnisotropicPanel
from interface_usuario.tratamento_de_imagem.interface_filtro_bilateral import BilateralPanel
from interface_usuario.tratamento_de_imagem.interface_filtro_gaussiano import GaussianPanel
from interface_usuario.tratamento_de_imagem.interface_filtro_laplaciano import LaplacianPanel
from interface_usuario.tratamento_de_imagem.interface_saturacao import SaturationPanel
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class ImageTreatmentPanel(QWidget):
    """Contém as subabas e aplica os filtros ativos pela ordem das abas."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.gaussian = GaussianPanel()
        self.bilateral = BilateralPanel()
        self.anisotropic = AnisotropicPanel()
        self.clahe = ClahePanel()
        self.saturation = SaturationPanel()
        self.laplacian = LaplacianPanel()
        self.sub_tabs = QTabWidget()
        for panel in self.sub_panels():
            self.sub_tabs.addTab(panel, panel.title)
            panel.changed.connect(self.changed.emit)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.sub_tabs)

    def sub_panels(self) -> list[FilterPanel]:
        """Painéis dos filtros, pela ordem das subabas (e de aplicação)."""
        return [
            self.gaussian, self.bilateral, self.anisotropic, self.clahe,
            self.saturation, self.laplacian,
        ]

    def apply(self, frame: np.ndarray, roi, mask):
        """Devolve (imagem filtrada, [(chave, título, ativo, imagem), ...])."""
        image = frame
        steps = []
        for panel in self.sub_panels():
            image = panel.apply(image, roi, mask)
            steps.append((panel.key, panel.title, panel.is_enabled(), image))
        return image, steps
