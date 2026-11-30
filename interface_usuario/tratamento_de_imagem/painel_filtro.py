"""Base comum das interfaces dos filtros: «Ativar», zona de aplicação e ROI."""
import numpy as np
from PySide6.QtWidgets import QCheckBox
from ferramentas.tratamento_de_imagem.zona_aplicacao import SCOPE_ROI, apply_to_scope
from interface_usuario.outros.comum.painel_base import (
    Panel, hint, make_combo,
)


class FilterPanel(Panel):
    """Base: caixa «Ativar», zona de aplicação e função de filtragem."""

    key = ""

    def __init__(self, title: str, description: str, enable_text: str,
                 heavy: bool = False):
        super().__init__(title, description)
        self.chk_enable = QCheckBox(enable_text)
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)
        self.cmb_scope = make_combo(["Imagem completa", "Apenas dentro da ROI"])
        self.cmb_scope.currentIndexChanged.connect(self.emit_changed)
        self.form = self.add_group("Parâmetros")
        self.form.addRow("Aplicar a:", self.cmb_scope)
        self.add_roi_selector(self.form)
        self.lbl_status = hint("")
        if heavy:
            self._root.addWidget(
                hint(
                    "Operação pesada: com a câmara em direto pode reduzir a "
                    "fluidez. Usar uma ROI acelera o cálculo."
                )
            )
        self._root.addWidget(self.lbl_status)

    def _operation(self):
        """Devolve uma função BGR -> BGR com os parâmetros atuais."""
        raise NotImplementedError

    def _connect(self, *widgets):
        """Liga a alteração dos controlos ao sinal `changed`."""
        for widget in widgets:
            signal = (
                widget.valueChanged
                if hasattr(widget, "valueChanged")
                else widget.currentIndexChanged
            )
            signal.connect(self.emit_changed)

    def apply(self, image: np.ndarray, roi, mask) -> np.ndarray:
        """Aplica o filtro (se ativo) a cada entrada da aba e devolve a imagem."""
        if not self.is_enabled():
            self.lbl_status.setText("")
            return image
        return self.apply_entries(
            image, lambda img: self._apply_one(img, roi, mask)
        )

    def _apply_one(self, image: np.ndarray, roi, mask) -> np.ndarray:
        """Aplica o filtro à imagem inteira ou só à ROI."""
        scope = self.cmb_scope.currentIndex()
        roi, mask = self.resolve_roi(roi, mask)
        if scope == SCOPE_ROI and roi is None:
            self.lbl_status.setText(
                "Desenha uma ROI ou escolhe a imagem completa."
            )
            return image
        self.lbl_status.setText("Filtro aplicado.")
        return apply_to_scope(image, self._operation(), scope, roi, mask)
