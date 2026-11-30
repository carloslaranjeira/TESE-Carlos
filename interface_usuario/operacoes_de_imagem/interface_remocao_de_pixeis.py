"""Pixel and connected-region cleanup panel."""
import numpy as np
from PySide6.QtWidgets import QCheckBox, QLabel

from ferramentas.operacoes_de_imagem.binarizacao import SCOPE_FULL, SCOPE_ROI
from ferramentas.operacoes_de_imagem.remocao_de_pixeis import (
    REMOVE_ABOVE, REMOVE_BELOW, REMOVE_BLACK, REMOVE_WHITE,
    remove_components_by_area, remove_pixels_in_range,
)
from interface_usuario.outros.comum.painel_base import Panel, hint, make_combo, make_dspin, make_spin


class TreatmentPanel(Panel):
    """Aba «Remoção de píxeis»: remove componentes por área ou píxeis num intervalo de
    valores.
    """
    WHOLE_SCOPE = 1
    SCALED_FIELDS = {"spin_area": 2}
    def __init__(self):
        super().__init__(
            "Remoção de píxeis",
            "Remove píxeis por intensidade ou regiões por área (ruído, manchas).",
        )
        self.chk_enable = QCheckBox("Ativar remoção")
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)

        self.cmb_scope = make_combo(["Apenas dentro da ROI", "Imagem completa"])
        self.cmb_method = make_combo(["Por índice de intensidade", "Por área de regiões"])
        self.cmb_method.currentIndexChanged.connect(self._on_method)
        self.cmb_scope.currentIndexChanged.connect(self.emit_changed)

        # Remove os píxeis com intensidade entre o mínimo e o máximo.
        self.spin_min_intensity = make_spin(0, 255, 0)
        self.spin_max_intensity = make_spin(0, 255, 127)
        self.spin_area = make_dspin(0, 10_000_000, 100, 4, 1.0, " px²")
        self.cmb_area_color = make_combo(["Pretos", "Brancos"])
        self.cmb_area_direction = make_combo(
            ["Remover regiões abaixo da área", "Remover regiões acima da área"]
        )
        for w in (self.spin_min_intensity, self.spin_max_intensity, self.spin_area):
            w.valueChanged.connect(self.emit_changed)
        for w in (self.cmb_area_color, self.cmb_area_direction):
            w.currentIndexChanged.connect(self.emit_changed)

        form = self.add_group("Parâmetros")
        form.addRow("Aplicar a:", self.cmb_scope)
        self.add_roi_selector(form)
        form.addRow("Método:", self.cmb_method)
        self._rows = {
            "intensity": [
                (QLabel("Limiar mínimo (0–255):"), self.spin_min_intensity),
                (QLabel("Limiar máximo (0–255):"), self.spin_max_intensity),
            ],
            "area": [
                (QLabel("Cor a remover:"), self.cmb_area_color),
                (QLabel("Área de referência:"), self.spin_area),
                (QLabel("Critério:"), self.cmb_area_direction),
            ],
        }
        for rows in self._rows.values():
            for label, field in rows:
                form.addRow(label, field)

        self.lbl_status = hint("")
        self._root.addWidget(self.lbl_status)
        self.finish()
        self._on_method()

    def on_entry_loaded(self):
        """Depois de carregar uma entrada: mostra só os controlos do método."""
        area_mode = self.cmb_method.currentIndex() == 1
        for key, rows in self._rows.items():
            visible = (key == "area") == area_mode
            for label, field in rows:
                label.setVisible(visible)
                field.setVisible(visible)

    def _on_method(self, *_):
        """Mudou o método: mostra os controlos dele e emite `changed`."""
        area_mode = self.cmb_method.currentIndex() == 1
        for key, rows in self._rows.items():
            visible = (key == "area") == area_mode
            for label, field in rows:
                label.setVisible(visible)
                field.setVisible(visible)
        self.changed.emit()

    def apply(self, image: np.ndarray, roi, mask, force: bool = False) -> np.ndarray:
        """Aplica a remoção (a cada entrada da aba) e devolve a imagem."""
        if not self.is_enabled() and not force:
            self.lbl_status.setText("")
            return image
        return self.apply_entries(
            image, lambda img: self._apply_one(img, roi, mask), force
        )

    def _apply_one(self, image: np.ndarray, roi, mask) -> np.ndarray:
        """Aplica a remoção a uma imagem com os parâmetros atuais (na imagem ou na ROI)."""
        scope = SCOPE_ROI if self.cmb_scope.currentIndex() == 0 else SCOPE_FULL
        roi, mask = self.resolve_roi(roi, mask)
        if scope == SCOPE_ROI and roi is None:
            self.lbl_status.setText("Desenha uma ROI para aplicar o tratamento.")
            return image
        self.lbl_status.setText("Aplicado depois da binarização, se estiver ativa.")

        if self.cmb_method.currentIndex() == 0:
            low, high = self.spin_min_intensity.value(), self.spin_max_intensity.value()
            if low > high:
                self.lbl_status.setText("O limiar mínimo é maior do que o máximo.")
                return image
            self.lbl_status.setText(
                f"Remove os píxeis com intensidade entre {low} e {high} "
                "(depois da binarização, se estiver ativa).")
            return remove_pixels_in_range(
                image, low, high, scope=scope, roi=roi, roi_mask=mask,
            )
        return remove_components_by_area(
            image,
            area_threshold=self.to_px(self.spin_area.value(), 2),
            direction=REMOVE_BELOW if self.cmb_area_direction.currentIndex() == 0 else REMOVE_ABOVE,
            color=REMOVE_BLACK if self.cmb_area_color.currentIndex() == 0 else REMOVE_WHITE,
            scope=scope, roi=roi, roi_mask=mask,
        )
