"""Binarization controls and image-processing adapter."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QSlider

from ferramentas.operacoes_de_imagem.binarizacao import (
    BIN_MODES,
    MODE_MANUAL,
    SCOPES,
    apply_binarization,
)
from interface_usuario.outros.comum.painel_base import Panel, make_combo


class BinarizationPanel(Panel):
    """Aba «Binarização»: limiar manual ou automático, na imagem ou só na ROI."""
    def __init__(self):
        super().__init__(
            "Binarização",
            "Converte a imagem para preto e branco a partir de um limiar de intensidade.",
        )
        self.chk_enable = QCheckBox("Ativar binarização")
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)

        self.cmb_scope = make_combo(SCOPES)
        self.cmb_scope.currentIndexChanged.connect(self.emit_changed)
        self.cmb_mode = make_combo(BIN_MODES)
        self.cmb_mode.currentIndexChanged.connect(self._on_mode)
        self.sld_thresh = QSlider(Qt.Horizontal)
        self.sld_thresh.setRange(0, 255)
        self.sld_thresh.setValue(128)
        self.sld_thresh.valueChanged.connect(self._on_thresh)
        self.lbl_thresh = QLabel("Limiar: 128")
        self.chk_invert = QCheckBox("Inverter (objeto claro ↔ escuro)")
        self.chk_invert.toggled.connect(self.emit_changed)

        form = self.add_group("Parâmetros")
        form.addRow("Aplicar a:", self.cmb_scope)
        self.add_roi_selector(form)
        form.addRow("Método:", self.cmb_mode)
        form.addRow(self.lbl_thresh)
        form.addRow(self.sld_thresh)
        form.addRow(self.chk_invert)
        self.finish()

    def on_entry_loaded(self):
        """Depois de carregar uma entrada: atualiza os controlos ao modo."""
        manual = self.cmb_mode.currentIndex() == MODE_MANUAL
        self.sld_thresh.setEnabled(manual)
        self.lbl_thresh.setEnabled(manual)
        self.lbl_thresh.setText(f"Limiar: {self.sld_thresh.value()}")

    def _on_mode(self, *_):
        """Mudou o modo: o limiar só se edita no modo manual."""
        manual = self.cmb_mode.currentIndex() == MODE_MANUAL
        self.sld_thresh.setEnabled(manual)
        self.lbl_thresh.setEnabled(manual)
        self.changed.emit()

    def _on_thresh(self, value: int):
        """Mudou o limiar: atualiza o texto e emite `changed`."""
        self.lbl_thresh.setText(f"Limiar: {value}")
        self.changed.emit()

    def analysis_threshold(self) -> int:
        """Limiar usado pelas ferramentas de análise (127 se a imagem já é binária)."""
        return 127 if self.is_enabled() else self.sld_thresh.value()

    def apply(
        self,
        frame: np.ndarray,
        roi,
        mask,
        force: bool = False,
        scope_override: int | None = None,
    ) -> np.ndarray:
        """Aplica a binarização (a cada entrada da aba) e devolve a imagem binária."""
        if not self.is_enabled() and not force:
            return frame
        return self.apply_entries(
            frame,
            lambda img: self._apply_one(img, roi, mask, scope_override),
            force,
        )

    def _apply_one(self, frame, roi, mask, scope_override=None) -> np.ndarray:
        """Binariza uma imagem com os parâmetros atuais (na imagem ou na ROI)."""
        roi, mask = self.resolve_roi(roi, mask)
        return apply_binarization(
            frame,
            scope=(
                self.cmb_scope.currentIndex()
                if scope_override is None
                else scope_override
            ),
            mode=self.cmb_mode.currentIndex(),
            thresh=self.sld_thresh.value(),
            invert=self.chk_invert.isChecked(),
            roi=roi,
            roi_mask=mask,
        )
