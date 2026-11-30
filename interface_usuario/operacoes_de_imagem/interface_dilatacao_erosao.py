"""Morphological dilation and erosion panel."""
import numpy as np
from PySide6.QtWidgets import QCheckBox

from ferramentas.operacoes_de_imagem.binarizacao import SCOPE_ROI
from ferramentas.operacoes_de_imagem.dilatacao_erosao import (
    MORPH_DILATE,
    MORPH_ERODE,
    apply_morphology,
)
from interface_usuario.outros.comum.painel_base import Panel, hint, make_combo, make_spin


class MorphologyPanel(Panel):
    """Aba «Dilatação/erosão»: operações morfológicas na imagem binária."""
    def __init__(self):
        super().__init__(
            "Dilatação/erosão",
            "Altera a espessura das estruturas claras ou escuras da imagem.",
        )
        self.chk_enable = QCheckBox("Ativar dilatação/erosão")
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)

        self.cmb_scope = make_combo(["Imagem completa", "Apenas dentro da ROI"])
        self.cmb_operation = make_combo(["Dilatação", "Erosão"])
        self.spin_kernel = make_spin(1, 31, 3)
        self.spin_kernel.setSingleStep(2)
        self.spin_iterations = make_spin(1, 20, 1)
        self.cmb_scope.currentIndexChanged.connect(self.emit_changed)
        self.cmb_operation.currentIndexChanged.connect(self.emit_changed)
        self.spin_kernel.valueChanged.connect(self.emit_changed)
        self.spin_iterations.valueChanged.connect(self.emit_changed)

        form = self.add_group("Parâmetros")
        form.addRow("Aplicar a:", self.cmb_scope)
        self.add_roi_selector(form)
        form.addRow("Operação:", self.cmb_operation)
        form.addRow("Tamanho do kernel:", self.spin_kernel)
        form.addRow("Iterações:", self.spin_iterations)
        self.lbl_status = hint("")
        self._root.addWidget(self.lbl_status)
        self.finish()

    def apply(
        self,
        image: np.ndarray,
        roi,
        mask,
        force: bool = False,
        scope_override: int | None = None,
    ) -> np.ndarray:
        """Aplica a operação morfológica (a cada entrada da aba) e devolve a imagem."""
        if not self.is_enabled() and not force:
            self.lbl_status.setText("")
            return image
        return self.apply_entries(
            image,
            lambda img: self._apply_one(img, roi, mask, scope_override),
            force,
        )

    def _apply_one(self, image, roi, mask, scope_override=None) -> np.ndarray:
        """Aplica a operação a uma imagem com os parâmetros atuais (na imagem ou na
        ROI).
        """
        scope = (
            self.cmb_scope.currentIndex()
            if scope_override is None
            else scope_override
        )
        roi, mask = self.resolve_roi(roi, mask)
        if scope == SCOPE_ROI and roi is None:
            self.lbl_status.setText(
                "Desenha uma ROI ou escolhe a imagem completa."
            )
            return image
        self.lbl_status.setText(
            "Dilatação aplicada." if self.cmb_operation.currentIndex() == 0
            else "Erosão aplicada."
        )
        return apply_morphology(
            image,
            operation=(
                MORPH_DILATE
                if self.cmb_operation.currentIndex() == 0
                else MORPH_ERODE
            ),
            kernel_size=self.spin_kernel.value(),
            iterations=self.spin_iterations.value(),
            scope=scope,
            roi=roi,
            roi_mask=mask,
        )
