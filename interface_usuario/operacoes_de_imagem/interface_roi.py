"""Region-of-interest panel."""
import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QRadioButton, QWidget,
)

from interface_usuario.outros.janela_imagem.tela_imagem import ROI_SHAPES
from ferramentas.operacoes_de_imagem.roi import crop
from interface_usuario.outros.comum.painel_base import Panel, RoiImageWindow, action_button, hint, preview_label, show_in_label
from interface_usuario.outros.janela_programacao.programa import update_written_roi


class RoiPanel(Panel):
    """Aba «ROI»: forma, modo e comportamento (fixa/adaptativa) das regiões de
    interesse.
    """
    shape_changed = Signal(str)
    mode_changed = Signal(str)
    behavior_changed = Signal()
    roi_selected = Signal(str)
    roi_add_requested = Signal()

    def __init__(self, act_draw: QAction):
        super().__init__(
            "Região de interesse (ROI)",
            "Define a zona da imagem onde as ferramentas vão trabalhar.",
        )
        self.cmb_behavior = QComboBox()
        self.cmb_behavior.addItem("ROI fixa", "fixed")
        self.cmb_behavior.addItem("ROI adaptativa", "adaptive")
        self.cmb_behavior.currentIndexChanged.connect(self._on_behavior)
        self.chk_center = QCheckBox("Centrar a ROI no centroide")
        self.chk_center.setVisible(False)
        self.chk_center.toggled.connect(lambda *_: self.behavior_changed.emit())

        self.cmb_shape = QComboBox()
        for name, value in ROI_SHAPES:
            self.cmb_shape.addItem(name, value)
        self.cmb_shape.currentIndexChanged.connect(self._on_shape)

        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("ROI única", "single")
        self.cmb_mode.addItem("Área entre duas ROIs", "difference")
        self.cmb_mode.currentIndexChanged.connect(self._on_mode)

        self.lbl_help = hint("")
        self.lbl_info = QLabel("ROI: -")
        self.lbl_preview = preview_label(250, 190, "Pré-visualização da ROI")
        
        # Dicionário para guardar uma janela independente por cada ROI (ex: {'A': janela, 'B': janela})
        self._roi_windows: dict[str, RoiImageWindow] = {}

        self._active_name = "A"
        self._roi_radios: dict[str, QRadioButton] = {}
        self._roi_group = QButtonGroup(self)
        self._roi_group.setExclusive(True)
        self._roi_list = QWidget()
        self._roi_list_layout = QGridLayout(self._roi_list)
        self._roi_list_layout.setContentsMargins(0, 0, 0, 0)
        self._roi_list_layout.setSpacing(6)
        self.btn_add_roi = QPushButton("Adicionar ROI")
        self.btn_add_roi.clicked.connect(self.roi_add_requested.emit)
        roi_buttons = QWidget()
        roi_buttons_layout = QHBoxLayout(roi_buttons)
        roi_buttons_layout.setContentsMargins(0, 0, 0, 0)
        roi_buttons_layout.addWidget(self.btn_add_roi)

        form = self.add_group("ROIs")
        form.addRow(
            hint(
                "Podes desenhar várias ROIs (A, B, C...). A ROI selecionada "
                "é a que se edita e a que as ferramentas usam. Também podes "
                "selecioná-la com duplo clique sobre ela na imagem; depois, "
                "com o botão direito, podes definir o ângulo (Phi) ou "
                "remover a ROI."
            )
        )
        form.addRow("ROI a editar:", self._roi_list)
        form.addRow(roi_buttons)
        self.set_rois(["A"], "A", "single")

        form = self.add_group("Desenho")
        form.addRow("Comportamento:", self.cmb_behavior)
        form.addRow(
            hint(
                "ROI adaptativa: acompanha a peça pelo centroide "
                "(detect_centroid no Run), mantendo a posição e a rotação "
                "relativas a ela; o ângulo vem do eixo principal da peça."
            )
        )
        form.addRow(self.chk_center)
        form.addRow("Modo:", self.cmb_mode)
        form.addRow("Figura:", self.cmb_shape)
        form.addRow(action_button(act_draw))
        form.addRow(self.lbl_help)

        form = self.add_group("ROI atual")
        form.addRow(self.lbl_info)
        form.addRow(self.lbl_preview)
        self.finish()
        self._on_shape()
        self._on_mode()

    def shape(self) -> str:
        """Forma escolhida para a próxima ROI."""
        return self.cmb_shape.currentData()

    def is_adaptive(self) -> bool:
        """True se a ROI segue a peça (adaptativa)."""
        return self.cmb_behavior.currentData() == "adaptive"

    def is_centered(self) -> bool:
        """Centrar só existe a seguir o centroide (Row/Column = CentroidRow,
        CentroidColumn no gen_roi)."""
        return self.is_adaptive() and self.chk_center.isChecked()

    def show_behavior(self, adaptive: bool, centered: bool):
        """Mostra o comportamento de uma ROI (a selecionada), sem emitir
        sinais: não muda o código de nenhuma ROI."""
        with QSignalBlocker(self.cmb_behavior), QSignalBlocker(self.chk_center):
            self.cmb_behavior.setCurrentIndex(
                self.cmb_behavior.findData("adaptive" if adaptive else "fixed")
            )
            self.chk_center.setChecked(bool(adaptive and centered))
        self.chk_center.setVisible(adaptive)

    def follows_rotation(self) -> bool:
        """A ROI adaptativa acompanha sempre a posição e a rotação da peça
        (ângulo do centroide pelos momentos)."""
        return self.is_adaptive()

    def _on_behavior(self, *_):
        """Mudou o comportamento da ROI: mostra as opções e emite o sinal."""
        adaptive = self.is_adaptive()
        self.chk_center.setVisible(adaptive)
        if not adaptive and self.chk_center.isChecked():
            with QSignalBlocker(self.chk_center):
                self.chk_center.setChecked(False)
        self.behavior_changed.emit()

    def _on_shape(self, *_):
        """Mudou a forma: atualiza a ajuda e emite o sinal."""
        self._update_help()
        self.shape_changed.emit(self.shape())

    def _update_help(self):
        """Texto de ajuda sobre como desenhar a forma/modo escolhidos."""
        shape = self.shape()
        if self.cmb_mode.currentData() == "difference":
            instructions = {
                "polygon": "Clica nos vértices e faz duplo clique para fechar cada ROI.",
                "circle": "Clica no centro e arrasta para definir cada círculo.",
            }
            self.lbl_help.setText(
                "Desenha primeiro a ROI exterior e depois a interior. "
                + instructions.get(
                    shape,
                    "Arrasta para definir cada ROI.",
                )
            )
        elif shape == "polygon":
            self.lbl_help.setText(
                "Clica nos vértices e faz duplo clique para fechar (mínimo 3 pontos)."
            )
        elif shape == "circle":
            self.lbl_help.setText(
                "Clica no centro e arrasta para definir o raio do círculo."
            )
        else:
            self.lbl_help.setText("Com o modo ativo, arrasta o rato sobre a imagem.")
        self.lbl_help.setText(
            self.lbl_help.text()
            + " Para editar, desativa o desenho e faz duplo clique na ROI; depois arrasta-a ou usa os pontos de controlo."
        )

    def set_rois(self, names: list[str], active: str, mode: str):
        """Atualiza o seletor de ROIs (chamado quando o canvas muda)."""
        self._active_name = active
        for radio in self._roi_radios.values():
            self._roi_group.removeButton(radio)
            self._roi_list_layout.removeWidget(radio)
            radio.deleteLater()
        self._roi_radios.clear()
        
        # Remove janelas de ROIs que já não existem
        for name in list(self._roi_windows.keys()):
            if name not in names:
                self._roi_windows[name].close()
                del self._roi_windows[name]

        for position, name in enumerate(names):
            radio = QRadioButton(f"ROI {name}")
            radio.setChecked(name == active)
            radio.toggled.connect(
                lambda checked, n=name: checked and self.roi_selected.emit(n)
            )
            self._roi_group.addButton(radio)
            self._roi_list_layout.addWidget(radio, position // 3, position % 3)
            self._roi_radios[name] = radio
        # Sincroniza o modo (única / entre duas) sem limpar a ROI.
        index = self.cmb_mode.findData(mode)
        if index >= 0 and index != self.cmb_mode.currentIndex():
            self.cmb_mode.blockSignals(True)
            self.cmb_mode.setCurrentIndex(index)
            self.cmb_mode.blockSignals(False)
            self._update_help()

    def _on_mode(self, *_):
        """Mudou o modo de desenho da ROI: emite o sinal e atualiza a ajuda."""
        self.mode_changed.emit(self.cmb_mode.currentData())
        self._on_shape()

    def update_info(self, image: np.ndarray | None, roi, mask, shape_name: str | None):
        """Mostra a pré-visualização e a informação da ROI ativa."""
        if roi is None or image is None:
            self.lbl_info.setText(
                f"ROI {self._active_name}: {shape_name}"
                if shape_name else f"ROI {self._active_name}: -"
            )
            show_in_label(self.lbl_preview, None, "Pré-visualização da ROI")
            return

        x, y, w, h = roi
        self.lbl_info.setText(
            f"ROI {self._active_name} ({shape_name}): x={x} y={y}\n"
            f"largura={w} altura={h}"
        )
        part = crop(image, roi)
        if part.size and mask is not None and mask.shape[:2] == part.shape[:2]:
            part = np.where(mask[:, :, None] > 0, part, 0).astype(np.uint8)
        
        show_in_label(self.lbl_preview, part, "Pré-visualização da ROI")


class RoiMixin:
    """Tudo o que a janela principal faz com as ROIs: várias ROIs, desenho e ROI adaptativa.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    @staticmethod
    def _roi_only_view(image: np.ndarray, roi, roi_mask) -> np.ndarray:
        """Recorte da ROI (fora da forma da ROI fica preto)."""
        x, y, width, height = roi
        part = image[y : y + height, x : x + width]
        if part.size == 0:
            return image
        if roi_mask is not None and roi_mask.shape[:2] == part.shape[:2]:
            inside = roi_mask > 0
            if part.ndim == 3:
                inside = inside[:, :, None]
            part = np.where(inside, part, 0).astype(part.dtype)
        return part.copy()

    def _open_roi_window(self, name: str | None = None):
        """Abre a janela com o recorte da ROI."""
        name = name or self.canvas.active_roi_name()
        roi, mask = self.canvas.roi_and_mask(name)
        if self.frame is None or roi is None:
            return
        image = self._roi_only_view(self.frame, roi, mask)
        self.image_windows.open(f"roi:{name}", f"ROI {name}", image)

    # ------------------------------------------------------------------
    # Várias ROIs
    # ------------------------------------------------------------------
    def _roi_tool_panels(self) -> list:
        """Painéis das ferramentas que têm escolha de ROI."""
        return [
            self.bin_panel,
            self.treatment_panel,
            self.morphology_panel,
            *self.filter_panel.sub_panels(),
        ]

    def roi_behavior(self, name: str) -> tuple[bool, bool]:
        """(adaptativa, centrada) da ROI: o que o gen_roi dela escreve. Cada
        ROI tem o seu (fica o da aba quando a ROI aparece; muda-se na aba
        com a ROI selecionada ou na própria linha gen_roi)."""
        behaviors = self.__dict__.setdefault("roi_behaviors", {})
        if name not in behaviors:
            behaviors[name] = (self.roi_panel.is_adaptive(), self.roi_panel.is_centered())
        return behaviors[name]

    def set_roi_behavior(self, name: str, adaptive: bool, centered: bool):
        """Muda só o comportamento dessa ROI (as outras ficam como estão)."""
        self.__dict__.setdefault("roi_behaviors", {})[name] = (
            bool(adaptive), bool(adaptive and centered)
        )
        if name == self.canvas.active_roi_name():
            self.roi_panel.show_behavior(adaptive, centered)

    def _sync_roi_selector(self):
        """Atualiza a lista de ROIs da aba e das ferramentas."""
        behaviors = self.__dict__.setdefault("roi_behaviors", {})
        names = set(self.canvas.roi_names())
        for name in [n for n in behaviors if n not in names]:
            del behaviors[name]     # ROI apagada: a letra volta a ser nova
        active = self.canvas.active_roi_name()
        if active:
            self.roi_panel.show_behavior(*self.roi_behavior(active))
        self.roi_panel.set_rois(
            self.canvas.visible_roi_names(),
            self.canvas.active_roi_name(),
            self.canvas.roi_mode(),
        )
        self.measurement_panel.page_caliper.set_roi_names(self.canvas.roi_names())
        for panel in self._roi_tool_panels():
            panel.roi_resolver = self.canvas.roi_and_mask
            panel.roi_picker = lambda name, p=panel: self._pick_panel_roi(p, name)
            panel.sync_roi_names(
                self.canvas.roi_names(), self.canvas.active_roi_name()
            )

    def _pick_panel_roi(self, panel, name: str):
        """Escolhe a ROI em edição numa ferramenta, sem mexer nas outras."""
        panel.set_current_roi(name)
        self._refresh()

    def _on_add_roi(self):
        """«Adicionar ROI»: começa a desenhar uma nova ROI."""
        if self.canvas.add_roi() is None:
            return
        self._select_panel(self.roi_panel)
        if self.act_draw.isEnabled() and not self.act_draw.isChecked():
            self.act_draw.setChecked(True)
        self.statusBar().showMessage(
            f"ROI {self.canvas.active_roi_name()} criada: desenha-a na imagem."
        )

    def _reset_adaptive_reference(self):
        """A posição desenhada passa a ser a referência da ROI adaptativa."""
        self._adaptive_ref = None
        self._adaptive_last_angle = None
        self.canvas.reset_adaptive_base()

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Ângulo em (-180, 180]."""
        return -((-angle + 180.0) % 360.0 - 180.0)

    def _continuous_angle(self, phi: float | None, ambiguous: bool) -> float | None:
        """Ângulo da peça sem saltos: numa peça simétrica (ambiguidade de
        180°) escolhe o mais próximo do anterior; sem ângulo (forma sem eixo)
        mantém o anterior."""
        last = self._adaptive_last_angle
        if phi is None:
            return last
        if ambiguous and last is not None:
            phi = min(
                (phi, phi + 180.0),
                key=lambda a: abs(self._wrap_angle(a - last)),
            )
        phi = self._wrap_angle(phi)
        self._adaptive_last_angle = phi
        return phi

    def _follow_part(self, x: float, y: float, phi: float | None, ambiguous: bool):
        """ROI adaptativa: acompanha a peça (posição e, se escolhido, rotação).

        A referência é a pose da peça na primeira deteção depois de desenhar a
        ROI. Não centrada: a ROI roda em torno do centro da peça de referência
        e desloca-se com ela (fica presa à peça). Centrada: fica centrada na
        peça e roda em torno do seu próprio centro."""
        # O comportamento de cada ROI é o escrito no seu gen_roi executado
        # no Run (não o da aba).
        modes = self.__dict__.get("script_roi_modes") or {}
        existing = set(self.canvas.roi_names())
        adaptive = [n for n, (a, _c) in modes.items() if a and n in existing]
        if not adaptive:
            return
        centered = [n for n in adaptive if modes[n][1]]
        plain = [n for n in adaptive if not modes[n][1]]
        # A ROI adaptativa acompanha sempre a posição e a rotação da peça.
        angle = self._continuous_angle(phi, ambiguous)
        if self._adaptive_ref is None:
            self._adaptive_ref = (x, y, angle)
            if not centered:
                return      # as ROIs estão onde foram desenhadas
        rx, ry, ra = self._adaptive_ref
        if ra is None and angle is not None:
            # A referência não tinha ângulo (ex.: forma sem eixo): o primeiro
            # ângulo conhecido passa a ser o de referência.
            ra = angle
            self._adaptive_ref = (rx, ry, ra)
        turn = self._wrap_angle(angle - ra) if angle is not None and ra is not None else 0.0
        if centered:
            self.canvas.set_adaptive_center(x, y, angle=turn, names=centered)
        if plain:
            self.canvas.set_adaptive_offset(
                x - rx, y - ry, angle=turn, pivot=(rx, ry), names=plain
            )

    def _on_roi_changed(self):
        """A ROI mudou: redesenha (e refaz a análise ao largar o rato)."""
        if self.canvas.is_drawing():
            # A desenhar: só a tela se redesenha. A análise e o programa são
            # refeitos uma vez, ao largar o rato (antes eram refeitos a cada
            # movimento, e o programa era aplicado a meio do desenho).
            self.canvas.update()
            return
        if not self.__dict__.get("_script_running"):
            # ROI mudada à mão (não pelo Run): o código gerado volta a segui-la.
            from interface_usuario.outros.janela_programacao.programa import drop_run_rois
            drop_run_rois(self)
        self._reset_adaptive_reference()
        self._reset_inspection_tracking()
        self._refresh()

    def _on_roi_edited(self, name: str):
        """ROI criada por um gen_roi escrito à mão, mudada com o rato: os
        novos valores passam para o código (senão o próximo Run repunha-a)."""
        if name not in (self.__dict__.get("script_rois") or ()):
            return
        if update_written_roi(self, name):
            self.statusBar().showMessage(
                f"ROI {name} atualizada no código do programa (gen_roi)."
            )

    def _on_roi_behavior_changed(self):
        """Mudou fixa/adaptativa na aba: muda só o gen_roi da ROI selecionada
        e repõe as ROIs desenhadas e a referência."""
        active = self.canvas.active_roi_name()
        if active:
            self.set_roi_behavior(
                active, self.roi_panel.is_adaptive(), self.roi_panel.is_centered()
            )
        self._set_program_executed(False)
        # A ROI volta à posição desenhada antes de mudar a referência.
        self.canvas.set_adaptive_offset(0, 0)
        self._reset_adaptive_reference()
        self._refresh(force_analysis=True)

    def _on_draw_toggled(self, enabled: bool):
        """Liga/desliga o desenho da ROI na imagem."""
        self.canvas.set_draw_enabled(enabled)
        self.act_draw.setText("A desenhar... (clica para parar)" if enabled else "Desenhar ROI")
        if enabled:
            self._select_panel(self.roi_panel)

    def _on_tab_changed(self):
        """Saiu do separador da ROI: termina o desenho."""
        if (
            self.tabs.currentWidget() is not self.processing_page
            and self.act_draw.isChecked()
        ):
            self.act_draw.setChecked(False)

    def _on_processing_tab_changed(self):
        """Saiu da subaba da ROI: termina o desenho."""
        if (
            self.tabs.currentWidget() is self.processing_page
            and self.processing_tabs.currentWidget() is not self.roi_panel
            and self.act_draw.isChecked()
        ):
            self.act_draw.setChecked(False)
