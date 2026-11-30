"""Shared widgets and base classes for the application panels."""
import time

import numpy as np
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QDialog, QFormLayout, QGroupBox,
    QLabel, QSizePolicy, QSlider, QSpinBox,
    QToolButton, QVBoxLayout, QWidget,
)

from ferramentas.comum import Context, Overlay, Result
from interface_usuario.outros.janela_imagem.tela_imagem import bgr_to_qimage
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, page_layout,
)

MUTED = "color: #5b6573;"
_STATE_TYPES = (QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox, QSlider)
_STATE_SKIP: set[str] = set()

def make_spin(lo: int, hi: int, value: int, suffix: str = "") -> QSpinBox:
    """Cria uma caixa numérica inteira com limites, valor e sufixo."""
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    return s


def make_dspin(lo: float, hi: float, value: float, decimals: int = 2,
               step: float = 0.1, suffix: str = "") -> QDoubleSpinBox:
    """Cria uma caixa numérica decimal com limites, valor, casas decimais, passo e
    sufixo.
    """
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    return s


def convert_scaled(value: float, old: float | None, new: float | None, power: int) -> float:
    """Converte um comprimento (power=1) ou uma área (power=2) da escala
    `old` para a escala `new` (mm/px; None = píxeis)."""
    px = value if old is None else value / old ** power
    return px if new is None else px * new ** power


def unit_suffix(mm_per_px: float | None, power: int) -> str:
    """Sufixo da unidade (« mm»/« px», com potência 2 para áreas)."""
    unit = "mm" if mm_per_px is not None else "px"
    return f" {unit}²" if power == 2 else f" {unit}"


def make_combo(items: list[str]) -> QComboBox:
    """Cria uma caixa de escolha com os itens dados."""
    c = QComboBox()
    c.addItems(items)
    return c


def hint(text: str) -> QLabel:
    """Texto de ajuda discreto, com quebra de linha."""
    return description_label(text)


def action_button(action: QAction) -> QToolButton:
    """Botão que partilha estado e texto com uma ação da barra de ferramentas."""
    button = QToolButton()
    button.setDefaultAction(action)
    button.setToolButtonStyle(Qt.ToolButtonTextOnly)
    button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    button.setMinimumHeight(30)
    return button


def preview_label(width: int, height: int, text: str) -> QLabel:
    """Cria o rótulo de pré-visualização com tamanho fixo e texto inicial."""
    label = QLabel(text)
    label.setFixedSize(width, height)
    label.setAlignment(Qt.AlignCenter)
    label.setStyleSheet("background:#222;color:#aaa;")
    return label


def show_in_label(label: QLabel, image: np.ndarray | None, placeholder: str):
    """Mostra a imagem no rótulo (ou o texto, se não houver imagem)."""
    if image is None or image.size == 0:
        label.setPixmap(QPixmap())
        label.setText(placeholder)
        return
    pix = QPixmap.fromImage(bgr_to_qimage(image)).scaled(
        label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
    )
    label.setPixmap(pix)


class RoiImageWindow(QDialog):
    """Janela simples que mostra uma imagem (ex.: o recorte da ROI) ajustada ao tamanho."""
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Imagem da ROI")
        self.setMinimumSize(240, 180)
        self.resize(640, 480)
        self._image: QPixmap | None = None
        self.label = QLabel("Desenha uma ROI para a visualizar.")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("background:#222;color:#aaa;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)

    def set_image(self, image: np.ndarray | None):
        """Mostra a imagem dada (ou um texto, se None)."""
        if image is None or image.size == 0:
            self._image = None
            self.label.setPixmap(QPixmap())
            self.label.setText("Desenha uma ROI para a visualizar.")
            return
        self._image = QPixmap.fromImage(bgr_to_qimage(image))
        self.label.setText("")
        self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)

    def _update_pixmap(self):
        """Ajusta a imagem ao tamanho atual da janela."""
        if self._image is None or self.label.width() <= 0 or self.label.height() <= 0:
            return
        self.label.setPixmap(
            self._image.scaled(
                self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )


class Panel(QWidget):
    """Página de uma ferramenta: título, descrição e grupos de parâmetros."""

    changed = Signal()
    WHOLE_SCOPE = 0     # índice de «imagem completa» em cmb_scope
    _only_entry = None  # se definido, só esta ROI é aplicada/gerada

    def __init__(self, title: str, description: str = ""):
        super().__init__()
        self.title = title
        self._root = page_layout(self)
        add_header(self._root, title, description)

    def add_group(self, title: str) -> QFormLayout:
        """Cria um grupo com layout de formulário (rótulo | campo)."""
        return add_group(self._root, title)

    def emit_changed(self, *_):
        """Emite `changed` (um parâmetro da aba mudou)."""
        self.changed.emit()

    # ---------- calibração (px <-> mm) ----------
    # Controlos com comprimentos (1) ou áreas (2) que seguem a calibração:
    # sem calibração estão em px/px², com calibração em mm/mm².
    SCALED_FIELDS: dict[str, int] = {}
    mm_per_px: float | None = None

    def to_px(self, value: float, power: int) -> float:
        """Valor do controlo (na unidade mostrada) em píxeis."""
        return convert_scaled(value, self.mm_per_px, None, power)

    def set_measurement_scale(self, mm_per_px: float | None):
        """A calibração mudou: converte os valores (o mesmo tamanho real) e
        muda as unidades mostradas."""
        old = self.mm_per_px
        self.mm_per_px = mm_per_px
        if not self.SCALED_FIELDS:
            return
        changed = old != mm_per_px
        entries = getattr(self, "_entries", None)
        if changed and entries is not None:
            self.commit()
            for state in [*entries.values(), getattr(self, "_defaults", {})]:
                for name, power in self.SCALED_FIELDS.items():
                    if name in state:
                        state[name] = convert_scaled(state[name], old, mm_per_px, power)
        for name, power in self.SCALED_FIELDS.items():
            widget = getattr(self, name)
            blocker = QSignalBlocker(widget)
            widget.setSuffix(unit_suffix(mm_per_px, power))
            if changed and entries is None:
                widget.setValue(convert_scaled(widget.value(), old, mm_per_px, power))
            del blocker
        if changed and entries is not None:
            self._load_entry(entries.get(self._current) or self._defaults)

    # ---------- estado por ROI ----------
    # Os controlos mostram o estado (ativação e parâmetros) da ROI ativa; o
    # das outras ROIs fica em _entries e é carregado quando é preciso.
    def add_roi_selector(self, form: QFormLayout | None = None):
        """Junta a escolha «ROI» ao formulário (uma entrada de parâmetros por ROI)."""
        self.roi_resolver = None
        self.roi_picker = None      # chamado ao escolher outra ROI no seletor
        self._roi_names: list[str] = []
        self._entries: dict = {}
        self._current = None
        self._defaults: dict = {}
        self.cmb_roi = QComboBox()
        self.cmb_roi.activated.connect(self._on_roi_chosen)
        if form is not None:
            form.addRow("ROI:", self.cmb_roi)
        self.cmb_scope.currentIndexChanged.connect(self._refresh_roi_combo)
        self._refresh_roi_combo()

    def _refresh_roi_combo(self, *_):
        """Mostra a ROI em edição; só se pode mudar com a zona «dentro da ROI»."""
        combo = getattr(self, "cmb_roi", None)
        if combo is None:
            return
        blocker = QSignalBlocker(combo)
        combo.clear()
        for name in self._roi_names:
            combo.addItem(f"ROI {name}", name)
        if not self._roi_names:
            combo.addItem("Sem ROI", None)
        combo.setCurrentIndex(max(combo.findData(self._current), 0))
        del blocker
        combo.setEnabled(
            self.cmb_scope.currentIndex() != self.WHOLE_SCOPE
            and len(self._roi_names) > 0
        )

    def _on_roi_chosen(self, index: int):
        """Escolheu outra ROI: carrega os parâmetros dela."""
        name = self.cmb_roi.itemData(index)
        if name is not None and self.roi_picker is not None:
            self.roi_picker(name)

    def finish(self):
        """Termina a construção da aba (espaço final e valores por omissão)."""
        self._root.addStretch()
        if hasattr(self, "_entries"):
            self._defaults = self._capture_entry()

    def _parameter_controls(self) -> dict:
        """Controlos de parâmetros da aba (caixas, listas e valores)."""
        return {
            name: widget
            for name, widget in vars(self).items()
            if name not in _STATE_SKIP and isinstance(widget, _STATE_TYPES)
        }

    def _capture_entry(self) -> dict:
        """Valores atuais dos controlos (uma entrada)."""
        state = {}
        for name, widget in self._parameter_controls().items():
            if isinstance(widget, QCheckBox):
                state[name] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                state[name] = widget.currentIndex()
            else:
                state[name] = widget.value()
        return state

    def _load_entry(self, state: dict):
        """Põe nos controlos os valores de uma entrada (sem emitir sinais)."""
        controls = self._parameter_controls()
        blockers = [QSignalBlocker(w) for w in controls.values()]
        try:
            for name, widget in controls.items():
                if name not in state:
                    continue
                if isinstance(widget, QCheckBox):
                    widget.setChecked(state[name])
                elif isinstance(widget, QComboBox):
                    widget.setCurrentIndex(state[name])
                else:
                    widget.setValue(state[name])
        finally:
            blockers.clear()
        self._refresh_roi_combo()
        self.on_entry_loaded()

    def on_entry_loaded(self):
        """Gancho: atualizar o que depende dos controlos (etiquetas, linhas)."""

    def commit(self):
        """Guarda os controlos no estado da ROI atual."""
        if hasattr(self, "_entries"):
            self._entries[self._current] = self._capture_entry()

    def is_enabled(self) -> bool:
        """Ativa se estiver ativa em pelo menos uma ROI."""
        self.commit()
        return any(state.get("chk_enable") for state in self._entries.values())

    def roi_states(self) -> dict:
        """ROI -> (ativa, índice da zona de aplicação)."""
        self.commit()
        scope = self._capture_entry().get("cmb_scope")
        return {
            name: (
                bool(state.get("chk_enable")),
                state.get("cmb_scope", scope),
            )
            for name, state in self._entries.items()
            if name is not None
        }

    def set_current_roi(self, name):
        """Passa os controlos para o estado da ROI indicada."""
        if name == self._current:
            return
        self.commit()
        if self._current is None and name is not None:
            self._entries[name] = self._entries.pop(None)
            self._current = name
            self._refresh_roi_combo()
            return
        self._current = name
        self._load_entry(self._entries.get(name) or self._defaults)

    def set_roi_enabled(self, name, enabled: bool):
        """Ativa/desativa a ferramenta na ROI dada."""
        self.commit()
        state = self._entries.get(name)
        if state is None:
            return
        state["chk_enable"] = enabled
        if name == self._current:
            self._load_entry(state)

    def set_all_enabled(self, enabled: bool):
        """Ativa/desativa a ferramenta em todas as ROIs."""
        self.commit()
        for state in self._entries.values():
            state["chk_enable"] = enabled
        self._load_entry(self._entries[self._current])

    def for_each_entry(self, fn, include_current: bool = False) -> list:
        """Chama fn(nome) com os controlos carregados com cada ROI ativa."""
        self.commit()
        order = {name: index for index, name in enumerate(self._roi_names)}
        only = self._only_entry
        names = sorted(
            (
                name
                for name, state in self._entries.items()
                if (only is None or name == only)
                and (
                    state.get("chk_enable")
                    or (include_current and name == self._current)
                )
            ),
            key=lambda name: order.get(name, -1),
        )
        keep = self._current
        results = []
        try:
            for name in names:
                if name != self._current:
                    self._current = name
                    self._load_entry(self._entries[name])
                results.append(fn(name))
        finally:
            if self._current != keep:
                self._current = keep
                self._load_entry(self._entries[keep])
        return results

    def active_entries(self) -> list[str]:
        """ROIs onde a ferramenta está ativa (a imagem completa só conta uma vez)."""
        self.commit()
        order = {name: index for index, name in enumerate(self._roi_names)}
        names, whole_done = [], False
        for name in sorted(
            (
                n for n, s in self._entries.items()
                if n is not None and s.get("chk_enable")
            ),
            key=lambda n: order.get(n, -1),
        ):
            if self._entries[name].get("cmb_scope") == self.WHOLE_SCOPE:
                if whole_done:
                    continue
                whole_done = True
            names.append(name)
        return names

    def apply_with_state(self, name, state: dict, fn):
        """Executa fn() com os parâmetros `state` na ROI `name`, como se a
        ferramenta estivesse ativa, e depois repõe tudo como estava.

        É assim que o código escrito na janela «Programação» aplica uma
        operação sem ativar a aba da ferramenta.
        """
        self.commit()
        saved_entries = {k: dict(v) for k, v in self._entries.items()}
        saved_current = self._current
        saved_controls = self._capture_entry()
        temporary = dict(self._entries.get(name) or self._defaults)
        temporary.update(state)
        temporary["chk_enable"] = True
        blocker = QSignalBlocker(self)
        try:
            self._entries[name] = temporary
            self._current = name
            self._load_entry(temporary)
            return self.apply_entry(name, fn)
        finally:
            self._entries = saved_entries
            self._current = saved_current
            self._load_entry(saved_controls)
            del blocker

    def apply_entry(self, name, fn):
        """Executa fn() considerando só a entrada da ROI `name` desta ferramenta."""
        self._only_entry = name
        try:
            return fn()
        finally:
            self._only_entry = None

    def apply_entries(self, image, apply_one, force: bool = False):
        """Aplica a ferramenta, em cadeia, a cada ROI onde está ativa."""
        whole_done = False

        def step(_):
            nonlocal image, whole_done
            if self.cmb_scope.currentIndex() == self.WHOLE_SCOPE:
                if whole_done:
                    return      # imagem completa já tratada por outra ROI
                whole_done = True
            image = apply_one(image)

        self.for_each_entry(step, include_current=force)
        return image

    def target_roi_name(self) -> str | None:
        """Nome da ROI cujo estado está carregado (None = a ROI ativa)."""
        return getattr(self, "_current", None)

    def set_roi_names(self, names: list[str]):
        """Atualiza a lista de ROIs da aba."""
        if not hasattr(self, "_entries"):
            return
        self._roi_names = list(names)
        self.commit()
        for name in [n for n in self._entries if n is not None and n not in names]:
            if name != self._current:
                del self._entries[name]
        self._refresh_roi_combo()

    def sync_roi_names(self, names: list[str], active):
        """Atualiza as ROIs existentes sem mudar a ROI escolhida na ferramenta
        (só se a escolhida deixou de existir, ou ainda não há nenhuma)."""
        self.set_roi_names(names)
        if self._current is None or self._current not in names:
            self.set_current_roi(active)

    def resolve_roi(self, roi, mask):
        """ROI e máscara da ROI deste estado; a ativa vem dos argumentos."""
        name = self.target_roi_name()
        if name is None or self.roi_resolver is None:
            return roi, mask
        return self.roi_resolver(name)


class AnalysisPanel(Panel):
    """Painel de análise: tem uma caixa "Ativar" e limita a frequência de cálculo
    quando a imagem é atualizada em direto (ferramentas pesadas)."""

    min_interval = 0.0  # segundos entre cálculos em modo live

    def __init__(self, title: str, description: str, enable_text: str):
        super().__init__(title, description)
        self.chk_enable = QCheckBox(enable_text)
        self.chk_enable.setObjectName("panelEnable")
        self.chk_enable.toggled.connect(self.emit_changed)
        self._root.addWidget(self.chk_enable)
        self._last_time = 0.0
        self._cache: tuple[list[Overlay], list[Result]] = ([], [])

    def is_enabled(self) -> bool:
        """True se a caixa «Ativar» está marcada."""
        return self.chk_enable.isChecked()

    def analyze(self, ctx: Context, force: bool) -> tuple[list[Overlay], list[Result]]:
        """Corre a análise da aba (se ativa) e devolve (desenhos, resultados)."""
        if not self.is_enabled():
            self._cache = ([], [])
            self.on_disabled()
            return self._cache
        now = time.monotonic()
        if not force and now - self._last_time < self.min_interval:
            return self._cache
        return self.run_now(ctx)

    def run_now(self, ctx: Context) -> tuple[list[Overlay], list[Result]]:
        """Executa a análise explicitamente, mesmo que o modo contínuo esteja desligado."""
        self._cache = self._run(ctx)
        self._last_time = time.monotonic()
        return self._cache

    def on_disabled(self):
        """Gancho: limpar etiquetas quando a ferramenta é desativada."""

    def _run(self, _ctx: Context) -> tuple[list[Overlay], list[Result]]:
        """Análise da aba (implementada por cada painel)."""
        raise NotImplementedError
