"""Base comum das páginas da aba «Medições» (descrição, «Ativar», parâmetros e estado)
e pequenos construtores de controlos usados por essas páginas."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from interface_usuario.outros.comum.estilo_paineis import (
    add_header, enable_checkbox, page_layout, style_form,
)


MUTED = "color: #5b6573;"


def _spin(lo: int, hi: int, value: int, step: int = 1) -> QSpinBox:
    """Cria uma caixa numérica inteira com limites, valor e passo."""
    control = QSpinBox()
    control.setRange(lo, hi)
    control.setSingleStep(step)
    control.setValue(value)
    return control


def _double_spin(
    lo: float, hi: float, value: float, step: float, decimals: int = 2
) -> QDoubleSpinBox:
    """Cria uma caixa numérica decimal com limites, valor, passo e casas decimais."""
    control = QDoubleSpinBox()
    control.setRange(lo, hi)
    control.setDecimals(decimals)
    control.setSingleStep(step)
    control.setValue(value)
    return control


def _wrapped_label(text: str, muted: bool = False) -> QLabel:
    """Cria um texto com quebra de linha (cinzento, se `muted`)."""
    label = QLabel(text)
    label.setWordWrap(True)
    if muted:
        label.setObjectName("panelDescription")
    return label


class _ToolPage(QWidget):
    """Página de uma ferramenta: descrição, «Ativar», parâmetros e estado."""

    changed = Signal()

    def __init__(self, description: str, enable_text: str):
        super().__init__()
        self._layout = page_layout(self)
        add_header(self._layout, getattr(self, "title", ""), description)
        self.chk_enable = enable_checkbox(enable_text)
        self._layout.addWidget(self.chk_enable)
        self._params = QGroupBox("Parâmetros")
        self.form = style_form(QFormLayout(self._params))
        self._layout.addWidget(self._params)
        self.lbl_status = _wrapped_label("Desativado.", muted=True)
        self._layout.addWidget(self.lbl_status)

    def add_scope(self):
        """Acrescenta a «Área de processamento» da página (imagem completa
        ou dentro da ROI): é de cada ferramenta, não da aba."""
        self.cmb_scope = QComboBox()
        self.cmb_scope.addItems(["Imagem completa", "Dentro da ROI"])
        self.form.addRow("Área de processamento:", self.cmb_scope)
        self.watch(self.cmb_scope)

    def uses_roi(self) -> bool:
        """True se a ferramenta processa só dentro da ROI."""
        combo = getattr(self, "cmb_scope", None)
        return combo is not None and combo.currentIndex() == 1

    def finish(self):
        """Junta o espaço elástico no fim da página."""
        self._layout.addStretch()

    def showEvent(self, event):
        # Sem parâmetros, o grupo «Parâmetros» vazio não aparece.
        self._params.setVisible(self.form.rowCount() > 0)
        super().showEvent(event)

    def watch(self, *controls):
        """Liga a alteração de qualquer parâmetro ao sinal `changed`."""
        for control in controls:
            if isinstance(control, QComboBox):
                signal = control.currentIndexChanged
            elif isinstance(control, QCheckBox):
                signal = control.toggled
            else:
                signal = control.valueChanged
            signal.connect(lambda *_: self.changed.emit())

    def is_enabled(self) -> bool:
        """True se a caixa «Ativar» da página está marcada."""
        return self.chk_enable.isChecked()
