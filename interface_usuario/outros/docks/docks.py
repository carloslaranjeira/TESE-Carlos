"""Janelas acopláveis (estilo HALCON/HDevelop) e painel de variáveis."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

QWIDGETSIZE_MAX = 16777215

# Barra de título com fundo próprio: separa claramente as janelas entre si.
_TITLE_STYLE = """
DockTitleBar { background: #dde3ea; border-bottom: 1px solid #c9d1db; }
DockTitleBar QLabel { font-weight: 600; color: #1f2933; background: transparent; }
DockTitleBar QToolButton {
    border: none; border-radius: 3px; padding: 0 7px; font-size: 13px;
    color: #3c4652; min-height: 20px;
}
DockTitleBar QToolButton:hover { background: rgba(31, 111, 235, 0.15); }
DockTitleBar QToolButton#closeButton:hover { background: #c62828; color: white; }
"""


class DockTitleBar(QWidget):
    """Barra de título com os botões minimizar, flutuar e fechar."""

    def __init__(self, dock: "HalconDock"):
        super().__init__(dock)
        self._dock = dock
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_TITLE_STYLE)
        self.setFixedHeight(26)

        self.lbl_title = QLabel(dock.windowTitle())
        self.btn_minimize = self._button("▁", "Minimizar", dock.toggle_minimized)
        self.btn_float = self._button(
            "❐", "Separar / acoplar", lambda: dock.setFloating(not dock.isFloating())
        )
        self.btn_close = self._button("✕", "Fechar", dock.close)
        self.btn_close.setObjectName("closeButton")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 2, 0)
        layout.setSpacing(0)
        layout.addWidget(self.lbl_title, 1)
        self._extra_index = layout.count()   # botões extra entram aqui
        layout.addWidget(self.btn_minimize)
        layout.addWidget(self.btn_float)
        layout.addWidget(self.btn_close)
        dock.windowTitleChanged.connect(self.lbl_title.setText)

    def _button(self, text: str, tip: str, slot) -> QToolButton:
        """Cria um botão da barra de título."""
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tip)
        button.setAutoRaise(True)
        button.setCursor(Qt.ArrowCursor)
        button.clicked.connect(lambda *_: slot())
        return button

    def add_button(self, text: str, tip: str, slot) -> QToolButton:
        """Botão extra na barra, antes de minimizar / flutuar / fechar."""
        button = self._button(text, tip, slot)
        self.layout().insertWidget(self._extra_index, button)
        self._extra_index += 1
        return button

    def set_minimized(self, minimized: bool):
        """Muda o botão minimizar/restaurar."""
        self.btn_minimize.setText("▢" if minimized else "▁")
        self.btn_minimize.setToolTip("Restaurar" if minimized else "Minimizar")

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dock.toggle_minimized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class HalconDock(QDockWidget):
    """Janela que pode ser movida, redimensionada, minimizada ou fechada."""

    def __init__(self, title: str, content: QWidget, object_name: str,
                 parent=None):
        super().__init__(title, parent)
        self.setObjectName(object_name)
        self.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._title_bar = DockTitleBar(self)
        self.setTitleBarWidget(self._title_bar)
        self.setWidget(content)
        self._minimized = False

    def add_title_button(self, text: str, tip: str, slot) -> QToolButton:
        """Junta um botão à barra de título da janela."""
        return self._title_bar.add_button(text, tip, slot)

    def toggle_minimized(self):
        """Minimiza ou restaura a janela."""
        self.set_minimized(not self._minimized)

    def set_minimized(self, minimized: bool):
        """Minimiza (só a barra de título) ou restaura a janela."""
        if minimized == self._minimized:
            return
        if minimized and not self.isFloating():
            # Mantém a largura da coluna enquanto a janela está minimizada.
            self.setMinimumWidth(self.width())
        self._minimized = minimized
        body = self.widget()
        if body is not None:
            body.setVisible(not minimized)
        if not minimized:
            self.setMinimumWidth(0)
        self.setMaximumHeight(
            self._title_bar.height() if minimized else QWIDGETSIZE_MAX
        )
        self._title_bar.set_minimized(minimized)


class CalibrationWindow(QDialog):
    """Janela da calibração, aberta a partir do menu «Calibração».

    É uma janela independente (não acoplável) que fica sempre à frente da
    janela principal, sem bloquear a interação com ela.
    """

    TITLE = "Calibração"

    def __init__(self, content: QWidget, parent=None):
        super().__init__(parent, Qt.Tool | Qt.WindowCloseButtonHint)
        self.setWindowTitle(self.TITLE)
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(content)
        self._content = content
        self.resize(440, 680)

    def open(self, mode: str | None = None):
        """Mostra a janela à frente; mode escolhe o separador/sistema
        («2d», «3d_estereo», «3d_mono»)."""
        content = self._content
        if mode and hasattr(content, "show_mode"):
            content.show_mode(mode)
        self.show()
        self.raise_()
        self.activateWindow()


# O estilo dos menus está no tema (interface_usuario/outros/tema/tema.py).
