"""Barra de estado da janela principal: histórico das mensagens e a janela que o mostra."""
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMenu, QPlainTextEdit, QStatusBar
from datetime import datetime


class _StatusBar(QStatusBar):
    """Barra de estado com o texto num campo branco («Estado:» fora dele),
    como a linha «Mensagem»; a própria barra não escreve a mensagem."""

    def paintEvent(self, event):  # noqa: N802
        pass


class _StatusAlignment(QObject):
    """O campo branco do «Estado» começa e acaba onde começa e acaba o da
    «Mensagem» (painel Variáveis), quando estão um por cima do outro."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.align)

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show, QEvent.Hide):
            self._timer.start()
        return False

    def align(self):
        """Alinha o campo do «Estado» com o campo da «Mensagem»."""
        window = self._window
        message_row = window.variables_panel.message_row
        message = window.variables_panel.message_line
        status_caption = window.status_row.caption
        status = window.status_line
        message_caption = message_row.caption
        # Por omissão: os nomes com a largura natural e o estado até ao fim.
        status_caption.setMinimumWidth(0)
        message_caption.setMinimumWidth(0)
        status.setMaximumWidth(16777215)
        if not (message.isVisible() and status.isVisible()) or message.window() is not window:
            return
        origin = QPoint(0, 0)
        message_left = message.mapTo(window, origin).x()
        message_right = message_left + message.width()
        status_bar_left = window.status_row.mapTo(window, origin).x()
        if message_right <= status_bar_left + 80:
            return      # painel noutro sítio (ex.: à direita): sem alinhar
        spacing = window.status_row.layout().spacing()
        caption_left = status_caption.mapTo(window, origin).x()
        wanted = message_left - spacing - caption_left
        natural = status_caption.sizeHint().width()
        if wanted < natural:
            # O nome do estado não cabe: afasta o campo da mensagem.
            message_caption.setMinimumWidth(
                message_caption.sizeHint().width() + natural - wanted
            )
            wanted = natural
        status_caption.setMinimumWidth(wanted)
        status_caption.setMaximumWidth(wanted)
        field_left = caption_left + wanted + spacing
        field_right = message.mapTo(window, origin).x() + message.width()
        status.setMaximumWidth(max(80, field_right - field_left))


class _StatusBarEvents(QObject):
    """Duplo clique na barra de estado abre o histórico; o botão direito
    mostra «Abrir numa janela» / «Copiar mensagem» (como a linha «Mensagem»)."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() == QEvent.MouseButtonDblClick:
            self._window._open_status_window()
            return True
        if event.type() == QEvent.ContextMenu:
            menu = QMenu(obj)
            open_action = menu.addAction("Abrir numa janela")
            copy_action = menu.addAction("Copiar mensagem")
            chosen = menu.exec(event.globalPos())
            if chosen is open_action:
                self._window._open_status_window()
            elif chosen is copy_action:
                text = obj.currentMessage() or (
                    self._window._status_history[-1].split("  ", 1)[-1]
                    if self._window._status_history else "")
                QGuiApplication.clipboard().setText(text)
            return True
        return False


class StatusBarMixin:
    """Barra de estado da janela principal: histórico das mensagens e a janela que o mostra.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _on_status_message(self, text: str):
        """Guarda cada mensagem da barra de estado (ignora o apagar)."""
        if not text:
            return
        line = f"{datetime.now():%H:%M:%S}  {text}"
        self._status_history.append(line)
        del self._status_history[:-1000]
        window = self._status_window
        if window is not None and window.isVisible():
            window.appendPlainText(line)

    def _open_status_window(self):
        """Janela com todas as mensagens de estado, da mais antiga à mais recente."""
        window = self._status_window
        if window is None:
            window = QPlainTextEdit()
            window.setReadOnly(True)
            window.setWindowTitle("Histórico de estados")
            window.setWindowFlag(Qt.Window, True)
            window.setMaximumBlockCount(1000)
            window.resize(620, 360)
            self._status_window = window
        window.setPlainText("\n".join(self._status_history))
        window.moveCursor(window.textCursor().MoveOperation.End)
        window.show()
        window.raise_()
        window.activateWindow()
