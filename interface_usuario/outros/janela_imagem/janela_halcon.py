"""Janela gráfica ao estilo dos softwares industriais (HDevelop/Halcon).

- Estilo das outras janelas do programa (fundo claro à volta da imagem,
  barra de zoom − / % / + / Ajustar em cima), imagem nítida (respeita a escala do ecrã do Windows) e sem
  texto queimado nos píxeis: mensagens, contornos e legenda são desenhados
  por cima, em coordenadas do ecrã, por isso ficam sempre nítidos.
- Zoom com a roda do rato (à volta do cursor), arrastar para deslocar,
  duplo clique para ajustar. Com zoom >= 100% os píxeis ficam visíveis.
- Opcional: navegação entre imagens (botões ◀ ▶ e setas do teclado).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QKeySequence, QLinearGradient,
    QPainter, QPalette, QPen, QPixmap, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

# Cores usadas nas mensagens (como o disp_message do Halcon).
BLACK = QColor(0, 0, 0)
FOREST_GREEN = QColor(34, 139, 34)
RED = QColor(220, 0, 0)
BLUE = QColor(0, 70, 170)

_MIN_ZOOM, _MAX_ZOOM = 0.02, 64.0

# Como os títulos das janelas acopláveis (docks.py).
_HEADER_STYLE = "QLabel { font-weight: bold; padding: 3px 8px; border-bottom: 1px solid #555; }"


def _to_qimage(image: np.ndarray) -> QImage:
    """Converte uma imagem BGR/cinzento (numpy) em QImage."""
    if image.ndim == 2:
        gray = np.ascontiguousarray(image)
        h, w = gray.shape
        return QImage(gray.data, w, h, w, QImage.Format_Grayscale8).copy()
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def _message_font() -> QFont:
    """Letra das mensagens desenhadas na imagem."""
    font = QFont("Consolas")
    font.setStyleHint(QFont.Monospace)
    font.setPointSizeF(9.0)
    return font


@dataclass
class Message:
    """Caixa de texto (disp_message): linhas (texto, cor) num canto."""

    lines: list[tuple[str, QColor]]
    corner: str = "tl"      # tl | tr | bl | br


@dataclass
class Region:
    """Contorno em coordenadas da imagem (N x 2 ou N x 1 x 2)."""

    points: np.ndarray
    color: QColor = field(default_factory=lambda: QColor(255, 0, 0))
    width: float = 2.0


@dataclass
class ColorBar:
    """Legenda do mapa de calor (de `low` a `high`)."""

    low: float
    high: float
    title: str = ""
    stops: list[tuple[float, QColor]] = field(default_factory=list)


class GraphicsView(QWidget):
    """Área gráfica: imagem + regiões + mensagens, com zoom e deslocamento."""

    view_changed = Signal()
    cursor_moved = Signal(object)   # (linha, coluna, valor) ou None

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self._image: np.ndarray | None = None
        self._pixmap = QPixmap()
        self._cache: tuple[tuple, QPixmap] | None = None
        self._regions: list[Region] = []
        self._messages: list[Message] = []
        self._colorbar: ColorBar | None = None
        self._zoom: float | None = None         # None = ajustar à janela
        self._center = QPointF(0, 0)            # centro da vista (imagem)
        self._drag: QPointF | None = None
        self._font = _message_font()

    # ---------- conteúdo ----------
    def image(self) -> np.ndarray | None:
        """Imagem mostrada (ou None)."""
        return self._image

    def set_image(self, image: np.ndarray | None) -> bool:
        """Mostra `image` (BGR/cinza). Devolve True se o tamanho mudou
        (nesse caso a vista volta a ajustar-se à janela)."""
        old = self._pixmap.size()
        self._image = image
        self._pixmap = QPixmap() if image is None else QPixmap.fromImage(_to_qimage(image))
        self._cache = None
        changed = old != self._pixmap.size()
        if changed:
            self._zoom = None
            self._center = QPointF(self._pixmap.width() / 2, self._pixmap.height() / 2)
        self.update()
        return changed

    def set_regions(self, regions: list[Region]):
        """Regiões a desenhar sobre a imagem."""
        self._regions = list(regions)
        self.update()

    def set_messages(self, messages: list[Message]):
        """Mensagens a desenhar sobre a imagem."""
        self._messages = list(messages)
        self.update()

    def set_colorbar(self, colorbar: ColorBar | None):
        """Barra de cores a desenhar (ou None)."""
        self._colorbar = colorbar
        self.update()

    # ---------- vista ----------
    def fit_scale(self) -> float:
        """Escala para a imagem caber inteira na vista."""
        if self._pixmap.isNull():
            return 1.0
        return max(_MIN_ZOOM, min(
            self.width() / self._pixmap.width(),
            self.height() / self._pixmap.height(),
        ))

    def scale(self) -> float:
        """Escala atual (ajustada ou o zoom escolhido)."""
        return self.fit_scale() if self._zoom is None else self._zoom

    def _view_center(self) -> QPointF:
        """Centro da vista, em coordenadas do widget."""
        if self._zoom is None:
            return QPointF(self._pixmap.width() / 2, self._pixmap.height() / 2)
        return self._center

    def view_state(self) -> tuple[float | None, QPointF]:
        """(zoom, centro) para sincronizar outras vistas."""
        return self._zoom, QPointF(self._center)

    def set_view_state(self, zoom: float | None, center: QPointF):
        """Copia o zoom/posição de outra vista (vistas ligadas)."""
        self._zoom, self._center = zoom, QPointF(center)
        self.update()

    def fit(self):
        """Ajusta a imagem à vista."""
        self._zoom = None
        self._center = QPointF(self._pixmap.width() / 2, self._pixmap.height() / 2)
        self.update()
        self.view_changed.emit()

    def zoom_by(self, factor: float, anchor: QPointF | None = None):
        """Multiplica o zoom pelo fator (à volta do ponto `anchor`)."""
        if self._pixmap.isNull():
            return
        self.set_zoom(self.scale() * factor, anchor)

    def set_zoom(self, zoom: float, anchor: QPointF | None = None):
        """Define o zoom, mantendo o ponto `anchor` no mesmo sítio."""
        if self._pixmap.isNull():
            return
        anchor = anchor if anchor is not None else QPointF(self.width() / 2, self.height() / 2)
        before = self.to_image(anchor)
        self._center = self._view_center()
        self._zoom = min(_MAX_ZOOM, max(_MIN_ZOOM, zoom))
        after = self.to_image(anchor)
        self._center += before - after   # o ponto debaixo do cursor fica fixo
        self.update()
        self.view_changed.emit()

    def _offset(self) -> QPointF:
        """Posição do canto da imagem no widget."""
        s = self.scale()
        c = self._view_center()
        return QPointF(self.width() / 2 - c.x() * s, self.height() / 2 - c.y() * s)

    def to_image(self, point: QPointF) -> QPointF:
        """Converte um ponto do widget para coordenadas da imagem."""
        s = self.scale()
        return (point - self._offset()) / s

    def to_widget(self, x: float, y: float) -> QPointF:
        """Converte um ponto da imagem para coordenadas do widget."""
        s = self.scale()
        o = self._offset()
        return QPointF(o.x() + x * s, o.y() + y * s)

    # ---------- desenho ----------
    def _scaled_pixmap(self, scale: float) -> QPixmap:
        """Imagem reduzida com boa qualidade e à resolução real do ecrã."""
        dpr = self.devicePixelRatioF()
        width = max(1, round(self._pixmap.width() * scale * dpr))
        height = max(1, round(self._pixmap.height() * scale * dpr))
        key = (width, height)
        if self._cache is None or self._cache[0] != key:
            pix = self._pixmap.scaled(
                width, height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            pix.setDevicePixelRatio(dpr)
            self._cache = (key, pix)
        return self._cache[1]

    def paintEvent(self, event):
        painter = QPainter(self)
        # Fundo claro, como à volta da imagem nas outras janelas.
        painter.fillRect(self.rect(), self.palette().color(QPalette.Window))
        if self._pixmap.isNull():
            painter.setPen(self.palette().color(QPalette.PlaceholderText))
            painter.setFont(self._font)
            painter.drawText(self.rect(), Qt.AlignCenter, "Sem imagem")
            return
        s = self.scale()
        origin = self._offset()
        target = QRectF(origin.x(), origin.y(), self._pixmap.width() * s, self._pixmap.height() * s)
        if s * self.devicePixelRatioF() < 1.0:
            painter.drawPixmap(target.topLeft(), self._scaled_pixmap(s))
        else:
            # Ampliado: píxeis nítidos (vizinho mais próximo), como no Halcon.
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

        painter.setRenderHint(QPainter.Antialiasing, True)
        for region in self._regions:
            pts = np.asarray(region.points, dtype=float).reshape(-1, 2)
            if len(pts) < 2:
                continue
            pen = QPen(region.color, region.width)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPolygon(QPolygonF([self.to_widget(x, y) for x, y in pts]))

        for message in self._messages:
            self._draw_message(painter, message)
        if self._colorbar is not None:
            self._draw_colorbar(painter, self._colorbar)

    def _draw_message(self, painter: QPainter, message: Message):
        """Desenha uma mensagem (caixa com texto) sobre a imagem."""
        lines = [(t, c) for t, c in message.lines]
        if not lines:
            return
        painter.setFont(self._font)
        metrics = QFontMetrics(self._font)
        pad, margin = 6, 10
        line_h = metrics.height()
        width = max(metrics.horizontalAdvance(t) for t, _ in lines) + 2 * pad
        height = line_h * len(lines) + 2 * pad
        x = margin if message.corner in ("tl", "bl") else self.width() - margin - width
        y = margin if message.corner in ("tl", "tr") else self.height() - margin - height
        box = QRectF(x, y, width, height)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 110))            # sombra
        painter.drawRect(box.translated(3, 3))
        painter.setBrush(QColor(232, 232, 232, 238))       # caixa clara
        painter.drawRect(box)
        for i, (text, color) in enumerate(lines):
            painter.setPen(color)
            painter.drawText(
                QPointF(x + pad, y + pad + i * line_h + metrics.ascent()), text
            )

    def _draw_colorbar(self, painter: QPainter, bar: ColorBar):
        """Desenha a barra de cores com os valores mínimo e máximo."""
        painter.setFont(self._font)
        metrics = QFontMetrics(self._font)
        bar_w = 14
        bar_h = min(140, max(50, self.height() // 4))
        labels = [f"{bar.high:.2f}", f"{bar.low:.2f}"]
        text_w = max(metrics.horizontalAdvance(t) for t in labels + [bar.title])
        pad, margin = 6, 10
        box_w = bar_w + text_w + 3 * pad
        box_h = bar_h + 2 * pad + (metrics.height() if bar.title else 0)
        x = self.width() - margin - box_w
        y = self.height() - margin - box_h
        box = QRectF(x, y, box_w, box_h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 110))
        painter.drawRect(box.translated(3, 3))
        painter.setBrush(QColor(232, 232, 232, 238))
        painter.drawRect(box)
        top = y + pad
        if bar.title:
            painter.setPen(BLACK)
            painter.drawText(QPointF(x + pad, top + metrics.ascent()), bar.title)
            top += metrics.height()
        rect = QRectF(x + pad, top, bar_w, bar_h)
        gradient = QLinearGradient(rect.bottomLeft(), rect.topLeft())
        for position, color in bar.stops:
            gradient.setColorAt(position, color)
        painter.setBrush(gradient)
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawRect(rect)
        painter.setPen(BLACK)
        painter.drawText(QPointF(rect.right() + pad, rect.top() + metrics.ascent()), labels[0])
        painter.drawText(QPointF(rect.right() + pad, rect.bottom()), labels[1])

    # ---------- rato ----------
    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom_by(1.25 ** steps, event.position())
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self._pixmap.isNull():
            self._drag = event.position()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag = None
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.fit()

    def mouseMoveEvent(self, event):
        position = event.position()
        if self._drag is not None:
            delta = (position - self._drag) / self.scale()
            self._center = self._view_center() - delta
            if self._zoom is None:
                self._zoom = self.fit_scale()
            self._drag = position
            self.update()
            self.view_changed.emit()
        self._emit_cursor(position)

    def leaveEvent(self, event):
        self.cursor_moved.emit(None)
        super().leaveEvent(event)

    def _emit_cursor(self, position: QPointF):
        """Emite a posição e o valor do píxel debaixo do rato."""
        if self._image is None:
            self.cursor_moved.emit(None)
            return
        point = self.to_image(position)
        row, col = int(np.floor(point.y())), int(np.floor(point.x()))
        h, w = self._image.shape[:2]
        if not (0 <= row < h and 0 <= col < w):
            self.cursor_moved.emit(None)
            return
        value = self._image[row, col]
        if np.ndim(value) == 0:
            text = f"{int(value)}"
        else:   # BGR -> R G B
            text = " ".join(str(int(v)) for v in value[::-1][:3])
        self.cursor_moved.emit((row, col, text))


class HalconImageWindow(QWidget):
    """Janela com uma ou mais vistas lado a lado (ligadas no zoom)."""

    navigate = Signal(int)      # pedido de mudar de imagem (+1 / -1 / índice)

    def __init__(self, parent: QWidget | None, title: str, panes: list[str]):
        super().__init__(parent, Qt.Window)
        self.setObjectName("halconWindow")
        self.setWindowTitle(title)
        self.setMinimumSize(240, 180)
        self._syncing = False

        # Barra de cima igual à das outras janelas de imagem: − 100% + Ajustar.
        self.controls = QHBoxLayout()
        self.controls.setContentsMargins(4, 4, 4, 4)
        self.controls.addStretch()
        self.zoom_out_button = self._button("-", "Diminuir zoom [-]",
                                            lambda: self._active().zoom_by(1 / 1.25))
        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setMinimumWidth(48)
        self.controls.addWidget(self.zoom_label)
        self.zoom_in_button = self._button("+", "Aumentar zoom [+]",
                                           lambda: self._active().zoom_by(1.25))
        self.fit_button = self._button("Ajustar", "Ajustar a imagem à janela (duplo clique) [F]",
                                       lambda: self._each(lambda v: v.fit()))
        for key, button in (("F", self.fit_button), ("-", self.zoom_out_button),
                            ("+", self.zoom_in_button)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(button.click)

        self.views: list[GraphicsView] = []
        self.headers: list[QLabel] = []
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        for index, pane in enumerate(panes):
            if index:
                line = QFrame()
                line.setFrameShape(QFrame.VLine)
                line.setFrameShadow(QFrame.Plain)
                line.setStyleSheet("color: #555;")
                body.addWidget(line)
            column = QVBoxLayout()
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            header = QLabel(pane)
            header.setObjectName("paneHeader")
            header.setStyleSheet(_HEADER_STYLE)
            column.addWidget(header)
            self.headers.append(header)
            view = GraphicsView()
            view.view_changed.connect(lambda v=view: self._sync_from(v))
            column.addWidget(view, 1)
            body.addLayout(column, 1)
            self.views.append(view)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(self.controls)
        layout.addLayout(body, 1)
        self._update_zoom_label()

    def _button(self, text: str, tip: str, slot, index: int | None = None) -> QPushButton:
        """Cria um botão da barra de cima da janela."""
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setAccessibleName(tip.split(" [")[0])
        button.clicked.connect(slot)
        if index is None:
            self.controls.addWidget(button)
        else:
            self.controls.insertWidget(index, button)
        return button

    def enable_navigation(self):
        """Botões ◀ ▶ (à esquerda da barra) para percorrer uma sequência de imagens."""
        self.btn_first = self._button("|◀", "Primeira imagem [Home]",
                                      lambda: self.navigate.emit(-10**9), 0)
        self.btn_prev = self._button("◀  Anterior", "Imagem anterior [←]",
                                     lambda: self.navigate.emit(-1), 1)
        self.lbl_position = QLabel("")
        self.lbl_position.setMinimumWidth(70)
        self.lbl_position.setAlignment(Qt.AlignCenter)
        self.controls.insertWidget(2, self.lbl_position)
        self.btn_next = self._button("Seguinte  ▶", "Imagem seguinte [→]",
                                     lambda: self.navigate.emit(1), 3)
        self.btn_last = self._button("▶|", "Última imagem [End]",
                                     lambda: self.navigate.emit(10**9), 4)
        for button in (self.btn_prev, self.btn_next):
            button.setAutoRepeat(True)
        for button in (self.btn_first, self.btn_prev, self.btn_next, self.btn_last):
            button.setFocusPolicy(Qt.NoFocus)     # as setas mudam de imagem

    def set_position(self, index: int, total: int):
        """Mostra «n / total» e ativa as setas anterior/seguinte."""
        if not hasattr(self, "lbl_position"):
            return
        self.lbl_position.setText(f"{index + 1} / {total}")
        self.btn_first.setEnabled(index > 0)
        self.btn_prev.setEnabled(index > 0)
        self.btn_next.setEnabled(index < total - 1)
        self.btn_last.setEnabled(index < total - 1)

    def keyPressEvent(self, event):
        if hasattr(self, "lbl_position"):
            moves = {Qt.Key_Left: -1, Qt.Key_Right: 1, Qt.Key_PageUp: -1,
                     Qt.Key_PageDown: 1, Qt.Key_Home: -10**9, Qt.Key_End: 10**9}
            if event.key() in moves:
                self.navigate.emit(moves[event.key()])
                return
        super().keyPressEvent(event)

    # ---------- vistas ----------
    def _active(self) -> GraphicsView:
        """Vista ativa (a que tem o foco ou o rato)."""
        for view in self.views:
            if view.hasFocus() or view.underMouse():
                return view
        return self.views[0]

    def _each(self, fn):
        """Aplica `fn` a cada vista da janela."""
        for view in self.views:
            fn(view)

    def _sync_from(self, source: GraphicsView):
        """Zoom e deslocamento iguais em todas as vistas (mesma imagem)."""
        if self._syncing:
            return
        self._syncing = True
        try:
            zoom, center = source.view_state()
            for view in self.views:
                if view is not source and view.image() is not None and source.image() is not None \
                        and view.image().shape[:2] == source.image().shape[:2]:
                    view.set_view_state(zoom, center)
        finally:
            self._syncing = False
        self._update_zoom_label()

    def _update_zoom_label(self):
        """Mostra a percentagem de zoom."""
        view = self.views[0]
        has_image = view.image() is not None
        for button in (self.zoom_out_button, self.zoom_in_button, self.fit_button):
            button.setEnabled(has_image)
        self.zoom_label.setText(f"{view.scale() * 100:.0f}%" if has_image else "100%")

    def set_info(self, text: str):
        """Informação extra (ex.: o caminho da imagem): dica dos títulos."""
        for header in self.headers:
            header.setToolTip(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_zoom_label()

    def refresh_labels(self):
        """Atualiza os textos da barra (zoom)."""
        self._update_zoom_label()

    def fit_to_images(self):
        """Tamanho inicial moderado: as imagens cabem em ~60% do ecrã."""
        images = [v.image() for v in self.views if v.image() is not None]
        if not images:
            return
        total_w = sum(img.shape[1] for img in images)
        max_h = max(img.shape[0] for img in images)
        screen = self.screen() or QApplication.primaryScreen()
        area = screen.availableGeometry()
        chrome_h = self.controls.sizeHint().height() + max(
            header.sizeHint().height() for header in self.headers) + 8
        scale = min(
            1.0,
            0.6 * area.width() / total_w,
            (0.65 * area.height() - chrome_h) / max_h,
        )
        width = max(480, self.controls.sizeHint().width(),
                    int(total_w * scale) + 2 * (len(self.views) - 1))
        height = max(360, int(max_h * scale) + chrome_h)
        self.resize(width, height)
        self._each(lambda v: v.fit())
        self._update_zoom_label()


# Paleta JET do OpenCV (para a legenda do mapa de calor).
def jet_stops(start: float = 0.0) -> list[tuple[float, QColor]]:
    """Cores do COLORMAP_JET entre `start` e 1, reescaladas para 0..1."""
    samples = np.linspace(start, 1.0, 9)
    index = (samples * 255).astype(np.uint8).reshape(-1, 1)
    colors = cv2.applyColorMap(index, cv2.COLORMAP_JET).reshape(-1, 3)
    return [
        (i / (len(samples) - 1), QColor(int(c[2]), int(c[1]), int(c[0])))
        for i, c in enumerate(colors)
    ]
