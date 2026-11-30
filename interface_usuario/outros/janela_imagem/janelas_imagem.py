"""Janelas extra para ver a imagem original e o resultado de cada operação."""
import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from interface_usuario.outros.janela_imagem.tela_imagem import bgr_to_qimage
from ferramentas.comum import Overlay

PLACEHOLDER = "Sem imagem."


def render_overlays(image: np.ndarray, overlays: list[Overlay]) -> np.ndarray:
    """Desenha os overlays (coordenadas da imagem) numa cópia BGR da imagem."""
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    for o in overlays:
        if not o.pts:
            continue
        r, g, b = o.color
        color = (int(b), int(g), int(r))
        if o.kind == "badge":      # selo OK/NOK no canto superior esquerdo
            lines = (o.label or "").splitlines() or [""]
            scale = max(0.8, out.shape[1] / 700)
            (w0, h0), _ = cv2.getTextSize(lines[0], cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            widths = [w0] + [
                cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.4, 1)[0][0]
                for line in lines[1:]
            ]
            step = int(22 * scale * 0.6)
            cv2.rectangle(out, (8, 8), (8 + max(widths) + 20, 8 + h0 + 16 + step * (len(lines) - 1)),
                          color, -1)
            cv2.putText(out, lines[0], (18, 16 + h0), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (255, 255, 255), 2, cv2.LINE_AA)
            for index, line in enumerate(lines[1:], 1):
                cv2.putText(out, line, (18, 16 + h0 + 4 + step * index),
                            cv2.FONT_HERSHEY_SIMPLEX, scale * 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            continue
        width = max(1, int(o.width))
        pts = np.array([[round(x), round(y)] for x, y in o.pts], np.int32)
        center = (int(pts[0][0]), int(pts[0][1]))
        anchor = center
        if o.kind in ("line", "polyline", "polygon"):
            cv2.polylines(out, [pts], o.kind == "polygon", color, width)
            anchor = tuple(int(v) for v in pts[len(pts) // 2])
        elif o.kind == "rect" and len(pts) >= 2:
            cv2.rectangle(out, tuple(pts[0]), tuple(pts[1]), color, width)
        elif o.kind == "circle":
            cv2.circle(out, center, max(1, int(o.radius)), color, width)
        elif o.kind == "ellipse":
            axes = (max(1, int(o.axes[0])), max(1, int(o.axes[1])))
            cv2.ellipse(out, center, axes, o.angle, 0, 360, color, width)
        elif o.kind in ("cross", "marker"):
            size = max(4, int(o.radius) if o.kind == "cross" else 9)
            cv2.line(out, (center[0] - size, center[1]), (center[0] + size, center[1]), color, width)
            cv2.line(out, (center[0], center[1] - size), (center[0], center[1] + size), color, width)
        elif o.kind == "points":
            for x, y in pts:
                cv2.circle(out, (int(x), int(y)), 1, color, -1)
        if o.label:
            cv2.putText(
                out, o.label, (anchor[0] + 6, anchor[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
    return out


class ImageViewWindow(QDialog):
    """Janela independente (pode ser fechada, movida e redimensionada)."""

    closed = Signal(str)

    def __init__(self, key: str, title: str, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self.key = key
        self.setWindowTitle(title)
        self.setMinimumSize(240, 180)
        self.resize(560, 420)
        self._pixmap: QPixmap | None = None
        self._vectors: list = []
        self._zoom = 1.0
        self.label = QLabel(PLACEHOLDER)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(240, 180)
        self.label.setStyleSheet("background:#222;color:#aaa;")

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        self.scroll_area.setWidget(self.label)
        self._pan_origin: QPoint | None = None
        self.label.installEventFilter(self)
        self.scroll_area.viewport().installEventFilter(self)

        self.zoom_out_button = QPushButton("-")
        self.zoom_out_button.setToolTip("Diminuir zoom")
        self.zoom_out_button.setAccessibleName("Diminuir zoom")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setMinimumWidth(48)
        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setToolTip("Aumentar zoom")
        self.zoom_in_button.setAccessibleName("Aumentar zoom")
        self.fit_button = QPushButton("Ajustar")
        self.fit_button.setToolTip("Ajustar imagem à janela")
        self.zoom_out_button.setEnabled(False)
        self.zoom_in_button.setEnabled(False)
        self.fit_button.setEnabled(False)
        self.zoom_out_button.clicked.connect(self._zoom_out)
        self.zoom_in_button.clicked.connect(self._zoom_in)
        self.fit_button.clicked.connect(self._reset_zoom)

        controls = QHBoxLayout()
        controls.addStretch()
        controls.addWidget(self.zoom_out_button)
        controls.addWidget(self.zoom_label)
        controls.addWidget(self.zoom_in_button)
        controls.addWidget(self.fit_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(controls)
        layout.addWidget(self.scroll_area)

    def set_image(self, image: np.ndarray | None, vectors: list | None = None):
        """Mostra a imagem na janela (ou um texto, se None). `vectors`:
        linhas [(pontos (x, y), fechada, cor RGB)] desenhadas por cima com as
        coordenadas subpíxel (convenção do centro do píxel), à escala do
        zoom, como na tela."""
        self._vectors = list(vectors or [])
        if image is None or image.size == 0:
            self._pixmap = None
            self.label.setMinimumSize(240, 180)
            self.label.setMaximumSize(16777215, 16777215)
            self.label.setPixmap(QPixmap())
            self.label.setText(PLACEHOLDER)
            self.zoom_out_button.setEnabled(False)
            self.zoom_in_button.setEnabled(False)
            self.fit_button.setEnabled(False)
            return
        self._pixmap = QPixmap.fromImage(bgr_to_qimage(image))
        self.label.setMinimumSize(1, 1)
        self.label.setMaximumSize(16777215, 16777215)
        self.label.setText("")
        self.zoom_out_button.setEnabled(True)
        self.zoom_in_button.setEnabled(True)
        self.fit_button.setEnabled(True)
        self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def eventFilter(self, watched, event):
        """Arrastar com o botão do meio desloca a imagem ampliada."""
        if watched in (self.label, self.scroll_area.viewport()):
            kind = event.type()
            if kind == QEvent.MouseButtonPress and event.button() == Qt.MiddleButton:
                self._pan_origin = event.globalPosition().toPoint()
                self.label.setCursor(Qt.ClosedHandCursor)
                return True
            if kind == QEvent.MouseMove and self._pan_origin is not None:
                current = event.globalPosition().toPoint()
                delta = current - self._pan_origin
                self._pan_origin = current
                h_bar = self.scroll_area.horizontalScrollBar()
                v_bar = self.scroll_area.verticalScrollBar()
                h_bar.setValue(h_bar.value() - delta.x())
                v_bar.setValue(v_bar.value() - delta.y())
                return True
            if kind == QEvent.Wheel and self._pixmap is not None:
                # Roda do rato: zoom (o mesmo dos botões + e -).
                steps = event.angleDelta().y() / 120
                if steps:
                    self._set_zoom(min(4.0, max(0.25, self._zoom * 1.25 ** steps)))
                return True
            if kind == QEvent.MouseButtonRelease and self._pan_origin is not None:
                self._pan_origin = None
                self.label.unsetCursor()
                return True
        return super().eventFilter(watched, event)

    def _zoom_in(self):
        """Aumenta o zoom."""
        self._set_zoom(min(4.0, self._zoom * 1.25))

    def _zoom_out(self):
        """Diminui o zoom."""
        self._set_zoom(max(0.25, self._zoom / 1.25))

    def _reset_zoom(self):
        """Volta ao zoom de 100 %."""
        self._set_zoom(1.0)

    def _set_zoom(self, zoom: float):
        """Define o zoom e redesenha."""
        self._zoom = zoom
        self.zoom_label.setText(f"{round(zoom * 100)}%")
        self._update_pixmap()

    def closeEvent(self, event):
        self.closed.emit(self.key)
        super().closeEvent(event)

    def _update_pixmap(self):
        """Desenha a imagem com o zoom atual."""
        viewport_size = self.scroll_area.contentsRect().size()
        if (
            self._pixmap is None
            or viewport_size.width() <= 0
            or viewport_size.height() <= 0
        ):
            return
        fitted_size = self._pixmap.size().scaled(
            viewport_size, Qt.KeepAspectRatio
        )
        scaled_size = fitted_size * self._zoom
        scaled_size.setWidth(max(1, scaled_size.width()))
        scaled_size.setHeight(max(1, scaled_size.height()))
        pixmap = self._pixmap.scaled(
            scaled_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        if self._vectors:
            self._paint_vectors(pixmap)
        self.label.setPixmap(pixmap)
        self.label.setFixedSize(scaled_size)

    def _paint_vectors(self, pixmap: QPixmap):
        """Linhas subpíxel por cima da imagem ampliada: o píxel x ocupa
        [x, x + 1] na imagem, por isso o centro (coordenada x) fica em x + 0,5."""
        sx = pixmap.width() / self._pixmap.width()
        sy = pixmap.height() / self._pixmap.height()
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        for points, closed, color in self._vectors:
            pen = QPen(QColor(*color), 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            polygon = QPolygonF([QPointF((x + 0.5) * sx, (y + 0.5) * sy) for x, y in points])
            if closed:
                painter.drawPolygon(polygon)
            else:
                painter.drawPolyline(polygon)
        painter.end()


class BlobDisplayWindow(ImageViewWindow):
    """Janela dos blobs de um só tipo («region» ou «contour»): os vistos
    escolhem os objetos/contornos visíveis."""

    selection_changed = Signal()
    kind = "region"

    def __init__(self, key: str, title: str, parent: QWidget | None = None):
        super().__init__(key, title, parent)
        self.checklist = QListWidget()
        self.checklist.setFlow(QListWidget.LeftToRight)
        self.checklist.setWrapping(True)
        self.checklist.setResizeMode(QListWidget.Adjust)
        self.checklist.setMaximumHeight(96)
        self.checklist.itemChanged.connect(lambda _: self.selection_changed.emit())
        self.layout().addWidget(self.checklist)

    def set_choices(self, indices: list[int], visible: set[int]):
        """Um visto por objeto (ou contorno); `visible` = índices visíveis."""
        label = "Contorno" if self.kind == "contour" else "Objeto"
        self.checklist.blockSignals(True)
        self.checklist.clear()
        for index in indices:
            item = QListWidgetItem(f"{label} {index}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(
                Qt.Checked if index in visible else Qt.Unchecked
            )
            item.setData(Qt.UserRole, index)
            self.checklist.addItem(item)
        self.checklist.blockSignals(False)

    def checked(self) -> set[int]:
        """Números dos blobs marcados na lista."""
        found = set()
        for row in range(self.checklist.count()):
            item = self.checklist.item(row)
            if item.checkState() == Qt.Checked:
                found.add(item.data(Qt.UserRole))
        return found


class ContourDisplayWindow(BlobDisplayWindow):
    """Janela dos contornos dos blobs (como a das regiões)."""
    kind = "contour"


class ImageWindowManager(QObject):
    """Gere as janelas abertas (uma por chave: original, binarização, ...)."""

    def __init__(self, parent_window: QWidget):
        super().__init__(parent_window)
        self._parent = parent_window
        self._windows: dict[str, ImageViewWindow] = {}
        self._opened_count = 0

    def is_open(self, key: str) -> bool:
        """True se a janela com essa chave está aberta."""
        window = self._windows.get(key)
        return window is not None and window.isVisible()

    def get(self, key: str) -> ImageViewWindow | None:
        """Janela com essa chave (ou None)."""
        return self._windows.get(key)

    def open(
        self, key: str, title: str, image: np.ndarray | None,
        factory=ImageViewWindow,
    ):
        """Abre (ou traz para a frente) a janela da chave indicada."""
        window = self._windows.get(key)
        if window is None:
            window = factory(key, title, self._parent)
            window.closed.connect(self._on_closed)
            self._windows[key] = window
            origin = self._parent.mapToGlobal(QPoint(0, 0))
            step = 32 * (self._opened_count % 8)
            window.move(origin.x() + 60 + step, origin.y() + 60 + step)
            self._opened_count += 1
        window.setWindowTitle(title)
        window.set_image(image)
        window.show()
        window.raise_()

    def update(
        self, key: str, image: np.ndarray | None, title: str | None = None
    ):
        """Atualiza a imagem (e o título) só se a janela estiver aberta."""
        if self.is_open(key):
            if title is not None:
                self._windows[key].setWindowTitle(title)
            self._windows[key].set_image(image)

    def close(self, key: str):
        """Fecha a janela com essa chave."""
        window = self._windows.get(key)
        if window is not None and window.isVisible():
            window.close()

    def close_all(self):
        """Fecha todas as janelas de imagem."""
        for key in list(self._windows):
            self.close(key)

    def _on_closed(self, key: str):
        """Janela fechada: esquece-a."""
        window = self._windows.pop(key, None)
        if window is not None:
            window.deleteLater()


class ResultWindowsMixin:
    """Janelas de resultados (antes/depois de cada operação) abertas pelo programa.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    _STEP_WINDOWS = (
        ("gaussiano", "Filtro gaussiano"),
        ("bilateral", "Filtro bilateral"),
        ("difusao", "Difusão anisotrópica"),
        ("clahe", "CLAHE"),
        ("saturacao", "Saturação"),
        ("laplaciano", "Filtro Laplaciano"),
        ("binarizacao", "Binarização"),
        ("remocao", "Remoção de píxeis"),
        ("morfologia", "Dilatação/erosão"),
        ("medicao_det", "Deteção de contornos"),
        ("medicao_ajuste", "Ajuste de contornos"),
        ("medicao", "Medições"),
    )

    # ------------------------------------------------------------------
    # Janelas de antes/depois
    # ------------------------------------------------------------------
    def _open_original_window(self):
        """Abre a imagem original noutra janela."""
        if self.frame is None:
            self.statusBar().showMessage("Não existe imagem para abrir.")
            return
        self.image_windows.open(
            "original", "Imagem original (antes)", self.frame
        )

    def _open_step_window(self, key: str):
        """Abre a janela do resultado de uma operação do programa."""
        stored = self._step_images.get(key)
        title = dict(self._STEP_WINDOWS)[key.split(":")[0]]
        image = stored[0] if stored is not None else None
        if image is None:
            self.statusBar().showMessage(
                f"Ativa primeiro a operação «{title}» para ver o resultado."
            )
            return
        self.image_windows.open(key, stored[1], image)

    def _update_step_windows(self, steps, roi=None, roi_mask=None):
        """steps = [(chave, título, ativa, imagem_resultante), ...]

        Guarda resultados sem abrir janelas; a execução manual decide quando
        os apresenta. Se a ferramenta atua dentro da ROI, mostra só a ROI
        escolhida nessa ferramenta (por omissão, a ativa).
        """
        manager = self.image_windows
        manager.update("original", self.frame)
        for key, title, enabled, image in steps:
            window_title = f"{title} (depois)"
            panel = self._tool_panel(key)
            old_keys = [
                k for k in self._step_images if k.startswith(f"{key}:")
            ]
            for old in old_keys:
                del self._step_images[old]
            if enabled and panel is not None:
                for name, (on, scope) in panel.roi_states().items():
                    if not on or scope == panel.WHOLE_SCOPE:
                        continue
                    step_roi, step_mask = self.canvas.roi_and_mask(name)
                    if step_roi is None:
                        continue
                    self._step_images[f"{key}:{name}"] = (
                        self._roi_only_view(
                            getattr(self, "_entry_images", {}).get(
                                (id(panel), name), image
                            ),
                            step_roi,
                            step_mask,
                        ),
                        f"{title} (depois, só ROI {name})",
                    )
            for old in old_keys:
                shown = self._step_images.get(old)
                manager.update(
                    old, shown[0] if shown else None, shown[1] if shown else None
                )
            for new in self._step_images:
                if new.startswith(f"{key}:") and new not in old_keys:
                    manager.update(new, self._step_images[new][0])
            self._step_images[key] = (image, window_title) if enabled else None
            manager.update(key, image if enabled else None, window_title)
            self._step_enabled[key] = enabled

    def _open_program_window(self, key: str):
        """Abre a janela de uma variável icónica do programa (conforme o tipo)."""
        if key == "original":
            self._open_original_window()
        elif key == "roi" or key.startswith("roi:"):
            self._open_roi_window(key.partition(":")[2] or None)
        elif key.startswith(("blobs:", "script:")):
            self._open_blob_window(key)
        elif key.startswith("scriptimg:"):
            name = key.removeprefix("scriptimg:")
            image = (getattr(self, "script_images", None) or {}).get(name)
            if image is not None:
                self.image_windows.open(key, name, image)
        elif key.startswith("blobs_"):
            self._open_blob_step(key)
        elif key.startswith("captura"):
            self._open_captured_window(key)
        elif key.startswith("limpar"):
            self._open_cleared_window(key)
        elif key == self._ANOMALY_WINDOW_KEY:
            self._open_anomaly_window()
        elif key == self._TRAINING_WINDOW_KEY:
            self._open_training_window()
        else:
            self._open_step_window(key)

    def _toggle_clear_view(self):
        """Limpa a janela «Imagem» (ou volta a mostrar o que lá estava)."""
        if self.canvas.view_cleared():
            self.canvas.restore_view()
        else:
            self.canvas.clear_view()
