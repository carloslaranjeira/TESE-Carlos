"""Janela da nuvem de pontos 3D (dev_display_point_cloud_3d).

Mesmo estilo das outras janelas de resultados (HalconImageWindow: barra de
cima com ◀ ▶, zoom e «Ajustar»; mensagens e legenda desenhadas pela vista).
A nuvem é desenhada por projeção ortográfica com z-buffer (o ponto mais
perto da vista fica por cima), sem bibliotecas 3D:

* botão esquerdo arrastado — roda a peça;
* botão direito arrastado — desloca; roda do rato — zoom;
* duplo clique / «Repor vista» — volta à vista inicial (de cima, inclinada).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QComboBox, QLabel

from interface_usuario.outros.janela_imagem.janela_halcon import (
    GraphicsView,
    HalconImageWindow,
)

RENDER_SIZE = 900                       # píxeis da imagem desenhada (quadrada)
BACKGROUND = (60, 60, 60)               # BGR: fundo cinzento escuro
DEFAULT_YAW, DEFAULT_PITCH = -30.0, -55.0   # graus: vista de cima, inclinada
COLOR_MODES = ("Desvio", "Altura", "Cor RGB")


def rotation(yaw: float, pitch: float) -> np.ndarray:
    """Matriz de rotação: primeiro em torno de z (yaw), depois de x (pitch)."""
    a, b = np.radians(yaw), np.radians(pitch)
    rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    return rx @ rz


def render_points(points: np.ndarray, colors: np.ndarray, yaw: float, pitch: float,
                  size: int = RENDER_SIZE, point_px: int = 2) -> np.ndarray:
    """Imagem BGR (size × size) da nuvem vista da direção (yaw, pitch):
    projeção ortográfica, escala para caber, pontos de `point_px` píxeis; os
    mais perto da vista são desenhados por último (ficam por cima)."""
    image = np.empty((size, size, 3), np.uint8)
    image[:] = BACKGROUND
    if len(points) == 0:
        return image
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = max(float(np.linalg.norm(points - center, axis=1).max()), 1e-9)
    p = (points - center) @ rotation(yaw, pitch).T
    scale = 0.46 * size / radius
    x = np.round(p[:, 0] * scale + size / 2).astype(np.int64)
    y = np.round(-p[:, 1] * scale + size / 2).astype(np.int64)
    order = np.argsort(p[:, 2])                     # longe → perto
    x, y, c = x[order], y[order], colors[order]
    for dy in range(point_px):
        for dx in range(point_px):
            xx, yy = x + dx, y + dy
            inside = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
            image[yy[inside], xx[inside]] = c[inside]   # o último (mais perto) fica
    return image


class PointCloudView(GraphicsView):
    """Vista da nuvem: o esquerdo roda, o direito desloca, a roda faz zoom."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points = np.zeros((0, 3))
        self._colors = np.zeros((0, 3), np.uint8)
        self.yaw, self.pitch = DEFAULT_YAW, DEFAULT_PITCH
        self._rotating: QPointF | None = None

    def set_cloud(self, points: np.ndarray, colors: np.ndarray):
        """Pontos (N × 3, mm) e cores (N × 3, BGR uint8) a desenhar."""
        self._points = np.asarray(points, np.float64)
        self._colors = np.asarray(colors, np.uint8)
        self._render()

    def reset_view(self):
        self.yaw, self.pitch = DEFAULT_YAW, DEFAULT_PITCH
        self._render()
        self.fit()

    def _render(self):
        self.set_image(render_points(self._points, self._colors, self.yaw, self.pitch))

    # ---------- rato ----------
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._rotating = event.position()
            self.setCursor(Qt.SizeAllCursor)
            event.accept()
            return
        if event.button() == Qt.RightButton:
            # Deslocar: o mesmo que o arrastar das outras janelas.
            self._drag = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._rotating is not None:
            delta = event.position() - self._rotating
            self._rotating = event.position()
            self.yaw += 0.4 * delta.x()
            self.pitch = float(np.clip(self.pitch + 0.4 * delta.y(), -180.0, 180.0))
            self._render()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            self._rotating = None
            self._drag = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset_view()


class PointCloudWindow(HalconImageWindow):
    """Janela da nuvem de pontos (uma vista PointCloudView), com a escolha
    das cores e «Repor vista» na barra de cima."""

    def __init__(self, parent, title: str, pane: str):
        super().__init__(parent, title, [pane])
        old = self.views[0]
        view = PointCloudView()
        view.view_changed.connect(self._update_zoom_label)
        for layout in self._layouts_with(old):
            layout.replaceWidget(old, view)
        old.deleteLater()
        self.views[0] = view
        # Cores e «Repor vista», antes do zoom.
        stretch = next(i for i in range(self.controls.count())
                       if self.controls.itemAt(i).spacerItem() is not None)
        self.color_combo = QComboBox()
        self.color_combo.addItems(list(COLOR_MODES))
        self.color_combo.setToolTip("Cor dos pontos")
        self.controls.insertWidget(stretch + 1, QLabel("  Cores:"))
        self.controls.insertWidget(stretch + 2, self.color_combo)
        self.reset_button = self._button("Repor vista", "Vista inicial (duplo clique)",
                                         view.reset_view, stretch + 3)

    def _layouts_with(self, widget):
        """Layouts da janela que contêm `widget` (para o substituir)."""
        found = []
        stack = [self.layout()]
        while stack:
            layout = stack.pop()
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if item.widget() is widget:
                    found.append(layout)
                elif item.layout() is not None:
                    stack.append(item.layout())
        return found
