"""
Pré-visualização da etiquetagem automática antes do treino YOLO.

Grelha de miniaturas com a caixa de cada imagem (verde = OK, laranja =
aviso, vermelho = sem caixa, azul = corrigida pelo operador). O operador
pode:
  - excluir/incluir imagens (caixa de seleção de cada miniatura);
  - filtrar por classe e por estado;
  - abrir uma imagem (duplo clique) e desenhar a caixa à mão, ou repor a
    caixa automática.
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QVBoxLayout, QWidget,
)

from ferramentas.deteccao.deteccao.yolo import yolo_dataset as yd

THUMB = QSize(176, 132)

COLORS = {  # BGR
    "ok": (60, 170, 60),
    "warning": (0, 150, 255),
    "error": (50, 50, 220),
    "manual": (230, 140, 30),
}

FILTER_ALL, FILTER_ATTENTION, FILTER_EXCLUDED = range(3)


def item_kind(item: yd.AutoLabel) -> str:
    """Tipo da etiqueta para o filtro (ok, atenção ou excluída)."""
    if item.status == yd.STATUS_MANUAL:
        return "manual"
    if item.box is None or item.status in yd.ERROR_STATUSES:
        return "error"
    if item.status in yd.WARNING_STATUSES:
        return "warning"
    return "ok"


def to_qimage(image: np.ndarray) -> QImage:
    """Converte uma imagem BGR (numpy) em QImage."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    return QImage(image.data, w, h, 3 * w, QImage.Format_BGR888).copy()


def shrink(image: np.ndarray | None) -> tuple[np.ndarray | None, float]:
    """Imagem reduzida ao tamanho da miniatura e a escala usada."""
    if image is None:
        return None, 1.0
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(THUMB.width() / w, THUMB.height() / h)
    small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return small, scale


def thumbnail(item: yd.AutoLabel, small: np.ndarray | None, scale: float) -> QPixmap:
    """Miniatura com a caixa desenhada e escurecida se excluída."""
    if small is None:
        canvas = np.full((THUMB.height(), THUMB.width(), 3), 60, np.uint8)
        cv2.putText(canvas, "?", (THUMB.width() // 2 - 10, THUMB.height() // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        return QPixmap.fromImage(to_qimage(canvas))
    small = small.copy()
    color = COLORS[item_kind(item)]
    if item.box is not None:
        x, y, bw, bh = (int(round(v * scale)) for v in item.box)
        cv2.rectangle(small, (x, y), (x + bw - 1, y + bh - 1), color, 2)
    else:
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1), color, 3)
    if item.excluded:
        small = (small * 0.35).astype(np.uint8)
    return QPixmap.fromImage(to_qimage(small))


# ------------------------------------------------------- editor de caixa

class BoxCanvas(QWidget):
    """Mostra a imagem e deixa desenhar uma caixa com o rato."""

    box_changed = Signal()

    def __init__(self, image: np.ndarray, box: yd.Box | None, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setCursor(Qt.CrossCursor)
        self.image = image
        self.pixmap = QPixmap.fromImage(to_qimage(image))
        self.box = box
        self._drag_start: QPointF | None = None
        self._drag_now: QPointF | None = None

    def _geometry(self) -> tuple[float, float, float]:
        """Escala e deslocamento da imagem dentro do widget."""
        iw, ih = self.pixmap.width(), self.pixmap.height()
        scale = min(self.width() / iw, self.height() / ih)
        ox = (self.width() - iw * scale) / 2
        oy = (self.height() - ih * scale) / 2
        return scale, ox, oy

    def to_image(self, point: QPointF) -> tuple[float, float]:
        """Converte um ponto do widget em coordenadas da imagem."""
        scale, ox, oy = self._geometry()
        x = (point.x() - ox) / scale
        y = (point.y() - oy) / scale
        return (min(max(x, 0.0), self.pixmap.width()),
                min(max(y, 0.0), self.pixmap.height()))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(40, 40, 40))
        scale, ox, oy = self._geometry()
        target = QRectF(ox, oy, self.pixmap.width() * scale, self.pixmap.height() * scale)
        painter.drawPixmap(target, self.pixmap, QRectF(self.pixmap.rect()))
        rect = None
        if self._drag_start is not None and self._drag_now is not None:
            rect = QRectF(self._drag_start, self._drag_now).normalized()
        elif self.box is not None:
            x, y, w, h = self.box
            rect = QRectF(ox + x * scale, oy + y * scale, w * scale, h * scale)
        if rect is not None:
            painter.setPen(QPen(QColor(30, 140, 230), 2))
            painter.drawRect(rect)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_start = self._drag_now = event.position()
            self.update()

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            self._drag_now = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self._drag_start is None:
            return
        x0, y0 = self.to_image(self._drag_start)
        x1, y1 = self.to_image(event.position())
        self._drag_start = self._drag_now = None
        if abs(x1 - x0) >= 2 and abs(y1 - y0) >= 2:
            self.box = (int(min(x0, x1)), int(min(y0, y1)),
                        int(abs(x1 - x0)), int(abs(y1 - y0)))
            self.box_changed.emit()
        self.update()


class BoxEditorDialog(QDialog):
    """Corrigir a caixa de uma imagem: desenhar à mão ou repor a automática."""

    def __init__(self, item: yd.AutoLabel, image: np.ndarray, parent=None):
        super().__init__(parent)
        self.item = item
        self.setWindowTitle(f"{item.class_name} – {item.image_path.name}")
        self.resize(820, 680)
        layout = QVBoxLayout(self)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.canvas = BoxCanvas(image, item.box)
        self.canvas.box_changed.connect(self._update_status)
        layout.addWidget(self.canvas, 1)
        hint = QLabel("Arrasta com o rato para desenhar a caixa do objeto.")
        layout.addWidget(hint)

        buttons = QDialogButtonBox()
        self.btn_restore = buttons.addButton("Repor automática", QDialogButtonBox.ResetRole)
        self.btn_restore.clicked.connect(self._restore)
        self.btn_restore.setEnabled(item.auto_box is not None or item.status == yd.STATUS_MANUAL)
        self.btn_exclude = buttons.addButton("Excluir imagem", QDialogButtonBox.DestructiveRole)
        self.btn_exclude.clicked.connect(self._exclude)
        self.btn_save = buttons.addButton("Guardar", QDialogButtonBox.AcceptRole)
        self.btn_save.clicked.connect(self._save)
        buttons.addButton("Cancelar", QDialogButtonBox.RejectRole).clicked.connect(self.reject)
        layout.addWidget(buttons)
        self._restored = False
        self._update_status()

    def _update_status(self):
        """Atualiza o texto do estado e os botões do editor da caixa."""
        if self.canvas.box is None:
            self.lbl_status.setText(
                f"{yd.STATUS_TEXT[self.item.status]}. Desenha a caixa à mão "
                "ou exclui a imagem."
            )
        elif self.canvas.box != self.item.box:
            self.lbl_status.setText("Caixa nova (por guardar).")
        else:
            self.lbl_status.setText(yd.STATUS_TEXT[self.item.status] + ".")
        self.btn_save.setEnabled(self.canvas.box is not None)

    def _restore(self):
        """Volta à caixa automática."""
        self._restored = True
        self.canvas.box = self.item.auto_box
        self.canvas.update()
        self.lbl_status.setText(
            "Caixa automática reposta (por guardar). "
            + yd.STATUS_TEXT[self.item.auto_status] + "."
        )
        self.btn_save.setEnabled(True)

    def _save(self):
        """Guarda a caixa desenhada (ou a automática) e fecha."""
        if self._restored and self.canvas.box == self.item.auto_box:
            self.item.restore_auto()
        elif self.canvas.box != self.item.box:
            try:
                self.item.set_manual_box(self.canvas.box)
            except yd.DatasetError:
                return
        self.accept()

    def _exclude(self):
        """Exclui a imagem do treino e fecha."""
        self.item.excluded = True
        self.accept()


# ------------------------------------------------------------ pré-visualização

class YoloPreviewDialog(QDialog):
    """Rever as etiquetas automáticas; aceitar = treinar com as incluídas."""

    LOAD_CHUNK = 12  # miniaturas carregadas por ciclo (a interface não pára)

    def __init__(self, report: yd.LabelReport, parent=None, read_image=None):
        super().__init__(parent)
        self.report = report
        self.read_image = read_image or yd.read_image
        self.setWindowTitle("Rever etiquetas antes do treino")
        self.resize(1000, 720)
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Confirma as caixas geradas automaticamente. Desmarca as imagens "
            "mal etiquetadas ou faz duplo clique para corrigir a caixa. "
            "<span style='color:#3caa3c'>■</span> OK "
            "<span style='color:#ff9600'>■</span> aviso "
            "<span style='color:#dc3232'>■</span> sem caixa "
            "<span style='color:#1e8ce6'>■</span> corrigida"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Classe:"))
        self.combo_class = QComboBox()
        self.combo_class.addItem("Todas", None)
        for name in report.classes:
            self.combo_class.addItem(name, name)
        self.combo_class.currentIndexChanged.connect(self._apply_filter)
        filters.addWidget(self.combo_class)
        filters.addWidget(QLabel("Mostrar:"))
        self.combo_filter = QComboBox()
        self.combo_filter.addItems(["Todas", "Só avisos e sem caixa", "Só excluídas"])
        self.combo_filter.currentIndexChanged.connect(self._apply_filter)
        filters.addWidget(self.combo_filter)
        filters.addStretch(1)
        self.btn_exclude_warnings = QPushButton("Excluir as com aviso")
        self.btn_exclude_warnings.clicked.connect(self._exclude_warnings)
        filters.addWidget(self.btn_exclude_warnings)
        self.btn_include_all = QPushButton("Incluir todas")
        self.btn_include_all.clicked.connect(self._include_all)
        filters.addWidget(self.btn_include_all)
        layout.addLayout(filters)

        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.IconMode)
        self.grid.setIconSize(THUMB)
        self.grid.setGridSize(QSize(THUMB.width() + 24, THUMB.height() + 46))
        self.grid.setResizeMode(QListWidget.Adjust)
        self.grid.setMovement(QListWidget.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(True)
        self.grid.setSpacing(4)
        self.grid.itemChanged.connect(self._item_changed)
        self.grid.itemDoubleClicked.connect(self._edit_item)
        layout.addWidget(self.grid, 1)

        self.lbl_summary = QLabel()
        self.lbl_summary.setWordWrap(True)
        layout.addWidget(self.lbl_summary)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.btn_train = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._items: list[QListWidgetItem] = []
        self._small: dict[int, tuple[np.ndarray | None, float]] = {}
        self._updating = False
        for index, label in enumerate(report.items):
            widget_item = QListWidgetItem(label.image_path.name)
            widget_item.setData(Qt.UserRole, index)
            widget_item.setSizeHint(self.grid.gridSize())
            self.grid.addItem(widget_item)
            self._items.append(widget_item)
            self._refresh_item(index, load=False)
        self._to_load = list(range(len(report.items)))
        self._loader = QTimer(self)
        self._loader.setInterval(0)
        self._loader.timeout.connect(self._load_some)
        self._loader.start()
        self._apply_filter()
        self._update_summary()

    # --------------------------------------------------------- miniaturas

    def _load_some(self):
        """Carrega mais algumas miniaturas (em fundo, para não bloquear)."""
        for _ in range(self.LOAD_CHUNK):
            if not self._to_load:
                self._loader.stop()
                return
            self._refresh_item(self._to_load.pop(0))

    def _refresh_item(self, index: int, load: bool = True):
        """Atualiza o item da lista (texto, dica, caixa de seleção e miniatura)."""
        label = self.report.items[index]
        widget_item = self._items[index]
        if load and index not in self._small:
            self._small[index] = shrink(self.read_image(label.image_path))
        self._updating = True
        try:
            if load:
                widget_item.setIcon(QIcon(thumbnail(label, *self._small[index])))
            flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            if label.box is not None and label.status not in yd.ERROR_STATUSES:
                flags |= Qt.ItemIsUserCheckable
            widget_item.setFlags(flags)
            widget_item.setCheckState(Qt.Checked if label.usable else Qt.Unchecked)
            widget_item.setText(f"{label.class_name}\n{label.image_path.name}")
            tip = yd.STATUS_TEXT[label.status]
            if label.excluded:
                tip += " · excluída"
            widget_item.setToolTip(f"{label.image_path}\n{tip}")
        finally:
            self._updating = False

    # -------------------------------------------------------------- ações

    def _item_changed(self, widget_item: QListWidgetItem):
        """Caixa de seleção do item: inclui/exclui a imagem do treino."""
        if self._updating:
            return
        index = widget_item.data(Qt.UserRole)
        label = self.report.items[index]
        label.excluded = widget_item.checkState() != Qt.Checked
        self._refresh_item(index)
        self._apply_filter()
        self._update_summary()

    def _edit_item(self, widget_item: QListWidgetItem):
        """Duplo clique: abre o editor da caixa da imagem."""
        index = widget_item.data(Qt.UserRole)
        label = self.report.items[index]
        image = self.read_image(label.image_path)
        if image is None:
            return
        editor = BoxEditorDialog(label, image, self)
        if self.open_editor(editor):
            self._refresh_item(index)
            self._apply_filter()
            self._update_summary()

    def open_editor(self, editor: BoxEditorDialog) -> bool:
        """Abre o editor da caixa; True se foi guardado."""
        return editor.exec() == QDialog.Accepted

    def _exclude_warnings(self):
        """Exclui todas as imagens com avisos."""
        for index, label in enumerate(self.report.items):
            if label.status in yd.WARNING_STATUSES and not label.excluded:
                label.excluded = True
                self._refresh_item(index)
        self._apply_filter()
        self._update_summary()

    def _include_all(self):
        """Inclui todas as imagens com caixa."""
        for index, label in enumerate(self.report.items):
            if label.excluded:
                label.excluded = False
                self._refresh_item(index)
        self._apply_filter()
        self._update_summary()

    def _apply_filter(self):
        """Mostra só os itens do filtro escolhido."""
        wanted_class = self.combo_class.currentData()
        mode = self.combo_filter.currentIndex()
        for index, label in enumerate(self.report.items):
            visible = wanted_class is None or label.class_name == wanted_class
            if mode == FILTER_ATTENTION:
                visible &= item_kind(label) in ("warning", "error")
            elif mode == FILTER_EXCLUDED:
                visible &= not label.usable
            self._items[index].setHidden(not visible)

    def _update_summary(self):
        """Atualiza o resumo (imagens usadas/excluídas) e o botão «Treinar»."""
        usable = self.report.usable_items()
        per_class = {name: 0 for name in self.report.classes}
        for label in usable:
            per_class[label.class_name] += 1
        parts = ", ".join(f"{name}: {n}" for name, n in per_class.items())
        missing = [name for name, n in per_class.items() if n == 0]
        text = (
            f"<b>{len(usable)}</b> de {len(self.report.items)} imagens no "
            f"treino ({parts})."
        )
        if missing:
            text += (
                " <span style='color:#c0392b'>Sem imagens: "
                + ", ".join(missing) + ".</span>"
            )
        self.lbl_summary.setText(text)
        self.btn_train.setText(f"Treinar com {len(usable)} imagens")
        self.btn_train.setEnabled(bool(usable) and not missing)
