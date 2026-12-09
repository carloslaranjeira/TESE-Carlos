"""Formulário de uma função (vista «Procurar» da janela Ferramentas).

Mostra um campo por parâmetro da chamada, a linha de código resultante e o
botão «Aplicar», que pede para a escrever na janela de programa. Não executa
nada: a linha só faz efeito no Run, como se fosse escrita à mão.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from interface_usuario.outros.janela_ferramentas.catalogo_funcoes import Function, Param, call_for


class _MetricField(QWidget):
    """Medida do measure_polygon: ativa + mínimo + máximo."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.check = QCheckBox("Medir")
        self.low = QLineEdit("-1")
        self.high = QLineEdit("-1")
        for edit, tip in ((self.low, "Mínimo (-1 = sem limite)"),
                          (self.high, "Máximo (-1 = sem limite)")):
            edit.setToolTip(tip)
            edit.setMaximumWidth(90)
            edit.textChanged.connect(self.changed)
        self.check.toggled.connect(self._sync)
        self.check.toggled.connect(self.changed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.check)
        layout.addWidget(QLabel("mín."))
        layout.addWidget(self.low)
        layout.addWidget(QLabel("máx."))
        layout.addWidget(self.high)
        layout.addStretch(1)
        self._sync(False)

    def _sync(self, on: bool):
        """Ativa a caixa do valor só quando a opção está marcada."""
        self.low.setEnabled(on)
        self.high.setEnabled(on)

    def value(self):
        """Valor do campo (texto) ou vazio se a opção não estiver marcada."""
        return (self.check.isChecked(), self.low.text(), self.high.text())


class FunctionForm(QWidget):
    """Parâmetros de uma função + pré-visualização + Aplicar."""

    apply_requested = Signal(str)       # linha de código

    def __init__(self, parent=None):
        super().__init__(parent)
        self.function: Function | None = None
        self._fields: dict[str, QWidget] = {}
        self._values: dict[str, object] = {}
        # () -> (variáveis icónicas, ROIs) já conhecidas (para sugerir)
        self.suggestions: Callable[[], tuple[list[str], list[str]]] = lambda: ([], [])
        # () -> escala da calibração (mm/px) ou None: unidade dos parâmetros.
        self.scale: Callable[[], float | None] = lambda: None

        self.lbl_title = QLabel()
        font = self.lbl_title.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 1)
        self.lbl_title.setFont(font)
        self.lbl_description = QLabel()
        self.lbl_description.setWordWrap(True)
        self.lbl_description.setStyleSheet("color: #666;")

        self._form_host = QWidget()
        self._form = QFormLayout(self._form_host)
        self._form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidget(self._form_host)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        self.lbl_preview = QLabel()
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.lbl_preview.setFont(mono)
        self.lbl_preview.setStyleSheet(
            "background: #f4f4f4; color: #222; border: 1px solid #ccc; padding: 4px;"
        )
        self.lbl_error = QLabel()
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setStyleSheet("color: #c0392b;")
        self.btn_apply = QPushButton("Aplicar")
        self.btn_apply.setToolTip(
            "Escreve a linha na janela de programa (a seguir à linha do cursor). "
            "Só é executada no Run."
        )
        self.btn_apply.clicked.connect(self._apply)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.btn_apply)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_description)
        layout.addWidget(scroll, 1)
        layout.addWidget(QLabel("Código:"))
        layout.addWidget(self.lbl_preview)
        layout.addWidget(self.lbl_error)
        layout.addLayout(buttons)

    # ---------- função ----------
    def set_function(self, function: Function):
        """Mostra o formulário do operador dado."""
        self.function = function
        self._values = {}
        self.lbl_title.setText(function.label)
        self.lbl_description.setText(function.description)
        self._rebuild()

    def _rebuild(self):
        """Volta a criar os campos do formulário (os parâmetros podem ter mudado)."""
        while self._form.rowCount():
            self._form.removeRow(0)
        self._fields = {}
        params = self.function.parameters(self._values) if self.function else []
        if not params:
            self._form.addRow(QLabel("Esta função não tem parâmetros."))
        images, rois = self.suggestions()
        for param in params:
            field = self._make_field(param, images, rois)
            self._fields[param.name] = field
            unit = ""
            if param.unit:
                calibrated = self.scale() is not None
                unit = (
                    (" (mm²)" if calibrated else " (px²)") if param.unit == "area"
                    else (" (mm)" if calibrated else " (px)")
                )
            label = QLabel(f"{param.name}{unit}:")
            if param.help:
                label.setToolTip(param.help)
                field.setToolTip(param.help)
            self._form.addRow(label, field)
        self._update_preview()

    def _make_field(self, param: Param, images: list[str], rois: list[str]) -> QWidget:
        """Cria o campo de um parâmetro (texto, lista, imagem, ROI, ficheiro, ...)."""
        current = self._values.get(param.name, param.default)
        if param.kind == "metric":
            field = _MetricField()
            if isinstance(current, tuple):
                field.check.setChecked(current[0])
                field.low.setText(current[1])
                field.high.setText(current[2])
            field.changed.connect(self._on_changed)
            return field
        if param.kind in ("choice", "image", "roi", "roi_opt"):
            combo = QComboBox()
            if param.kind == "choice":
                combo.addItems(list(param.options))
            else:
                combo.setEditable(True)
                items = {
                    "image": images, "roi": rois, "roi_opt": [""] + rois,
                }[param.kind]
                if param.default and param.default not in items:
                    items = [param.default, *items]
                combo.addItems(list(dict.fromkeys(items)))
                combo.lineEdit().setPlaceholderText(
                    "(imagem toda)" if param.kind == "roi_opt" else ""
                )
            index = combo.findText(str(current))
            if index >= 0:
                combo.setCurrentIndex(index)
            elif combo.isEditable():
                combo.setEditText(str(current))
            if param.kind == "choice":
                combo.currentTextChanged.connect(
                    lambda _t, p=param: self._on_changed(rebuild=p.rebuild)
                )
            else:
                combo.editTextChanged.connect(lambda _t: self._on_changed())
            return combo
        edit = QLineEdit(str(current))
        edit.textChanged.connect(lambda _t: self._on_changed())
        if param.kind != "file":
            return edit
        browse = QToolButton()
        browse.setText("...")
        browse.setToolTip("Escolher o ficheiro")
        browse.clicked.connect(lambda: self._browse(edit, param))
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        row.addWidget(browse)
        holder.edit = edit
        return holder

    def _browse(self, edit: QLineEdit, param: Param):
        """Escolhe um ficheiro para o parâmetro."""
        if self.function is not None and self.function.name == "write_json":
            path, _ = QFileDialog.getSaveFileName(
                self, "Ficheiro JSON", edit.text(), "JSON (*.json);;Todos (*)"
            )
            if path:
                edit.setText(path)
            return
        if self.function is not None and self.function.name == "read_cad_contours":
            filters = "CAD (*.step *.stp *.iges *.igs);;Todos (*)"
        else:
            filters = "Imagens (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;Todos (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Escolher ficheiro", "", filters)
        if path:
            edit.setText(path)

    # ---------- valores ----------
    def _field_value(self, field: QWidget):
        """Valor atual de um campo do formulário."""
        if isinstance(field, _MetricField):
            return field.value()
        if isinstance(field, QComboBox):
            return field.currentText()
        if isinstance(field, QLineEdit):
            return field.text()
        return field.edit.text()

    def values(self) -> dict:
        """Valores atuais de todos os campos."""
        return {name: self._field_value(field) for name, field in self._fields.items()}

    def _on_changed(self, rebuild: bool = False):
        """Mudou um campo: atualiza a pré-visualização (e os campos, se preciso)."""
        self._values.update(self.values())
        if rebuild:
            self._rebuild()
        else:
            self._update_preview()

    def code(self) -> str:
        """Linha de código; ValueError se algum campo é inválido."""
        if self.function is None:
            raise ValueError("Escolhe uma função.")
        values = dict(self._values)
        values.update(self.values())
        return call_for(self.function, values)

    def _update_preview(self):
        """Mostra a linha de código que vai ser inserida."""
        try:
            self.lbl_preview.setText(self.code())
            self.lbl_error.setText("")
            self.btn_apply.setEnabled(True)
        except ValueError as exc:
            self.lbl_error.setText(str(exc))
            self.btn_apply.setEnabled(False)

    def _apply(self):
        """Pede para inserir a linha de código no programa."""
        try:
            line = self.code()
        except ValueError as exc:
            self.lbl_error.setText(str(exc))
            return
        self.apply_requested.emit(line)
