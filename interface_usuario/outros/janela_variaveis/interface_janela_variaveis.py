"""Janela de variáveis ao estilo do HDevelop (Halcon).

Tem duas zonas, como no HDevelop:
  - Variáveis icónicas: imagens, regiões e resultados gráficos, com miniatura.
    Duplo clique abre a variável numa janela própria.
  - Variáveis de controlo: nome, valor e tipo (integer, real, string,
    boolean, tuple).
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QAbstractItemView,
    QGroupBox,
    QHeaderView,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from interface_usuario.outros.janela_imagem.tela_imagem import bgr_to_qimage
from PySide6.QtWidgets import QPlainTextEdit
from ferramentas.verificacoes.verificacoes import inspection_rows
from interface_usuario.outros.janela_imagem.janelas_imagem import render_overlays
from interface_usuario.outros.janela_programacao.programa import (
    communication_rows,
    program_renames,
)
from interface_usuario.outros.janela_programacao.variaveis_usuario import (
    MESSAGE_NAMES,
    user_message,
    user_output,
    user_variables,
)

THUMBNAIL_SIZE = 64
TILE_SIZE = QSize(72, 86)
UNDEFINED_COLOR = QColor("#f7931e")

KIND_LABELS = {
    "image": "image",
    "region": "region",
    "xld": "xld",
    "communication": "Comunicação",
    "point": "ponto",
    "inspection": "Inspeção",
}


@dataclass
class IconicVariable:
    """Variável icónica da janela de variáveis (imagem, região ou contornos)."""
    key: str          # identificador usado para abrir a janela
    name: str         # nome mostrado na lista
    kind: str         # "image", "region" ou "xld"
    image: np.ndarray | None   # None = variável indefinida (mosaico «?»)
    objects: int = 0           # nº de objetos (regiões/contornos) da variável


@dataclass
class ControlVariable:
    """Variável de controlo da janela de variáveis (nome e valor)."""
    name: str
    value: str
    type: str         # integer, real, string, boolean, tuple, undefined


def format_control_value(value) -> tuple[str, str]:
    """Converte um valor Python para (texto, tipo HDevelop)."""
    if value is None:
        return "?", "undefined"
    if isinstance(value, (bool, np.bool_)):
        return ("true" if value else "false"), "boolean"
    if isinstance(value, (int, np.integer)):
        return str(int(value)), "integer"
    if isinstance(value, (float, np.floating)):
        return repr(float(value)), "real"       # valor completo
    if isinstance(value, str):
        return value, "string"
    if isinstance(value, (list, tuple, set, np.ndarray)):
        items = [format_control_value(item)[0] for item in list(value)]
        return "[" + ", ".join(items) + "]", "tuple"
    if type(value).__name__.endswith("Handle"):     # ex.: OpcUaHandle
        return str(value), "handle"
    return str(value), "string"


def _undefined_icon() -> QIcon:
    """Mosaico laranja com «?», como no HDevelop para variáveis indefinidas."""
    pixmap = QPixmap(THUMBNAIL_SIZE, THUMBNAIL_SIZE)
    pixmap.fill(UNDEFINED_COLOR)
    painter = QPainter(pixmap)
    font = QFont()
    font.setBold(True)
    font.setPixelSize(int(THUMBNAIL_SIZE * 0.7))
    painter.setFont(font)
    painter.setPen(Qt.white)
    painter.drawText(pixmap.rect(), Qt.AlignCenter, "?")
    painter.end()
    return QIcon(pixmap)


def _thumbnail(image: np.ndarray | None) -> QIcon:
    """Miniatura da imagem para a lista de variáveis icónicas («?» se indefinida)."""
    if image is None:
        return _undefined_icon()
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    # Todas as miniaturas do mesmo tamanho (quadradas): recorte central do
    # maior quadrado da imagem, que preenche o mosaico. A imagem inteira vê-se
    # ao abrir a variável (duplo clique).
    height, width = image.shape[:2]
    side = max(1, min(height, width))
    top, left = (height - side) // 2, (width - side) // 2
    square = np.ascontiguousarray(image[top:top + side, left:left + side])
    small = cv2.resize(
        square,
        (THUMBNAIL_SIZE, THUMBNAIL_SIZE),
        interpolation=cv2.INTER_AREA if side >= THUMBNAIL_SIZE else cv2.INTER_NEAREST,
    )
    return QIcon(QPixmap.fromImage(bgr_to_qimage(small)))


def _tooltip(variable: IconicVariable) -> str:
    """Dica da variável icónica (nome, tipo e tamanho/canais da imagem)."""
    kind = KIND_LABELS.get(variable.kind, variable.kind)
    image = variable.image
    if image is None:
        return f"{variable.name}\n{kind}: indefinida"
    if variable.kind == "communication":
        return f"{variable.name}\n{kind} (duplo clique: ver as mensagens)"
    if variable.kind == "point":
        return f"{variable.name}\n{kind} (linha, coluna)"
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    return f"{variable.name}\n{kind} {width}×{height}, {channels} canal(is)"


class LineField(QLabel):
    """Campo branco de uma linha (só o texto; o nome fica fora, à esquerda):
    usado na «Mensagem» e no «Estado». Mostra a primeira linha cortada com
    «…»; duplo clique (ou o menu) pede a janela com o histórico."""

    open_requested = Signal()

    def __init__(self, hint: str = "Duplo clique: abrir todas as mensagens numa janela."):
        super().__init__()
        self._text = ""
        self._hint = hint
        self.setObjectName("lineField")
        self.setStyleSheet(
            "QLabel#lineField { background: palette(base); color: palette(text);"
            " border: 1px solid palette(mid); border-radius: 2px; }"
        )
        self.setTextFormat(Qt.PlainText)
        self.setContentsMargins(4, 1, 4, 1)
        # Altura fixa (uma linha): não muda com o texto.
        self.setFixedHeight(self.fontMetrics().height() + 6)
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.set_message("")

    def message(self) -> str:
        """Texto completo do campo."""
        return self._text

    def set_message(self, text: str):
        """Muda o texto (mostra só a primeira linha, cortada)."""
        self._text = str(text or "")
        self.setToolTip((self._text + "\n\n" if self._text else "") + self._hint)
        self._update_elided()

    def _update_elided(self):
        """Mostra a primeira linha cortada com «…» à largura disponível."""
        # Só a primeira linha, cortada com «…» à largura disponível.
        first = self._text.splitlines()[0] if self._text else ""
        if "\n" in self._text.strip():
            first += " …"
        width = max(10, self.contentsRect().width())
        self.setText(self.fontMetrics().elidedText(first, Qt.ElideRight, width))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._update_elided()

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        self.open_requested.emit()
        super().mouseDoubleClickEvent(event)

    def _menu(self, position):
        """Menu do campo: abrir numa janela ou copiar o texto."""
        menu = QMenu(self)
        open_action = menu.addAction("Abrir numa janela")
        copy_action = menu.addAction("Copiar mensagem")
        chosen = menu.exec(self.mapToGlobal(position))
        if chosen is open_action:
            self.open_requested.emit()
        elif chosen is copy_action:
            QGuiApplication.clipboard().setText(self._text)


def captioned(caption: str, field: QWidget) -> QWidget:
    """Nome à esquerda, fora do campo: «Mensagem: [ ... ]»."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 2, 0, 0)
    layout.setSpacing(6)
    label = QLabel(caption)
    layout.addWidget(label, 0)
    layout.addWidget(field, 1)
    layout.addStretch(0)    # sobra, se o campo tiver largura máxima
    row.caption = label
    return row


class VariablesPanel(QWidget):
    """Variáveis icónicas (em cima) e variáveis de controlo (em baixo)."""

    iconic_activated = Signal(str)
    iconic_object_requested = Signal(str, int)  # chave, objeto (1-based)
    message_requested = Signal()  # abrir a janela com todos os prints

    def __init__(self):
        super().__init__()
        self._iconic_keys: list[str] = []
        self._iconic_objects: dict[str, int] = {}
        self._iconic_kinds: dict[str, str] = {}
        self.object_visible = lambda key, number: False
        self._iconic_images: dict[str, np.ndarray] = {}
        self._control_data: dict[str, list[ControlVariable]] = {}
        # «Mensagem»: a do código (print/set_message), ou a da variável
        # icónica selecionada; mostrada na linha fixa do fundo.
        self._message: str | None = None
        self._messages_by_key: dict[str, str] = {}

        self.iconic_list = QListWidget()
        self.iconic_list.setViewMode(QListView.IconMode)
        self.iconic_list.setFlow(QListView.LeftToRight)
        self.iconic_list.setWrapping(False)
        self.iconic_list.setMovement(QListView.Static)
        self.iconic_list.setWordWrap(False)
        self.iconic_list.setTextElideMode(Qt.ElideRight)
        self.iconic_list.setIconSize(QSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE))
        self.iconic_list.setGridSize(TILE_SIZE)
        self.iconic_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.iconic_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.iconic_list.setSpacing(0)
        self._fit_iconic_height()
        self.iconic_list.setUniformItemSizes(True)
        self.iconic_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.iconic_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.iconic_list.itemDoubleClicked.connect(self._on_iconic_activated)
        self.iconic_list.currentItemChanged.connect(
            lambda *_: self._show_control()
        )
        self.iconic_list.customContextMenuRequested.connect(
            self._iconic_menu
        )

        self.control_table = QTableWidget(0, 2)
        self.control_table.horizontalHeader().setVisible(False)
        self.control_table.verticalHeader().setVisible(False)
        self.control_table.setShowGrid(False)
        self.control_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.control_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.control_table.setAlternatingRowColors(True)
        self.control_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.control_table.customContextMenuRequested.connect(
            self._control_menu
        )
        self.control_table.cellDoubleClicked.connect(
            self._on_control_double_clicked
        )
        header = self.control_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)

        iconic_box = self._section("Variáveis icónicas", self.iconic_list)
        control_box = self._section(
            "Variáveis de controlo", self.control_table
        )
        self.message_line = LineField()
        self.message_line.open_requested.connect(self.message_requested.emit)
        self.message_row = captioned("Mensagem:", self.message_line)
        layout = QVBoxLayout(self)
        # Espaço por baixo da barra de título «Variáveis» e entre as caixas.
        layout.setContentsMargins(4, 6, 4, 2)
        layout.setSpacing(6)
        layout.addWidget(iconic_box, 0)
        layout.addWidget(control_box, 1)
        layout.addWidget(self.message_row, 0)

    @staticmethod
    def _section(title: str, content: QWidget) -> QWidget:
        """Caixa com título à volta do conteúdo."""
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(content)
        return box

    # ---------- variáveis icónicas ----------
    def set_iconic(self, variables: list[IconicVariable]):
        """Atualiza a lista de variáveis icónicas (miniaturas), mantendo a selecionada."""
        keys = [variable.key for variable in variables]
        self._iconic_objects = {v.key: v.objects for v in variables}
        self._iconic_kinds = {v.key: v.kind for v in variables}
        selected = self.selected_iconic_key()
        # Nota: não se desativa o repaint da lista; em modo de ícones isso
        # pode deixar os mosaicos sem layout quando a lista já está visível.
        rebuilt = keys != self._iconic_keys
        if rebuilt:
            scroll = self.iconic_list.horizontalScrollBar().value()
            self.iconic_list.clear()
            for variable in variables:
                item = QListWidgetItem()
                item.setData(Qt.UserRole, variable.key)
                item.setSizeHint(TILE_SIZE)
                item.setText(variable.name)
                item.setIcon(_undefined_icon())
                self.iconic_list.addItem(item)
            self._iconic_keys = keys
            self._iconic_images = {}
        for row, variable in enumerate(variables):
            item = self.iconic_list.item(row)
            if item.text() != variable.name:
                item.setText(variable.name)
            item.setSizeHint(TILE_SIZE)
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            item.setToolTip(_tooltip(variable))
            # A referência guardada evita regenerar a miniatura quando a
            # imagem é o mesmo objeto (e impede reutilização de id()).
            if (
                variable.key not in self._iconic_images
                or self._iconic_images[variable.key] is not variable.image
            ):
                try:
                    item.setIcon(_thumbnail(variable.image))
                except (cv2.error, ValueError):
                    item.setIcon(_undefined_icon())
                self._iconic_images[variable.key] = variable.image
            if variable.key == selected:
                self.iconic_list.setCurrentItem(item)
        if rebuilt:
            # Em modo de ícones, a lista só reposiciona os mosaicos novos
            # quando se força o layout (senão ficam invisíveis).
            self.iconic_list.doItemsLayout()
            self.iconic_list.horizontalScrollBar().setValue(scroll)
        self._fit_iconic_height()
        self.iconic_list.viewport().update()
        self._show_control()

    def _fit_iconic_height(self):
        """Altura = a de um mosaico (+ barra horizontal só se for precisa)."""
        frame = 2 * self.iconic_list.frameWidth()
        height = TILE_SIZE.height() + frame
        overflow = (
            self.iconic_list.count() * TILE_SIZE.width() + frame
            > self.iconic_list.width()
        )
        if overflow:
            height += self.iconic_list.horizontalScrollBar().sizeHint().height()
        if self.iconic_list.height() != height:
            self.iconic_list.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_iconic_height()

    def selected_iconic_key(self) -> str | None:
        """Chave da variável icónica selecionada (ou None)."""
        item = self.iconic_list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    def _on_iconic_activated(self, item: QListWidgetItem):
        """Duplo clique numa variável icónica: pede para a abrir numa janela."""
        self.iconic_activated.emit(item.data(Qt.UserRole))

    def _iconic_menu(self, position):
        """Menu de uma variável icónica (abrir, objetos a mostrar, ...)."""
        item = self.iconic_list.itemAt(position)
        if item is None:
            return
        menu = QMenu(self)
        open_action = menu.addAction("Abrir numa janela")
        object_actions = {}
        count = self._iconic_objects.get(item.data(Qt.UserRole), 0)
        if count:
            content = menu.addMenu("Mostrar conteúdo")
            word = "Contorno" if self._iconic_kinds.get(
                item.data(Qt.UserRole)) == "xld" else "Objeto"
            for number in range(1, count + 1):
                action = content.addAction(f"{word} {number}")
                action.setCheckable(True)
                action.setChecked(bool(self.object_visible(
                    item.data(Qt.UserRole), number)))
                object_actions[action] = number
        copy_action = menu.addAction("Copiar nome")
        chosen = menu.exec(self.iconic_list.viewport().mapToGlobal(position))
        if chosen in object_actions:
            self.iconic_object_requested.emit(
                item.data(Qt.UserRole), object_actions[chosen]
            )
        elif chosen is open_action:
            self.iconic_activated.emit(item.data(Qt.UserRole))
        elif chosen is copy_action:
            QGuiApplication.clipboard().setText(item.text())

    # ---------- variáveis de controlo ----------
    def set_control(self, data: dict[str, list[ControlVariable]]):
        """data: chave da variável icónica -> as suas variáveis de controlo."""
        self._control_data = data
        self._show_control()

    def set_messages(self, message: str | None, by_key: dict[str, str]):
        """Linha «Mensagem»: `message` (o que o código escreveu) ou, sem ela,
        a mensagem da variável icónica selecionada (`by_key`)."""
        self._message = message
        self._messages_by_key = dict(by_key)
        self._show_message()

    def _show_message(self):
        """Mostra a «Mensagem» da variável icónica selecionada."""
        text = self._message
        if text is None:
            text = self._messages_by_key.get(self.selected_iconic_key(), "")
        self.message_line.set_message(text)

    def _show_control(self):
        """Mostra só as variáveis de controlo da icónica selecionada."""
        self._show_message()
        variables = self._control_data.get(self.selected_iconic_key(), [])
        table = self.control_table
        table.setUpdatesEnabled(False)
        try:
            if table.rowCount() != len(variables):
                table.setRowCount(len(variables))
            for row, variable in enumerate(variables):
                for column, text in enumerate((variable.name, variable.value)):
                    item = table.item(row, column)
                    if item is None:
                        item = QTableWidgetItem()
                        table.setItem(row, column, item)
                    if item.text() != text:
                        item.setText(text)
                    item.setToolTip(
                        f"{variable.name} ({variable.type})\n{variable.value}"
                    )
        finally:
            table.setUpdatesEnabled(True)

    def _on_control_double_clicked(self, row: int, _column: int):
        """Duplo clique numa variável de controlo (sem ação)."""
        pass

    def _control_menu(self, position):
        """Menu de uma variável de controlo: copiar o nome ou o valor."""
        row = self.control_table.rowAt(position.y())
        if row < 0:
            return
        menu = QMenu(self)
        copy_name = menu.addAction("Copiar nome")
        copy_value = menu.addAction("Copiar valor")
        chosen = menu.exec(
            self.control_table.viewport().mapToGlobal(position)
        )
        if chosen is copy_name:
            QGuiApplication.clipboard().setText(
                self.control_table.item(row, 0).text()
            )
        elif chosen is copy_value:
            QGuiApplication.clipboard().setText(
                self.control_table.item(row, 1).text()
            )


def _communication_tile(rows) -> np.ndarray:
    """Miniatura de uma ligação: tipo e estado (verde = ligada)."""
    values = dict(rows)
    tile = np.full((96, 96, 3), 60, np.uint8)
    colors = {"ligado": (60, 170, 60), "desligado": (40, 140, 220), "fechado": (110, 110, 110)}
    cv2.rectangle(tile, (0, 70), (95, 95), colors.get(values.get("Estado"), (110, 110, 110)), -1)
    label = "TCP" if values.get("Tipo") == "TCP/IP" else "OPC UA"
    scale = 0.9 if label == "TCP" else 0.6
    (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(tile, label, ((96 - width) // 2, 38 + height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    state = str(values.get("Estado", ""))
    (width, _), _ = cv2.getTextSize(state, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(tile, state, ((96 - width) // 2, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


class VariablesMixin:
    """Janela «Variáveis»: recolhe as variáveis icónicas e de controlo do programa.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    # ------------------------------------------------------------------
    # Janela de variáveis
    # ------------------------------------------------------------------
    def _schedule_variables_update(self):
        """Agenda a atualização da janela de variáveis (agrupa pedidos seguidos)."""
        timer = getattr(self, "_variables_timer", None)
        if timer is not None and not timer.isActive():
            timer.start(150)

    @staticmethod
    def _result_fields(result) -> tuple[str, str, str]:
        """(nome, valor, unidade) de um resultado, em texto."""
        if hasattr(result, "__dataclass_fields__"):
            from dataclasses import astuple
            values = astuple(result)
        else:
            values = tuple(result)
        group, name, value = (list(values) + ["", "", ""])[:3]
        return str(group), str(name), str(value)

    @staticmethod
    def _parse_scalar(text: str):
        """Converte o texto de um resultado em int/float quando possível."""
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return text

    def _collect_iconic_variables(self) -> list[IconicVariable]:
        """Só variáveis icónicas já definidas: a imagem, as ROIs desenhadas e
        o resultado de cada operação ativa (manualmente ou pelo código)."""
        variables: list[IconicVariable] = []
        if self.frame is None:
            return self._communication_iconic_variables()

        variables.append(
            IconicVariable("original", "Imagem", "image", self.frame)
        )
        if self.display is not None and self.display is not self.frame:
            variables.append(
                IconicVariable(
                    "processada", "ImagemProcessada", "image", self.display
                )
            )

        for name in self.canvas.roi_names():
            roi, mask = self.canvas.roi_and_mask(name)
            if roi is None:
                continue
            variables.append(
                IconicVariable(
                    f"roi:{name}",
                    f"ROI_{name}",
                    "region",
                    self._roi_only_view(self.frame, roi, mask),
                )
            )

        # Centroide (detect_centroid executado): ponto com Row e Column.
        centroid = self._centroid_point()
        if centroid is not None:
            variables.append(IconicVariable(
                "centroid", "Centroid", "point",
                self._centroid_tile(centroid[0], centroid[1]),
            ))

        # Só aparecem resultados de linhas do programa executadas (Run):
        # as do programa gerado e as escritas à mão, com o nome da variável
        # de saída dessa linha.
        for name, image in self._script_iconic_images().items():
            variables.append(
                IconicVariable(f"scriptimg:{name}", name, "image", image)
            )
        variables.extend(self._blob_iconic_variables())
        variables.extend(self._inspection_iconic_variables())
        variables.extend(self._communication_iconic_variables())
        return variables

    def _communication_handles(self) -> dict[str, object]:
        """Ligações (TCP/OPC UA) guardadas em variáveis pelo código."""
        return {
            name: value
            for name, value in user_variables().items()
            if communication_rows(value) is not None
        }

    def _communication_iconic_variables(self) -> list[IconicVariable]:
        """Uma variável icónica por ligação do código (ex.: Socket)."""
        return [
            IconicVariable(
                f"com:{name}", name, "communication",
                _communication_tile(communication_rows(handle)),
            )
            for name, handle in self._communication_handles().items()
        ]

    def _script_iconic_images(self) -> dict[str, np.ndarray]:
        """Imagens criadas pelas linhas escritas à mão (nome -> imagem)."""
        if not self._program_executed:
            return {}
        return {
            name: image
            for name, image in (getattr(self, "script_images", None) or {}).items()
            if name != "Image" and image is not None
        }

    def _collect_control_variables(self) -> dict[str, list[ControlVariable]]:
        """Variáveis de controlo de cada variável icónica (chave -> lista)."""

        renames = program_renames(self)

        def convert(rows) -> list[ControlVariable]:
            variables = []
            for name, value in rows:
                # Nome escrito no programa (ex.: CentroidRow -> CRow).
                name = renames[name][0] if name in renames else name
                text, kind = format_control_value(value)
                variables.append(ControlVariable(name, text, kind))
            return variables

        def image_rows(image: np.ndarray) -> list[tuple[str, object]]:
            height, width = image.shape[:2]
            channels = image.shape[2] if image.ndim == 3 else 1
            return [("Largura", width), ("Altura", height), ("Canais", channels)]

        data: dict[str, list[ControlVariable]] = {}

        def finish() -> dict[str, list[ControlVariable]]:
            # Ligações do código (TCP/OPC UA): variáveis de controlo próprias.
            for name, handle in self._communication_handles().items():
                data[f"com:{name}"] = convert(communication_rows(handle))
            checks = self._inspection_checks()
            if checks:
                data["insp:peca"] = convert(inspection_rows(checks))
            # «Mensagem» (linha fixa do painel); vazia se o código não escreveu nada.
            user_text = user_message()
            user_rows = [
                (name, value)
                for name, value in user_variables().items()
                if name not in MESSAGE_NAMES
            ]
            centroid = self._centroid_point()
            # Saídas do detect_centroid: só Row e Column são mostradas, e só
            # na variável «Centroid» (a área fica no código).
            centroid_names = set(centroid[2:]) if centroid is not None else set()
            area = self.__dict__.get("script_centroid_names", ())[2:3]
            centroid_names |= set(area) | {"CentroidArea"}
            for key, variables in data.items():
                # Uma variável do código com o mesmo nome de uma já mostrada
                # (ex.: Endereco/Porta da ligação) não aparece duas vezes.
                # Row/Column do centroide só aparecem na variável «Centroid».
                shown = {variable.name for variable in variables}
                if key != "centroid":
                    shown |= centroid_names
                else:
                    shown |= set(area) | {"CentroidArea"}
                variables.extend(
                    variable
                    for variable in convert(user_rows)
                    if variable.name not in shown
                )
            # A «Mensagem» não é uma linha da tabela: tem uma linha fixa no
            # fundo do painel Variáveis.
            self.variables_panel.set_messages(
                None if user_text is None else format_control_value(user_text)[0],
                {key: format_control_value(text)[0]
                 for key, text in self._variable_messages.items()},
            )
            return data

        if self.frame is None:
            return finish()

        # Imagem
        rows = image_rows(self.frame)
        rows += [
            ("Cameras_Ligadas", sorted(self.captures)),
            ("Congelada", self.frozen),
        ]
        if self._imported_image_name:
            rows.append(("Ficheiro", self._imported_image_name))
        rows.append(("mm_por_px", self.mm_per_px))
        # Códigos: só depois de a linha do programa ser executada (leitura de
        # códigos), nunca só por a aba estar ativa. O centroide tem a sua
        # própria variável icónica («Centroid», com Row e Column).
        centroid = self._centroid_point()
        if centroid is not None:
            x, y, row_name, column_name = centroid
            data["centroid"] = convert([
                (row_name, round(y, 2)), (column_name, round(x, 2)),
            ])
        if self.code_results and self._program_executed:
            rows.append(("Codigos_Lidos", len(self.code_results)))
            for index, code in enumerate(self.code_results, 1):
                rows.append((f"Codigo_{index}", code.text))
        last_input = getattr(self, "_iot_last_input", None)
        if last_input is not None:
            rows.append(("IoT_Entrada", last_input))
        data["original"] = convert(rows)

        # Imagem processada (inclui os resultados da análise de blobs)
        if self.display is not None and self.display is not self.frame:
            rows = image_rows(self.display)
            for result in self.results:
                group, name, value = self._result_fields(result)
                label = f"{group}_{name}" if group else name
                rows.append((label, self._parse_scalar(value)))
            data["processada"] = convert(rows)

        # ROIs
        summaries = {s["name"]: s for s in self.canvas.roi_summaries()}
        for name in self.canvas.roi_names():
            summary = summaries.get(name)
            roi, mask = self.canvas.roi_and_mask(name)
            if summary is None or roi is None:
                continue
            x, y, width, height = roi
            area = (
                int(np.count_nonzero(mask))
                if mask is not None
                else width * height
            )
            rows = [
                ("Forma", summary["shape"]),
                ("Retangulo", [x, y, width, height]),
                ("X", x),
                ("Y", y),
                ("Largura", width),
                ("Altura", height),
                ("Area_px", area),
                ("Ativa", summary["active"]),
                ("Phi", self.canvas.roi_phi(name) or 0.0),
            ]
            if summary["points"]:
                rows.append(("Pontos", summary["points"]))
            data[f"roi:{name}"] = convert(rows)

        for name, image in self._script_iconic_images().items():
            data[f"scriptimg:{name}"] = convert(image_rows(image))

        # Variáveis de controlo das variáveis icónicas dos blobs
        for variable in self._blob_iconic_variables():
            data[variable.key] = convert(
                self._blob_control_rows(variable.key, variable.name)
            )

        return finish()

    def _messages_text(self) -> str:
        """Todos os prints do programa, por ordem de execução."""
        lines = user_output()
        if not lines:
            message = user_message()
            lines = [message] if message else []
        return "\n".join(lines)

    def _open_messages_window(self):
        """Janela com todos os prints da janela «Programação»."""
        window = self._messages_window
        if window is None:
            window = QPlainTextEdit()
            window.setReadOnly(True)
            window.setWindowTitle("Mensagens")
            window.setWindowFlag(Qt.Window, True)
            window.resize(420, 300)
            window.setPlaceholderText("O programa ainda não escreveu mensagens.")
            self._messages_window = window
        window.setPlainText(self._messages_text())
        window.show()
        window.raise_()
        window.activateWindow()

    def _refresh_messages_window(self):
        """Atualiza a janela das mensagens, se estiver aberta."""
        window = self._messages_window
        if window is not None and window.isVisible():
            text = self._messages_text()
            if window.toPlainText() != text:
                window.setPlainText(text)

    def _open_variable_window(self, key: str):
        """Duplo clique numa variável icónica abre-a numa janela própria."""
        if key.startswith("com:"):
            self._open_messages_window()    # os prints do programa
            return
        if key.startswith("insp:"):
            return      # os resultados estão nas variáveis de controlo
        if key == "centroid":
            centroid = self._centroid_point()
            if centroid is not None and self.frame is not None:
                self.image_windows.open("centroid", "Centroid", render_overlays(
                    self.frame, self.centroid_panel.overlays(centroid[:2])
                ))
            return
        if key == "processada":
            if self.display is not None:
                self.image_windows.open(
                    "processada", "Imagem processada", self.display
                )
        if key.startswith(("blobs:", "script:")):
            self._open_blob_window(key)
            return
        if key.startswith("scriptimg:"):
            name = key.removeprefix("scriptimg:")
            image = self._script_iconic_images().get(name)
            if image is not None:
                self.image_windows.open(key, name, image)
            return
        self._open_program_window(key)

    def _update_variables(self):
        """Atualiza as variáveis icónicas e de controlo e o que depende delas."""
        if self.canvas.is_drawing():
            self._variables_timer.start(150)    # depois de largar o rato
            return
        for collect, apply in (
            (self._collect_iconic_variables, self.variables_panel.set_iconic),
            (self._collect_control_variables, self.variables_panel.set_control),
        ):
            try:
                apply(collect())
            except Exception:  # um erro aqui não pode esvaziar o painel
                import traceback
                traceback.print_exc()
        self._update_tolerance_results()
        self._update_geometry_contours()
        self.image_windows.update("processada", self.display)
        self._refresh_blob_window()
        self._refresh_messages_window()
        self._update_program()
