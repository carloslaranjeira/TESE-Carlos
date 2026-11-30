"""Editor de programas IoT por blocos sequenciais."""
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)
import re
from PySide6.QtWidgets import QPlainTextEdit
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


BLOCK_TYPES = [
    ("input_condition", "Condição sobre a entrada digital"),
    ("capture", "Capturar imagem da câmara (congelar imagem)"),
    ("remove_pixels", "Ativar remoção de píxeis"),
    ("measure", "Ativar medições"),
    ("condition", "Condição sobre uma medição"),
    ("clear", "Limpar resultados e medições"),
]

MEASUREMENT_METRICS = {
    "area": "Área",
    "perimeter": "Perímetro",
    "diameter": "Diâmetro",
    "radius": "Raio",
    "edge_length": "Comprimento de uma aresta",
}


class AutomationBlock(QFrame):
    """Um bloco do programa IoT (condição ou ação) com os seus parâmetros."""
    changed = Signal()      # um parâmetro do bloco foi alterado

    def __init__(self, kind: str, index: int):
        super().__init__()
        self.kind = kind
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "AutomationBlock { background: #263746; border: 1px solid #52738a; "
            "border-radius: 6px; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)

        top = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-weight: bold; color: #9ee7c3;")
        top.addWidget(self.lbl_title, 1)
        self.btn_up = QPushButton("↑")
        self.btn_down = QPushButton("↓")
        self.btn_remove = QPushButton("×")
        for button in (self.btn_up, self.btn_down, self.btn_remove):
            button.setFixedWidth(30)
            top.addWidget(button)
        root.addLayout(top)

        self.controls = QWidget()
        self.controls_layout = QHBoxLayout(self.controls)
        self.controls_layout.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.controls)

        if kind == "input_condition":
            self.lbl_title.setText("SE: entrada digital")
            self.input_operator = QComboBox()
            self.input_operator.addItems(["=", "≠"])
            self.input_value = QComboBox()
            self.input_value.addItems(["0", "1"])
            self.controls_layout.addWidget(QLabel("entrada"))
            self.controls_layout.addWidget(self.input_operator)
            self.controls_layout.addWidget(self.input_value)
            self.input_operator.currentIndexChanged.connect(self._emit_changed)
            self.input_value.currentIndexChanged.connect(self._emit_changed)
        elif kind == "condition":
            self.lbl_title.setText("SE: medição")
            self.metric = QComboBox()
            for metric, label in MEASUREMENT_METRICS.items():
                self.metric.addItem(label, metric)
            self.metric.currentIndexChanged.connect(
                self._update_threshold_suffix
            )
            self.operator = QComboBox()
            self.operator.addItems([">", ">=", "=", "<=", "<"])
            self.threshold = QDoubleSpinBox()
            self.threshold.setRange(0, 1_000_000_000)
            self.threshold.setDecimals(3)
            self.threshold.setSingleStep(0.1)
            self.threshold.setValue(20)
            self.controls_layout.addWidget(self.metric, 1)
            self.controls_layout.addWidget(self.operator)
            self.controls_layout.addWidget(self.threshold)
            self._measurement_scale: float | None = None
            self._update_threshold_suffix()
            self.metric.currentIndexChanged.connect(self._emit_changed)
            self.operator.currentIndexChanged.connect(self._emit_changed)
            self.threshold.valueChanged.connect(self._emit_changed)
        else:
            title = dict(BLOCK_TYPES)[kind]
            self.lbl_title.setText(f"FAZER: {title}")
            descriptions = {
                "capture": "Congela a câmara e guarda uma cópia da imagem atual.",
                "remove_pixels": "Ativa a subaba Remoção de píxeis e aplica os seus parâmetros à imagem capturada.",
                "measure": "Aplica à imagem capturada todos os parâmetros e opções da aba Medições.",
                "clear": "Liberta a imagem congelada e limpa resultados, medições e sobreposições; o programa continua.",
            }
            label = QLabel(descriptions[kind])
            label.setWordWrap(True)
            self.controls_layout.addWidget(label)

        self.set_order(index)

    def _emit_changed(self, *_):
        """Emite `changed`."""
        self.changed.emit()

    def set_order(self, index: int):
        """Mostra o número de ordem do bloco no título."""
        self.lbl_title.setText(
            self.lbl_title.text().split(". ", 1)[-1]
            if self.kind == "input_condition"
            else self.lbl_title.text()
        )
        if self.kind != "input_condition":
            self.lbl_title.setText(
                f"{index}. {self.lbl_title.text().split('. ', 1)[-1]}"
            )
        else:
            self.lbl_title.setText(f"{index}. {self.lbl_title.text()}")

    def value(self) -> dict:
        """Parâmetros do bloco como dicionário."""
        if self.kind == "input_condition":
            return {
                "kind": self.kind,
                "operator": self.input_operator.currentText(),
                "value": int(self.input_value.currentText()),
            }
        if self.kind == "condition":
            return {
                "kind": self.kind,
                "metric": self.metric.currentData(),
                "operator": self.operator.currentText(),
                "threshold": self.threshold.value(),
            }
        return {"kind": self.kind}

    def set_measurement_scale(self, mm_per_px: float | None):
        """Muda a unidade do limite (mm/px) mantendo o tamanho real."""
        if self.kind != "condition":
            return
        old = self._measurement_scale
        if getattr(self, "_scale_known", False) and old != mm_per_px:
            # O limite passa a valer o mesmo tamanho real na nova unidade.
            power = 2 if self.metric.currentData() == "area" else 1
            px = self.threshold.value() if old is None else self.threshold.value() / old ** power
            blocker = QSignalBlocker(self.threshold)
            self.threshold.setValue(px if mm_per_px is None else px * mm_per_px ** power)
            del blocker
        self._scale_known = True
        self._measurement_scale = mm_per_px
        self._update_threshold_suffix()

    def _update_threshold_suffix(self, *_):
        """Unidade mostrada no limite, conforme a medida escolhida."""
        if self.kind != "condition":
            return
        metric = self.metric.currentData()
        calibrated = self._measurement_scale is not None
        if metric == "area":
            suffix = " mm²" if calibrated else " px²"
        else:
            suffix = " mm" if calibrated else " px"
        self.threshold.setSuffix(suffix)


ACTION_BLOCK_TYPES = [
    (kind, label) for kind, label in BLOCK_TYPES if kind != "input_condition"
]


class IoTSection(QFrame):
    """Condição de entrada com a sua própria sequência de blocos."""

    changed = Signal()      # condição, blocos ou parâmetros alterados

    def __init__(self, index: int):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "IoTSection { background: #1c2833; border: 1px solid #3f6f8f; "
            "border-radius: 8px; }"
        )
        self.header = AutomationBlock("input_condition", index)
        self.header.changed.connect(self._emit_changed)
        self.blocks: list[AutomationBlock] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)
        root.addWidget(self.header)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(18, 0, 0, 0)
        self.body.setSpacing(6)
        root.addLayout(self.body)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(18, 0, 0, 0)
        self.cmb_add = QComboBox()
        for kind, label in ACTION_BLOCK_TYPES:
            self.cmb_add.addItem(label, kind)
        self.btn_add = QPushButton("Adicionar bloco")
        self.btn_add.clicked.connect(
            lambda: self.add_block(self.cmb_add.currentData())
        )
        add_row.addWidget(self.cmb_add, 1)
        add_row.addWidget(self.btn_add)
        root.addLayout(add_row)

    def _emit_changed(self, *_):
        """Emite `changed`."""
        self.changed.emit()

    def add_block(
        self, kind: str, measurement_scale: float | None = None
    ) -> AutomationBlock:
        """Junta um bloco do tipo dado à secção."""
        if kind not in {block_type for block_type, _ in ACTION_BLOCK_TYPES}:
            raise ValueError(f"Tipo de bloco IoT desconhecido: {kind}")
        block = AutomationBlock(kind, len(self.blocks) + 1)
        block.set_measurement_scale(
            measurement_scale
            if measurement_scale is not None
            else getattr(self, "measurement_scale", None)
        )
        block.btn_remove.clicked.connect(lambda: self.remove_block(block))
        block.btn_up.clicked.connect(lambda: self.move_block(block, -1))
        block.btn_down.clicked.connect(lambda: self.move_block(block, 1))
        block.changed.connect(self._emit_changed)
        self.blocks.append(block)
        self._render_blocks()
        self.changed.emit()
        return block

    def remove_block(self, block: AutomationBlock):
        """Remove o bloco da secção."""
        self.blocks.remove(block)
        block.deleteLater()
        self._render_blocks()
        self.changed.emit()

    def move_block(self, block: AutomationBlock, direction: int):
        """Move o bloco para cima (-1) ou para baixo (+1)."""
        index = self.blocks.index(block)
        target = index + direction
        if target < 0 or target >= len(self.blocks):
            return
        self.blocks[index], self.blocks[target] = (
            self.blocks[target],
            self.blocks[index],
        )
        self._render_blocks()
        self.changed.emit()

    def _render_blocks(self):
        """Volta a pôr os blocos na secção pela ordem atual."""
        while self.body.count():
            item = self.body.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(self)
        for index, block in enumerate(self.blocks):
            block.set_order(index + 1)
            block.btn_up.setEnabled(index > 0)
            block.btn_down.setEnabled(index < len(self.blocks) - 1)
            self.body.addWidget(block)

    def set_measurement_scale(self, mm_per_px: float | None):
        """Escala mm/píxel para os blocos da secção."""
        self.measurement_scale = mm_per_px
        for block in self.blocks:
            block.set_measurement_scale(mm_per_px)

    def values(self) -> list[dict]:
        """Parâmetros de todos os blocos da secção."""
        return [self.header.value()] + [block.value() for block in self.blocks]


class IoTProgramEditor(QWidget):
    """Editor do programa IoT (secções com blocos de condição e ação)."""
    changed = Signal()      # o programa de blocos foi alterado

    def __init__(self):
        super().__init__()
        self._measurement_scale: float | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.block_container = QWidget()
        self.block_layout = QVBoxLayout(self.block_container)
        self.block_layout.setAlignment(Qt.AlignTop)
        self.block_layout.setContentsMargins(2, 2, 2, 2)
        self.block_layout.setSpacing(10)
        self.scroll.setWidget(self.block_container)
        root.addWidget(self.scroll, 1)
        self.lbl_empty = QLabel(
            "Adiciona uma condição de entrada; os blocos de cada condição "
            "só são executados quando essa condição se verifica."
        )
        self.lbl_empty.setWordWrap(True)
        root.addWidget(self.lbl_empty)

        self.btn_add_section = QPushButton("Adicionar condição de entrada")
        self.btn_add_section.clicked.connect(self.add_section)
        root.addWidget(self.btn_add_section)

        self.sections: list[IoTSection] = []
        self._render_sections()

    def _emit_changed(self, *_):
        """Emite `changed`."""
        self.changed.emit()

    def add_section(self) -> IoTSection:
        """Junta uma nova secção ao programa."""
        section = self._new_section(len(self.sections) + 1)
        self.sections.append(section)
        self._render_sections()
        self.changed.emit()
        return section

    def _new_section(self, index: int) -> IoTSection:
        """Cria uma secção ligada ao editor."""
        section = IoTSection(index)
        section.set_measurement_scale(self._measurement_scale)
        section.changed.connect(self._emit_changed)
        section.header.btn_remove.clicked.connect(
            lambda: self.remove_section(section)
        )
        section.header.btn_up.clicked.connect(
            lambda: self.move_section(section, -1)
        )
        section.header.btn_down.clicked.connect(
            lambda: self.move_section(section, 1)
        )
        return section

    def remove_section(self, section: IoTSection):
        """Remove a secção do programa."""
        self.sections.remove(section)
        section.deleteLater()
        self._render_sections()
        self.changed.emit()

    def move_section(self, section: IoTSection, direction: int):
        """Move a secção para cima (-1) ou para baixo (+1)."""
        index = self.sections.index(section)
        target = index + direction
        if target < 0 or target >= len(self.sections):
            return
        self.sections[index], self.sections[target] = (
            self.sections[target],
            self.sections[index],
        )
        self._render_sections()
        self.changed.emit()

    def _render_sections(self):
        """Volta a pôr as secções pela ordem atual."""
        while self.block_layout.count():
            item = self.block_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(self.block_container)
        for index, section in enumerate(self.sections):
            section.header.set_order(index + 1)
            section.header.btn_up.setEnabled(index > 0)
            section.header.btn_down.setEnabled(index < len(self.sections) - 1)
            self.block_layout.addWidget(section)
        self.block_layout.addStretch()
        self.lbl_empty.setVisible(not self.sections)

    def program(self) -> list[dict]:
        """Programa IoT como lista de secções (dicionários)."""
        return [value for section in self.sections for value in section.values()]

    def set_measurement_scale(self, mm_per_px: float | None):
        """Escala mm/píxel para todos os blocos."""
        self._measurement_scale = mm_per_px
        for section in self.sections:
            section.set_measurement_scale(mm_per_px)

    @staticmethod
    def validate_program(program: object) -> list[dict]:
        """Valida um programa IoT gravado (erro claro se estiver mal formado)."""
        if not isinstance(program, list):
            raise ValueError("O programa IoT tem de ser uma lista de blocos.")

        validated = []
        for index, block in enumerate(program):
            if not isinstance(block, dict) or not isinstance(block.get("kind"), str):
                raise ValueError("O ficheiro contém um bloco IoT inválido.")
            kind = block["kind"]
            if kind == "trigger" and index == 0:
                if (
                    set(block) != {"kind", "value"}
                    or type(block["value"]) is not int
                    or block["value"] not in (0, 1)
                ):
                    raise ValueError("O bloco de entrada antigo é inválido.")
                validated.append({
                    "kind": "input_condition",
                    "operator": "=",
                    "value": block["value"],
                })
            elif kind == "input_condition":
                if (
                    set(block) != {"kind", "operator", "value"}
                    or not isinstance(block["operator"], str)
                    or block["operator"] not in {"=", "≠"}
                    or type(block["value"]) is not int
                    or block["value"] not in (0, 1)
                ):
                    raise ValueError("O ficheiro contém uma condição de entrada inválida.")
                validated.append(dict(block))
            elif kind == "condition":
                if (
                    set(block) != {"kind", "metric", "operator", "threshold"}
                    or not isinstance(block["metric"], str)
                    or block["metric"] not in set(MEASUREMENT_METRICS)
                    or not isinstance(block["operator"], str)
                    or block["operator"] not in {">", ">=", "=", "<=", "<"}
                    or type(block["threshold"]) not in (int, float)
                    or not 0 <= block["threshold"] <= 1_000_000_000
                ):
                    raise ValueError("O ficheiro contém uma condição IoT inválida.")
                validated.append(dict(block))
            elif kind in {"capture", "remove_pixels", "measure", "clear"} and set(block) == {"kind"}:
                validated.append({"kind": kind})
            else:
                raise ValueError("O ficheiro contém um tipo de bloco IoT inválido.")

        if validated and validated[0]["kind"] != "input_condition":
            raise ValueError(
                "Cada bloco IoT tem de pertencer a uma condição de entrada."
            )
        return validated

    def set_program(self, program: object):
        """Substitui o programa IoT pelo dado (ex.: ao carregar a configuração)."""
        validated = self.validate_program(program)
        new_sections: list[IoTSection] = []
        for values in validated:
            if values["kind"] == "input_condition":
                section = self._new_section(len(new_sections) + 1)
                section.header.input_operator.setCurrentText(values["operator"])
                section.header.input_value.setCurrentText(str(values["value"]))
                new_sections.append(section)
                continue
            block = new_sections[-1].add_block(
                values["kind"], self._measurement_scale
            )
            if values["kind"] == "condition":
                block.metric.setCurrentIndex(
                    block.metric.findData(values["metric"])
                )
                block.operator.setCurrentText(values["operator"])
                block.threshold.setValue(values["threshold"])

        for section in self.sections:
            section.setParent(None)
            section.deleteLater()
        self.sections = new_sections
        self._render_sections()
        self.changed.emit()


class IoTMixin:
    """Aba «Blocos» (programação por blocos IoT) na janela principal.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _remove_iot_items(self, keys: list[str]):
        """Remove da aba Blocos as condições/blocos cujo código foi apagado."""
        sections: set[int] = set()
        blocks: set[tuple[int, int]] = set()
        for key in keys:
            parts = key.split("_")
            try:
                number = int(parts[1])
                position = int(parts[2]) if len(parts) > 2 else None
            except (ValueError, IndexError):
                continue
            if position is None:
                sections.add(number)
            else:
                blocks.add((number, position))
        editor = self.iot_program
        for number, position in sorted(blocks, reverse=True):
            if number in sections or not 1 <= number <= len(editor.sections):
                continue
            section = editor.sections[number - 1]
            if 1 <= position <= len(section.blocks):
                section.remove_block(section.blocks[position - 1])
        for number in sorted(sections, reverse=True):
            if 1 <= number <= len(editor.sections):
                editor.remove_section(editor.sections[number - 1])

    def _open_captured_window(self, key: str = "captura"):
        """Abre a janela da imagem capturada."""
        if self.frame is not None:
            self.image_windows.open(
                key, "Imagem capturada (Blocos)", self.frame
            )

    def _open_cleared_window(self, key: str):
        """Abre a janela da imagem limpa."""
        if self.frame is not None:
            self.image_windows.open(
                key, "Resultados e medições limpos (Blocos)", self.frame
            )

    def _build_iot_panel(self) -> QWidget:
        """Cria a aba «Blocos»: editor IoT, entradas simuladas e registo."""
        page = QWidget()
        layout = page_layout(page)
        add_header(
            layout, "Programação por blocos IoT",
            "Os blocos escrevem código. Os botões simulam o sensor: mudam o "
            "DigitalInput que o programa lê no Run (não o executam).",
        )

        input_row = QHBoxLayout()
        input_row.addWidget(QLabel("Simular entrada do sensor:"))
        self.btn_iot_input_0 = QPushButton("0")
        self.btn_iot_input_1 = QPushButton("1")
        self.btn_iot_input_0.clicked.connect(
            lambda: self._run_iot_program(0)
        )
        self.btn_iot_input_1.clicked.connect(
            lambda: self._run_iot_program(1)
        )
        input_row.addWidget(self.btn_iot_input_0)
        input_row.addWidget(self.btn_iot_input_1)
        layout.addLayout(input_row)

        self.iot_program = IoTProgramEditor()
        self.iot_program.set_measurement_scale(self.mm_per_px)
        layout.addWidget(self.iot_program, 1)

        self.lbl_iot_status = QLabel(
            "Estado: protocolo físico do sensor por configurar."
        )
        self.lbl_iot_status.setWordWrap(True)
        layout.addWidget(self.lbl_iot_status)

        self.txt_iot_log = QPlainTextEdit()
        self.txt_iot_log.setReadOnly(True)
        self.txt_iot_log.setMaximumBlockCount(300)
        self.txt_iot_log.setPlaceholderText(
            "As entradas e os resultados do programa aparecem aqui."
        )
        layout.addWidget(self.txt_iot_log, 1)
        return page

    def _run_iot_program(self, input_value: int):
        """Entrada do sensor simulada: só muda o valor de DigitalInput (o
        sensor fotoelétrico simulado). Não executa nada: o programa corre
        quando o operador faz Run (ou no Run contínuo / modo trigger)."""
        self._iot_last_input = input_value
        self.trigger_sensor.value = float(input_value)
        self.txt_iot_log.appendPlainText(f"Sensor simulado: {input_value}")
        lines = self.program_view.script_lines()
        if not any(re.search(r"DigitalInput", code) for _, code in lines):
            status = (
                f"Sensor simulado = {input_value}, mas o programa não usa "
                "DigitalInput: adiciona uma condição de entrada (nos blocos "
                "ou escrita no código)."
            )
        elif self.acquisition.is_trigger and self.acquisition.trigger.source == "simulado":
            status = (
                f"Sensor simulado = {input_value} (modo trigger: o programa "
                "corre com o Run contínuo ligado)."
            )
        else:
            status = (
                f"Sensor simulado = {input_value}: o próximo Run usa "
                f"DigitalInput = {input_value}."
            )
        self.lbl_iot_status.setText(status)
        self._schedule_variables_update()
