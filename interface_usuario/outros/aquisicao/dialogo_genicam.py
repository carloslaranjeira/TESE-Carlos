"""Janela «Câmaras industriais (GenICam)» do menu Editar ▸ Câmara.

- Produtores GenTL (.cti) a carregar.
- «Procurar câmaras»: lista as câmaras encontradas (fabricante, modelo, nº
  de série, interface).
- Que câmara fica em cada lugar. A câmara 1 está sempre reservada à webcam
  / câmaras USB; as câmaras industriais só podem ficar na 2, 3 ou 4.
- Parâmetros de cada câmara GenICam (exposição, ganho, ritmo, formato, ROI,
  trigger). Com a câmara ligada são escritos logo (e o live mostra o
  efeito); desligada, ficam guardados e são escritos quando ela abrir.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ferramentas.outros.aquisicao.camaras_genicam import (
    GENICAM_SLOTS,
    HARVESTERS_AVAILABLE,
    GenICamConfig,
    GenICamDevice,
    GenICamError,
    SlotDevice,
    default_cti_files,
    simulator_cti,
    genicam_system,
)

USB_CHOICE = "Webcam / USB (OpenCV)"

# Parâmetros mostrados: (nome, título, tipo). tipo: float, int, bool, enum.
PARAMETER_FIELDS = (
    ("ExposureAuto", "Exposição automática", "enum"),
    ("ExposureTime", "Tempo de exposição (µs)", "float"),
    ("GainAuto", "Ganho automático", "enum"),
    ("Gain", "Ganho", "float"),
    ("AcquisitionFrameRateEnable", "Limitar o ritmo", "bool"),
    ("AcquisitionFrameRate", "Ritmo (imagens/s)", "float"),
    ("PixelFormat", "Formato de píxel", "enum"),
    ("Width", "Largura (px)", "int"),
    ("Height", "Altura (px)", "int"),
    ("OffsetX", "Offset X (px)", "int"),
    ("OffsetY", "Offset Y (px)", "int"),
    ("TriggerMode", "Trigger da câmara", "enum"),
    ("TriggerSource", "Fonte do trigger", "enum"),
    ("TriggerActivation", "Flanco do trigger", "enum"),
)
_DEFAULT_CHOICES = {
    "ExposureAuto": ("Off", "Once", "Continuous"),
    "GainAuto": ("Off", "Once", "Continuous"),
    "PixelFormat": ("Mono8", "BayerRG8", "BayerGR8", "BayerGB8", "BayerBG8",
                    "RGB8", "BGR8", "Mono12", "Mono16"),
    "TriggerMode": ("Off", "On"),
    "TriggerSource": ("Software", "Line0", "Line1", "Line2"),
    "TriggerActivation": ("RisingEdge", "FallingEdge"),
}


class ParameterEditor(QWidget):
    """Formulário dos parâmetros de uma câmara GenICam."""

    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.uses: dict[str, QCheckBox] = {}
        self.editors: dict[str, QWidget] = {}
        self.kinds: dict[str, str] = {}
        for name, title, kind in PARAMETER_FIELDS:
            use = QCheckBox()
            use.setToolTip(
                "Assinalado: o valor é escrito na câmara (ao aplicar e "
                "sempre que ela abrir). Sem marca: fica o da câmara."
            )
            if kind == "float":
                editor = QDoubleSpinBox()
                editor.setRange(0.0, 1e9)
                editor.setDecimals(3)
            elif kind == "int":
                editor = QSpinBox()
                editor.setRange(0, 100000)
            elif kind == "bool":
                editor = QCheckBox("ativo")
            else:
                editor = QComboBox()
                editor.setEditable(True)
                editor.addItems(_DEFAULT_CHOICES.get(name, ()))
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(use)
            layout.addWidget(editor, 1)
            editor.setEnabled(False)
            use.toggled.connect(editor.setEnabled)
            form.addRow(title, row)
            self.uses[name] = use
            self.editors[name] = editor
            self.kinds[name] = kind
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #5b6573;")
        form.addRow(self.status)

    def set_values(self, saved: dict, backend=None):
        """Mostra os valores guardados; com a câmara aberta, os limites, as
        opções e (nos não guardados) o valor atual da câmara."""
        missing = []
        for name, editor in self.editors.items():
            kind = self.kinds[name]
            info = backend.parameter_info(name) if backend is not None else None
            if backend is not None and info is None:
                missing.append(name)
            self.uses[name].setEnabled(backend is None or info is not None)
            if info is not None:
                if kind == "float" and info.minimum is not None:
                    editor.setRange(info.minimum, info.maximum or 1e9)
                if kind == "int" and info.minimum is not None:
                    editor.setRange(int(info.minimum), int(info.maximum or 100000))
                    if info.increment and kind == "int":
                        editor.setSingleStep(int(info.increment))
                if kind == "enum" and info.choices:
                    current = editor.currentText()
                    editor.clear()
                    editor.addItems(info.choices)
                    editor.setCurrentText(current)
                if info.unit and kind == "float":
                    editor.setSuffix(f" {info.unit}")
                editor.setToolTip("" if info.writable else "Só de leitura neste momento.")
            value = saved.get(name, info.value if info is not None else None)
            self.uses[name].setChecked(name in saved)
            editor.setEnabled(name in saved)
            if value is None:
                continue
            try:
                if kind == "float":
                    editor.setValue(float(value))
                elif kind == "int":
                    editor.setValue(int(value))
                elif kind == "bool":
                    editor.setChecked(bool(value))
                else:
                    editor.setCurrentText(str(value))
            except (TypeError, ValueError):
                pass
        if backend is None:
            self.status.setText(
                "Câmara desligada: os valores assinalados são escritos quando "
                "ela ligar."
            )
        elif missing:
            self.status.setText("A câmara não tem: " + ", ".join(missing) + ".")
        else:
            self.status.setText("Câmara ligada: «Aplicar» escreve já os valores.")

    def values(self) -> dict:
        """Parâmetros assinalados."""
        out = {}
        for name, editor in self.editors.items():
            if not self.uses[name].isChecked():
                continue
            kind = self.kinds[name]
            if kind == "float":
                out[name] = float(editor.value())
            elif kind == "int":
                out[name] = int(editor.value())
            elif kind == "bool":
                out[name] = editor.isChecked()
            else:
                text = editor.currentText().strip()
                if text:
                    out[name] = text
        return out


class GenICamDialog(QDialog):
    """Escolhe os produtores GenTL, as câmaras de cada lugar e os parâmetros.

    `backends`: lugar -> HarvesterBackend das câmaras GenICam ligadas.
    `connected`: as câmaras estão ligadas (não se mudam os lugares)."""

    def __init__(self, config: GenICamConfig, backends: dict | None = None,
                 connected: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Câmaras industriais (GenICam)")
        self.resize(720, 600)
        self.system = genicam_system()
        self.config = GenICamConfig.from_dict(config.to_dict())
        self.backends = dict(backends or {})
        self.connected = connected
        self.messages: list[str] = []
        # Produtores carregados ao abrir: «Cancelar» volta a eles (o
        # «Procurar câmaras» carrega os da lista logo no sistema).
        self._original_files = list(config.files)

        layout = QVBoxLayout(self)
        if not HARVESTERS_AVAILABLE:
            warning = QLabel(
                "A biblioteca <b>harvesters</b> não está instalada. Instala-a "
                "com <code>pip install harvesters</code> e reinicia a aplicação."
            )
            warning.setWordWrap(True)
            layout.addWidget(warning)

        # ----- produtores GenTL -----
        files_box = QGroupBox("Produtores GenTL (.cti)")
        files_layout = QVBoxLayout(files_box)
        hint = QLabel(
            "O ficheiro .cti vem com o software do fabricante da câmara "
            "(ex.: Basler pylon, Vimba X, mvGenTL)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #5b6573;")
        self.files = QListWidget()
        self.files.setMaximumHeight(60)
        self.files.addItems(self.config.files)
        buttons = QHBoxLayout()
        self.btn_add = QPushButton("Acrescentar…")
        self.btn_system = QPushButton("Do sistema")
        self.btn_system.setToolTip("Os .cti indicados em GENICAM_GENTL64_PATH.")
        self.btn_simulator = QPushButton("Simulador")
        self.btn_simulator.setToolTip(
            "Produtor de teste (viky.cti, do pacote genicam): três câmaras "
            "virtuais para experimentar sem câmara industrial. Não tem "
            "exposição, ganho nem trigger."
        )
        self.btn_remove = QPushButton("Remover")
        for button in (self.btn_add, self.btn_system, self.btn_simulator,
                       self.btn_remove):
            buttons.addWidget(button)
        buttons.addStretch()
        files_layout.addWidget(hint)
        files_layout.addWidget(self.files)
        files_layout.addLayout(buttons)
        layout.addWidget(files_box)

        # ----- câmaras encontradas -----
        devices_box = QGroupBox("Câmaras encontradas")
        devices_layout = QVBoxLayout(devices_box)
        self.btn_search = QPushButton("Procurar câmaras")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Fabricante", "Modelo", "Nº de série", "Interface"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setMaximumHeight(130)
        devices_layout.addWidget(self.btn_search, 0, Qt.AlignLeft)
        devices_layout.addWidget(self.table)
        layout.addWidget(devices_box)

        # ----- lugares -----
        slots_box = QGroupBox("Câmara de cada lugar")
        slots_form = QFormLayout(slots_box)
        webcam = QComboBox()
        webcam.addItem("Webcam / USB (OpenCV, índice 0) — reservada")
        webcam.setEnabled(False)
        webcam.setToolTip(
            "A câmara 1 está sempre reservada à webcam / câmaras USB."
        )
        slots_form.addRow("Câmara 1:", webcam)
        self.slot_combos: dict[int, QComboBox] = {}
        for slot in GENICAM_SLOTS:
            combo = QComboBox()
            combo.setEnabled(not connected)
            self.slot_combos[slot] = combo
            slots_form.addRow(f"Câmara {slot}:", combo)
        if connected:
            note = QLabel("Desliga as câmaras para mudar os lugares.")
            note.setStyleSheet("color: #5b6573;")
            slots_form.addRow(note)
        layout.addWidget(slots_box)

        # ----- parâmetros -----
        # Cada separador desliza (barra lateral), como nos outros painéis:
        # a zona dos parâmetros fica pequena e cresce com a janela.
        self.tabs = QTabWidget()
        self.editors: dict[int, ParameterEditor] = {}
        self._pages: dict[int, QScrollArea] = {}
        for slot in GENICAM_SLOTS:
            editor = ParameterEditor()
            page = QScrollArea()
            page.setWidget(editor)
            page.setWidgetResizable(True)
            page.setFrameShape(QFrame.NoFrame)
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.editors[slot] = editor
            self._pages[slot] = page
            self.tabs.addTab(page, f"Câmara {slot}")
        self.tabs.setMinimumHeight(150)
        params_box = QGroupBox("Parâmetros")
        params_layout = QVBoxLayout(params_box)
        params_layout.setContentsMargins(6, 4, 6, 4)
        params_layout.addWidget(self.tabs, 1)
        self.btn_apply = QPushButton("Aplicar à câmara ligada")
        params_layout.addWidget(self.btn_apply, 0, Qt.AlignRight)
        layout.addWidget(params_box, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

        self.btn_add.clicked.connect(self._add_file)
        self.btn_system.clicked.connect(self._system_files)
        self.btn_simulator.clicked.connect(self._simulator_file)
        self.btn_remove.clicked.connect(self._remove_file)
        self.btn_search.clicked.connect(self._search)
        self.btn_apply.clicked.connect(self._apply_current)
        for slot, combo in self.slot_combos.items():
            combo.currentIndexChanged.connect(lambda _i, s=slot: self._sync_tabs(s))
        for widget in (self.btn_add, self.btn_system, self.btn_remove, self.btn_search):
            widget.setEnabled(HARVESTERS_AVAILABLE)
        self.btn_simulator.setEnabled(HARVESTERS_AVAILABLE and simulator_cti() is not None)

        self._fill_devices(self.system.devices)
        for slot in GENICAM_SLOTS:
            device = self.config.device_for(slot)
            self.editors[slot].set_values(
                device.parameters if device else {}, self.backends.get(slot)
            )
        self._sync_tabs()

    # ---------- produtores ----------
    def _file_list(self) -> list[str]:
        return [self.files.item(i).text() for i in range(self.files.count())]

    def _add_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Produtor GenTL", "", "Produtor GenTL (*.cti);;Todos (*)"
        )
        current = self._file_list()
        for path in paths:
            if path not in current:
                self.files.addItem(path)

    def _system_files(self):
        found = default_cti_files()
        current = self._file_list()
        for path in found:
            if path not in current:
                self.files.addItem(path)
        self.status.setText(
            f"{len(found)} produtor(es) GenTL no sistema."
            if found else "GENICAM_GENTL64_PATH não indica nenhum .cti."
        )

    def _simulator_file(self):
        path = simulator_cti()
        if path is None:
            self.status.setText("O simulador viky.cti não foi encontrado.")
            return
        if path not in self._file_list():
            self.files.addItem(path)
        self.status.setText(
            "Simulador acrescentado: carrega em «Procurar câmaras» (três "
            "câmaras virtuais, sem exposição, ganho nem trigger)."
        )

    def _remove_file(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    # ---------- câmaras ----------
    def _search(self):
        if self.connected:
            self.status.setText("Desliga as câmaras antes de procurar outras.")
            return
        warnings = self.system.set_files(self._file_list())
        try:
            devices = self.system.update()
        except GenICamError as exc:
            self.status.setText(" ".join([*warnings, str(exc)]))
            return
        self._fill_devices(devices)
        text = f"{len(devices)} câmara(s) GenICam encontrada(s)."
        if warnings:
            text += " " + " ".join(warnings)
        self.status.setText(text)

    def _fill_devices(self, devices: list[GenICamDevice]):
        self.table.setRowCount(len(devices))
        for row, device in enumerate(devices):
            for column, text in enumerate(
                (device.vendor, device.model, device.serial, device.interface)
            ):
                self.table.setItem(row, column, QTableWidgetItem(text))
        for slot, combo in self.slot_combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(f"{USB_CHOICE}, índice {slot - 1}", None)
            current = self.config.device_for(slot)
            serials = set()
            for device in devices:
                combo.addItem(device.label, device.serial)
                serials.add(device.serial)
            if current is not None and current.serial not in serials:
                combo.addItem(f"{current.label or current.serial} (não encontrada)",
                              current.serial)
            if current is not None:
                combo.setCurrentIndex(combo.findData(current.serial))
            combo.blockSignals(False)
        self._sync_tabs()

    def _device_label(self, serial: str) -> str:
        device = self.system.find(serial)
        if device is not None:
            return device.label
        old = next((d for d in self.config.slots.values() if d.serial == serial), None)
        return old.label if old else serial

    def _sync_tabs(self, _slot: int | None = None):
        for slot, combo in self.slot_combos.items():
            enabled = combo.currentData() is not None
            self.tabs.setTabEnabled(self.tabs.indexOf(self._pages[slot]), enabled)
        self.btn_apply.setEnabled(bool(self.backends))

    def _apply_current(self):
        slot = GENICAM_SLOTS[self.tabs.currentIndex()]
        backend = self.backends.get(slot)
        if backend is None:
            self.status.setText(f"A câmara {slot} não está ligada como GenICam.")
            return
        errors = []
        for name, value in self.editors[slot].values().items():
            try:
                backend.set_parameter(name, value)
            except GenICamError as exc:
                errors.append(str(exc))
        self.editors[slot].set_values(self.editors[slot].values(), backend)
        self.status.setText(
            " ".join(errors) if errors else f"Parâmetros escritos na câmara {slot}."
        )

    # ---------- resultado ----------
    def _restore_system(self):
        """Volta a carregar os produtores de antes (e as suas câmaras)."""
        if self.connected or not HARVESTERS_AVAILABLE:
            return
        if self.system.files == self._original_files:
            return
        try:
            self.system.set_files(self._original_files)
            if self._original_files:
                self.system.update()
        except GenICamError:
            pass

    def reject(self):
        """Cancelar: nada muda (nem os produtores carregados)."""
        self._restore_system()
        super().reject()

    def _accept(self):
        files = self._file_list()
        chosen = {slot: combo.currentData() for slot, combo in self.slot_combos.items()
                  if combo.currentData() is not None}
        if chosen and not files:
            self.status.setText(
                "Falta o produtor GenTL (.cti) destas câmaras: acrescenta-o "
                "(ou «Simulador») e carrega em «Procurar câmaras»."
            )
            return
        if chosen and not self.connected and HARVESTERS_AVAILABLE:
            # As câmaras escolhidas têm de existir nos produtores da lista
            # (a lista pode ter mudado depois do último «Procurar»).
            if files != self.system.files:
                self.system.set_files(files)
                try:
                    self.system.update()
                except GenICamError:
                    pass
            missing = [f"câmara {slot} ({serial})" for slot, serial in chosen.items()
                       if self.system.find(serial) is None]
            if missing:
                self._fill_devices(self.system.devices)
                self.status.setText(
                    "Não encontradas com os produtores da lista: "
                    + ", ".join(missing) + ". Carrega em «Procurar câmaras»."
                )
                return
        config = GenICamConfig(files=files)
        try:
            for slot, combo in self.slot_combos.items():
                serial = combo.currentData()
                if serial is None:
                    continue
                config.assign(slot, SlotDevice(
                    serial, self._device_label(serial), self.editors[slot].values()
                ))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.config = config
        self._original_files = list(files)     # não é para repor
        self.accept()


def short_summary(config: GenICamConfig) -> str:
    """Texto do menu Câmara: que lugar tem que câmara."""
    lines = ["Câmara 1: webcam / USB."]
    for slot in GENICAM_SLOTS:
        device = config.device_for(slot)
        if device is not None:
            lines.append(f"Câmara {slot}: GenICam {device.label or device.serial}.")
    return " ".join(lines)


def cti_names(files: list[str]) -> str:
    """Nomes curtos dos .cti (para mensagens)."""
    return ", ".join(Path(f).name for f in files)
