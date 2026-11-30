"""
Menu «Aquisição»: janela do modo de aquisição, persistência e trigger.

- ``AcquisitionDialog``: escolhe o modo (trigger ou tempo real) e os
  parâmetros.
- ``load_settings`` / ``save_settings``: o modo fica guardado nas definições
  do utilizador (depende da máquina e da linha, não da configuração da
  inspeção exportada em JSON).
- ``SimulatedSensor`` e ``TriggerController``: lê o sensor a cada poll_ms e
  emite ``triggered`` no flanco (ver ferramentas.outros.aquisicao.modo_aquisicao.EdgeTrigger).
"""
from __future__ import annotations

import json
import time

from PySide6.QtCore import QObject, QSettings, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QRadioButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from ferramentas.outros.aquisicao.modo_aquisicao import (
    CAMERA_ACTIVATIONS, CAMERA_LINES, COMPARISONS, MAX_FPS, MIN_FPS,
    MODE_REALTIME, MODE_TRIGGER, REALTIME_AUTO, SOURCE_CAMERA,
    REALTIME_FIXED, SOURCES, UNIT_FPS, UNIT_MS, AcquisitionSettings, EdgeTrigger,
    TriggerSettings, fps_to_ms, ms_to_fps,
)
import re

SETTINGS_KEY = "aquisicao/modo"

# Fontes ainda por implementar: aparecem desativadas para se ver o caminho.
FUTURE_SOURCES = [
    ("opc_ua", "PLC por OPC UA (em breve)"),
    ("tcp", "TCP/IP (em breve)"),
]


def _qsettings() -> QSettings:
    """QSettings da aplicação (onde fica o modo de aquisição)."""
    return QSettings(QSettings.IniFormat, QSettings.UserScope, "Tese", "VisaoInspecao")


def load_settings(store: QSettings | None = None) -> AcquisitionSettings:
    """Lê o modo de aquisição guardado (ou o por omissão)."""
    store = store or _qsettings()
    raw = store.value(SETTINGS_KEY)
    try:
        data = json.loads(raw) if isinstance(raw, str) else None
    except json.JSONDecodeError:
        data = None
    return AcquisitionSettings.from_dict(data)


def save_settings(settings: AcquisitionSettings, store: QSettings | None = None):
    """Guarda o modo de aquisição."""
    store = store or _qsettings()
    store.setValue(SETTINGS_KEY, json.dumps(settings.to_dict(), ensure_ascii=False))
    store.sync()


# ---------------------------------------------------------------- janela

class AcquisitionDialog(QDialog):
    """Janela do modo de aquisição: tempo real (automático/ritmo) ou trigger."""
    def __init__(self, settings: AcquisitionSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Modo de aquisição")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)

        self.radio_trigger = QRadioButton("Aquisição em modo trigger")
        self.radio_realtime = QRadioButton("Aquisição em tempo real")
        modes = QButtonGroup(self)
        modes.addButton(self.radio_trigger)
        modes.addButton(self.radio_realtime)

        # --- trigger
        layout.addWidget(self.radio_trigger)
        self.box_trigger = QGroupBox()
        form = QFormLayout(self.box_trigger)
        explain = QLabel(
            "Uma imagem e um ciclo do programa por peça: quando o sensor "
            "fotoelétrico passa a ter o valor de disparo."
        )
        explain.setWordWrap(True)
        form.addRow(explain)
        self.combo_source = QComboBox()
        for key, text in SOURCES.items():
            self.combo_source.addItem(text, key)
        model: QStandardItemModel = self.combo_source.model()
        for key, text in FUTURE_SOURCES:
            self.combo_source.addItem(text, key)
            model.item(self.combo_source.count() - 1).setEnabled(False)
        form.addRow("Sensor fotoelétrico:", self.combo_source)

        # Trigger da câmara GenICam (câmaras 2–4): entrada e flanco.
        self.combo_line = QComboBox()
        for line in CAMERA_LINES:
            self.combo_line.addItem(
                "Software (botões 0/1 do painel IoT)" if line == "Software" else line,
                line,
            )
        self.combo_line.setToolTip(
            "Entrada digital da câmara onde está ligado o sensor. «Software»: "
            "o flanco do sensor simulado envia um TriggerSoftware à câmara."
        )
        self.combo_activation = QComboBox()
        for key, text in CAMERA_ACTIVATIONS.items():
            self.combo_activation.addItem(text, key)
        self.camera_note = QLabel(
            "A câmara mostrada tem de ser uma câmara GenICam (2, 3 ou 4). "
            "Ela só tira a imagem quando recebe o sinal: cada imagem é uma "
            "peça. O atraso: na entrada digital é feito pela câmara "
            "(TriggerDelay); por software, pelo PC antes do pedido."
        )
        self.camera_note.setWordWrap(True)
        self.camera_note.setStyleSheet("color: #666;")
        form.addRow("Entrada da câmara:", self.combo_line)
        form.addRow("Flanco:", self.combo_activation)
        form.addRow(self.camera_note)
        self._camera_rows = (self.combo_line, self.combo_activation, self.camera_note)

        condition = QWidget()
        row = QHBoxLayout(condition)
        row.setContentsMargins(0, 0, 0, 0)
        self.combo_comparison = QComboBox()
        self.combo_comparison.addItems(list(COMPARISONS))
        self.spin_value = QDoubleSpinBox()
        self.spin_value.setRange(-1e6, 1e6)
        self.spin_value.setDecimals(3)
        row.addWidget(QLabel("Sinal"))
        row.addWidget(self.combo_comparison)
        row.addWidget(self.spin_value, 1)
        form.addRow("Valor de disparo:", condition)
        self._condition = condition
        self._form = form

        self.spin_debounce = self._ms_spin(0, 5000)
        self.spin_debounce.setToolTip(
            "O sinal tem de se manter este tempo para contar (ignora ruído)."
        )
        form.addRow("Anti-ressalto:", self.spin_debounce)
        self.spin_delay = self._ms_spin(0, 60000)
        self.spin_delay.setToolTip(
            "Espera entre o disparo e a imagem (a peça chega ao centro)."
        )
        form.addRow("Atraso após o disparo:", self.spin_delay)
        self.spin_poll = self._ms_spin(1, 1000)
        form.addRow("Ler o sensor a cada:", self.spin_poll)
        note = QLabel(
            "Dispara uma só vez por peça: enquanto o sinal se mantiver não "
            "volta a disparar."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")
        form.addRow(note)
        layout.addWidget(self.box_trigger)

        # --- tempo real
        layout.addWidget(self.radio_realtime)
        self.box_realtime = QGroupBox()
        rt = QVBoxLayout(self.box_realtime)
        self.radio_auto = QRadioButton(
            "Run contínuo automático (o mais rápido que o PC e a câmara permitem)"
        )
        self.radio_fixed = QRadioButton("Run contínuo com ajuste de parâmetros")
        sub = QButtonGroup(self)
        sub.addButton(self.radio_auto)
        sub.addButton(self.radio_fixed)
        rt.addWidget(self.radio_auto)
        rt.addWidget(self.radio_fixed)
        self.box_rate = QWidget()
        rate_form = QFormLayout(self.box_rate)
        rate_form.setContentsMargins(24, 0, 0, 0)
        self.spin_fps = QDoubleSpinBox()
        self.spin_fps.setRange(MIN_FPS, MAX_FPS)
        self.spin_fps.setDecimals(1)
        self.spin_fps.setSuffix(" imagens/s")
        self.spin_ms = QDoubleSpinBox()
        self.spin_ms.setRange(fps_to_ms(MAX_FPS), fps_to_ms(MIN_FPS))
        self.spin_ms.setDecimals(1)
        self.spin_ms.setSuffix(" ms")
        rate_form.addRow("Imagens por segundo:", self.spin_fps)
        rate_form.addRow("ou uma imagem a cada:", self.spin_ms)
        max_note = QLabel(
            "Se o PC (ou a câmara) não conseguir este ritmo, adquire o "
            "máximo possível, como no automático."
        )
        max_note.setWordWrap(True)
        max_note.setStyleSheet("color: #666;")
        rate_form.addRow(max_note)
        rt.addWidget(self.box_rate)
        layout.addWidget(self.box_realtime)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._unit = settings.unit
        self.spin_fps.valueChanged.connect(self._fps_edited)
        self.spin_ms.valueChanged.connect(self._ms_edited)
        for button in (self.radio_trigger, self.radio_realtime,
                       self.radio_auto, self.radio_fixed):
            button.toggled.connect(self._update_enabled)
        self.combo_source.currentIndexChanged.connect(self._update_enabled)
        self.combo_line.currentIndexChanged.connect(self._update_enabled)
        self.set_settings(settings)

    @staticmethod
    def _ms_spin(lo: int, hi: int) -> QSpinBox:
        """Caixa numérica em milissegundos."""
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setSuffix(" ms")
        return spin

    # -------------------------------------------------- ligação img/s ⇔ ms
    def _fps_edited(self, value: float):
        """Mudou o ritmo em FPS: atualiza o intervalo em ms."""
        self._unit = UNIT_FPS
        with QSignalBlocker(self.spin_ms):
            self.spin_ms.setValue(fps_to_ms(value))

    def _ms_edited(self, value: float):
        """Mudou o intervalo em ms: atualiza o ritmo em FPS."""
        self._unit = UNIT_MS
        with QSignalBlocker(self.spin_fps):
            self.spin_fps.setValue(ms_to_fps(value))

    def _update_enabled(self):
        """Ativa só os controlos do modo escolhido."""
        trigger = self.radio_trigger.isChecked()
        self.box_trigger.setEnabled(trigger)
        self.box_realtime.setEnabled(not trigger)
        self.box_rate.setEnabled(not trigger and self.radio_fixed.isChecked())
        camera = self.combo_source.currentData() == SOURCE_CAMERA
        software = camera and self.combo_line.currentData() == "Software"
        for widget in self._camera_rows:
            self._form.setRowVisible(widget, camera)
        self._form.setRowVisible(
            self.combo_activation, camera and not software
        )
        # Sensor lido pelo PC: no trigger por hardware não se usa (é a câmara
        # que lê a entrada); no software, o sensor simulado é que dispara.
        for widget in (self._condition, self.spin_debounce, self.spin_poll):
            self._form.setRowVisible(widget, not camera or software)

    # ------------------------------------------------------- valores
    def set_settings(self, s: AcquisitionSettings):
        """Mostra na janela as definições dadas."""
        (self.radio_trigger if s.is_trigger else self.radio_realtime).setChecked(True)
        (self.radio_fixed if s.realtime == REALTIME_FIXED else self.radio_auto).setChecked(True)
        unit = s.unit
        self.spin_fps.setValue(s.fps)
        if unit == UNIT_MS:
            self.spin_ms.setValue(s.interval_ms)
        self._unit = unit
        t = s.trigger
        index = self.combo_source.findData(t.source)
        self.combo_source.setCurrentIndex(max(index, 0))
        self.combo_comparison.setCurrentText(t.comparison)
        self.spin_value.setValue(t.value)
        self.spin_debounce.setValue(t.debounce_ms)
        self.spin_delay.setValue(t.delay_ms)
        self.spin_poll.setValue(t.poll_ms)
        self.combo_line.setCurrentIndex(max(self.combo_line.findData(t.camera_line), 0))
        self.combo_activation.setCurrentIndex(
            max(self.combo_activation.findData(t.camera_activation), 0)
        )
        self._update_enabled()

    def settings(self) -> AcquisitionSettings:
        """Definições escolhidas na janela."""
        fps = (ms_to_fps(self.spin_ms.value()) if self._unit == UNIT_MS
               else self.spin_fps.value())
        return AcquisitionSettings(
            mode=MODE_TRIGGER if self.radio_trigger.isChecked() else MODE_REALTIME,
            realtime=REALTIME_FIXED if self.radio_fixed.isChecked() else REALTIME_AUTO,
            unit=self._unit,
            fps=fps,
            trigger=TriggerSettings(
                source=self.combo_source.currentData(),
                comparison=self.combo_comparison.currentText(),
                value=self.spin_value.value(),
                debounce_ms=self.spin_debounce.value(),
                delay_ms=self.spin_delay.value(),
                poll_ms=self.spin_poll.value(),
                camera_line=self.combo_line.currentData(),
                camera_activation=self.combo_activation.currentData(),
            ),
        )


# --------------------------------------------------------------- trigger

class SimulatedSensor:
    """Sensor simulado: o valor fica o último escolhido (botões 0/1), como
    um sensor real que se mantém ativo enquanto a peça está à frente."""

    def __init__(self, value: float = 0.0):
        self.value = float(value)

    def read(self) -> float:
        """Valor atual do sensor simulado."""
        return self.value


class TriggerController(QObject):
    """Lê o sensor a cada poll_ms e emite ``triggered`` em cada disparo."""

    triggered = Signal(float)       # instante do disparo (time.monotonic)
    released = Signal(float)        # o sinal deixou a condição (peça saiu)
    reading = Signal(float)         # cada leitura (para mostrar o estado)

    def __init__(self, sensor, parent=None, clock=time.monotonic):
        super().__init__(parent)
        self.sensor = sensor
        self.clock = clock
        self.edge: EdgeTrigger | None = None
        self.settings: TriggerSettings | None = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.poll)

    def start(self, settings: TriggerSettings):
        """Começa a ler o sensor (só a próxima peça dispara)."""
        self.settings = settings
        self.edge = EdgeTrigger(settings)
        # O estado atual do sensor não dispara: só a próxima peça.
        self.edge.reset(self.sensor.read())
        self._timer.start(max(1, int(settings.poll_ms)))

    def stop(self):
        """Para de ler o sensor."""
        self._timer.stop()
        self.edge = None

    def is_active(self) -> bool:
        """True enquanto o sensor está a ser lido."""
        return self._timer.isActive()

    def poll(self):
        """Lê o sensor e emite `triggered`/`released` nos flancos."""
        if self.edge is None:
            return
        value = self.sensor.read()
        self.reading.emit(value)
        now = self.clock()
        was_active = self.edge.active
        if self.edge.update(value, now):
            self.triggered.emit(now)
        elif was_active and not self.edge.active:
            self.released.emit(now)

    def signal_active(self) -> bool:
        """O sinal está (estável) na condição de disparo."""
        return self.edge is not None and self.edge.active


class AcquisitionMixin:
    """Modo de aquisição (menu «Aquisição») e trigger do Run contínuo, na janela principal.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def acquire_script_frame(self, handle: str | None):
        """grab_image num ciclo: imagem nova da câmara (ou, sem câmara, a
        imagem aberta seguinte)."""
        if self._cameras_connected:
            selected = self.camera_panel.cam_index.currentData()
            match = re.fullmatch(r"AcqHandle(\d+)", handle or "")
            index = int(match.group(1)) if match else selected
            worker = self.captures.get(index)
            if worker is None:
                raise ValueError(f"grab_image: a câmara {index} não está ligada.")
            if self.sources.camera(index) is not None and self.sources.camera(index).frozen:
                return      # câmara congelada: continua a mesma imagem
            # Imagem lida depois da anterior (a thread da câmara já a tem ou
            # chega no tempo de uma imagem).
            if self._waits_for_trigger(worker):
                # Câmara GenICam em modo trigger: espera pelo disparo o tempo
                # que for preciso, atendendo o Stop (a peça pode demorar).
                frame = None
                while frame is None:
                    frame = worker.wait_new_frame(timeout=0.1)
                    if frame is None:
                        self.process_script_events()    # Stop: para aqui
            else:
                frame = worker.wait_new_frame(timeout=2.0)
            if frame is None:
                raise ValueError(
                    f"grab_image: não foi possível ler a câmara {index}"
                    + (f" ({worker.error})" if worker.error else "") + "."
                )
            self.camera_frames[index] = frame
            source = self.sources.camera(index)
            if source is not None:
                source.frame = frame
            if self._camera_session_active and index == selected:
                self._set_selected_camera_frame(frame)
            else:
                # Câmara não mostrada: a imagem nova fica na fonte (Image k).
                self.camera_preview_labels[index].set_frame(frame)
            return
        if self.frame is None:
            raise ValueError("grab_image: não há câmara ligada nem imagem aberta.")
        if len(self.loaded_images) > 1:
            self._show_loaded_image(
                (self.active_image_index + 1) % len(self.loaded_images)
            )
            self._program_executed = True   # a imagem nova faz parte do Run

    # ---------- modo de aquisição (menu «Aquisição») ----------
    def _open_acquisition_dialog(self):
        """Abre a janela do modo de aquisição e aplica a escolha."""
        dialog = AcquisitionDialog(self.acquisition, self)
        if dialog.exec() != QDialog.Accepted:
            return
        self.set_acquisition(dialog.settings())

    def set_acquisition(self, settings, save: bool = True):
        """Muda o modo de aquisição; com o Run contínuo a correr, recomeça-o
        já no modo novo."""
        running = self._continuous_run
        if running:
            self._stop_continuous_run("")
        self.acquisition = settings
        if save:
            save_settings(settings)
        self._show_acquisition_mode()
        if running:
            with QSignalBlocker(self.btn_run_continuous):
                self.btn_run_continuous.setChecked(True)
            self._start_continuous_run()
        else:
            self.statusBar().showMessage(f"Modo de aquisição: {settings.describe()}.")

    def _show_acquisition_mode(self):
        """Mostra o modo de aquisição no botão da barra do Run."""
        button = self.lbl_acquisition_mode
        button.setText(f"Aquisição: {self.acquisition.short()}")
        button.setToolTip(
            self.acquisition.describe() + "\n(clicar para mudar o modo de aquisição)"
        )

    def _on_trigger(self, _when: float = 0.0):
        """Disparo do sensor: uma peça. Se a anterior ainda não acabou, o
        disparo é perdido (a inspeção é mais lenta que a cadência)."""
        if not (self._continuous_run and self.acquisition.is_trigger):
            return
        if self._trigger_busy or self._script_running:
            self._trigger_missed += 1
            self.statusBar().showMessage(
                f"Disparo perdido: a peça anterior ainda está a ser inspecionada "
                f"({self._trigger_missed} perdido(s))."
            )
            return
        if self.acquisition.is_camera_trigger:
            # Trigger por software: o flanco do sensor simulado pede a
            # imagem à câmara, depois do atraso. O ciclo corre quando a
            # imagem chegar (_grab_frame).
            delay = int(self.acquisition.trigger.delay_ms)
            if delay > 0:
                QTimer.singleShot(delay, self._send_software_trigger)
            else:
                self._send_software_trigger()
            return
        self._trigger_busy = True
        delay = int(self.acquisition.trigger.delay_ms)
        if delay > 0:
            QTimer.singleShot(delay, self._trigger_ready)
        else:
            self._trigger_ready()

    def _on_trigger_released(self, _when: float = 0.0):
        """O sinal saiu da condição de disparo (peça saiu): volta o live."""
        self._trigger_holding = False

    def _trigger_ready(self):
        """Depois do atraso: a imagem seguinte é a da peça."""
        if not (self._continuous_run and self.acquisition.is_trigger):
            self._trigger_busy = False
            return
        if self._camera_session_active:
            # _grab_frame aceita a primeira imagem lida a partir de agora.
            self._trigger_armed_at = time.monotonic()
            return
        # Imagens abertas: cada disparo inspeciona a imagem seguinte.
        try:
            self._continuous_file_cycle()
        finally:
            self._trigger_busy = False
