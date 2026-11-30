"""
Janela do treino YOLO em tempo real.

Mostra as etapas (época e batch), o tempo decorrido e o restante, as últimas
métricas, gráficos das losses e do mAP por época e o log da Ultralytics. O
treino corre num subprocesso (``YoloTrainingProcess``); no fim, «Usar este
modelo» emite ``model_ready`` com o caminho do best.pt.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from ferramentas.deteccao.deteccao.yolo.yolo_treino import TrainSettings, format_duration
from interface_usuario.deteccao.deteccao.treino_yolo.yolo_treino_processo import YoloTrainingProcess

LOSS_NAMES = {"box": "Caixa", "cls": "Classe", "dfl": "DFL"}
METRIC_NAMES = {
    "mAP50": "mAP50", "mAP50-95": "mAP50-95",
    "precision": "Precisão", "recall": "Recall",
}


def loss_label(key: str) -> str:
    """Nome legível de uma perda do treino (box, cls, dfl, ...)."""
    base = key.split("/")[-1].removesuffix("_loss")
    return LOSS_NAMES.get(base, base)


class _EpochChart(QChartView):
    """Gráfico de linhas por época, com uma série por chave."""

    def __init__(self, title: str, fixed_range: tuple[float, float] | None = None):
        chart = QChart()
        chart.setTitle(title)
        chart.setMargins(QMargins(4, 4, 4, 4))
        chart.legend().setAlignment(Qt.AlignBottom)
        super().__init__(chart)
        self.setRenderHint(QPainter.Antialiasing)
        self.setMinimumHeight(220)
        self._fixed_range = fixed_range
        self._series: dict[str, QLineSeries] = {}
        self._max_y = 0.0
        self.axis_x = QValueAxis()
        self.axis_x.setTitleText("Época")
        self.axis_x.setLabelFormat("%d")
        self.axis_x.setRange(1, 2)
        self.axis_y = QValueAxis()
        self.axis_y.setRange(*(fixed_range or (0.0, 1.0)))
        chart.addAxis(self.axis_x, Qt.AlignBottom)
        chart.addAxis(self.axis_y, Qt.AlignLeft)

    def add_point(self, label: str, epoch: int, value: float):
        """Junta um ponto (época, valor) à série `label` e ajusta os eixos."""
        series = self._series.get(label)
        if series is None:
            series = QLineSeries()
            series.setName(label)
            self.chart().addSeries(series)
            series.attachAxis(self.axis_x)
            series.attachAxis(self.axis_y)
            self._series[label] = series
        series.append(epoch, value)
        self.axis_x.setRange(1, max(2, epoch))
        self.axis_x.setTickCount(min(max(2, epoch), 11))
        if self._fixed_range is None:
            self._max_y = max(self._max_y, value)
            self.axis_y.setRange(0.0, self._max_y * 1.1 or 1.0)
            self.axis_y.applyNiceNumbers()

    def points(self, label: str) -> list[tuple[float, float]]:
        """Pontos (época, valor) da série `label`."""
        series = self._series.get(label)
        return [] if series is None else [(p.x(), p.y()) for p in series.points()]


class YoloTrainingWindow(QDialog):
    """Janela que acompanha o treino YOLO (progresso, tempos, métricas e registo)."""
    model_ready = Signal(str)  # caminho do modelo treinado (best.pt)

    def __init__(self, settings: TrainSettings, parent=None, runner_factory=None):
        super().__init__(parent, Qt.Window | Qt.WindowCloseButtonHint
                         | Qt.WindowMinimizeButtonHint)
        self.setWindowTitle("Treino YOLO")
        self.setModal(False)
        self.resize(900, 680)
        self.settings = settings
        self.result: dict | None = None
        self.error: str | None = None
        self.model_path: str | None = None
        self._finished = False

        factory = runner_factory or YoloTrainingProcess
        self.runner = factory(settings, self)
        self.runner.started.connect(self._on_started)
        self.runner.batch_progress.connect(self._on_batch)
        self.runner.epoch_finished.connect(self._on_epoch)
        self.runner.finished.connect(self._on_done)
        self.runner.failed.connect(self._on_failed)
        self.runner.log.connect(self._on_log)

        self._build()
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._update_times)

    # ------------------------------------------------------------ interface

    def _build(self):
        """Cria os controlos da janela (barras, métricas, gráficos e botões)."""
        layout = QVBoxLayout(self)

        self.lbl_status = QLabel("A preparar o treino…")
        self.lbl_status.setStyleSheet("font-weight: bold; font-size: 11pt;")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.lbl_info = QLabel(
            f"Modelo base: {Path(self.settings.base_model).name} · "
            f"imagem {self.settings.imgsz} px · batch {self.settings.batch}"
        )
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)

        steps = QGroupBox("Etapas")
        grid = QGridLayout(steps)
        self.bar_total = QProgressBar()
        self.bar_total.setFormat("%p%")
        self.bar_epoch = QProgressBar()
        self.bar_epoch.setRange(0, max(1, self.settings.epochs))
        self.bar_epoch.setValue(0)
        self.bar_epoch.setFormat(f"Época 0/{self.settings.epochs}")
        self.bar_batch = QProgressBar()
        self.bar_batch.setValue(0)
        self.bar_batch.setFormat("Batch –")
        grid.addWidget(QLabel("Total:"), 0, 0)
        grid.addWidget(self.bar_total, 0, 1)
        grid.addWidget(QLabel("Época:"), 1, 0)
        grid.addWidget(self.bar_epoch, 1, 1)
        grid.addWidget(QLabel("Batch:"), 2, 0)
        grid.addWidget(self.bar_batch, 2, 1)
        layout.addWidget(steps)

        row = QHBoxLayout()
        times = QGroupBox("Tempo")
        tgrid = QGridLayout(times)
        self.lbl_elapsed = QLabel("00:00")
        self.lbl_remaining = QLabel("--:--")
        self.lbl_epoch_time = QLabel("--:--")
        for r, (name, label) in enumerate((
            ("Decorrido:", self.lbl_elapsed),
            ("Restante (estimado):", self.lbl_remaining),
            ("Por época:", self.lbl_epoch_time),
        )):
            tgrid.addWidget(QLabel(name), r, 0)
            tgrid.addWidget(label, r, 1)
        row.addWidget(times)

        metrics = QGroupBox("Última época")
        self._metrics_grid = QGridLayout(metrics)
        self._metric_labels: dict[str, QLabel] = {}
        self._metric_rows: dict[int, int] = {}
        row.addWidget(metrics, 1)
        layout.addLayout(row)

        self.tabs = QTabWidget()
        charts = QWidget()
        charts_layout = QHBoxLayout(charts)
        charts_layout.setContentsMargins(0, 0, 0, 0)
        self.chart_loss = _EpochChart("Losses de treino")
        self.chart_metrics = _EpochChart("Métricas de validação", (0.0, 1.0))
        charts_layout.addWidget(self.chart_loss)
        charts_layout.addWidget(self.chart_metrics)
        self.tabs.addTab(charts, "Gráficos")
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(3000)
        self.txt_log.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.tabs.addTab(self.txt_log, "Log")
        layout.addWidget(self.tabs, 1)

        buttons = QHBoxLayout()
        self.btn_stop = QPushButton("Parar")
        self.btn_stop.setToolTip(
            "Termina no próximo batch, valida e guarda o melhor modelo."
        )
        self.btn_stop.clicked.connect(self._stop_clicked)
        self.btn_folder = QPushButton("Abrir pasta")
        self.btn_folder.setEnabled(False)
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_use = QPushButton("Usar este modelo")
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(self._use_model)
        self.btn_close = QPushButton("Fechar")
        self.btn_close.clicked.connect(self.close)
        buttons.addWidget(self.btn_stop)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_folder)
        buttons.addWidget(self.btn_use)
        buttons.addWidget(self.btn_close)
        layout.addLayout(buttons)

    def _set_metric(self, key: str, label: str, value: float, column: int):
        """column 0 = losses de treino, 1 = métricas de validação."""
        widget = self._metric_labels.get(key)
        if widget is None:
            row = self._metric_rows.get(column, 0)
            self._metric_rows[column] = row + 1
            self._metrics_grid.addWidget(QLabel(f"{label}:"), row, column * 2)
            widget = QLabel()
            self._metrics_grid.addWidget(widget, row, column * 2 + 1)
            self._metric_labels[key] = widget
        widget.setText(f"{value:.4f}")

    # ---------------------------------------------------------------- treino

    def start(self):
        """Mostra a janela e arranca o processo de treino."""
        self.show()
        self._clock.start()
        self.runner.start()

    def is_running(self) -> bool:
        """True enquanto o processo de treino corre."""
        return self.runner.is_running() and not self._finished

    def _on_started(self, event: dict):
        """Treino iniciado: mostra a máquina, o dataset e prepara as barras."""
        epochs = int(event.get("epochs", self.settings.epochs))
        device = event.get("device", "cpu")
        where = "CPU" if device == "cpu" else f"GPU {device}"
        self.lbl_status.setText(f"A treinar em {where}…")
        classes = event.get("classes") or []
        self.lbl_info.setText(
            self.lbl_info.text()
            + f" · {len(classes)} classe(s): {', '.join(classes)}"
        )
        self.bar_epoch.setRange(0, max(1, epochs))
        self.bar_epoch.setFormat(f"Época 0/{epochs}")
        batches = int(event.get("batches", 0))
        self.bar_batch.setRange(0, max(1, batches))

    def _on_batch(self, event: dict):
        """Novo batch: atualiza a barra do batch e os tempos."""
        batch, batches = int(event["batch"]), int(event.get("batches", 1))
        self.bar_batch.setRange(0, max(1, batches))
        self.bar_batch.setValue(batch)
        self.bar_batch.setFormat(f"Batch {batch}/{batches} (época {event['epoch']})")
        self._update_times()

    def _on_epoch(self, event: dict):
        """Fim de uma época: atualiza barras, perdas, métricas e gráficos."""
        epoch, epochs = int(event["epoch"]), int(event.get("epochs", 1))
        self.bar_epoch.setRange(0, max(1, epochs))
        self.bar_epoch.setValue(epoch)
        self.bar_epoch.setFormat(f"Época {epoch}/{epochs}")
        for key, value in (event.get("losses") or {}).items():
            label = loss_label(key)
            self.chart_loss.add_point(label, epoch, value)
            self._set_metric(f"loss/{key}", f"Loss {label}", value, 0)
        for key, value in (event.get("metrics") or {}).items():
            label = METRIC_NAMES.get(key, key)
            self.chart_metrics.add_point(label, epoch, value)
            self._set_metric(key, label, value, 1)
        self.lbl_epoch_time.setText(format_duration(event.get("epoch_time")))
        self._update_times()

    def _on_done(self, event: dict):
        """Treino concluído: mostra o resultado e ativa «Usar modelo»."""
        self._finish()
        self.result = event
        self.model_path = event.get("model") or event.get("best") or event.get("last")
        metrics = event.get("metrics") or {}
        when = format_duration(event.get("elapsed"))
        head = "Treino parado pelo operador" if event.get("stopped") else "Treino concluído"
        text = f"{head} em {when}."
        if "mAP50" in metrics:
            text += f" Melhor modelo: mAP50 {metrics['mAP50']:.3f}"
            if "mAP50-95" in metrics:
                text += f", mAP50-95 {metrics['mAP50-95']:.3f}"
            text += "."
        if self.model_path is None:
            text += " Não foi guardado nenhum modelo."
        self.lbl_status.setText(text)
        self.bar_total.setValue(100)
        self.btn_use.setEnabled(self.model_path is not None)
        self.btn_folder.setEnabled(bool(event.get("save_dir")))

    def _on_failed(self, message: str):
        """Treino falhou ou foi interrompido: mostra o erro (e o last.pt, se existir)."""
        self._finish()
        self.error = message
        self.lbl_status.setText("Erro no treino.")
        self.lbl_status.setStyleSheet("font-weight: bold; font-size: 11pt; color: #c0392b;")
        self.txt_log.appendPlainText("\n" + message)
        self.tabs.setCurrentWidget(self.txt_log)
        # Mesmo interrompido pode haver pesos guardados (last.pt).
        save_dir = Path(self.settings.output) / self.settings.name
        self.btn_folder.setEnabled(save_dir.parent.exists())

    def _on_log(self, line: str):
        """Junta uma linha ao registo do treino."""
        self.txt_log.appendPlainText(line)

    def _finish(self):
        """Para o relógio e deixa a janela no estado final."""
        self._finished = True
        self._clock.stop()
        self._update_times()
        self.lbl_remaining.setText("00:00")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setText("Parar")

    def _update_times(self):
        """Atualiza o tempo decorrido, o restante e a barra total."""
        progress = self.runner.progress
        self.lbl_elapsed.setText(format_duration(progress.elapsed()))
        if not self._finished:
            self.lbl_remaining.setText(format_duration(progress.remaining()))
            self.bar_total.setValue(int(round(progress.fraction() * 100)))

    # --------------------------------------------------------------- botões

    def _stop_clicked(self):
        """1.º clique pede para parar no fim da época; o 2.º força a paragem."""
        if self.btn_stop.text() == "Parar":
            self.runner.request_stop()
            self.lbl_status.setText("A parar: a terminar o batch e a guardar o modelo…")
            self.btn_stop.setText("Forçar paragem")
            self.btn_stop.setToolTip("Termina já; fica o last.pt da última época.")
        else:
            self.runner.kill()

    def _use_model(self):
        """Emite o modelo treinado para ser usado na aba YOLO e fecha."""
        if self.model_path:
            self.model_ready.emit(self.model_path)
            self.close()

    def _open_folder(self):
        """Abre a pasta do treino no explorador de ficheiros."""
        save_dir = (self.result or {}).get("save_dir") or str(Path(self.settings.output))
        QDesktopServices.openUrl(QUrl.fromLocalFile(save_dir))

    def closeEvent(self, event):
        if self.is_running():
            answer = QMessageBox.question(
                self, "Treino YOLO",
                "O treino ainda está a decorrer. Parar e fechar?\n"
                "(o modelo da última época guardada fica em last.pt)",
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.runner.kill()
            self.runner.wait(10_000)
        self._clock.stop()
        super().closeEvent(event)
