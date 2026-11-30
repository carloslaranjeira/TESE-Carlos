"""
Lança o treino YOLO num subprocesso (QProcess) e converte o stdout em sinais.

Uso (fase 4, janela de treino):
    runner = YoloTrainingProcess(settings)
    runner.epoch_finished.connect(...)
    runner.start()
    ...
    runner.request_stop()   # paragem limpa (guarda best.pt)
    runner.kill()           # paragem imediata (fica o last.pt da última época)
"""
from __future__ import annotations

import sys
import tempfile
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from ferramentas.deteccao.deteccao.yolo.yolo_treino import ProgressEstimator, TrainSettings, parse_event

from interface_usuario.outros.comum.caminhos import PROJECT_ROOT  # noqa: E402


class YoloTrainingProcess(QObject):
    """Processo separado (QProcess) que corre o treino YOLO e envia eventos."""
    started = Signal(dict)          # evento start
    batch_progress = Signal(dict)   # evento batch
    epoch_finished = Signal(dict)   # evento epoch
    finished = Signal(dict)         # evento done
    failed = Signal(str)            # mensagem de erro
    log = Signal(str)               # linhas de log da Ultralytics

    # Tempo dado à paragem limpa (acabar o batch, validar, guardar) antes de
    # matar o processo.
    STOP_TIMEOUT_MS = 120_000

    def __init__(self, settings: TrainSettings, parent: QObject | None = None):
        super().__init__(parent)
        self.settings = settings
        self.progress = ProgressEstimator()
        self.tail: deque[str] = deque(maxlen=30)  # últimas linhas p/ erros
        self._workdir = Path(tempfile.mkdtemp(prefix="treino_yolo_"))
        self.settings.stop_file = str(self._workdir / "parar")
        self._buffer = ""
        self._done = False
        self._error_sent = False
        self._stopping = False
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.setWorkingDirectory(str(PROJECT_ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self._process.setProcessEnvironment(env)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self.kill)

    # ------------------------------------------------------------- comandos

    def command(self) -> tuple[str, list[str]]:
        """Programa e argumentos do processo de treino (grava os parâmetros em JSON)."""
        config = self._workdir / "config.json"
        config.write_text(self.settings.to_json(), encoding="utf-8")
        return sys.executable, [
            "-u", "-m", "ferramentas.deteccao.deteccao.yolo.yolo_treino", "--config", str(config)
        ]

    def start(self):
        """Arranca o processo de treino."""
        program, args = self.command()
        self._process.start(program, args)

    def is_running(self) -> bool:
        """True enquanto o processo corre."""
        return self._process.state() != QProcess.ProcessState.NotRunning

    def request_stop(self):
        """Paragem limpa: o treino acaba o batch, valida e guarda best.pt."""
        if not self.is_running() or self._stopping:
            return
        self._stopping = True
        Path(self.settings.stop_file).write_text("1", encoding="utf-8")
        self._kill_timer.start(self.STOP_TIMEOUT_MS)

    def kill(self):
        """Termina o processo à força."""
        if self.is_running():
            self._process.kill()

    def wait(self, msecs: int = -1) -> bool:
        """Espera que o processo termine (até `msecs`)."""
        return self._process.waitForFinished(msecs)

    # ---------------------------------------------------------------- saída

    def _read_output(self):
        """Lê a saída do processo e trata cada linha completa."""
        data = bytes(self._process.readAllStandardOutput()).decode("utf-8", "replace")
        self._buffer += data
        # A Ultralytics usa \r nas barras de progresso.
        *lines, self._buffer = self._buffer.replace("\r", "\n").split("\n")
        for line in lines:
            self._handle_line(line)

    def _handle_line(self, line: str):
        """Trata uma linha: evento do treino (sinal) ou texto do registo."""
        event = parse_event(line)
        if event is None:
            if line.strip():
                self.tail.append(line)
                self.log.emit(line)
            return
        self.progress.update(event)
        kind = event["event"]
        if kind == "start":
            self.started.emit(event)
        elif kind == "batch":
            self.batch_progress.emit(event)
        elif kind == "epoch":
            self.epoch_finished.emit(event)
        elif kind == "done":
            self._done = True
            self.finished.emit(event)
        elif kind == "error":
            self._send_error(event.get("message", "Erro desconhecido no treino."))

    def _send_error(self, message: str):
        """Emite o erro uma só vez."""
        if not self._error_sent:
            self._error_sent = True
            self.failed.emit(message)

    def _on_finished(self, exit_code: int, _status):
        """Processo terminou: trata o resto da saída e emite erro se não acabou bem."""
        self._kill_timer.stop()
        if self._buffer:
            self._handle_line(self._buffer)
            self._buffer = ""
        if self._done:
            return
        if self._stopping:
            self._send_error(
                "Treino interrompido. Os pesos da última época guardada "
                "ficam em last.pt."
            )
        else:
            details = "\n".join(list(self.tail)[-8:])
            self._send_error(
                f"O processo de treino terminou com o código {exit_code}."
                + (f"\n{details}" if details else "")
            )

    def _on_error(self, error):
        """Erro do QProcess (ex.: não arrancou)."""
        if error == QProcess.ProcessError.FailedToStart:
            self._send_error(f"Não foi possível iniciar o Python: {sys.executable}")
