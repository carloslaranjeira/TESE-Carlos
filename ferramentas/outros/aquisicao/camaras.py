"""Aquisição das câmaras em threads (uma por câmara).

Cada câmara tem um ``CameraWorker`` que lê imagens sem parar, na sua própria
thread, e guarda só a última (as antigas são descartadas). A janela vai
buscar a imagem mais recente quando precisa (temporizador do live, ou um
``grab_image`` do programa), por isso uma câmara lenta ou que falha nunca
bloqueia a interface nem as outras câmaras.

O acesso ao dispositivo passa por um ``CameraBackend``: o do OpenCV
(webcams/USB, sempre usado na câmara 1) e o das câmaras industriais GenICam
(``HarvesterBackend``, em camaras_genicam.py, só nas câmaras 2, 3 e 4).
"""
import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QThread


class CameraBackend:
    """Interface de uma câmara: abrir, ler uma imagem (BGR), fechar."""

    name = "câmara"

    def open(self) -> bool:
        """Abre a câmara; devolve True se ficou aberta."""
        raise NotImplementedError

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Lê uma imagem: (ok, imagem)."""
        raise NotImplementedError

    def release(self) -> None:
        """Fecha a câmara."""
        raise NotImplementedError

    def recover(self) -> bool:
        """Tenta voltar a abrir a câmara depois de um erro (por omissão não
        faz nada: o OpenCV continua a tentar ler)."""
        return False

    def describe_missing(self, index: int) -> str:
        """Mensagem quando a câmara não dá imagens."""
        return getattr(self, "error", None) or (
            f"Não encontrada a câmara com o índice {index}."
        )


class OpenCVBackend(CameraBackend):
    """Webcam / câmara USB através do OpenCV (cv2.VideoCapture)."""

    def __init__(self, device: int):
        self.device = device
        self.name = f"OpenCV {device}"
        self._capture = None

    def open(self) -> bool:
        """Abre a câmara com o cv2.VideoCapture."""
        self._capture = cv2.VideoCapture(self.device)
        if self._capture.isOpened():
            return True
        self._capture.release()
        self._capture = None
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Lê uma imagem do cv2.VideoCapture."""
        if self._capture is None:
            return False, None
        return self._capture.read()

    def release(self) -> None:
        """Liberta o cv2.VideoCapture."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class CameraWorker(QThread):
    """Lê uma câmara na sua thread e guarda a última imagem."""

    # Leitura que volta logo (ex.: câmara sem imagem nova): pausa mínima para
    # não ocupar o processador.
    MIN_INTERVAL_S = 0.005
    RETRY_INTERVAL_S = 0.5

    def __init__(self, index: int, backend: CameraBackend):
        super().__init__()
        self.index = index
        self.backend = backend
        self._lock = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0           # número da última imagem lida
        self._taken = 0         # número da última imagem entregue à janela
        # Instante (time.monotonic) em que começou a leitura da última imagem
        # e o da imagem entregue: o trigger só aceita imagens começadas a ler
        # depois do disparo (não uma imagem antiga, ainda sem a peça).
        self._frame_time = 0.0
        self.taken_time = 0.0
        self._read_times: deque[float] = deque(maxlen=30)
        self._running = True
        self.error: str | None = None
        # Imagens lidas que nunca foram entregues (outra chegou antes de a
        # janela as ir buscar): no trigger da câmara, peças sem inspeção.
        self.dropped = 0

    # ---------- thread da câmara ----------
    def run(self):
        try:
            while self._running:
                started = time.perf_counter()
                read_at = time.monotonic()
                try:
                    ok, frame = self.backend.read()
                except cv2.error as exc:
                    ok, frame = False, None
                    self._set_error(f"erro do OpenCV: {exc}")
                except Exception as exc:  # noqa: BLE001 - ex.: cabo desligado
                    # Câmara industrial que falhou: a thread não morre; tenta
                    # voltar a abri-la de tempos a tempos.
                    self._set_error(str(exc) or type(exc).__name__)
                    time.sleep(self.RETRY_INTERVAL_S)
                    if self._running:
                        try:
                            self.backend.recover()
                        except Exception:  # noqa: BLE001
                            pass
                    continue
                if not self._running:
                    break
                if ok and frame is None:
                    # Sem imagem nova dentro do timeout (ex.: à espera do
                    # trigger da câmara): não é um erro.
                    continue
                if not ok or frame is None:
                    if self.error is None:
                        self._set_error(self.backend.describe_missing(self.index))
                    time.sleep(self.RETRY_INTERVAL_S)
                    continue
                with self._lock:
                    self._frame = frame
                    self._frame_time = read_at
                    self._read_times.append(time.monotonic())
                    self._seq += 1
                    self.error = None
                    self._lock.notify_all()
                elapsed = time.perf_counter() - started
                if elapsed < self.MIN_INTERVAL_S:
                    time.sleep(self.MIN_INTERVAL_S - elapsed)
        finally:
            self.backend.release()

    def _set_error(self, message: str):
        """Guarda a mensagem de erro e acorda quem espera por uma imagem."""
        with self._lock:
            self.error = message
            self._lock.notify_all()

    # ---------- janela (thread da interface) ----------
    def fps(self) -> float | None:
        """Ritmo real a que a câmara entrega imagens (últimas 30)."""
        with self._lock:
            times = list(self._read_times)
        if len(times) < 2 or times[-1] <= times[0]:
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def latest_if_new(self) -> np.ndarray | None:
        """A última imagem, se ainda não foi entregue (senão None)."""
        with self._lock:
            if self._seq == self._taken:
                return None
            self.dropped += max(self._seq - self._taken - 1, 0)
            self._taken = self._seq
            self.taken_time = self._frame_time
            return self._frame

    def wait_new_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        """Espera por uma imagem lida depois da última entregue (grab_image:
        cada aquisição é uma imagem nova). None se a câmara não responder."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._seq == self._taken and self._running:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._lock.wait(remaining)
            if self._seq == self._taken:
                return None
            self.dropped += max(self._seq - self._taken - 1, 0)
            self._taken = self._seq
            self.taken_time = self._frame_time
            return self._frame

    def stop(self, timeout_ms: int = 2000):
        """Para a leitura e fecha a câmara (espera pela thread)."""
        self._running = False
        with self._lock:
            self._lock.notify_all()
        if not self.wait(timeout_ms):
            # Leitura presa no dispositivo: a thread acaba sozinha quando o
            # read voltar (o backend é fechado no fim do run).
            pass

    # Compatibilidade com o código que tratava as câmaras como VideoCapture.
    def release(self):
        """Para a thread e fecha a câmara."""
        self.stop()


def open_camera_worker(index: int, backend: CameraBackend | None = None):
    """Abre a câmara `index` (1, 2, ...) e começa a lê-la. None se não abrir."""
    backend = backend or OpenCVBackend(index - 1)
    if not backend.open():
        return None
    worker = CameraWorker(index, backend)
    worker.start()
    return worker
