"""Calibração por câmara (sem dependência de Qt).

Os painéis de calibração (2D e 3D monocular) editam uma calibração de cada
vez: a da câmara escolhida no painel. Aqui fica guardada a de cada câmara,
para que cada uma seja corrigida com a sua própria calibração e tenha a sua
própria escala (mm/px), mesmo quando não é a escolhida no painel.

O estado guardado (``state``) é o que o painel exporta: só tipos JSON, para
poder ir para o ficheiro de configuração.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

KINDS = ("2d", "mono")


@dataclass
class CameraCorrection:
    """Calibração de uma câmara (2D ou 3D monocular): correção da distorção e
    escala.
    """
    kind: str                       # "2d" ou "mono"
    camera: int
    state: dict                     # estado exportado pelo painel (JSON)
    _maps: tuple | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_state(cls, kind: str, state: dict) -> "CameraCorrection":
        """Cria a correção a partir do estado gravado (valida as matrizes)."""
        if kind not in KINDS:
            raise ValueError(f"Tipo de calibração desconhecido: {kind}.")
        k = np.asarray(state["K"], dtype=np.float64)
        d = np.asarray(state["D"], dtype=np.float64).reshape(1, -1)
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("Matriz «K» inválida.")
        if d.shape[1] < 4 or not np.isfinite(d).all():
            raise ValueError("Distorção «D» inválida.")
        size = tuple(int(value) for value in state["image_size"])
        if len(size) != 2 or min(size) <= 0:
            raise ValueError("Resolução inválida.")
        return cls(kind, int(state["camera"]), dict(state))

    @property
    def K(self) -> np.ndarray:
        """Matriz intrínseca da câmara (3×3)."""
        return np.asarray(self.state["K"], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        """Coeficientes de distorção."""
        return np.asarray(self.state["D"], dtype=np.float64).reshape(1, -1)

    @property
    def image_size(self) -> tuple[int, int]:
        """Tamanho (largura, altura) das imagens da calibração."""
        return tuple(int(value) for value in self.state["image_size"])

    @property
    def apply(self) -> bool:
        """True se a correção da distorção está ativa."""
        return bool(self.state.get("apply"))

    @apply.setter
    def apply(self, value: bool):
        self.state["apply"] = bool(value)

    def correct(self, frame: np.ndarray) -> np.ndarray:
        """Imagem sem distorção (só se a correção estiver ligada)."""
        if not self.apply:
            return frame
        if (frame.shape[1], frame.shape[0]) != self.image_size:
            raise ValueError("A resolução da imagem não corresponde à calibração.")
        if self.kind == "2d":
            return cv2.undistort(frame, self.K, self.D)
        if self._maps is None:
            self._maps = cv2.initUndistortRectifyMap(
                self.K, self.D, np.eye(3), self.K, self.image_size, cv2.CV_16SC2
            )
        return cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    def scale(self) -> float | None:
        """mm/px desta câmara (como os painéis a calculavam): 2D com ou sem
        correção; 3D monocular só com a correção ligada."""
        corrected = self.state.get("scale_corrected")
        if self.kind == "mono":
            return corrected if self.apply else None
        return corrected if self.apply else self.state.get("scale_raw")


class CalibrationStore:
    """Calibração de cada câmara, por tipo (2D / 3D monocular)."""

    def __init__(self):
        self._items: dict[tuple[str, int], CameraCorrection] = {}

    def get(self, kind: str, camera: int | None) -> CameraCorrection | None:
        """Calibração do tipo `kind` da câmara (ou None)."""
        return self._items.get((kind, camera))

    def put(self, correction: CameraCorrection):
        """Guarda (ou substitui) a calibração."""
        self._items[(correction.kind, correction.camera)] = correction

    def remove(self, kind: str, camera: int | None):
        """Apaga a calibração do tipo `kind` da câmara."""
        self._items.pop((kind, camera), None)

    def clear(self, kind: str | None = None):
        """Apaga todas as calibrações (ou só as de um tipo)."""
        if kind is None:
            self._items.clear()
        else:
            self._items = {
                key: value for key, value in self._items.items() if key[0] != kind
            }

    def items(self) -> list[CameraCorrection]:
        """Todas as calibrações guardadas."""
        return list(self._items.values())

    def applied(self, camera: int | None) -> CameraCorrection | None:
        """A correção ligada nesta câmara (só pode haver uma)."""
        for kind in KINDS:
            correction = self._items.get((kind, camera))
            if correction is not None and correction.apply:
                return correction
        return None

    def for_camera(self, camera: int | None) -> CameraCorrection | None:
        """A calibração que dá a escala da câmara: a ligada, senão a 2D."""
        return self.applied(camera) or self._items.get(("2d", camera))

    def to_config(self) -> list[dict]:
        """Lista de calibrações para gravar na configuração."""
        return [
            {"kind": item.kind, "state": dict(item.state)}
            for item in self._items.values()
        ]

    @classmethod
    def from_config(cls, entries) -> "CalibrationStore":
        """Cria o conjunto de calibrações a partir da configuração gravada."""
        store = cls()
        if not isinstance(entries, list):
            raise ValueError("As calibrações guardadas são inválidas.")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("state"), dict):
                raise ValueError("As calibrações guardadas são inválidas.")
            store.put(CameraCorrection.from_state(entry.get("kind"), entry["state"]))
        return store
