"""Dados da calibração 3D estéreo (2 câmaras): intrínsecos, distorção e pose relativa."""
from dataclasses import dataclass
import numpy as np



_EXPECTED_SHAPES = {
    "K1": (3, 3),
    "K2": (3, 3),
    "R": (3, 3),
    "T": (3, 1),
    "E": (3, 3),
    "F": (3, 3),
    "R1": (3, 3),
    "R2": (3, 3),
    "P1": (3, 4),
    "P2": (3, 4),
    "Q": (4, 4),
}


_DISTORTION_FIELDS = ("D1", "D2")


@dataclass
class StereoCalibration:
    """Resultado da calibração estéreo: intrínsecos das duas câmaras e pose
    relativa.
    """
    cameras: tuple[int, int]
    image_size: tuple[int, int]
    rms: float
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray

    @property
    def baseline(self) -> float:
        """Distância entre as duas câmaras (norma de T)."""
        return float(np.linalg.norm(self.T))

    def to_dict(self) -> dict:
        """Converte a calibração para dicionário (para gravar)."""
        matrices = {
            name: getattr(self, name).tolist()
            for name in (*_EXPECTED_SHAPES, *_DISTORTION_FIELDS)
        }
        return {
            "cameras": list(self.cameras),
            "image_size": list(self.image_size),
            "rms": self.rms,
            "matrices": matrices,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StereoCalibration":
        """Cria a calibração a partir do dicionário gravado (valida as formas)."""
        matrices = data["matrices"]
        parsed: dict[str, np.ndarray] = {}
        for name, shape in _EXPECTED_SHAPES.items():
            array = np.asarray(matrices[name], dtype=np.float64)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Matriz «{name}» inválida no ficheiro.")
            parsed[name] = array
        for name in _DISTORTION_FIELDS:
            array = np.asarray(matrices[name], dtype=np.float64).reshape(1, -1)
            if array.shape[1] < 4 or not np.isfinite(array).all():
                raise ValueError(f"Distorção «{name}» inválida no ficheiro.")
            parsed[name] = array
        cameras = tuple(int(value) for value in data["cameras"])
        image_size = tuple(int(value) for value in data["image_size"])
        if len(cameras) != 2 or len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("Câmaras ou resolução inválidas no ficheiro.")
        return cls(
            cameras=cameras,
            image_size=image_size,
            rms=float(data["rms"]),
            **parsed,
        )
