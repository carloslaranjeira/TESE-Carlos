"""Dados da calibração 3D monocular (1 câmara): intrínsecos, distorção e plano."""
from dataclasses import dataclass
import cv2
import numpy as np



@dataclass
class MonocularCalibration:
    """Resultado da calibração monocular: intrínsecos, distorção e plano de
    medição.
    """
    camera: int
    image_size: tuple[int, int]
    rms: float
    K: np.ndarray
    D: np.ndarray
    rvec: np.ndarray | None = None  # pose do plano de referência (3, 1)
    tvec: np.ndarray | None = None

    @property
    def has_plane(self) -> bool:
        """True se o plano de medição (pose do tabuleiro) está definido."""
        return self.rvec is not None and self.tvec is not None

    def camera_center(self) -> np.ndarray:
        """Posição da câmara no referencial do plano de referência (mm)."""
        rotation, _ = cv2.Rodrigues(self.rvec)
        return -(rotation.T @ self.tvec.reshape(3, 1)).ravel()

    def to_dict(self) -> dict:
        """Converte a calibração para dicionário (para gravar)."""
        data = {
            "camera": self.camera,
            "image_size": list(self.image_size),
            "rms": self.rms,
            "K": self.K.tolist(),
            "D": self.D.tolist(),
        }
        if self.has_plane:
            data["rvec"] = self.rvec.reshape(3).tolist()
            data["tvec"] = self.tvec.reshape(3).tolist()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "MonocularCalibration":
        """Cria a calibração a partir do dicionário gravado (valida os
        valores).
        """
        k = np.asarray(data["K"], dtype=np.float64)
        d = np.asarray(data["D"], dtype=np.float64).reshape(1, -1)
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("Matriz «K» inválida no ficheiro.")
        if d.shape[1] < 4 or not np.isfinite(d).all():
            raise ValueError("Distorção «D» inválida no ficheiro.")
        image_size = tuple(int(value) for value in data["image_size"])
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("Resolução inválida no ficheiro.")
        rvec = tvec = None
        if "rvec" in data and "tvec" in data:
            rvec = np.asarray(data["rvec"], dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(data["tvec"], dtype=np.float64).reshape(3, 1)
            if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                raise ValueError("Pose do plano inválida no ficheiro.")
        return cls(
            camera=int(data["camera"]),
            image_size=image_size,
            rms=float(data["rms"]),
            K=k,
            D=d,
            rvec=rvec,
            tvec=tvec,
        )
